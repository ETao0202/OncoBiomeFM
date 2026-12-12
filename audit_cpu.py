"""Exercise the public CPU CLIs with synthetic specimens, from outside the checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit


def audit(repo, work):
    calls = {}
    checks = {}

    def call(name, script, *args):
        result = subprocess.run(
            [sys.executable, str(repo / script), *map(str, args)],
            cwd=work, env=dict(os.environ, PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MPLCONFIGDIR=str(work)),
            text=True, capture_output=True, timeout=240,
        )
        calls[name] = {"exit": result.returncode}
        if result.returncode:
            calls[name]["diagnostic"] = (result.stderr or result.stdout).strip().splitlines()[-1]
        return result.returncode == 0

    def save(df, name):
        dest = work / name
        df.to_csv(dest, sep="\t", index=False)
        return dest

    def read(name):
        return pd.read_csv(work / name, sep="\t")

    for name in ("wgs", "16s"):
        args = ["--input", repo / "examples" / (name + ".tsv"), "--assay", name.upper()]
        out = work / (name + ".score.tsv")
        call(name + "_native", "score.py", *args, "--out", out)
        call(name + "_golden", "examples/check_scores.py", out,
             repo / "examples" / (name + "_expected.tsv"))
        call(name + "_embedding", "embed.py", *args, "--out", work / (name + ".embed.tsv"))
        cross = work / (name + ".cross.tsv")
        ig = work / (name + ".ig.tsv")
        source = "16S" if name == "wgs" else "WGS"
        call(name + "_transfer", "score.py", *args, "--source-assay", source, "--out", cross)
        if call(name + "_transfer_attribution", "score.py", *args, "--source-assay", source,
                "--space", "cross_v2", "--attributions", ig, "--out", cross):
            scores = read(cross).set_index("sample_id").research_score
            attr = read(ig).groupby("sample_id").first()
            checks[name + "_attribution_actual_score_max_error"] = float(
                (scores.loc[attr.index] - expit(attr.model_logit)).abs().max())
            details = read(ig)
            if "signed_score_contribution" in details:
                groups = details.groupby("sample_id")
                recovered = (groups.reference_score.first() + groups.signed_score_contribution.sum()
                             + groups.omitted_score_sum.first())
                checks[name + "_score_contribution_sum_max_error"] = float(
                    (scores.loc[recovered.index] - recovered).abs().max())
        emb = read(name + ".embed.tsv")
        checks[name + "_coordinates"] = [len(emb.filter(regex="^z_").columns),
                                          len(emb.filter(regex="^shared_").columns)]

    rng = np.random.default_rng(20261211)
    n = 48
    ids = [f"fixture_{i:02d}" for i in range(n)]
    columns = pd.read_csv(repo / "examples/wgs.tsv", sep="\t").columns[1:]
    matrix = pd.DataFrame(rng.gamma(2, 1, size=(n, len(columns))), columns=columns)
    matrix.insert(0, "sample_id", ids)
    ab = save(matrix, "ab.tsv")
    meta = save(pd.DataFrame(dict(sample_id=ids, study=np.arange(n)//8, label=np.arange(n)%2,
                                  age=rng.normal(50, 9, n), subject_id=np.arange(n)//2,
                                  timepoint=np.arange(n)%2)), "meta.tsv")
    emb = work / "embed.tsv"
    call("cohort_embed", "embed.py", "--input", ab, "--assay", "WGS", "--out", emb)
    call("neighbours", "similar_samples.py", "--input", ab, "--assay", "WGS", "--out", work/"nn.tsv")
    for task, target in (("binary", "label"), ("regression", "age")):
        call("probe_" + task, "finetune_probe.py", "--input", ab, "--assay", "WGS",
             "--labels", meta, "--target", target, "--task", task, "--group", "study",
             "--out-dir", work/task)
    if call("trajectory", "longitudinal_trajectory.py", "--embeddings", emb,
            "--metadata", meta, "--out-tsv", work/"trajectory.tsv"):
        z = read(emb).filter(regex="^z_").to_numpy()
        expected = np.linalg.norm(z[1::2] - z[::2], axis=1)
        observed = read("trajectory.tsv").set_index("subject_id").sort_index().latent_l2_shift
        checks["trajectory_max_l2_error_vs_fused128"] = float(np.max(abs(observed-expected)))
    if call("fusion", "multimodal_fusion.py", "--embeddings", emb, "--clinical", meta,
            "--clinical-cols", "age", "--study-col", "study", "--out", work/"fusion.json"):
        checks["fusion_dimensions"] = json.loads((work/"fusion.json").read_text())["n_embedding_dims"]
    labels = save(pd.DataFrame(dict(sample_id=["demo_A", "demo_B"], label=[0, 1])), "labels.tsv")
    call("evaluate_positional", "evaluate_labels.py", work/"wgs.score.tsv", labels)
    call("evaluate_named_flags", "evaluate_labels.py", "--scores", work/"wgs.score.tsv", "--labels", labels)
    preds = read(meta)[["sample_id", "study", "label"]].assign(score=rng.uniform(size=n))
    if call("unregistered_cohorts", "oncobiome_bench/evaluate_benchmark.py",
            "--predictions", save(preds, "predictions.tsv"), "--out", work/"board.json"):
        checks["rank_issued_for_unregistered_fixture"] = json.loads((work/"board.json").read_text()).get("leaderboard_rank")
    bench = repo / "oncobiome_bench"
    if (bench / "compare_registered.py").is_file():
        example = bench / "example"
        inputs = ["--track", example/"track.json", "--reference", "reference",
                  "--predictions", "reference", example/"reference.tsv"]
        call("registered_pair", "oncobiome_bench/compare_registered.py", *inputs,
             "--predictions", "other", example/"alternative.tsv", "--out", work/"registered.json")
        subset = pd.read_csv(example/"alternative.tsv", sep="\t").iloc[1:]
        call("registered_missing_sample", "oncobiome_bench/compare_registered.py", *inputs,
             "--predictions", "other", save(subset, "subset.tsv"), "--out", work/"invalid.json")
    sums = (repo/"weights/SHA256SUMS.txt").read_text().splitlines()
    checks["weight_checksums"] = {name: hashlib.sha256((repo/"weights"/name).read_bytes()).hexdigest() == digest
                                   for digest, name in (line.split() for line in sums)}
    return {"commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                               text=True).strip(), "python": sys.version.split()[0],
            "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn"]},
            "fixture": "Synthetic only. No performance estimates.", "calls": calls, "checks": checks}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path, help="Git checkout containing the model and examples")
    p.add_argument("out", type=Path, help="Output JSON with commit, versions and test results")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = audit(args.repo.resolve(), Path(tmp))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, call in result["calls"].items():
        expected_failure = name == "registered_missing_sample"
        if (call["exit"] != 0) != expected_failure:
            raise SystemExit(f"Unexpected CLI outcome for {name}: {call}")
    checks = result["checks"]
    for assay in ("wgs","16s"):
        assert checks[assay+"_coordinates"] == [128,64]
        for key in ("_attribution_actual_score_max_error","_score_contribution_sum_max_error"):
            assert checks[assay+key] < 1e-6
    assert checks["fusion_dimensions"] == 128
    assert checks["trajectory_max_l2_error_vs_fused128"] < 1e-9
    assert checks["rank_issued_for_unregistered_fixture"] is None
    assert all(checks["weight_checksums"].values())
    assert "registered_pair" in result["calls"]
    print("CPU audit passed. Results saved to", args.out)
