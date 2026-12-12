"""Verify the published weights and command-line outputs on synthetic profiles."""
import hashlib
import json
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from web.analysis import analyze

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
FUSED = [f"z_{i:03d}" for i in range(128)]
SHARED = [f"shared_{i:03d}" for i in range(64)]
SITES = ["breast", "colorectal", "gynecologic", "lung", "melanoma", "pancreas"]


def run(work, tool, assay, example, *options):
    source = EXAMPLES / f"{example}.tsv"
    suffix = "sites" if "--task" in options else tool
    output = work / f"{example}_{suffix}.tsv"
    subprocess.run(
        [sys.executable, ROOT / f"{tool}.py", "--input", source, "--assay", assay,
         "--out", output, *options],
        cwd=work, check=True,
    )
    result = pd.read_csv(output, sep="\t", index_col="sample_id")
    expected = pd.read_csv(source, sep="\t", index_col="sample_id")
    pd.testing.assert_index_equal(result.index, expected.index)
    return result


def check_web_transfer(assay):
    example = EXAMPLES / f"{assay.lower()}.tsv"
    result = json.loads(analyze(example, assay, "transfer", "auto"))
    assert result["valid"] == result["total"] == 2
    files = result["files"]
    scores = pd.read_csv(StringIO(files["scores"]), sep="\t", index_col="sample_id")
    taxa = pd.read_csv(StringIO(files["contributions"]), sep="\t").groupby("sample_id")
    recovered = taxa.reference_score.first() + taxa.signed_score_contribution.sum() + taxa.omitted_score_sum.first()
    np.testing.assert_allclose(recovered.loc[scores.index], scores.research_score, atol=1e-5, rtol=0)


def main():
    weights = ROOT / "weights"
    for line in (weights / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((weights / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for assay in ("WGS", "16S", "ITS"):
            example = assay.lower()
            scores = run(work, "score", assay, example)
            embedding = run(work, "embed", assay, example)
            assert embedding.columns.tolist() == FUSED + SHARED
            assert np.isfinite(embedding[FUSED].to_numpy()).all()
            if assay == "ITS":
                assert scores.research_score.isna().all()
                assert scores.matched_nonzero_taxa.gt(0).all()
                assert scores.score_status.eq("no_validated_ITS_head").all()
                assert embedding[SHARED].isna().all().all()
                continue

            assert np.isfinite(embedding[SHARED].to_numpy()).all()
            subprocess.run(
                [sys.executable, EXAMPLES / "check_scores.py", work / f"{example}_score.tsv",
                 EXAMPLES / f"{example}_expected.tsv"],
                cwd=work, check=True,
            )
            check_web_transfer(assay)
            sites = run(work, "score", assay, example, "--task", "tumor-site")
            values = sites.filter(regex="^site_weight_")
            assert values.columns.tolist() == ["site_weight_" + label for label in SITES]
            p = values.to_numpy()
            assert ((p >= 0) & (p <= 1)).all()
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)

        genera = run(work, "embed", "WGS", "wgs_genus", "--level", "genus")
        assert genera.columns.tolist() == SHARED
        assert np.isfinite(genera.to_numpy()).all()
        check_web_transfer("wgs_genus")
        its = json.loads(analyze(EXAMPLES / "its.tsv", "ITS", "embed", "auto"))
        assert set(its["files"]) == {"coverage", "embeddings"}
        assert "research_score" not in its["files"]["coverage"]

    print("PASS weight checksums, three assays, site weights, genus-only WGS and web exports")


if __name__ == "__main__":
    main()
