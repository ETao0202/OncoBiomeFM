"""Score a fecal abundance profile with an assay-specific or cross-assay classifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from inference import DEFAULT_RELEASE, run
from profiles import prepare


def write_attributions(input_tsv, assay, orientation, release, pack, coef, intercept,
                       space, results, valid, top_k, destination):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Signed attributions require PyTorch. Run: python -m pip install torch") from exc
    from attribution import explain, names
    from v6_model import KrisEncoder

    schema = json.loads((release / "schema.json").read_bytes())
    x, flags, _ = prepare(input_tsv, assay, schema, orientation)
    model = KrisEncoder(schema).eval().requires_grad_(False)
    state = model.state_dict()
    layers = ("native.", "lineage.", "shared_net.", "fusion.")
    with np.load(release / "inference.npz", allow_pickle=False) as weights:
        for key in state:
            if key == "idf" or key.startswith(layers):
                state[key] = torch.from_numpy(weights[key])
    model.load_state_dict(state)

    references = {}
    for pattern in pack["reference_flags"]:
        tag = "".join(map(str, pattern.tolist()))
        references[tuple(pattern)] = [torch.from_numpy(pack[f"ref_{tag}_{i}"]) for i in range(7)]
    labels = np.asarray(names(schema))
    ids = np.flatnonzero(valid)
    score_values = results.research_score.to_numpy()
    rows = []
    coef = torch.as_tensor(coef, dtype=torch.float32)
    for start in range(0, len(ids), 48):
        batch = ids[start:start + 48]
        ig, logits, bg, residual, fallback = explain(
            model, torch.from_numpy(x[batch]), torch.from_numpy(flags[batch]),
            references, coef, intercept, space=space,
        )
        if (not np.allclose(expit(logits), score_values[batch], atol=1e-4, rtol=0)
                or not np.all(np.abs(residual) <= .01)):
            raise ValueError("Attribution logit reconstruction failed.")
        for j, sample in enumerate(batch):
            features = np.argsort(-np.abs(ig[j]), kind="stable")[:top_k]
            for rank, feature in enumerate(features, start=1):
                rows.append((results.index[sample], rank, labels[feature], ig[j, feature],
                             bg[j], logits[j], residual[j], bool(fallback[j])))
    columns = ["sample_id", "rank", "feature", "signed_logit_contribution",
               "reference_logit", "model_logit", "all_features_residual", "fallback_reference"]
    pd.DataFrame(rows, columns=columns).to_csv(destination, sep="\t", index=False)


def score(input_tsv, assay, release=DEFAULT_RELEASE, orientation="auto", source_assay=None,
          space="fused128", attributions=None, top_k=20):
    release = Path(release)
    source = source_assay or assay
    if source not in {"WGS", "16S"} or space not in {"fused128", "shared64"}:
        raise ValueError("Choose WGS or 16S and fused128 or shared64.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    results, embeddings = run(input_tsv, assay, release, orientation)
    original = source_assay is None and space == "fused128"
    if original and attributions is None:
        return results

    path = release / "transfer_heads.npz"
    if not path.is_file() or not (release / "inference.npz").is_file():
        raise ValueError("Transfer and attribution require the portable v1.1 weights directory.")
    with np.load(path, allow_pickle=False) as data:
        pack = dict(data)
    encoder_hash = hashlib.sha256((release / "inference.npz").read_bytes()).hexdigest()
    if str(pack["encoder_sha256"]) != encoder_hash:
        raise ValueError("Transfer heads and encoder do not match.")

    valid = results.matched_nonzero_taxa.to_numpy() > 0
    if original:
        with np.load(release / "inference.npz", allow_pickle=False) as weights:
            coef = (weights[source + "_coef"] / weights[source + "_scale"]).ravel()
            intercept = float((weights[source + "_intercept"] - coef @ weights[source + "_mean"]).item())
    else:
        prefix = f"{source}_{space}"
        coef = pack[prefix + "_coef"]
        intercept = float(pack[prefix + "_intercept"].item())
        shared = embeddings.filter(regex="^shared_").to_numpy()
        if source != assay or space == "shared64":
            valid &= np.linalg.norm(shared, axis=1) > 1e-9
        matrix = shared if space == "shared64" else embeddings.filter(regex="^z_").to_numpy()
        scores = np.full(len(results), np.nan)
        scores[valid] = expit(matrix[valid] @ coef + intercept)
        results["research_score"] = scores

    results["head_source_assay"] = source
    results["input_assay"] = assay
    results["representation"] = space
    if attributions is not None:
        write_attributions(input_tsv, assay, orientation, release, pack, coef, intercept,
                           space, results, valid, top_k, attributions)
    return results


def arguments(description, scoring=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--assay", choices=["WGS", "16S"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    axis = p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows", dest="orientation", action="store_const", const="rows")
    axis.add_argument("--taxa-in-columns", dest="orientation", action="store_const", const="columns")
    p.set_defaults(orientation="auto")
    if scoring:
        p.add_argument("--source-assay", choices=["WGS", "16S"], help="Assay used to train the classifier.")
        p.add_argument("--space", choices=["fused128", "shared64"], default="fused128")
        p.add_argument("--attributions", type=Path, help="Write signed contributions to this TSV (requires PyTorch).")
        p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


if __name__ == "__main__":
    a = arguments(__doc__, scoring=True)
    if a.attributions and a.attributions.resolve() in {a.out.resolve(), a.input.resolve()}:
        raise SystemExit("Choose a separate path for the attribution TSV.")
    scores = score(a.input, a.assay, a.release, a.orientation,
                   a.source_assay, a.space, a.attributions, a.top_k)
    scores.to_csv(a.out, sep="\t", na_rep="NA")
