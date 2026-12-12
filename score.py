"""Apply a frozen research model to a fecal abundance table."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from oncobiome.inference import run, DEFAULT_RELEASE
from oncobiome.profiles import prepare


def project_shared_cpu(x, schema):
    g = np.zeros((len(x), len(schema["groups"])), dtype=np.float32)
    for mapping in schema["maps"]:
        ids = np.asarray(mapping)
        ok = ids >= 0
        np.add.at(g.T, ids[ok], x[:, ok].T)
    a = g[:, schema["shared"]]
    return a / np.maximum(a.sum(1, keepdims=True), 1e-10)


def score(input_tsv, assay, release=DEFAULT_RELEASE, orientation="auto",
          source_assay=None, space="auto", attributions=None, top_k=20):
    release = Path(release)
    if assay == "ITS":
        if source_assay is not None or space != "auto" or attributions is not None:
            raise ValueError("ITS supports representation and coverage export only.")
        return run(input_tsv, assay, release, orientation)[0]
    results, emb = run(input_tsv, assay, release, orientation)
    source = source_assay or assay
    if source not in {"WGS", "16S"}:
        raise ValueError("Choose WGS or 16S as the training assay.")
    if space == "auto":
        space = "cross_v2" if source != assay else "fused128"
    original = (source_assay is None or source == assay) and space == "fused128"
    if original and attributions is None:
        return results
    if space not in {"fused128", "shared64", "cross_v2"} or top_k < 1:
        raise ValueError("Invalid representation or top_k.")

    extra_path = release / "transfer_heads.npz"
    if not extra_path.is_file():
        raise ValueError("This mode requires transfer_heads.npz in the v6 release directory.")
    schema_bytes = (release / "schema.json").read_bytes()
    schema = json.loads(schema_bytes)
    with np.load(extra_path, allow_pickle=False) as f:
        pack = dict(f)
    if str(pack["encoder_sha256"]) != hashlib.sha256((release / "inference.npz").read_bytes()).hexdigest():
        raise ValueError("Transfer head package and encoder differ.")

    valid = results.matched_nonzero_taxa.to_numpy() > 0
    if source != assay or space in {"shared64", "cross_v2"}:
        shared_mat = emb.filter(regex="^shared_").to_numpy()
        valid &= np.linalg.norm(shared_mat, axis=1) > 1e-9

    if space == "cross_v2":
        if f"{source}_cross_v2_coef" not in pack:
            raise ValueError("transfer_heads.npz does not contain cross_v2 keys; upgrade weights first.")
        x, _, _ = prepare(input_tsv, assay, schema, orientation)
        panel = project_shared_cpu(x, schema)
        clr = np.log(panel + 1e-6)
        clr -= clr.mean(1, keepdims=True)
        shared_mat = emb.filter(regex="^shared_").to_numpy()
        # Apply target-assay AssayNorm standardization fit on unlabeled training distribution
        Xs = (shared_mat - pack[f"{assay}_shared_mu"]) / pack[f"{assay}_shared_sd"]
        Xc = (clr - pack[f"{assay}_clr_mu"]) / pack[f"{assay}_clr_sd"]
        mat = np.hstack([Xs, Xc])
        coef = pack[f"{source}_cross_v2_coef"]
        intercept = float(pack[f"{source}_cross_v2_intercept"].item())
        scores = np.full(len(results), np.nan)
        scores[valid] = expit(mat[valid] @ coef + intercept)
        results["research_score"] = scores
    else:
        prefix = source + "_" + space
        coef, intercept = pack[prefix + "_coef"], float(pack[prefix + "_intercept"].item())
        if original:
            with np.load(release / "inference.npz") as f:
                coef = (f[source + "_coef"] / f[source + "_scale"]).ravel()
                intercept = float(np.asarray(f[source + "_intercept"]).item() - coef @ f[source + "_mean"])
        mat = emb.filter(regex="^shared_" if space == "shared64" else "^z_").to_numpy()
        if not original:
            scores = np.full(len(results), np.nan)
            scores[valid] = expit(mat[valid] @ coef + intercept)
            results["research_score"] = scores

    results["head_source_assay"] = source
    results["input_assay"] = assay
    results["representation"] = space

    if attributions is not None:
        if space == "cross_v2":
            from oncobiome.hybrid_attribution import write_explanations
            with np.load(release / "inference.npz", allow_pickle=False) as weights:
                write_explanations(panel, schema, dict(weights), pack, assay, source,
                                   mat @ coef + intercept, results.index, valid, top_k, attributions)
            return results
        attr_space, attr_coef, attr_intercept = space, coef, intercept
        import torch
        from oncobiome.attribution import explain, names
        from oncobiome.v6_model import KrisEncoder
        x, flags, _ = prepare(input_tsv, assay, schema, orientation)
        model = KrisEncoder(schema).eval().requires_grad_(False)
        with np.load(release / "inference.npz") as f:
            state = model.state_dict()
            required = {k for k in state if k == "idf" or k.startswith(("native.", "lineage.", "shared_net.", "fusion."))}
            if not required.issubset(f.files):
                raise ValueError("Missing encoder parameters.")
            for k in required:
                state[k] = torch.tensor(f[k])
            model.load_state_dict(state, strict=True)
        refs = {}
        for key in pack["reference_flags"]:
            tag = "".join(map(str, key.tolist()))
            refs[tuple(key.tolist())] = [torch.tensor(pack["ref_" + tag + "_" + str(j)]) for j in range(7)]
        labels = np.asarray(names(schema))
        rows = []
        ids = np.flatnonzero(valid)
        for lo in range(0, len(ids), 48):
            ii = ids[lo:lo + 48]
            ig, logits, bg, err, fallback = explain(
                model, torch.from_numpy(x[ii]), torch.from_numpy(flags[ii]), refs,
                torch.tensor(attr_coef, dtype=torch.float32), attr_intercept, space=attr_space,
            )
            if space != "cross_v2":
                if np.max(np.abs(expit(logits) - results.research_score.to_numpy()[ii])) > 1e-4 or np.max(np.abs(err)) > 0.01:
                    raise ValueError("Attribution logit reconstruction failed.")
            for j, i in enumerate(ii):
                order = np.argsort(-np.abs(ig[j]))[:top_k]
                for rank, n in enumerate(order, 1):
                    rows.append((results.index[i], rank, labels[n], ig[j, n], bg[j], logits[j], err[j], bool(fallback[j])))
        pd.DataFrame(rows, columns=[
            "sample_id", "rank", "feature", "signed_logit_contribution",
            "reference_logit", "model_logit", "all_features_residual", "fallback_reference"
        ]).to_csv(attributions, sep="\t", index=False)
    return results


def arguments(description, scoring=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--assay", choices=["WGS", "16S", "ITS"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    p.add_argument("--level",choices=["auto","species","genus"],default="auto")
    axis = p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows", dest="orientation", action="store_const", const="rows")
    axis.add_argument("--taxa-in-columns", dest="orientation", action="store_const", const="columns")
    p.set_defaults(orientation="auto")
    if scoring:
        p.add_argument("--task", choices=["tumor-control", "tumor-site"], default="tumor-control")
        p.add_argument("--source-assay", choices=["WGS", "16S"], help="Assay used to train the source-only research head.")
        p.add_argument("--space", choices=["auto", "fused128", "shared64", "cross_v2"], default="auto")
        p.add_argument("--attributions", type=Path, help="Export taxon contributions. Native integrated gradients require PyTorch.")
        p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


if __name__ == "__main__":
    a = arguments(__doc__, scoring=True)
    from oncobiome.entrypoints import scores
    scores(a).to_csv(a.out, sep="\t", na_rep="NA")
