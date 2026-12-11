"""Paired model evaluation on the exact observations of a registered binary task."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


KEY = ["fold", "cell", "sample_id"]
METRICS = {"AUROC": roc_auc_score, "AP": average_precision_score}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path, columns):
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not set(columns).issubset(d.columns):
        raise ValueError(f"{path.name} requires {columns}")
    d = d.loc[:, columns]
    if d.empty or any(d[c].str.strip().eq("").any() for c in columns):
        raise ValueError(f"Empty records in {path.name}")
    if d.duplicated(KEY).any():
        raise ValueError(f"Duplicate prediction or manifest key in {path.name}")
    return d


def evaluate(track_path, prediction_paths, reference):
    track = json.loads(track_path.read_text())
    manifest = track_path.parent / track["manifest"]
    if digest(manifest) != track["manifest_sha256"]:
        raise ValueError("Manifest differs from the registered digest")
    d = read_table(manifest, KEY + ["linked_group", "label"])
    if not d.label.isin(["0", "1"]).all():
        raise ValueError("Manifest requires binary labels 0 and 1")
    if d.groupby(["fold", "cell"]).linked_group.nunique().gt(1).any():
        raise ValueError("One evaluation cell spans multiple linked groups")
    if len(prediction_paths) < 2 or reference not in prediction_paths:
        raise ValueError("Provide a named reference and at least one comparator")
    if set(prediction_paths) & set(d.columns):
        raise ValueError("Model name conflicts with a manifest field")
    d = d.set_index(KEY)
    for name, path in prediction_paths.items():
        p = read_table(path, KEY + ["score"]).set_index(KEY).score
        if len(d) != len(p) or not d.index.isin(p.index).all():
            raise ValueError(f"{name} has missing or extra prediction keys")
        d[name] = pd.to_numeric(p.reindex(d.index), errors="raise")
        if not np.isfinite(d[name]).all():
            raise ValueError(f"{name} has a non-finite prediction")
    d = d.reset_index()
    cells, excluded = [], []
    for (fold, cell, group), sub in d.groupby(["fold", "cell", "linked_group"], sort=True):
        counts = dict(n=len(sub), n_case=int(sub.label.eq("1").sum()))
        info = dict(fold=fold, cell=cell, linked_group=group, **counts)
        if sub.label.nunique() != 2:
            excluded.append(dict(**info, reason="single class"))
            continue
        y = sub.label.eq("1").to_numpy()
        for name in prediction_paths:
            cells.append(dict(**info, model=name, **{
                metric: float(fn(y, sub[name])) for metric, fn in METRICS.items()}))
    if not cells:
        raise ValueError("No evaluation cell has both classes")
    scores = pd.DataFrame(cells)
    paired = []
    for metric in METRICS:
        means = scores.pivot(index=["linked_group", "fold", "cell"], columns="model", values=metric)
        groups = means.groupby(level="linked_group").mean()
        rng = np.random.default_rng(track["bootstrap_seed"])
        if len(groups) > 1:
            draws = rng.integers(len(groups), size=(10000, len(groups)))
        for name in prediction_paths:
            if name == reference:
                continue
            diff = (groups[reference] - groups[name]).to_numpy()
            ci = ([float(v) for v in np.quantile(diff[draws].mean(1), [.025, .975])]
                  if len(groups) > 1 else None)
            paired.append(dict(metric=metric, reference=reference, comparator=name,
                reference_mean=float(groups[reference].mean()), comparator_mean=float(groups[name].mean()),
                reference_minus_comparator=float(diff.mean()), linked_group_95ci=ci,
                linked_groups=len(groups)))
    return dict(track=track["name"], manifest_sha256=track["manifest_sha256"],
                bootstrap_seed=track["bootstrap_seed"], predictions_sha256={k:digest(p) for k,p in prediction_paths.items()},
                manifest_rows=len(d), excluded_cells=excluded, per_cell=cells, paired=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--predictions", nargs=2, action="append", required=True, metavar=("MODEL", "TSV"))
    p.add_argument("--reference", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    inputs = {name:Path(path) for name,path in a.predictions}
    if len(inputs) != len(a.predictions):
        p.error("Choose distinct model names")
    out = evaluate(a.track, inputs, a.reference)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
