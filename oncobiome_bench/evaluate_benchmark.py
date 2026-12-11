"""Summarize submitted predictions by study. Use compare_registered.py for paired comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return float(arr[0]), float(arr[0])
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, help="TSV/CSV with columns: sample_id, study, label, score")
    ap.add_argument("--track", default="user_cohorts", help="User-supplied track label")
    ap.add_argument("--model-name", default="ExternalModel")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    sep = "\t" if str(args.predictions).endswith(".tsv") else ","
    df = pd.read_csv(args.predictions, sep=sep)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["study", "label", "score"]).reset_index(drop=True)
    required = {"sample_id", "study", "label", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    per_study = []
    for study, g in df.groupby("study"):
        y = g["label"].astype(int).to_numpy()
        s = g["score"].astype(float).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        per_study.append({
            "study": str(study),
            "n_samples": int(len(g)),
            "n_cases": int(y.sum()),
            "n_controls": int((y == 0).sum()),
            "auroc": float(roc_auc_score(y, s)),
            "ap": float(average_precision_score(y, s)),
        })

    if not per_study:
        raise ValueError("No valid cohorts with both cases and controls found.")

    aurocs = [r["auroc"] for r in per_study]
    weights = [r["n_samples"] for r in per_study]
    mean_auroc = float(np.mean(aurocs))
    median_auroc = float(np.median(aurocs))
    weighted_auroc = float(np.average(aurocs, weights=weights))
    ci_lo, ci_hi = bootstrap_ci(aurocs)

    result = {
        "model_name": args.model_name,
        "track": args.track,
        "evaluation": "Descriptive metrics for submitted cohorts",
        "n_cohorts": len(per_study),
        "n_samples": int(sum(weights)),
        "mean_auroc": round(mean_auroc, 4),
        "median_auroc": round(median_auroc, 4),
        "sample_weighted_auroc": round(weighted_auroc, 4),
        "cohort_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "per_cohort": per_study,
    }

    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
