#!/usr/bin/env python3
"""
OncoBiome-Bench: Standardized Zero-Leakage Evaluation Harness.

Evaluates external microbiome foundation models or classifiers on cohort-grouped
binary predictions (sample_id, study, label, score) and compares them against the
official OncoBiomeFM / KrisEncoder v6.1 leaderboard.

Usage:
    python3 oncobiome_bench/evaluate_benchmark.py \
        --predictions my_model_preds.tsv \
        --track zero_crc_crosspipeline \
        --model-name MyModel \
        --out my_model_eval.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

OFFICIAL_LEADERBOARD = {
    "leave_family_out_pancancer": {
        "description": "13 unseen tumor families, 40 study-assay groups (strict Leave-Tumor-Family-Out)",
        "metric": "mean_group_auroc",
        "baselines": {
            "KrisEncoder_v6.1 (128d)": 0.679,
            "RandomForest (genus)": 0.643,
            "30M_WGS_Transformer": 0.617,
            "MGM_pretrained": 0.601,
        },
    },
    "strict_wgs_head_to_head": {
        "description": "4 unseen tumor families, 16 WGS groups (strict matched WGS benchmark)",
        "metric": "mean_group_auroc",
        "baselines": {
            "KrisEncoder_v6.1 (128d)": 0.695,
            "TaxoMFM (retrained)": 0.590,
        },
    },
    "zero_crc_crosspipeline_cmd3": {
        "description": "11 CMD3 MetaPhlAn CRC cohorts (n=1,394) evaluated with 0% CRC training leakage (Leave-Colorectal-Out)",
        "metric": "mean_cohort_auroc",
        "baselines": {
            "KrisEncoder_ZeroCRC (cross-pipeline)": 0.6571,
        },
    },
    "cross_assay_16s_to_wgs": {
        "description": "Zero-shot transfer from 16S-trained head to held-out WGS cohorts",
        "metric": "mean_group_auroc",
        "baselines": {
            "KrisEncoder_noalign+CLR": 0.6857,
            "KrisEncoder_v6.1_cross_v2": 0.6752,
            "RandomForest_179": 0.6674,
            "KrisEncoder_v6.0_raw": 0.5962,
        },
    },
    "noncancer_loso_ibd": {
        "description": "5 CMD3 IBD studies (n=4,628), Leave-One-Study-Out boundary control",
        "metric": "mean_study_auroc_all",
        "baselines": {
            "RandomForest_species": 0.7735,
            "CLR_linear_species": 0.7706,
            "KrisEncoder_128d_frozen": 0.7167,
        },
    },
    "noncancer_loso_t2d": {
        "description": "5 CMD3 T2D studies (n=5,362), Leave-One-Study-Out metabolic domain boundary",
        "metric": "mean_study_auroc_all",
        "baselines": {
            "RandomForest_species": 0.5748,
            "CLR_linear_species": 0.5738,
            "KrisEncoder_128d_frozen": 0.5143,
        },
    },
}


def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return float(arr[0]), float(arr[0])
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser(description="OncoBiome-Bench zero-leakage evaluator")
    ap.add_argument("--predictions", required=True, help="TSV/CSV with columns: sample_id, study, label, score")
    ap.add_argument("--track", default="zero_crc_crosspipeline_cmd3", choices=list(OFFICIAL_LEADERBOARD.keys()))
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

    track_info = OFFICIAL_LEADERBOARD[args.track]
    board = dict(track_info["baselines"])
    board[args.model_name] = round(mean_auroc, 4)
    ranked = sorted(board.items(), key=lambda kv: kv[1], reverse=True)

    result = {
        "model_name": args.model_name,
        "track": args.track,
        "track_description": track_info["description"],
        "n_cohorts": len(per_study),
        "n_samples": int(sum(weights)),
        "mean_auroc": round(mean_auroc, 4),
        "median_auroc": round(median_auroc, 4),
        "sample_weighted_auroc": round(weighted_auroc, 4),
        "cohort_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "leaderboard_rank": [k for k, _ in ranked].index(args.model_name) + 1,
        "leaderboard": [{"model": k, "score": v} for k, v in ranked],
        "per_cohort": per_study,
    }

    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
