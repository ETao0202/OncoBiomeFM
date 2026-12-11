#!/usr/bin/env python3
"""
OncoBiomeFM Longitudinal & Intervention Trajectory Modeling CLI.

Projects paired pre/post or longitudinal fecal microbiome samples (e.g., FMT,
antibiotics, dietary intervention, or immune checkpoint blockade) into the
frozen 128-dimensional OncoBiomeFM latent space and computes per-subject:
  - Latent displacement norm ||z(t1) - z(t0)||_2 and cosine distance
  - Pan-cancer / mucosal-dysbiosis axis shift delta_score = score(t1) - score(t0)
  - Paired Wilcoxon signed-rank test (pre vs post) and optional between-group
    Mann-Whitney U test (e.g., Responder vs Non-Responder, FMT vs Placebo).
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu


def main():
    ap = argparse.ArgumentParser(description="Longitudinal & intervention trajectory analysis in OncoBiomeFM 128d space")
    ap.add_argument("--embeddings", required=True, help="TSV/CSV with sample_id and 128d embedding columns (plus optional score column)")
    ap.add_argument("--metadata", required=True, help="TSV/CSV with sample_id, subject_id, timepoint, optional group")
    ap.add_argument("--score-col", default="score", help="Dysbiosis/risk score column (in embeddings or metadata)")
    ap.add_argument("--group-col", default=None, help="Optional intervention/response group column for between-group comparison")
    ap.add_argument("--out-tsv", required=True, help="Per-subject paired trajectory output TSV")
    ap.add_argument("--out-json", default=None, help="Optional summary JSON output")
    args = ap.parse_args()

    sep_e = "\t" if str(args.embeddings).endswith(".tsv") else ","
    sep_m = "\t" if str(args.metadata).endswith(".tsv") else ","
    emb = pd.read_csv(args.embeddings, sep=sep_e)
    meta = pd.read_csv(args.metadata, sep=sep_m)

    df = meta.merge(emb, on="sample_id", how="inner").replace([np.inf, -np.inf], np.nan)
    emb_cols = [c for c in emb.columns if c not in {"sample_id", args.score_col} and pd.api.types.is_numeric_dtype(emb[c])]
    if not emb_cols:
        raise ValueError("No numeric embedding columns found.")

    rows = []
    for subj, g in df.groupby("subject_id"):
        g = g.sort_values("timepoint")
        if len(g) < 2:
            continue
        r0, r1 = g.iloc[0], g.iloc[-1]
        z0 = r0[emb_cols].to_numpy(dtype=float)
        z1 = r1[emb_cols].to_numpy(dtype=float)
        dz = z1 - z0
        l2 = float(np.linalg.norm(dz))
        denom = (np.linalg.norm(z0) * np.linalg.norm(z1)) + 1e-12
        cos_dist = float(1.0 - np.dot(z0, z1) / denom)
        rec = {
            "subject_id": str(subj),
            "t0": r0["timepoint"],
            "t1": r1["timepoint"],
            "n_timepoints": int(len(g)),
            "latent_l2_shift": l2,
            "latent_cosine_distance": cos_dist,
        }
        if args.score_col in df.columns:
            s0, s1 = float(r0[args.score_col]), float(r1[args.score_col])
            rec["score_t0"] = s0
            rec["score_t1"] = s1
            rec["delta_score"] = s1 - s0
        if args.group_col and args.group_col in df.columns:
            rec["group"] = str(r0[args.group_col])
        rows.append(rec)

    res = pd.DataFrame(rows)
    if res.empty:
        raise ValueError("No subjects with >= 2 timepoints found.")

    Path(args.out_tsv).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_tsv, sep="\t", index=False)

    summary = {
        "n_paired_subjects": int(len(res)),
        "mean_latent_l2_shift": round(float(res["latent_l2_shift"].mean()), 4),
        "median_latent_l2_shift": round(float(res["latent_l2_shift"].median()), 4),
        "mean_cosine_distance": round(float(res["latent_cosine_distance"].mean()), 4),
    }
    if "delta_score" in res.columns:
        ds = res["delta_score"].to_numpy(dtype=float)
        summary["mean_delta_score"] = round(float(np.mean(ds)), 4)
        summary["median_delta_score"] = round(float(np.median(ds)), 4)
        summary["pct_decreased_dysbiosis"] = round(float(np.mean(ds < 0) * 100.0), 2)
        if np.any(ds != 0):
            stat, p = wilcoxon(ds)
            summary["wilcoxon_stat"] = float(stat)
            summary["wilcoxon_pvalue"] = float(f"{p:.4e}")
        if args.group_col and "group" in res.columns and res["group"].nunique() == 2:
            groups = sorted(res["group"].unique())
            g0 = res.loc[res["group"] == groups[0], "delta_score"].to_numpy()
            g1 = res.loc[res["group"] == groups[1], "delta_score"].to_numpy()
            u_stat, u_p = mannwhitneyu(g0, g1, alternative="two-sided")
            summary["group_comparison"] = {
                "group_0": groups[0],
                "group_1": groups[1],
                "mean_delta_group_0": round(float(np.mean(g0)), 4),
                "mean_delta_group_1": round(float(np.mean(g1)), 4),
                "mannwhitney_u": float(u_stat),
                "mannwhitney_pvalue": float(f"{u_p:.4e}"),
            }

    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
