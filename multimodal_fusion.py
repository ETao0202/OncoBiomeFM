#!/usr/bin/env python3
"""
OncoBiomeFM Multimodal & Clinical Joint Modeling CLI.

Combines frozen 128-dimensional OncoBiomeFM microbiome embeddings with clinical,
demographic, immune, or metabolomic covariates under leak-free cross-validation
(GroupKFold by study when study column is provided, else StratifiedKFold).

Outputs:
  1. Clinical-only AUROC
  2. Microbiome-128d-only AUROC
  3. Joint Multimodal Fusion AUROC & paired bootstrap delta-AUROC 95% CI
  4. Confounder-adjusted Odds Ratio (aOR, 95% CI, Wald p-value) of the
     out-of-fold standardized microbiome risk score controlling for clinical covariates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import statsmodels.api as sm


def build_clinical_preprocessor(df_clin):
    num_cols = [c for c in df_clin.columns if pd.api.types.is_numeric_dtype(df_clin[c])]
    cat_cols = [c for c in df_clin.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append((
            "num",
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
            num_cols,
        ))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers)


def paired_bootstrap_delta_auc(y, p_base, p_joint, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], p_joint[idx]) - roc_auc_score(y[idx], p_base[idx]))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main():
    ap = argparse.ArgumentParser(description="Multimodal fusion of frozen OncoBiomeFM 128d embeddings + clinical covariates")
    ap.add_argument("--embeddings", required=True, help="TSV/CSV with sample_id and embedding columns (e.g. z0..z127 or emb_0..emb_127)")
    ap.add_argument("--clinical", required=True, help="TSV/CSV with sample_id, label, optional study, and clinical feature columns")
    ap.add_argument("--clinical-cols", required=True, help="Comma-separated list of clinical/multimodal covariate columns")
    ap.add_argument("--study-col", default=None, help="Optional study/cohort column for GroupKFold (leave-study-group-out)")
    ap.add_argument("--label-col", default="label", help="Binary 0/1 outcome column name")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    sep_e = "\t" if str(args.embeddings).endswith(".tsv") else ","
    sep_c = "\t" if str(args.clinical).endswith(".tsv") else ","
    emb = pd.read_csv(args.embeddings, sep=sep_e)
    clin = pd.read_csv(args.clinical, sep=sep_c)

    emb_cols = [c for c in emb.columns if c != "sample_id" and pd.api.types.is_numeric_dtype(emb[c])]
    clin_cols = [c.strip() for c in args.clinical_cols.split(",") if c.strip()]
    df = clin.merge(emb[["sample_id"] + emb_cols], on="sample_id", how="inner").replace([np.inf, -np.inf], np.nan).dropna(subset=[args.label_col] + emb_cols).reset_index(drop=True)

    y = df[args.label_col].astype(int).to_numpy()
    X_emb = df[emb_cols].to_numpy(dtype=float)
    X_clin_df = df[clin_cols].copy()

    if args.study_col and args.study_col in df.columns and df[args.study_col].nunique() >= 2:
        n_splits = min(args.n_splits, int(df[args.study_col].nunique()))
        splitter = GroupKFold(n_splits=n_splits).split(X_emb, y, groups=df[args.study_col].astype(str))
        cv_mode = f"GroupKFold(n_splits={n_splits}, group={args.study_col})"
    else:
        splitter = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42).split(X_emb, y)
        cv_mode = f"StratifiedKFold(n_splits={args.n_splits})"

    oof_clin = np.zeros(len(df), dtype=float)
    oof_emb = np.zeros(len(df), dtype=float)
    oof_joint = np.zeros(len(df), dtype=float)

    for tr, te in splitter:
        if len(np.unique(y[tr])) < 2:
            continue
        pre = build_clinical_preprocessor(X_clin_df.iloc[tr])
        Xc_tr = pre.fit_transform(X_clin_df.iloc[tr])
        Xc_te = pre.transform(X_clin_df.iloc[te])

        sc_e = StandardScaler()
        Xe_tr = sc_e.fit_transform(X_emb[tr])
        Xe_te = sc_e.transform(X_emb[te])

        m_c = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        m_c.fit(Xc_tr, y[tr])
        oof_clin[te] = m_c.predict_proba(Xc_te)[:, 1]

        m_e = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
        m_e.fit(Xe_tr, y[tr])
        oof_emb[te] = m_e.predict_proba(Xe_te)[:, 1]

        # Late + standardized logit fusion prevents high-dim embedding from drowning low-dim clinical vars
        eps = 1e-6
        logit_e_tr = np.log(np.clip(m_e.predict_proba(Xe_tr)[:, 1], eps, 1 - eps) / np.clip(1 - m_e.predict_proba(Xe_tr)[:, 1], eps, 1 - eps))
        logit_e_te = np.log(np.clip(oof_emb[te], eps, 1 - eps) / np.clip(1 - oof_emb[te], eps, 1 - eps))
        Xj_tr = np.column_stack([Xc_tr, (logit_e_tr - logit_e_tr.mean()) / (logit_e_tr.std() + 1e-8)])
        Xj_te = np.column_stack([Xc_te, (logit_e_te - logit_e_tr.mean()) / (logit_e_tr.std() + 1e-8)])
        m_j = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        m_j.fit(Xj_tr, y[tr])
        oof_joint[te] = m_j.predict_proba(Xj_te)[:, 1]

    auc_clin = float(roc_auc_score(y, oof_clin))
    auc_emb = float(roc_auc_score(y, oof_emb))
    auc_joint = float(roc_auc_score(y, oof_joint))
    ci_lo, ci_hi = paired_bootstrap_delta_auc(y, oof_clin, oof_joint)

    # Confounder-adjusted Odds Ratio of standardized out-of-fold microbiome score
    pre_full = build_clinical_preprocessor(X_clin_df)
    Xc_full = pre_full.fit_transform(X_clin_df)
    z_mb = (oof_emb - oof_emb.mean()) / (oof_emb.std() + 1e-8)
    X_glm = sm.add_constant(np.column_stack([z_mb, Xc_full]))
    try:
        glm = sm.Logit(y, X_glm).fit(disp=False, method="bfgs", maxiter=200)
        beta = float(glm.params[1])
        se = float(glm.bse[1])
        aor = float(np.exp(beta))
        aor_lo = float(np.exp(beta - 1.96 * se))
        aor_hi = float(np.exp(beta + 1.96 * se))
        pval = float(2 * (1 - norm.cdf(abs(beta / se)))) if se > 0 else float("nan")
    except Exception:
        aor = aor_lo = aor_hi = pval = float("nan")

    out = {
        "n_samples": int(len(df)),
        "n_cases": int(y.sum()),
        "n_controls": int((y == 0).sum()),
        "cv_mode": cv_mode,
        "clinical_cols": clin_cols,
        "n_embedding_dims": len(emb_cols),
        "auroc_clinical_only": round(auc_clin, 4),
        "auroc_microbiome_128d_only": round(auc_emb, 4),
        "auroc_multimodal_joint": round(auc_joint, 4),
        "delta_auroc_vs_clinical": round(auc_joint - auc_clin, 4),
        "delta_auroc_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "adjusted_OR_per_SD_microbiome": round(aor, 4),
        "adjusted_OR_95ci": [round(aor_lo, 4), round(aor_hi, 4)],
        "adjusted_OR_pvalue": float(f"{pval:.3e}") if np.isfinite(pval) else None,
    }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
