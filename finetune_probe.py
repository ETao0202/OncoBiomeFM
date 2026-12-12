"""Train a frozen-embedding probe with optional study-held-out validation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from oncobiome.inference import DEFAULT_RELEASE, run


def fit_probe(input_tsv, assay, labels_tsv, target_col, out_dir, release=DEFAULT_RELEASE,
              orientation="auto", task="auto", group_col=None, space="fused128", n_splits=5,
              mode="linear",epochs=8,rank=4):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc, emb = run(input_tsv, assay, release, orientation)
    labels = pd.read_csv(labels_tsv, dtype=str, sep="\t" if "\t" in Path(labels_tsv).read_text(encoding="utf-8-sig").splitlines()[0] else ",")
    if "sample_id" not in labels.columns:
        labels = labels.rename(columns={labels.columns[0]: "sample_id"})
    labels = labels.set_index("sample_id")
    if labels.index.hasnans or not labels.index.is_unique or (labels.index.str.strip()=="").any():
        raise ValueError("Label file requires unique, nonempty sample IDs.")
    if group_col and group_col not in labels:
        raise ValueError(f"Requested group column is missing: {group_col}")
    if target_col not in labels or n_splits<2:
        raise ValueError("Specify an existing target and at least two splits.")

    prefix = "^shared_" if space == "shared64" else "^z_"
    X_df = emb.filter(regex=prefix)
    common = X_df.index.intersection(labels.index)
    X_df = X_df.loc[common]
    y_raw = labels.loc[common, target_col]
    valid = np.all(np.isfinite(X_df.to_numpy(dtype=float)), axis=1) & y_raw.notna().to_numpy()
    X = X_df.to_numpy(dtype=np.float64)[valid]
    ids = common[valid].to_numpy()
    y_ser = y_raw.iloc[np.flatnonzero(valid)]
    groups = labels.loc[ids, group_col].astype(str).to_numpy() if group_col and group_col in labels.columns else None
    if len(X)<2:
        raise ValueError("At least two scored and labeled samples are required.")
    if groups is not None:
        g=labels.loc[ids,group_col]
        if g.isna().any() or g.str.strip().eq("").any() or g.nunique()<2:
            raise ValueError("Grouped validation requires nonmissing IDs and at least two groups.")

    if task == "auto":
        y_num = pd.to_numeric(y_ser, errors="coerce")
        if y_num.notna().all() and ((y_num % 1 != 0).any() and y_num.nunique()>2 or y_num.nunique()>6):
            task = "regression"
        elif y_ser.nunique() == 2:
            task = "binary"
        else:
            task = "multiclass"

    if groups is not None and len(np.unique(groups)) >= 2:
        k = min(n_splits, len(np.unique(groups)))
        splitter = GroupKFold(n_splits=k).split(X, y_ser, groups)
        cv_mode = f"GroupKFold({k})"
    elif task in ("binary", "multiclass"):
        min_cls = int(y_ser.value_counts().min())
        k = max(2, min(n_splits, min_cls))
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=42).split(X, y_ser.astype(str))
        cv_mode = f"StratifiedKFold({k})"
    else:
        k = max(2, min(n_splits, len(X)))
        splitter = KFold(n_splits=k, shuffle=True, random_state=42).split(X)
        cv_mode = f"KFold({k})"

    splits = list(splitter)
    if task!="regression":
        levels=set(y_ser.astype(str))
        if len(levels)<2 or (task=="binary" and len(levels)!=2):
            raise ValueError("Classification requires the declared number of outcome classes.")
        if any(set(y_ser.iloc[tr].astype(str))!=levels for tr,_ in splits):
            raise ValueError("At least one training fold lacks an outcome class. Review study support.")
    metrics = dict(task=task, space=space, assay=assay, cv=cv_mode, n_samples=int(len(X)))
    if mode in {"lora","full"}:
        if space!="fused128":raise ValueError("Encoder adaptation requires fused128.")
        from oncobiome.adapt_encoder import adapt
        return adapt(input_tsv,assay,release,orientation,ids,y_ser,splits,task,mode,out_dir,metrics,epochs,rank)
    if mode!="linear": raise ValueError("Unknown fitting mode.")
    binding=dict(assay=assay,mode=mode,base_sha256=hashlib.sha256((Path(release)/"inference.npz").read_bytes()).hexdigest())

    if task == "regression":
        y = pd.to_numeric(y_ser, errors="raise").to_numpy(dtype=np.float64)
        oof = np.full(len(y), np.nan)
        alphas = np.logspace(1, 6, 16)
        chosen_alphas = []
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            Xs, Ts = sc.transform(X[tr]), sc.transform(X[te])
            med = float(np.median(y[tr]))
            yc = y[tr] - med
            # Inner CV for alpha
            best_a, best_mae = alphas[-1], np.inf
            inner_k = min(3, len(np.unique(groups[tr])) if groups is not None else len(tr))
            if inner_k >= 2:
                isp = (GroupKFold(n_splits=inner_k).split(Xs, yc, groups[tr])
                       if groups is not None and len(np.unique(groups[tr])) >= 2
                       else KFold(n_splits=inner_k, shuffle=True, random_state=42).split(Xs))
                isp = list(isp)
                inner=[]
                for it,va in isp:
                    inner_scale=StandardScaler().fit(X[tr][it])
                    inner.append((inner_scale.transform(X[tr][it]),y[tr][it],inner_scale.transform(X[tr][va]),y[tr][va]))
                for a in alphas:
                    maes = [mean_absolute_error(yv,Ridge(alpha=float(a),solver="lsqr").fit(xt,yt).predict(xv))
                            for xt,yt,xv,yv in inner]
                    if np.mean(maes) < best_mae:
                        best_mae, best_a = float(np.mean(maes)), float(a)
            chosen_alphas.append(best_a)
            oof[te] = Ridge(alpha=best_a, solver="lsqr").fit(Xs, yc).predict(Ts) + med
        metrics["MAE"] = float(mean_absolute_error(y, oof))
        metrics["R2"] = float(r2_score(y, oof))
        metrics["Spearman"] = float(spearmanr(y, oof).statistic) if np.std(oof) > 0 else float("nan")
        pd.DataFrame({"sample_id": ids, "y_true": y, "y_pred": oof}).to_csv(out_dir / "oof_predictions.tsv", sep="\t", index=False)
        # Fit final full head
        sc_full = StandardScaler().fit(X)
        med_full = float(np.median(y))
        final_a = float(np.median(chosen_alphas))
        final_m = Ridge(alpha=final_a, solver="lsqr").fit(sc_full.transform(X), y - med_full)
        np.savez(out_dir / "trained_head.npz", **binding, task=task, space=space, mean=sc_full.mean_, scale=sc_full.scale_,
                 coef=final_m.coef_, intercept=float(final_m.intercept_ + med_full), alpha=final_a)
    else:
        classes = sorted(y_ser.astype(str).unique().tolist())
        y_str = y_ser.astype(str).to_numpy()
        oof_prob = np.full((len(y_str), len(classes)), np.nan)
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced", random_state=42)
            clf.fit(sc.transform(X[tr]), y_str[tr])
            probs = clf.predict_proba(sc.transform(X[te]))
            for j, c in enumerate(clf.classes_):
                oof_prob[te, classes.index(c)] = probs[:, j]
        pred_cls = np.asarray(classes)[np.nanargmax(oof_prob, axis=1)]
        metrics["macro_F1"] = float(f1_score(y_str, pred_cls, average="macro", zero_division=0))
        if len(classes) == 2:
            pos = classes[1]
            y_bin = (y_str == pos).astype(int)
            metrics["positive_class"] = pos
            metrics["AUROC"] = float(roc_auc_score(y_bin, oof_prob[:, 1]))
            metrics["AP"] = float(average_precision_score(y_bin, oof_prob[:, 1]))
        pred_df = pd.DataFrame({"sample_id": ids, "y_true": y_str, "y_pred": pred_cls})
        for j, c in enumerate(classes):
            pred_df[f"prob_{c}"] = oof_prob[:, j]
        pred_df.to_csv(out_dir / "oof_predictions.tsv", sep="\t", index=False)
        sc_full = StandardScaler().fit(X)
        final_clf = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced", random_state=42).fit(sc_full.transform(X), y_str)
        np.savez(out_dir / "trained_head.npz", **binding, task=task, space=space, classes=np.asarray(final_clf.classes_,dtype=str),
                 mean=sc_full.mean_, scale=sc_full.scale_, coef=final_clf.coef_, intercept=final_clf.intercept_)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--assay", choices=["WGS", "16S","ITS"], required=True)
    p.add_argument("--mode",choices=["linear","lora","full"],default="linear")
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--labels", type=Path, required=True, help="TSV/CSV with sample_id and target column.")
    p.add_argument("--target", required=True, help="Target column name in labels file.")
    p.add_argument("--group", default=None, help="Optional study/batch column for GroupKFold.")
    p.add_argument("--task", choices=["auto", "binary", "multiclass", "regression"], default="auto")
    p.add_argument("--space", choices=["fused128", "shared64"], default="fused128")
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    axis = p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows", dest="orientation", action="store_const", const="rows")
    axis.add_argument("--taxa-in-columns", dest="orientation", action="store_const", const="columns")
    p.set_defaults(orientation="auto")
    a = p.parse_args()
    m = fit_probe(a.input, a.assay, a.labels, a.target, a.out_dir, a.release,
                  a.orientation, a.task, a.group, a.space, a.splits,a.mode,a.epochs,a.rank)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
