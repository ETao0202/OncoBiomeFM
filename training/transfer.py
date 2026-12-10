"""Train the same Kris encoder anew with each target disease family and its studies omitted."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from atlas import OUT, PANEL, SITES, V6, read
from v6_train import flags, run

MIN_N = 10
ASSAYS = ["WGS", "16S", "ITS"]


def panel_schema(taxa):
    groups = {}
    maps = []
    for rank in ["genus","family","order"]:
        mapping = []
        for kingdom, name in zip(taxa.kingdom, taxa[rank]):
            key = f"{kingdom}|{rank}|{name}"
            mapping.append(groups.setdefault(key, len(groups)) if name else -1)
        maps.append(mapping)
    genus = np.array(maps[0])
    shared = set(genus[taxa.assay.eq("16S")]) & set(genus[taxa.assay.eq("WGS") & taxa.kingdom.eq("B")])
    return dict(names=taxa.name.tolist(), assays=ASSAYS, feature_assay=[ASSAYS.index(a) for a in taxa.assay],
                kingdom=taxa.kingdom.map({"B":1,"F":2}).tolist(), groups=list(groups), maps=maps,
                shared=sorted(int(i) for i in shared if i >= 0))


def build_fold(m, target, out, excluded_clusters=None):
    sources = read(OUT / "site_clusters.tsv")
    # Unspecified neoplasms can overlap the target anatomically.
    excluded = set(sources.loc[sources.site.isin([target,"unspecified"]),"cluster"]) if target != "release" else set()
    if excluded_clusters is not None:
        excluded = set(excluded_clusters)
    m["fit"] = ~m.cluster.isin(excluded) & ~m.repeat_view
    raw = np.load(OUT / "raw.npy", mmap_mode="r")
    taxa = read(OUT / "raw_taxa.tsv")
    keep = np.zeros(len(taxa), bool)
    flags_all = flags(m)
    for panel, (_, _, _, _, threshold) in enumerate(PANEL):
        rows = m.fit.to_numpy() & flags_all[:,panel]
        cols = np.flatnonzero(taxa.panel.eq(str(panel)))
        if rows.any():
            keep[cols] = (raw[np.ix_(np.flatnonzero(rows),cols)]>0).mean(axis=0) >= threshold
    x = np.ascontiguousarray(raw[:,keep])
    m["usable"] = ~m.conflict & ~m.repeat_view & (x.sum(axis=1)>0)
    m["fit"] &= x.sum(axis=1)>0
    assert not m.loc[m.fit,"cluster"].isin(excluded).any()
    if target != "release":
        assert not m.loc[m.fit,"site"].eq(target).any()
        assert set(m.loc[m.fit,"ena_sample_accession"]).isdisjoint(m.loc[m.cluster.isin(excluded),"ena_sample_accession"])
    schema = panel_schema(taxa[keep])
    assert schema["shared"] and all(len(x) == len(schema["names"]) for x in schema["maps"])
    (out / "schema.json").write_text(json.dumps(schema))
    m.to_csv(out / "manifest.tsv",sep="\t",index=False)
    np.save(out / "features.npy", x)
    np.save(out / "pairs.npy", np.load(V6 / "pairs.npy"))
    return x, schema


def training_weights(m):
    """Every disease family, project within family and class within project has equal mass."""
    cells = []
    for (site,project), gs in m[m.role.eq("tumor")].groupby(["site","project_id"]):
        controls = m.index[m.role.eq("healthy") & m.project_id.eq(project)]
        if min(len(gs),len(controls)) >= MIN_N:
            cells.append((site,gs.index,controls))
    sites = [item[0] for item in cells]
    if len(set(sites)) < 2:
        return None
    weights = pd.Series(0.,index=m.index)
    for site,cases,controls in cells:
        for group in [cases,controls]:
            weights.loc[group] += 1/(sites.count(site)*len(group))
    weights = weights[weights.gt(0)]
    return weights/weights.mean()


def clinical(m, tr):
    cols = []
    params = {}
    for field, lo, hi in [("age",0,115),("bmi",8,85)]:
        z = pd.to_numeric(m[field], errors="coerce")
        z = z.where(z.between(lo,hi))
        med = z.iloc[tr].median() if z.iloc[tr].notna().any() else 0.
        med = float(med) if np.isfinite(med) else 0.
        params[field] = med
        cols.extend([z.fillna(med),z.isna()])
    cols.extend([m.sex.eq("female"), m.sex.eq("male")])
    return np.asarray(cols, dtype=np.float32).T, params


def fit_model(X, tr, y, w, forest):
    scale = None
    if forest:
        model = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                       n_jobs=4, random_state=42)
        model.fit(X[tr],y,sample_weight=w)
    else:
        scale = StandardScaler().fit(X[tr],sample_weight=w)
        model = LogisticRegression(C=.01, max_iter=600, random_state=42)
        model.fit(scale.transform(X[tr]),y,sample_weight=w)
    return scale, model


def evaluate_target(target):
    m = pd.read_csv(OUT / "manifest.tsv", sep="\t", keep_default_na=False)
    assert np.array_equal(m.index,m.sample_idx)
    out = OUT / target
    out.mkdir(exist_ok=True)
    design = pd.read_csv(OUT / "design.tsv",sep="\t")
    if target != "release" and not (design.site.eq(target) & design.eligible).any():
        (out / "status.json").write_text(json.dumps(dict(status="inventory_only",reason="no matched study with 10 per class")))
        return
    x, schema = build_fold(m, target, out)
    run(out,epochs=24,seed=42)
    with np.load(out/"representations.npz") as z:
        emb = z["embedding"]
        assert np.array_equal(z["sample_idx"],m.sample_idx)
    rows, train_info = [], []
    for assay_idx, assay in enumerate(ASSAYS):
        study = m[m.usable & m.assay.eq(assay)]
        wt = training_weights(study[study.fit])
        if wt is None:
            train_info.append(dict(assay=assay,reason="fewer than two source tumor families with matched controls"))
            continue
        tr = wt.index.to_numpy()
        y = m.iloc[tr].role.eq("tumor").astype(int).to_numpy()
        assert set(m.iloc[tr].role) == {"tumor","healthy"}
        train_info.append(dict(assay=assay,n_train=len(tr),n_projects=m.iloc[tr].project_id.nunique(),
                               source_sites=sorted(m.iloc[tr][y.astype(bool)].site.unique())))
        te = study[study.site.eq(target) & study.role.eq("tumor")].project_id.unique()
        if not len(te) and target != "release":
            continue
        native = np.log1p(10000*x[:,np.array(schema["feature_assay"])==assay_idx])
        meta, impute = clinical(m,tr)
        (out / f"{assay}_clinical_impute.json").write_text(json.dumps(impute))
        data = {"KrisFM":emb, "RF":native, "abundance_ridge":native, "clinical":meta,
                "KrisFM_clinical": np.column_stack([emb,meta])}
        for name, matrix in data.items():
            scale, model = fit_model(matrix,tr,y,wt.to_numpy(),name=="RF")
            if target == "release":
                joblib.dump((scale,model),out/f"{assay}_{name}.joblib",compress=3)
                continue
            for pr in te:
                cohort = study[study.project_id.eq(pr)]
                assert not cohort.fit.any()
                masks = {"tumor":cohort.site.eq(target) & cohort.role.eq("tumor"),
                         "healthy":cohort.role.eq("healthy"),
                         "comparator":cohort.site.eq(target) & cohort.role.eq("comparator")}
                for case,control in [("tumor","healthy"),("tumor","comparator"),("comparator","healthy")]:
                    pos,neg = masks[case],masks[control]
                    if min(pos.sum(),neg.sum())<MIN_N:
                        continue
                    keep = pos|neg
                    ids = cohort.index[keep]
                    yi = pos[keep].to_numpy(dtype=int)
                    xt = matrix[ids]
                    pred = model.predict_proba(scale.transform(xt) if scale is not None else xt)[:,1]
                    rows.append(dict(target=target, assay=assay,project=pr, cluster=cohort.cluster.iloc[0],
                                     contrast=case+"_vs_"+control, model=name,n_case=int(yi.sum()),
                                     n_control=int(len(yi)-yi.sum()), AUROC=roc_auc_score(yi,pred),
                                     AP=average_precision_score(yi,pred),prevalence=yi.mean()))
    if rows:
        pd.DataFrame(rows).to_csv(out/"metrics.tsv",sep="\t",index=False)
    (out/"status.json").write_text(json.dumps(dict(status="complete",train=train_info,
        fit_views=int(m.fit.sum()),features=x.shape[1],n_metrics=len(rows)),indent=2))
    print(target,"completed",len(rows),"scored rows",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target",choices=[*SITES,"release"])
    evaluate_target(p.parse_args().target)
