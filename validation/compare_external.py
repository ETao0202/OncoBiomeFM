"""Run in the authorized Kris workspace. Only the aggregate result is exported."""
import argparse
from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def ci(values):
    return np.quantile(values,[.025,.975])


def evaluate(work, project_root):
    release=project_root/"results_kris_pandisease_v2/release"
    assert hashlib.sha256((release/"encoder.pt").read_bytes()).hexdigest()=="ec6453620cc3eb1ec3c96578d36e6a0cf5f8f970b0d31a22bad28acb42bab0e6"
    meta_root=project_root/"05_Kris/metadata"
    inventory=pd.read_csv(meta_root/"Projects_metadata.tsv",sep="\t",dtype=str)
    assert "40461820" not in set(inventory.public_accession)
    known=set()
    for f in meta_root.glob("*_metadata.tsv"):
        if f.name=="Projects_metadata.tsv":continue
        table=pd.read_csv(f,sep="\t",usecols=lambda c:c in {"ena_sample_accession","ena_sample_alias","run_id"},dtype=str)
        for c in table:
            known.update(table[c].dropna().str.casefold())
    assert len(known)>10000
    _,rf=joblib.load(release/"WGS_RF.joblib")
    output=[]
    for project in ("PRJEB72525","PRJEB72526"):
        assert project not in set(inventory.project_id)
        ids=pd.read_csv(work/f"{project}_ids.tsv",sep="\t").set_index("name")
        fm=pd.read_csv(work/f"{project}_fm.tsv",sep="\t",index_col=0)
        assert ids.index.equals(fm.index)
        x=np.load(work/f"{project}_rf_input.npy",allow_pickle=False)
        assert len(x)==len(ids)
        rf_scores=rf.predict_proba(x)[:,1]
        overlap=ids.apply(lambda r:any(str(v).casefold() in known for v in [r.name,r.sample_alias,r.sample_accession,r.secondary_sample_accession,r.run_accession]),axis=1)
        retain=(~overlap & fm.research_score.notna()).to_numpy()
        y=ids.label.to_numpy()[retain]; f=fm.research_score.to_numpy()[retain]; r=rf_scores[retain]
        assert set(y)=={0,1}
        pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
        rng=np.random.default_rng(20261210)
        def metrics(idx):
            a=roc_auc_score(y[idx],f[idx]); b=roc_auc_score(y[idx],r[idx])
            return [a,b,a-b,average_precision_score(y[idx],f[idx]),average_precision_score(y[idx],r[idx])]
        points=metrics(np.arange(len(y)))
        draws=np.asarray([metrics(np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]) for _ in range(2000)])
        d=dict(project=project,linked=len(ids),overlap=int(overlap.sum()),zero_coverage=int((~overlap & fm.research_score.isna()).sum()),
               tumor=len(pos),control=len(neg),prevalence=y.mean(),
               median_taxa=fm.loc[retain,"matched_nonzero_taxa"].median(),
               median_abundance_coverage=fm.loc[retain,"matched_abundance_fraction"].median(),
               median_feature_coverage=fm.loc[retain,"matched_feature_fraction"].median())
        for i,k in enumerate(["FM_AUROC","RF_AUROC","delta_AUROC","FM_AP","RF_AP"]):
            d[k]=points[i];d[k+"_low"],d[k+"_high"]=ci(draws[:,i])
        output.append(d)
    out=pd.DataFrame(output);out.to_csv(work/"external_summary.tsv",sep="\t",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("work",type=Path);parser.add_argument("project_root",type=Path)
    a=parser.parse_args();evaluate(a.work,a.project_root)
