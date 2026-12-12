"""Measure paired changes in two actual observations per subject, using frozen embeddings."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon


def read(path):
    with Path(path).open(encoding="utf-8-sig") as f:sep="\t" if "\t" in f.readline() else ","
    d=pd.read_csv(path,sep=sep,dtype={"sample_id":str,"subject_id":str})
    if "sample_id" not in d or d.sample_id.isna().any() or d.sample_id.duplicated().any():
        raise ValueError("Each input requires unique sample_id values.")
    return d.set_index("sample_id")


def run(embedding,metadata,score_col="research_score",group_col=None,study_col=None,scores=None,space="fused128"):
    e=read(embedding);m=read(metadata)
    if m.subject_id.isna().any() or m.subject_id.str.strip().eq("").any():
        raise ValueError("Missing subject identity.")
    if study_col and (study_col not in m or m[study_col].isna().any()):
        raise ValueError("Study group column must exist and be observed.")
    if group_col and group_col not in m:raise ValueError("Missing response group column.")
    pre=["z_"+str(i).zfill(3) for i in range(128)] if space=="fused128" else ["shared_"+str(i).zfill(3) for i in range(64)]
    if not set(pre)<=set(e.columns):raise ValueError("Missing coordinates for "+space)
    m=m.copy()
    m["_study"]=m[study_col] if study_col else "single_pool"
    t=m.timepoint
    numeric=pd.to_numeric(t,errors="coerce")
    if numeric.notna().all():
        if not np.isfinite(numeric).all(): raise ValueError("Time values must be finite.")
        m["_time"]=numeric
    else:
        if numeric.notna().any() or t.isna().any() or not t.astype(str).str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])").all():
            raise ValueError("Use numeric time or ISO dates consistently.")
        m["_time"]=pd.to_datetime(t,format="mixed",utc=True,errors="raise")
    if scores is not None:
        scoredata=read(scores)[score_col]
    elif score_col in m: scoredata=m[score_col]
    elif score_col in e: scoredata=e[score_col]
    elif score_col=="research_score" and "score" in e:scoredata=e.score
    elif score_col=="research_score" and "score" in m:scoredata=m.score
    else:scoredata=None
    if scoredata is not None:scoredata=pd.to_numeric(scoredata,errors="raise")
    pairs=[];dropped=[]
    for (study,subject),g in m.groupby(["_study","subject_id"]):
        v=g.sort_values("_time")
        info=dict(study=study,subject_id=subject)
        if v._time.nunique()<2:
            dropped.append(dict(**info,reason="single_time"));continue
        first=v._time==v._time.iloc[0];last=v._time==v._time.iloc[-1]
        if first.sum()!=1 or last.sum()!=1:
            dropped.append(dict(**info,reason="ambiguous_endpoint_time"));continue
        a,b=v.index[0],v.index[-1]
        if a not in e.index or b not in e.index:
            dropped.append(dict(**info,reason="missing_endpoint_embedding"));continue
        x=e.loc[a,pre].to_numpy(dtype=float);y=e.loc[b,pre].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or min(np.linalg.norm(x),np.linalg.norm(y))==0:
            dropped.append(dict(**info,reason="invalid_endpoint_embedding"));continue
        delta=np.nan
        value=[np.nan,np.nan]
        if scoredata is not None:
            value=scoredata.reindex([a,b]).to_numpy(float)
            if np.isfinite(value).all():delta=value[1]-value[0]
        group=None
        if group_col:
            unique=v[group_col].dropna().unique()
            if len(unique)>1:raise ValueError("Response group changes within a subject; specify a subject-level contrast.")
            if len(unique):group=unique[0]
        pairs.append(dict(**info,pre_sample=a,post_sample=b,t0=v.timepoint.iloc[0],t1=v.timepoint.iloc[-1],n_timepoints=len(v),
                          latent_l2_shift=np.linalg.norm(y-x),latent_cosine_distance=1-np.clip(x@y/(np.linalg.norm(x)*np.linalg.norm(y)),-1,1),
                          score_t0=value[0],score_t1=value[1],delta_score=delta,group=group))
    out=pd.DataFrame(pairs,columns=["study","subject_id","pre_sample","post_sample","t0","t1","n_timepoints",
                                    "latent_l2_shift","latent_cosine_distance","score_t0","score_t1","delta_score","group"])
    summary=dict(pairs=len(out),space=space,excluded_reasons=pd.Series([r["reason"] for r in dropped],dtype=str).value_counts().to_dict())
    d=out.dropna(subset=["delta_score"])
    summary["n_paired_subjects"]=len(out)
    if len(out):
        summary.update(mean_latent_l2_shift=float(out.latent_l2_shift.mean()),median_latent_l2_shift=float(out.latent_l2_shift.median()),
                       mean_cosine_distance=float(out.latent_cosine_distance.mean()))
    if len(d):
        vals=d.delta_score.to_numpy()
        summary.update(pairs_with_scores=len(d),median_delta_score=float(np.median(vals)),
            paired_wilcoxon_p=float(wilcoxon(vals).pvalue) if np.any(vals!=0) else 1.)
        summary["mean_delta_score"]=float(np.mean(vals))
        summary["wilcoxon_pvalue"]=summary["paired_wilcoxon_p"]
        if study_col:
            means=d.groupby("study").delta_score.mean().to_numpy()
            summary.update(studies=len(means),mean_study_delta=float(means.mean()))
            if len(means)>=5:
                rng=np.random.default_rng(20261211)
                indices=rng.integers(len(means),size=(10000,len(means)))
                summary["study_bootstrap_95ci"]=np.quantile(means[indices].mean(1),[.025,.975]).tolist()
        if group_col:
            sets=list(d.dropna(subset=["group"]).groupby("group"))
            if len(sets)==2:
                (n1,g1),(n2,g2)=sets
                summary["unadjusted_between_group"]={"first":str(n1),"second":str(n2),"n1":len(g1),"n2":len(g2),
                    "median_difference":float(g1.delta_score.median()-g2.delta_score.median()),
                    "mann_whitney_p":float(mannwhitneyu(g1.delta_score,g2.delta_score,alternative="two-sided").pvalue)}
    return out,summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", type=Path, required=True, help="Sample embeddings exported by the web app or embed.py")
    p.add_argument("--metadata", type=Path, required=True, help="Table with sample_id, subject_id and timepoint")
    p.add_argument("--scores",type=Path);p.add_argument("--score-col",default="research_score")
    p.add_argument("--group-col");p.add_argument("--study-col")
    p.add_argument("--space",choices=["fused128","shared64"],default="fused128")
    p.add_argument("--out-tsv",type=Path,required=True);p.add_argument("--out-json",type=Path)
    a=p.parse_args()
    out,report=run(a.embeddings,a.metadata,a.score_col,a.group_col,a.study_col,a.scores,a.space)
    a.out_tsv.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.out_tsv,sep="\t",index=False,na_rep="NA")
    if a.out_json:a.out_json.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))
