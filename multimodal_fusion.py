"""Nested study-group validation of clinical and microbiome late fusion."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.optimize import minimize
from scipy.special import expit


def clinical_transform(frame):
    numeric = frame.select_dtypes(include="number").columns.tolist()
    cats = [c for c in frame if c not in numeric]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant",fill_value="missing"),
                                     OneHotEncoder(handle_unknown="ignore",drop="first",sparse_output=False)),cats)])


def predict(frame, y, train, test, c, clinical):
    pre = clinical_transform(frame) if clinical else StandardScaler()
    model = make_pipeline(pre,LogisticRegression(C=c,max_iter=2000,random_state=42))
    model.fit(frame.iloc[train],y[train])
    return model.decision_function(frame.iloc[test])


def group_auc(y, pred, groups):
    values = []
    for g in np.unique(groups):
        take = groups==g
        if len(np.unique(y[take]))==2:
            values.append(roc_auc_score(y[take],pred[take]))
    if not values:
        raise ValueError("No linked group with both outcomes")
    return np.asarray(values)


def evaluate(clinical, embedding, y, groups, n_splits):
    n_groups=len(np.unique(groups))
    if n_groups<3 or n_splits<2:
        raise ValueError("Nested evaluation requires at least three linked groups and two folds")
    oof=np.full((len(y),3),np.nan)
    settings=[]
    grid=(.01,.1,1.)
    for tr,te in GroupKFold(min(n_groups,n_splits)).split(y,y,groups):
        g=groups[tr]
        if len(np.unique(g))<2:
            raise ValueError("Insufficient inner groups")
        inner=list(GroupKFold(min(n_splits,len(np.unique(g)))).split(tr,y[tr],g))
        selected=[]
        inner_pred=[]
        for frame,is_clinical in [(clinical,True),(embedding,False)]:
            candidates=[]
            for c in grid:
                p=np.empty(len(tr))
                for a,b in inner:
                    p[b]=predict(frame,y,tr[a],tr[b],c,is_clinical)
                candidates.append((group_auc(y[tr],p,g).mean(),c,p))
            _,c,p=max(candidates,key=lambda row:row[0])
            selected.append(c)
            inner_pred.append(p)
        # Zero microbial weight is eligible, with ties resolved in its favor.
        alpha=max((0.,.125,.25,.5,.75,1.),key=lambda a:group_auc(y[tr],(1-a)*inner_pred[0]+a*inner_pred[1],g).mean())
        pc=predict(clinical,y,tr,te,selected[0],True)
        pm=predict(embedding,y,tr,te,selected[1],False)
        oof[te]=np.column_stack([pc,pm,(1-alpha)*pc+alpha*pm])
        settings.append(dict(clinical_C=selected[0],microbial_C=selected[1],microbial_weight=alpha))
    assert np.isfinite(oof).all()
    aucs=np.vstack([group_auc(y,p,groups) for p in oof.T])
    delta=aucs[2]-aucs[0]
    if len(delta)<2:
        raise ValueError("Need two estimable linked groups to summarize uncertainty")
    ix=np.random.default_rng(42).integers(len(delta),size=(10000,len(delta)))
    ci=np.quantile(delta[ix].mean(1),[.025,.975])
    result=dict(n_samples=len(y),linked_groups=n_groups,estimable_groups=len(delta),nested_folds=settings,
                auroc_clinical_only=aucs[0].mean(),auroc_microbiome_128d_only=aucs[1].mean(),
                auroc_multimodal_joint=aucs[2].mean(),delta_auroc_vs_clinical=delta.mean(),
                delta_auroc_bootstrap_95ci=ci.tolist())
    # Association uses OOF microbial logits. Cluster-robust Wald inference
    # conditions on those learned scores and can be unstable with few groups.
    x=clinical_transform(clinical).fit_transform(clinical)
    if np.std(oof[:,1])>0:
        z=(oof[:,1]-np.mean(oof[:,1]))/np.std(oof[:,1])
        design=np.column_stack([np.ones(len(y)),z,x])
        if np.linalg.matrix_rank(design)==design.shape[1]:
            def nll(beta):
                logits=design@beta
                return np.sum(np.logaddexp(0,logits)-y*logits),design.T@(expit(logits)-y)
            fit=minimize(nll,np.zeros(design.shape[1]),method="L-BFGS-B",jac=True,
                         options={"maxiter":2000,"ftol":1e-13,"gtol":1e-7})
            prob=expit(design@fit.x)
            info=design.T@((prob*(1-prob))[:,None]*design)
            if fit.success and np.linalg.cond(info)<1e10:
                bread=np.linalg.inv(info)
                score=(y-prob)[:,None]*design
                totals=np.stack([score[groups==g].sum(0) for g in np.unique(groups)])
                correction=n_groups/(n_groups-1)*(len(y)-1)/(len(y)-design.shape[1])
                se=np.sqrt(correction*(bread@totals.T@totals@bread)[1,1])
                b=fit.x[1]
                if np.isfinite(se) and se>0:
                    result.update(adjusted_OR_per_SD_microbiome=float(np.exp(b)),adjusted_OR_95ci=np.exp([b-1.96*se,b+1.96*se]).tolist(),
                                  adjusted_OR_pvalue=float(2*norm.sf(abs(b/se))))
    if "adjusted_OR_per_SD_microbiome" not in result:
        result["adjusted_OR_status"]="not estimable"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", required=True, help="Table with sample_id and 128 fused coordinates")
    p.add_argument("--clinical", required=True, help="Clinical table with sample IDs, labels and study groups")
    p.add_argument("--clinical-cols", required=True, help="Comma-separated covariate names")
    p.add_argument("--study-col", required=True, help="Group column for held-out validation")
    p.add_argument("--label-col",default="label")
    p.add_argument("--n-splits",type=int,default=5)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    def read(path):
        return pd.read_csv(path,sep="\t" if path.endswith(".tsv") else ",")
    clin,emb=read(args.clinical),read(args.embeddings)
    cov=[c.strip() for c in args.clinical_cols.split(",")]
    if set(cov)&{args.study_col,args.label_col,"sample_id"}:
        raise ValueError("Predictors contain group, identifier or target")
    ec=[c for c in emb if re.fullmatch(r"(?:z_?|emb_)\d+",c)]
    if len(ec)!=128:
        raise ValueError("Expected 128 named fusion coordinates")
    data=clin.merge(emb[["sample_id",*ec]],on="sample_id",validate="one_to_one").dropna(subset=[args.label_col,*ec])
    y=data[args.label_col].to_numpy()
    if set(y)!={0,1} or data[args.study_col].isna().any():
        raise ValueError("Require binary outcomes and complete linked group identifiers")
    r=evaluate(data[cov],data[ec],y,data[args.study_col].to_numpy(),args.n_splits)
    r["n_embedding_dims"] = len(ec)
    summary=json.dumps(r,indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(summary+"\n")
    print(summary)


if __name__=="__main__":
    main()
