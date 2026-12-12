"""Closed-class research probe for stool profiles from known tumor cases."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import softmax

from oncobiome.inference import run


def site_scores(path,assay,release,orientation="auto"):
    if assay not in {"WGS","16S"}:
        raise ValueError("The tumor-site probe requires WGS or 16S.")
    release=Path(release)
    with np.load(release/"tumor_site.npz",allow_pickle=False) as pack:
        for filename,key in [("schema.json","schema_sha256"),("inference.npz","encoder_asset_sha256")]:
            if hashlib.sha256((release/filename).read_bytes()).hexdigest()!=str(pack[key]):
                raise ValueError("Tumor-site head and release assets differ.")
        qc,emb=run(path,assay,release,orientation)
        qc=qc.drop(columns=["research_score"])
        z=emb.filter(regex="^z_").to_numpy()
        ok=np.isfinite(z).all(axis=1)
        labels=pack[assay+"_classes"]
        out=np.full((len(z),len(labels)),np.nan,dtype=float)
        if ok.any():
            normalized=z[ok].copy()
            normalized-=pack[assay+"_mean"]
            normalized/=pack[assay+"_scale"]
            logits=normalized@pack[assay+"_coef"].T+pack[assay+"_intercept"]
            out[ok]=softmax(logits,axis=1)
        qc["assay"]=assay
        qc["task"]="known_tumor_site_research"
        for j,label in enumerate(labels):
            qc["site_weight_"+str(label)]=out[:,j]
        return qc
