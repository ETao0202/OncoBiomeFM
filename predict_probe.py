"""Apply an exported custom probe to independent research profiles."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from oncobiome.inference import DEFAULT_RELEASE, cpu_encode, run
from oncobiome.profiles import prepare


def apply_probe(release,head,path,assay,orientation="auto"):
    with np.load(head,allow_pickle=False) as h:
        data=dict(h)
    if "assay" in data and str(data["assay"])!=assay: raise ValueError("Probe assay differs from the input assay.")
    if "base_sha256" in data and str(data["base_sha256"])!=hashlib.sha256((release/"inference.npz").read_bytes()).hexdigest():
        raise ValueError("Probe is bound to a different base encoder.")
    reg=str(data["task"])=="regression"
    mode=str(data.get("mode","linear"))
    if mode=="linear":
        qc,z=run(path,assay,release,orientation)
        values=z.filter(regex="^z_" if str(data["space"])=="fused128" else "^shared_").to_numpy()
        linear=((values-data["mean"])/data["scale"])@data["coef"].T+data["intercept"]
    else:
        schema_bytes=(release/"schema.json").read_bytes()
        schema=json.loads(schema_bytes)
        with np.load(release/"inference.npz",allow_pickle=False) as a: weights=dict(a)
        if str(weights["schema_sha256"])!=hashlib.sha256(schema_bytes).hexdigest(): raise ValueError("Base vocabulary mismatch.")
        weights.update({k:v for k,v in data.items() if k.startswith(("fusion.","lineage.","shared_net.","native."))})
        x,flags,qc=prepare(path,assay,schema,orientation)
        values=np.full((len(x),128),np.nan,dtype=np.float32)
        ids=np.flatnonzero(qc.matched_nonzero_taxa.to_numpy()>0)
        for i in range(0,len(ids),128):
            batch=ids[i:i+128]
            values[batch]=cpu_encode(x[batch],flags[batch],schema,weights)[0]
        linear=values@data["coef"].T+data["intercept"]
    out=pd.DataFrame(index=qc.index)
    out["matched_nonzero_taxa"]=qc.matched_nonzero_taxa
    if reg:
        out["prediction"]=linear.ravel()*float(data.get("target_scale",1))+float(data.get("target_mean",0))
    else:
        if linear.shape[1]==1:
            prob=expit(linear[:,0]);probs=np.column_stack((1-prob,prob))
        else:probs=softmax(linear,axis=1)
        for i,c in enumerate(data["classes"]):out["prob_"+str(c)]=probs[:,i]
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--assay",required=True,choices=["16S","WGS","ITS"])
    p.add_argument("--head",type=Path,required=True)
    p.add_argument("--release",type=Path,default=DEFAULT_RELEASE)
    p.add_argument("--orientation",choices=["auto","rows","columns"],default="auto")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    apply_probe(a.release,a.head,a.input,a.assay,a.orientation).to_csv(a.out,sep="\t",na_rep="NA")
