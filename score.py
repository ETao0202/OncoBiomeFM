"""Score external same-assay Kris-compatible fecal profiles with the full research model."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from v6_model import KrisEncoder


def score(input_tsv, assay, release):
    schema_path=release/"schema.json"
    schema=json.loads(schema_path.read_text())
    saved=torch.load(release/"encoder.pt",map_location="cpu",weights_only=False)
    if saved["schema_sha256"]!=hashlib.sha256(schema_path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint and taxon panel differ")
    with open(input_tsv) as handle:
        header=handle.readline().rstrip("\r\n").split("\t")
    if len(header)!=len(set(header)):
        raise ValueError("Repeated input column")
    raw=pd.read_csv(input_tsv,sep="\t",index_col=0)
    if not raw.index.is_unique or raw.index.hasnans or not len(raw):
        raise ValueError("Supply one row per unique BioSample")
    allowed=[assay+"|B|"] + (["WGS|F|"] if assay=="WGS" else [])
    if any(not any(name.startswith(p) for p in allowed) for name in raw.columns):
        raise ValueError("Headers must identify the requested assay and kingdom")
    panel=pd.Index(schema["names"])
    x=np.zeros((len(raw),len(panel)),dtype=np.float32)
    obs=np.zeros((len(raw),4),dtype=bool)
    hit_count=0
    for prefix in allowed:
        df=raw.loc[:,raw.columns.str.startswith(prefix)]
        if not len(df.columns):
            continue
        a=df.to_numpy(dtype=np.float32,copy=True)
        if not np.isfinite(a).all() or a.min()<0:
            raise ValueError("Input abundances must be finite and nonnegative")
        sums=a.sum(1,keepdims=True)
        a/=np.where(sums>0,sums,1.)
        if prefix=="WGS|F|":
            a[a<.01]=0
            total=a.sum(1,keepdims=True)
            a/=np.where(total>0,total,1.)
        cols=panel.get_indexer(df.columns)
        keep=cols>=0
        hit_count+=keep.sum()
        x[:,cols[keep]]=a[:,keep]
        obs[:,{"WGS|B|":0,"WGS|F|":1,"16S|B|":2}[prefix]]=sums[:,0]>0
    if not hit_count or np.any(x.sum(1)==0):
        raise ValueError("At least one sample has no positive abundance matching the trained panel")
    model=KrisEncoder(schema)
    model.load_state_dict(saved["state"])
    model.eval()
    scaler,clf=joblib.load(release/f"{assay}_KrisFM.joblib")
    scores=[]
    with torch.inference_mode():
        for start in range(0,len(x),256):
            sel=slice(start,start+256)
            features=model.encode(torch.tensor(x[sel]),torch.tensor(obs[sel]))[0].numpy()
            scores.extend(clf.predict_proba(scaler.transform(features))[:,1])
    return pd.DataFrame({"research_score":scores,"matched_nonzero_taxa":(x>0).sum(1)},index=raw.index)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--assay",choices=["16S","WGS"],required=True)
    p.add_argument("--release",type=Path,default=Path("results_kris_pandisease_v2/release"))
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    score(args.input,args.assay,args.release).to_csv(args.out,sep="\t")
