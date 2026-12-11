"""CPU forward pass for the frozen KrisEncoder and the two fitted linear heads."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erf, expit
from profiles import prepare

DEFAULT_RELEASE = Path(__file__).resolve().parent / "weights"


def length_scale(x):
    return x / np.sqrt(np.maximum((x*x).sum(axis=1,keepdims=True),1))


def cpu_encode(x, flags, s, w):
    def linear(a,k):
        return a @ w[k+".weight"].T + w[k+".bias"]
    def norm(a,k):
        d = a - a.mean(axis=1,keepdims=True)
        return d / np.sqrt((d*d).mean(axis=1,keepdims=True)+1e-5) * w[k+".weight"] + w[k+".bias"]
    def block(a,k):
        v = norm(linear(a,k+".0"),k+".1")
        return (.5*v)*(1+erf(v/np.float32(np.sqrt(2))))
    g = np.zeros((len(x),len(s["groups"])),dtype=np.float32)
    for mapping in s["maps"]:
        ids = np.asarray(mapping); ok = ids >= 0
        np.add.at(g.T,ids[ok],x[:,ok].T)
    a = g[:,s["shared"]]
    a = a / np.maximum(a.sum(1,keepdims=True),1e-10)
    shared = linear(block(np.concatenate([np.sqrt(a),length_scale(np.log1p(1000*a))],axis=1),"shared_net.0"),"shared_net.1")
    shared = shared / np.maximum(np.linalg.norm(shared,axis=1,keepdims=True),1e-12) * (a.sum(1,keepdims=True)>0)
    native = block(np.concatenate([length_scale((x>0)*w["idf"]),length_scale(np.log1p(10000*x)*w["idf"]),flags],axis=1),"native")
    lineage = block(length_scale(np.log1p(1000*g)),"lineage")
    z = norm(linear(block(np.concatenate([native,lineage,shared],axis=1),"fusion.0"),"fusion.2"),"fusion.3")
    return z, shared


def run(path, assay, release=DEFAULT_RELEASE, orientation="auto"):
    release = Path(release)
    schema_bytes = (release/"schema.json").read_bytes()
    schema = json.loads(schema_bytes)
    x, flags, qc = prepare(path,assay,schema,orientation)
    valid = np.flatnonzero(qc.matched_nonzero_taxa.to_numpy()>0)
    z = np.full((len(x),128),np.nan,dtype=np.float32)
    shared = np.full((len(x),64),np.nan,dtype=np.float32)
    scores = np.full(len(x),np.nan)
    if (release/"inference.npz").exists():
        with np.load(release/"inference.npz",allow_pickle=False) as data:
            weights = dict(data)
        if str(weights["schema_sha256"]) != hashlib.sha256(schema_bytes).hexdigest():
            raise ValueError("Weights and vocabulary do not match.")
        for start in range(0,len(valid),128):
            ids = valid[start:start+128]
            z[ids], shared[ids] = cpu_encode(x[ids],flags[ids],schema,weights)
        if assay!="ITS":
            scaled = (z[valid].astype(float) - weights[assay+"_mean"]) / weights[assay+"_scale"]
            scores[valid] = expit(scaled @ weights[assay+"_coef"] + weights[assay+"_intercept"])
    else:
        import torch
        import joblib
        from v6_model import KrisEncoder
        saved = torch.load(release/"encoder.pt",map_location="cpu",weights_only=True)
        if saved["schema_sha256"] != hashlib.sha256(schema_bytes).hexdigest():
            raise ValueError("Weights and vocabulary do not match.")
        model = KrisEncoder(schema); model.load_state_dict(saved["state"]); model.eval()
        if assay!="ITS":
            scaler, head = joblib.load(release/f"{assay}_KrisFM.joblib")
        with torch.inference_mode():
            for start in range(0,len(valid),128):
                ids = valid[start:start+128]
                zz,ss = model.encode(torch.from_numpy(x[ids]),torch.from_numpy(flags[ids]))
                z[ids],shared[ids]=zz.numpy(),ss.numpy()
                if assay!="ITS":
                    scores[ids]=head.predict_proba(scaler.transform(z[ids]))[:,1]
    if assay=="ITS":
        shared[:]=np.nan
        qc["score_status"]="no_validated_ITS_head"
    qc.insert(0,"research_score",scores)
    emb=pd.DataFrame(np.column_stack([z,shared]),index=qc.index,
                     columns=[f"z_{i:03d}" for i in range(128)]+[f"shared_{i:03d}" for i in range(64)])
    return qc, emb
