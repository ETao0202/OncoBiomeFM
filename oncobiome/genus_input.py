"""Score WGS genus tables using the frozen bacterial shared panel."""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from oncobiome.hybrid_attribution import shared_embedding, hybrid_logits, write_explanations
from oncobiome.profiles import prepare


def score_genera(path,release,orientation,source=None,space="auto",attributions=None,top_k=20):
    schema_bytes=(release/"schema.json").read_bytes()
    schema=json.loads(schema_bytes)
    raw_names=[schema["groups"][j] for j in schema["shared"]]
    assert all(s.startswith("B|genus|") for s in raw_names)
    names=["WGS|B|"+s.split("|")[2] for s in raw_names]
    x,_,qc=prepare(path,"WGS",{"names":names},orientation,genus_input=True)
    total=x.sum(axis=1,keepdims=True)
    panel=x/np.maximum(total,1e-10)
    valid=total[:,0]>0
    source=source or "WGS"
    if space=="auto":
        space="shared64" if source=="WGS" else "cross_v2"
    if space not in ("shared64","cross_v2"):
        raise ValueError("WGS genus input supports shared64 and cross_v2.")
    if top_k<1 or attributions is not None and space!="cross_v2":
        raise ValueError("Genus-table explanations require --space cross_v2 and a positive --top-k.")
    with np.load(release/"inference.npz",allow_pickle=False) as data:
        weights=dict(data)
    with np.load(release/"transfer_heads.npz",allow_pickle=False) as data:
        pack=dict(data)
    if str(weights["schema_sha256"])!=hashlib.sha256(schema_bytes).hexdigest() or str(pack["encoder_sha256"])!=hashlib.sha256((release/"inference.npz").read_bytes()).hexdigest():
        raise ValueError("Schema, encoder and transfer head checksums disagree.")
    s=shared_embedding(panel,weights)
    if space=="cross_v2":
        logits=hybrid_logits(panel,weights,pack,"WGS",source)
    else:
        logits=s@pack[source+"_shared64_coef"]+pack[source+"_shared64_intercept"].item()
    scores=np.full(len(qc),np.nan)
    scores[valid]=expit(logits[valid])
    qc.insert(0,"research_score",scores)
    qc["head_source_assay"]=source
    qc["input_assay"]="WGS"
    qc["input_rank"]="genus"
    qc["representation"]=space
    if attributions is not None:
        write_explanations(panel,schema,weights,pack,"WGS",source,logits,qc.index,valid,top_k,attributions)
    s[~valid]=np.nan
    return qc,pd.DataFrame(s,index=qc.index,columns=[f"shared_{i:03d}" for i in range(s.shape[1])])
