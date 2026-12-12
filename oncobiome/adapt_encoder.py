"""Supervised, fold-local adaptation of a released KrisEncoder."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score, average_precision_score
from scipy.stats import spearmanr
from oncobiome.profiles import prepare
from oncobiome.v6_model import KrisEncoder

BRANCHES=("native.","lineage.","shared_net.","fusion.")


class LowRankUpdate(nn.Module):
    def __init__(self,linear,rank):
        super().__init__()
        self.linear=linear
        self.down=nn.Linear(linear.in_features,rank,bias=False)
        self.up=nn.Linear(rank,linear.out_features,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.linear(x)+self.up(self.down(x))


def train_fold(schema,weights,x,obs,y,train,num_outputs,reg,mode,epochs,rank,seed):
    torch.manual_seed(seed)
    net=KrisEncoder(schema)
    state=net.state_dict()
    for k,v in weights.items():
        if k in state: state[k]=torch.from_numpy(v.copy())
    net.load_state_dict(state)
    net.requires_grad_(False)
    if mode=="lora":
        net.fusion[2]=LowRankUpdate(net.fusion[2],rank)
    else:
        for k,v in net.named_parameters(): v.requires_grad_(k.startswith(BRANCHES))
    head=nn.Linear(128,num_outputs)
    optimizer=torch.optim.AdamW([p for p in list(net.parameters())+list(head.parameters()) if p.requires_grad],lr=3e-4)
    mean=float(y[train].mean()) if reg else 0.
    scale=max(float(y[train].std()),1e-6) if reg else 1.
    target=torch.from_numpy(((y-mean)/scale).astype(np.float32) if reg else y)
    rng=np.random.default_rng(seed)
    for ep in range(epochs):
        for ids in np.array_split(rng.permutation(train),int(np.ceil(len(train)/64))):
            logits=head(net.encode(x[ids],obs[ids])[0])
            loss=F.mse_loss(logits[:,0],target[ids]) if reg else F.cross_entropy(logits,target[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    net.eval();head.eval()
    return net,head,mean,scale


def predict(fitted,x,obs,ids,reg):
    net,head,mean,scale=fitted
    pred=[]
    with torch.no_grad():
        for ix in np.array_split(ids,int(np.ceil(len(ids)/128))):
            v=head(net.encode(x[ix],obs[ix])[0])
            pred.append((v[:,0]*scale+mean if reg else torch.softmax(v,dim=1)).numpy())
    return np.concatenate(pred)


def adapt(path,assay,release,orientation,ids,targets,splits,task,mode,out,metrics,epochs,rank):
    if not 1<=epochs or not 1<=rank<=128:
        raise ValueError("Epochs must be positive and rank must lie between 1 and 128.")
    rel=Path(release)
    schema_bytes=(rel/"schema.json").read_bytes()
    schema=json.loads(schema_bytes)
    with np.load(rel/"inference.npz",allow_pickle=False) as assets:
        if str(assets["schema_sha256"])!=hashlib.sha256(schema_bytes).hexdigest():
            raise ValueError("Encoder/schema mismatch.")
        weights={k:assets[k] for k in assets.files if k=="idf" or k.startswith(BRANCHES)}
    x,flags,qc=prepare(path,assay,schema,orientation)
    take=qc.index.get_indexer(ids)
    assert (take>=0).all()
    x=torch.from_numpy(x[take]);flags=torch.from_numpy(flags[take])
    reg=task=="regression"
    classes=np.array([],dtype=str) if reg else np.array(sorted(targets.astype(str).unique()),dtype=str)
    y=pd.to_numeric(targets).to_numpy(dtype=float) if reg else np.searchsorted(classes,targets.astype(str)).astype(np.int64)
    if reg and not np.isfinite(y).all(): raise ValueError("Regression outcomes must be finite.")
    outputs=1 if reg else len(classes)
    predictions=np.empty(len(y) if reg else (len(y),outputs),dtype=float)
    for tr,te in splits:
        fitted=train_fold(schema,weights,x,flags,y,tr,outputs,reg,mode,epochs,rank,42)
        predictions[te]=predict(fitted,x,flags,te,reg)
    frame=pd.DataFrame(dict(sample_id=ids,y_true=targets.to_numpy()))
    if reg:
        frame["y_pred"]=predictions
        rho=spearmanr(y,predictions).statistic if np.std(predictions)>0 and np.std(y)>0 else np.nan
        metrics.update(MAE=mean_absolute_error(y,predictions),R2=r2_score(y,predictions),Spearman=float(rho) if np.isfinite(rho) else None)
    else:
        frame["y_pred"]=classes[predictions.argmax(1)]
        for j,label in enumerate(classes):frame["prob_"+label]=predictions[:,j]
        metrics["macro_F1"]=f1_score(targets.astype(str),frame.y_pred,average="macro",zero_division=0)
        if len(classes)==2:
            metrics.update(AUROC=roc_auc_score(y,predictions[:,1]),AP=average_precision_score(y,predictions[:,1]),positive_class=classes[1])
    full=train_fold(schema,weights,x,flags,y,np.arange(len(y)),outputs,reg,mode,epochs,rank,42)
    net,head,mean,scale=full
    updated={}
    if mode=="lora":
        layer=net.fusion[2]
        updated["fusion.2.weight"]=(layer.linear.weight+layer.up.weight@layer.down.weight).detach().numpy()
    else:
        updated={k:v.numpy() for k,v in net.state_dict().items() if k.startswith(BRANCHES)}
    params=dict(mode=mode,assay=assay,task=task,space="fused128",classes=classes,
                base_sha256=hashlib.sha256((rel/"inference.npz").read_bytes()).hexdigest(),
                coef=head.weight.detach().numpy(),intercept=head.bias.detach().numpy(),target_mean=mean,target_scale=scale)
    np.savez_compressed(out/"trained_head.npz",**params,**updated)
    metrics.update(mode=mode,epochs=epochs,trainable_parameters=sum(p.numel() for p in list(net.parameters())+list(head.parameters()) if p.requires_grad))
    if mode=="lora":metrics["rank"]=rank
    frame.to_csv(out/"oof_predictions.tsv",sep="\t",index=False)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    # Validate the exported merged CPU weights directly against the trained network.
    from predict_probe import apply_probe
    sample=np.arange(min(len(ids),128))
    loaded=apply_probe(rel,out/"trained_head.npz",path,assay,orientation).loc[ids[sample]]
    expected=predict(full,x,flags,sample,reg)
    actual=loaded.prediction.to_numpy() if reg else loaded[["prob_"+s for s in classes]].to_numpy()
    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
    return metrics
