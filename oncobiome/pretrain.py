"""Reference pretraining loop for prepared multi-assay feature matrices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from oncobiome.v6_model import KrisEncoder


def flags(m):
    return np.stack([m.assay.eq("WGS") & m.has_bacteria.eq(1),m.assay.eq("WGS") & m.has_fungi.eq(1),
                     m.assay.eq("16S"),m.assay.eq("ITS")],1)


def run(out,epochs,seed):
    schema_path=out/"schema.json"
    schema=json.loads(schema_path.read_text())
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    m=pd.read_csv(out/"manifest.tsv",sep="\t",keep_default_na=False)
    x=torch.from_numpy(np.load(out/"features.npy")).to(dev)
    obs=torch.tensor(flags(m),device=dev)
    fit=np.flatnonzero(m.fit)
    ix=torch.tensor(fit,device=dev)
    pairs=np.load(out/"pairs.npy")
    pairs=pairs[m.fit.to_numpy()[pairs].all(1)]
    pg=m.iloc[pairs[:,0]].project_id.to_numpy()
    assert np.array_equal(pg,m.iloc[pairs[:,1]].project_id.to_numpy())
    pools=[pairs[pg==project] for project in np.unique(pg) if (pg==project).sum()>=2]
    model=KrisEncoder(schema).to(dev)
    model.fit_weights(x,obs,ix)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00015)
    history=[]
    print("training",dev,"views",len(ix),"pairs",len(pairs),"parameters",sum(p.numel() for p in model.parameters()),flush=True)
    for epoch in range(epochs):
        model.train()
        losses=[]
        batches=torch.randperm(len(ix),device=dev).split(192)
        for step,b in enumerate(batches):
            rows=ix[b]
            loss=model.masked_loss(x[rows],obs[rows])
            if pools and step%2==0:
                pool=pools[rng.integers(len(pools))]
                selected=pool[rng.choice(len(pool),min(len(pool),48),replace=False)]
                loss=loss+.15*model.align_loss(x[selected[:,0]],x[selected[:,1]])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        history.append(dict(epoch=epoch+1,mean_loss=float(np.mean(losses)),seen=sum(len(b) for b in batches)))
        assert history[-1]["seen"]==len(fit)
        print(f"epoch {epoch+1}/{epochs} loss {np.mean(losses):.4f}",flush=True)
    model.eval()
    cp=dict(state=model.state_dict(),schema_sha256=hashlib.sha256(schema_path.read_bytes()).hexdigest(),
            fit_views=len(fit),fit_projects=sorted(m.iloc[fit].project_id.unique()),mode=out.name,seed=seed,epochs=epochs)
    temp=out/"encoder.partial.pt"
    torch.save(cp,temp)
    temp.replace(out/"encoder.pt")
    pd.DataFrame(history).to_csv(out/"pretraining.tsv",sep="\t",index=False)
    parts=[]; aligned=[]
    with torch.inference_mode():
        for start in range(0,len(m),256):
            z,h=model.encode(x[start:start+256],obs[start:start+256])
            parts.append(z.cpu().numpy());aligned.append(h.cpu().numpy())
    zz,hh=np.vstack(parts),np.vstack(aligned)
    assert len(zz)==len(m) and np.isfinite(zz).all() and np.isfinite(hh).all()
    np.savez(out/"representations.npz",sample_idx=m.sample_idx.to_numpy(),embedding=zz,shared=hh)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--epochs",type=int,default=24)
    args=p.parse_args()
    run(args.directory,args.epochs,42)
