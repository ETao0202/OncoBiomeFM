"""Signed integrated gradients on the fixed observed-input representation of a v6 logit."""
import numpy as np
import torch
from torch.nn import functional as F
from oncobiome.v6_model import length_scale


def parts(model,x,flags):
    g=model.groups(x)
    a=g[:,model.shared]
    a=a/a.sum(1,keepdim=True).clamp_min(1e-10)
    return [length_scale((x>0).float()*model.idf),length_scale(torch.log1p(10000*x)*model.idf),
            flags.float(),length_scale(torch.log1p(1000*g)),a.sqrt(),length_scale(torch.log1p(1000*a)),
            (a.sum(1,keepdim=True)>0).float()]


def from_parts(model,p,space="fused128"):
    present,abundance,flags,lineage,sqrt,log,gate=p
    native=model.native(torch.cat([present,abundance,flags],1))
    tree=model.lineage(lineage)
    shared=F.normalize(model.shared_net(torch.cat([sqrt,log],1)),dim=1)*gate
    if space=="shared64":
        # Keep all input blocks connected for a common attribution API.
        return shared+0*(native.sum(1,keepdim=True)+tree.sum(1,keepdim=True))
    return model.fusion(torch.cat([native,tree,shared],1))


def coefficients(scaler,head):
    coef=head.coef_[0]/scaler.scale_
    return torch.tensor(coef,dtype=torch.float32),float(head.intercept_[0]-coef@scaler.mean_)


@torch.no_grad()
def references(model,x,flags,train):
    """Healthy training means by observed channel pattern, with an assay-specific fallback."""
    refs={}
    for flag in np.unique(flags[train],axis=0):
        ids=train[np.all(flags[train]==flag,axis=1)]
        sums=None
        for at in range(0,len(ids),128):
            group=ids[at:at+128]
            p=parts(model,torch.from_numpy(x[group].copy()),torch.from_numpy(flags[group]))
            current=[v.sum(0).double() for v in p]
            sums=current if sums is None else [a+b for a,b in zip(sums,current)]
        refs[tuple(flag.astype(int))]=[v.float()/len(ids) for v in sums]
    return refs


def reference_for(refs,flag):
    key=tuple(flag.astype(int))
    if key in refs:return refs[key],False
    # Remain within the assay. WGS may lack a separately observed fungal channel.
    options=[k for k in refs if k[2:]==key[2:]]
    if not options:raise ValueError("No compatible healthy source reference")
    best=min(options,key=lambda k:(sum(a!=b for a,b in zip(key,k)),k))
    return refs[best],True


def explain(model,x,flags,refs,coef,intercept,nodes=24,space="fused128"):
    with torch.no_grad():
        endpoint=parts(model,x,flags)
        selected=[reference_for(refs,v) for v in flags.numpy()]
        base=[torch.stack([r[j] for r,_ in selected]) for j in range(len(endpoint))]
        base[2]=endpoint[2].clone()
        delta=[a-b for a,b in zip(endpoint,base)]
        logit=from_parts(model,endpoint,space)@coef+intercept
        reference=from_parts(model,base,space)@coef+intercept
    gradients=[torch.zeros_like(a) for a in delta]
    q,w=np.polynomial.legendre.leggauss(nodes)
    for alpha,weight in zip((q+1)/2,w/2):
        p=[(b+float(alpha)*d).requires_grad_(True) for b,d in zip(base,delta)]
        g=torch.autograd.grad((from_parts(model,p,space)@coef).sum(),p)
        for acc,grad in zip(gradients,g):acc.add_(grad.detach(),alpha=float(weight))
    ig=[g*d for g,d in zip(gradients,delta)]
    contrib=torch.cat([ig[0]+ig[1],ig[3],ig[4]+ig[5],ig[6]],1)
    residual=(logit-reference)-contrib.sum(1)
    if residual.abs().max().item()>3e-3 and nodes<96:
        return explain(model,x,flags,refs,coef,intercept,nodes*2,space)
    return contrib.detach().numpy(),logit.numpy(),reference.numpy(),residual.numpy(),np.array([b for _,b in selected])


def names(schema):
    return (["Native|"+n for n in schema["names"]]+["Lineage|"+n for n in schema["groups"]]+
            ["Shared|"+schema["groups"][j] for j in schema["shared"]]+["QC|shared_observed"])
