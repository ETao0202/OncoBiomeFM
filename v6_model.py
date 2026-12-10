"""Masked multi-assay encoder for the Kris taxonomic abundance panels."""
import torch
from torch import nn
from torch.nn import functional as F


def block(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.GELU())


def length_scale(x):
    return x / x.square().sum(1,keepdim=True).clamp_min(1).sqrt()


class KrisEncoder(nn.Module):
    def __init__(self, schema):
        super().__init__()
        f, g, n_shared = len(schema["names"]), len(schema["groups"]), len(schema["shared"])
        self.register_buffer("maps", torch.tensor(schema["maps"],dtype=torch.long))
        self.register_buffer("shared", torch.tensor(schema["shared"],dtype=torch.long))
        domains = [a+1 if a else k-1 for a,k in zip(schema["feature_assay"],schema["kingdom"])]
        self.register_buffer("domain",torch.tensor(domains,dtype=torch.long))
        self.g = g
        self.native = block(2*f+4,160)
        self.lineage = block(g,96)
        self.shared_net = nn.Sequential(block(2*n_shared,128),nn.Linear(128,64))
        self.fusion = nn.Sequential(block(320,192),nn.Dropout(.1),nn.Linear(192,128),nn.LayerNorm(128))
        self.detect = nn.Linear(128,f)
        self.abundance = nn.Linear(128,f)
        self.lineage_head = nn.Linear(128,g)
        self.register_buffer("idf",torch.ones(f))
        available = torch.zeros(4,g)
        for mapping in self.maps:
            ok = mapping>=0
            available[self.domain[ok],mapping[ok]]=1
        self.register_buffer("group_domains", available)

    @torch.no_grad()
    def fit_weights(self,x,flags,fit):
        nz = (x[fit]>0).sum(0)
        eligible = flags[fit].sum(0)[self.domain]
        if torch.any(nz>eligible):
            raise ValueError("Positive measurement outside its assay domain")
        self.idf.copy_((1+torch.log((eligible+1)/(nz+1))).clamp(1,6).sqrt())

    def groups(self,x):
        out=x.new_zeros((len(x),self.g))
        for mapping in self.maps:
            ok=mapping>=0
            out.scatter_add_(1,mapping[ok].expand(len(x),-1),x[:,ok])
        return out

    def shared_features(self,groups):
        a=groups[:,self.shared]
        a=a/a.sum(1,keepdim=True).clamp_min(1e-10)
        h=self.shared_net(torch.cat([a.sqrt(),length_scale(torch.log1p(1000*a))],1))
        return F.normalize(h,dim=1)*(a.sum(1,keepdim=True)>0)

    def encode(self,x,flags):
        g=self.groups(x)
        native=self.native(torch.cat([length_scale((x>0).float()*self.idf),
                                      length_scale(torch.log1p(10000*x)*self.idf),flags.float()],1))
        hierarchy=self.lineage(length_scale(torch.log1p(1000*g)))
        shared=self.shared_features(g)
        z=self.fusion(torch.cat([native,hierarchy,shared],1))
        return z,shared

    def masked_loss(self,x,flags):
        # The held-out response includes detected and undetected features of measured domains.
        measured=flags[:,self.domain]
        mask=(torch.rand_like(x)<.25)&measured
        z,_=self.encode(x.masked_fill(mask,0.),flags)
        p=self.detect(z)
        pos=mask&(x>0)
        neg=mask&(x==0)
        def weighted_mean(values,active):
            return (values*active).sum()/active.sum().clamp_min(1)
        detection=.5*(weighted_mean(F.softplus(-p),pos)+weighted_mean(F.softplus(p),neg))
        abundance=weighted_mean(F.smooth_l1_loss(self.abundance(z),torch.log1p(1000*x),reduction="none"),pos)
        target=self.groups(x)
        target=target/target.sum(1,keepdim=True).clamp_min(1e-9)
        avail=(flags.float()@self.group_domains)>0
        lineage=-(target*F.log_softmax(self.lineage_head(z).masked_fill(~avail,-1e4),dim=1)).sum(1).mean()
        return detection+.35*abundance+.12*lineage

    def align_loss(self,w,s):
        a=self.shared_features(self.groups(w))
        b=self.shared_features(self.groups(s))
        ok=(a.abs().sum(1)>0)&(b.abs().sum(1)>0)
        a,b=a[ok],b[ok]
        if len(a)<2:
            return self.shared_net[-1].weight.sum()*0
        similarity=a@b.T/.12
        labels=torch.arange(len(a),device=a.device)
        return .5*(F.cross_entropy(similarity,labels)+F.cross_entropy(similarity.T,labels))
