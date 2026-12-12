"""Retrieve nearby research profiles within or across sequencing assays using cosine similarity."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from oncobiome.inference import DEFAULT_RELEASE, run

COLUMNS=["query_sample","rank","neighbor_sample","cosine_similarity","space",
         "valid_candidates","top1_minus_second","query_assay","reference_assay"]


def coordinates(space):
    return [f"shared_{i:03d}" for i in range(64)] if space=="shared64" else [f"z_{i:03d}" for i in range(128)]


def load_profiles(path,assay,release,orientation,space):
    with Path(path).open(encoding="utf-8-sig") as f:
        header=f.readline()
    delimiter="\t" if "\t" in header else ","
    names=header.rstrip().split(delimiter)
    target=coordinates(space)
    if any(name in {"z_000","shared_000"} for name in names[1:]):
        if names[0]!="sample_id" or not set(target)<=set(names) or len(set(names))!=len(names):
            raise ValueError("Embedding file requires sample_id and every requested coordinate exactly once.")
        matrix=pd.read_csv(path,sep=delimiter,dtype={"sample_id":str}).set_index("sample_id")[target]
    else:
        _,emb=run(path,assay,release,orientation)
        matrix=emb[target]
    if matrix.index.hasnans or matrix.index.duplicated().any() or any(not str(i).strip() for i in matrix.index):
        raise ValueError("Expect unique, nonempty sample IDs.")
    a=matrix.to_numpy(dtype=float)
    finite=np.isfinite(a).all(axis=1)
    a[~finite]=0
    n=np.linalg.norm(a,axis=1,keepdims=True)
    return a/np.maximum(n,1e-12),matrix.index.to_numpy(),finite&(n[:,0]>1e-9)


def find_similar(query_tsv,assay,release=DEFAULT_RELEASE,orientation="auto",reference_tsv=None,
                 space="fused128",top_k=5,reference_assay=None,reference_orientation="auto",exclude_matching_ids=False):
    if top_k<1 or space not in {"fused128","shared64"}:
        raise ValueError("Select a supported space and positive top-k.")
    reference_assay=reference_assay or assay
    if reference_tsv is None and reference_assay!=assay:
        raise ValueError("Cross-assay retrieval requires a reference table.")
    q,ids,valid=load_profiles(query_tsv,assay,release,orientation,space)
    same=reference_tsv is None or Path(reference_tsv).resolve()==Path(query_tsv).resolve()
    if same:
        if assay!=reference_assay: raise ValueError("A single abundance file cannot represent two assays.")
        r,rids,rok=q,ids,valid
    else:
        r,rids,rok=load_profiles(reference_tsv,reference_assay,release,reference_orientation,space)
    rows=[]
    for i in np.flatnonzero(valid):
        scores=np.clip(r@q[i],-1,1)
        allowed=rok.copy()
        if same or exclude_matching_ids:
            allowed &= rids!=ids[i]
        candidates=np.flatnonzero(allowed)
        if not len(candidates): continue
        order=candidates[np.lexsort((rids[candidates].astype(str),-scores[candidates]))]
        margin=scores[order[0]]-scores[order[1]] if len(order)>1 else np.nan
        for rank,j in enumerate(order[:top_k],1):
            rows.append((ids[i],rank,rids[j],scores[j],space,len(order),margin,assay,reference_assay))
    return pd.DataFrame(rows,columns=COLUMNS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--assay",required=True,choices=["WGS","16S","ITS"])
    p.add_argument("--reference",type=Path)
    p.add_argument("--reference-assay",choices=["WGS","16S","ITS"])
    p.add_argument("--reference-orientation",choices=["auto","rows","columns"],default="auto")
    p.add_argument("--exclude-matching-ids",action="store_true")
    p.add_argument("--space",choices=["shared64","fused128"],default="fused128")
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--release",type=Path,default=DEFAULT_RELEASE)
    p.add_argument("--out",type=Path,required=True)
    axis=p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows",dest="orientation",action="store_const",const="rows")
    axis.add_argument("--taxa-in-columns",dest="orientation",action="store_const",const="columns")
    p.set_defaults(orientation="auto")
    a=p.parse_args()
    find_similar(a.input,a.assay,a.release,a.orientation,a.reference,a.space,a.top_k,a.reference_assay,
                 a.reference_orientation,a.exclude_matching_ids).to_csv(a.out,sep="\t",index=False,na_rep="NA")


if __name__=="__main__":
    main()
