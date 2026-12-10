"""Evaluate the official frozen MBEmbed release on the original matched WGS folds.

Run from the original study workspace with the MBEmbed author module, original
compare_frozen.py, make_tables.py and their study dependencies on PYTHONPATH.
"""
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from embed_new_samples import DETECTION_THRESHOLD, get_sample_representations, load_species_reference
from compare_frozen import PUB, evaluate
from make_tables import compare


def main():
    atlas=Path("results_kris_pandisease_v2")
    meta=pd.read_csv(atlas/"manifest.tsv",sep="\t")
    taxa=pd.read_csv(atlas/"raw_taxa.tsv",sep="\t")
    raw=np.load(atlas/"raw.npy",mmap_mode="r")
    assert np.array_equal(np.arange(len(raw)),meta.sample_idx)
    col=np.flatnonzero(taxa.assay.eq("WGS") & taxa.kingdom.eq("B"))
    rows=np.flatnonzero(meta.assay.eq("WGS"))
    _,names,allowed=load_species_reference()
    def norm(s):return re.sub(r"\s+","_",s.strip()).casefold()
    lookup={norm(n):n for n,ok in zip(names,allowed) if ok and n.casefold()!="unknown"}
    original=[s.split("|",2)[2] for s in taxa.name.iloc[col]]
    keys=[lookup.get(norm(n),"unused::"+n) for n in original]
    emb=[]; retained=[]
    for part in np.array_split(rows, max(1,int(np.ceil(len(rows)/256)))):
        df=pd.DataFrame(raw[np.ix_(part,col)],index=part,columns=keys).T.groupby(level=0,sort=False).sum().T
        seen=[k for k in df if k in set(lookup.values())]
        sums=df.sum(axis=1)
        valid=df.loc[:,seen].div(sums.replace(0,np.nan),axis=0).ge(DETECTION_THRESHOLD).any(axis=1)
        if not valid.any():continue
        x=get_sample_representations(df.loc[valid])
        retained.extend(x.index);emb.append(x.to_numpy(dtype=np.float32))
    z=PUB/"mbembed_author.npz"
    np.savez(z,sample_idx=np.asarray(retained),X=np.vstack(emb))
    for target in ("breast","colorectal","pancreas","neuroblastoma"):
        evaluate(target,"MBEmbed",z)
    _,summary=compare("MBEmbed",4)
    summary.to_csv(PUB/"MBEmbed_matched_summary.tsv",sep="\t",index=False)
    report={"author_commit":"c69ac968ab3061f423ca7a09436ab4622f60ba95","n_wgs_views":len(rows),
            "n_encoder_valid":len(retained),"n_matched_species_names":len(set(keys)&set(lookup.values())),
            "n_reference_unique_nonunknown_names":len(lookup)}
    (PUB/"MBEmbed_coverage.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":main()
