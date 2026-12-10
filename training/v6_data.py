"""Construct frozen panel layouts for the evaluation and the full Kris release."""
import argparse
import bz2
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from data_prep import _load_and_dedup_matrix

OUT = Path("results_kris_v6")
BASE = Path("data_prepared_v2")
STRICT = Path("results_kris_own_v5")
ASSAYS = ("WGS", "16S", "ITS")


def normal(value):
    return re.sub(r"\s+", "_", value.strip().replace("[", "").replace("]", "")).casefold()


def ranks(line):
    return dict((k, v) for k, v in re.findall(r"(?:^|[;|])\s*([kpcofgst])__([^;|]*)", line))


def species_reference():
    paths = defaultdict(set)
    with bz2.open(BASE / "_taxdump/mpa_vJan26_species.txt.bz2", "rt") as f:
        for line in f:
            columns = line.rstrip().split("\t")
            if len(columns) < 2:
                continue
            d = ranks(columns[1])
            tax = tuple(normal(d.get(k, "")) for k in ("g", "f", "o"))
            if not tax[0] or "," in tax[0]:
                continue
            for name in [columns[0], *d.get("s", "").split(",")]:
                if name:
                    paths[normal(name)].add(tax)
    return paths


def taxonomy(row, ref):
    assay, kingdom, raw = row.full_name.split("|", 2)
    name = normal(raw)
    family, order = normal(row.family_name), normal(row.order_name)
    embedded = ranks(raw)
    if embedded:
        return normal(embedded.get("g", "")), normal(embedded.get("f", "")), normal(embedded.get("o", "")), "explicit_lineage"
    if assay == "WGS":
        key = re.sub(r"_clade_[a-z0-9]+$", "", name)
        ref_hits = ref.get(key, set())
        if len(ref_hits) == 1:
            return next(iter(ref_hits)) + ("reference_species",)
        if len(ref_hits) > 1:
            return "", family, order, "ambiguous_species"
        words = name.split("_")
        if words[0] == "candidatus":
            genus = "_".join(words[:2]) if len(words) >= 3 else ""
        else:
            genus = words[0] if len(words) >= 2 else ""
    else:
        genus = name
    if (genus in {"", "candidatus", "uncultured", "unclassified", "unknown", "bacterium", "fungus"}
            or genus.endswith(("ales", "aceae")) or re.fullmatch(r"(?:sgb|asv|otu)\d+",genus)):
        genus = ""
    return genus, family, order, "source_name" if genus else "unresolved_genus"


def build(mode):
    data = BASE if mode == "full" else STRICT / "data"
    out = OUT / mode
    out.mkdir(exist_ok=True, parents=True)
    meta = pd.read_csv(data / "samples_meta.tsv", sep="\t", keep_default_na=False)
    manifest = pd.read_csv(STRICT / "pretraining_split.tsv", sep="\t", keep_default_na=False)
    keys = ["sample_idx","project_id","ena_sample_accession","assay"]
    pd.testing.assert_frame_equal(meta[keys],manifest[keys])
    meta["fit"] = True if mode == "full" else manifest.split.eq("train")
    meta["split"] = "full" if mode == "full" else manifest.split
    assert meta.groupby("ena_sample_accession").fit.nunique().max() == 1
    assert np.array_equal(meta.sample_idx, np.arange(len(meta)))
    v = pd.read_csv(data / "vocab_4level_v5.tsv", sep="\t", keep_default_na=False).sort_values("token_id")
    names = pd.Index(v.full_name)
    if not names.is_unique:
        raise ValueError("Nonunique panel identifiers")
    X = np.zeros((len(meta),len(names)),np.float32)
    for assay in ("WGS","16S"):
        with np.load(data / f"dense_{assay.lower()}.npz") as z:
            ix, cols = z["sample_idx"], names.get_indexer(z["taxa"])
            assert (cols>=0).all() and meta.iloc[ix].assay.eq(assay).all()
            X[np.ix_(ix,cols)] = z["X"]
    raw = Path("05_Kris")
    its, _ = _load_and_dedup_matrix(raw/"outputs_matrix/fungi merge/ITS_fungi_genus-63.tsv",raw/"metadata/ITS_fungi_genus-63_metadata.tsv")
    rows = meta[meta.assay.eq("ITS")]
    its.columns = ["ITS|F|"+c for c in its.columns]
    cols = np.flatnonzero(v.assay_origin.eq("ITS"))
    X[np.ix_(rows.sample_idx,cols)] = its.loc[rows.ena_sample_accession,names[cols]].to_numpy()
    assert np.isfinite(X).all() and X.min()>=0
    ref = species_reference()
    group_names, maps, sources = [], [[],[],[]], []
    group_pos = {}
    for row in v.itertuples(index=False):
        genus,family,order,source = taxonomy(row,ref)
        for rank, (key, value) in enumerate(zip(("g","f","o"),(genus,family,order))):
            label = f"{row.kingdom_id}|{key}|{value}"
            if value and label not in group_pos:
                group_pos[label]=len(group_names)
                group_names.append(label)
            maps[rank].append(group_pos[label] if value else -1)
        sources.append((genus,family,order,source))
    lineage = pd.DataFrame(sources,columns=["v6_genus","v6_family","v6_order","mapping_source"])
    pd.concat([v.reset_index(drop=True),lineage],axis=1).to_csv(out/"taxonomy.tsv",sep="\t",index=False)
    gv = np.array(maps[0]); w = v.assay_origin.eq("WGS") & v.kingdom_id.eq(1)
    s = v.assay_origin.eq("16S") & v.kingdom_id.eq(1)
    shared = sorted(int(i) for i in (set(gv[w]) & set(gv[s]))-{-1})
    schema = dict(names=names.tolist(),assays=list(ASSAYS), feature_assay=[ASSAYS.index(a) for a in v.assay_origin],
                  kingdom=v.kingdom_id.astype(int).tolist(),groups=group_names,maps=maps,shared=shared)
    if any(n.endswith("|g|candidatus") for n in group_names) or not shared:
        raise ValueError("Invalid genus mapping")
    (out/"schema.json").write_text(json.dumps(schema))
    meta.to_csv(out/"manifest.tsv",sep="\t",index=False)
    np.save(out/"features.npy", X, allow_pickle=False)
    pairs = pd.read_csv(data/"paired_wgs_16s.tsv",sep="\t")[["wgs_idx","s16_idx"]].to_numpy()
    assert np.array_equal(meta.iloc[pairs[:,0]].ena_sample_accession.to_numpy(),meta.iloc[pairs[:,1]].ena_sample_accession.to_numpy())
    np.save(out/"pairs.npy",pairs)
    audit = dict(views=len(X),biosamples=meta.ena_sample_accession.nunique(),projects=meta.project_id.nunique(),
                 fit_views=int(meta.fit.sum()),fit_projects=meta.loc[meta.fit,"project_id"].nunique(),
                 views_by_assay=meta.assay.value_counts().to_dict(),paired_biosamples=len(pairs),
                 fit_pairs=int((meta.fit.to_numpy()[pairs].all(1)).sum()),features=len(names),shared_genera=len(shared),
                 empty_profiles=int((X.sum(1)==0).sum()))
    (out/"input_audit.json").write_text(json.dumps(audit,indent=2))
    print(mode,audit,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode", choices=("full","strict"))
    build(p.parse_args().mode)
