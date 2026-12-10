"""Inventory Kris, harmonise source labels, and construct leakage groups before fitting."""
import hashlib
import itertools
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from data_prep import _load_and_dedup_matrix
from v6_data import species_reference, taxonomy

OUT = Path("results_kris_pandisease_v2")
KRIS = Path("05_Kris")
V6 = Path("results_kris_v6/full")
PANEL = [
    ("WGS", "B", "bacteria merge", "WGS_species-7117", .005),
    ("WGS", "F", "fungi merge", "WGS_fungi_species-7159", .01),
    ("16S", "B", "bacteria merge", "16S_genus-9607", .005),
    ("ITS", "F", "fungi merge", "ITS_fungi_genus-63", .02),
]
SITES = {
    "lung": ["Adenocarcinoma of Lung", "Carcinoma, Non-Small-Cell Lung", "Lung Neoplasms", "Small Cell Lung Carcinoma"],
    "breast": ["Breast Neoplasms"],
    "colorectal": ["Colonic Neoplasms", "Colorectal Neoplasms", "Rectal Neoplasms"],
    "pancreas": ["Carcinoma, Pancreatic Ductal", "Pancreatic Neoplasms"],
    "liver": ["Carcinoma, Hepatocellular"],
    "brain_meninges": ["Brain Neoplasms", "Glioma", "Meningioma"],
    "melanoma": ["Melanoma"],
    "kidney": ["Carcinoma, Renal Cell"],
    "gynecologic": ["Carcinoma, Ovarian Epithelial", "Endometrial Neoplasms", "Genital Neoplasms, Female",
                    "Ovarian Neoplasms", "Uterine Cervical Neoplasms"],
    "esophagus": ["Esophageal Squamous Cell Carcinoma"],
    "prostate": ["Prostatic Neoplasms"],
    "thyroid": ["Thyroid Neoplasms"],
    "stomach": ["Stomach Neoplasms"],
    "head_neck": ["Squamous Cell Carcinoma of Head and Neck"],
    "hematologic": ["Leukemia, Myelogenous, Chronic, BCR-ABL Positive", "Leukemia, Myelomonocytic, Chronic",
                    "Precursor Cell Lymphoblastic Leukemia-Lymphoma"],
    "neuroblastoma": ["Neuroblastoma"],
}
LABELS = {label: (site, "tumor") for site, names in SITES.items() for label in names}
LABELS.update({
    "Health": ("healthy", "healthy"),
    "Adenomatous Polyps": ("colorectal", "comparator"),
    "Colonic Polyps": ("colorectal", "comparator"),
    "Breast Diseases": ("breast", "comparator"),
    "Carcinoma, Neuroendocrine": ("unspecified", "indeterminate_site"),
    "Gastrointestinal Neoplasms": ("unspecified", "indeterminate_site"),
    "Gastrointestinal Neoplasms and Biliary Tract Neoplasms": ("unspecified", "indeterminate_site"),
})
TEXT = {"therapy": r"immunotherap|checkpoint|anti[- ]pd|pembrolizumab|nivolumab",
        "response": r"non[- ]?respond|responder|partial response|stable disease|progressive disease",
        "time": r"baseline|follow[- ]?up|longitudinal|week [0-9]|pre[- ]treatment|post[- ]treatment",
        "stage": r"stage [0-4IV]|TNM"}


def read(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def save(df, filename):
    df.to_csv(OUT / filename, sep="\t", index=False)


def build():
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(V6 / "manifest.tsv", sep="\t", keep_default_na=False)
    assert np.array_equal(meta.sample_idx, np.arange(len(meta)))
    assert not meta.duplicated(["ena_sample_accession", "assay"]).any()
    ref = species_reference()
    blocks, features, sources = [], [], []
    for panel, (assay, kingdom, folder, stem, _) in enumerate(PANEL):
        raw_meta = KRIS / "metadata" / (stem + "_metadata.tsv")
        data, _ = _load_and_dedup_matrix(KRIS / "outputs_matrix" / folder / (stem + ".tsv"), raw_meta)
        if panel == 1:
            data = data.where(data >= .01, 0.)
            data = data.div(data.sum(axis=1).replace(0, 1), axis=0)
        rows = meta.loc[meta.assay.eq(assay)]
        assert set(data.index).issubset(set(rows.ena_sample_accession))
        block = np.zeros((len(meta), len(data.columns)), np.float32)
        block[rows.sample_idx] = data.reindex(rows.ena_sample_accession, fill_value=0).to_numpy()
        blocks.append(block)
        for taxon in data.columns:
            name = "|".join([assay, kingdom, taxon])
            genus, family, order, _ = taxonomy(SimpleNamespace(full_name=name, family_name="", order_name=""), ref)
            features.append([name, assay, kingdom, panel, genus, family, order])
        sources.append(read(raw_meta).assign(assay=assay))
    X = np.hstack(blocks)
    assert np.isfinite(X).all() and X.min() >= 0
    np.save(OUT / "raw.npy", X, allow_pickle=False)
    taxa = pd.DataFrame(features, columns=["name","assay","kingdom","panel","genus","family","order"])
    assert taxa.name.is_unique
    save(taxa, "raw_taxa.tsv")
    raw = pd.concat(sources, ignore_index=True)
    assert raw.bodysite.str.casefold().eq("fecal").all()
    assert set(raw.phenotype_name) == set(LABELS), set(raw.phenotype_name).symmetric_difference(LABELS)
    # Link projects sharing a publication or a BioSample before forming any split.
    projects = read(KRIS / "metadata/Projects_metadata.tsv")
    links = {p: p for p in raw.project_id.unique()}
    def root(p):
        while p != links[p]:
            p = links[p]
        return p
    def join(ids):
        ids = list(set(ids))
        if ids:
            key = min(root(p) for p in ids)
            for p in ids:
                links[root(p)] = key
    for _, g in projects[projects.public_accession.str.fullmatch(r"[0-9]+") & projects.project_id.isin(links)].groupby("public_accession"):
        join(g.project_id)
    for _, g in raw[["ena_sample_accession","project_id"]].drop_duplicates().groupby("ena_sample_accession"):
        if len(g) > 1:
            join(g.project_id)
    # Conservative links for identical profiles and compatible aliases across projects.
    # Short aliases alone do not establish specimen identity.
    alias = raw[["project_id","ena_sample_alias","ena_sample_accession","phenotype_name","age","sex","bmi","assay"]].drop_duplicates()
    alias = alias[~alias.ena_sample_alias.isin(["","NA","-","unknown"])]
    by_project = {p:g.drop_duplicates("ena_sample_alias").set_index("ena_sample_alias")
                  for p,g in alias.groupby("project_id")}
    audit = []
    repeat_ids = set()
    canonical = {}
    for a,b in itertools.combinations(sorted(by_project),2):
        u,v=by_project[a],by_project[b]
        overlap=u.index.intersection(v.index)
        if not len(overlap):
            continue
        l,r=u.loc[overlap],v.loc[overlap]
        phen=int(l.phenotype_name.eq(r.phenotype_name).sum())
        age_known=(~l.age.isin(["NA","","-"])) & (~r.age.isin(["NA","","-"]))
        age_match=int((age_known & l.age.eq(r.age)).sum())
        linked = len(overlap)>=2 and phen==len(overlap) and age_match==int(age_known.sum())
        if linked:
            join([a,b])
        # The NSCLC source and later re-deposit match exactly by alias,
        # diagnosis and age, with close agreement in reported BMI.
        confirmed = {a,b}=={"PRJNA751792","PRJNA1023797"}
        if confirmed:
            assert linked and len(overlap)==338 and age_match==338
            src=alias[alias.project_id.eq("PRJNA751792")]
            copies=alias[alias.project_id.eq("PRJNA1023797")].merge(src,on=["ena_sample_alias","assay"],
                                                                    suffixes=("_copy","_source"))
            assert copies.ena_sample_accession_copy.nunique()==338
            repeat_ids.update(zip(copies.ena_sample_accession_copy,copies.assay))
            canonical.update(zip(copies.ena_sample_accession_copy,copies.ena_sample_accession_source))
        audit.append([a,b,len(overlap),phen,int(age_known.sum()),age_match,linked,confirmed])
    save(pd.DataFrame(audit,columns=["project_a","project_b","shared_alias","same_phenotype","comparable_age",
                                    "same_age","group_together","confirmed_redeposit"]), "alias_audit.tsv")
    hashes={}
    for row in meta.itertuples():
        values=X[row.sample_idx]
        if (values>0).sum()<30:
            continue
        key=(row.assay,hashlib.sha256(values.tobytes()).digest())
        other=hashes.get(key)
        if other is not None and other!=row.project_id:
            join([other,row.project_id])
        hashes[key]=row.project_id
    meta["repeat_view"]=[(b,a) in repeat_ids for b,a in zip(meta.ena_sample_accession,meta.assay)]
    meta["canonical_biosample"]=[canonical.get(b,b) for b in meta.ena_sample_accession]
    raw["cluster"] = raw.project_id.map(root)
    meta["cluster"] = meta.project_id.map(root)
    raw["site"] = raw.phenotype_name.map(lambda x: LABELS[x][0])
    raw["role"] = raw.phenotype_name.map(lambda x: LABELS[x][1])
    for col in ["site", "role"]:
        lookup = raw.set_index("phenotype_name")[col].to_dict()
        meta[col] = meta.phenotype_name.map(lookup)
    conflicts = raw.groupby("ena_sample_accession").phenotype_name.nunique().gt(1)
    meta["conflict"] = meta.ena_sample_accession.map(conflicts)
    assert meta.conflict.notna().all()
    meta["nonempty"] = X.sum(1)>0
    save(meta, "manifest.tsv")
    save(raw[["site","cluster"]].drop_duplicates(), "site_clusters.tsv")
    inventory = meta.groupby(["phenotype_name","site","role"]).agg(
        biosamples=("ena_sample_accession","nunique"), after_confirmed_redeposit=("canonical_biosample","nunique"), views=("sample_idx","size"),
        projects=("project_id","nunique"), clusters=("cluster","nunique")).reset_index()
    save(inventory, "phenotype_inventory.tsv")
    coverage = []
    for col in ["age","sex","bmi","country","antibiotic_use","bodysite"]:
        vals = raw[col].str.strip()
        ok = ~vals.str.lower().isin(["","na","n/a","nan","unknown","-","not provided","not applicable","missing"])
        if col in ("age","bmi"):
            nums = pd.to_numeric(vals, errors="coerce")
            ok = nums.between(0,115) if col == "age" else nums.between(8,85)
        if col == "antibiotic_use":
            ok = vals.str.casefold().isin(["yes","no","true","false","0","1"])
        sub = raw[ok]
        coverage.append([col, sub.ena_sample_accession.nunique(),sub.project_id.nunique()])
    save(pd.DataFrame(coverage, columns=["field","biosamples_with_value","projects_with_value"]), "clinical_coverage.tsv")
    leads = []
    for name, pattern in TEXT.items():
        hit = raw.sample_description.str.contains(pattern, case=False, regex=True, na=False)
        for project, g in raw[hit].groupby("project_id"):
            leads.append([name,project,g.ena_sample_accession.nunique()])
    save(pd.DataFrame(leads,columns=["text_hint","project_id","biosamples"]), "clinical_text_leads.tsv")
    clean = meta.loc[~meta.conflict & meta.nonempty & ~meta.repeat_view]
    counts = clean.groupby(["site","role","project_id","assay"]).size().rename("n").reset_index()
    healthy = counts.loc[counts.role.eq("healthy"), ["project_id","assay","n"]].rename(columns={"n":"n_healthy"})
    design = counts.loc[counts.role.eq("tumor")].merge(healthy,on=["project_id","assay"],how="left").fillna({"n_healthy":0})
    design["eligible"] = design.n.ge(10) & design.n_healthy.ge(10)
    save(design, "design.tsv")
    print("coverage",len(inventory),meta.ena_sample_accession.nunique(),meta.project_id.nunique(),
          meta.cluster.nunique(),"label_conflicts",int(conflicts.sum()),flush=True)
    print(design[design.eligible].groupby(["site","assay"]).size().to_string(),flush=True)


if __name__ == "__main__":
    build()
