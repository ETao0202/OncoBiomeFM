"""Load assay-level abundance tables and map leaf taxa to the frozen vocabulary."""
import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

RANKS = "kpcofgst"


def normalized(value):
    return re.sub(r"\s+", "_", value.strip()).casefold()


def feature(raw, assay, lookup, genus_input=False):
    """Return the measurement domain and optional panel index; skip other ranks."""
    name = raw.strip()
    if name.startswith(("16S|", "WGS|", "ITS|")):
        parts = name.split("|", 2)
        kingdoms={"WGS":("B","F"),"16S":("B",),"ITS":("F",)}
        if len(parts) != 3 or parts[0] != assay or parts[1] not in kingdoms[assay]:
            raise ValueError(f"Feature {raw} is incompatible with {assay}.")
        return parts[1], lookup.get((parts[1], normalized(parts[2])))
    tokens = re.split(r"[|;]", name)
    ranks = {}
    for token in tokens:
        token = token.strip()
        m = re.fullmatch(r"(?:([dkpcofgst])__|D_([0-6])__)(.*)", token, re.I)
        if m:
            rank = (m[1] or RANKS[int(m[2])]).lower()
            ranks["k" if rank == "d" else rank] = m[3].strip()
    if ranks:
        expected = "s" if assay == "WGS" and not genus_input else "g"
        if list(ranks)[-1] != expected:
            return None
        name = ranks[expected]
        kingdom = ranks.get("k", "").casefold()
        fungal = kingdom == "fungi" or ranks.get("p", "").casefold() in {
            "ascomycota","basidiomycota","mucoromycota","chytridiomycota","microsporidia"}
        if assay=="ITS":
            if kingdom in {"bacteria","archaea","viruses"}:
                return None
            return "F",lookup.get(("F",normalized(name)))
        if kingdom and kingdom != "bacteria" and not fungal:
            return None
    else:
        fungal = False
        if name.casefold() in {"unclassified","unknown","unmapped","unassigned"}:
            return None
    key = normalized(name)
    if assay=="ITS":
        return "F",lookup.get(("F",key))
    group = "F" if fungal or (("F", key) in lookup and ("B", key) not in lookup) else "B"
    if assay == "16S" and group != "B":
        return None
    return group, lookup.get((group, key))


def read_table(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = []
    metaphlan = any(line.lower().startswith(("#clade_name\t","clade_name\t")) for line in text.splitlines())
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            first = re.split("[\t,]", line, maxsplit=1)[0].lower().strip()
            if metaphlan and first in {"#sampleid","#sample id"}:
                continue
            if first not in {"#clade_name","#otu id","#sampleid","#sample id","#taxonomy"}:
                continue
            line = line[1:]
        lines.append(line)
    if not lines:
        raise ValueError("The abundance table is empty.")
    sep = "\t" if "\t" in lines[0] else ","
    header = next(csv.reader([lines[0]], delimiter=sep))
    if len(header) < 2 or len(set(header)) != len(header):
        raise ValueError("Use unique column names and a TSV or CSV delimiter.")
    table = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, dtype=str, keep_default_na=False)
    table = table.set_index(table.columns[0])
    if not table.index.is_unique or any(not str(v).strip() for v in table.index):
        raise ValueError("The first column requires unique, nonempty identifiers.")
    return table


def prepare(path, assay, schema, orientation="auto", genus_input=False):
    if assay not in {"WGS","16S","ITS"}:
        raise ValueError("Choose WGS, 16S or ITS.")
    lookup = {}
    for i, col in enumerate(schema["names"]):
        platform, group, taxon = col.split("|", 2)
        if platform == assay:
            key = group, normalized(taxon)
            if key in lookup: raise ValueError("Ambiguous normalized panel entries.")
            lookup[key] = i
    table = read_table(path)
    axis_name = str(table.index.name).lower()
    if orientation == "auto":
        if axis_name in {"clade_name","otu id","taxonomy","taxon","taxa","feature id","featureid"}:
            orientation = "rows"
        elif axis_name in {"sample_id","sample id","sampleid","biosample"}:
            orientation = "columns"
        else:
            def hits(values):
                return any((item := feature(str(v), assay, lookup,genus_input)) is not None and item[1] is not None for v in values)
            rows, cols = hits(table.index), hits(table.columns)
            if rows == cols:
                raise ValueError("Cannot infer orientation. Set --taxa-in-rows or --taxa-in-columns.")
            orientation = "rows" if rows else "columns"
    if orientation == "rows":
        table = table.drop(columns=["NCBI_tax_id","additional_species","clade_taxid"],errors="ignore")
        if list(table.columns) == ["relative_abundance"]:
            table.columns = [Path(path).stem]
        table = table.T
    elif orientation != "columns":
        raise ValueError("Unsupported orientation.")
    table.index.name = "sample_id"
    if not len(table) or not table.index.is_unique or any(not str(v).strip() for v in table.index):
        raise ValueError("Supply at least one specimen and unique, nonempty sample IDs.")
    plans = [feature(name, assay, lookup,genus_input) for name in table.columns]
    if not any(item is not None and item[1] is not None for item in plans):
        raise ValueError(f"No taxa matched the {assay} panel. Check rank, orientation and nomenclature.")
    matrix = np.zeros((len(table), len(schema["names"])), dtype=np.float32)
    flags = np.zeros((len(table), 4), dtype=bool)
    input_n = np.zeros(len(table), dtype=int)
    matched_n = np.zeros_like(input_n)
    total_mass = np.zeros(len(table))
    matched_mass = np.zeros(len(table))
    channels={"WGS":[("B",0),("F",1)],"16S":[("B",2)],"ITS":[("F",3)]}
    if genus_input and assay=="WGS":
        channels["WGS"]=[("B",0)]
    for group, flag in channels[assay]:
        cols = [i for i,p in enumerate(plans) if p is not None and p[0] == group]
        if not cols: continue
        vals = table.iloc[:,cols].to_numpy(dtype=np.float32,copy=True)
        if not np.isfinite(vals).all() or (vals < 0).any():
            raise ValueError("Abundances must be finite and nonnegative.")
        known = np.array([plans[i][1] is not None for i in cols])
        total_mass += vals.sum(1,dtype=np.float64)
        matched_mass += vals[:,known].sum(1,dtype=np.float64)
        input_n += (vals > 0).sum(1)
        matched_n += (vals[:,known] > 0).sum(1)
        sums = vals.sum(1,keepdims=True)
        flags[:,flag] = sums[:,0] > 0
        vals /= np.where(sums > 0, sums, 1)
        if assay=="WGS" and group=="F":
            vals[vals < .01] = 0
            sums = vals.sum(1,keepdims=True)
            vals /= np.where(sums > 0,sums,1)
        for j, src in enumerate(cols):
            idx = plans[src][1]
            if idx is not None: matrix[:,idx] += vals[:,j]
    qc = pd.DataFrame({
        "matched_nonzero_taxa":(matrix > 0).sum(1), "input_nonzero_features":input_n,
        "matched_feature_fraction":np.divide(matched_n,input_n,out=np.zeros(len(table)),where=input_n>0),
        "matched_abundance_fraction":np.divide(matched_mass,total_mass,out=np.zeros(len(table)),where=total_mass>0)
    }, index=table.index)
    return matrix, flags, qc
