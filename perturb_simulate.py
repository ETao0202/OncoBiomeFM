"""Measure the frozen model's sensitivity to a declared change in an abundance table."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from oncobiome.inference import DEFAULT_RELEASE, run
from oncobiome.profiles import feature, normalized, read_table


def simulate(input_file, assay, release, changes, taxa_in_rows=False):
    """Use the default same-assay fused head and the unmodified inference preprocessing."""
    if len(changes) not in [1, 2]:
        raise ValueError("Specify one or two distinct taxa")
    schema = json.loads((release / "schema.json").read_text())
    lookup = {}
    for i, full in enumerate(schema["names"]):
        platform, kingdom, name = full.split("|", 2)
        if platform == assay:
            lookup[kingdom, normalized(name)] = i
    values = read_table(input_file)
    if taxa_in_rows:
        values = values.drop(columns=["NCBI_tax_id","additional_species","clade_taxid"], errors="ignore").T
        if values.index.tolist() == ["relative_abundance"]:
            values.index = [Path(input_file).stem]
    values.index.name = "sample_id"
    mapped = {}
    for col in values:
        match = feature(col, assay, lookup)
        if match and match[1] is not None:
            mapped.setdefault(match[1], []).append(col)
    indices = []
    for name, factor in changes:
        match = feature(name, assay, lookup)
        if not match or match[1] not in mapped:
            raise ValueError(f"Requested feature absent or unmatched in this table: {name}")
        if not np.isfinite(factor) or factor < 0:
            raise ValueError("Multipliers must be finite and nonnegative")
        if match[1] in indices:
            raise ValueError("Two changes resolve to the same panel feature")
        indices.append(match[1])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"profile.tsv"
        def inference(selected):
            table = values.copy()
            for j in selected:
                cols = mapped[indices[j]]
                table[cols] = table[cols].astype(float) * changes[j][1]
            table.to_csv(path, sep="\t")
            scores, embeddings = run(path, assay, release, "columns")
            return scores, embeddings.filter(regex="^z_").to_numpy()
        base, z0 = inference([])
        out = base[["research_score", "matched_nonzero_taxa"]].rename(columns={
            "research_score":"original_score", "matched_nonzero_taxa":"original_matched_nonzero"})
        single_scores = []
        for j, (_, factor) in enumerate(changes):
            one, z = inference([j])
            single_scores.append(one.research_score)
            out[f"taxon_{j+1}"] = schema["names"][indices[j]]
            out[f"factor_{j+1}"] = factor
            out[f"delta_score_{j+1}"] = one.research_score - base.research_score
        if len(changes) == 2:
            changed, z = inference([0, 1])
            out["pair_interaction_score"] = changed.research_score - single_scores[0] - single_scores[1] + base.research_score
        else:
            changed = one
        out["modified_score"] = changed.research_score
        out["modified_matched_nonzero"] = changed.matched_nonzero_taxa
        out["delta_score"] = changed.research_score - base.research_score
        out["embedding_l2"] = np.linalg.norm(z-z0, axis=1)
        out["status"] = np.select([base.research_score.isna(),changed.research_score.isna()],
                                   ["unscoreable_input","unscoreable_after_change"],default="scored")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--assay", choices=["16S","WGS"], required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    p.add_argument("--change", nargs=2, action="append", required=True, metavar=("TAXON","MULTIPLIER"))
    p.add_argument("--taxa-in-rows", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    changes = [(name, float(factor)) for name,factor in a.change]
    out = simulate(a.input, a.assay, a.release, changes, a.taxa_in_rows)
    out.to_csv(a.out, sep="\t", na_rep="NA")


if __name__ == "__main__":
    main()
