#!/usr/bin/env python3
"""
Step 1 (v2): Unified Multi-Kingdom & Multi-Assay Data Preparation for OncoBiomeFM.

v2 Upgrades (grounded in ARIS Layer 1 audit of v1 Job 8919120):
  1. Fungal background denoising: WGS_fungi_species-7159.tsv has a dense non-zero floor
     (73/76 species > 0 per sample). Thresholding at >= 1% within-fungal abundance
     retains genuinely detected fungi (~22/sample) without drowning bacterial tokens.
  2. Within-kingdom quantile binning: Bacteria and Fungi are quantile-binned separately
     so fungal abundance never displaces bacterial rank bins; bacteria are ordered first
     in sequence slots so rare bacterial oncomicrobes are never truncated.
  3. Synthetic WGS -> pseudo-16S genus views: Collapses WGS bacterial species into
     shared 16S bacterial genera across all 4,744 WGS samples, augmenting the 352 real
     paired WGS <-> 16S BioSamples to prevent InfoNCE overfitting during pretraining.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


ASSAY_WGS = 1
ASSAY_16S = 2
ASSAY_ITS = 3

KINGDOM_BACTERIA = 1
KINGDOM_FUNGI = 2


def _load_and_dedup_matrix(mat_path: Path, meta_path: Path):
    """Load taxon x run matrix, normalize columns to sum=1, average per BioSample."""
    mat = pd.read_csv(mat_path, sep="\t", index_col=0)
    meta = pd.read_csv(meta_path, sep="\t", dtype=str, keep_default_na=False)
    meta = meta.set_index("run_id").loc[mat.columns]

    X = mat.to_numpy(np.float64, copy=True)
    X[X < 0] = 0.0
    col_sums = X.sum(axis=0, keepdims=True)
    col_sums[col_sums <= 0] = 1.0
    X /= col_sums

    df = pd.DataFrame(X.T, index=meta["ena_sample_accession"], columns=mat.index)
    df = df.groupby(level=0, sort=False).mean()

    meta_cols = [c for c in ["project_id", "phenotype_name", "phenotype_id", "country", "age", "sex", "bmi"] if c in meta.columns]
    bs_meta = meta.groupby("ena_sample_accession", sort=False)[meta_cols].first().loc[df.index]
    bs_meta["n_runs"] = meta.groupby("ena_sample_accession", sort=False).size().loc[df.index].to_numpy()
    return df, bs_meta


def _extract_genus(taxon_name: str, is_species: bool) -> str:
    """Extract normalized genus string from MetaPhlAn4/Greengenes2/UNITE taxon name."""
    name = taxon_name.strip().lstrip("[").rstrip("]")
    if is_species:
        first = name.split("_")[0].lstrip("[").rstrip("]")
        return first
    # 16S Greengenes2 genera sometimes carry GTDB suffixes like Bacteroides_H -> Bacteroides
    parts = name.split("_")
    if len(parts) >= 2 and len(parts[-1]) == 1 and parts[-1].isalpha():
        return "_".join(parts[:-1])
    return name


def _tokenize_df(df: pd.DataFrame, token_ids: np.ndarray, kingdom_ids: np.ndarray,
                 assay_id: int, max_len: int, n_bins: int):
    """
    Convert dense BioSample x Taxon dataframe into sparse padded token arrays.
    Computes within-kingdom quantile bins so fungal noise never shifts bacterial bins.
    """
    X = df.to_numpy(np.float32, copy=False)
    N = X.shape[0]
    sp_ids = np.zeros((N, max_len), dtype=np.int32)
    bin_ids = np.zeros((N, max_len), dtype=np.int16)
    log_ab = np.zeros((N, max_len), dtype=np.float32)
    pad_mask = np.ones((N, max_len), dtype=bool)
    seq_lens = np.zeros(N, dtype=np.int32)

    is_bac_col = (kingdom_ids == KINGDOM_BACTERIA)
    is_fun_col = (kingdom_ids == KINGDOM_FUNGI)

    for i in range(N):
        row = X[i]
        parts_tid, parts_bin, parts_la = [], [], []

        for mask_k, cap_k in [(is_bac_col, max_len - 40), (is_fun_col, 40)]:
            nz_local = np.flatnonzero((row > 0) & mask_k)
            if len(nz_local) == 0:
                continue
            vals = row[nz_local]
            order = np.argsort(-vals)
            if len(order) > cap_k:
                order = order[:cap_k]
            nz_local = nz_local[order]
            vals = vals[order]
            Lk = len(nz_local)
            ranks = np.linspace(n_bins, 1, Lk, endpoint=True)
            bins = np.clip(np.round(ranks).astype(np.int16), 1, n_bins)
            la = (np.log10(vals + 1e-6) + 3.0) / 3.0
            parts_tid.append(token_ids[nz_local])
            parts_bin.append(bins)
            parts_la.append(la)

        if not parts_tid:
            continue
        tids = np.concatenate(parts_tid)[:max_len]
        bins = np.concatenate(parts_bin)[:max_len]
        las = np.concatenate(parts_la)[:max_len]
        L = len(tids)
        seq_lens[i] = L
        sp_ids[i, :L] = tids
        bin_ids[i, :L] = bins
        log_ab[i, :L] = las
        pad_mask[i, :L] = False

    assay_arr = np.full(N, assay_id, dtype=np.int16)
    return sp_ids, bin_ids, log_ab, pad_mask, assay_arr, seq_lens


def build_dataset(kris_dir: Path, out_dir: Path, min_prev_wgs: float = 0.005,
                  min_prev_16s: float = 0.005, fungi_min_abund: float = 0.01,
                  max_len: int = 512, n_bins: int = 10):
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_root = kris_dir / "outputs_matrix"
    meta_root = kris_dir / "metadata"

    print("1/6 Loading & BioSample-deduplicating all 4 HGMT matrices...", flush=True)
    df_wb, meta_wb = _load_and_dedup_matrix(
        mat_root / "bacteria merge/WGS_species-7117.tsv",
        meta_root / "WGS_species-7117_metadata.tsv",
    )
    df_wf, meta_wf = _load_and_dedup_matrix(
        mat_root / "fungi merge/WGS_fungi_species-7159.tsv",
        meta_root / "WGS_fungi_species-7159_metadata.tsv",
    )
    df_16, meta_16 = _load_and_dedup_matrix(
        mat_root / "bacteria merge/16S_genus-9607.tsv",
        meta_root / "16S_genus-9607_metadata.tsv",
    )
    df_its, meta_its = _load_and_dedup_matrix(
        mat_root / "fungi merge/ITS_fungi_genus-63.tsv",
        meta_root / "ITS_fungi_genus-63_metadata.tsv",
    )

    # Denoise WGS fungi background floor (< fungi_min_abund -> 0, then re-normalize non-zero rows)
    wf_vals = df_wf.to_numpy(np.float64, copy=True)
    wf_vals[wf_vals < fungi_min_abund] = 0.0
    wf_sums = wf_vals.sum(axis=1, keepdims=True)
    wf_sums[wf_sums <= 0] = 1.0
    wf_vals /= wf_sums
    df_wf = pd.DataFrame(wf_vals, index=df_wf.index, columns=df_wf.columns)

    # Prevalence filters
    df_wb = df_wb.loc[:, (df_wb > 0).mean(axis=0) >= min_prev_wgs]
    df_wf = df_wf.loc[:, (df_wf > 0).mean(axis=0) >= 0.01]
    df_16 = df_16.loc[:, (df_16 > 0).mean(axis=0) >= min_prev_16s]
    df_its = df_its.loc[:, (df_its > 0).mean(axis=0) >= 0.02]

    # Merge WGS Bacteria + denoised WGS Fungi
    wgs_index = df_wb.index.union(df_wf.index)
    df_wb_aligned = df_wb.reindex(wgs_index).fillna(0.0)
    df_wf_aligned = df_wf.reindex(wgs_index).fillna(0.0)
    df_wb_aligned.columns = [f"WGS|B|{c}" for c in df_wb_aligned.columns]
    df_wf_aligned.columns = [f"WGS|F|{c}" for c in df_wf_aligned.columns]
    df_wgs = pd.concat([df_wb_aligned, df_wf_aligned], axis=1)

    meta_wgs = meta_wb.reindex(wgs_index)
    missing_wgs = meta_wgs["project_id"].isna()
    if missing_wgs.any():
        meta_wgs.loc[missing_wgs] = meta_wf.reindex(wgs_index).loc[missing_wgs]
    meta_wgs["assay"] = "WGS"
    meta_wgs["has_bacteria"] = wgs_index.isin(df_wb.index).astype(int)
    meta_wgs["has_fungi"] = wgs_index.isin(df_wf.index).astype(int)

    df_16.columns = [f"16S|B|{c}" for c in df_16.columns]
    meta_16["assay"] = "16S"
    meta_16["has_bacteria"] = 1
    meta_16["has_fungi"] = 0

    df_its.columns = [f"ITS|F|{c}" for c in df_its.columns]
    meta_its["assay"] = "ITS"
    meta_its["has_bacteria"] = 0
    meta_its["has_fungi"] = 1

    print(f"    WGS multi-kingdom: {len(df_wgs)} BioSamples ({df_wb.shape[1]} bac + {df_wf.shape[1]} denoised fun species)", flush=True)
    print(f"    16S bacteria     : {len(df_16)} BioSamples ({df_16.shape[1]} genera)", flush=True)
    print(f"    ITS fungi        : {len(df_its)} BioSamples ({df_its.shape[1]} genera)", flush=True)

    print("2/6 Building unified multi-kingdom & multi-resolution taxonomy vocabulary...", flush=True)
    all_col_names = list(df_wgs.columns) + list(df_16.columns) + list(df_its.columns)
    vocab_records = []
    genus_map = {}

    def get_genus_id(kingdom_code: str, genus_name: str) -> int:
        key = f"{kingdom_code}|{genus_name.lower()}"
        if key not in genus_map:
            genus_map[key] = len(genus_map) + 1  # 0 reserved for PAD
        return genus_map[key]

    token_to_id = {}
    species_id_counter = 0
    for col in all_col_names:
        assay_str, k_str, raw_name = col.split("|", 2)
        is_species = (assay_str == "WGS")
        kingdom_id = KINGDOM_BACTERIA if k_str == "B" else KINGDOM_FUNGI
        genus_name = _extract_genus(raw_name, is_species=is_species)
        genus_id = get_genus_id(k_str, genus_name)
        tok_id = len(vocab_records) + 1
        if is_species:
            species_id_counter += 1
            sp_id = species_id_counter
        else:
            sp_id = 0
        token_to_id[col] = tok_id
        vocab_records.append({
            "token_id": tok_id,
            "full_name": col,
            "assay_origin": assay_str,
            "kingdom_id": kingdom_id,
            "genus_name": genus_name,
            "genus_id": genus_id,
            "species_id": sp_id,
            "is_species_level": int(is_species),
        })

    n_tokens = len(vocab_records)
    tok_kingdom = np.zeros(n_tokens + 1, dtype=np.int32)
    tok_genus = np.zeros(n_tokens + 1, dtype=np.int32)
    tok_species = np.zeros(n_tokens + 1, dtype=np.int32)
    for rec in vocab_records:
        tid = rec["token_id"]
        tok_kingdom[tid] = rec["kingdom_id"]
        tok_genus[tid] = rec["genus_id"]
        tok_species[tid] = rec["species_id"]

    wgs_b_genera = {r["genus_id"] for r in vocab_records if r["assay_origin"] == "WGS" and r["kingdom_id"] == KINGDOM_BACTERIA}
    s16_b_genera = {r["genus_id"] for r in vocab_records if r["assay_origin"] == "16S" and r["kingdom_id"] == KINGDOM_BACTERIA}
    shared_genera_ids = wgs_b_genera & s16_b_genera
    print(f"    Total tokens={n_tokens} | Unique genera={len(genus_map)} | Shared WGS-16S bacterial genera={len(shared_genera_ids)}", flush=True)

    print(f"3/6 Tokenizing all samples (within-kingdom bins, max_len={max_len}, n_bins={n_bins})...", flush=True)
    wgs_tids = np.array([token_to_id[c] for c in df_wgs.columns], dtype=np.int32)
    wgs_kids = np.array([tok_kingdom[t] for t in wgs_tids], dtype=np.int32)
    s16_tids = np.array([token_to_id[c] for c in df_16.columns], dtype=np.int32)
    s16_kids = np.array([tok_kingdom[t] for t in s16_tids], dtype=np.int32)
    its_tids = np.array([token_to_id[c] for c in df_its.columns], dtype=np.int32)
    its_kids = np.array([tok_kingdom[t] for t in its_tids], dtype=np.int32)

    t_wgs = _tokenize_df(df_wgs, wgs_tids, wgs_kids, ASSAY_WGS, max_len, n_bins)
    t_16s = _tokenize_df(df_16, s16_tids, s16_kids, ASSAY_16S, max_len, n_bins)
    t_its = _tokenize_df(df_its, its_tids, its_kids, ASSAY_ITS, max_len, n_bins)

    token_ids_all = np.concatenate([t_wgs[0], t_16s[0], t_its[0]], axis=0)
    bin_ids_all = np.concatenate([t_wgs[1], t_16s[1], t_its[1]], axis=0)
    log_ab_all = np.concatenate([t_wgs[2], t_16s[2], t_its[2]], axis=0)
    pad_mask_all = np.concatenate([t_wgs[3], t_16s[3], t_its[3]], axis=0)
    assay_ids_all = np.concatenate([t_wgs[4], t_16s[4], t_its[4]], axis=0)
    seq_lens_all = np.concatenate([t_wgs[5], t_16s[5], t_its[5]], axis=0)

    meta_all = pd.concat([
        meta_wgs.reset_index().rename(columns={"index": "ena_sample_accession"}),
        meta_16.reset_index().rename(columns={"index": "ena_sample_accession"}),
        meta_its.reset_index().rename(columns={"index": "ena_sample_accession"}),
    ], ignore_index=True)
    meta_all["sample_idx"] = np.arange(len(meta_all))
    meta_all["seq_len"] = seq_lens_all

    unique_projects = sorted(meta_all["project_id"].unique())
    proj_to_idx = {p: i for i, p in enumerate(unique_projects)}
    meta_all["project_idx"] = meta_all["project_id"].map(proj_to_idx).astype(int)

    print("4/6 Building synthetic WGS -> pseudo-16S genus views for cross-assay contrastive alignment...", flush=True)
    # Map each shared genus_id to its canonical 16S bacterial token_id
    genus_to_16s_tid = {}
    for rec in vocab_records:
        if rec["assay_origin"] == "16S" and rec["kingdom_id"] == KINGDOM_BACTERIA:
            if rec["genus_id"] not in genus_to_16s_tid:
                genus_to_16s_tid[rec["genus_id"]] = rec["token_id"]

    # Group WGS bacterial columns by their target 16S token_id
    s16_tid_to_wgs_cols = defaultdict(list)
    for col_idx, col in enumerate(df_wb_aligned.columns):
        gid = tok_genus[token_to_id[col]]
        if gid in genus_to_16s_tid:
            s16_tid_to_wgs_cols[genus_to_16s_tid[gid]].append(col_idx)

    p16_tids = np.array(sorted(s16_tid_to_wgs_cols.keys()), dtype=np.int32)
    X_wb_arr = df_wb_aligned.to_numpy(np.float32, copy=False)
    X_p16 = np.zeros((len(df_wb_aligned), len(p16_tids)), dtype=np.float32)
    for j, tid in enumerate(p16_tids):
        X_p16[:, j] = X_wb_arr[:, s16_tid_to_wgs_cols[tid]].sum(axis=1)
    row_s = X_p16.sum(axis=1, keepdims=True)
    valid_p16 = (row_s[:, 0] > 0) & ((X_p16 > 0).sum(axis=1) >= 10)
    row_s[row_s <= 0] = 1.0
    X_p16 /= row_s

    df_p16 = pd.DataFrame(X_p16[valid_p16], columns=[f"P16|{t}" for t in p16_tids])
    p16_kids = np.full(len(p16_tids), KINGDOM_BACTERIA, dtype=np.int32)
    t_p16 = _tokenize_df(df_p16, p16_tids, p16_kids, ASSAY_16S, max_len=256, n_bins=n_bins)
    p16_wgs_sample_idx = np.flatnonzero(valid_p16).astype(np.int32)  # WGS starts at sample_idx=0
    print(f"    Synthetic WGS <-> pseudo-16S pairs built: {len(p16_wgs_sample_idx)} (across {len(p16_tids)} shared genera)", flush=True)

    print("5/6 Indexing real paired WGS <-> 16S BioSamples...", flush=True)
    wgs_bs_to_idx = dict(zip(meta_all.loc[meta_all["assay"] == "WGS", "ena_sample_accession"],
                             meta_all.loc[meta_all["assay"] == "WGS", "sample_idx"]))
    s16_bs_to_idx = dict(zip(meta_all.loc[meta_all["assay"] == "16S", "ena_sample_accession"],
                             meta_all.loc[meta_all["assay"] == "16S", "sample_idx"]))
    paired_bs = sorted(set(wgs_bs_to_idx.keys()) & set(s16_bs_to_idx.keys()))
    paired_rows = [{
        "ena_sample_accession": bs,
        "wgs_idx": wgs_bs_to_idx[bs],
        "s16_idx": s16_bs_to_idx[bs],
        "project_id": meta_all.loc[wgs_bs_to_idx[bs], "project_id"],
        "phenotype_name": meta_all.loc[wgs_bs_to_idx[bs], "phenotype_name"],
    } for bs in paired_bs]
    df_paired = pd.DataFrame(paired_rows)
    print(f"    Real paired WGS <-> 16S BioSamples found: {len(df_paired)}", flush=True)

    print("6/6 Saving unified dataset, pseudo-16S pairs, dense matrices, and vocabulary...", flush=True)
    np.savez_compressed(
        out_dir / "oncobiome_tokens.npz",
        token_ids=token_ids_all,
        bin_ids=bin_ids_all,
        log_abund=log_ab_all,
        pad_mask=pad_mask_all,
        assay_ids=assay_ids_all,
        project_idx=meta_all["project_idx"].to_numpy(np.int32),
        tok_kingdom=tok_kingdom,
        tok_genus=tok_genus,
        tok_species=tok_species,
    )
    np.savez_compressed(
        out_dir / "pseudo_16s_pairs.npz",
        wgs_sample_idx=p16_wgs_sample_idx,
        token_ids=t_p16[0],
        bin_ids=t_p16[1],
        log_abund=t_p16[2],
        pad_mask=t_p16[3],
        assay_ids=t_p16[4],
    )
    np.savez_compressed(
        out_dir / "dense_wgs.npz",
        X=df_wgs.to_numpy(np.float32),
        sample_idx=meta_all.loc[meta_all["assay"] == "WGS", "sample_idx"].to_numpy(np.int32),
        taxa=np.array(df_wgs.columns, dtype=str),
    )
    np.savez_compressed(
        out_dir / "dense_16s.npz",
        X=df_16.to_numpy(np.float32),
        sample_idx=meta_all.loc[meta_all["assay"] == "16S", "sample_idx"].to_numpy(np.int32),
        taxa=np.array(df_16.columns, dtype=str),
    )

    meta_all.to_csv(out_dir / "samples_meta.tsv", sep="\t", index=False)
    df_paired.to_csv(out_dir / "paired_wgs_16s.tsv", sep="\t", index=False)
    pd.DataFrame(vocab_records).to_csv(out_dir / "vocab.tsv", sep="\t", index=False)

    summary = {
        "total_specimen_views": int(len(meta_all)),
        "unique_biosamples": int(meta_all["ena_sample_accession"].nunique()),
        "n_projects": int(len(unique_projects)),
        "n_phenotypes": int(meta_all["phenotype_name"].nunique()),
        "n_tokens": int(n_tokens),
        "n_genera": int(len(genus_map)),
        "n_species_tokens": int(species_id_counter),
        "shared_wgs_16s_bacterial_genera": int(len(shared_genera_ids)),
        "n_paired_wgs_16s_real": int(len(df_paired)),
        "n_paired_wgs_pseudo16s": int(len(p16_wgs_sample_idx)),
        "fungi_min_abund": float(fungi_min_abund),
        "max_len": int(max_len),
        "n_bins": int(n_bins),
        "median_seq_len_wgs": float(np.median(seq_lens_all[assay_ids_all == ASSAY_WGS])),
        "p99_seq_len_wgs": float(np.percentile(seq_lens_all[assay_ids_all == ASSAY_WGS], 99)),
        "median_seq_len_16s": float(np.median(seq_lens_all[assay_ids_all == ASSAY_16S])),
        "p99_seq_len_16s": float(np.percentile(seq_lens_all[assay_ids_all == ASSAY_16S], 99)),
    }
    with open(out_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDataset preparation (v2) complete:", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare unified HGMT multi-kingdom & multi-assay dataset (v2).")
    parser.add_argument("--kris-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--fungi-min-abund", type=float, default=0.01)
    args = parser.parse_args()
    build_dataset(args.kris_dir, args.out_dir, max_len=args.max_len, n_bins=args.n_bins,
                  fungi_min_abund=args.fungi_min_abund)


if __name__ == "__main__":
    main()
