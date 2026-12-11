"""Find the most similar fecal microbiome profiles in KrisEncoder 128d or 64d space."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from inference import DEFAULT_RELEASE, run


def l2_normalize(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def find_similar(query_tsv, assay, release=DEFAULT_RELEASE, orientation="auto",
                 reference_tsv=None, space="fused128", top_k=5):
    _, q_emb = run(query_tsv, assay, release, orientation)
    prefix = "^shared_" if space == "shared64" else "^z_"
    Q = q_emb.filter(regex=prefix).to_numpy(dtype=np.float64)
    q_ids = q_emb.index.to_numpy()
    q_valid = np.all(np.isfinite(Q), axis=1) & (np.linalg.norm(Q, axis=1) > 1e-9)

    if reference_tsv is None:
        R, r_ids, r_valid = Q, q_ids, q_valid
        same_pool = True
    else:
        ref_path = Path(reference_tsv)
        if ref_path.suffix == ".tsv" and "z_000" in ref_path.read_text(encoding="utf-8-sig").splitlines()[0]:
            r_emb = pd.read_csv(ref_path, sep="\t", index_col=0)
        else:
            _, r_emb = run(ref_path, assay, release, orientation)
        R = r_emb.filter(regex=prefix).to_numpy(dtype=np.float64)
        r_ids = r_emb.index.to_numpy()
        r_valid = np.all(np.isfinite(R), axis=1) & (np.linalg.norm(R, axis=1) > 1e-9)
        same_pool = False

    Qn = l2_normalize(np.nan_to_num(Q, nan=0.0))
    Rn = l2_normalize(np.nan_to_num(R, nan=0.0))
    sim = Qn @ Rn.T

    rows = []
    for i in range(len(q_ids)):
        if not q_valid[i]:
            continue
        scores = sim[i].copy()
        scores[~r_valid] = -np.inf
        if same_pool:
            scores[i] = -np.inf
        valid_count = int(np.isfinite(scores).sum())
        k = min(top_k, valid_count)
        if k <= 0:
            continue
        order = np.argsort(-scores)[:k]
        for rank, j in enumerate(order, 1):
            rows.append(dict(
                query_sample=q_ids[i],
                rank=rank,
                neighbor_sample=r_ids[j],
                cosine_similarity=float(scores[j]),
                space=space,
            ))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Query abundance TSV/CSV.")
    p.add_argument("--assay", choices=["WGS", "16S"], required=True)
    p.add_argument("--reference", type=Path, default=None, help="Optional reference abundance or embedding TSV.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    p.add_argument("--space", choices=["fused128", "shared64"], default="fused128")
    p.add_argument("--top-k", type=int, default=5)
    axis = p.add_mutually_exclusive_group()
    axis.add_argument("--taxa-in-rows", dest="orientation", action="store_const", const="rows")
    axis.add_argument("--taxa-in-columns", dest="orientation", action="store_const", const="columns")
    p.set_defaults(orientation="auto")
    a = p.parse_args()
    df = find_similar(a.input, a.assay, a.release, a.orientation, a.reference, a.space, a.top_k)
    df.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
