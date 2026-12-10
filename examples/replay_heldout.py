"""Replay the locked 16S breast cohort from abundance input and compare with Table S04."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from score import score
from transfer import fit_model, training_weights

BASE = Path("results_kris_pandisease_v2")
FOLD = BASE / "breast"
PROJECT = "PRJNA345373"
ASSAY = "16S"


def main():
    manifest = pd.read_csv(FOLD / "manifest.tsv", sep="\t", keep_default_na=False)
    assert np.array_equal(manifest.sample_idx, manifest.index)
    eligible = manifest[manifest.assay.eq(ASSAY) & manifest.usable]
    source_weights = training_weights(eligible[eligible.fit])
    source = source_weights.index.to_numpy()
    source_labels = manifest.loc[source, "role"].eq("tumor").to_numpy()
    cases = eligible.site.eq("breast") & eligible.role.eq("tumor")
    controls = eligible.role.eq("healthy")
    test = eligible[eligible.project_id.eq(PROJECT) & (cases | controls)]
    labels = test.role.eq("tumor").to_numpy()
    assert set(manifest.loc[manifest.fit, "cluster"]).isdisjoint(test.cluster)
    assert not manifest.loc[manifest.fit, "site"].eq("breast").any()
    assert (int(labels.sum()), int((~labels).sum())) == (47, 47)
    with np.load(FOLD / "representations.npz") as z:
        assert np.array_equal(z["sample_idx"], manifest.index)
        head = fit_model(z["embedding"], source, source_labels, source_weights.to_numpy(), False)
    schema = json.loads((FOLD / "schema.json").read_text())
    cells = np.asarray(schema["feature_assay"]) == schema["assays"].index(ASSAY)
    features = np.load(FOLD / "features.npy", mmap_mode="r")
    native = np.log1p(10000 * features[:, cells])
    _, forest = fit_model(native, source, source_labels, source_weights.to_numpy(), True)
    rf_scores = forest.predict_proba(native[test.index])[:, 1]

    raw = np.load(BASE / "raw.npy", mmap_mode="r")
    taxa = pd.read_csv(BASE / "raw_taxa.tsv", sep="\t", keep_default_na=False)
    positions = np.flatnonzero(taxa.assay.eq(ASSAY))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("encoder.pt", "schema.json"):
            (work / name).symlink_to((FOLD / name).resolve())
        joblib.dump(head, work / "16S_KrisFM.joblib")
        # Keep original assay columns through normalization, including unseen genera.
        profiles = pd.DataFrame(raw[np.ix_(test.index, positions)],
                                index=test.ena_sample_accession, columns=taxa.name.iloc[positions])
        profiles.to_csv(work / "profiles.tsv", sep="\t")
        predictions = score(work / "profiles.tsv", ASSAY, work)
        assert predictions.index.equals(profiles.index)
        fm_scores = predictions.research_score.to_numpy()

    recorded = pd.read_csv(FOLD / "metrics.tsv", sep="\t")
    recorded = recorded[(recorded.project == PROJECT) & (recorded.assay == ASSAY) &
                        (recorded.contrast == "tumor_vs_healthy")].set_index("model")
    print(f"{PROJECT}  breast  {ASSAY}  cases={labels.sum()}  controls={(~labels).sum()}")
    for model, values in [("KrisFM", fm_scores), ("RF", rf_scores)]:
        auc = roc_auc_score(labels, values)
        expected = recorded.at[model, "AUROC"]
        print(f"{model}  observed_AUROC={auc:.6f}  archived_AUROC={expected:.6f}")
        np.testing.assert_allclose(auc, expected, rtol=0, atol=1e-6)
    print("PASS")


if __name__ == "__main__":
    main()
