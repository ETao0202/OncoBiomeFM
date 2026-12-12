"""Run the public inference functions inside the browser worker."""
from io import StringIO
import json
import numpy as np
from oncobiome.inference import DEFAULT_RELEASE, run
from oncobiome.genus_input import score_genera
from oncobiome.tumor_site import site_scores
from score import score


def analyze(path, profile, task, orientation):
    genus = profile == "wgs_genus"
    assay = "WGS" if genus else profile
    extra = {}
    if task == "transfer":
        if assay not in ("16S", "WGS"):
            raise ValueError("Choose WGS or 16S for transfer.")
        source = "WGS" if assay == "16S" else "16S"
        taxa = StringIO()
        if genus:
            qc, _ = score_genera(path, DEFAULT_RELEASE, orientation, source, attributions=taxa)
        else:
            qc = score(path, assay, orientation=orientation, source_assay=source, attributions=taxa)
        extra["contributions"] = taxa.getvalue()
    elif task == "sites" and not genus:
        qc = site_scores(path, assay, DEFAULT_RELEASE, orientation)
    elif task == "embed":
        if genus:
            qc, embedding = score_genera(path, DEFAULT_RELEASE, orientation)
        else:
            qc, embedding = run(path, assay, orientation=orientation)
        if assay == "ITS":
            qc = qc.drop(columns="research_score")
            embedding = embedding.filter(regex="^z_")
        extra["embeddings"] = embedding.to_csv(sep="\t", na_rep="NA")
    else:
        raise ValueError("Choose an analysis supported by this table.")

    scored = "research_score" in qc
    if scored:
        valid = qc.research_score.notna()
        bins = np.histogram(qc.research_score[valid], bins=10, range=(0, 1))[0].tolist()
    else:
        valid = qc.matched_nonzero_taxa.gt(0)
        bins = []
    key = "scores" if scored else ("site_weights" if task == "sites" else "coverage")
    columns = ["matched_abundance_fraction"] + (["research_score"] if scored else [])
    preview = qc[columns].head(5).reset_index().to_json(orient="values")
    return json.dumps({
        "total": len(qc), "valid": int(valid.sum()), "bins": bins,
        "mass": float(qc.matched_abundance_fraction.median()),
        "preview": json.loads(preview),
        "files": {key: qc.to_csv(sep="\t", na_rep="NA"), **extra},
    }, allow_nan=False)
