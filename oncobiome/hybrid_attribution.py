"""Faithful path differences for the deployed shared embedding plus CLR head."""
import numpy as np
import pandas as pd
from scipy.special import erf, expit
from oncobiome.inference import length_scale


def shared_embedding(panel, weights):
    log_features = length_scale(np.log1p(1000 * panel))
    inputs = np.column_stack([np.sqrt(panel), log_features])
    hidden = inputs @ weights["shared_net.0.0.weight"].T + weights["shared_net.0.0.bias"]
    centered = hidden - hidden.mean(1, keepdims=True)
    norm = centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5)
    norm = norm * weights["shared_net.0.1.weight"] + weights["shared_net.0.1.bias"]
    hidden = (0.5 * norm) * (1 + erf(norm / np.float32(np.sqrt(2))))
    shared = hidden @ weights["shared_net.1.weight"].T + weights["shared_net.1.bias"]
    shared /= np.maximum(np.linalg.norm(shared, axis=1, keepdims=True), 1e-12)
    return shared * (panel.sum(1,keepdims=True)>0)


def hybrid_logits(panel, weights, pack, assay, source):
    shared=shared_embedding(panel,weights)
    clr = np.log(panel + 1e-6)
    clr -= clr.mean(1, keepdims=True)
    scaled = np.column_stack([(shared - pack[assay + "_shared_mu"]) / pack[assay + "_shared_sd"],
                              (clr - pack[assay + "_clr_mu"]) / pack[assay + "_clr_sd"]])
    return scaled @ pack[source + "_cross_v2_coef"] + pack[source + "_cross_v2_intercept"].item()


def write_explanations(panel, schema, weights, pack, assay, source, deployed_logits, index, valid, top_k, outfile):
    """Average forward and reverse genus replacement paths from a uniform composition.

    Contributions depend on the reference and orders. Intermediate weights are closed to
    unit mass. All contributions plus the reference reconstruct both logit and score.
    """
    labels = np.array([schema["groups"][j] for j in schema["shared"]])
    order = np.argsort(labels, kind="stable")
    rows = []
    for i in np.flatnonzero(valid):
        target = panel[i]
        n = len(target)
        dlogit = np.zeros(n)
        dscore = np.zeros(n)
        for path in (order, order[::-1]):
            steps = np.full((n + 1, n), 1 / n, dtype=target.dtype)
            for k, j in enumerate(path):
                steps[k + 1:, j] = target[j]
            steps /= steps.sum(1, keepdims=True)
            steps[-1] = target
            logits = hybrid_logits(steps, weights, pack, assay, source).ravel().astype(float)
            reference = logits[0]
            dlogit[path] += np.diff(logits) / 2
            dscore[path] += np.diff(expit(logits)) / 2
        endpoint = float(deployed_logits[i])
        residual = endpoint - reference - dlogit.sum()
        if abs(residual) >= 1e-5 or abs(expit(reference) + dscore.sum() - expit(endpoint)) >= 1e-5:
            raise ValueError(f"Hybrid explanation did not reconstruct deployed score for {index[i]}")
        keep = np.argsort(-np.abs(dlogit), kind="stable")[:top_k]
        omitted = np.ones(n, dtype=bool)
        omitted[keep] = False
        for rank, j in enumerate(keep, 1):
            rows.append((index[i], rank, labels[j], dlogit[j], dscore[j], reference, expit(reference),
                         endpoint, expit(endpoint), dlogit[omitted].sum(), dscore[omitted].sum(), residual))
    pd.DataFrame(rows, columns=["sample_id", "rank", "feature", "signed_logit_contribution",
                 "signed_score_contribution", "reference_logit", "reference_score", "model_logit",
                 "model_score", "omitted_logit_sum", "omitted_score_sum", "all_features_residual"]
                 ).to_csv(outfile, sep="\t", index=False)
