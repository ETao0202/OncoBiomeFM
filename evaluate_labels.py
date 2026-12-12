"""Report within-cohort metrics for a frozen OncoBiomeFM scoring run."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(score_path, label_path):
    scores = pd.read_csv(score_path, sep="\t", dtype=str, keep_default_na=False)
    scores = scores.rename(columns={scores.columns[0]: "sample_id"})
    labels = pd.read_csv(label_path, sep="\t", dtype=str, keep_default_na=False)
    if not {"sample_id", "label"}.issubset(labels):
        raise ValueError("Labels TSV requires sample_id and label (tumor=1, healthy=0).")
    for table in (scores, labels):
        if table.sample_id.duplicated().any() or table.sample_id.str.strip().eq("").any():
            raise ValueError("Sample IDs must be unique and nonempty.")
    if set(scores.sample_id) != set(labels.sample_id):
        raise ValueError("Samples in the score and label tables must match exactly.")
    if set(labels.label) != {"0", "1"}:
        raise ValueError("This evaluation requires both tumor (1) and healthy (0) specimens.")
    combined = labels.merge(scores, on="sample_id", validate="one_to_one")
    y = combined.label.astype(int)
    s = pd.to_numeric(combined.research_score)
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite.")
    print(f"n_tumor={y.sum()}  n_healthy={(1-y).sum()}  "
          f"AUROC={roc_auc_score(y, s):.6f}  "
          f"average_precision={average_precision_score(y, s):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", nargs="?")
    parser.add_argument("labels", nargs="?")
    parser.add_argument("--scores", dest="score_option", help="TSV with sample_id and research_score")
    parser.add_argument("--labels", dest="label_option", help="TSV with the same sample IDs and binary label")
    args = parser.parse_args()
    if args.score_option is not None or args.label_option is not None:
        if args.scores or args.labels or not (args.score_option and args.label_option):
            parser.error("Supply both named paths together or supply two positional paths.")
        evaluate(args.score_option, args.label_option)
    elif args.scores and args.labels:
        evaluate(args.scores, args.labels)
    else:
        parser.error("A score table and a label table are required.")
