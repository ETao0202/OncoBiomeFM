"""Check sample identities, taxon coverage and release scores for a synthetic input."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def check(actual_path, expected_path):
    actual = pd.read_csv(actual_path, sep="\t", index_col="sample_id")
    expected = pd.read_csv(expected_path, sep="\t", index_col="sample_id")
    pd.testing.assert_index_equal(actual.index, expected.index)
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    np.testing.assert_array_equal(actual.matched_nonzero_taxa, expected.matched_nonzero_taxa)
    np.testing.assert_allclose(actual.research_score, expected.research_score, atol=1e-5, rtol=0)
    print(f"PASS {actual_path.name} ({len(actual)} synthetic profiles)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("expected", type=Path)
    args = parser.parse_args()
    check(args.actual, args.expected)
