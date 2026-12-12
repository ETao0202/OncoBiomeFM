# Compare models on the same samples

[Run a synthetic comparison in Colab](../docs/workflows.md#evaluate-predictions) · [Example manifest](example/manifest.tsv) · [Example predictions](example/reference.tsv)

Use a registered task for paired comparisons. Each model supplies a prediction for exactly the same samples in each fold and evaluation cell. The study group and outcome come from the manifest.

| Input | Required fields |
|---|---|
| Prediction TSV for each model | `fold`, `cell`, `sample_id`, `score` |
| Manifest TSV | `fold`, `cell`, `sample_id`, `linked_group`, `label` |
| [Track JSON](example/track.json) | `name`, `manifest`, `manifest_sha256`, `bootstrap_seed` |

## Example

Run this block from the project root in the [notebook](../docs/workflows.md). It uses synthetic data.

```bash
python oncobiome_bench/compare_registered.py \
  --track oncobiome_bench/example/track.json --reference reference \
  --predictions reference oncobiome_bench/example/reference.tsv \
  --predictions alternative oncobiome_bench/example/alternative.tsv \
  --out comparison.json
```

## Interpreting the comparison

The evaluator checks the manifest digest and rejects duplicate keys, incomplete predictions and non-finite scores. It calculates AUROC and average precision within each eligible cell, averages cells within a linked study group, then gives each group equal weight. Both models use the same resampled groups. One group alone cannot provide an across-group interval. The output records input hashes and identifies single-class cells.

Freeze the manifest before collecting predictions for a prospective comparison. Audit training overlap separately, including repeated specimens and related studies. For a descriptive summary of your own cohort, [evaluate_benchmark.py](evaluate_benchmark.py) accepts `sample_id`, `study`, `label` and `score` columns.
