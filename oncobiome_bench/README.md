# Compare predictions on a registered task

The task manifest binds each prediction to a fold, evaluation cell, sample, binary label and linked study group. Its SHA-256 is recorded in the track JSON. Use independently frozen manifests before collecting predictions for prospective comparisons. In the retrospective CMD3 comparison, the study register and source protocol predate this manifest export. Participants submit scores only. Labels and study linkage come from the task owner.

```bash
python oncobiome_bench/compare_registered.py --track track.json \
  --predictions KrisEncoder kris.tsv --predictions Comparator comparator.tsv \
  --reference KrisEncoder --out comparison.json
```

Each prediction TSV has four columns: `fold`, `cell`, `sample_id`, and `score`. The manifest has the first three columns and `linked_group` and `label`. Track JSON contains `name`, `manifest`, `manifest_sha256`, and `bootstrap_seed`. The CLI rejects duplicate keys, non-finite scores and differing sample sets. Each estimable cell contributes a within-cell AUROC and average precision. Cells within a linked group are averaged, then groups receive equal weight. Differences use the same resampled groups for both models. One-group comparisons have no across-group interval. The report records one-class cells and input hashes. The evaluator checks score alignment; training-data and accession overlap require a separate model-specific audit.

To test the interface using only the synthetic fixture from this directory:

```bash
python compare_registered.py --track example/track.json \
  --predictions reference example/reference.tsv \
  --predictions alternative example/alternative.tsv \
  --reference reference --out comparison.json
```

For a descriptive summary of one submitted cohort, use `evaluate_benchmark.py --predictions scores.tsv --out summary.json`. Only a registered task supports paired comparison.
