# Model sensitivity to measured abundance

From the release directory, score the original WGS example and a copy with one feature reduced by half.

```bash
python perturb_simulate.py --input examples/wgs.tsv --assay WGS \
  --change 'WGS|B|Phocaeicola_vulgatus' 0.5 --out sensitivity.tsv
```

Choose a feature present in your table. Provide a second `--change TAXON MULTIPLIER` to evaluate two individual changes and their combination. The interaction column is the joint score shift minus the sum of both individual shifts. It measures non-additivity of the frozen model on the probability scale. Changes are applied to input abundances before the usual within-kingdom normalization and WGS fungal threshold. Off-panel abundance stays in the input. A multiplier of zero removes the selected input. If removal leaves the specimen without matched features, its modified score is missing and the status identifies the reason. Use `--taxa-in-rows` for transposed input. The score and embedding are research readouts of the default same-assay head. This sensitivity calculation does not estimate a patient response to treatment.
