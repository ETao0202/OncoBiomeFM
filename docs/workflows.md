# OncoBiomeFM analysis recipes

[Home](../README.md) · [Inputs](#input-formats) · [Retrieval](#find-similar-samples) · [Transfer](#transfer-and-explain-a-score) · [Custom outcomes](#fit-and-reuse-a-probe) · [Tests](#verify-the-software)

Run these examples from the repository root with the [CPU dependencies](../requirements-cpu.txt) installed. For a hosted runtime, open [OncoBiomeFM in Colab](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb), run the first code cell to define `package`, then run `%cd {package}` in a new cell.

In Colab, start each shell cell with `%%bash` and paste the commands underneath. Run this first block once to create the output folder. Repeating a command can replace files with the same name.

```bash
mkdir -p runs
```

The examples use synthetic profiles. Use only tables approved for processing in a hosted notebook. To download a result, run `from google.colab import files` and `files.download("runs/rows.tsv")` in a Python cell after replacing the filename with your chosen output.

## Input formats

| Input | Example | Command option |
|---|---|---|
| WGS species in columns | [Plain species names](../examples/roseburia.csv) or [panel IDs](../examples/wgs.tsv) | `--assay WGS --level species` |
| WGS species in rows | [Ranked lineage names](../examples/wgs_taxa_rows.tsv) | `--assay WGS --taxa-in-rows` |
| WGS bacterial genera only | [Genus names](../examples/wgs_genus.tsv) | `--assay WGS --level genus` |
| 16S bacterial genera | [Genus panel IDs](../examples/16s.tsv) | `--assay 16S` |
| ITS fungal genera | [Fungal genus names](../examples/its.tsv) | `--assay ITS` |

Supply one assay per file. The first column contains unique sample IDs for samples in rows or taxon names for taxa in rows. Use `--taxa-in-columns` or `--taxa-in-rows` if automatic detection is ambiguous. For ranked lineages, the last recognized rank must match the requested resolution. Use the exact [panel keys](../weights/schema.json) when a name is ambiguous. For example, specify `WGS|F|Saccharomyces_cerevisiae` for the fungal feature.

```bash
python score.py --assay WGS --input examples/wgs_taxa_rows.tsv --taxa-in-rows --out runs/rows.tsv
python examples/check_scores.py runs/rows.tsv examples/wgs_expected.tsv
python embed.py --assay 16S --input examples/16s.tsv --out runs/16s.tsv
python embed.py --assay ITS --input examples/its.tsv --out runs/its.tsv
python score.py --assay ITS --input examples/its.tsv --out runs/its_coverage.tsv
```

The first two commands verify that switching the table orientation and using lineage labels preserves the example scores. ITS accepts bare fungal genus names, panel IDs or genus-level fungal lineages. Its output has 128 fused coordinates, missing shared coordinates and the status `no_validated_ITS_head` alongside a missing research score.

### WGS reported at genus level

When WGS species abundances are unavailable, specify `--level genus`. The first two commands use the 64-dimensional shared representation. The third applies the 16S-trained transfer model and exports genus contributions. None of these steps reconstructs species abundances.

```bash
python embed.py --assay WGS --input examples/wgs_genus.tsv --level genus --out runs/genera.tsv
python score.py --assay WGS --input examples/wgs_genus.tsv --level genus --out runs/genus_scores.tsv
python score.py --assay WGS --input examples/wgs_genus.tsv --level genus --source-assay 16S \
  --attributions runs/genus_taxa.tsv --out runs/genus_transfer.tsv
```

### Check coverage

`matched_feature_fraction` counts matched nonzero input features relative to all nonzero features at the selected rank. `matched_abundance_fraction` measures the fraction of input abundance they account for. For example, one abundant matched feature can yield high abundance coverage even when most names are absent from the vocabulary. The parser computes these fractions before normalization. `matched_nonzero_taxa` counts nonzero panel entries after processing. WGS bacteria and fungi are normalized separately. The parser removes fungal entries below 1% of within-fungal abundance and renormalizes the remainder.

| Symptom | What to check |
|---|---|
| `No taxa matched` | Verify species versus genus, table orientation, database names and assay. Automatic WGS mode tries genera only if no native feature matches. |
| An individual row has a missing score | Check for a zero row, no retained taxa or no shared bacterial mass for transfer. Keep missing scores distinct from zero. |
| No neighbors returned | Check for finite, nonzero vectors and at least one eligible reference after ID exclusions. |
| Scores differ between profiling pipelines | Inspect coverage and taxonomic identifiers. Reprocessing can change scores even for the same specimens. See the [Mayo data record](https://doi.org/10.17632/b8m9hpwc8p.3). |

## Find similar samples

To search 16S profiles for neighbors of each WGS sample, use the common bacterial genus space.

```bash
python similar_samples.py --input examples/wgs.tsv --assay WGS \
  --reference examples/16s.tsv --reference-assay 16S \
  --space shared64 --top-k 2 --out runs/neighbors.tsv
```

The output lists cosine similarity, rank and the number of eligible candidates. `top1_minus_second` measures the gap between the best two matches. Each demo file reuses the labels demo_A and demo_B. They carry no biological identity. When IDs in two files represent the same specimen, add `--exclude-matching-ids` to omit those matches. Without a reference file, each sample is compared with the other rows in its own file.

For genus-only WGS, pass the precomputed `runs/genera.tsv` from [Input formats](#input-formats) to `similar_samples.py` with `--space shared64`. Use one weight bundle for both sides. A close neighbor indicates profile similarity. It does not establish a shared disease or specimen identity.

## Transfer and explain a score

**Read the direction from the flags.** `--assay` is the input on disk. `--source-assay` selects the assay used to fit the scoring model. The first command applies a WGS-trained model to 16S input. The second runs the reverse direction.

```bash
python score.py --input examples/16s.tsv --assay 16S --source-assay WGS \
  --attributions runs/to_16s_taxa.tsv --out runs/to_16s.tsv
python score.py --input examples/wgs.tsv --assay WGS --source-assay 16S \
  --attributions runs/to_wgs_taxa.tsv --out runs/to_wgs.tsv
```

The default `cross_v2` model combines the shared embedding with a centered log-ratio transform of genus abundance. Its explanations run with the standard CPU dependencies. To reconstruct a sample's score, add `reference_score` once, all its displayed `signed_score_contribution` values, and `omitted_score_sum` once. Check against `research_score` in the corresponding score table.

**Optional native attribution.** With PyTorch installed, same-assay integrated gradients explain the native model on the logit scale. Skip this example if PyTorch is unavailable.

```bash
python score.py --assay WGS --input examples/wgs.tsv \
  --attributions runs/native_ig.tsv --out runs/native.tsv
```

### Test sensitivity to abundance changes

Halve one observed taxon's abundance and compare the same-assay scores before and after the change.

```bash
python perturb_simulate.py --input examples/wgs.tsv --assay WGS \
  --change 'WGS|B|Phocaeicola_vulgatus' 0.5 --out runs/sensitivity.tsv
```

The multiplier applies before within-kingdom normalization and WGS fungal filtering. Off-panel abundances stay in the input. A zero multiplier removes a feature. If that leaves no matched features, the modified score is missing and `status` records the reason. For transposed input, add `--taxa-in-rows`.

Add a second `--change TAXON MULTIPLIER` to compare two changes separately and together. The `pair_interaction_score` is the joint score shift minus the sum of the two individual shifts. It measures model sensitivity and cannot predict treatment response.

## Fit and reuse a probe

A probe is a supervised model fitted to frozen embeddings. The [example abundance table](../examples/cohort_wgs.tsv) and [matching metadata](../examples/cohort_meta.tsv) contain **48 synthetic observations across six study groups**. All labels and covariates are artificial. Use the files to verify alignment, training and prediction. Ignore their performance estimates.

```bash
python finetune_probe.py --assay WGS --input examples/cohort_wgs.tsv \
  --labels examples/cohort_meta.tsv --target label --task binary \
  --group study --splits 6 --mode linear --out-dir runs/binary
python predict_probe.py --assay WGS --input examples/wgs.tsv \
  --head runs/binary/trained_head.npz --out runs/new_predictions.tsv
```

`oof_predictions.tsv` contains held-out predictions from the cross-validation folds. `trained_head.npz` contains the final fit using all training rows. Use a separate external cohort to evaluate that final fit. Keep linked studies and all visits from a subject together. Each classification training fold must contain every outcome class.

| To fit | Change the training arguments |
|---|---|
| A three-class model | `--target category --task multiclass --out-dir runs/classes` |
| A continuous outcome | `--target age --task regression --out-dir runs/age` |
| An optional low-rank adapter | `--mode lora --epochs 1 --out-dir runs/lora` with PyTorch and fused inputs |

The linear probe keeps the encoder frozen. With PyTorch and fused inputs, `--mode lora` fits a rank-four update to the final fusion projection by default, along with the task predictor. Use `--mode full` to update all encoder branches. Both modes use a fixed epoch budget. Downstream folds alone cannot rule out exposure to held-out samples during pretraining.

## Clinical fusion and longitudinal analysis

These commands use the same 48 synthetic rows. Fusion compares a clinical model, a microbial model and a combination under study-grouped validation. The trajectory command compares the earliest and latest valid visits for each subject.

```bash
python embed.py --assay WGS --input examples/cohort_wgs.tsv --out runs/cohort.tsv
python multimodal_fusion.py --embeddings runs/cohort.tsv \
  --clinical examples/cohort_meta.tsv --clinical-cols age --study-col study \
  --out runs/fusion.json
python score.py --assay WGS --input examples/cohort_wgs.tsv --out runs/visit_scores.tsv
python longitudinal_trajectory.py --embeddings runs/cohort.tsv --scores runs/visit_scores.tsv \
  --metadata examples/cohort_meta.tsv --study-col study \
  --out-tsv runs/visits.tsv --out-json runs/visits.json
```

Check for `n_embedding_dims = 128` in the fusion output and `n_paired_subjects = 24` in the trajectory summary. Fusion needs binary labels, observed study groups and complete fused coordinates. Use at least three independent groups. Longitudinal metadata needs `sample_id`, `subject_id` and a consistent numeric or ISO-date `timepoint`. Each subject needs unambiguous first and last visits. The distance between visits has no inherent direction of disease progression.

`delta_score` is the last score minus the first. The study bootstrap gives each study equal weight. For an unadjusted comparison of two response groups, add `--group-col` followed by a metadata column with a consistent group per subject.

## Explore known tumor cohorts

```bash
python score.py --task tumor-site --assay WGS --input examples/wgs.tsv --out runs/wgs_sites.tsv
python score.py --task tumor-site --assay 16S --input examples/16s.tsv --out runs/16s_sites.tsv
```

Each row contains six relative weights for breast, colorectal, gynecologic, lung, melanoma and pancreas labels. They sum to one even when the true label lies outside this set. The class-balanced fit means these weights do not estimate population prevalence. Restrict this exploratory comparison to annotated tumor cohorts with native WGS or 16S input. The model has no validated use for locating an unknown primary.

## Evaluate predictions

For a single cohort, provide exactly matching sample IDs, finite scores and a tab-separated `label` column with both classes (tumor 1, healthy 0). The example uses artificial binary labels.

```bash
python score.py --assay WGS --input examples/cohort_wgs.tsv --out runs/cohort_scores.tsv
python evaluate_labels.py runs/cohort_scores.tsv examples/cohort_meta.tsv
```

For a paired model comparison, run the [registered benchmark](../oncobiome_bench/README.md). Its example uses a fixed manifest and two complete prediction files.

```bash
python oncobiome_bench/compare_registered.py \
  --track oncobiome_bench/example/track.json --reference reference \
  --predictions reference oncobiome_bench/example/reference.tsv \
  --predictions alternative oncobiome_bench/example/alternative.tsv \
  --out runs/comparison.json
```

Check the fold, cell and sample IDs before interpreting any difference. The evaluator checks prediction alignment. A separate audit must establish training and test independence.

## Verify the software

```bash
python smoke_release.py
python audit_cpu.py . runs/cpu-audit.json
python check_resolution.py
python oncobiome_bench/test_evaluate.py -v
```

| Check | Success criterion |
|---|---|
| Smoke test | The command verifies weight hashes, WGS and 16S reference scores, embedding dimensions for all three assays and genus-only WGS, missing ITS scores, and six site weights summing to one for WGS and 16S. |
| CPU audit | The parent process prints `CPU audit passed`. The deliberate `registered_missing_sample` rejection is an expected negative control. |
| Species swap | The shared difference is below 0.000001. The fused difference exceeds 0.0001. |
| Benchmark tests | The unit tests finish with `OK`. |

### Reproduce a run

Record the full commit ID from `git rev-parse HEAD`, the [weight digests](../weights/SHA256SUMS.txt), assay, profiler and database versions alongside your outputs. The audit JSON also records the commit and package versions.

To pin the code and weights in Colab for a repeat analysis, replace `COMMIT` in the commands below with that full ID. Run them immediately after the notebook setup and `%cd {package}`, before generating any results.

```text
%%bash
git fetch --depth 1 origin COMMIT
git switch --detach FETCH_HEAD
git rev-parse HEAD
```

Confirm that the printed ID matches the saved commit before proceeding.

[Return to the project overview](../README.md)
