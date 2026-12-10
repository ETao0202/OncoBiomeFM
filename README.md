# OncoBiomeFM

OncoBiomeFM scores fecal microbial abundance profiles from shotgun metagenomics (WGS) and bacterial 16S sequencing. It was trained on the Kris extract of the Human Gut Microbiota for Tumors resource. A higher score ranks a specimen closer to the tumor cases in the training collection. The score has no established clinical cutoff.

## Run your first example on OSC Ascend

From an Ascend login shell with access to the project, clone this private repository into your home directory. Git will use your GitHub credentials.

```bash
git clone https://github.com/ETao0202/OncoBiomeFM.git ~/OncoBiomeFM-code
cd ~/OncoBiomeFM-code
job=$(sbatch --parsable --wait osc/run.sbatch)
cat "slurm-${job%%;*}.out"
```

The job loads the OSC PyTorch module, reads the trained encoder and both assay heads from project storage, and scores two synthetic profiles per assay. A successful run prints:

```text
PASS wgs.tsv (2 synthetic profiles)
PASS 16s.tsv (2 synthetic profiles)
```

Open `runs/<job-id>/wgs.tsv` or `runs/<job-id>/16s.tsv` for the scores. For example, the WGS input `demo_A` matches five taxa and scores approximately `0.757960`. The synthetic profiles check that the software and weights work together. They contain no clinical labels. [WGS input](examples/wgs.tsv) · [16S input](examples/16s.tsv) · [WGS reference output](examples/wgs_expected.tsv)

## Score your own cohort

Prepare one tab-separated file per assay. Each row is a specimen. The first column is a unique text ID such as `S001`. Other columns contain finite, nonnegative counts or abundances for measured taxa. Use the full measured profile and the exact taxon names from the release schema. The scorer normalizes each measured domain before matching features to the panel.

| Assay argument | Column names | Example |
| --- | --- | --- |
| `WGS` | `WGS\|B\|<species>` for bacteria, optionally `WGS\|F\|<taxon>` for measured fungi | `WGS\|B\|Phocaeicola_vulgatus` |
| `16S` | `16S\|B\|<genus>` | `16S\|B\|Faecalibacterium` |

From the repository root, supply an input path and a writable output path. Replace the example paths with yours.

```bash
sbatch --wait osc/run.sbatch WGS /path/to/profiles.tsv /path/to/scores.tsv
```

The output retains the specimen IDs. `research_score` is the tumor-versus-healthy ranking score. `matched_nonzero_taxa` counts the taxa with positive abundance that matched the trained panel after preprocessing. If a specimen has zero matching taxa, check its assay, taxonomy and column prefixes.

If your independent cohort has labels, add a two-column TSV with `sample_id` and `label`. Use `1` for tumor and `0` for healthy. Include exactly the specimens in the input, with both classes present. This command prints within-cohort AUROC and average precision to the Slurm log:

```bash
job=$(sbatch --parsable --wait osc/run.sbatch 16S /path/to/profiles.tsv /path/to/scores.tsv /path/to/labels.tsv)
cat "slurm-${job%%;*}.out"
```

## Reproduce a held-out study result

This uses a separate encoder that excluded the breast tumor family and its linked research groups during training. On Ascend, the following command refits the classification heads on source studies, reads abundances for the held-out study and compares both AUROCs against the archived results.

```bash
job=$(sbatch --parsable --wait osc/run.sbatch --holdout)
cat "slurm-${job%%;*}.out"
```

| Study | Assay | Cases / healthy controls | OncoBiomeFM AUROC | Random forest AUROC |
| --- | --- | ---: | ---: | ---: |
| PRJNA345373, breast | 16S | 47 / 47 | 0.550023 | 0.576279 |

The example checks one study, where the random forest performed better. The broader evaluation held out 13 tumor families and covered 40 linked research groups. Family-weighted AUROC was 0.665 for OncoBiomeFM and 0.638 for the random forest. Use the held-out folds when evaluating the original training collection.

## Model files and Python entry points

Weights are managed on OSC. The default release directory is:

```text
/fs/scratch/PCON0721/tao0202/OncoBiomeFM_work/OncoBiomeFM/results_kris_pandisease_v2/release
```

Scoring reads `encoder.pt`, `schema.json` and the corresponding `WGS_KrisFM.joblib` or `16S_KrisFM.joblib`. The `names` array in `schema.json` is the feature vocabulary. To use another authorized copy, set `ONCOBIOME_RELEASE` before submitting the scoring job. Set `ONCOBIOME_PROJECT` if the full study workspace used for the held-out replay is in another location.

In an environment with the model files, run the Python commands directly. The verified OSC environment used Python 3.10.20 and the `pytorch/2.8.0` module. The matching Python package versions are listed in [requirements.txt](requirements.txt).

```bash
python score.py --release /path/to/release --assay WGS --input examples/wgs.tsv --out wgs_scores.tsv
python examples/check_scores.py wgs_scores.tsv examples/wgs_expected.tsv
```

The encoder implementation is in [v6_model.py](v6_model.py). The [training source](training/) includes cohort linkage, fold-specific feature selection, masked pretraining and model fitting. Those scripts expect the original Kris study workspace. New-profile scoring uses the fitted release directly.
