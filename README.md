# OncoBiomeFM

**A pretrained gut microbiome encoder for WGS, 16S and ITS abundance tables.**

[Try the browser demo](https://etao0202.github.io/OncoBiomeFM/) · [Open in Colab](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb) · [Run locally](#run-locally) · [Analysis recipes](docs/workflows.md) · [Model card](MODEL_CARD.md)

Use OncoBiomeFM to compare fecal samples across studies or train a predictor for your own outcome. The [frozen weights](weights/) run on a CPU.

- **Keep species detail.** The 128-dimensional fused embedding combines measured taxa with their genus, family and order.
- **Compare assays.** The 64-dimensional shared embedding uses 163 bacterial genera common to shotgun metagenomics (WGS) and 16S.

![Species swap in two synthetic WGS profiles. The largest absolute coordinate change is 0.0987 in the fused vector and zero in the shared vector.](docs/roseburia.svg)

In these [two synthetic samples](examples/roseburia.csv), two *Roseburia* species swap abundances (40% and 10%). The largest absolute change in a fused coordinate is **0.0987**. The shared vector stays **identical** because the genus total stays at 50%. Run `python check_resolution.py` to reproduce the comparison.

## Try a sample

Open the [browser demo](https://etao0202.github.io/OncoBiomeFM/), choose **WGS** or **16S**, then click **Try synthetic example**. Both samples should return a score and an embedding. Download either table. The first run loads the model and processes the data on your device.

> **Research use only.** The score ranks profiles by similarity to tumor-associated patterns in the training cohorts. It cannot estimate an individual’s probability of cancer. There is no validated clinical cutoff.

| Your abundance table | Embeddings you can use | Research score |
|---|---|---|
| [WGS species](examples/wgs.tsv) (bacteria and optional fungi) | Fused 128 and shared 64 | WGS |
| [16S bacterial genera](examples/16s.tsv) | Fused 128 and shared 64 | 16S |
| [WGS bacterial genera only](examples/wgs_genus.tsv) | Shared 64 with `--level genus` | Shared-genus model |
| [ITS fungal genera](examples/its.tsv) | Fused 128 | Unavailable |

Use the local tools for ITS and genus-only WGS. Cross-assay comparisons require positive abundance in at least one matched shared genus.

## Run locally

Start from `main` with Python 3.12 on macOS or Linux. The older `v1.1.0` release lacks several tools. See [Windows setup](docs/workflows.md#windows-setup) for PowerShell.

```bash
git clone https://github.com/ETao0202/OncoBiomeFM.git
cd OncoBiomeFM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python score.py --assay WGS --input examples/wgs.tsv --out scores.tsv
python examples/check_scores.py scores.tsv examples/wgs_expected.tsv
```

Expect `PASS scores.tsv (2 synthetic profiles)`. Open `scores.tsv` to see the score and how much of each sample the model recognized.

| Sample | Research score | Matched taxa | Matched abundance |
|---|---:|---:|---:|
| demo_A | 0.757960 | 5 | 100% |
| demo_B | 0.757557 | 5 | 100% |

Prefer a local browser? Run `python app.py` and open [127.0.0.1:7860](http://127.0.0.1:7860/). Press Ctrl+C to stop the server.

## Use your own data

Start with a **CSV or TSV abundance table**, one sample per row and one taxon per column. Keep age, outcomes and other metadata in a separate file. Use unique sample IDs and finite, nonnegative abundances.

```csv
sample_id,Roseburia_inulinivorans,Roseburia_intestinalis,Faecalibacterium_prausnitzii
A,40,10,50
B,10,40,50
```

Run the [included CSV](examples/roseburia.csv) from the repository root. Replace its path with your file when ready.

```bash
python embed.py --assay WGS --input examples/roseburia.csv --out embeddings.tsv
python score.py --assay WGS --input examples/roseburia.csv --out coverage.tsv
```

- In `embeddings.tsv`, select `z_000` through `z_127` for the fused vector or `shared_000` through `shared_063` for the shared vector.
- In `coverage.tsv`, check `matched_abundance_fraction` before comparing scores. The same sample can produce different scores across profilers. Record your profiler and database version with each result.

For [taxa in rows](examples/wgs_taxa_rows.tsv), add `--taxa-in-rows`. See [input formats and troubleshooting](docs/workflows.md#input-formats) for lineage labels, unmatched taxa and fungal profiles.

## Choose an analysis

| Research question | Where to start |
|---|---|
| Which samples in my 16S cohort resemble a WGS query? | [Cross-assay neighbor search](docs/workflows.md#find-similar-samples) |
| Can a model fitted on one assay score the other? | [Transfer in both directions](docs/workflows.md#transfer-and-explain-a-score) |
| Which taxa contribute to a score, and what changes if their abundance shifts? | [Attribution](docs/workflows.md#transfer-and-explain-a-score) · [Sensitivity](Sensitivity.md) |
| Can I predict my own binary, multiclass or continuous outcome? | [Fit and reuse a probe](docs/workflows.md#fit-and-reuse-a-probe) |
| Do embeddings add information to clinical variables or change across visits? | [Clinical fusion and longitudinal analysis](docs/workflows.md#clinical-fusion-and-longitudinal-analysis) |
| How do I explore six site labels among known tumor samples? | [Tumor-site weights](docs/workflows.md#explore-known-tumor-cohorts) |
| How do I compare models on the same held-out samples? | [Evaluation and benchmarking](docs/workflows.md#evaluate-predictions) |

## Verify the installation

```bash
python smoke_release.py
python audit_cpu.py . cpu-audit.json
```

The smoke test checks the weights, three assays and local web interface. The CPU audit requires a Git clone and checks transfer, attribution, probes, longitudinal analysis, fusion and benchmark inputs. [Interpret the checks](docs/workflows.md#verify-the-software) or inspect the [weight checksums](weights/SHA256SUMS.txt).

## Model and evidence

- [KrisEncoder](v6_model.py) accepts [2,775 native features](weights/schema.json) across assays. The panel includes 1,923 bacterial and 75 fungal WGS species features, 726 bacterial 16S genus features and 51 fungal ITS genus features.
- **Public tools** support coverage checks, neighbor search against your own reference table, taxon attribution and abundance perturbations. The individual-level HGMT atlas, atlas-based distribution checks, per-sample within-genus shuffle scores and the combined `diagnose.py` report are outside this release.
- The released model was trained with colorectal samples. To evaluate transfer to an unseen cancer family, use a model that excluded that family and its linked studies throughout training. Historical manuscript and results files predate the revised specimen-linkage analysis.

[Model card](MODEL_CARD.md) · [Benchmark protocol](oncobiome_bench/README.md) · [MIT license](LICENSE)
