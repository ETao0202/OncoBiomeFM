# OncoBiomeFM

**A pretrained gut microbiome encoder for cross-study and cross-assay cancer research.**

[Frozen weights](weights/README.md) · [Python notebook](notebooks/OncoBiomeFM.ipynb) · [Open in Colab](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb) · [Research workflows](docs/workflows.md) · [Model card](MODEL_CARD.md)

OncoBiomeFM converts fecal microbial abundance tables into reusable sample embeddings. Use the **128-dimensional fused representation** to retain information at the measured taxonomic resolution. Use the **64-dimensional shared representation** to compare WGS and 16S samples through 163 bacterial genera.

## Reuse the encoder

The [notebook](notebooks/OncoBiomeFM.ipynb) runs on a CPU with the published weights. Choose **Runtime → Run all** in Colab to extract embeddings, fit a predictor and apply it to new samples. The examples use synthetic data.

From the repository root with the [Python dependencies](requirements-cpu.txt) installed, you can also call the encoder directly.

```python
from oncobiome import run

coverage, embeddings = run("examples/cohort_wgs.tsv", "WGS")
fused = embeddings.filter(regex="^z_")
shared = embeddings.filter(regex="^shared_")
print(fused.shape, shared.shape)  # (48, 128) (48, 64)
```

### Fit a predictor for your own outcome

The example below fits a linear classifier on frozen WGS embeddings. Each fold holds out one of six study groups. Replace the [abundances](examples/cohort_wgs.tsv) and [labels](examples/cohort_meta.tsv) with your own tables, matching rows by `sample_id`.

```bash
python finetune_probe.py --assay WGS --input examples/cohort_wgs.tsv \
  --labels examples/cohort_meta.tsv --target label --task binary \
  --group study --splits 6 --out-dir runs/probe
python predict_probe.py --assay WGS --input examples/wgs.tsv \
  --head runs/probe/trained_head.npz --out runs/probe/predictions.tsv
```

Use `oof_predictions.tsv` to inspect predictions for held-out samples. The saved head uses all training rows. Evaluate that final fit on an independent cohort. The synthetic labels serve only to test the workflow. [Multiclass, regression and fine-tuning options](docs/workflows.md#fit-and-reuse-a-probe)

## Bring your data

Supply one CSV or TSV per assay with unique sample IDs and nonnegative abundances. Keep labels and covariates in a separate table. [Input formats and taxonomic coverage](docs/workflows.md#input-formats)

| Example input | Available embeddings | Research outputs |
|---|---|---|
| [WGS species](examples/roseburia.csv) · bacteria and optional fungi | Fused 128 and shared 64 | Research score, transfer from 16S, site weights |
| [16S bacterial genera](examples/16s.tsv) | Fused 128 and shared 64 | Research score, transfer from WGS, site weights |
| [WGS bacterial genera](examples/wgs_genus.tsv) | Shared 64 | Genus-based score, transfer from 16S |
| [ITS fungal genera](examples/its.tsv) | Fused 128 | Embeddings and coverage |

**Research use only.** The score measures similarity to tumor-associated profiles in the training data. It has no validated clinical cutoff. Use site weights only for comparisons among samples with known tumors. Check [taxonomic coverage](docs/workflows.md#check-coverage) before interpreting any comparison.

## What does the encoder preserve?

![Two synthetic WGS profiles exchange the abundance of two Roseburia species. The largest fused coordinate change is 0.0987 and all shared coordinates are unchanged.](docs/roseburia.svg)

In [these two samples](examples/roseburia.csv), two *Roseburia* species swap abundances while the genus total stays at 50%. The **128-dimensional fused embedding** retains species information. Its largest coordinate change is 0.0987. The **64-dimensional shared embedding** uses 163 bacterial genera common to WGS and 16S, so it stays identical. [Reproduce the example](docs/workflows.md#verify-the-software).

## Research workflows

- [Find similar samples](docs/workflows.md#find-similar-samples) in a reference cohort you provide.
- [Explain a score](docs/workflows.md#transfer-and-explain-a-score) or [test how changing a taxon's abundance affects it](docs/workflows.md#test-sensitivity-to-abundance-changes).
- [Fit a predictor](docs/workflows.md#fit-and-reuse-a-probe) for binary, multiclass or continuous outcomes.
- [Combine embeddings with clinical variables or compare repeated visits](docs/workflows.md#clinical-fusion-and-longitudinal-analysis).
- [Benchmark models](oncobiome_bench/README.md) on the same held-out samples.

[Encoder source](oncobiome/v6_model.py) · [Weights and checksums](weights/README.md) · [Reproducibility](docs/workflows.md#reproduce-a-run) · [Automated tests](https://github.com/ETao0202/OncoBiomeFM/actions/workflows/test.yml) · [MIT license](LICENSE)
