# OncoBiomeFM

**[Open OncoBiomeFM in your browser ↗](https://etao0202.github.io/OncoBiomeFM/)** · [Run the Colab notebook](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb) · [Research workflows](docs/workflows.md) · [Model card](MODEL_CARD.md)

OncoBiomeFM is a pretrained gut microbiome encoder for cancer research. It turns fecal microbial abundance tables into numerical profiles called *embeddings*. Use them to compare samples across studies, transfer a research score between WGS and 16S, or study an outcome in your own cohort.

## Try it without an account

1. Open the [web app](https://etao0202.github.io/OncoBiomeFM/) and select **Try synthetic example**. The first run loads the model.
2. Check the two sample scores and matched abundance. Select **Download scores** or **Download embeddings** to save a TSV.
3. To see which genera contribute to a cross-assay score, choose **Transfer and explain** and run the example again. **Download contributions** gives the signed contributions for each sample.

The web app processes your table in the browser. No installation or sign-in is required. The optional Colab notebook runs on Google infrastructure.

## Bring your data

Choose the assay and taxonomic resolution, select a CSV or TSV file and click **Run analysis**. Use one sample per row, unique IDs in the first column and nonnegative abundances. For transposed tables, select **Taxa in rows**. [See input formats](docs/workflows.md#input-formats).

| Example table | Embeddings | Additional analyses in the browser |
|---|---|---|
| [WGS species](examples/roseburia.csv) · bacteria and optional fungi | Fused 128 and shared 64 | Research score, transfer from 16S, site weights |
| [16S bacterial genera](examples/16s.tsv) | Fused 128 and shared 64 | Research score, transfer from WGS, site weights |
| [WGS bacterial genera](examples/wgs_genus.tsv) | Shared 64 | Genus-based score, transfer from 16S |
| [ITS fungal genera](examples/its.tsv) | Fused 128 | Coverage only |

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
