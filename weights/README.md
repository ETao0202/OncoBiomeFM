# Frozen model files

The [web app](https://etao0202.github.io/OncoBiomeFM/) and [notebook](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb) load these files automatically.

| File | Contents |
|---|---|
| [schema.json](schema.json) | Ordered assay features, lineage mappings and shared genus indices |
| [inference.npz](inference.npz) | Encoder parameters and WGS and 16S scoring heads |
| [transfer_heads.npz](transfer_heads.npz) | Shared-genus and cross-assay scoring parameters |
| [tumor_site.npz](tumor_site.npz) | Six-label weights for cohorts with known tumors |

Keep all four files from the same commit. The [verification checks](../docs/workflows.md#verify-the-software) compare their SHA-256 digests with [SHA256SUMS.txt](SHA256SUMS.txt). For a publication, record the commit and digests with your profiling pipeline and input resolution.
