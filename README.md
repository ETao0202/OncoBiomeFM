# OncoBiomeFM

Score a fecal microbiome profile and export its embedding on a CPU. The model was pretrained on the Kris extract of HGMT and has fitted WGS and 16S tumor-versus-healthy scoring heads.

**[Run the browser demo](https://etao0202.github.io/OncoBiomeFM/)** · **[Open in Colab](https://colab.research.google.com/github/ETao0202/OncoBiomeFM/blob/main/notebooks/OncoBiomeFM.ipynb)** · [Evidence and model comparisons](MODEL_CARD.md)

The browser demo runs on your device. Select an assay and click **Try synthetic example**, or choose your own abundance table. Download scores, coverage statistics, and embeddings. Colab also demonstrates finding similar profiles in your own cohort using cosine distance. A hosted Colab runtime receives files you upload there.

## Run locally

Use Python 3.10 or later in a virtual environment. The repository includes the frozen inference weights. CPU inference needs NumPy, pandas and SciPy. Scikit-learn supplies the optional evaluation tools.

```bash
git clone https://github.com/ETao0202/OncoBiomeFM.git
cd OncoBiomeFM
python -m pip install -r requirements.txt
python score.py --assay WGS --input examples/wgs.tsv --out scores.tsv
python examples/check_scores.py scores.tsv examples/wgs_expected.tsv
python embed.py --assay 16S --input examples/16s.tsv --out embeddings.tsv
```

On the WGS example, demo_A matches five taxa and scores approximately 0.757960. The two synthetic profiles illustrate file format and inference. For a local graphical interface, install the demo dependencies and run the following from this directory.

```bash
python -m pip install -r requirements-demo.txt
python app.py
```

### Transfer a classifier between assays

`--assay` describes the input table. `--source-assay` selects the assay used to train the classifier. These examples use the shared-genus representation in opposite directions and run on a CPU with the standard requirements.

```bash
python score.py --assay 16S --source-assay WGS --space shared64 --input examples/16s.tsv --out wgs_to_16s.tsv
python score.py --assay WGS --source-assay 16S --space shared64 --input examples/wgs.tsv --out 16s_to_wgs.tsv
```

`shared64` uses 64 shared-genus coordinates. `fused128` uses the complete 128-coordinate representation. With only `--assay`, scoring uses the original same-assay classifier. Selecting a source explicitly uses a classifier fitted on the subset with coverage for transfer evaluation. Cross-assay scores require a positive shared-genus signal. A shared-genus random forest scored higher in both directions in the held-family evaluation.

### Explain an individual score

Install PyTorch for signed integrated gradients. The following example writes each specimen's 20 largest contributions by absolute size. The same option works with a cross-assay classifier. The Colab notebook includes both workflows.

```bash
python -m pip install torch
python score.py --assay WGS --input examples/wgs.tsv --out scores.tsv --attributions explanations.tsv --top-k 20
```

A positive contribution raises the model log odds relative to a healthy training reference. A negative contribution lowers them. `Native` labels refer to measured taxa, `Lineage` to taxonomic aggregates, and `Shared` to shared genera. The explanation includes the reference and sample logits, the reconstruction residual across all features, and an indicator for a fallback reference. Use the signs to interpret the classifier's score. A causal effect of a taxon requires independent evidence.

## Bring a cohort

Supply CSV or TSV with one specimen per row or per column. Use unique, nonempty sample IDs and nonnegative counts or abundances. The loader preserves text IDs and detects common sample, taxonomy, OTU and MetaPhlAn headers. Use `--taxa-in-rows` or `--taxa-in-columns` to resolve ambiguous orientation. Provide the full measured profile for normalization.

| Assay | Supported inputs |
| --- | --- |
| WGS | Bacterial species with optional fungal species. Accepts MetaPhlAn single-sample and merged abundance tables, ranked lineages ending at species, plain species names, or the original prefixed panel names. |
| 16S | Bacterial genera. Accepts genus-collapsed QIIME-style taxonomy tables, semicolon lineages, genus-prefixed labels or plain genera. ASV sequences and opaque feature IDs require an upstream taxonomy assignment and genus collapse. |

For all-rank taxonomic profiles the importer selects the assay's target rank so a feature and its ancestors do not both contribute. Matching normalizes case, spaces and underscores. Taxonomy database versions and renamed organisms can still reduce coverage. Unknown taxa at the relevant rank contribute to the measured-domain normalization denominator. [Vocabulary](weights/schema.json) · [Example profiles](examples/)

| Output | Meaning |
| --- | --- |
| research_score | Ranking relative to tumor cases and healthy controls in training. No clinical decision threshold or prospective absolute-risk calibration has been established. |
| matched_nonzero_taxa | Count of distinct panel taxa with positive retained abundance. |
| matched_feature_fraction | Fraction of positive input features at the relevant rank that matched, before the WGS fungal abundance filter. |
| matched_abundance_fraction | Matched share of input mass among relevant measurement domains before filtering. When different domains have different sequencing units, interpret their pooled fraction accordingly. |
| z_000 through z_127 | Full specimen embedding for cohort exploration or a separately trained downstream head. |
| shared_000 through shared_063 | Shared-genus representation trained using paired assays. The shared representation is zero for profiles without positive shared-genus signal. |

An uncovered specimen in a partly covered cohort receives a missing score and embedding. An entirely unrecognized vocabulary raises an input error. Check coverage before comparing cohorts or fitting a new endpoint. To evaluate new tumor-versus-healthy labels, prepare a TSV with `sample_id` and `label` (1 for tumor, 0 for healthy), containing exactly the scored specimens. Report exclusions and evaluate each independent study separately.

```bash
python evaluate_labels.py scores.tsv labels.tsv
```

## Adapt the encoder

For a new labeled endpoint, start by freezing the encoder and fitting a simple head to the 128 specimen coordinates. Fit preprocessing and the head on source studies. Evaluate it on separate patients and studies. A head trained on tumor-versus-healthy labels measures that endpoint only.

The [full PyTorch package](https://github.com/ETao0202/OncoBiomeFM/releases/download/v1.0.0/OncoBiomeFM-v1.0.0-PyTorch.zip) includes the trainable encoder, masked reconstruction heads, schema and both fitted research heads. Unzip it into `pytorch_release/` in the cloned repository. To load the encoder for adaptation:

```python
import json
from pathlib import Path
import torch
from profiles import prepare
from v6_model import KrisEncoder

release = Path("pytorch_release")
schema = json.loads((release / "schema.json").read_text())
encoder = KrisEncoder(schema)
encoder.load_state_dict(torch.load(release / "encoder.pt", map_location="cpu", weights_only=True)["state"])
encoder.eval()
x, observed, coverage = prepare("examples/wgs.tsv", "WGS", schema)
with torch.no_grad():
    z, shared = encoder.encode(torch.from_numpy(x), torch.from_numpy(observed))
print(z.shape, shared.shape)  # two specimens, 128 and 64 coordinates
```

## Research artifacts

The portable release contains numeric inference tensors, fitted classifiers, healthy reference vectors and the taxonomy schema. It runs on a CPU without an OSC account. [Download the release](https://github.com/ETao0202/OncoBiomeFM/releases/tag/v1.1.0) · [External validation](validation/PROTOCOL.md) · [Training source](training/)

The original OSC jobs use the site's PyTorch module, the trusted original checkpoint and the Kris workspace. Run `sbatch --wait osc/run.sbatch` to replay both assays or append `--holdout` for the archived breast study. Training needs the original project data and environment.

The MIT license covers this project's code and released inference weights. The cited resources and third-party models retain their own terms.
