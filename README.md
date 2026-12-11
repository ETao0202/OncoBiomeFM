# OncoBiomeFM

OncoBiomeFM encodes fecal microbial abundance tables on a CPU. WGS inputs can retain bacterial and fungal species-level measurements. For cross-assay use the encoder projects bacterial profiles into a shared genus space. A research score is available for WGS and 16S. ITS fungal genus data can supply an embedding and coverage report.

## Local use

From the cloned repository or extracted package, run these commands with Python 3.10–3.12.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python smoke_release.py
.venv/bin/python app.py
```

Open the local URL printed by the last command. The interface runs on loopback and requires no network after dependencies are installed. Choose a synthetic example or upload an abundance table. Downloads include research output, match coverage and embeddings. For Windows, use the interpreter under `.venv\Scripts\python.exe`.

## Command-line tools

```sh
python score.py --assay WGS --input examples/wgs.tsv --out scores.tsv
python embed.py --assay 16S --input examples/16s.tsv --out embeddings.tsv
python score.py --task tumor-site --assay WGS --input examples/wgs.tsv --out tumor_sites.tsv
python embed.py --assay ITS --input examples/its.tsv --out its_embeddings.tsv
```

Probe_usage.md documents genus-only WGS input, cross-assay retrieval, tumor-site labels and supervised custom-task training. Sensitivity.md describes observed-profile score sensitivity. The oncobiome_bench directory evaluates registered prediction files against a fixed task manifest. For provenance, use the SHA-256 digests under weights. Add PyTorch to train low-rank or full models or to run native integrated gradients. The examples contain only synthetic specimens.

A high research score indicates similarity to the source tumor-associated profile. Patient risks, clinical cutoffs and the site of an unknown primary tumor have not been validated. Each assay has distinct feature coverage. The full 128-dimensional representation requires native input, and the cross-assay 64-dimensional representation requires measured shared bacterial genera.

The included `notebooks/OncoBiomeFM.ipynb` runs with a local Python kernel from this package, or on a Colab runtime from an anonymous GitHub clone. It tests the WGS example and demonstrates ITS embeddings and six-label site weights.

## Choosing feature resolution

The published encoder has 1,923 bacterial and 75 fungal species-level WGS features, 726 bacterial genus-level 16S features and 51 fungal genus-level ITS features. Of the WGS bacterial features, 1,024 have an SGB identifier. Of the 16S features, 37 have lineage labels with an unresolved genus. Its cross-assay branch compares 163 shared bacterial genera. The fused 128 coordinates also carry native and ancestral taxonomic information. In the WGS species-identity test, exchanging two species within the same genus changed the fused coordinates while preserving the shared coordinates. Species names or strain identities cannot be recovered from an isolated genus-level observation.

## External pipeline sensitivity

In an independent paired test on the Mayo Clinic Cancer Microbiome cohort, the same stool specimens produced different pan-cancer discrimination under MetaPhlAn and Kraken2. The six-site probe also changed its highest-ranked site for many specimens across these pipelines. Record your profiler, database version and matched abundance fraction with every result. Treat site weights as exploratory outputs for known tumor cases. The source data and probe assessment are identified in the [Mayo public data record](https://doi.org/10.17632/b8m9hpwc8p.3).

## Cross-assay scoring and attribution

```sh
python score.py --input examples/16s.tsv --assay 16S --source-assay WGS --attributions contributions.tsv --out scores.tsv
python evaluate_labels.py scores.tsv labels.tsv
python audit_cpu.py . cpu-audit.json
```

The cross-assay contribution table decomposes the score from the selected hybrid head. With a truncated table, add the reported omitted contribution once per specimen. Native integrated gradients require the optional PyTorch dependency. The grouped clinical fusion and longitudinal tools use the fused coordinates. The benchmark compares aligned predictions under a fixed study manifest. [Registered benchmark](oncobiome_bench/README.md)

The [browser demo](https://etao0202.github.io/OncoBiomeFM/) processes WGS and 16S inputs on your device. Use `python app.py` for the offline interface.

## Evidence versions

The historical paper, figures and result snapshots in this repository predate the revised specimen-linkage analysis. The revised analysis treats repeated profiling of held-out specimens and newly recruited cohorts as distinct tests. Use the [CPU verification record](validation/public_main_cpu.json) and [registered benchmark protocol](oncobiome_bench/README.md) to check the public software.
