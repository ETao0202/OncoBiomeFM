# OncoBiomeFM model card

[Encoder](README.md#reuse-the-encoder) · [Examples](README.md#bring-your-data) · [Analysis guide](docs/workflows.md)

## Intended use

OncoBiomeFM encodes fecal microbial abundance profiles for research. The model accepts taxon abundances produced by a profiling pipeline. Raw reads, clinical histories and sample identifiers are outside its feature set.

The [encoder](oncobiome/v6_model.py) combines measured taxa, their taxonomic lineages and bacterial genera shared between assays. The [pretraining procedure](oncobiome/pretrain.py) uses masked features and paired observations. The Python package and notebook load the [frozen parameters](weights/README.md) included with the code.

| Input | Native vocabulary | Interpretation |
|---|---|---|
| Shotgun metagenomics (WGS) | 1,923 bacterial and 75 fungal species features | Fused coordinates can distinguish species within a genus. |
| 16S rRNA amplicons | 726 bacterial genus features | A genus observation cannot identify individual species. |
| ITS amplicons | 51 fungal genus features | The model exports embeddings and coverage. No ITS scoring head has been validated. |

The vocabulary contains 2,775 native features and 2,305 lineage groups. The shared branch uses 163 bacterial genera. For WGS genus tables only the shared representation is available. Cross-assay comparisons require positive matched abundance among the shared genera.

## Reading the outputs

- **Research score.** A higher score indicates greater similarity to tumor-associated profiles in the training cohorts. Patient risk and clinical decision thresholds have not been validated.
- **Transfer.** The arrow runs from the assay used to fit the scoring head to the input assay. A 16S → WGS analysis applies the 16S head to WGS data. The transfer model uses shared embeddings and centered log-ratio genus abundances. Its scores can differ from the default scores for the same table.
- **Contributions.** For transfer, the reported values describe changes from a uniform reference averaged over two feature replacement orders. Add the reference and the omitted contribution once each to the sum of the displayed score contributions. The result recovers the transfer score within numerical tolerance. Attribution cannot establish causation.
- **Site weights.** These six relative weights sum to one even for samples outside the label set. They are for exploratory comparisons in known tumor cohorts. Localization of an unknown primary has not been validated.

## Evaluation limits

The supplied encoder was fitted using colorectal profiles. An evaluation of transfer to an unseen cancer family must exclude that family and its linked studies during fitting. A held-out split for a new prediction head alone cannot establish that independence.

Coverage and the profiling pipeline can affect the same sample's score. Record the assay, profiler and database release. Review the [external evaluation protocol](validation/PROTOCOL.md), [cohort summaries](validation/external_summary.tsv) and [matched comparison with MBEmbed](validation/mbembed_summary.tsv) separately from the [synthetic software checks](docs/workflows.md#verify-the-software). The synthetic tables test software behavior and carry no evidence of predictive performance.
