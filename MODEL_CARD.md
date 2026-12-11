# OncoBiomeFM model card

This release contains the frozen KrisEncoder, full-atlas WGS and 16S research-score heads, cross-assay heads and a six-label head for exploratory analysis of known tumors. Fitting used fecal abundance profiles. The 128-dimensional fused embedding retains native features and their taxonomic context. The 64-dimensional shared embedding uses bacterial genera. WGS native inputs include bacterial and fungal species. 16S inputs are genus-level. The ITS interface returns fungal-genus embeddings and coverage.

The research score ranks a profile relative to the training cases and controls. Absolute patient risk, clinical cutoffs, and localization of an unknown primary remain unvalidated. Model outputs can depend on the profiling pipeline and taxonomic coverage. The same specimen can receive different scores across assays. Disease-stage and treatment-response applications need independently labeled data.

The general-purpose weights shipped here include colorectal training data. Benchmarks that withhold the entire colorectal family require weights fitted to that exclusion. The benchmark evaluator compares predictions on a registered sample manifest, using linked study groups for paired uncertainty.

Run `python smoke_release.py` for synthetic examples and `python audit_cpu.py . cpu-audit.json` for an executable check of the release. Both use the four pinned CPU dependencies. Individual taxon contributions describe the model score at its specified reference composition. Native integrated gradients and training the neural encoder require optional PyTorch.

[Usage](README.md) · [Probe definitions](Probe_usage.md) · [Benchmark protocol](oncobiome_bench/README.md)
