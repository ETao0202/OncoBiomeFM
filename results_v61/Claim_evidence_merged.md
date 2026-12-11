> **Historical analysis.** This snapshot predates the specimen-overlap audit. Its cohort denominators, figures, performance claims and sign-off have been superseded. For software verification use the [public CPU audit](../validation/public_main_cpu.json).

# Claim-to-Evidence Map (Merged Final Results)

## Transfer to an unseen tumor family
- `results_kris_submission/publication_tables/S05_Diagnosis.tsv`
- `results_kris_submission/publication_tables/S14_FM_comparisons.tsv`

## Strict WGS comparison with TaxoMFM
- `results_kris_v6_extension/tables/taxo_paired.tsv`
- `results_kris_v6_extension/tables/taxo_cells.tsv`

## Transfer across assays (`16S <-> WGS`)
- `results_kris_v6_extension/tables/cross_paired.tsv` (original `shared64` & `noalign` ablation)
- `results_kris_v6_extension/tables/cross_cells.tsv`
- `results_kris_v6_fixes/cross_assay_fixed_summary.tsv` (training-fold `AssayNorm`/`CORAL` & residual `CLR` recovery)
- `results_kris_v6_fixes/cross_assay_fixed_paired.tsv`

## Organ discrimination and pathology support
- `results_kris_v6_extension/tables/host_organ_summary.tsv`
- `results_kris_v6_extension/tables/probe_class_recall.tsv`
- `results_kris_v6_extension/tables/pathology_support.tsv`
- `results_kris_v6_extension/tables/colorectal_stage_verified_support.tsv`

## Host phenotypes and geography
- `results_kris_v6_extension/tables/host_organ_summary.tsv` (sex, country, original probes)
- `results_kris_v6_extension/tables/geographic_transfer.tsv`
- `results_kris_v6_fixes/host_reg_fixed_summary.tsv` (inner `GroupKFold`-CV Ridge Age/BMI probes)
- `results_kris_v6_fixes/host_reg_fixed_paired.tsv`
- `results_kris_v6_fixes/host_reg_alphas.tsv`

## Clinical increment and adjusted association
- `results_kris_v6_extension/tables/clinical_increment.tsv`
- `results_kris_v6_extension/tables/adjusted_OR.tsv` (unpenalized complete-case)
- `results_kris_v6_fixes/adjusted_OR_fixed.tsv` (nuisance-penalized full-cohort + complete-case sensitivity across `lam = 1e-4, 1e-3, 1e-2`)

## Cross-cohort attribution and fungal sensitivity
- `results_kris_v6_extension/tables/attribution_QC.tsv`
- `results_kris_v6_extension/tables/driver_reproducibility.tsv`
- `results_kris_v6_extension/tables/driver_prevalence_null.tsv`
- `results_kris_v6_extension/tables/fungal_ablation.tsv`
