> **Historical analysis.** This snapshot predates the specimen-overlap audit. Its cohort denominators, figures, performance claims and sign-off have been superseded. For software verification use the [public CPU audit](validation/public_main_cpu.json).

# OncoBiomeFM Nature Communications Pre-Submission Audit
*(Structured using K-Dense `scientific-writing`, `scientific-critical-thinking`, and `scholar-evaluation` frameworks + `nature-skills` claim-evidence verification)*

## 1. Claim–Evidence Traceability Check
- **Zero-fabrication audit**: Every AUROC, aOR, p-value, sample denominator, and coverage metric in `MANUSCRIPT_NC.md` traces 1-to-1 to locked tables in `results_kris_v6_extension/`, `results_kris_v6_fixes/`, or `results_nc_package/tables/`.
- **Leakage integrity**: Former `external_cmd3_crc_zeroshot.tsv` (which had 11/11 BioProject overlap with HGMT) was purged from `github_quickstart` and replaced by 0%-leakage Leave-Colorectal-Out (`external_cmd3_crc_zerocrc_crosspipeline.tsv`, 0/11 BioProject overlap).
- **Modal calibration**: Zero causal or clinical-diagnostic overclaims; observational associations are explicitly framed as cross-sectional representations and incremental risk features.

## 2. Top 4 Anticipated Reviewer Critiques & Pre-Emptive Defenses
1. **"Mean AUROC 0.657–0.679 is too low for clinical cancer screening."**
   - *Defense built into Abstract & Discussion*: Explicitly disclaims standalone screening; anchors contribution on unseen-family transfer (+0.036 to +0.105 over baselines), cross-assay unification (16S→WGS 0.686), and +0.152 clinical increment (aOR = 2.621).
2. **"Why did `CLR_linear` beat `KrisEncoder_128d` on IBD (0.712 vs 0.655 at n=20)?"**
   - *Defense built into Results 5 & Discussion*: Framed proactively as an honest boundary control—128d shared-genus compression is engineered for cross-assay and unseen-tumor domain shift, whereas full-species in-domain linear models retain an edge in single-assay, species-resolved non-cancer cohorts.
3. **"Neutral fungal ablation (-0.009) might just mean your WGS pipeline failed to detect fungi."**
   - *Defense built into Results 4 & Fig. 4c*: `wgs_fungal_sparsity_diagnostic.tsv` (*n* = 4,744) proves 99.98% non-zero coverage and 28.86% density for `WGS_Fungi` (exceeding bacterial density 9.65%), isolating a genuine signal ceiling.
4. **"What if a reviewer asks for a 2024–2026 external cohort completely absent from both HGMT and CMD3?"**
   - *Actionable readiness*: `score.py` and `oncobiome_bench/evaluate_benchmark.py` accept any genus-level TSV in 1 command, enabling <10-minute turnaround during Major Revision.
