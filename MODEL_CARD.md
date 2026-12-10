# OncoBiomeFM model card

## What researchers can do today

**Score a new specimen.** The frozen encoder and two assay-specific heads rank fecal WGS or 16S profiles along a tumor-versus-healthy axis. The result can be evaluated in a new cohort without fitting that cohort's labels.

**Reuse the representation.** Export 128 coordinates for each specimen. Use them to inspect cohort structure, find similar profiles, or train a separate head with labels from a new endpoint. The Colab includes a nearest-neighbor example. The additional 64 coordinates summarize the shared bacterial-genus branch. Assay, study and technical variation can still influence distances; inspect these factors before interpreting clusters.

**Test transfer with limited labels.** Train the new head on labeled source patients and hold out entire patients and studies for evaluation. With 8 target-family examples per class from other studies, family-weighted AUROC was 0.555 for the pretrained encoder and 0.571 for random forest; with 32 per class the values were 0.642 and 0.619. The group-weighted paired intervals crossed zero at both budgets. This is a research workflow for testing a new endpoint. Recurrence, complications, survival, tumor-site classification and treatment selection would each need dedicated labels and validation.

## Training and scope

Four Kris/HGMT fecal abundance panels contributed 14,005 usable assay observations to the release encoder, after removing known duplicate and empty observations. The audited inventory contains 13,675 specimen identifiers. Training combined masked detection and abundance reconstruction, taxonomic reconstruction and alignment for paired WGS/16S profiles. The 2,775-column release schema spans all measurement domains; an individual sample provides only its measured domain(s). Public scoring supports WGS bacteria with optional fungi and bacterial 16S. Standalone ITS scoring has no fitted public head. The release score has no established clinical cutoff and was not calibrated for population screening.

## Comparisons on identical evaluation splits

The primary test withheld the target tumor family and its linked research groups from OncoBiomeFM pretraining, feature selection and classifier fitting. Frozen published encoders were evaluated by fitting the same readout protocol on covered source samples and ranking the same held-out test samples. Published encoders have different pretraining sets, taxonomic units and platform coverage. Public pretraining overlap for external models could not be fully audited.

| Evaluation | Target coverage | OncoBiomeFM | Random forest | Representation comparator |
| --- | --- | ---: | ---: | --- |
| Complete primary benchmark | 13 families, 40 linked groups | 0.665 | 0.638 | — |
| MGM-matched specimens | 13 families, 7,718 test-cell observations | 0.667 | 0.626 | MGM 0.560 |
| WGS paper-informed transformer | 4 families, 2,228 test-cell observations | 0.674 | 0.674 | Kris-trained transformer 0.629 |
| WGS published MBEmbed | 4 families, 2,228 test-cell observations | 0.674 | 0.674 | MBEmbed 0.596 |

All values in the table are family-weighted AUROC. Across the full primary set, the paired group-weighted difference versus random forest was +0.036 (95% bootstrap interval +0.016 to +0.057). Eight families had a single test research group. Same-organ clinical comparators covered only two families, with family-weighted AUROCs of 0.593 and 0.565 for OncoBiomeFM and random forest. For 311 pretreatment immunotherapy specimens, OncoBiomeFM AUROCs were 0.520 for disease control and 0.469 for objective response.

**MGM** learns reusable microbial community representations from genus-level profiles across diverse contexts. We used the published general-model checkpoint and matched-genus preprocessing. This benchmark measures the entire usable pipeline, including input resolution. [MGM paper](https://doi.org/10.1002/advs.202513333)

**BiomeGPT** uses a taxonomy-aware species-level transformer and masked-abundance learning. The v2 authors evaluate health status across 34 phenotypes and use a broad-body-site pretraining phase followed by gut-specific pretraining. This supports a different research question from transfer to a tumor family absent from training. We trained an eight-layer implementation on Kris WGS folds using a fecal-only training phase. The authors' v2 manuscript describes a different pretraining corpus and task adaptation, and lists Supplementary File 3 for code and weights. The publisher's indexed supplements did not provide that file at the time of this evaluation. An official BiomeGPT checkpoint result remains unavailable. [BiomeGPT v2](https://www.biorxiv.org/content/10.64898/2026.01.05.697599v2) · [Publisher supplements](https://www.biorxiv.org/content/10.64898/2026.01.05.697599v2.supplementary-material)

**MBEmbed** supplies a 1,024-dimensional frozen representation learned from 85,364 gut metagenomes. We ran its official weights and preprocessing, mapping named WGS species to the authors' WIS reference. Only 151 of 885 unique non-unknown reference names matched the Kris vocabulary. The authors describe name-based alignment as approximate and prefer WIS genome IDs when available. The group-weighted AUROC difference versus MBEmbed was +0.083 (95% paired bootstrap interval +0.038 to +0.126). This comparison is specific to available species names. [Author code and weights](https://github.com/LironZa/MBEmbed/tree/c69ac968ab3061f423ca7a09436ab4622f60ba95) · [Matched results](validation/mbembed_summary.tsv)

## External colorectal cancer validation

The released model and the previously fitted release random forest were tested on two newly collected WGS cohorts from the same 2025 study. Selection was locked before scoring. We checked public study, specimen, run and alias identifiers against the source workspace. All 198 eligible profiles had positive coverage. Indirect overlap under unrelated identifiers cannot be ruled out. The Italian table included 80 additional specimens outside the uniquely linked deposit; they were excluded upstream. Separate confidence intervals below are specimen-level, stratified bootstrap intervals conditional on each cohort.

| Cohort | CRC / controls | OncoBiomeFM AUROC (95% CI) | RF AUROC | Paired AUROC difference (95% CI) | Average precision, FM / RF | Median matched abundance |
| --- | ---: | --- | ---: | --- | --- | ---: |
| Czech, PRJEB72525 | 59 / 46 | 0.758 (0.655–0.850) | 0.718 | +0.039 (−0.018 to +0.108) | 0.810 / 0.752 | 87.5% |
| Italian, PRJEB72526 | 59 / 34 | 0.750 (0.644–0.847) | 0.813 | −0.063 (−0.156 to +0.037) | 0.848 / 0.891 | 92.0% |

The model ranked cases above controls in both cohorts. Model ordering changed across cohorts, and both paired intervals included zero. Both external cohorts concern colorectal cancer; evidence for a new patient population or another tumor family requires a corresponding study. [Protocol](validation/PROTOCOL.md) · [All estimates and intervals](validation/external_summary.tsv) · [Source paper](https://doi.org/10.1038/s41591-025-03693-9) · [Data deposition](https://doi.org/10.5281/zenodo.15069069)

## Distribution and checks

The portable format contains numeric arrays for the inference encoder and both linear heads, plus the frozen schema. It omits training-only reconstruction heads and uses no pickle loading. Its specimen scores and all 192 embedding coordinates were compared on a Mac CPU with the original PyTorch encoder and scikit-learn heads, using both synthetic assay examples and 124 real Czech profiles. Maximum absolute score and embedding differences on the Czech profiles were 3.1×10⁻⁷ and 2.9×10⁻⁶, respectively. The public dataset tables and private training profiles are not needed for inference. [Source HGMT database](https://doi.org/10.1186/s13059-025-03865-3)
