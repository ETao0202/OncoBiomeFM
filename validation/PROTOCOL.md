# Frozen external validation

Selection was fixed before scoring. Use the first two newly collected cohorts in publication order with both colorectal cancer (CRC) and Control labels in the Piccinno et al. resource. Cohorts 1 and 2 lacked Controls. Cohort 3 is Czech (PRJEB72525), cohort 4 is Italian (PRJEB72526). The four inference files and both original random forest and encoding models were fitted before these datasets were retrieved. No target-cohort training, threshold fitting or taxonomic alias tuning is permitted.

Retain a published sample only if its name matches a unique ENA sample alias exactly or ends with an underscore followed by that alias. Require unique specimens and run identifiers. Restrict the primary contrast to the authors' CRC and Control groups. Exclude a candidate if a BioSample, run accession or exact alias matches the Kris records; verify the study accession and publication ID against the source catalog. These checks cannot identify individuals enrolled under unrelated identifiers. The Italian study includes additional specimens absent from the selected ENA deposit; those remain excluded. Assess cohorts separately.

Run the locked native WGS classifier and random forest on the same normalized species abundances. Use every matched specimen with positive panel coverage. Report within-cohort AUROC, average precision, class prevalence and coverage. Calculate percentile intervals using 2,000 paired case/control-stratified specimen bootstrap samples, seed 20261210. No architecture selection or tuning on outcomes. These are retrospective public cohorts from a single publication.

[Published study](https://doi.org/10.1038/s41591-025-03693-9) · [Profiles and metadata](https://doi.org/10.5281/zenodo.15069069)
