# Research probes

For an already annotated WGS or 16S tumor specimen, run the following from the staging release.

```sh
python score.py --task tumor-site --assay WGS --input examples/wgs.tsv --out site_weights.tsv
```

The six normalized model weights cover breast, colorectal, gynecologic, lung, melanoma and pancreas labels. They sum to one within this restricted vocabulary. Class-balanced fitting changes their relationship to disease prevalence. A sample from any other condition can still receive a high weight. These values are intended for exploratory analysis of known tumor cohorts. The held-study tests do not establish within-clinic localization performance.

For ITS fungal-genus profiles use the embedding command.

```sh
python embed.py --assay ITS --input examples/its.tsv --out its_embeddings.tsv
python score.py --assay ITS --input examples/its.tsv --out its_coverage.tsv
```

ITS input supports panel identifiers, bare genus names and genus-level fungal lineages. The first command exports the 128-dimensional representation. The bacterial shared coordinates are recorded as missing. The second command returns panel coverage, a missing tumor score and the status flag `no_validated_ITS_head`. The encoder saw ITS data in pretraining. Outcome prediction from ITS still requires independent validation.

A WGS cohort reported only at bacterial genus resolution can use the frozen shared panel directly. Supply `--assay WGS --level genus` to score.py or embed.py. On a genus table, the default same-assay head is shared64. Choosing `--source-assay 16S` selects the cross_v2 hybrid and supports `--attributions output.tsv`. The embedding command returns 64 shared coordinates. It cannot recover native WGS species abundances. With `--level auto` WGS first tries native species, then tries the shared genus panel when no native feature matches. Set table orientation explicitly when identifier conventions are ambiguous.

For cross-assay retrieval, supply both assay types: `python similar_samples.py --input examples/16s.tsv --assay 16S --reference examples/wgs.tsv --reference-assay WGS --space shared64 --out neighbors.tsv`. The output reports cosine similarity, the number of valid candidates and the difference between the best and second-best similarity. This difference describes ambiguity within the supplied pool. It is not a probability of common diagnosis or shared identity. Use embeddings generated from the same weight bundle for precomputed reference inputs.

For a labeled cohort, `finetune_probe.py --input profiles.tsv --assay WGS --labels labels.tsv --target response --group study --task binary --mode lora --out-dir fitted` fits a rank-four update of the final fusion projection and a task head. Select `--mode full` to update all encoder branches, or `--mode linear` for the frozen probe. Neural adaptation requires PyTorch and uses fixed epoch budgets. The out-of-fold predictions come from separately trained models. To score another cohort with the exported final fit, run `python predict_probe.py --head fitted/trained_head.npz --input new.tsv --assay WGS --out scores.tsv`. Use an independent cohort to estimate external performance. A publicly pretrained encoder may have already seen data that a user's downstream splitter holds out.

For longitudinal observations, run `python longitudinal_trajectory.py --embeddings embeddings.tsv --scores scores.tsv --metadata visits.tsv --study-col study --out-tsv changes.tsv --out-json summary.json`. The visits file contains sample_id, subject_id and numeric or ISO-date timepoint. The CLI compares the earliest and latest recorded visits for each subject, requires unambiguous observed endpoints, and uses the 128 fused coordinates by default. The reported study-bootstrap interval weights studies equally. An optional subject-level response group gives an unadjusted between-group comparison.
