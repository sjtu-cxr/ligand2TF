# Analysis results

These files accompany *Integrating Response-Network Evidence and Molecular Representations to Prioritize Ligand-Responsive Prokaryotic Transcription Factors*.

## Resource and response organization

- `resource_candidate_counts.tsv`: curation counts and candidate-source memberships.
- `figure_s1_source_overlap.pdf`: response-source intersections.
- `global_locality.tsv`: protein and chemical locality with reference means (Section S3).
- `family_organization_and_recovery.tsv`: family-level locality, response degree and recovery.
- `family_locality_null.tsv`: replicate-level family reference statistics; missing
  values indicate that a replicate had no eligible neighborhood for that statistic.
- `family_associations.tsv`: exploratory associations across the eight jointly
  assessable families.

## Ranking and evaluation

- `benchmark_composition.tsv`: benchmark composition summaries, not the split edge files.
- `retrieval_metrics.tsv`: model and comparator retrieval metrics.
- `random_edge_seeded_baselines.tsv`: Random-edge random-ranking and
  response-degree metrics, including H@5, averaged over 100 seeded rankings.
- `channel_query_metrics.tsv`, `channel_fold_metrics.tsv`: channel-level query and fold results.
- `paired_bootstrap_contrasts.tsv`: paired differences and grouped-bootstrap intervals.
- `random_edge_target_ranks.tsv`: ranks for all 874 held-out response edges.
- `random_edge_route_targets.tsv`, `random_edge_route_recovery.tsv`: target-level
  ranks and summaries by evidence availability.
- `case_rank_comparison.tsv`: identities, response witnesses, literature references
  and channel ranks for the four examples in Table S1.

TP and TL denote protein-side and ligand-side transfer; Dstar denotes the
representation ensemble; B and F denote the backbone and final ranker. Ranks
start at one and refer to each query's active candidate library. An unavailable
transfer channel can still have a deterministic fallback rank; that rank is not
response evidence (Supplementary Table S1).

Primary retrieval metrics use the best held-out responder per query. Family and
route analyses use individual held-out response edges; their denominators differ.

## Protein representation comparison

`protein_encoder_metrics.tsv` compares six frozen protein representations in
the dual encoder for response-network completion (Table S8).
`protein_encoder_fold_metrics.tsv` and `protein_encoder_seed_metrics.tsv`
give the corresponding fold and individual-model results.

## Comparisons and rank refinement

- [External methods](external_metrics.tsv) and [paired differences](external_contrasts.tsv)
  cover Table 3 and Tables S9 and S11.
- [Rank fusion and LambdaRank](integration_metrics.tsv) and [paired differences](integration_contrasts.tsv)
  cover Tables S10 and S12. [Figure S2](figure_s2_lambdarank.pdf) shows
  [training and validation H@10](lambdarank_learning_curves.tsv) by ensemble size.
- [Shortlist cutoffs](refinement_cutoffs.tsv) and [top-ten gains and losses](refinement_transitions.tsv)
  compare B with F (Tables S13–S14).
- Tables S15–S17 report top-ten recovery by [transfer route](refinement_by_route.tsv),
  [response frequency](refinement_by_frequency.tsv) and [TF family](refinement_by_family.tsv).

These files use fractions for retrieval rates and MRR. Differences and 95%
grouped-bootstrap intervals use the same scale, with F minus the comparator
or F minus B. In Table S16, Query counts query episodes and Target counts
individual held-out associations.

## Configurations and provenance

[Model settings](../configs/) include the selected training epochs and ranking
parameters for each fold. The corresponding comparator settings are in
`joint_knn_selected_configurations.tsv`, `extratrees_configurations.tsv` and
`mlp_configurations.tsv`. The MLP used the three seeds in `configs/model.json`
and validation H@10, MRR and nDCG@10 for selection.

`manifest.json` provides SHA-256 checksums for the files in
this directory, with paths relative to `analysis_results/`. Training inputs,
candidate sequences, and evaluation partitions are available in
[`benchmarks/`](../benchmarks/).
