# Analysis results

Query-level recovery counts a hit if any held-out responder ranks in the top K.
Target-level recovery counts each held-out ligand–TF pair separately.
Rates and paired differences are reported as fractions.

| Analysis | Results |
| --- | --- |
| Data sources | [Counts](resource_candidate_counts.tsv), [overlap (Figure S1)](figure_s1_source_overlap.pdf) |
| Response neighborhoods | [Locality](global_locality.tsv), [TF families](family_organization_and_recovery.tsv), [correlations](family_associations.tsv), [reference graphs](family_locality_null.tsv) |
| Benchmark performance | [Splits](benchmark_composition.tsv), [metrics](retrieval_metrics.tsv), [baselines](random_edge_seeded_baselines.tsv), [paired differences](paired_bootstrap_contrasts.tsv) |
| Scoring channels | [Queries](channel_query_metrics.tsv), [folds](channel_fold_metrics.tsv), [target ranks](random_edge_target_ranks.tsv) |
| Transfer routes (Tables S1–S2) | [Examples](case_rank_comparison.tsv), [targets](random_edge_route_targets.tsv), [recovery](random_edge_route_recovery.tsv) |
| Protein encoders (Table S8) | [Ensembles](protein_encoder_metrics.tsv), [folds](protein_encoder_fold_metrics.tsv), [individual models](protein_encoder_seed_metrics.tsv) |
| External methods (Tables S9, S11) | [Metrics](external_metrics.tsv), [paired differences](external_contrasts.tsv) |
| Fusion and LambdaRank (Tables S10, S12) | [Metrics](integration_metrics.tsv), [paired differences](integration_contrasts.tsv), [learning curves](lambdarank_learning_curves.tsv), [Figure S2](figure_s2_lambdarank.pdf) |
| Rank refinement (Tables S13–S17) | [Cutoffs](refinement_cutoffs.tsv), [gains and losses](refinement_transitions.tsv), [transfer routes](refinement_by_route.tsv), [response frequency](refinement_by_frequency.tsv), [TF families](refinement_by_family.tsv) |
| Model settings | [ligand2TF](../configs/), [joint kNN](joint_knn_selected_configurations.tsv), [ExtraTrees](extratrees_configurations.tsv), [MLP](mlp_configurations.tsv) |

`T_P` and `T_L` denote protein-side and ligand-side transfer. `Dstar` is the
dual-encoder ensemble, `B` the backbone and `F` the final ranker.
Refinement gains are measured as `F − B`.
