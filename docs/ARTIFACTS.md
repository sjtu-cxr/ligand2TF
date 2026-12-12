# Input formats

The [benchmark tables](../benchmarks/) supply ligand keys, protein sequences
and response records. Prepare the feature arrays and alignments separately.

## Frozen features

In `features.npz`, L is the number of ligands and P the number of candidate
proteins. Feature rows follow the order of the two identifier arrays.

| Key | Shape | Contents |
| --- | --- | --- |
| `ligand_keys` | L | Unique ligand keys, including `ion:` labels |
| `candidate_hashes` | P | Sequence MD5 strings in library order |
| `molformer` | L × 768 | MoLFormer embeddings |
| `ecfp` | L × 2048 | Radius-2 Morgan fingerprints |
| `ion` | L × 10 | Ion descriptors |
| `is_ion` | L | Boolean ion mask |
| `esm` | P × 1280 | ESM2-650M embeddings |

Use finite `float32` values for the four feature matrices and zeros for
unused ligand features. Chemical transfer uses Morgan Tanimoto similarity
with RDKit 2026.3.3. Ions have no structural transfer score.

## Protein alignments

`prepare-protein` reads [candidates.tsv](../benchmarks/candidates.tsv) and
standard 12-column MMseqs2 m8 alignments keyed by `sequence_md5`.
Each score is sequence identity times the smaller of the two alignment
coverage fractions. Unreported alignments score zero.

## Queries and predictions

In `queries.json`, `query_ids` lists unique ligand keys and `split_units`
gives the corresponding group for each query. For training and evaluation,
`relevant_hashes` lists the held-out responder hashes for each query.

`bundle.json` links the fitting responses, protein similarities and three
dual-encoder score matrices in matching query and candidate order.
The ranker excludes known responders for each query.

`predict` writes `query_id`, `candidate_hash`, `rank`, `score`,
`protein_transfer_available` and `ligand_transfer_available`.
Rank 1 is the highest priority.
