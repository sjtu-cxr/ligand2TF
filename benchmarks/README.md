# Benchmark data

The benchmark links 552 ligands to 476 responding proteins through 874 documented
responses. The full library contains 6,457 distinct protein sequences.

| Table | Contents |
| --- | --- |
| [Responses](responses.tsv) | One row per ligand–sequence pair, with TF family, organism and sources |
| [Evidence](response_evidence.tsv) | Database records, publications and assay details for each response |
| [Candidates](candidates.tsv) | Protein sequences in library order, with accessions and source identifiers |

Join responses to evidence by `edge_id` and to candidates by `sequence_md5`.
Ion identifiers in `ligand_key` start with `ion:`.
Please credit the original sources listed in the tables when reusing the data.

## Five-fold splits

| Benchmark | Directory | Responses |
| --- | --- | ---: |
| Response-network completion | [Random-edge](splits/Random-edge/) | 874 |
| Protein-component holdout | [TF-50](splits/TF-50/) | 874 |
| Chemical-component holdout | [Ligand-Morgan-0.5](splits/Ligand-Morgan-0.5/) | 788 |

Each folder from `fold_0` to `fold_4` contains `train.tsv`, `val.tsv` and
`test.tsv`. Chemical holdout includes only ligands with a usable fingerprint.
