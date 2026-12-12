# Integrating Response-Network Evidence and Molecular Representations to Prioritize Ligand-Responsive Prokaryotic Transcription Factors

ligand2TF ranks 6,457 prokaryotic transcription factors for a query ligand.
The model uses protein similarity to known responders and chemical similarity
to each candidate’s known ligands. A dual encoder supplies a score when both
references are missing and helps refine the final ranking.

## Benchmark results

The [benchmark](benchmarks/) contains 874 documented responses. H@K measures
the fraction of query episodes with at least one held-out responder in the top K.
MRR is the mean reciprocal rank of the first held-out responder.

| Benchmark | Query episodes | H@10 | H@50 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Response-network completion | 758 | 45.12% | 59.23% | 0.2881 |
| Protein-component holdout | 706 | 13.17% | 25.21% | 0.0701 |
| Chemical-component holdout | 531 | 26.93% | 40.49% | 0.1615 |

[Analysis results](analysis_results/) include baseline comparisons, ablations and subgroup analyses.

## Installation

Run from the repository root with Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Example

This example uses synthetic data and trains the ranking correction for one epoch.

```bash
ligand2tf example --output data/example
ligand2tf train-gate --bundle data/example/validation/bundle.json --output data/example/head --smoke
ligand2tf predict --bundle data/example/test/bundle.json --checkpoint data/example/head --output data/example/ranks.tsv --top-k 10
ligand2tf evaluate --bundle data/example/test/bundle.json --checkpoint data/example/head --output data/example/metrics.tsv
```

`ranks.tsv` lists the top ten candidates per query and the evidence available
for each. `metrics.tsv` gives per-query results.

For the study data, see [input formats](docs/ARTIFACTS.md) and [training instructions](docs/USAGE.md).

## License

The [MIT License](LICENSE) covers the code and documentation.
Third-party data and pretrained models retain their original terms.
