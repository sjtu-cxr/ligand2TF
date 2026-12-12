# Training and evaluation

See [installation](../README.md#installation) and the [synthetic example](../README.md#example).
For the pinned Linux CPU environment, install [these dependencies](../requirements-cpu-lock.txt)
before the package.

```bash
python -m pip install -r requirements-cpu-lock.txt
python -m pip install --no-deps .
```

## Train the dual encoder

The commands below use [fold 0](../benchmarks/splits/Random-edge/fold_0/) of
the network completion benchmark. Prepare the [inputs](ARTIFACTS.md) first.

```bash
fold=benchmarks/splits/Random-edge/fold_0
ligand2tf prepare-protein --candidates benchmarks/candidates.tsv \
  --alignments candidate_vs_candidate.m8 --output protein.npz

for seed in 42 20260717 20260718; do
  ligand2tf train-dstar --train "$fold/train.tsv" --validation "$fold/val.tsv" \
    --features features.npz --seed "$seed" --output "models/seed_$seed"
done
```

## Score validation and test queries

Prepare `validation_queries.json` and `test_queries.json` in the
[query format](ARTIFACTS.md#queries-and-predictions). Each stage uses the
responses available when its weights were fitted.

| Stage | Fitting responses | Weights |
| --- | --- | --- |
| Validation | Training | `validation_weights.npz` |
| Test | Training and validation | `refit_weights.npz` |

```bash
awk 'FNR == 1 && NR > 1 {next} {print}' "$fold/train.tsv" "$fold/val.tsv" > fit.tsv
for stage in validation test; do
  edges="$fold/train.tsv"
  weights=validation
  if [ "$stage" = test ]; then
    edges=fit.tsv
    weights=refit
  fi
  for seed in 42 20260717 20260718; do
    ligand2tf score-dstar --features features.npz --fit-edges "$edges" \
      --queries "${stage}_queries.json" --weights "models/seed_$seed/${weights}_weights.npz" \
      --output "${stage}_$seed.npz"
  done
  ligand2tf bundle --fit-edges "$edges" --protein protein.npz --queries "${stage}_queries.json" \
    --seed-scores "${stage}_42.npz" "${stage}_20260717.npz" "${stage}_20260718.npz" \
    --split Random-edge --fold 0 --stage "$stage" --beta 0.5 --output "bundles/$stage"
done
```

For other folds, use the corresponding [transfer weight](../configs/fold_selections.jsonl).

## Fit the ranking correction and evaluate

```bash
ligand2tf train-gate --bundle bundles/validation/bundle.json --output models/gate
ligand2tf predict --bundle bundles/test/bundle.json --checkpoint models/gate --output predictions.tsv --top-k 10
ligand2tf evaluate --bundle bundles/test/bundle.json --checkpoint models/gate --output metrics.tsv
```

Use fresh output paths for each run. For command options, run `ligand2tf --help`.

## Tests

```bash
python -m pip install '.[test]'
python -m pytest tests -q
```
