# bloodboost

XGBoost-style gradient boosting in Blood, 2–6x faster than XGBoost in our benchmarks.

```sh
blood build bloodboost.main -o bin/bloodboost
bin/bloodboost train train.csv --label price --out model.json
bin/bloodboost predict model.json new.csv --out predictions.txt
```

`bin/bloodboost train --help` lists the settings. They mean the same as in XGBoost.

- The CSV needs a header row and numeric cells. Empty cells, `NA`, `NaN`, `nan` and `null` are missing.
- `--objective logistic` needs labels from 0 to 1 and predicts probabilities.
- `predict` finds columns by name, so their order doesn't matter and extra ones are ignored.
- Training uses all cores; `--threads N` limits it. The model is identical whatever the number.
- The model file is this tool's own JSON, not XGBoost's.

| File | What it does |
|---|---|
| `src/data.blood` | CSV reading and errors |
| `src/bins.blood` | Cut points and binning |
| `src/tree.blood` | Histograms, split search, tree growing |
| `src/threads.blood` | The thread limit |
| `src/model.blood` | Objectives, boosting loop, prediction, model JSON |
| `src/main.blood` | The command-line tool |

## Tests

`blood test` needs no Python: `tests/golden_tests.blood` holds predictions made by real XGBoost.

`parity/compare.py` trains both on the same data:

```sh
uv venv --python 3.12 parity/.venv
uv pip install --python parity/.venv/bin/python xgboost scikit-learn numpy
parity/.venv/bin/python parity/compare.py
```

With at most `max-bin` distinct values per feature, predictions match XGBoost to float rounding.
Above that the bins differ slightly, so trees do too, with the same accuracy on average.

## Speed

Seconds to bin and train, each at its own best thread count, on an M5 Pro (15 cores) against
XGBoost 3.5.0. Synthetic data, median of 3 runs. `parity/compare.py speed` reruns it.

| Rows x features | Depth | Trees | bloodboost | XGBoost |
|---|---|---|---|---|
| 1k x 10 | 6 | 100 | 0.007 | 0.031 |
| 10k x 20 | 6 | 100 | 0.031 | 0.089 |
| 100k x 50 | 6 | 100 | 0.130 | 0.376 |
| 100k x 50, 30% missing | 6 | 100 | 0.156 | 0.447 |
| 5k x 500 | 6 | 100 | 0.129 | 0.781 |
| 1M x 20 | 6 | 50 | 0.253 | 0.534 |
| 1M x 20 | 12 | 20 | 0.315 | 0.734 |

To stay fast on large data, the binned table is kept twice, by column and by block of features.
Each copy takes 1 byte per cell, or 2 for features with more than 256 slots. Missing values need a
slot of their own, so a feature with 256 bins and missing values takes 2. On large data with
missing values, `--max-bin 255` avoids that and trains about 20% faster, with slightly different
trees.

## License

[Apache 2.0](LICENSE)
