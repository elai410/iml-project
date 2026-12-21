# Helen's results

Helen's space, organized however she likes. `_template/` holds a `set.json` and an `EXPERIMENT.md`
in the form Eddy's sets use, so the index scripts and the agents on both sides can read a new set
without help. Describing exactly what was run, and how it differs from Eddy's protocol, is what lets
the paper compare the two designs accurately.

## Putting predictions into the same analysis as Eddy's runs

A model trained outside this code joins Eddy's tables through its predictions:

```
python scripts/export_data.py --out data                  # data/splits/*.jsonl and data/train.jsonl.gz
# train on data/train.jsonl.gz (or the generator in lp/data.py); choose checkpoints on data/splits/val.jsonl
# write preds.csv with columns split,idx,pred for every line of every file in data/splits/
python scripts/score_predictions.py --pred preds.csv --name <design>_s0 --out shared/helen/<ID>_<name>/runs \
    --n_params <parameters> --train_examples <expressions seen> --notes "<what the model is>"
python scripts/analyze.py --runs shared/helen/<ID>_<name>/runs --out shared/helen/<ID>_<name>/analysis
```

Each line of the JSON-lines files is one expression: `tokens` (CLS first, then brackets, operators
and digits 0 to 6), `answer`, `depth`, `n_ops`, and `ops`, one entry per operator with its token
position `pos`, its subexpression `value`, its `height` and `level`, and the positions of its `left`
and `right` children. `score_predictions.py` rebuilds the test sets from `lp/data.py` and checks every
row against them, so predictions for the wrong expressions stop with a message. An optional
`--node_pred` file (columns `split, idx, pos, pred`) adds per-operator accuracy.

To compare with E1 in one table, point `analyze.py` at a folder that holds both sets of run folders
(for example, symbolic links to `shared/eddy/E1_preregistered_grid/runs/*` and to these runs).

A model can also go straight into Eddy's trainer: a module that maps a batch to
`{"ans": logits [B, 7], "aux": logits [B, L, 7]}`, added to `build_model` in `lp/models.py` and to the
`--arm` choices in `lp/train.py`. `python -m lp.train --arm <name> ...` then writes run folders in the
same format.
