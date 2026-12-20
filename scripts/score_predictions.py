"""Turn predictions from any model into a run folder that scripts/analyze.py reads.

  python scripts/score_predictions.py --pred preds.csv --name stt_s0 --out runs/partner \\
      --n_params 152000 --notes "STT, 2 layers, d=64, 16k updates of 64"

--pred       CSV with columns split, idx, pred (the predicted answer, 0 to 6). Optional
             column mult, when the model was run with several compute budgets (1 if absent).
             idx is the row of the expression in data/splits/<split>.jsonl.
--node_pred  optional CSV with columns split, idx, pos, pred (and mult): a value predicted
             for the operator at token position pos (positions as in the jsonl files).
--log        optional CSV of the training curve; columns like step, train_d4, val_d5.
The test sets are rebuilt from lp/data.py with the grid's seed and scale, and every row is
checked against them, so a mismatch stops with a message instead of a wrong table.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lp import data as D  # noqa: E402


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--pred", required=True)
    a.add_argument("--name", required=True, help="run name: <arm>_s<seed>, e.g. stt_s0")
    a.add_argument("--out", required=True, help="folder of runs (one sub-folder per run)")
    a.add_argument("--node_pred", default=None)
    a.add_argument("--log", default=None)
    a.add_argument("--n_params", type=int, default=0)
    a.add_argument("--train_examples", type=int, default=0, help="training expressions seen")
    a.add_argument("--notes", default="")
    a.add_argument("--scale", type=float, default=0.25)
    a.add_argument("--p", type=int, default=7)
    a.add_argument("--fmt", default="infix")
    a.add_argument("--data_seed", type=int, default=1234)
    args = a.parse_args(argv)

    sets = {s.name: D.build_split(s, args.p, args.fmt, args.data_seed) for s in D.default_splits(args.scale)}
    preds = defaultdict(dict)  # (split, mult) -> idx -> pred
    for r in csv.DictReader(open(args.pred)):
        split, idx, m = r["split"], int(r["idx"]), int(r.get("mult") or 1)
        if split not in sets:
            raise SystemExit(f"unknown split {split!r}; expected one of {sorted(sets)}")
        if not 0 <= idx < len(sets[split]):
            raise SystemExit(f"{split} idx {idx} out of range (the split has {len(sets[split])} expressions)")
        preds[(split, m)][idx] = int(r["pred"])
    for (split, m), d in preds.items():
        if len(d) != len(sets[split]):
            raise SystemExit(f"{split} (mult {m}): {len(d)} predictions for {len(sets[split])} expressions")

    node_preds = defaultdict(dict)
    if args.node_pred:
        for r in csv.DictReader(open(args.node_pred)):
            node_preds[(r["split"], int(r.get("mult") or 1))][(int(r["idx"]), int(r["pos"]))] = int(r["pred"])

    run = Path(args.out) / args.name
    run.mkdir(parents=True, exist_ok=True)
    summary = {"steps": 0, "train_seconds": 0.0, "steps_per_sec": 0.0, "n_params": args.n_params,
               "selected_val_score": None, "curriculum": [], "splits": {}, "external": True}
    with gzip.open(run / "per_item.csv.gz", "wt", newline="") as fi, gzip.open(run / "per_node.csv.gz", "wt", newline="") as fn:
        wi, wn = csv.writer(fi), csv.writer(fn)
        wi.writerow(["split", "mult", "idx", "group", "depth", "n_ops", "answer", "pred"])
        wn.writerow(["split", "mult", "idx", "height", "level", "correct"])
        for (split, m), d in sorted(preds.items()):
            exs = sets[split]
            cor, tot = defaultdict(int), defaultdict(int)
            n_cor = n_tot = 0
            for i, ex in enumerate(exs):
                y = d[i]
                wi.writerow([split, m, i, ex.group, ex.depth, ex.n_ops, ex.answer, y])
                tot[ex.depth] += 1
                cor[ex.depth] += int(y == ex.answer)
                for (o, v, h, lv, lp, rp) in ex.nodes:
                    if (i, o) in node_preds[(split, m)]:
                        c = int(node_preds[(split, m)][(i, o)] == v)
                        wn.writerow([split, m, i, h, lv, c])
                        n_cor += c
                        n_tot += 1
            summary["splits"][f"{split}@{m}T"] = {
                "acc": round(sum(cor.values()) / sum(tot.values()), 4),
                "node_acc": round(n_cor / n_tot, 4) if n_tot else None,
                "by_depth": {str(k): round(cor[k] / tot[k], 4) for k in sorted(tot)}}
    if args.log:
        shutil.copy(args.log, run / "log.csv")
    else:
        (run / "log.csv").write_text("step\n")
    json.dump(summary, open(run / "summary.json", "w"), indent=1)
    json.dump({"external": True, "name": args.name, "n_params": args.n_params, "train_examples": args.train_examples,
               "notes": args.notes, "scale": args.scale, "p": args.p, "fmt": args.fmt, "data_seed": args.data_seed,
               "seed": int(args.name.rsplit("_s", 1)[1]) if "_s" in args.name else None},
              open(run / "config.json", "w"), indent=1)
    (run / "diagnostics.json").write_text("{}")
    print(json.dumps({k: v["acc"] for k, v in summary["splits"].items()}, indent=1))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
