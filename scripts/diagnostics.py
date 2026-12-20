"""Exploratory diagnostics for one finished run (not part of the preregistration).

  python scripts/diagnostics.py --run runs/overnight/anchor_rel_given_s0

Two questions the answer accuracies cannot settle:

1. Is the learned program right? For two-stage runs, the compiler's two maps are read at
   every operator and compared with the true parse: the argmax of each map against the
   operator's left and right child, and the attention mass each map puts on its child.
   The heads may learn either order, so both assignments are kept; the analysis fixes one
   per run on Test A. Written to <run>/diag_program.csv.gz, one row per operator.

2. Does the executor need more or fewer steps? The program is compiled once at the run's
   chosen budget, then the executor runs round(m * (depth + 2)) steps for each m in
   --mults; LOOP runs the whole model at each m. Written to <run>/diag_sweep.csv, one row
   per split, m and depth.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
from lp.models import LoopModel, StdModel, TwoStage, build_model  # noqa: E402


def load_run(run: Path):
    cfg = json.load(open(run / "config.json"))
    args = argparse.Namespace(**cfg)
    for k, v in (("struct", "none"), ("coord", "given"), ("rand_pos", 0), ("fmt", "infix")):
        if not hasattr(args, k):
            setattr(args, k, v)
    model = build_model(args.arm, args.p, args.D, args.H, args.family, args.program, args.exec_codes,
                        args.Hp, args.std_layers, args.loop_mult, args.struct, args.coord, args.fmt)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.eval()
    return args, model


def chosen_mult(run: Path) -> int:
    """The budget the analysis chose: best validation accuracy at depth 5, ties to the smaller."""
    rows = list(csv.DictReader(gzip.open(run / "per_item.csv.gz", "rt")))
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["split"] == "val" and r["depth"] == "5":
            acc[int(r["mult"])][0] += r["answer"] == r["pred"]
            acc[int(r["mult"])][1] += 1
    if not acc:
        return 1
    best = max(c / n for c, n in acc.values())
    return min(m for m, (c, n) in acc.items() if c / n >= best - 1e-12)


@torch.no_grad()
def program_rows(model: TwoStage, exs, args, mult: int, gen_seed: int = 0):
    gen = torch.Generator().manual_seed(gen_seed)
    rows = []
    for s, chunk in train.chunks_by_size(exs, 128):
        b = train.add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        _, _, A = model.compile(b, train.steps_for(b) * mult)
        if isinstance(A, list):  # per-step programs: the maps of the last step
            A = A[-1]
        am = A.argmax(-1)  # [B, Hp, L]
        for i, ex in enumerate(chunk):
            for (o, v, h, lv, lp, rp) in ex.nodes:
                a0, a1 = int(am[i, 0, o]), int(am[i, 1, o])
                rows.append((s + i, ex.depth, ex.n_ops, h, lv,
                             int(a0 == lp), int(a1 == rp), int(a0 == rp), int(a1 == lp),
                             round(float(A[i, 0, o, lp]), 4), round(float(A[i, 1, o, rp]), 4),
                             round(float(A[i, 0, o, rp]), 4), round(float(A[i, 1, o, lp]), 4)))
            root = ex.root_pos
            rows.append((s + i, ex.depth, ex.n_ops, -1, -1,
                         int(int(am[i, 0, 0]) == root), int(int(am[i, 1, 0]) == root), -1, -1,
                         round(float(A[i, 0, 0, root]), 4), round(float(A[i, 1, 0, root]), 4), -1, -1))
    return rows


@torch.no_grad()
def sweep_rows(model, exs, args, base_mult: int, ms, gen_seed: int = 0):
    out = []
    for m in ms:
        gen = torch.Generator().manual_seed(gen_seed)
        cor, tot = defaultdict(int), defaultdict(int)
        for s, chunk in train.chunks_by_size(exs, 128):
            b = train.add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
            T = train.steps_for(b)
            steps = torch.clamp(torch.round(m * T.float()).long(), min=1)
            if isinstance(model, TwoStage):
                maps_fn, codes_fn, _ = model.compile(b, T * base_mult)
                v = model.executor(b["tok_exec"], steps, maps_fn,
                                   codes_fn if model.exec_codes == "compiler" else None)
                ans, _ = model.readout(v)
            elif isinstance(model, LoopModel):
                ans = model(b, steps)["ans"]
            else:
                ans = model(b, steps)["ans"]
            pred = ans.argmax(-1)
            for i, ex in enumerate(chunk):
                tot[ex.depth] += 1
                cor[ex.depth] += int(int(pred[i]) == ex.answer)
        for d in sorted(tot):
            out.append((m, d, cor[d], tot[d]))
    return out


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", required=True)
    a.add_argument("--mults", default="0.75,1,1.5,2,3,4")
    a.add_argument("--sweep_splits", default="D_deeper_longer,E_far")
    a.add_argument("--program_splits", default="A_in_range,C_deeper,D_deeper_longer,E_far,shape_left_chain,shape_right_chain,shape_complete")
    a.add_argument("--threads", type=int, default=1)
    args_cli = a.parse_args(argv)
    torch.set_num_threads(args_cli.threads)
    run = Path(args_cli.run)
    args, model = load_run(run)
    base = chosen_mult(run)
    specs = {s.name: s for s in D.default_splits(args.scale)}
    cache = {}

    def split(name):
        if name not in cache:
            cache[name] = D.build_split(specs[name], args.p, args.fmt, args.data_seed)
        return cache[name]

    if isinstance(model, TwoStage):
        with gzip.open(run / "diag_program.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "mult", "idx", "depth", "n_ops", "height", "level", "h0_left", "h1_right", "h0_right",
                        "h1_left", "m0_left", "m1_right", "m0_right", "m1_left"])
            for name in args_cli.program_splits.split(","):
                if name in specs:
                    for r in program_rows(model, split(name), args, base):
                        w.writerow([name, base, *r])
    if not isinstance(model, StdModel):
        ms = [float(x) for x in args_cli.mults.split(",")]
        with open(run / "diag_sweep.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "base_mult", "m", "depth", "correct", "n"])
            for name in args_cli.sweep_splits.split(","):
                if name in specs:
                    for r in sweep_rows(model, split(name), args, base, ms):
                        w.writerow([name, base, *r])
    print(json.dumps({"run": str(run), "base_mult": base}))


if __name__ == "__main__":
    main()
