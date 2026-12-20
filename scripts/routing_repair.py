"""Exploratory (not preregistered): give a two-stage run's own executor the true parse and see
whether its far-out answers recover.

  python scripts/routing_repair.py --run runs/overnight/anchor_abs_s0

At every operator the two maps are replaced by one-hot maps on the true left and right child,
in the head order the run itself uses on Test A ("operators repaired"). A second variant also
points the answer head (the CLS head that lands on the root most often on Test A) at the root
("operators and answer repaired"). The executor then runs at the run's chosen budget and at 4T,
with the run's own weights. If far-out answers recover, the learned routing, not the learned
executor, was what failed.

The test only means something for runs whose in-range program follows the canonical parse:
the summary line gives the share of Test A operators whose maps hit both true children
(canonical_ops_A) and how often the answer head lands on the root (answer_on_root_A).

Written to <run>/diag_repair.csv, one row per example, variant and budget.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
from lp.models import TwoStage  # noqa: E402
import diagnostics as DG  # noqa: E402

OPS = (D.ADD, D.SUB, D.MUL)
VARIANTS = ("learned", "operators repaired", "operators and answer repaired")


def subset(exs, n):
    step = max(1, len(exs) // n)
    return exs[::step][:n]


@torch.no_grad()
def head_roles(model, exs, args, base):
    """Head order at operators and the answer head, as the run uses them on in-range data."""
    straight = crossed = nops = ncls = 0
    cls_hits = torch.zeros(2)
    gen = torch.Generator().manual_seed(0)
    for s, chunk in train.chunks_by_size(exs, 128):
        b = train.add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        _, _, A = model.compile(b, train.steps_for(b) * base)
        am = A.argmax(-1)
        for i, ex in enumerate(chunk):
            for (o, _v, _h, _lv, lp, rp) in ex.nodes:
                straight += int(am[i, 0, o] == lp and am[i, 1, o] == rp)
                crossed += int(am[i, 0, o] == rp and am[i, 1, o] == lp)
                nops += 1
            cls_hits += torch.tensor([float(am[i, 0, 0] == ex.root_pos), float(am[i, 1, 0] == ex.root_pos)])
            ncls += 1
    order = (0, 1) if straight >= crossed else (1, 0)
    hroot = int(cls_hits.argmax())
    return order, hroot, max(straight, crossed) / max(nops, 1), float(cls_hits[hroot]) / max(ncls, 1)


@torch.no_grad()
def repair_rows(model, exs, args, base, order, hroot, mults):
    rows = []
    gen = torch.Generator().manual_seed(0)
    for s, chunk in train.chunks_by_size(exs, 128):
        b = train.add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        T = train.steps_for(b)
        _, codes_fn, A = model.compile(b, T * base)
        At = model.oracle_maps(b)
        opm = (b["tok_exec"].unsqueeze(-1) == torch.tensor(OPS)).any(-1)
        rep = A.clone()
        rep[:, order[0]][opm] = At[:, 0][opm]
        rep[:, order[1]][opm] = At[:, 1][opm]
        rep2 = rep.clone()
        rep2[:, hroot, 0] = At[:, 0, 0]
        for variant, M in zip(VARIANTS, (A, rep, rep2)):
            for m in mults:
                steps = torch.clamp(torch.round(m * T.float()).long(), min=1)
                v = model.executor(b["tok_exec"], steps, (lambda t, M=M: M),
                                   codes_fn if model.exec_codes == "compiler" else None)
                pred = model.readout(v)[0].argmax(-1)
                for i, ex in enumerate(chunk):
                    rows.append((s + i, ex.depth, variant, m, int(int(pred[i]) == ex.answer)))
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", required=True)
    a.add_argument("--splits", default="A_in_range,E_far")
    a.add_argument("--n", type=int, default=0, help="examples per split, spread evenly; 0 = the whole split")
    a.add_argument("--n_roles", type=int, default=192, help="Test A examples used to read the head roles")
    a.add_argument("--far_mult", type=float, default=4.0)
    a.add_argument("--threads", type=int, default=1)
    cli = a.parse_args(argv)
    torch.set_num_threads(cli.threads)
    run = Path(cli.run)
    args, model = DG.load_run(run)
    if not isinstance(model, TwoStage) or model.arm == "oracle":
        print(json.dumps({"run": str(run), "skipped": "not a learned two-stage run"}))
        return
    base = DG.chosen_mult(run)
    specs = {s.name: s for s in D.default_splits(args.scale)}
    exs_a = D.build_split(specs["A_in_range"], args.p, args.fmt, args.data_seed)
    order, hroot, canon, on_root = head_roles(model, subset(exs_a, cli.n_roles), args, base)
    mults = sorted({base, cli.far_mult})
    with open(run / "diag_repair.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "idx", "depth", "variant", "m", "correct"])
        for name in cli.splits.split(","):
            exs = exs_a if name == "A_in_range" else D.build_split(specs[name], args.p, args.fmt, args.data_seed)
            for r in repair_rows(model, exs if cli.n <= 0 else subset(exs, cli.n), args, base, order, hroot, mults):
                w.writerow([name, *r])
    print(json.dumps({"run": str(run), "base_mult": base, "straight_order": order == (0, 1), "answer_head": hroot,
                      "canonical_ops_A": round(canon, 4), "answer_on_root_A": round(on_root, 4)}))


if __name__ == "__main__":
    main()
