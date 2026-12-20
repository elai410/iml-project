"""Train one arm and evaluate it on every split.

Example (one CPU core, a 10 minute budget):
  python -m lp.train --arm anchor --family softmax --program static --minutes 10 --out runs/anchor_s0

Outputs in --out:
  config.json      every setting of the run
  log.csv          training curve (step, seconds, loss, training accuracy, validation by depth)
  per_item.csv.gz  one row per test expression: split, index, template group, depth, N, answer, prediction
  per_node.csv.gz  one row per operator of every test expression: split, index, height, level, correct
  summary.json     accuracy per split and depth, recomputable from per_item.csv.gz
  diagnostics.json routing diagnostics (value dependence, transplant), where the arm has them
  model.pt         weights of the selected checkpoint
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from . import data as D
from .models import build_model, n_params, TwoStage, LoopModel, StdModel


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--arm", required=True, choices=["std", "loop", "vis", "anchor", "blind", "oracle", "sop"])
    a.add_argument("--sop_attn", default="geometric", choices=["geometric", "softmax"],
                   help="SOP arm: nearest-match (geometric) or softmax structure-only pointer heads")
    a.add_argument("--comp_steps", type=int, default=0, help="> 0: compiler runs min(T, comp_steps) steps")
    a.add_argument("--init_from", default="",
                   help="start from this model.pt (same architecture); exploratory fine-tuning")
    a.add_argument("--sop_st", action="store_true",
                   help="SOP arm (nearest match): discrete programs, trained straight-through")
    a.add_argument("--sop_st_after", type=int, default=0,
                   help="SOP arm: soft programs until this step, then discrete (straight-through) programs")
    a.add_argument("--sop_st_mode", default="threshold", choices=["threshold", "argmax"],
                   help="SOP discrete programs: nearest key with p >= 1/2, or the largest soft weight")
    a.add_argument("--sop_mask", default="none", choices=["none", "deeper"],
                   help="SOP arm: deeper = operator rows never match a key at a shallower nesting level")
    a.add_argument("--sop_shape", default="none", choices=["none", "shallow", "root", "unimodal"],
                   help="SOP arm: shape prior on the depth-difference axis of the table (only lowers entries)")
    a.add_argument("--executor", default="mlp", choices=["mlp", "circuit"],
                   help="two-stage executor: the MLP executor, or a probabilistic circuit (value distributions, learned op tables)")
    a.add_argument("--sop_l1", type=float, default=0.0,
                   help="SOP arm: weight of an Occam penalty, the mean match probability over the whole table")
    a.add_argument("--sop_init", type=float, default=0.0,
                   help="SOP arm: starting value of every table entry (< 0: unreached relations stay non-matches)")
    a.add_argument("--sop_rows", default="all", choices=["all", "ops"],
                   help="SOP arm: every row may receive values (all), or only operators and CLS (ops)")
    a.add_argument("--ptr_family", default=None, choices=[None, "softmax", "geometric"],
                   help="two-stage pointer heads: softmax with a distance penalty, or nearest match (default: --family)")
    a.add_argument("--qtype", action="store_true", help="LOOP: structural bias also indexed by the query's token type")
    a.add_argument("--content", default="full", choices=["full", "none"],
                   help="LOOP attention: content plus bias (full) or the structural bias alone (none)")
    a.add_argument("--excl_w", type=float, default=0.0,
                   help="weight of the one-parent penalty on two-stage programs (exploratory)")
    a.add_argument("--dev", action="store_true",
                   help="also evaluate exploratory dev splits (depth 8 and 12, their own seed), used to compare pilots")
    a.add_argument("--family", default="softmax", choices=["softmax", "geometric"])
    a.add_argument("--program", default="static", choices=["static", "per_step"])
    a.add_argument("--exec_codes", default="none", choices=["none", "compiler"])
    a.add_argument("--struct", default="none", choices=["none", "abs", "rel"],
                   help="nesting structure in compiler/LOOP attention: none, absolute state, or depth-relative bias")
    a.add_argument("--coord", default="given", choices=["given", "learned"],
                   help="nesting coordinate: bracket count, or a learned counter over token types")
    a.add_argument("--rand_pos", type=int, default=0,
                   help="if > 0, train with random increasing positions drawn from [0, rand_pos) (Ruoss et al., 2023)")
    a.add_argument("--anchor_mode", default="fresh", choices=["fresh", "shared"])
    a.add_argument("--p", type=int, default=7)
    a.add_argument("--fmt", default="infix", choices=["infix", "postfix"])
    a.add_argument("--D", type=int, default=64)
    a.add_argument("--H", type=int, default=4)
    a.add_argument("--Hp", type=int, default=2)
    a.add_argument("--std_layers", type=int, default=12)
    a.add_argument("--loop_mult", type=int, default=2, help="LOOP runs loop_mult * T steps")
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--warmup", type=int, default=200)
    a.add_argument("--G", type=int, default=8, help="templates per batch")
    a.add_argument("--K", type=int, default=8, help="operand sets per template")
    a.add_argument("--aux_w", type=float, default=1.0, help="weight of the subexpression loss (0 = final answer only)")
    a.add_argument("--jitter", type=int, default=3, help="0..jitter random extra steps in training")
    a.add_argument("--train_depths", default="1,2,3,4")
    a.add_argument("--train_nmax", type=int, default=10)
    a.add_argument("--train_pool", type=int, default=0,
                   help="exploratory: train on a fixed pool of this many templates (x K operand sets each), 0 = fresh samples")
    a.add_argument("--curriculum", action="store_true", help="add a depth once training accuracy there passes 95%%")
    a.add_argument("--curriculum_patience", type=int, default=0,
                   help="if > 0, also add the next depth after this many steps at a stage, so no run stalls")
    a.add_argument("--max_steps", type=int, default=200000)
    a.add_argument("--minutes", type=float, default=0.0, help="wall-clock budget; 0 = no budget")
    a.add_argument("--eval_every", type=int, default=500)
    a.add_argument("--select", default="val5", choices=["val5", "final"], help="checkpoint rule")
    a.add_argument("--scale", type=float, default=1.0, help="size of the evaluation splits (1 = November sizes)")
    a.add_argument("--splits", default="all", help="comma list of split names, or all")
    a.add_argument("--step_mults", default="1,2,4", help="evaluate with T times these")
    a.add_argument("--data_seed", type=int, default=1234)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--out", required=True)
    a.add_argument("--diag_n", type=int, default=400, help="expressions per split for routing diagnostics")
    return a.parse_args(argv)


def add_positions(b, args, gen):
    """Random increasing positions (Ruoss et al., 2023), in training and evaluation alike."""
    if args.rand_pos:
        B_, L_ = b["tok_exec"].shape
        M = max(args.rand_pos, L_)
        b["pos"] = torch.rand(B_, M, generator=gen).topk(L_, dim=-1).indices.sort(-1).values
    return b


def steps_for(batch, extra=None):
    T = batch["depth"] + 2
    return T if extra is None else T + extra


def one_parent_penalty(maps, batch):
    """Exploratory tree prior: in the true parse every operator and operand except the root is
    claimed by exactly one (operator, head) pair, and nothing else is claimed. Penalize the
    squared gap between the mass operator rows send to each position and that count."""
    from .models import token_types
    A = maps if not isinstance(maps, list) else maps[-1]                  # [B, Hp, L, L]
    ops = (batch["aux_target"] >= 0).float()                               # rows that are operators
    claims = (A * ops[:, None, :, None]).sum(dim=(1, 2))                   # [B, L]
    types = token_types(batch["tok_exec"])
    L = types.shape[1]
    root = batch["ptr_left"][:, 0]
    not_root = torch.arange(L)[None, :] != root[:, None]
    target = (((types == 4) | (types == 5)) & not_root).float()
    m = batch["pad_mask"].float()
    return (((claims - target) ** 2) * m).sum() / m.sum()


def loss_fn(out, batch, aux_w, excl_w=0.0):
    l_ans = F.cross_entropy(out["ans"], batch["answer"])
    loss, l_aux = l_ans, 0.0
    if aux_w > 0:
        p = out["aux"].shape[-1]
        la = F.cross_entropy(out["aux"].reshape(-1, p), batch["aux_target"].reshape(-1), ignore_index=-100)
        loss, l_aux = loss + aux_w * la, la.item()
    if excl_w > 0 and out.get("maps") is not None:
        loss = loss + excl_w * one_parent_penalty(out["maps"], batch)
    return loss, l_ans.item(), l_aux


def chunks_by_size(examples, batch_size, budget=128 * 64 * 64):
    """Consecutive chunks of at most batch_size expressions whose size times the square of
    their longest length stays under budget, so that long test expressions do not run out
    of memory. Yields (start index, chunk)."""
    start, chunk, longest = 0, [], 0
    for i, ex in enumerate(examples):
        L = len(ex.tokens) + 1
        m = max(longest, L)
        if chunk and (len(chunk) >= batch_size or (len(chunk) + 1) * m * m > budget):
            yield start, chunk
            start, chunk, m = i, [], L
        chunk.append(ex)
        longest = m
    if chunk:
        yield start, chunk


@torch.no_grad()
def evaluate_split(model, examples, args, mult=1, batch_size=128, gen_seed=0, comp_override=None):
    """Per-expression and per-node results. comp_override: "anchor" feeds the compiler a
    random-digit copy of the input (the transplant test for VIS)."""
    model.eval()
    gen = torch.Generator().manual_seed(gen_seed)
    items, nodes = [], []
    for s, chunk in chunks_by_size(examples, batch_size):
        b = add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        steps = steps_for(b) * mult
        kw = {}
        if comp_override == "anchor":
            kw["comp_tokens"] = b["tok_anchor"]
        out = model(b, steps, **kw)
        pred = out["ans"].argmax(-1)
        aux_pred = out["aux"].argmax(-1)
        for i, ex in enumerate(chunk):
            items.append((s + i, ex.group, ex.depth, ex.n_ops, ex.answer, int(pred[i])))
        m = b["aux_target"] >= 0
        bi, pos = m.nonzero(as_tuple=True)
        corr = (aux_pred[bi, pos] == b["aux_target"][bi, pos]).tolist()
        for k in range(len(bi)):
            nodes.append((s + int(bi[k]), int(b["node_height"][bi[k], pos[k]]),
                          int(b["node_level"][bi[k], pos[k]]), int(corr[k])))
    model.train()
    return items, nodes


def accuracy_by_depth(items):
    tot, cor = defaultdict(int), defaultdict(int)
    for (_, _, d, _, y, yhat) in items:
        tot[d] += 1
        cor[d] += int(y == yhat)
    return {d: cor[d] / tot[d] for d in sorted(tot)}, sum(cor.values()) / max(1, sum(tot.values()))


@torch.no_grad()
def routing_diagnostics(model, examples, args, gen_seed=0):
    """Value dependence of routing (mean total-variation distance between attention rows
    computed on the expression and on a copy with resampled operands, at operator and CLS
    rows) and, for VIS, accuracy when the compiler reads random digits (transplant)."""
    model.eval()
    gen = torch.Generator().manual_seed(gen_seed)
    out = {}
    exs = examples[: args.diag_n]
    if not exs:
        return out
    tv_sum, tv_n = 0.0, 0
    for s in range(0, len(exs), 64):
        chunk = exs[s:s + 64]
        b = add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        steps = steps_for(b)
        digit = b["tok_exec"] >= D.DIGIT0
        resampled = torch.where(digit, D.DIGIT0 + torch.randint(0, args.p, digit.shape, generator=gen), b["tok_exec"])
        rows = (b["aux_target"] >= 0)
        rows[:, 0] = True
        if isinstance(model, TwoStage) and model.arm != "oracle":
            if model.arm == "vis":
                A1 = model.compile(b, steps)[2]
                A2 = model.compile(b, steps, comp_tokens=resampled)[2]
            elif model.arm == "anchor":  # sensitivity to the anchor digits themselves
                A1 = model.compile(b, steps)[2]
                other = torch.where(digit, D.DIGIT0 + torch.randint(0, args.p, digit.shape, generator=gen), b["tok_exec"])
                A2 = model.compile(b, steps, comp_tokens=other)[2]
            else:
                A1 = A2 = model.compile(b, steps)[2]
            A1 = A1 if isinstance(A1, list) else [A1]
            A2 = A2 if isinstance(A2, list) else [A2]
        elif isinstance(model, (LoopModel, StdModel)):
            A1 = model(b, steps, return_attn=True)["attn"]
            A2 = model(b, steps, return_attn=True, tokens=resampled)["attn"]
        else:
            return out
        for M1, M2 in zip(A1, A2):
            tv = 0.5 * (M1 - M2).abs().sum(-1).mean(1)       # [B, L], mean over heads
            tv_sum += float(tv[rows].sum())
            tv_n += int(rows.sum())
    key = "anchor_sensitivity" if (isinstance(model, TwoStage) and model.arm == "anchor") else "value_dependence"
    out[key] = tv_sum / max(1, tv_n)
    if isinstance(model, TwoStage) and model.arm == "vis":
        items, _ = evaluate_split(model, exs, args, comp_override="anchor", gen_seed=gen_seed + 1)
        out["transplant_acc"] = accuracy_by_depth(items)[1]
        items, _ = evaluate_split(model, exs, args, gen_seed=gen_seed + 1)
        out["same_subset_acc"] = accuracy_by_depth(items)[1]
    model.train()
    return out


def validate(model, sets, args, step, t0, loss, l_ans, l_aux, recent, log_rows, best, best_state):
    """Log a validation point and keep the checkpoint with the best accuracy at depth 5
    (ties broken by depth 4). No test depth is ever used to choose."""
    items, _ = evaluate_split(model, sets["val"], args)
    vd, _ = accuracy_by_depth(items)
    row = {"step": step, "sec": round(time.time() - t0, 1), "loss": round(loss.item(), 4),
           "loss_ans": round(l_ans, 4), "loss_aux": round(l_aux, 4),
           **{f"train_d{d}": round(sum(v) / len(v), 3) for d, v in sorted(recent.items()) if v},
           **{f"val_d{d}": round(a, 3) for d, a in vd.items()}}
    log_rows.append(row)
    print(json.dumps(row), flush=True)
    score = vd.get(5, 0.0) + 1e-3 * vd.get(4, 0.0)
    if args.select == "val5" and score > best:
        best = score
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    return best, best_state


def dev_splits(scale: float = 1.0):
    """Exploratory dev splits for comparing pilots without looking at the test sets. Built
    from their own seed (data_seed + 7919), so they share no draw with any test split.
    Always 100 templates x 4 operand sets (400 expressions), whatever --scale is."""
    return [D.SplitSpec("dev_d8", (8,), 8, 24, "noabs", templates_per_depth=100),
            D.SplitSpec("dev_d12", (12,), 12, 48, "noabs", templates_per_depth=100)]


def build_eval_sets(args):
    specs = D.default_splits(args.scale)
    if args.splits != "all":
        keep = set(args.splits.split(","))
        specs = [s for s in specs if s.name in keep or s.name == "val"]
    sets = {s.name: D.build_split(s, args.p, args.fmt, args.data_seed) for s in specs}
    if getattr(args, "dev", False):
        for s in dev_splits(args.scale):
            sets[s.name] = D.build_split(s, args.p, args.fmt, args.data_seed + 7919)
    exclude = set()
    for name in ("val", "A_in_range"):
        if name in sets:
            exclude |= D.heldout_templates(sets[name])
    return sets, frozenset(exclude)


def model_from_args(args):
    g = lambda k, d: getattr(args, k, d)
    model = build_model(args.arm, args.p, args.D, args.H, args.family, args.program, args.exec_codes,
                       args.Hp, args.std_layers, args.loop_mult, args.struct, args.coord, args.fmt,
                       g("sop_attn", "geometric"), g("comp_steps", 0), g("qtype", False),
                       g("content", "full") != "none", g("ptr_family", None), g("sop_rows", "all"),
                       g("sop_st", False) or bool(g("sop_st_after", 0)), g("sop_init", 0.0),
                       g("sop_st_mode", "threshold"), g("sop_mask", "none"), g("executor", "mlp"))
    if g("sop_shape", "none") != "none":
        model.pointers.sbias.shape = args.sop_shape
    return model


def final_eval(model, sets, args, out_dir, summary, mults, tag=""):
    """Evaluate every split at T times each multiple; write per_item/per_node CSVs (with tag
    before the extension) and fill summary["splits"]."""
    with gzip.open(os.path.join(out_dir, f"per_item{tag}.csv.gz"), "wt", newline="") as fi, \
            gzip.open(os.path.join(out_dir, f"per_node{tag}.csv.gz"), "wt", newline="") as fn:
        wi, wn = csv.writer(fi), csv.writer(fn)
        wi.writerow(["split", "mult", "idx", "group", "depth", "n_ops", "answer", "pred"])
        wn.writerow(["split", "mult", "idx", "height", "level", "correct"])
        for name, exs in sets.items():
            for mult in mults:
                items, nodes = evaluate_split(model, exs, args, mult=mult)
                by_d, overall = accuracy_by_depth(items)
                node_acc = sum(n[3] for n in nodes) / max(1, len(nodes))
                summary["splits"][f"{name}@{mult}T"] = {"acc": round(overall, 4), "node_acc": round(node_acc, 4),
                                                         "by_depth": {str(k): round(v, 4) for k, v in by_d.items()}}
                for r in items:
                    wi.writerow([name, mult, *r])
                for r in nodes:
                    wn.writerow([name, mult, *r])
    return summary


class PoolSampler:
    """A fixed pool of training expressions, drawn once from the usual sampler (n_templates
    templates with K operand sets each); batches resample whole templates from the pool,
    keeping to the curriculum's depth limit. Exploratory: how much data a program needs."""

    def __init__(self, base, n_templates: int, K: int, seed: int):
        self.groups = [base.batch(1, K) for _ in range(n_templates)]
        self.depths = base.depths
        self.rng = random.Random(seed)

    def batch(self, G: int, K: int, max_depth: int | None = None):
        pool = [g for g in self.groups if max_depth is None or g[0].depth <= max_depth] or self.groups
        out = []
        for _ in range(G):
            out += self.rng.choice(pool)
        return out


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    sets, exclude = build_eval_sets(args)
    sampler = D.TrainSampler(args.p, args.fmt, tuple(int(x) for x in args.train_depths.split(",")),
                             args.train_nmax, "uniform", exclude, seed=args.seed + 1)
    if getattr(args, "train_pool", 0):
        sampler = PoolSampler(sampler, args.train_pool, args.K, seed=args.seed + 3)
    model = model_from_args(args)
    if getattr(args, "init_from", ""):
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=True))
    if getattr(args, "sop_st_after", 0):
        model.pointers.st = False  # soft programs first; switched on at step sop_st_after
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    gen = torch.Generator().manual_seed(args.seed + 2)
    cfg = vars(args) | {"n_params": n_params(model), "eval_sizes": {k: len(v) for k, v in sets.items()}}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)

    max_depth = 1 if args.curriculum else None
    stage_start, stages = 0, []
    recent = defaultdict(list)
    log_rows, best, best_state = [], -1.0, None
    t0 = time.time()
    step = 0
    while step < args.max_steps:
        if args.minutes and time.time() - t0 > 60 * args.minutes:
            break
        exs = sampler.batch(args.G, args.K, max_depth)
        b = add_positions(D.collate(exs, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        extra = torch.randint(0, args.jitter + 1, (len(exs),), generator=gen) if args.jitter else None
        out = model(b, steps_for(b, extra))
        loss, l_ans, l_aux = loss_fn(out, b, args.aux_w, args.excl_w)
        if getattr(args, "sop_l1", 0.0) > 0 and hasattr(model, "pointers") and hasattr(model.pointers, "sbias"):
            loss = loss + args.sop_l1 * torch.sigmoid(model.pointers.sbias.table).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if getattr(args, "sop_st_after", 0) and step == args.sop_st_after:
            model.pointers.st = True
            best = -1.0  # checkpoints are chosen among discrete programs only
            print(json.dumps({"step": step, "switch": "discrete programs"}), flush=True)
        corr = (out["ans"].argmax(-1) == b["answer"])
        for d in b["depth"].unique().tolist():
            sel = b["depth"] == d
            recent[d] = (recent[d] + corr[sel].float().tolist())[-512:]
        if args.curriculum and max_depth is not None and max_depth < max(sampler.depths):
            top = max_depth
            passed = len(recent[top]) >= 256 and sum(recent[top]) / len(recent[top]) > 0.95
            timed_out = args.curriculum_patience and step - stage_start >= args.curriculum_patience
            if passed or timed_out:
                max_depth = top + 1
                stages.append({"step": step, "depth": max_depth, "reason": "passed" if passed else "patience"})
                stage_start = step
        if step % args.eval_every == 0:
            best, best_state = validate(model, sets, args, step, t0, loss, l_ans, l_aux, recent,
                                        log_rows, best, best_state)
    train_sec = time.time() - t0
    if step % args.eval_every != 0:  # the last stretch of training is a candidate too
        best, best_state = validate(model, sets, args, step, t0, loss, l_ans, l_aux, recent,
                                    log_rows, best, best_state)
    if args.select == "val5" and best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "log.csv"), "w", newline="") as f:
        keys = sorted({k for r in log_rows for k in r}, key=lambda k: (k not in ("step", "sec"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_rows)

    summary = {"steps": step, "train_seconds": round(train_sec, 1), "steps_per_sec": round(step / max(train_sec, 1e-9), 2),
               "n_params": n_params(model), "selected_val_score": best, "curriculum": stages, "splits": {}}
    mults = [int(m) for m in args.step_mults.split(",")]
    final_eval(model, sets, args, args.out, summary, mults)
    diags = {}
    for name in ("A_in_range", "B_longer", "D_deeper_longer"):
        if name in sets:
            diags[name] = routing_diagnostics(model, sets[name], args)
    json.dump(diags, open(os.path.join(args.out, "diagnostics.json"), "w"), indent=1)
    summary["diagnostics"] = diags
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps({"done": args.out, "steps": step, "steps_per_sec": summary["steps_per_sec"]}), flush=True)
    return summary


if __name__ == "__main__":
    main()
