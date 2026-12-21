"""Index every shared result set: run settings, headline accuracies, checksums.

  python scripts/index_results.py            # rewrite the generated files listed below
  python scripts/index_results.py --check    # exit 1 if a generated file is out of date

A result set is a folder shared/<person>/<ID>_<name>/ with a set.json, an EXPERIMENT.md and a
runs/ folder (one sub-folder per run). For each set this writes
  run_settings.csv   one row per run: status, arm, seed, steps, training minutes, parameters,
                     and the training command rebuilt from the run's config.json
  MANIFEST.sha256    a checksum of every other file of the set (check with sha256sum -c)
and across all sets
  shared/RESULTS_INDEX.csv   one row per run and evaluation variant: answer accuracy on each
                             split at the step budget chosen on validation depth 5 (ties to T)

These are per-run point values for finding things. Means over seeds, intervals and contrasts
come from each set's analysis folder, never from this index.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lp import train  # noqa: E402

SHARED = ROOT / "shared"
SPLITS = ["A_in_range", "B_longer", "C_deeper", "D_deeper_longer", "D_uniform", "E_far",
          "shape_left_chain", "shape_right_chain", "shape_complete", "dev_d8", "dev_d12"]
FAR = ["far_d16", "far_d24", "far_d32"]
SET_RE = re.compile(r"^[A-Z]+\d+[a-z]?_")
SKIP_KEYS = {"arm", "out"}


def sets():
    for person in sorted(p for p in SHARED.iterdir() if p.is_dir()):
        for s in sorted(person.iterdir()):
            if s.is_dir() and SET_RE.match(s.name) and (s / "runs").is_dir():
                yield person.name, s


def load_json(path: Path):
    return json.load(open(path)) if path.exists() else None


def command(cfg: dict, name: str, post: dict | None) -> str:
    """The lp.train command that reproduces the run's options with the current code."""
    if cfg.get("external"):
        return ""
    arm = cfg["arm"]
    defaults = vars(train.parse_args(["--arm", arm, "--out", "OUT"]))
    parts = ["--arm", arm]
    for k in sorted(cfg):
        if k in SKIP_KEYS or k not in defaults or cfg[k] == defaults[k]:
            continue
        if isinstance(defaults[k], bool):
            if cfg[k]:
                parts.append(f"--{k}")
            continue
        parts += [f"--{k}", str(cfg[k])]
    parts += ["--out", f"runs/{name}"]
    if post:
        pre = ["python", "scripts/train_then_eval.py"]
        for spec in post.get("post", {}).values():
            pre += ["--post", spec]
        return " ".join(pre + ["--"] + parts)
    return " ".join(["python", "-m", "lp.train"] + parts)


def val5(split: dict | None):
    return None if split is None else split.get("by_depth", {}).get("5")


def choose(summary: dict) -> int:
    """Budget multiple chosen on validation depth 5, ties to the smaller (as scripts/analyze.py)."""
    best, best_acc = None, None
    for m in (1, 2, 4):
        acc = val5(summary["splits"].get(f"val@{m}T"))
        if acc is not None and (best_acc is None or acc > best_acc):
            best, best_acc = m, acc
    return best or 1


def fmt(x):
    return "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))


def run_rows(person: str, set_dir: Path, meta: dict):
    settings, results = [], []
    for run in sorted(d for d in (set_dir / "runs").iterdir() if d.is_dir()):
        cfg = load_json(run / "config.json") or {}
        summ = load_json(run / "summary.json")
        post = load_json(run / "post_done.json")
        finished = bool(summ and summ.get("splits"))
        status = "finished" if finished else ("stopped (no result)" if cfg else "empty")
        arm = cfg.get("arm", "external" if cfg.get("external") else "")
        steps = summ.get("steps") if summ else None
        minutes = round(summ["train_seconds"] / 60, 1) if summ and summ.get("train_seconds") else None
        settings.append({
            "run": run.name, "status": status, "arm": arm, "seed": fmt(cfg.get("seed")),
            "steps": fmt(steps), "train_minutes": "" if minutes is None else f"{minutes:.1f}",
            "n_params": fmt((summ or {}).get("n_params") or cfg.get("n_params")),
            "train_examples": fmt(cfg.get("train_examples")),
            "notes": cfg.get("notes", ""),
            "command": command(cfg, run.name, post) if cfg else "",
        })
        if not finished:
            continue
        variants = [("base", summ)]
        for f in sorted(run.glob("summary_*.json")):
            tag = f.stem[len("summary_"):]
            if tag not in ("pilot",):
                variants.append((tag, load_json(f)))
        for tag, s in variants:
            if not s or not s.get("splits"):
                continue
            m = choose(s)
            row = {"person": person, "set": meta["id"], "kind": meta["kind"], "run": run.name,
                   "design": re.sub(r"_s\d+(__.*)?$", "", run.name), "arm": arm,
                   "seed": fmt(cfg.get("seed")), "variant": tag, "budget": f"{m}T",
                   "val_d5": fmt(val5(s["splits"].get(f"val@{m}T")))}
            for sp in SPLITS:
                row[sp] = fmt((s["splits"].get(f"{sp}@{m}T") or {}).get("acc"))
            far = load_json(run / f"far_{tag}.json") or {}
            for sp in FAR:
                row[sp] = fmt((far.get(sp) or {}).get("acc"))
            results.append(row)
    return settings, results


def to_csv(rows: list[dict], cols: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


def manifest(set_dir: Path, extra: dict[str, str]) -> str:
    lines = []
    files = {p.relative_to(set_dir).as_posix(): p for p in set_dir.rglob("*") if p.is_file()}
    for rel in sorted(set(files) | set(extra)):
        if rel == "MANIFEST.sha256":
            continue
        data = extra[rel].encode() if rel in extra else files[rel].read_bytes()
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    o = ap.parse_args()
    out: dict[Path, str] = {}
    index, problems = [], []
    for person, set_dir in sets():
        meta = load_json(set_dir / "set.json")
        if meta is None:
            problems.append(f"{set_dir.relative_to(ROOT)}: set.json missing")
            continue
        if not (set_dir / "EXPERIMENT.md").exists():
            problems.append(f"{set_dir.relative_to(ROOT)}: EXPERIMENT.md missing")
        settings, results = run_rows(person, set_dir, meta)
        rs = to_csv(settings, ["run", "status", "arm", "seed", "steps", "train_minutes", "n_params",
                               "train_examples", "notes", "command"])
        out[set_dir / "run_settings.csv"] = rs
        out[set_dir / "MANIFEST.sha256"] = manifest(set_dir, {"run_settings.csv": rs})
        index += results
    cols = ["person", "set", "kind", "run", "design", "arm", "seed", "variant", "budget", "val_d5", *SPLITS, *FAR]
    out[SHARED / "RESULTS_INDEX.csv"] = to_csv(index, cols)
    stale = [p for p, text in out.items() if not p.exists() or p.read_text() != text]
    if o.check:
        for p in stale:
            print("out of date:", p.relative_to(ROOT))
        for msg in problems:
            print("problem:", msg)
        sys.exit(1 if stale or problems else 0)
    for p in stale:
        p.write_text(out[p])
    for msg in problems:
        print("problem:", msg)
    print(f"{len(index)} result rows; {len(stale)} files written")


if __name__ == "__main__":
    main()
