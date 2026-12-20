"""After the exploratory grid: analysis, rule checks and far-depth evaluation, in one go.

  python scripts/after_explore.py --runs runs/explore_night --out results/explore_night [--wait_pid 1757]

Waits for the grid process to end (when --wait_pid is given), then runs
scripts/analyze_explore.py on every finished run, scripts/read_rule.py on every
structure-only run with the circuit executor (as trained, and under the shallow prior), and
scripts/eval_far.py at depths 16, 24 and 32 on those runs, under threshold programs with
and without the shallow prior (and with the mask for runs trained without a prior).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def run(cmd, log):
    log.write(f"[{time.strftime('%H:%M:%S')}] {' '.join(cmd)}\n")
    log.flush()
    subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                   env=dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1"))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--wait_pid", type=int, default=0)
    a.add_argument("--log", default=None)
    o = a.parse_args()
    runs = Path(o.runs)
    log = open(o.log or (runs.parent / f"{runs.name}_after.log"), "a")
    while o.wait_pid and alive(o.wait_pid):
        time.sleep(30)
    py = sys.executable
    run([py, "scripts/analyze_explore.py", "--runs", str(runs), "--out", o.out], log)
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "model.pt").exists()):
        cfg = json.load(open(d / "config.json"))
        if cfg.get("arm") != "sop" or cfg.get("executor") != "circuit":
            continue
        run([py, "scripts/read_rule.py", "--run", str(d)], log)
        run([py, "scripts/read_rule.py", "--run", str(d), "--shape", "shallow"], log)
        trained_prior = cfg.get("sop_mask", "none") != "none" or cfg.get("sop_shape", "none") != "none"
        variants = ["thr=-:-:thresh"] if trained_prior else \
            ["thr=-:-:thresh", "shallow_thr=-:shallow:thresh", "mask_thr=deeper:-:thresh"]
        run([py, "scripts/eval_far.py", "--run", str(d), *[x for v in variants for x in ("--variant", v)]], log)
    log.write(f"[{time.strftime('%H:%M:%S')}] all done\n")
    log.close()


if __name__ == "__main__":
    main()
