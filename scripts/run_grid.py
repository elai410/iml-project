"""Run a grid of training runs, several at a time, and pack the results.

  python scripts/run_grid.py --grid configs/overnight.json --out runs/overnight --jobs 4

The grid file is a JSON list of {"name": ..., "args": [...]} entries, in priority order. An entry
may also give "cmd" (the program and its own options, default ["-m", "lp.train"]) and "done"
(the file that marks it finished, default summary.json).
Each run writes to <out>/<name>/. A run whose marker file exists is skipped, so the
command can be started again after an interruption and only unfinished runs are redone.
A failed run is recorded and the grid goes on. status.json records every run's state;
results.tar.gz packs every finished run (all files) when the grid ends.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def pack(out: Path) -> Path:
    target = out / "results.tar.gz"
    tmp = out / "results.tar.gz.tmp"
    with tarfile.open(tmp, "w:gz") as tar:
        for d in sorted(p for p in out.iterdir() if p.is_dir() and (p / "summary.json").exists()):
            tar.add(d, arcname=d.name)
        for extra in ("status.json", "grid.json"):
            if (out / extra).exists():
                tar.add(out / extra, arcname=extra)
    tmp.replace(target)
    return target


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--grid", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    a.add_argument("--python", default=sys.executable)
    a.add_argument("--dry_run", action="store_true")
    a.add_argument("--pack_only", action="store_true")
    args = a.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.pack_only:
        print(pack(out))
        return
    grid = json.load(open(args.grid))
    shutil.copy(args.grid, out / "grid.json")
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    status = {}
    if (out / "status.json").exists():
        status = json.load(open(out / "status.json"))
    queue = []
    for run in grid:
        d = out / run["name"]
        if (d / run.get("done", "summary.json")).exists():
            status[run["name"]] = {"state": "done", "note": "found finished"}
            continue
        queue.append(run)
    print(f"{len(grid)} runs in grid, {len(grid) - len(queue)} already finished, {len(queue)} to run, "
          f"{args.jobs} at a time", flush=True)
    if args.dry_run:
        for run in queue:
            print(" ".join([args.python, *run.get("cmd", ["-m", "lp.train"]), *run["args"], "--out", str(out / run["name"])]))
        return

    running = {}
    t_start = time.time()

    def save():
        json.dump(status, open(out / "status.json", "w"), indent=1)

    while queue or running:
        while queue and len(running) < args.jobs:
            run = queue.pop(0)
            d = out / run["name"]
            if d.exists() and not (d / "summary.json").exists():
                shutil.rmtree(d)  # an unfinished earlier attempt (a trained run keeps its model for the evaluations)
            d.mkdir(parents=True, exist_ok=True)
            cmd = [args.python, *run.get("cmd", ["-m", "lp.train"]), *run["args"], "--out", str(d), "--threads", "1"]
            log = open(d / "train.log", "a")
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
            running[run["name"]] = (proc, log, time.time())
            status[run["name"]] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            save()
            print(f"[{time.strftime('%H:%M:%S')}] start {run['name']}", flush=True)
        time.sleep(5)
        for name, (proc, log, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            minutes = round((time.time() - t0) / 60, 1)
            entry = next(r for r in grid if r["name"] == name)
            ok = rc == 0 and (out / name / entry.get("done", "summary.json")).exists()
            status[name] = {"state": "done" if ok else "failed", "exit": rc, "minutes": minutes,
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            save()
            del running[name]
            left = len(queue) + len(running)
            print(f"[{time.strftime('%H:%M:%S')}] {'done' if ok else 'FAILED'} {name} in {minutes} min; {left} left",
                  flush=True)
    target = pack(out)
    done = sum(1 for v in status.values() if v["state"] == "done")
    print(f"grid finished in {round((time.time() - t_start) / 3600, 2)} h: {done} done, "
          f"{sum(1 for v in status.values() if v['state'] == 'failed')} failed; packed {target}", flush=True)


if __name__ == "__main__":
    main()
