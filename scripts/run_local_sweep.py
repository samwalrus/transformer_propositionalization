#!/usr/bin/env python3
"""Resumable local multi-process runner for running the full SQRT sweep on a MacBook/workstation.

Spawns `N` parallel worker processes (each running `scripts/run_sweep_task.py --threads T`),
automatically skips any already-completed `task_XXXX.json` files so you can Ctrl-C and resume
at any time, and runs `scripts/aggregate_results.py` when finished.

Examples:
    # Run just the 9 real benchmarks (CV + MDL sets) in ~3-5 min:
    PYTHONPATH=. .venv/bin/python scripts/run_local_sweep.py --mode fast --groups classic_cv real_mdl_set

    # Run the entire fast suite (3 seeds + 5-fold CV on all 9 real datasets, ~15 min):
    PYTHONPATH=. .venv/bin/python scripts/run_local_sweep.py --mode fast --workers 4 --threads 2

    # Run the full paper suite (5 seeds + 10-fold CV on all 9 real datasets, ~35-45 min):
    PYTHONPATH=. .venv/bin/python scripts/run_local_sweep.py --mode full --workers 4 --threads 2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from scripts.run_sweep_task import build_task_manifest


def _run_one(
    task_id: int,
    mode: str,
    output_dir: Path,
    classic_dir: Path,
    threads: int,
) -> Tuple[int, int, float, str]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    cmd = [
        sys.executable,
        "scripts/run_sweep_task.py",
        "--mode",
        mode,
        "--task-id",
        str(task_id),
        "--output-dir",
        str(output_dir),
        "--classic-dir",
        str(classic_dir),
        "--threads",
        str(threads),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    err = proc.stderr.strip()[-400:] if proc.returncode != 0 else ""
    return task_id, proc.returncode, dt, err


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str, default="fast", choices=("fast", "full"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--classic-dir", type=Path, default=Path("data/classic"))
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads per worker.")
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Optional subset of task groups (e.g. classic_cv real_mdl_set).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if task JSON already exists.")
    args = parser.parse_args()

    out_dir = args.output_dir or Path(f"results/sweep_{args.mode}")
    out_md = args.out_md or Path(f"results/paper_tables_{args.mode}.md")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_task_manifest(mode=args.mode)
    if args.groups:
        allowed = set(args.groups)
        selected = [t for t in manifest if t["group"] in allowed]
    else:
        selected = manifest

    pending: List[Dict] = []
    skipped = 0
    for t in selected:
        out_file = out_dir / f"task_{t['task_id']:04d}.json"
        if out_file.exists() and not args.overwrite:
            skipped += 1
        else:
            pending.append(t)

    print(
        f"Local sweep ({args.mode}): {len(selected)} selected tasks | "
        f"{skipped} already done | {len(pending)} to run | "
        f"workers={args.workers}, threads={args.threads}",
        flush=True,
    )

    t_start = time.perf_counter()
    failures: List[Tuple[int, str]] = []
    done = 0

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    _run_one,
                    t["task_id"],
                    args.mode,
                    out_dir,
                    args.classic_dir,
                    args.threads,
                ): t
                for t in pending
            }
            for fut in as_completed(futs):
                t = futs[fut]
                tid, rc, dt, err = fut.result()
                done += 1
                elapsed_all = time.perf_counter() - t_start
                eta = (elapsed_all / done) * (len(pending) - done)
                label = t.get("dataset") or t.get("variant") or t.get("regime") or f"k={t.get('k_true', '')}"
                status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                print(
                    f"  [{done:>3}/{len(pending)}] task {tid:04d} ({t['group']} {label}) "
                    f"-> {status} in {dt:5.1f}s | elapsed {elapsed_all/60:4.1f}m | ETA {eta/60:4.1f}m",
                    flush=True,
                )
                if rc != 0:
                    failures.append((tid, err))
                    print(f"    STDERR: {err}", flush=True)

    print(
        f"\nFinished {done} tasks in {(time.perf_counter() - t_start)/60:.1f} min "
        f"({len(failures)} failures).",
        flush=True,
    )
    if failures:
        print("Failed task IDs:", [f[0] for f in failures])

    # Always aggregate whatever is completed into Markdown tables
    agg_cmd = [
        sys.executable,
        "scripts/aggregate_results.py",
        "--sweep-dir",
        str(out_dir),
        "--out-md",
        str(out_md),
    ]
    subprocess.run(agg_cmd, check=False)


if __name__ == "__main__":
    main()
