#!/usr/bin/env python3
"""Optimizer overhead for the revision: wall-clock time each optimizer spends on its
own operations, measured on a trivial 3-D objective with the same budgets and
settings as the benchmark (so the plant simulation costs nothing).

    python overhead.py --res pidbench_results --seeds 5

Runs serially (one process) so that the timings are not disturbed by other work.
Writes overhead.csv: opt, budget, seed, overhead_s. A few minutes in total.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as P


def run(name, budget, seed, bmax):
    bounds = [(-2.5, 2.5)] * 3
    t0 = time.perf_counter()
    if name == "DE":
        popsize = 15
        differential_evolution(lambda x: np.sum((x - 0.3) ** 2, axis=0), bounds, popsize=popsize,
                               maxiter=max(1, budget // (popsize * 3) - 1), tol=0, polish=False,
                               vectorized=True, updating="deferred", **{P._DE_SEED_KW: seed})
        return time.perf_counter() - t0
    params = None
    if budget == bmax and name in P.POP_SENSITIVE:          # headline: library defaults
        params = {"n": 100} if name in ("GWO", "PSO", "GA") else {"pop_size": 100}
    obj = P.Objective(lambda X: np.sum((X - 0.3) ** 2, axis=0), bounds, budget)
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    if name in P.MEALPY:
        P.opt_mealpy(name, obj, rng, params)
    else:
        P.OPTIMIZERS[name](obj, rng, **(params or {}))
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="pidbench_results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", default="100,500,5000")
    ap.add_argument("--optimizers", default="all")
    a = ap.parse_args()
    budgets = [int(b) for b in a.budgets.split(",")]
    names = list(P.OPT_NAMES) if a.optimizers == "all" else a.optimizers.split(",")
    if not P.mealpy_available():
        names = [n for n in names if n not in P.MEALPY]
    names = [n for n in names if n != "BO"]          # BO's own cost is reported separately
    out = Path(a.res) / "overhead.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["opt", "budget", "seed", "overhead_s"])
        for n in names:
            for b in budgets:
                for s in range(a.seeds):
                    try:
                        t = run(n, b, s, max(budgets))
                    except Exception as e:                # report, do not stop
                        print(f"  {n} {b}: {e}")
                        continue
                    w.writerow([n, b, s, f"{t:.5f}"])
            f.flush()
            print(f"  {n} done", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
