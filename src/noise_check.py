#!/usr/bin/env python3
"""Check run for the revision: does the T1 conclusion depend on how noise
sensitivity is limited?

Runs DE (the same settings as pidbench_full.py) on every T1 rule-plant pair with
the rule's Ms and an INTEGRATED noise limit J_n <= J_n(rule) in place of the
high-frequency gain limit k_n <= k_n(rule), where

    J_n = (1/pi) int_0^{pi/h} |C(iw) S(iw)|^2 dw

is the control-signal variance per unit white measurement noise band-limited to
the Nyquist frequency of the simulated loop. Resumable; appends to noise_check.csv.

    python noise_check.py --res pidbench_results --seeds 10 --workers 23

402 pairs x 10 seeds = 4,020 DE runs at 5,000 evaluations: well under an hour on
a 24-core laptop. Then rerun reanalysis.py, which reports both scores.
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as P

STD = {"SIMC-PI": "PI", "AMIGO-PI": "PI", "AMIGO-PID": "PID"}
FIELDS = ["key", "plant", "rule", "constraint", "seed", "budget", "Kp", "Ki", "Kd", "IAE", "Ms",
          "noise_gain", "Jn", "Jn_rule", "seconds"]
_PL = {}


def jn_grid(pl, n=400):
    num, den, dl = pl["tf"]
    L, T = pl["L"], pl["T"]
    w = np.logspace(np.log10(1e-4 / (L + T)), np.log10(np.pi / pl["h"]), n)
    s = 1j * w
    return w, s, np.polyval(num, s) / np.polyval(den, s) * np.exp(-dl * s)


def jn(grid, Kp, Ki, Kd):
    w, s, G = grid
    Kp, Ki, Kd = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (Kp, Ki, Kd))
    Tf = np.where(Kd > 0, Kd / (Kp * P.N_FILTER), 1.0)
    C = Kp + Ki / s + np.where(Kd > 0, Kd * s / (Tf * s + 1.0), 0.0)
    v = np.trapezoid(np.abs(C / (1.0 + C * G)) ** 2, w, axis=1) / np.pi
    return np.where(np.isfinite(v), v, np.inf)


def _init(ids):
    specs = {s["id"]: s for s in P.all_specs(("T1",))}
    for i in ids:
        _PL[i] = P.build(specs[i])


def work(task):
    pid, rule, seed, budget = task
    pl = _PL[pid]
    track = STD[rule]
    rg = P.RULES[rule][1](pl)
    ms_r = float(P.max_sensitivity(pl, *rg)[0])
    grid = jn_grid(pl)
    jn_r = float(jn(grid, *rg)[0])
    base = P.make_cost(pl, track, ms_r, None)

    def cost(x):
        c = base(x)
        if x.ndim == 1:
            x = x[:, None]
        Kp, Ki = 10.0 ** x[0], 10.0 ** x[1]
        Kd = 10.0 ** x[2] if track == "PID" else np.zeros_like(Kp)
        j = jn(grid, Kp, Ki, Kd)
        return np.where(j > jn_r, 1e6 * (1.0 + np.minimum(j / jn_r, 1e6)) + c, c)

    t0 = time.time()
    bounds = P.search_bounds(pl, track)
    D = len(bounds)
    popsize = 15
    res = differential_evolution(cost, bounds, popsize=popsize, maxiter=max(1, budget // (popsize * D) - 1),
                                 tol=0, polish=False, vectorized=True, updating="deferred",
                                 **{P._DE_SEED_KW: seed})
    g = 10.0 ** res.x
    Kp, Ki, Kd = g[0], g[1], (g[2] if track == "PID" else 0.0)
    iae, ms, ng, _ = P.evaluate(pl, Kp, Ki, Kd)
    return dict(key=f"{pid}|{rule}|jn|{seed}|{budget}", plant=pid, rule=rule, constraint="jn", seed=seed,
                budget=budget, Kp=Kp, Ki=Ki, Kd=Kd, IAE=iae, Ms=ms, noise_gain=ng,
                Jn=float(jn(grid, Kp, Ki, Kd)[0]), Jn_rule=jn_r, seconds=round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="pidbench_results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plants", type=int, default=0, help="first N plants only (testing)")
    a = ap.parse_args()
    out = Path(a.res) / "noise_check.csv"
    ids = [s["id"] for s in P.all_specs(("T1",))]
    if a.plants:
        ids = ids[:a.plants]
    done = set()
    if out.exists():
        import pandas as pd
        done = set(pd.read_csv(out, usecols=["key"]).key)
    tasks = [(p, r, s, a.budget) for p in ids for r in STD for s in range(a.seeds)
             if f"{p}|{r}|jn|{s}|{a.budget}" not in done]
    print(f"{len(tasks)} DE runs to do -> {out}", flush=True)
    new = not out.exists()
    t0 = time.time()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ids,)) as ex:
            for i, row in enumerate(ex.map(work, tasks, chunksize=2), 1):
                w.writerow(row)
                if i % 100 == 0 or i == len(tasks):
                    f.flush()
                    print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
