"""Experiment 4, step 2: rerun the AVR chain under equal conditions.

The AVR papers each claim that a new optimizer beats the ones before it. Here the
optimizers they used (PSO, ABC, DE, BBO, cuckoo search, SCA) and two strong general
optimizers (CMA-ES, LSHADEcnEpSin) get the same problem, the same budget (5000
evaluations), library-default settings and 10 seeds, in two settings:

  A  the papers' setting: ideal PID (Kp + Ki/s + Kd s), derivative on the error,
     unit step, minimise ITSE, gains in [0, 2], no robustness limit. ITSE is computed
     exactly (two Lyapunov equations), not by simulation.
  B  PIDBench rules: filtered PID (Tf = Td/10), derivative on measurement, IAE on the
     PIDBench AVR scenario, Ms <= 2.0 and noise gain <= AMIGO-PID's (the fixed Ms2.0
     track used on tiers T2 and T3).

The algorithms the later papers proposed (kidney-inspired, tree-seed, gravitational
search) are not in mealpy; their PUBLISHED controllers are compared with the
distribution of results instead.

Run next to pidbench_full.py:  python rep_avr_step2.py      (about 10-20 minutes)
Writes rep_avr_step2.csv and prints the summary tables.
"""
import os
import sys
import csv
import numpy as np
from scipy import linalg, signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as pb                                     # noqa: E402

OPTS = ["PSO", "ABC", "DE", "BBO", "Cuckoo", "SCA", "CMA", "LSHADEcnEpSin"]
SEEDS = range(10)
SEEDS_B = range(5)
BUDGET = 5000

# published controllers, as tabulated in Mojumder & Roy 2024 (arXiv 2409.00538, Table 4)
PUBLISHED = [
    ("PSO", "Gaing 2004", 1.7774, 0.3827, 0.3184),
    ("ABC", "Gozde & Taplamacioglu 2011", 1.6524, 0.4083, 0.3654),
    ("DE", "Chiha et al. 2012", 1.9499, 0.4430, 0.3427),
    ("BBO", "Guvenc et al. 2016", 1.2464, 0.5893, 0.4562),
    ("GSA", "Duman et al. 2016", 1.4379, 1.2208, 0.7363),
    ("CS", "Bingul & Karahan 2018", 0.6198, 0.4165, 0.2127),
    ("SCA", "Hekimoglu 2019", 0.9826, 0.8337, 0.4982),
    ("IKA", "Ekinci & Hekimoglu 2019", 1.0426, 1.0093, 0.5999),
    ("TSA", "Kose 2020", 1.1281, 0.9567, 0.5671),
]

# AVR: amplifier 10/(0.1s+1), exciter 1/(0.4s+1), generator 1/(s+1), sensor 1/(0.01s+1)
NG = np.array([10.0])
DG = np.polymul(np.polymul([0.1, 1.0], [0.4, 1.0]), [1.0, 1.0])
DH = np.array([0.01, 1.0])
DGH = np.polymul(DG, DH)


def itse_exact(Kp, Ki, Kd):
    """ITSE of the unit-step error e = r - Vt, ideal PID on the error.
    E(s) = (DG DH - 0.01 Cn NG) / (s DG DH + Cn NG), Cn = Kd s^2 + Kp s + Ki.
    ITSE = int t e^2 dt = b' Q2 b with A'Q1 + Q1 A = -c'c and A'Q2 + Q2 A = -Q1."""
    Cn = np.array([Kd, Kp, Ki])
    den = np.polyadd(np.polymul([1.0, 0.0], DGH), np.polymul(Cn, NG))
    num = np.polysub(DGH, 0.01 * np.polymul(Cn, NG))
    if not np.all(np.isfinite(den)) or np.any(np.roots(den).real >= -1e-9):
        return np.inf
    A, B, C, _ = signal.tf2ss(num, den)
    Q1 = linalg.solve_continuous_lyapunov(A.T, -C.T @ C)
    Q2 = linalg.solve_continuous_lyapunov(A.T, -Q1)
    v = float((B.T @ Q2 @ B)[0, 0])
    return v if np.isfinite(v) and v > 0 else np.inf


def cost_A(X):
    """X: 3 x n array of linear gains."""
    out = np.array([itse_exact(*X[:, j]) for j in range(X.shape[1])])
    return np.where(np.isfinite(out), out, 1e3)


def run_A(name, seed):
    bounds = [(0.0, 2.0)] * 3
    if name == "DE":
        from scipy.optimize import differential_evolution
        popsize = 15
        maxiter = max(1, BUDGET // (popsize * 3) - 1)
        res = differential_evolution(lambda x: cost_A(x if x.ndim == 2 else x[:, None]),
                                     bounds, popsize=popsize, maxiter=maxiter, tol=0,
                                     polish=False, vectorized=True, updating="deferred",
                                     **{pb._DE_SEED_KW: seed})
        return res.x
    obj = pb.Objective(cost_A, bounds, BUDGET)
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    if name in pb.MEALPY:
        pb.opt_mealpy(name, obj, rng, {"pop_size": 100})
    elif name == "PSO":
        pb.opt_pso(obj, rng, n=100)
    else:
        pb.OPTIMIZERS[name](obj, rng)
    return obj.best_x()


def ms_of(pl, Kp, Ki, Kd, N=None):
    s = 1j * pl["w"]
    D = Kd * s if N is None else Kd * s / ((Kd / Kp / N) * s + 1.0)
    return float(np.max(np.abs(1.0 / (1.0 + (Kp + Ki / s + D) * pl["Gjw"]))))


def summary(vals, best):
    v = np.array(vals)
    return np.median(v), v.min(), v.max(), np.mean(v <= best * 1.01)


def main():
    spec = [s for s in pb.tier3() if s["id"] == "T3/AVR"][0]
    pl = pb.build(spec)
    rows = []

    # ---------------- A: papers' setting
    print("A. Papers' setting: ideal PID, ITSE, gains in [0, 2], "
          f"{BUDGET} evaluations, {len(SEEDS)} seeds", flush=True)
    resA = {}
    for name in OPTS:
        for seed in SEEDS:
            g = run_A(name, seed)
            f = itse_exact(*g)
            resA.setdefault(name, []).append((f, g))
            rows.append(dict(setting="A", optimizer=name, seed=seed, Kp=g[0], Ki=g[1], Kd=g[2],
                             ITSE=f, Ms_ideal=ms_of(pl, *g), Ms_N10=ms_of(pl, *g, N=10)))
        print(f"  {name} done", flush=True)
    bestA = min(f for v in resA.values() for f, _ in v)
    print(f"\n  best ITSE found by any optimizer: {bestA:.5f}")
    print(f"  {'optimizer':<15}{'median':>9}{'best':>9}{'worst':>9}{'within 1%':>11}"
          f"{'Ms ideal':>10}{'Ms N=10':>9}")
    for name in sorted(OPTS, key=lambda n: np.median([f for f, _ in resA[n]])):
        med, lo, hi, rel = summary([f for f, _ in resA[name]], bestA)
        g = min(resA[name], key=lambda t: t[0])[1]
        print(f"  {name:<15}{med:9.5f}{lo:9.5f}{hi:9.5f}{rel:11.0%}"
              f"{ms_of(pl, *g):10.2f}{ms_of(pl, *g, N=10):9.2f}")
    print("\n  published controllers (their gains, same exact ITSE):")
    print(f"  {'method':<6}{'source':<30}{'ITSE':>9}{'x best':>8}{'Ms ideal':>10}{'Ms N=10':>9}")
    for name, src, Kp, Ki, Kd in PUBLISHED:
        f = itse_exact(Kp, Ki, Kd)
        print(f"  {name:<6}{src:<30}{f:9.5f}{f / bestA:8.2f}{ms_of(pl, Kp, Ki, Kd):10.2f}"
              f"{ms_of(pl, Kp, Ki, Kd, N=10):9.2f}")
        rows.append(dict(setting="published", optimizer=name, seed=src, Kp=Kp, Ki=Ki, Kd=Kd,
                         ITSE=f, Ms_ideal=ms_of(pl, Kp, Ki, Kd),
                         Ms_N10=ms_of(pl, Kp, Ki, Kd, N=10)))

    # ---------------- B: PIDBench rules
    kp, ki, kd = pb.amigo_pid(pl)
    noise_max = float(pb.noise_gain(kp, kd))
    print(f"\nB. PIDBench rules: filtered PID, IAE, Ms <= 2.0, noise gain <= {noise_max:.2f} "
          f"(AMIGO-PID), {BUDGET} evaluations, {len(SEEDS_B)} seeds", flush=True)
    resB = {}
    for name in OPTS:
        for seed in SEEDS_B:
            opt = name if name in ("DE", "CMA") else name + "_p100"
            Kp, Ki, Kd, _ = pb.run_opt(opt, pl, "PID", 2.0, seed, BUDGET, noise_max)
            iae, ms, ng, tail = pb.evaluate(pl, Kp, Ki, Kd)
            ok = ms <= 2.0 * 1.001 and ng <= noise_max * 1.001 and pb.nyquist_stable(pl, Kp, Ki, Kd)[0]
            resB.setdefault(name, []).append(iae if ok else np.inf)
            rows.append(dict(setting="B", optimizer=name, seed=seed, Kp=Kp, Ki=Ki, Kd=Kd,
                             IAE=iae, Ms_N10=ms, noise=ng, feasible=ok))
        print(f"  {name} done", flush=True)
    bestB = min(min(v) for v in resB.values())
    print(f"\n  best IAE found by any optimizer: {bestB:.4f}")
    print(f"  {'optimizer':<15}{'median':>9}{'best':>9}{'worst':>9}{'within 1%':>11}")
    for name in sorted(OPTS, key=lambda n: np.median(resB[n])):
        med, lo, hi, rel = summary(resB[name], bestB)
        print(f"  {name:<15}{med:9.4f}{lo:9.4f}{hi:9.4f}{rel:11.0%}")
    for r in pb.STD_RULES:
        Kp, Ki, Kd = pb.RULES[r][1](pl)
        iae, ms, ng, _ = pb.evaluate(pl, Kp, Ki, Kd)
        print(f"  rule {r:<10} IAE {iae:.4f} ({iae / bestB:.2f}x best)  Ms {ms:.2f}  noise {ng:.2f}")

    keys = sorted({k for r in rows for k in r})
    with open("rep_avr_step2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
