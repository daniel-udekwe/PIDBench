"""Validity check: PIDBench T1 against Garpinger's published IAE-optimal controllers.

Garpinger (2015), 'Optimal PI and PID parameters for a batch of benchmark process
models representative for the process industry', Lund TFRT-7645, tabulates
unfiltered PI and PID controllers that minimise IAE for a unit load step at the
process input, subject to Ms <= M and Mt <= M (M = 1.2, 1.4, 1.6, 1.8), for the 134
batch models. This script

  1. scores his controllers with the PIDBench simulator (does our IAE match his?);
  2. reruns differential evolution with HIS constraints (Ms, Mt; no noise limit) on
     every model, for PI (does our optimizer find his optimum?).

Input: garpinger_tables.csv (the report's PI tables 1-36, parsed), or the report's
text made with  pdftotext -layout 7792239.pdf garpinger.txt
Run next to pidbench_full.py:  python garp_check.py garpinger_tables.csv   (~10 min)
"""
import os
import re
import warnings
import sys
import csv
import numpy as np
from numba import njit
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as pb                                     # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
lag = pb.lag
pm = pb.poly_mul

# number of columns per row: (family, PI/PID) -> parameter columns before tau
NPAR = {"P6": 2, "P7": 3}


def parse(path):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    head = re.compile(r"Table\s+(\d+)\s+(P\d)\s*\(s\).*Unfiltered\s+(PID|PI),\s*Ms\s*,?\s*=?\s*Mt\s*=\s*([\d.]+)")
    num = re.compile(r"^\s*-?[\d.]+(\s+-?[\d.]+)+\s*$")
    out, cur = [], None
    for ln in lines:
        m = head.search(ln)
        if m:
            cur = dict(table=int(m.group(1)), fam=m.group(2), ctrl=m.group(3), M=float(m.group(4)))
            continue
        if cur and num.match(ln):
            v = [float(x) for x in ln.split()]
            npar = NPAR.get(cur["fam"], 1)
            want = npar + (8 if cur["ctrl"] == "PID" else 6)
            if len(v) != want:
                continue
            par = v[:npar]
            rest = v[npar + 1:]          # skip tau
            if cur["ctrl"] == "PI":
                K, Ti, kp, ki, iae = rest
                Td, kd = 0.0, 0.0
            else:
                K, Ti, Td, kp, ki, kd, iae = rest
            # use the gains as tabulated (rounded once); fall back on K, Ti, Td for typos
            if abs(kp - K) > 0.05 * K:
                kp = K
            if abs(ki - K / Ti) > 0.06 * ki:
                ki = K / Ti
            if cur["ctrl"] == "PID" and abs(kd - K * Td) > 0.06 * kd:
                kd = K * Td
            if iae < 0.01:
                continue     # IAE printed with too few digits to compare (e.g. 0.0001)
            out.append(dict(cur, par=tuple(par), kp=kp, ki=ki, kd=kd, IAE=iae))
    return out


def load(path):
    """The report text (pdftotext -layout) or the table CSV this script writes."""
    if not path.endswith(".csv"):
        recs = parse(path)
        with open("garpinger_tables.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["table", "fam", "ctrl", "M", "par", "kp", "ki", "kd", "IAE"])
            for r in recs:
                w.writerow([r["table"], r["fam"], r["ctrl"], r["M"], " ".join(f"{v:g}" for v in r["par"]),
                            r["kp"], r["ki"], r["kd"], r["IAE"]])
        return recs
    out = []
    for r in csv.DictReader(open(path)):
        out.append(dict(table=int(r["table"]), fam=r["fam"], ctrl=r["ctrl"], M=float(r["M"]),
                        par=tuple(float(v) for v in r["par"].split()),
                        kp=float(r["kp"]), ki=float(r["ki"]), kd=float(r["kd"]),
                        IAE=float(r["IAE"])))
    return out


def plant(fam, par):
    """Garpinger's definitions (Fig. 2): unit static gain throughout."""
    if fam == "P1":
        return [1.0], lag(par[0]), 1.0
    if fam == "P2":
        return [1.0], pm(lag(par[0]), lag(par[0])), 1.0
    if fam == "P3":
        return [1.0], pm(lag(1), lag(par[0]), lag(par[0])), 0.0
    if fam == "P4":
        return [1.0], pm(*[lag(1)] * int(par[0])), 0.0
    if fam == "P5":
        a = par[0]
        return [1.0], pm(lag(1), lag(a), lag(a * a), lag(a ** 3)), 0.0
    if fam == "P6":
        T1, L1 = par
        return [1.0], pm([1.0, 0.0], lag(T1)), L1
    if fam == "P7":
        T, T1, L1 = par
        return [1.0], pm(lag(T), lag(T1)), L1
    if fam == "P8":
        a = par[0]
        return [-a, 1.0], pm(lag(1), lag(1), lag(1)), 0.0
    if fam == "P9":
        T = par[0]
        return [1.0], pm(lag(1), [T * T, 1.4 * T, 1.0]), 0.0
    raise ValueError(fam)


def build(fam, par):
    numr, den, L = plant(fam, par)
    spec = pb._spec("G", fam, ",".join(f"{p:g}" for p in par), numr, den, L)
    pl = pb.build(spec)
    # long horizon: IAE to (near) infinity, as in the report
    return pl


@njit(cache=True)
def _sim_ideal(Ad, Bd, Cm, Cy, d, h, n, kp, ki, kd):
    """Load step at the input, ideal (unfiltered) PID on the measurement, IAE."""
    ns = Ad.shape[0]
    x = np.zeros(ns)
    xn = np.zeros(ns)
    buf = np.zeros(max(d, 1))
    idx = 0
    ym = 0.0
    ym_prev = 0.0
    integ = 0.0
    iae = 0.0
    for k in range(n):
        e = -ym
        u = kp * e + integ - kd * (ym - ym_prev) / h
        integ += ki * h * e
        v = u + 1.0
        if d > 0:
            ud = buf[idx]
            buf[idx] = v
            idx = (idx + 1) % d
        else:
            ud = v
        for i in range(ns):
            acc = Bd[i] * ud
            for j in range(ns):
                acc += Ad[i, j] * x[j]
            xn[i] = acc
        for i in range(ns):
            x[i] = xn[i]
        y = 0.0
        for i in range(ns):
            y += Cy[i] * x[i]
        ym_prev = ym
        ym = 0.0
        for i in range(ns):
            ym += Cm[i] * x[i]
        iae += abs(y) * h
    return iae


def iae_of(pl, kp, ki, kd, n_mult=4):
    """IAE with the horizon extended n_mult times (the report integrates to infinity)."""
    n = pl["n"] * n_mult
    return _sim_ideal(pl["Ad"], pl["Bd"], pl["Cm"], pl["Cy"], pl["d"], pl["h"], n, kp, ki, kd)


def peaks(pl, kp, ki, kd):
    s = 1j * pl["w"]
    L = (kp + ki / s + kd * s) * pl["Gjw"]
    return float(np.max(np.abs(1 / (1 + L)))), float(np.max(np.abs(L / (1 + L))))


def best_pi(pl, M, seed=0, budget=5000):
    """DE on log10(kp, ki), Ms <= M and Mt <= M, IAE as in iae_of."""
    s = 1j * pl["w"]
    G = pl["Gjw"]
    box = pb.search_bounds(pl, "PI")

    def cost(x):
        kp, ki = 10.0 ** x[0], 10.0 ** x[1]
        L = (kp + ki / s) * G
        ms = np.max(np.abs(1 / (1 + L)))
        mt = np.max(np.abs(L / (1 + L)))
        pen = max(ms - M, 0.0) + max(mt - M, 0.0)
        if pen > 0:
            return 1e6 * (1 + pen)
        v = iae_of(pl, kp, ki, 0.0)
        return v if np.isfinite(v) else 1e9
    popsize = 15
    res = differential_evolution(cost, box, popsize=popsize,
                                 maxiter=max(1, budget // (popsize * 2) - 1), tol=0,
                                 polish=False, **{pb._DE_SEED_KW: seed})
    return 10.0 ** res.x, res.fun


def main(path):
    recs = load(path)
    by = {}
    for r in recs:
        by.setdefault((r["ctrl"], r["M"]), []).append(r)
    print("parsed:", {k: len(v) for k, v in sorted(by.items())})
    cache = {}
    rows = []
    print("\n1. Garpinger's controllers scored by the PIDBench simulator "
          "(ratio = our IAE / his IAE)")
    for (ctrl, M), rs in sorted(by.items()):
        rat, mx = [], []
        for r in rs:
            key = (r["fam"], r["par"])
            if key not in cache:
                cache[key] = build(*key)
            pl = cache[key]
            ours = iae_of(pl, r["kp"], r["ki"], r["kd"])
            ms, mt = peaks(pl, r["kp"], r["ki"], r["kd"])
            rat.append(ours / r["IAE"])
            mx.append(max(ms, mt) / M)
            r.update(IAE_ours=ours, Ms=ms, Mt=mt)
            rows.append(r)
        rat, mx = np.array(rat), np.array(mx)
        print(f"  {ctrl:3s} M={M}: n={len(rs):3d}  ratio median {np.median(rat):.3f}  "
              f"5-95% [{np.percentile(rat, 5):.3f}, {np.percentile(rat, 95):.3f}]  "
              f"|ratio-1|>3%: {int(np.sum(np.abs(rat - 1) > 0.03))}  "
              f"max(Ms,Mt)/M median {np.median(mx):.3f}")
    print("\n  largest disagreements (PI, M=1.4):")
    worst = sorted(by[("PI", 1.4)], key=lambda r: -abs(r["IAE_ours"] / r["IAE"] - 1))[:6]
    for r in worst:
        print(f"    {r['fam']} {r['par']}: his {r['IAE']:.4g}  ours {r['IAE_ours']:.4g}  "
              f"Ms {r['Ms']:.2f} Mt {r['Mt']:.2f}")

    print("\n2. Differential evolution under his constraints, PI, 5000 evaluations "
          "(ratio = DE IAE / his controller's IAE, both in our simulator)")
    levels = [float(a) for a in os.environ.get("GARP_LEVELS", "1.2,1.4,1.6,1.8").split(",") if a]
    for M in levels:
        rat = []
        for r in by[("PI", M)]:
            pl = cache[(r["fam"], r["par"])]
            g, f = best_pi(pl, M)
            rat.append(f / r["IAE_ours"])
            r.update(DE_kp=g[0], DE_ki=g[1], DE_IAE=f)
        rat = np.array(rat)
        print(f"  M={M}: n={len(rat)}  median {np.median(rat):.3f}  "
              f"5-95% [{np.percentile(rat, 5):.3f}, {np.percentile(rat, 95):.3f}]  "
              f"DE worse by >2%: {int(np.sum(rat > 1.02))}  DE better by >2%: "
              f"{int(np.sum(rat < 0.98))}", flush=True)
        for r in sorted(by[("PI", M)], key=lambda r: -r["DE_IAE"] / r["IAE_ours"])[:4]:
            print(f"    {r['fam']} {r['par']}: his {r['IAE_ours']:.4g}  DE {r['DE_IAE']:.4g}")

    keys = sorted({k for r in rows for k in r})
    with open("garp_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "garpinger_tables.csv")
