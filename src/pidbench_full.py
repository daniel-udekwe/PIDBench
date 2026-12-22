"""
PIDBench full evaluation: tuning rules vs 40 optimizers, under fair constraints.

Version 0.2 adds a budget sweep, a tuned-settings study, validation on a held-out
scenario and with measurement noise, and tier T2 (hard linear plants).
Version 0.3 fixes T2: longer simulations for slow plants, a relative settling test,
and fixed robustness limits (Ms <= 1.4 / 2.0) instead of each rule's own Ms, since
rules can be unstable on T2. Only T2 is rerun; T1 and T3 results are reused.
Version 0.4 adds a Nyquist stability check of every controller (phase 4/4; no
re-optimization) and reruns every optimizer whose population size this script set
(30; GA 50) at population 100, mealpy's own default (report section H).
Version 0.5 makes library defaults (population 100) the headline setting.
Version 0.6 adds three nonlinear T3 plants: ball and beam, magnetic levitation and an
inverted pendulum on a cart (report section F2). Only their runs are new.

Run overnight:
    pip install numpy scipy matplotlib numba cma scikit-learn pandas
    pip install --no-deps mealpy opfunu      # mealpy pins an old numpy; works with current
    python pidbench_full.py                  # everything, resumable
    python pidbench_full.py --quick --optimizers core,Bat --seeds 1 --budgets 100,500 \\
        --tune-configs 3 --out test_run      # 5-10 minute test

Everything is written to ./pidbench_results/ as it runs. If the run stops (power,
sleep, Ctrl+C), run the same command again: finished work is skipped. Results from
version 0.1 in the same folder are reused (same plants, same settings, same keys).
To see results at any time, even mid-run:
    python pidbench_full.py --report

The run has four phases, each resumable:
  1/3 settings search  12 settings for each of the 18 least reliable optimizers,
                       on the 18 T1 training plants (the T1 part of the quick set)
  2/3 optimizer runs   all optimizers x {true plant, step-test} x budgets 100, 500,
                       5000 x 3 seeds, plus the tuned optimizers at 5000, plus the
                       DE ablations; on T1 (134), T2 (9) and T3 (5) plants
  3   validation       every controller found is re-scored on a held-out scenario
                       and with measurement noise (cheap; no re-optimization)
  4   stability        every controller is checked with the Nyquist criterion on the
                       true (linearized) plant (cheap; no re-optimization)
Version 0.4 adds about 95,000 population-100 runs: several hours, like the first run.
Rough estimate on top of a finished 0.1 run: 3-5 hours on 8 cores (an ETA is
printed for each phase).

WHAT IS COMPARED
  Rules (step-test information only): SIMC-PI, AMIGO-PI, AMIGO-PID.
  Optimizers (see --list): DE, CMA-ES, PSO, GA, grey wolf, Bayesian optimization,
  plus 34 from mealpy (DE variants JADE, SHADE, LSHADE, LSHADEcnEpSin, IMODE;
  introduced before 2014: ABC, ACOR, SA, HS, BBO, TLBO, Cuckoo, Bat, Firefly, FPA, CLPSO;
  introduced in 2014 or later: SOS, Jaya, WOA, HHO, MFO, SCA, ALO, MVO, SSA, MPA, SMA,
  EO, AOA, Aquila, GJO, GBO, RUN, INFO). Families: DE variant, pre-2014, 2014+.

FAIRNESS RULES (variants)
  matched       optimizer tunes on the TRUE plant with the same Ms AND the same
                noise gain (high-frequency controller gain) as the rule
  step          optimizer tunes on the FITTED step-test model only (the rules'
                information), same Ms on that model and same noise gain;
                scored on the true plant
  Ms-only, unconstrained   ablations, run for DE only by default
  All optimizers share the cost function, the search box (log10 gains, 5 decades,
  shifted randomly per plant so the rule's gains are not at the centre) and an
  exact evaluation budget. Each mealpy algorithm's epoch count is calibrated so
  its schedule ends at the budget.

PLANTS
Plant definitions.

Tier T1: the AMIGO test batch, Astrom & Hagglund, Advanced PID Control (2006),
section 7.2, families P1-P9: 134 plants, as listed by Garpinger (2015, Fig. 2).
P7 here has static gain T (Garpinger's has gain 1); scores are ratios, so they do
not depend on the plant gain.
Scenario: unit step load disturbance at the plant input.

Tier T2: hard linear plants after Astrom & Hagglund, "Benchmark systems for PID
control" (2000): fast and slow modes, conditionally stable, oscillatory (zeta = 0.1,
w0 = 1, 2, 5, 10), strong right-half-plane zero (lambda = 2, 5) and unstable
(1/(s^2-1), reference controller: pole-placement PID). Scenario: unit load step.

Tier T3: classic control benchmarks. Also, simulated nonlinear with actuator limits
and compared under fixed Ms limits (no step test is possible):
  BallBeam  ball and beam, Michigan CTMS parameters, servo lag 20 ms, +-45 deg;
            0.25 m position step; reference: pole-placement PID
  Maglev    20 g ball at a 10 mm gap, coil lag 2 ms, 0-2 A; 1 mm position step;
            reference: pole-placement PID
  Pendulum  inverted pendulum on a cart, Michigan CTMS parameters, +-20 N; 1 N s
            impulse; reference: the tutorial's PID (Kp 100, Ki 1, Kd 20; Ms 49)
  AVR     automatic voltage regulator in the standard form used in PID tuning
          papers (amplifier 10/(0.1s+1), exciter 1/(0.4s+1), generator
          1/(s+1), sensor 1/(0.01s+1) in the feedback path).
          Scenario: unit step in the voltage reference.
  DCmotor speed control of a DC motor with the parameters of the University of
          Michigan "Control Tutorials for MATLAB" model (J=0.01, b=0.1,
          K=0.01, R=1, L=0.5), plus Coulomb friction and +-24 V voltage
          saturation (nonlinear). Scenario: 1 rad/s speed step at t=0 and a
          0.02 N m load torque step at t=5 s. Anti-windup by back-calculation.

Every plant gets a step-test fit (first-order plus dead time, or an integrator
plus dead time for integrating plants) on its linear(ized) model, as seen
through the sensor. The tuning rules and the 'step' optimizer variant use only
this fitted model; every result is scored on the true plant.

OUTPUT (in --out)
  results.csv        one row per optimizer run (appended as runs finish)
  rules.csv          the rules' results per plant
  tuning.csv         settings-search runs; tuned_settings.json the chosen settings
  validation.csv     held-out and noisy scores for every controller
  stability.csv      Nyquist stability of every controller
  summary.txt        A ranking, B budget sweep, C tuned settings, D fairness rules,
                     E validation, F tier T2, G tier T3, H population 30 vs 100, checks
  ranking.png, budget.png, tuned.png, validation.png, fairness_rules.png
  config.json        settings and versions
"""

import argparse
import csv
import inspect
import json
import os
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy import signal
from scipy.optimize import differential_evolution

SCRIPT_VERSION = "pidbench-full 1.0"

# numba's on-disk cache records the module name; make the script importable under its
# file name too, so a cache written by `import pidbench_full` also works when it is run
if __name__ == "__main__":
    sys.modules.setdefault(Path(__file__).stem, sys.modules[__name__])


# ================================================================ plants ===

PLANTS_VERSION = "0.5"  # T2 fixed in 0.3; 3 T3 plants in 0.4; P6 L1=0.2 added in 0.5 (134 T1 plants)

LINEAR, MOTOR, NL = "linear", "motor", "nonlinear"


# ------------------------------------------------------------- helpers -----

def poly_mul(*ps):
    out = np.array([1.0])
    for p in ps:
        out = np.polymul(out, p)
    return out


def lag(T):
    """1 + sT as a polynomial in s (or 1 when T == 0)."""
    return np.array([float(T), 1.0]) if T > 0 else np.array([1.0])


def _spec(tier, family, label, num, den, delay=0.0, sensor_tc=0.0, setpoint=False,
          kind=LINEAR, params=None):
    return dict(id=f"{tier}/{family} {label}".rstrip(), tier=tier, family=family,
                num=np.atleast_1d(np.array(num, float)), den=np.array(den, float),
                delay=float(delay), sensor_tc=float(sensor_tc), setpoint=bool(setpoint),
                kind=kind, params=params)


# ------------------------------------------------------------- tier T1 -----

def tier1():
    P = []
    for T in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.3, 1.5, 2, 4, 6, 8, 10,
              20, 50, 100, 200, 500, 1000]:
        P.append(_spec("T1", "P1", f"T={T}", [1.0], lag(T), 1.0))
    for T in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.3, 1.5, 2, 4, 6, 8,
              10, 20, 50, 100, 200, 500]:
        P.append(_spec("T1", "P2", f"T={T}", [1.0], poly_mul(lag(T), lag(T)), 1.0))
    for T in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 2, 5, 10]:
        P.append(_spec("T1", "P3", f"T={T}", [1.0], poly_mul(lag(1), lag(T), lag(T))))
    for n in [3, 4, 5, 6, 7, 8]:
        P.append(_spec("T1", "P4", f"n={n}", [1.0], poly_mul(*[lag(1)] * n)))
    for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        P.append(_spec("T1", "P5", f"a={a}", [1.0],
                       poly_mul(lag(1), lag(a), lag(a ** 2), lag(a ** 3))))
    # Garpinger (2015, Fig. 2): P6 has L1 = 0.2 as well (10 models), P7 does not
    for L1 in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
        P.append(_spec("T1", "P6", f"L1={L1}", [1.0],
                       poly_mul([1.0, 0.0], lag(1 - L1)), L1))
    for T in [1, 2, 5, 10]:
        for L1 in [0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            P.append(_spec("T1", "P7", f"T={T},L1={L1}", [float(T)],
                           poly_mul(lag(T), lag(1 - L1)), L1))
    for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]:
        P.append(_spec("T1", "P8", f"a={a}", [-a, 1.0], poly_mul(lag(1), lag(1), lag(1))))
    for T in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        P.append(_spec("T1", "P9", f"T={T}", [1.0], poly_mul(lag(1), [T * T, 1.4 * T, 1.0])))
    return P


# ------------------------------------------------------------- tier T2 -----

def tier2():
    """Hard linear plants after Astrom & Hagglund, 'Benchmark systems for PID
    control' (2000), systems 3 (strong right-half-plane zero), 7 (fast and slow
    modes), 8 (conditionally stable), 9 (oscillatory) and 10 (unstable).
    System 6 (heat conduction, e^-sqrt(s)) is left out: it is not rational."""
    P = []
    # 7: 100/(s+10)^2 * (1/(s+1) + 0.5/(s+0.05)): fast mode gain 1, slow mode gain 10
    P.append(_spec("T2", "FastSlow", "", 100.0 * np.array([1.5, 0.55]),
                   poly_mul([1, 10], [1, 10], [1, 1], [1, 0.05])))
    # 8: conditionally stable, integrating: (s+6)^2 / (s (s+1)^2 (s+36))
    P.append(_spec("T2", "CondStable", "", poly_mul([1, 6], [1, 6]),
                   poly_mul([1, 0], [1, 1], [1, 1], [1, 36])))
    # 9: oscillatory, zeta = 0.1
    for w0 in [1, 2, 5, 10]:
        P.append(_spec("T2", "Osc", f"w0={w0}", [float(w0 * w0)],
                       poly_mul([1, 1], [1, 0.2 * w0, w0 * w0])))
    # 3: strong right-half-plane zero (the test batch stops at 1.1)
    for lam in [2, 5]:
        P.append(_spec("T2", "RHPzero", f"lambda={lam}", [-float(lam), 1.0],
                       poly_mul(lag(1), lag(1), lag(1))))
    # 10: unstable (inverted pendulum). No step test is possible, so the reference
    # controller is a pole-placement PID putting all closed-loop poles at s = -1:
    # s^3 + Kd s^2 + (Kp - 1) s + Ki = (s + 1)^3  ->  Kp = 4, Ki = 1, Kd = 3
    sp = _spec("T2", "Unstable", "", [1.0], [1.0, 0.0, -1.0])
    sp["pp"] = (4.0, 1.0, 3.0)
    P.append(sp)
    return P


# ------------------------------------------------------------- tier T3 -----

MOTOR_PARAMS = dict(R=1.0, Lm=0.5, Kt=0.01, Ke=0.01, J=0.01, b=0.1, Tc=0.01,
                    Vmax=24.0, w_ref=1.0, T_load=0.02, t_load=5.0, horizon=10.0, h=0.005)


def tier3():
    avr = _spec("T3", "AVR", "", [10.0], poly_mul(lag(0.1), lag(0.4), lag(1.0)),
                sensor_tc=0.01, setpoint=True)
    m = MOTOR_PARAMS
    den = np.polyadd(poly_mul([m["J"], m["b"]], [m["Lm"], m["R"]]), [m["Kt"] * m["Ke"]])
    motor = _spec("T3", "DCmotor", "", [m["Kt"]], den, setpoint=True, kind=MOTOR,
                  params=dict(m))
    nls = [_spec("T3", d["name"], "", d["num"], d["den"], setpoint=d["r"] != 0, kind=NL,
                 params=d) for d in nl_specs()]
    return [avr, motor] + nls


def all_specs(tiers=("T1", "T2", "T3")):
    out = []
    if "T1" in tiers:
        out += tier1()
    if "T2" in tiers:
        out += tier2()
    if "T3" in tiers:
        out += tier3()
    return out


QUICK_IDS = {"T1/P1 T=0.1", "T1/P1 T=1", "T1/P1 T=10", "T1/P1 T=1000", "T1/P2 T=0.1",
             "T1/P2 T=10", "T1/P3 T=0.01", "T1/P3 T=2", "T1/P4 n=3", "T1/P4 n=8",
             "T1/P5 a=0.2", "T1/P5 a=0.8", "T1/P6 L1=0.1", "T1/P6 L1=0.7",
             "T1/P7 T=5,L1=0.3", "T1/P8 a=0.5", "T1/P8 a=1.1", "T1/P9 T=0.5",
             "T2/CondStable", "T2/Osc w0=2", "T2/Unstable", "T3/AVR", "T3/DCmotor",
             "T3/BallBeam", "T3/Maglev", "T3/Pendulum"}
# plants used to tune optimizer settings (the T1 part of the quick set)
TRAIN_IDS = {i for i in QUICK_IDS if i.startswith("T1/")}


# ------------------------------------------------------------ step test ----

def fit_step(num, den, delay, integrating):
    """Simulated step test -> (K, L, T) for FOTD, or (Kv, L, 0) for integrating plants.

    L: where the tangent at the steepest point crosses zero; T: 63% point minus L.
    """
    sys = signal.lti(num, den)
    poles = np.roots(den)
    stable = poles[np.abs(poles) > 1e-12]
    tscale = np.sum(1.0 / np.abs(stable)) + 1.0
    t = np.linspace(0, 15 * tscale, 30000)
    _, y = signal.step(sys, T=t)
    if integrating:
        Kv = (y[-1] - y[-2]) / (t[-1] - t[-2])
        return Kv, t[-1] - y[-1] / Kv + delay, 0.0
    K = y[-1]
    slope = np.gradient(y, t)
    i = int(np.argmax(slope))
    L = t[i] - y[i] / slope[i] + delay
    t63 = t[np.argmax(y >= 0.63 * K)] + delay
    return K, L, max(t63 - L, 1e-3 * L)


# --------------------------------------------------------------- build -----

def _freq_grid(L, T):
    w = np.logspace(-3, 0, 400) / (L + T)
    return np.concatenate([w, np.logspace(np.log10(w[-1]) + 0.01, np.log10(300.0 / L), 1600)])


def _series_ss(num, den, sensor_tc):
    """State space of plant followed by sensor; returns A, B, C_measured, C_true."""
    A1, B1, C1, _ = signal.tf2ss(num, den)
    if sensor_tc <= 0:
        return A1, B1, C1, C1
    A2, B2, C2, _ = signal.tf2ss([1.0], lag(sensor_tc))
    n1, n2 = A1.shape[0], A2.shape[0]
    A = np.zeros((n1 + n2, n1 + n2))
    A[:n1, :n1] = A1
    A[n1:, :n1] = B2 @ C1
    A[n1:, n1:] = A2
    B = np.vstack([B1, np.zeros((n2, 1))])
    Cm = np.hstack([np.zeros((1, n1)), C2])
    Cy = np.hstack([C1, np.zeros((1, n2))])
    return A, B, Cm, Cy


def build_linear(pid, tier, family, num, den, delay, sensor_tc, setpoint, fit, integrating,
                 min_horizon=0.0):
    K, L, T = fit
    h = min((L + T) / 60.0, L / 5.0)
    if delay > 0:
        d = max(1, int(round(delay / h)))
        h = delay / d
    else:
        d = 0
    horizon = 150.0 * L if integrating else min(25.0 * (L + T), 400.0 * L)
    horizon = max(horizon, min_horizon)
    n = int(round(horizon / h))
    A, B, Cm, Cy = _series_ss(num, den, sensor_tc)
    Ad, Bd, _, _, _ = signal.cont2discrete((A, B, Cm, np.zeros((1, 1))), h, method="zoh")
    w = _freq_grid(L, T)
    s = 1j * w
    Gjw = np.polyval(num, s) / np.polyval(poly_mul(den, lag(sensor_tc)), s) * np.exp(-delay * s)
    return dict(id=pid, tier=tier, family=family, kind=LINEAR, integrating=integrating,
                K=K, L=L, T=T, tau=L / (L + T) if not integrating else float("nan"),
                setpoint=setpoint, h=h, d=d, n=n,
                Ad=np.ascontiguousarray(Ad), Bd=np.ascontiguousarray(Bd[:, 0]),
                Cm=np.ascontiguousarray(Cm[0]), Cy=np.ascontiguousarray(Cy[0]),
                w=w, Gjw=Gjw)


def build(spec):
    """Spec -> plant dict with simulation data, frequency response, fitted model,
    applicable rules, search-box centre, noise sequence and held-out scenario."""
    num, den = spec["num"], spec["den"]
    integrating = abs(den[-1]) < 1e-12
    nonlin = spec["kind"] == NL
    # no step test for unstable plants or the nonlinear T3 benchmarks
    unstable = bool(np.any(np.roots(den).real > 1e-9)) or nonlin
    if nonlin:
        integrating = False
    loop_den = poly_mul(den, lag(spec["sensor_tc"]))
    if nonlin:
        fit = (1.0,) + tuple(spec["params"]["scale"])    # time scales only
    elif unstable:
        fit = (1.0, 0.2, 1.0)        # no step test possible; only sets time scales
    else:
        fit = fit_step(num, loop_den, spec["delay"], integrating)
    K, L, T = fit
    if nonlin:
        d = spec["params"]
        # extend the grid towards zero frequency: on the pendulum the zero at the origin
        # cancels the integrator, so the sensitivity peak sits at low frequency
        w = np.concatenate([np.logspace(-6, -3, 300, endpoint=False) / (L + T), _freq_grid(L, T)])
        s = 1j * w
        n = int(round(d["horizon"] / d["h"]))
        pl = dict(id=spec["id"], tier=spec["tier"], family=spec["family"], kind=NL,
                  integrating=False, K=K, L=L, T=T, tau=float("nan"), setpoint=d["r"] != 0,
                  h=d["h"], n=n, code=d["code"], prm=np.array(d["prm"], float),
                  x0=np.array(d["x0"], float), u0=d["u0"], ulo=d["ulo"], uhi=d["uhi"],
                  r=d["r"], dist=d["dist"], t_dist=d["t_dist"], zeros=np.zeros(n), strict=True,
                  w=w, Gjw=np.polyval(num, s) / np.polyval(den, s))
    elif spec["kind"] == MOTOR:
        m = spec["params"]
        w = _freq_grid(L, T)
        s = 1j * w
        pl = dict(id=spec["id"], tier=spec["tier"], family=spec["family"], kind=MOTOR,
                  integrating=False, K=K, L=L, T=T, tau=L / (L + T), setpoint=True,
                  h=m["h"], n=int(round(m["horizon"] / m["h"])),
                  prm=np.array([m[k] for k in ("R", "Lm", "Kt", "Ke", "J", "b", "Tc", "Vmax",
                                               "w_ref", "T_load", "t_load")]),
                  w=w, Gjw=np.polyval(num, s) / np.polyval(den, s))
    else:
        # T2: simulate at least 15 time constants of the plant's slowest stable mode, so
        # lightly damped plants have time to settle (T1/T3 keep their 0.1 horizons)
        min_h = 0.0
        if spec["tier"] == "T2":
            re_ = [-p.real for p in np.roots(den) if p.real < -1e-9]
            min_h = 15.0 / min(re_) if re_ else 0.0
        pl = build_linear(spec["id"], spec["tier"], spec["family"], num, den, spec["delay"],
                          spec["sensor_tc"], spec["setpoint"], fit, integrating, min_h)
    pl["box_key"] = spec["id"]
    pl["unstable"] = unstable
    # linear(ized) loop as seen through the sensor, for the Nyquist stability test
    pl["tf"] = (num, loop_den if spec["kind"] != MOTOR else den, spec["delay"])
    if unstable:
        pl["tau"] = float("nan")
        pl["pp"] = spec["params"]["ref"] if nonlin else spec["pp"]
        pl["rules"] = [spec["params"]["ref_name"]] if nonlin else ["PP-PID"]
        pl["info_rules"] = []
        kp, ki, kd = pl["pp"]
        pl["center"] = dict(PI=(kp, ki), PID=(kp, ki, kd))
        pl["model"] = None
    else:
        pl["rules"] = list(STD_RULES)
        pl["info_rules"] = []
        kp, ki, _ = amigo_pi(pl)
        pl["center"] = dict(PI=(kp, ki), PID=(kp, ki, amigo_pid(pl)[2]))
        # the model a practitioner gets from a step test
        if integrating:
            mnum, mden = np.array([K]), np.array([1.0, 0.0])
        else:
            mnum, mden = np.array([K]), np.array([T, 1.0])
        pl["model"] = build_linear(spec["id"] + " (fitted model)", spec["tier"], spec["family"],
                                   mnum, mden, L, 0.0, pl["setpoint"], fit, integrating)
        pl["model"]["box_key"] = spec["id"]
        pl["model"]["center"] = pl["center"]

    # T2: the rules are reported, but optimizers are compared under FIXED robustness
    # limits, because on these plants a rule's own loop may be unstable or fragile
    if spec["tier"] == "T2" or nonlin:
        pl["info_rules"] = pl["rules"]
        pl["rules"] = [r for r in FIXED_TRACKS
                       if not (unstable and FIXED_TRACKS[r][0] == "PI")]

    # validation: measurement noise (1% of the scenario's output scale) and a
    # held-out scenario the controller was not tuned for
    if nonlin:
        scale = spec["params"]["noise_scale"]
        pl["heldout"] = dict(spec["params"]["held"])     # larger step or impulse
    elif spec["kind"] == MOTOR:
        scale = spec["params"]["w_ref"]
        pl["heldout"] = dict(w_ref=1.5, T_load=0.04)      # faster speed, double load
    elif pl["setpoint"]:
        scale = 1.0
        pl["heldout"] = dict(r=0.0, load=1.0 / abs(K))    # load step instead of setpoint
    else:
        scale = 1.0 if unstable else (abs(K) * L if integrating else abs(K))
        pl["heldout"] = dict(r=1.0, load=0.0)             # setpoint step instead of load
    rng = np.random.default_rng(zlib.crc32(spec["id"].encode()))
    pl["noise"] = 0.01 * scale * rng.standard_normal(pl["n"])
    return pl


# ============================================================ simulation ===

N_FILTER = 10.0


@njit(cache=True)
def _sim_linear(Ad, Bd, Cm, Cy, d, h, n, setpoint, Kp, Ki, Kd, iae_out, tail_out):
    """Discrete linear plant (+ sensor) with an input delay line.

    setpoint=0: unit load step at the plant input, reference 0.
    setpoint=1: unit reference step, no load.
    IAE is taken on the TRUE output (not the sensor output).
    """
    ns = Ad.shape[0]
    tail_start = int(0.9 * n)
    r = 1.0 if setpoint else 0.0
    load = 0.0 if setpoint else 1.0
    for p in range(Kp.size):
        x = np.zeros(ns)
        xn = np.zeros(ns)
        buf = np.zeros(max(d, 1))
        idx = 0
        ym = 0.0
        ym_prev = 0.0
        integ = 0.0
        der = 0.0
        if Kd[p] > 0:
            Tf = Kd[p] / (Kp[p] * N_FILTER)
            ad = Tf / (Tf + h)
            bd = Kd[p] / (Tf + h)
        else:
            ad = 0.0
            bd = 0.0
        iae = 0.0
        tail = 0.0
        for k in range(n):
            e = r - ym
            der = ad * der - bd * (ym - ym_prev)
            u = Kp[p] * e + integ + der
            integ += Ki[p] * h * e
            v = u + load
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
            ymn = 0.0
            yn = 0.0
            for i in range(ns):
                x[i] = xn[i]
                ymn += Cm[i] * x[i]
                yn += Cy[i] * x[i]
            ym_prev = ym
            ym = min(max(ymn, -1e6), 1e6)
            y = min(max(yn, -1e6), 1e6)
            err = abs(r - y)
            iae += err * h
            if k >= tail_start:
                tail += err
        iae_out[p] = iae
        tail_out[p] = tail / max(1, n - tail_start)


@njit(cache=True)
def _sim_motor(prm, h, n, Kp, Ki, Kd, iae_out, tail_out):
    """Nonlinear DC motor speed loop: Coulomb friction, voltage saturation,
    back-calculation anti-windup (tracking time Tt = Ti), RK4 integration."""
    R, Lm, Kt, Ke, J, b, Tc, Vmax, w_ref, T_load, t_load = (
        prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6], prm[7], prm[8], prm[9], prm[10])
    tail_start = int(0.9 * n)
    for p in range(Kp.size):
        cur = 0.0
        w = 0.0
        w_prev = 0.0
        integ = 0.0
        der = 0.0
        if Kd[p] > 0:
            Tf = Kd[p] / (Kp[p] * N_FILTER)
            ad = Tf / (Tf + h)
            bd = Kd[p] / (Tf + h)
        else:
            ad = 0.0
            bd = 0.0
        kaw = Ki[p] / Kp[p] if Kp[p] > 0 else 0.0
        iae = 0.0
        tail = 0.0
        for k in range(n):
            t = k * h
            e = w_ref - w
            der = ad * der - bd * (w - w_prev)
            u = Kp[p] * e + integ + der
            us = min(max(u, -Vmax), Vmax)
            integ += Ki[p] * h * e + kaw * h * (us - u)
            TL = T_load if t >= t_load else 0.0
            # RK4 on (current, speed)
            c1 = (us - R * cur - Ke * w) / Lm
            w1 = (Kt * cur - b * w - Tc * np.tanh(w / 0.01) - TL) / J
            ci, wi = cur + 0.5 * h * c1, w + 0.5 * h * w1
            c2 = (us - R * ci - Ke * wi) / Lm
            w2 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
            ci, wi = cur + 0.5 * h * c2, w + 0.5 * h * w2
            c3 = (us - R * ci - Ke * wi) / Lm
            w3 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
            ci, wi = cur + h * c3, w + h * w3
            c4 = (us - R * ci - Ke * wi) / Lm
            w4 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
            w_prev = w
            cur = cur + h / 6.0 * (c1 + 2 * c2 + 2 * c3 + c4)
            w = w + h / 6.0 * (w1 + 2 * w2 + 2 * w3 + w4)
            w = min(max(w, -1e6), 1e6)
            cur = min(max(cur, -1e6), 1e6)
            err = abs(w_ref - w)
            iae += err * h
            if k >= tail_start:
                tail += err
        iae_out[p] = iae
        tail_out[p] = tail / max(1, n - tail_start)


@njit(cache=True)
def _eval_linear(Ad, Bd, Cm, Cy, d, h, n, r, load, noise, Kp, Ki, Kd, u_out):
    """One controller, any scenario: reference r, input load step, measurement noise.
    Same controller and plant update as _sim_linear. Returns IAE on the true output."""
    ns = Ad.shape[0]
    x = np.zeros(ns)
    xn = np.zeros(ns)
    buf = np.zeros(max(d, 1))
    idx = 0
    ym = 0.0
    ym_prev = 0.0
    integ = 0.0
    der = 0.0
    if Kd > 0:
        Tf = Kd / (Kp * N_FILTER)
        ad = Tf / (Tf + h)
        bd = Kd / (Tf + h)
    else:
        ad = 0.0
        bd = 0.0
    iae = 0.0
    for k in range(n):
        e = r - ym
        der = ad * der - bd * (ym - ym_prev)
        u = Kp * e + integ + der
        integ += Ki * h * e
        u_out[k] = u
        v = u + load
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
        ymn = 0.0
        yn = 0.0
        for i in range(ns):
            x[i] = xn[i]
            ymn += Cm[i] * x[i]
            yn += Cy[i] * x[i]
        ym_prev = ym
        ym = min(max(ymn + noise[k], -1e6), 1e6)
        y = min(max(yn, -1e6), 1e6)
        iae += abs(r - y) * h
    return iae


@njit(cache=True)
def _eval_motor(prm, h, n, noise, Kp, Ki, Kd, u_out):
    """One controller on the nonlinear motor, with measurement noise on the speed."""
    R, Lm, Kt, Ke, J, b, Tc, Vmax, w_ref, T_load, t_load = (
        prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6], prm[7], prm[8], prm[9], prm[10])
    cur = 0.0
    w = 0.0
    wm = 0.0
    wm_prev = 0.0
    integ = 0.0
    der = 0.0
    if Kd > 0:
        Tf = Kd / (Kp * N_FILTER)
        ad = Tf / (Tf + h)
        bd = Kd / (Tf + h)
    else:
        ad = 0.0
        bd = 0.0
    kaw = Ki / Kp if Kp > 0 else 0.0
    iae = 0.0
    for k in range(n):
        t = k * h
        e = w_ref - wm
        der = ad * der - bd * (wm - wm_prev)
        u = Kp * e + integ + der
        us = min(max(u, -Vmax), Vmax)
        u_out[k] = us
        integ += Ki * h * e + kaw * h * (us - u)
        TL = T_load if t >= t_load else 0.0
        c1 = (us - R * cur - Ke * w) / Lm
        w1 = (Kt * cur - b * w - Tc * np.tanh(w / 0.01) - TL) / J
        ci, wi = cur + 0.5 * h * c1, w + 0.5 * h * w1
        c2 = (us - R * ci - Ke * wi) / Lm
        w2 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
        ci, wi = cur + 0.5 * h * c2, w + 0.5 * h * w2
        c3 = (us - R * ci - Ke * wi) / Lm
        w3 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
        ci, wi = cur + h * c3, w + h * w3
        c4 = (us - R * ci - Ke * wi) / Lm
        w4 = (Kt * ci - b * wi - Tc * np.tanh(wi / 0.01) - TL) / J
        cur = min(max(cur + h / 6.0 * (c1 + 2 * c2 + 2 * c3 + c4), -1e6), 1e6)
        w = min(max(w + h / 6.0 * (w1 + 2 * w2 + 2 * w3 + w4), -1e6), 1e6)
        wm_prev = wm
        wm = w + noise[k]
        iae += abs(w_ref - w) * h
    return iae


def evaluate_extra(pl, Kp, Ki, Kd):
    """Validation metrics for one controller:
    IAE_heldout  IAE on a scenario the controller was not tuned for (noise-free)
    IAE_noisy    IAE on the tuning scenario with measurement noise
    u_noise_rms  RMS of the extra control action caused by the noise
    """
    n = pl["n"]
    zeros = np.zeros(n)
    u0, u1, uh = np.empty(n), np.empty(n), np.empty(n)
    if pl["kind"] == "nonlinear":
        hd = pl["heldout"]
        base = (pl["code"], pl["prm"], pl["x0"], pl["h"], n)
        lim = (pl["u0"], pl["ulo"], pl["uhi"])
        _nl_run(*base, pl["r"], Kp, Ki, Kd, *lim, pl["dist"], pl["t_dist"], zeros, u0)
        noisy, _ = _nl_run(*base, pl["r"], Kp, Ki, Kd, *lim, pl["dist"], pl["t_dist"],
                           pl["noise"], u1)
        held, _ = _nl_run(*base, hd.get("r", pl["r"]), Kp, Ki, Kd, *lim,
                          hd.get("dist", pl["dist"]), pl["t_dist"], zeros, uh)
    elif pl["kind"] == "motor":
        ph = pl["prm"].copy()
        ph[8], ph[9] = pl["heldout"]["w_ref"], pl["heldout"]["T_load"]
        _eval_motor(pl["prm"], pl["h"], n, zeros, Kp, Ki, Kd, u0)
        noisy = _eval_motor(pl["prm"], pl["h"], n, pl["noise"], Kp, Ki, Kd, u1)
        held = _eval_motor(ph, pl["h"], n, zeros, Kp, Ki, Kd, uh)
    else:
        r0, l0 = (1.0, 0.0) if pl["setpoint"] else (0.0, 1.0)
        args = (pl["Ad"], pl["Bd"], pl["Cm"], pl["Cy"], pl["d"], pl["h"], n)
        _eval_linear(*args, r0, l0, zeros, Kp, Ki, Kd, u0)
        noisy = _eval_linear(*args, r0, l0, pl["noise"], Kp, Ki, Kd, u1)
        held = _eval_linear(*args, pl["heldout"]["r"], pl["heldout"]["load"], zeros,
                            Kp, Ki, Kd, uh)
    du = np.clip(u1 - u0, -1e9, 1e9)
    clip = lambda v: float(v) if np.isfinite(v) else 1e9
    return clip(held), clip(noisy), clip(np.sqrt(np.mean(du ** 2)))


def _arr(v):
    return np.ascontiguousarray(np.atleast_1d(np.asarray(v, float)))


def simulate(pl, Kp, Ki, Kd):
    """IAE and tail (mean |error| over the last 10% of the run), vectorized over gains."""
    Kp, Ki, Kd = _arr(Kp), _arr(Ki), _arr(Kd)
    iae = np.empty(Kp.size)
    tail = np.empty(Kp.size)
    if pl["kind"] == "nonlinear":
        u = np.empty(pl["n"])
        for p in range(Kp.size):
            iae[p], tail[p] = _nl_run(pl["code"], pl["prm"], pl["x0"], pl["h"], pl["n"], pl["r"],
                                      Kp[p], Ki[p], Kd[p], pl["u0"], pl["ulo"], pl["uhi"],
                                      pl["dist"], pl["t_dist"], pl["zeros"], u)
    elif pl["kind"] == "motor":
        _sim_motor(pl["prm"], pl["h"], pl["n"], Kp, Ki, Kd, iae, tail)
    else:
        _sim_linear(pl["Ad"], pl["Bd"], pl["Cm"], pl["Cy"], pl["d"], pl["h"], pl["n"],
                    1 if pl["setpoint"] else 0, Kp, Ki, Kd, iae, tail)
    return np.where(np.isfinite(iae), iae, 1e9), np.where(np.isfinite(tail), tail, 1e9)


def max_sensitivity(pl, Kp, Ki, Kd):
    """Ms = max |1 / (1 + C G)| over frequency, on the linear(ized) loop incl. sensor."""
    Kp, Ki, Kd = (np.atleast_1d(np.asarray(v, float))[None, :] for v in (Kp, Ki, Kd))
    s = 1j * pl["w"][:, None]
    Tf = np.where(Kd > 0, Kd / (Kp * N_FILTER), 0.0)
    C = Kp + Ki / s + Kd * s / (Tf * s + 1.0)
    return np.max(np.abs(1.0 / (1.0 + C * pl["Gjw"][:, None])), axis=0)


def nyquist_stable(pl, Kp, Ki, Kd):
    """Closed-loop stability of C(s) G(s) e^{-s delay} by the Nyquist criterion, on the
    linear(ized) continuous-time loop. Returns (stable, Z), Z = closed-loop poles in the
    right half-plane. Unlike Ms, this detects loops whose Nyquist curve goes around -1
    at a distance. Integrators are handled by indenting the contour around s = 0."""
    num, den, delay = pl["tf"]
    poles = np.roots(den)
    P = int(np.sum(poles.real > 1e-9))
    zeros = np.roots(num) if np.size(num) > 1 else np.array([])
    # poles of the loop at s = 0, minus zeros there (the pendulum's zero at the origin
    # cancels the controller's integrator)
    n0 = (int(np.sum(np.abs(poles) < 1e-9)) + (1 if Ki > 0 else 0)
          - int(np.sum(np.abs(zeros) < 1e-9)))
    Tf = Kd / (Kp * N_FILTER) if Kd > 0 else 0.0
    L, T = pl["L"], pl["T"]

    def loop(w):
        s = 1j * w
        C = Kp + Ki / s + (Kd * s / (Tf * s + 1.0) if Kd > 0 else 0.0)
        return C * np.polyval(num, s) / np.polyval(den, s) * np.exp(-delay * s)
    scale = (L + T) if (L + T) > 0 else 1.0
    small = min(L, T) if min(L, T) > 0 else scale
    wlo, whi = 1e-7 / scale, 1e3 / max(small, 1e-6)
    with np.errstate(all="ignore"):
        for _ in range(8):
            if abs(loop(np.array([whi]))[0]) < 1e-4:
                break
            whi *= 10
        w = np.logspace(np.log10(wlo), np.log10(whi), 60000)
        z = 1.0 + loop(w)
    if not np.all(np.isfinite(z)):
        return False, -1
    ph = np.unwrap(np.angle(z))
    n_ccw = (2.0 * (ph[-1] - ph[0]) - n0 * np.pi) / (2 * np.pi)
    Z = P - int(round(n_ccw))
    return bool(Z == 0 and abs(n_ccw - round(n_ccw)) < 0.05), Z


def noise_gain(Kp, Kd):
    """High-frequency gain of the controller: Kp (1 + N) for PID, Kp for PI."""
    Kp = np.asarray(Kp, float)
    return np.where(np.asarray(Kd, float) > 0, Kp * (1.0 + N_FILTER), Kp)


# ----------------------------------------------------------- tuning rules ---

def simc_pi(pl):
    K, L, T = pl["K"], pl["L"], pl["T"]
    tc = L
    if pl["integrating"]:
        Kc = 1.0 / (K * (tc + L))
        Ti = 4.0 * (tc + L)
    else:
        Kc = T / (K * (tc + L))
        Ti = min(T, 4.0 * (tc + L))
    return Kc, Kc / Ti, 0.0


def amigo_pi(pl):
    K, L, T = pl["K"], pl["L"], pl["T"]
    if pl["integrating"]:
        Kc, Ti = 0.35 / (K * L), 13.4 * L
    else:
        Kc = 0.15 / K + (0.35 - L * T / (L + T) ** 2) * T / (K * L)
        Ti = 0.35 * L + 13.0 * L * T ** 2 / (T ** 2 + 12.0 * L * T + 7.0 * L ** 2)
    return Kc, Kc / Ti, 0.0


def amigo_pid(pl):
    K, L, T = pl["K"], pl["L"], pl["T"]
    if pl["integrating"]:
        Kc, Ti, Td = 0.45 / K, 8.0 * L, 0.5 * L
    else:
        Kc = (0.2 + 0.45 * T / L) / K
        Ti = (0.4 * L + 0.8 * T) / (L + 0.1 * T) * L
        Td = 0.5 * L * T / (0.3 * L + T)
    return Kc, Kc / Ti, Kc * Td


def pp_pid(pl):
    """Pole-placement PID for the unstable T2 plant (no step test is possible)."""
    return pl["pp"]


def ref_pi(pl):
    """Reference PI for the fixed-limit tracks: AMIGO-PI (sets the noise-gain cap)."""
    return amigo_pi(pl)


def ref_pid(pl):
    """Reference PID for the fixed-limit tracks: AMIGO-PID, or pole placement if unstable."""
    return pl["pp"] if pl.get("unstable") else amigo_pid(pl)


STD_RULES = ["SIMC-PI", "AMIGO-PI", "AMIGO-PID"]
# T2 tracks: (controller, Ms limit). Noise-gain cap = the reference controller's.
FIXED_TRACKS = {"Ms1.4-PI": ("PI", 1.4), "Ms2.0-PI": ("PI", 2.0),
                "Ms1.4-PID": ("PID", 1.4), "Ms2.0-PID": ("PID", 2.0)}
RULES = {"SIMC-PI": ("PI", simc_pi), "AMIGO-PI": ("PI", amigo_pi), "PP-PID": ("PID", pp_pid),
         "Ref-PID": ("PID", pp_pid),
         "Ms1.4-PI": ("PI", ref_pi), "Ms2.0-PI": ("PI", ref_pi),
         "Ms1.4-PID": ("PID", ref_pid), "Ms2.0-PID": ("PID", ref_pid),
         "AMIGO-PID": ("PID", amigo_pid)}


# --------------------------------------------------------------- optimizer -

_DE_SEED_KW = "rng" if "rng" in inspect.signature(differential_evolution).parameters else "seed"


def search_bounds(pl, track):
    """log10 search box, 5 decades wide per gain, around the reference gains
    (AMIGO-PI Kp, Ki and AMIGO-PID Kd; the pole-placement gains for unstable plants).

    The box is shifted by a fixed random offset per plant (up to +-1 decade per
    gain) so that the rule's solution is NOT at the centre: several
    metaheuristics are biased toward the centre of the search space. Every
    optimizer sees the same box for a given plant.
    """
    rng = np.random.default_rng(zlib.crc32(pl["box_key"].encode()))
    shift = rng.uniform(-1.0, 1.0, 3)
    c = [np.log10(v) for v in pl["center"][track]]
    return [(ci + shift[i] - 2.5, ci + shift[i] + 2.5) for i, ci in enumerate(c)]


def make_cost(pl, track, ms_max, noise_max=None):
    def cost(x):
        if x.ndim == 1:
            x = x[:, None]
        Kp, Ki = 10.0 ** x[0], 10.0 ** x[1]
        Kd = 10.0 ** x[2] if track == "PID" else np.zeros_like(Kp)
        iae, tail = simulate(pl, Kp, Ki, Kd)
        c = iae + 1e3 * tail
        if pl.get("strict"):
            # nonlinear T3 plants: a loop that does not settle is infeasible, because a
            # small Ms alone does not rule out an unstable loop
            unsettled = tail > 0.02 * iae / (pl["n"] * pl["h"]) + 1e-12
            c = np.where(unsettled, 1e6 * (1.0 + np.minimum(tail, 1e3)) + c, c)
        if ms_max is not None:
            ms = max_sensitivity(pl, Kp, Ki, Kd)
            c = np.where(ms > ms_max, 1e6 * (1.0 + ms - ms_max) + c, c)
        if noise_max is not None:
            ng = Kp * (1.0 + N_FILTER) if track == "PID" else Kp
            c = np.where(ng > noise_max, 1e6 * (1.0 + ng / noise_max) + c, c)
        return c
    return cost


def run_de(pl, track, ms_max, seed, budget, noise_max=None):
    bounds = search_bounds(pl, track)
    D = len(bounds)
    popsize = 15
    maxiter = max(1, budget // (popsize * D) - 1)
    res = differential_evolution(make_cost(pl, track, ms_max, noise_max), bounds, popsize=popsize,
                                 maxiter=maxiter, tol=0, polish=False, vectorized=True,
                                 updating="deferred", **{_DE_SEED_KW: seed})
    g = 10.0 ** res.x
    # with vectorized=True scipy counts calls, not points: report points evaluated
    nfev = (res.nit + 1) * popsize * D
    return g[0], g[1], (g[2] if track == "PID" else 0.0), nfev



# -------------------------------------------------------- other optimizers -
# All work in the unit cube [0,1]^D mapped onto the log10 search box, call the
# same vectorized cost, and stop exactly at the evaluation budget.

class Objective:
    def __init__(self, cost, bounds, budget):
        self.cost, self.budget, self.nfev = cost, budget, 0
        self.lo = np.array([b[0] for b in bounds])
        self.hi = np.array([b[1] for b in bounds])
        self.D = len(bounds)
        self.best_f, self.best_z = np.inf, None

    @property
    def left(self):
        return self.budget - self.nfev

    def __call__(self, Z):
        Z = np.clip(np.atleast_2d(Z), 0.0, 1.0)
        out = np.full(len(Z), np.inf)
        k = min(len(Z), self.left)
        if k <= 0:
            return out
        X = self.lo[:, None] + Z[:k].T * (self.hi - self.lo)[:, None]
        out[:k] = self.cost(X)
        self.nfev += k
        i = int(np.argmin(out[:k]))
        if out[i] < self.best_f:
            self.best_f, self.best_z = out[i], Z[i].copy()
        return out

    def best_x(self):
        return self.lo + self.best_z * (self.hi - self.lo)


def opt_pso(obj, rng, n=30, w=0.7298, c=1.49618):
    D = obj.D
    X = rng.random((n, D))
    V = (rng.random((n, D)) - 0.5) * 0.2
    f = obj(X)
    P, pf = X.copy(), f.copy()
    while obj.left > 0:
        g = P[np.argmin(pf)]
        V = w * V + c * rng.random((n, D)) * (P - X) + c * rng.random((n, D)) * (g - X)
        V = np.clip(V, -0.2, 0.2)
        X = X + V
        hit = (X < 0) | (X > 1)
        V[hit] *= -0.5
        X = np.clip(X, 0, 1)
        f = obj(X)
        better = f < pf
        P[better], pf[better] = X[better], f[better]


def opt_gwo(obj, rng, n=30):
    D = obj.D
    X = rng.random((n, D))
    f = obj(X)
    iters = max(1, obj.left // n)
    for t in range(iters):
        order = np.argsort(f)
        leaders = X[order[:3]]
        a = 2.0 * (1.0 - t / iters)
        new = np.zeros_like(X)
        for Lw in leaders:
            A = a * (2 * rng.random((n, D)) - 1)
            C = 2 * rng.random((n, D))
            new += Lw - A * np.abs(C * Lw - X)
        X = np.clip(new / 3.0, 0, 1)
        f = obj(X)
        if obj.left <= 0:
            break


def opt_ga(obj, rng, n=50, elite=2, pc=0.9, eta_c=15.0, eta_m=20.0):
    D = obj.D
    X = rng.random((n, D))
    f = obj(X)
    while obj.left > 0:
        order = np.argsort(f)
        def pick():
            i, j = rng.integers(0, n, 2)
            return X[i] if f[i] < f[j] else X[j]
        children = []
        while len(children) < n - elite:
            p1, p2 = pick(), pick()
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < pc:                            # SBX crossover
                u = rng.random(D)
                beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                                (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
                c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
            for ch in (c1, c2):                              # polynomial mutation
                m = rng.random(D) < 1.0 / D
                u = rng.random(D)
                delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                                 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                ch[m] += delta[m]
                children.append(np.clip(ch, 0, 1))
        C = np.array(children[:n - elite])
        fc = obj(C)
        X = np.vstack([X[order[:elite]], C])
        f = np.concatenate([f[order[:elite]], fc])


def opt_cma(obj, rng):
    import cma
    popsize = None
    while obj.left > 0:                                      # IPOP restarts
        opts = {"bounds": [0, 1], "seed": int(rng.integers(1, 2 ** 31 - 1)),
                "verbose": -9, "maxfevals": obj.left}
        if popsize:
            opts["popsize"] = popsize
        es = cma.CMAEvolutionStrategy(rng.random(obj.D), 0.3, opts)
        while not es.stop() and obj.left > 0:
            Z = np.array(es.ask())
            f = obj(Z)
            f = np.where(np.isfinite(f), f, 1e12)
            es.tell(list(Z), list(f))
        popsize = 2 * es.popsize


def opt_bo(obj, rng, n_init=10, n_cand=2000, refit_every=10):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from scipy.stats import norm
    import warnings
    D = obj.D
    Z = rng.random((min(n_init, obj.left), D))
    y = np.log(obj(Z))
    kernel, it = None, 0
    while obj.left > 0:
        feas = y[y < np.log(1e5)]
        cap = (feas.max() + 1.0) if feas.size else y.min() + 5.0
        yc = np.minimum(y, cap)                              # tame the penalty cliff
        refit = kernel is None or it % refit_every == 0     # tune hyperparameters every k steps
        gp = GaussianProcessRegressor(
            kernel if not refit else
            ConstantKernel(1.0) * Matern(length_scale=[0.2] * D, length_scale_bounds=(1e-2, 10),
                                         nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1)),
            normalize_y=True, optimizer="fmin_l_bfgs_b" if refit else None,
            n_restarts_optimizer=1 if refit else 0, random_state=int(rng.integers(1e9)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(Z, yc)
        kernel, it = gp.kernel_, it + 1
        best = Z[np.argmin(yc)]
        cand = np.vstack([rng.random((n_cand, D)),
                          np.clip(best + 0.05 * rng.standard_normal((n_cand // 6, D)), 0, 1)])
        mu, sd = gp.predict(cand, return_std=True)
        imp = yc.min() - mu - 0.01
        zz = imp / np.maximum(sd, 1e-12)
        ei = imp * norm.cdf(zz) + sd * norm.pdf(zz)
        znew = cand[np.argmax(ei)][None, :]
        Z = np.vstack([Z, znew])
        y = np.concatenate([y, np.log(obj(znew))])


# Metaheuristics from the mealpy library: name -> (module, class, family)
MEALPY = {
    # state-of-the-art differential evolution
    "JADE": ("evolutionary_based.DE", "JADE", "DE variant"),
    "SHADE": ("evolutionary_based.SHADE", "OriginalSHADE", "DE variant"),
    "LSHADE": ("evolutionary_based.SHADE", "L_SHADE", "DE variant"),
    "LSHADEcnEpSin": ("sota_based.LSHADEcnEpSin", "OriginalLSHADEcnEpSin", "DE variant"),
    "IMODE": ("sota_based.IMODE", "OriginalIMODE", "DE variant"),
    # methods introduced before 2014 (by first publication)
    "CLPSO": ("swarm_based.PSO", "CL_PSO", "pre-2014"),
    "ABC": ("swarm_based.ABC", "OriginalABC", "pre-2014"),
    "ACOR": ("swarm_based.ACOR", "OriginalACOR", "pre-2014"),
    "SA": ("physics_based.SA", "OriginalSA", "pre-2014"),
    "HS": ("music_based.HS", "OriginalHS", "pre-2014"),
    "BBO": ("bio_based.BBO", "OriginalBBO", "pre-2014"),
    "TLBO": ("human_based.TLO", "OriginalTLO", "pre-2014"),
    "Jaya": ("swarm_based.JA", "OriginalJA", "2014+"),
    "Cuckoo": ("swarm_based.CSA", "OriginalCSA", "pre-2014"),
    "Bat": ("swarm_based.BA", "OriginalBA", "pre-2014"),
    "Firefly": ("swarm_based.FFA", "OriginalFFA", "pre-2014"),
    "FPA": ("evolutionary_based.FPA", "OriginalFPA", "pre-2014"),
    "SOS": ("bio_based.SOS", "OriginalSOS", "2014+"),
    # methods introduced in 2014 or later, common in PID-tuning papers
    "WOA": ("swarm_based.WOA", "OriginalWOA", "2014+"),
    "HHO": ("swarm_based.HHO", "OriginalHHO", "2014+"),
    "MFO": ("swarm_based.MFO", "OriginalMFO", "2014+"),
    "SCA": ("math_based.SCA", "OriginalSCA", "2014+"),
    "ALO": ("swarm_based.ALO", "OriginalALO", "2014+"),
    "MVO": ("physics_based.MVO", "OriginalMVO", "2014+"),
    "SSA": ("swarm_based.SSA", "OriginalSSA", "2014+"),
    "MPA": ("swarm_based.MPA", "OriginalMPA", "2014+"),
    "SMA": ("bio_based.SMA", "OriginalSMA", "2014+"),
    "EO": ("physics_based.EO", "OriginalEO", "2014+"),
    "AOA": ("math_based.AOA", "OriginalAOA", "2014+"),
    "Aquila": ("swarm_based.AO", "OriginalAO", "2014+"),
    "GJO": ("swarm_based.GJO", "OriginalGJO", "2014+"),
    "GBO": ("math_based.GBO", "OriginalGBO", "2014+"),
    "RUN": ("math_based.RUN", "OriginalRUN", "2014+"),
    "INFO": ("math_based.INFO", "OriginalINFO", "2014+"),
}
FAMILY = {"DE": "pre-2014", "CMA": "pre-2014", "PSO": "pre-2014", "GA": "pre-2014",
          "GWO": "2014+", "BO": "model-based"}
FAMILY.update({k: v[2] for k, v in MEALPY.items()})

MEALPY_POP = 30
_EVALS_PER_EPOCH = {}


def _mealpy_class(name):
    import importlib
    mod, cls, _ = MEALPY[name]
    return getattr(importlib.import_module("mealpy." + mod), cls)


def _evals_per_epoch(name, D, params=None):
    """Measure how many evaluations one epoch costs, so the algorithm's schedule
    (which depends on the epoch count) ends exactly when the budget runs out."""
    params = dict(params or {})
    pop = params.pop("pop_size", MEALPY_POP)
    key = (name, D, pop, tuple(sorted(params.items())))
    if key not in _EVALS_PER_EPOCH:
        from mealpy import FloatVar
        count = [0]

        def f(x):
            count[0] += 1
            return float(np.sum((x - 0.3) ** 2))
        runs = []
        for ep in (2, 6):
            count[0] = 0
            _mealpy_class(name)(epoch=ep, pop_size=pop, **params).solve(
                {"obj_func": f, "bounds": FloatVar(lb=[0.0] * D, ub=[1.0] * D),
                 "minmax": "min", "log_to": None}, seed=1)
            runs.append(count[0])
        per = max(1.0, (runs[1] - runs[0]) / 4.0)
        init = max(0.0, runs[0] - 2 * per)
        _EVALS_PER_EPOCH[key] = (per, init)
    return _EVALS_PER_EPOCH[key]


def opt_mealpy(name, obj, rng, params=None):
    from mealpy import FloatVar
    params = dict(params or {})
    per, init = _evals_per_epoch(name, obj.D, params)
    pop = params.pop("pop_size", MEALPY_POP)
    epoch = max(2, int((obj.budget - init) / per))

    def f(x):
        v = obj(np.asarray(x)[None, :])[0]
        return float(v) if np.isfinite(v) else 1e15
    _mealpy_class(name)(epoch=epoch, pop_size=pop, **params).solve(
        {"obj_func": f, "bounds": FloatVar(lb=[0.0] * obj.D, ub=[1.0] * obj.D),
         "minmax": "min", "log_to": None},
        termination={"max_fe": obj.budget}, seed=int(rng.integers(1, 2 ** 31 - 1)))


OPTIMIZERS = {"PSO": opt_pso, "GWO": opt_gwo, "GA": opt_ga, "CMA": opt_cma, "BO": opt_bo}
TUNED = {}   # name -> settings, filled from tuned_settings.json in each process


def run_opt(name, pl, track, ms_max, seed, budget, noise_max=None, params=None):
    """Run optimizer `name`: 'X' default settings, 'X_tuned' tuned settings,
    'X_p100' population 100 (mealpy's own default)."""
    if name.endswith("_tuned"):
        name, params = name[:-6], TUNED[name[:-6]]
    elif name.endswith("_p100"):
        name = name[:-5]
        params = {"n": 100} if name in ("GWO", "PSO", "GA") else {"pop_size": 100}
    if name == "DE":
        return run_de(pl, track, ms_max, seed, budget, noise_max)
    bounds = search_bounds(pl, track)
    obj = Objective(make_cost(pl, track, ms_max, noise_max), bounds, budget)
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    if name in MEALPY:
        opt_mealpy(name, obj, rng, params)
    else:
        OPTIMIZERS[name](obj, rng, **(params or {}))
    g = 10.0 ** obj.best_x()
    return g[0], g[1], (g[2] if track == "PID" else 0.0), obj.nfev


def is_settled(pl, iae, tail):
    """Settled if the mean |error| over the last 10% of the run is below 2% of the
    mean |error| over the whole run (relative, so it works at any output scale)."""
    return bool(tail <= 0.02 * iae / (pl["n"] * pl["h"]) + 1e-12)


def evaluate(pl, Kp, Ki, Kd):
    iae, tail = simulate(pl, Kp, Ki, Kd)
    ms = float(max_sensitivity(pl, Kp, Ki, Kd)[0])
    return float(iae[0]), ms, float(noise_gain(Kp, Kd)), float(tail[0])


# ======================================================= nonlinear T3 plants ===
# Classic unstable benchmarks, simulated with their nonlinear equations, actuator
# limits and back-calculation anti-windup. No step test is possible (the open loop
# is unstable or a double integrator), so, like the unstable T2 plant, optimizers
# are compared under fixed Ms limits against a hand-chosen stabilizing reference PID.

NL_BALLBEAM, NL_MAGLEV, NL_PENDULUM = 2, 3, 4


@njit(cache=True)
def _nl_deriv(code, x, u, prm, dx):
    if code == 2:
        # ball and beam (Michigan CTMS): x = [r, r', theta]; u = servo angle command
        m, R, J, g, d, Lb, tau = prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6]
        thd = (u - x[2]) / tau
        al = d / Lb * x[2]
        ald = d / Lb * thd
        dx[0] = x[1]
        dx[1] = (m * g * np.sin(al) + m * x[0] * ald * ald) / (J / (R * R) + m)
        dx[2] = thd
    elif code == 3:
        # magnetic levitation: x = [gap z, z', coil current i]; u = current command
        m, k, g, tau = prm[0], prm[1], prm[2], prm[3]
        z = max(x[0], 1e-4)
        dx[0] = x[1]
        dx[1] = g - k * x[2] * x[2] / (m * z * z)
        dx[2] = (u - x[2]) / tau
    else:
        # inverted pendulum on a cart (Michigan CTMS): x = [cart x, x', phi, phi'];
        # u = force; phi = deviation from upright
        M, m, b, I, l, g = prm[0], prm[1], prm[2], prm[3], prm[4], prm[5]
        c, s = np.cos(x[2]), np.sin(x[2])
        # (M+m) x'' + b x' - m l phi'' c + m l phi'^2 s = u
        # (I+ml^2) phi'' - m g l s = m l x'' c
        a11, a12 = M + m, -m * l * c
        a21, a22 = -m * l * c, I + m * l * l
        b1 = u - b * x[1] - m * l * x[3] * x[3] * s
        b2 = m * g * l * s
        det = a11 * a22 - a12 * a21
        dx[0] = x[1]
        dx[1] = (b1 * a22 - a12 * b2) / det
        dx[2] = x[3]
        dx[3] = (a11 * b2 - a21 * b1) / det


@njit(cache=True)
def _nl_out(code, x, prm):
    if code == 2:
        return x[0]
    elif code == 3:
        return -(x[0] - prm[4])          # height above the equilibrium gap z0
    return x[2]


@njit(cache=True)
def _nl_failed(code, x, prm):
    if code == 2:
        return abs(x[0]) > 0.5           # ball off the 1 m beam
    elif code == 3:
        return x[0] < 0.1 * prm[4] or x[0] > 5.0 * prm[4]   # hits magnet or falls
    return abs(x[2]) > 1.0               # pendulum fell (about 57 degrees)


@njit(cache=True)
def _nl_run(code, prm, x0, h, n, r, Kp, Ki, Kd, u0, ulo, uhi, dist, t_dist, noise, u_out):
    """One controller on a nonlinear plant. Returns (IAE, tail); a failure (ball off
    the beam, magnet contact, pendulum fall) returns a large penalty."""
    ns = x0.size
    x = x0.copy()
    xt = np.zeros(ns)
    k1 = np.zeros(ns)
    k2 = np.zeros(ns)
    k3 = np.zeros(ns)
    k4 = np.zeros(ns)
    if Kd > 0:
        Tf = Kd / (Kp * N_FILTER)
        ad = Tf / (Tf + h)
        bd = Kd / (Tf + h)
    else:
        ad = 0.0
        bd = 0.0
    kaw = Ki / Kp if Kp > 0 else 0.0
    ym = _nl_out(code, x, prm) + noise[0]
    ym_prev = ym
    integ = 0.0
    der = 0.0
    iae = 0.0
    tail = 0.0
    tail_start = int(0.9 * n)
    for k in range(n):
        t = k * h
        e = r - ym
        der = ad * der - bd * (ym - ym_prev)
        u = Kp * e + integ + der
        us = min(max(u + u0, ulo), uhi)
        u_out[k] = us
        integ += Ki * h * e + kaw * h * (us - u0 - u)
        v = us + (dist if t < t_dist else 0.0)
        _nl_deriv(code, x, v, prm, k1)
        for i in range(ns):
            xt[i] = x[i] + 0.5 * h * k1[i]
        _nl_deriv(code, xt, v, prm, k2)
        for i in range(ns):
            xt[i] = x[i] + 0.5 * h * k2[i]
        _nl_deriv(code, xt, v, prm, k3)
        for i in range(ns):
            xt[i] = x[i] + h * k3[i]
        _nl_deriv(code, xt, v, prm, k4)
        for i in range(ns):
            x[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
        if _nl_failed(code, x, prm) or not np.isfinite(x[0]):
            for j in range(k + 1, n):
                u_out[j] = us
            return 1e6, 1e6
        y = _nl_out(code, x, prm)
        ym_prev = ym
        ym = y + noise[min(k + 1, n - 1)]
        err = abs(r - y)
        iae += err * h
        if k >= tail_start:
            tail += err
    return iae, tail / max(1, n - tail_start)


def nl_specs():
    """Ball and beam, magnetic levitation and cart-pendulum: nonlinear T3 plants."""
    out = []
    # ball and beam: Michigan CTMS parameters, servo lag 20 ms, servo limit +-45 deg
    m, R, J, g, d, Lb, tau = 0.111, 0.015, 9.99e-6, 9.8, 0.03, 1.0, 0.02
    K = m * g * d / Lb / (J / R ** 2 + m)
    w = 1.0                                   # reference: closed-loop poles at -1 (x3)
    out.append(dict(
        name="BallBeam", code=NL_BALLBEAM, prm=[m, R, J, g, d, Lb, tau], x0=[0.0, 0.0, 0.0],
        u0=0.0, ulo=-np.pi / 4, uhi=np.pi / 4, r=0.25, dist=0.0, t_dist=0.0, h=0.002,
        horizon=20.0, held=dict(r=0.40), noise_scale=0.25, scale=(0.3, 2.0),
        num=[K], den=poly_mul([tau, 1.0], [1.0, 0.0, 0.0]),
        ref=(3 * w ** 2 / K, w ** 3 / K, 3 * w / K), ref_name="PP-PID"))
    # magnetic levitation: 20 g ball, 10 mm gap, coil lag 2 ms, current 0..2 A
    m, k, g, tau, z0 = 0.02, 1e-4, 9.81, 0.002, 0.01
    i0 = z0 * np.sqrt(m * g / k)
    a2, b = 2 * g / z0, 2 * g / i0
    w = 60.0                                  # reference: closed-loop poles at -60 (x3)
    out.append(dict(
        name="Maglev", code=NL_MAGLEV, prm=[m, k, g, tau, z0], x0=[z0, 0.0, i0],
        u0=i0, ulo=0.0, uhi=2.0, r=0.001, dist=0.0, t_dist=0.0, h=5e-5,
        horizon=0.5, held=dict(r=0.003), noise_scale=0.001, scale=(0.004, 0.02),
        num=[b], den=poly_mul([1.0, 0.0, -a2], [tau, 1.0]),
        ref=((3 * w ** 2 + a2) / b, w ** 3 / b, 3 * w / b), ref_name="PP-PID"))
    # inverted pendulum on a cart: Michigan CTMS parameters, force limit +-20 N,
    # disturbance: 1 N s impulse (10 N for 0.1 s); reference PID from the tutorial
    M, m, bc, I, l, g = 0.5, 0.2, 0.1, 0.006, 0.3, 9.8
    q = (M + m) * (I + m * l ** 2) - (m * l) ** 2
    out.append(dict(
        name="Pendulum", code=NL_PENDULUM, prm=[M, m, bc, I, l, g],
        x0=[0.0, 0.0, 0.0, 0.0], u0=0.0, ulo=-20.0, uhi=20.0, r=0.0, dist=10.0, t_dist=0.1,
        h=0.001, horizon=5.0, held=dict(dist=20.0), noise_scale=0.1, scale=(0.05, 0.5),
        num=[m * l / q, 0.0],
        den=[1.0, bc * (I + m * l ** 2) / q, -(M + m) * m * g * l / q, -bc * m * g * l / q],
        ref=(100.0, 1.0, 20.0), ref_name="Ref-PID"))
    return out


# ================================================================ runner ===

CORE = ["DE", "CMA", "PSO", "GA", "GWO", "BO"]
OPT_NAMES = CORE + list(MEALPY)
ABLATION = ["DE-Ms-only", "DE-unconstrained"]
VARIANTS = ("matched", "step", "Ms-only", "unconstrained")
FIELDS = ["key", "plant", "tier", "family", "tau", "rule", "method", "seed", "budget",
          "Kp", "Ki", "Kd", "IAE", "Ms", "noise_gain", "settled", "evals", "seconds"]
TUNE_FIELDS = ["key", "opt", "cfg", "params", "plant", "rule", "IAE", "Ms", "rule_IAE"]
STAB_FIELDS = ["key", "stable", "Z"]
# optimizers whose population size was set by this script (30; GA 50), rerun at 100
POP_SENSITIVE = ["GWO", "PSO", "GA"] + list(MEALPY)
VAL_FIELDS = ["key", "IAE_heldout", "IAE_noisy", "u_noise_rms"]

# settings searched for the least reliable optimizers of the 0.1 run
POPS = [10, 20, 30, 50, 100]
TUNE_SPACE = {
    "GWO": {"n": POPS},
    "FPA": {"pop_size": POPS, "p_s": ("u", 0.1, 0.95), "levy_multiplier": ("log", 0.01, 1.0)},
    "HHO": {"pop_size": POPS},
    "SCA": {"pop_size": POPS},
    "AOA": {"pop_size": POPS, "alpha": ("u", 1.0, 10.0), "miu": ("u", 0.1, 0.9),
            "moa_min": ("u", 0.1, 0.4), "moa_max": ("u", 0.5, 1.0)},
    "SSA": {"pop_size": POPS, "ST": ("u", 0.5, 1.0), "PD": ("u", 0.1, 0.5), "SD": ("u", 0.05, 0.3)},
    "WOA": {"pop_size": POPS},
    "SA": {"pop_size": [2, 5, 10, 30], "temp_init": ("log", 1.0, 1000.0),
           "step_size": ("log", 0.01, 0.5)},
    "GJO": {"pop_size": POPS},
    "ACOR": {"pop_size": POPS, "sample_count": [10, 25, 50], "intent_factor": ("u", 0.1, 1.0),
             "zeta": ("u", 0.5, 2.0)},
    "HS": {"pop_size": POPS, "c_r": ("u", 0.7, 0.99), "pa_r": ("u", 0.01, 0.5)},
    "Firefly": {"pop_size": [10, 20, 30, 50], "gamma": ("log", 1e-3, 1.0),
                "beta_base": ("u", 0.5, 2.0), "alpha": ("u", 0.01, 0.5),
                "alpha_damp": ("u", 0.9, 0.999)},
    "Bat": {"pop_size": POPS, "loudness": ("u", 0.5, 1.0), "pulse_rate": ("u", 0.5, 1.0),
            "pf_max": ("u", 5.0, 20.0)},
    "Aquila": {"pop_size": POPS},
    "BBO": {"pop_size": POPS, "p_m": ("log", 0.001, 0.2), "n_elites": [1, 2, 4]},
    "Cuckoo": {"pop_size": POPS, "p_a": ("u", 0.05, 0.5)},
    "CLPSO": {"pop_size": POPS, "c_local": ("u", 0.5, 2.5), "w_min": ("u", 0.2, 0.6),
              "w_max": ("u", 0.6, 1.0), "max_flag": [3, 5, 7, 10]},
    "Jaya": {"pop_size": POPS},
}


def _valid_settings(name, cfg):
    """True if the optimizer accepts these settings (mealpy checks its own ranges)."""
    if name not in MEALPY:
        return True
    try:
        c = dict(cfg)
        _mealpy_class(name)(epoch=10, pop_size=c.pop("pop_size", MEALPY_POP), **c)
        return True
    except Exception:
        return False


def tune_configs(name, k):
    """Config 0 = the default settings used in the main runs; the rest random,
    keeping only settings the optimizer accepts."""
    space = TUNE_SPACE[name]
    default = {"n": 30} if name == "GWO" else {"pop_size": 30}
    cfgs = [default]
    rng = random.Random(zlib.crc32(name.encode()))
    for _ in range(1000):
        if len(cfgs) >= k:
            break
        c = {}
        for p, spec in space.items():
            if isinstance(spec, list):
                c[p] = rng.choice(spec)
            elif spec[0] == "u":
                c[p] = round(rng.uniform(spec[1], spec[2]), 4)
            else:
                c[p] = float(round(10 ** rng.uniform(np.log10(spec[1]), np.log10(spec[2])), 5))
        if c not in cfgs and _valid_settings(name, c):
            cfgs.append(c)
    return cfgs


_PLANTS = None


def _init(specs, tuned):
    global _PLANTS
    _PLANTS = {s["id"]: build(s) for s in specs}
    TUNED.update(tuned or {})


def job_key(plant, rule, method, seed, budget):
    return f"{plant}|{rule}|{method}|{seed}|{budget}"


def work(a):
    """Run one task; an error is reported, not raised, so one bad run cannot stop
    an overnight job (the task is retried on the next run)."""
    try:
        return _work(a)
    except Exception as exc:
        return [{"__error__": f"{type(exc).__name__}: {exc}", "__task__": repr(a[:4])}]


def _work(a):
    kind = a[0]
    if kind == "main":
        _, pid, rule, method, seed, budget, ms_target, noise_target, ms_target_model = a
        pl = _PLANTS[pid]
        track = RULES[rule][0]
        opt, variant = method.split("-", 1)
        t0 = time.time()
        if variant == "step":
            Kp, Ki, Kd, nfev = run_opt(opt, pl["model"], track, ms_target_model, seed, budget,
                                       noise_target)
        else:
            ms_max = None if variant == "unconstrained" else ms_target
            noise_max = noise_target if variant == "matched" else None
            Kp, Ki, Kd, nfev = run_opt(opt, pl, track, ms_max, seed, budget, noise_max)
        iae, ms, ng, tail = evaluate(pl, Kp, Ki, Kd)
        return [dict(key=job_key(pid, rule, method, seed, budget), plant=pid, tier=pl["tier"],
                     family=pl["family"], tau=pl["tau"], rule=rule, method=method, seed=seed,
                     budget=budget, Kp=Kp, Ki=Ki, Kd=Kd, IAE=iae, Ms=ms, noise_gain=ng,
                     settled=is_settled(pl, iae, tail), evals=nfev,
                     seconds=round(time.time() - t0, 2))]
    if kind == "tune":
        _, key, opt, ci, params, pid, rule, budget, ms_target, noise_target, rule_iae = a
        pl = _PLANTS[pid]
        Kp, Ki, Kd, _ = run_opt(opt, pl, RULES[rule][0], ms_target, 100, budget, noise_target,
                                params=params)
        iae, ms, _, _ = evaluate(pl, Kp, Ki, Kd)
        return [dict(key=key, opt=opt, cfg=ci, params=json.dumps(params), plant=pid, rule=rule,
                     IAE=iae, Ms=ms, rule_IAE=rule_iae)]
    if kind == "stab":
        out = []
        for key, pid, Kp, Ki, Kd in a[1]:
            st, Z = nyquist_stable(_PLANTS[pid], float(Kp), float(Ki), float(Kd))
            out.append(dict(key=key, stable=st, Z=Z))
        return out
    if kind == "val":
        out = []
        for key, pid, Kp, Ki, Kd in a[1]:
            held, noisy, urms = evaluate_extra(_PLANTS[pid], float(Kp), float(Ki), float(Kd))
            out.append(dict(key=key, IAE_heldout=held, IAE_noisy=noisy, u_noise_rms=urms))
        return out
    raise ValueError(kind)


def mealpy_available():
    try:
        import mealpy  # noqa: F401
        return True
    except Exception:
        return False


def _fmt_time(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _done_keys(path):
    if not path.exists():
        return set()
    with open(path) as f:
        return {r["key"] for r in csv.DictReader(f)}


def run_pool(tasks, path, fields, args, specs, tuned, label):
    """Run tasks in parallel, appending result rows to `path` as they arrive.
    Returns False if interrupted."""
    if not tasks:
        return True
    random.Random(0).shuffle(tasks)
    new_file = not path.exists()
    t0 = time.time()
    step = max(1, len(tasks) // 200)
    print(f"[{label}] {len(tasks)} tasks, {args.workers} worker(s) -> {path.name}", flush=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        try:
            if args.workers > 1:
                ex = ProcessPoolExecutor(args.workers, initializer=_init, initargs=(specs, tuned))
                it = ex.map(work, tasks, chunksize=4 if label != "validation" else 1)
            else:
                _init(specs, tuned)
                ex, it = None, map(work, tasks)
            errors = 0
            for i, rows in enumerate(it, 1):
                good = [r for r in rows if "__error__" not in r]
                for r in rows:
                    if "__error__" in r:
                        errors += 1
                        if errors <= 5:
                            print(f"  [{label}] error in {r['__task__']}: {r['__error__']}",
                                  flush=True)
                w.writerows(good)
                if i % 20 == 0:
                    f.flush()
                if i % step == 0 or i == len(tasks):
                    el = time.time() - t0
                    print(f"  [{label}] {i}/{len(tasks)}, elapsed {_fmt_time(el)}, "
                          f"ETA {_fmt_time(el / i * (len(tasks) - i))}", flush=True)
            if ex:
                ex.shutdown()
            if errors:
                print(f"  [{label}] {errors} task(s) failed and were skipped; rerun the same "
                      "command to retry them.", flush=True)
        except KeyboardInterrupt:
            f.flush()
            print("\nInterrupted. Results so far are saved; rerun the same command to resume.")
            return False
    return True


def choose_tuned(out, opts, n_needed):
    """Pick, per optimizer, the settings with the best geometric-mean score on the
    training plants. Writes tuned_settings.json and returns {name: params}."""
    path = out / "tuning.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    result, report_ = {}, {}
    for o in opts:
        by_cfg = {}
        for r in rows:
            if r["opt"] == o:
                by_cfg.setdefault(int(r["cfg"]), []).append(
                    (float(r["rule_IAE"]) / max(float(r["IAE"]), 1e-12), r["params"]))
        scores = {c: (float(np.exp(np.mean(np.log([x for x, _ in v])))), v[0][1])
                  for c, v in by_cfg.items() if len(v) >= n_needed}
        if 0 not in scores:
            continue
        best = max(scores, key=lambda c: scores[c][0])
        result[o] = json.loads(scores[best][1])
        report_[o] = dict(params=result[o], cfg=best, score=scores[best][0],
                          default_score=scores[0][0],
                          all=[dict(cfg=c, score=v[0], params=json.loads(v[1]))
                               for c, v in sorted(scores.items())])
    with open(out / "tuned_settings.json", "w") as f:
        json.dump(report_, f, indent=1)
    return result


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tiers = [t.strip() for t in args.tiers.split(",")]
    specs = all_specs(tiers)
    if args.quick:
        specs = [s for s in specs if s["id"] in QUICK_IDS]
    budgets = sorted({int(b) for b in args.budgets.split(",")})
    bmax = budgets[-1]

    opts = []
    for tok in (t.strip() for t in args.optimizers.split(",")):
        for o in (OPT_NAMES if tok == "all" else CORE if tok == "core" else [tok]):
            if o not in OPT_NAMES:
                sys.exit(f"unknown optimizer: {o}; see --list")
            if o not in opts:
                opts.append(o)
    has_mealpy = mealpy_available()
    if any(o in MEALPY for o in opts) and not has_mealpy:
        print("WARNING: mealpy is not installed; skipping its 34 optimizers.\n"
              "         Install with: pip install --no-deps mealpy opfunu  (and pandas)")
        opts = [o for o in opts if o not in MEALPY]
    variants = [v.strip() for v in args.variants.split(",")]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        sys.exit(f"unknown variant(s): {bad}; choose from {VARIANTS}")
    tune_opts = [] if args.no_tune else [o for o in TUNE_SPACE if o in opts]

    print(f"Building {len(specs)} plants ...", flush=True)
    plants = [build(s) for s in specs]

    # ---- rule baselines (cheap; recomputed every run)
    rule_rows, targets = [], {}
    for pl in plants:
        for rule in pl["rules"] + pl["info_rules"]:
            Kp, Ki, Kd = RULES[rule][1](pl)
            iae, ms, ng, tail = evaluate(pl, Kp, Ki, Kd)
            ms_model = (float(max_sensitivity(pl["model"], Kp, Ki, Kd)[0])
                        if pl["model"] is not None else None)
            if rule in FIXED_TRACKS:     # fixed limit instead of the reference's own Ms
                ms = FIXED_TRACKS[rule][1]
                ms_model = ms if pl["model"] is not None else None
            targets[(pl["id"], rule)] = (ms, ng, ms_model, iae)
            rule_rows.append(dict(key=job_key(pl["id"], rule, "rule", "", ""), plant=pl["id"],
                                  tier=pl["tier"], family=pl["family"], tau=pl["tau"], rule=rule,
                                  method="rule", seed="", budget="", Kp=Kp, Ki=Ki, Kd=Kd,
                                  IAE=iae, Ms=float(max_sensitivity(pl, Kp, Ki, Kd)[0]),
                                  noise_gain=ng, settled=is_settled(pl, iae, tail),
                                  evals=0, seconds=0))
    with open(out / "rules.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rule_rows)
    with open(out / "config.json", "w") as f:
        json.dump(dict(vars(args), plants=[p["id"] for p in plants], tuned=tune_opts,
                       plants_version=PLANTS_VERSION, script_version=SCRIPT_VERSION,
                       started=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1)

    # ---- phase 1: settings search for the least reliable optimizers
    tuned = {}
    if tune_opts:
        train = [pl for pl in plants if pl["id"] in TRAIN_IDS]
        done = _done_keys(out / "tuning.csv")
        tasks = []
        n_needed = sum(len(pl["rules"]) for pl in train)
        for o in tune_opts:
            for ci, cfg in enumerate(tune_configs(o, args.tune_configs)):
                for pl in train:
                    for rule in pl["rules"]:
                        key = f"tune|{o}|{ci}|{pl['id']}|{rule}|{bmax}"
                        if key not in done:
                            ms, ng, _, riae = targets[(pl["id"], rule)]
                            tasks.append(("tune", key, o, ci, cfg, pl["id"], rule, bmax, ms, ng,
                                          riae))
        if not run_pool(tasks, out / "tuning.csv", TUNE_FIELDS, args, specs, {},
                        "1/3 settings search"):
            return
        tuned = choose_tuned(out, tune_opts, n_needed)
        print(f"Tuned settings chosen for {len(tuned)} optimizers -> tuned_settings.json")

    # ---- phase 2: main runs
    done = _done_keys(out / "results.csv")
    tasks = []
    for pl in plants:
        for rule in pl["rules"]:
            ms, ng, ms_model, _ = targets[(pl["id"], rule)]
            methods = []
            t2 = any(r in FIXED_TRACKS for r in pl["rules"])   # fixed limits: main budget only
            for b in ([bmax] if t2 else budgets):
                for v in variants:
                    for o in opts:
                        if o == "BO" and b != args.bo_budget:
                            continue
                        methods.append((f"{o}-{v}", b))
                if "BO" in opts and args.bo_budget not in budgets and not t2:
                    methods += [(f"BO-{v}", args.bo_budget) for v in variants]
            if not args.no_ablation and "DE" in opts and not t2:
                methods += [(m, bmax) for m in ABLATION]
            methods += [(f"{o}_tuned-{v}", bmax) for o in tuned for v in variants]
            if not args.no_pop100:
                methods += [(f"{o}_p100-{v}", bmax) for o in opts if o in POP_SENSITIVE
                            for v in variants]
            for m, b in dict.fromkeys(methods):
                if m.endswith("-step") and ms_model is None:
                    continue                 # no step test for unstable plants
                for s in range(args.seeds):
                    if job_key(pl["id"], rule, m, s, b) not in done:
                        tasks.append(("main", pl["id"], rule, m, s, b, ms, ng, ms_model))
    print(f"{len(plants)} plants; {len(done)} optimizer runs already done.", flush=True)
    if not run_pool(tasks, out / "results.csv", FIELDS, args, specs, tuned, "2/3 optimizer runs"):
        return

    # ---- phase 3: validation (held-out scenario, measurement noise)
    if not args.no_validate:
        done = _done_keys(out / "validation.csv")
        todo = [(r["key"], r["plant"], r["Kp"], r["Ki"], r["Kd"])
                for path in (out / "rules.csv", out / "results.csv")
                for r in csv.DictReader(open(path))
                if r["key"] not in done and r["plant"] in {p["id"] for p in plants}]
        batches = [("val", todo[i:i + 200]) for i in range(0, len(todo), 200)]
        if not run_pool(batches, out / "validation.csv", VAL_FIELDS, args, specs, tuned,
                        "validation"):
            return

    # ---- phase 4: Nyquist stability of every controller (cheap; no re-optimization)
    if not args.no_stability:
        done = _done_keys(out / "stability.csv")
        ids = {p["id"] for p in plants}
        todo = [(r["key"], r["plant"], r["Kp"], r["Ki"], r["Kd"])
                for path in (out / "rules.csv", out / "results.csv")
                for r in csv.DictReader(open(path))
                if r["key"] not in done and r["plant"] in ids]
        batches = [("stab", todo[i:i + 200]) for i in range(0, len(todo), 200)]
        if not run_pool(batches, out / "stability.csv", STAB_FIELDS, args, specs, tuned,
                        "stability"):
            return
    report(out, args.headline)


# ================================================================ report ===

LABELS = {"DE-matched": "true plant", "DE-step": "step test",
          "DE-Ms-only": "Ms only", "DE-unconstrained": "no limit"}
VARIANT_TEXT = {"matched": "optimizer sees the TRUE plant; same Ms and noise gain as the rule",
                "step": "optimizer sees only the FITTED step-test model; same Ms (on that "
                        "model) and noise gain; scored on the true plant"}
BINS = [("lag-dominant", 0.0, 0.2), ("balanced", 0.2, 0.6), ("delay-dominant", 0.6, 1.01),
        ("integrating", None, None)]
COLORS = {"pre-2014": "#4C72B0", "DE variant": "#55A868", "2014+": "#C44E52",
          "model-based": "#8172B2"}


def _in_bin(tau, lo, hi):
    """lo=hi=None selects integrating plants (tau undefined); lo=0, hi=1.01 selects all."""
    if lo is None:
        return not np.isfinite(tau)
    if lo == 0.0 and hi == 1.01:
        return True
    return np.isfinite(tau) and lo <= tau < hi


def gmean(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x) and x > 0], float)
    return float(np.exp(np.mean(np.log(v)))) if v.size else float("nan")


def _fam(o):
    return FAMILY.get(o.split("_")[0], "")


def report(out, headline="library"):
    """headline='library': main tables use each optimizer's library default settings
    (population 100 where this script reran it); 'pop30': this script's population 30."""
    import pandas as pd
    out = Path(out)
    if not (out / "results.csv").exists():
        print("No results yet.")
        return
    res = pd.read_csv(out / "results.csv")
    rl = pd.read_csv(out / "rules.csv")
    val = pd.read_csv(out / "validation.csv") if (out / "validation.csv").exists() else None
    stab = (pd.read_csv(out / "stability.csv")[["key", "stable"]].drop_duplicates("key")
            if (out / "stability.csv").exists() else None)
    if stab is not None:
        stab["stable"] = stab.stable.astype(str).eq("True")
        rl = rl.merge(stab, on="key", how="left")
    tuned_info = (json.load(open(out / "tuned_settings.json"))
                  if (out / "tuned_settings.json").exists() else {})

    meta = rl[["plant", "rule", "tier", "family", "tau", "IAE", "Ms", "key"]].rename(
        columns={"IAE": "rule_IAE", "Ms": "rule_Ms", "key": "rule_key"})
    res = res.drop(columns=["tier", "family", "tau"]).merge(meta, on=["plant", "rule"])
    # T2 runs from version 0.2 (rule-matched limits, short horizon) are superseded
    res = res[~(res.tier.eq("T2") & ~res.rule.isin(list(FIXED_TRACKS)))]
    res["opt"] = res.method.str.split("-", n=1).str[0]
    res["variant"] = res.method.str.split("-", n=1).str[1]
    res["tuned"] = res.opt.str.contains("_")      # _tuned and _p100 variants
    if stab is not None:
        res = res.merge(stab, on="key", how="left")
    has_stab = stab is not None and "stable" in res.columns and res.stable.notna().any()
    if val is not None:
        res = res.merge(val, on="key", how="left")
        rv = val.rename(columns={c: "rule_" + c for c in VAL_FIELDS[1:]}).rename(
            columns={"key": "rule_key"})
        res = res.merge(rv, on="rule_key", how="left")
    best = res[res.variant == "matched"].groupby(["plant", "rule"]).IAE.min().rename("best")
    res = res.join(best, on=["plant", "rule"])
    res["near"] = res.IAE <= 1.01 * res.best
    bmax = int(res.budget.max())
    budgets = sorted(int(b) for b in res.budget.unique())

    # Headline settings. With 'library', the population-100 runs (mealpy's default)
    # become the plain optimizer name at the main budget, and the population-30 runs
    # are renamed X_p30. Lower budgets keep population 30: at 100 evaluations a
    # population of 100 leaves a single generation.
    headline_used = "population 30 (this script's default)"
    if headline == "library":
        swapped = 0
        for o in POP_SENSITIVE:
            for v in VARIANTS:
                m30, m100 = f"{o}-{v}", f"{o}_p100-{v}"
                if not res.method.eq(m100).any():
                    continue
                res.loc[res.method.eq(m30) & res.budget.eq(bmax), "method"] = f"{o}_p30-{v}"
                res.loc[res.method.eq(m100), "method"] = m30
                swapped += 1
        if swapped:
            res["opt"] = res.method.str.split("-", n=1).str[0]
            res["tuned"] = res.opt.str.contains("_")
            headline_used = ("library defaults (population 100 for mealpy optimizers and for "
                             "this script's PSO, GA and GWO; scipy DE and pycma CMA-ES defaults)")

    agg = dict(IAE=("IAE", "median"), Ms=("Ms", "median"), evals=("evals", "median"),
               near=("near", "mean"), mn=("IAE", "min"), mx=("IAE", "max"),
               settled=("settled", "mean"))
    if has_stab:
        res["stable"] = res.stable.astype(float)
        agg.update(stable=("stable", "mean"))
    if val is not None:
        agg.update(H=("IAE_heldout", "median"), N=("IAE_noisy", "median"),
                   U=("u_noise_rms", "median"), rH=("rule_IAE_heldout", "first"),
                   rN=("rule_IAE_noisy", "first"), rU=("rule_u_noise_rms", "first"))
    g = res.groupby(["plant", "rule", "method", "budget"], as_index=False).agg(**agg)
    g = g.merge(meta.drop(columns=["rule_key"]), on=["plant", "rule"])
    g["ratio"] = g.rule_IAE / g.IAE
    g["opt"] = g.method.str.split("-", n=1).str[0]
    g["variant"] = g.method.str.split("-", n=1).str[1]
    g["tuned"] = g.opt.str.contains("_")
    g["inbin"] = True

    def sub(tier="T1", budget=None, variant=None, tuned=False, opt=None, rule=None, bin_=None,
            plants=None, data=None):
        d = g if data is None else data
        m = d.tier.eq(tier) & d.rule.isin(STD_RULES if tier != "T2" else list(RULES))
        if budget is not None:
            m &= d.budget.eq(budget)
        if variant is not None:
            m &= d.variant.eq(variant)
        if tuned is not None:
            m &= d.tuned.eq(tuned)
        if opt is not None:
            m &= d.opt.eq(opt)
        if rule is not None:
            m &= d.rule.eq(rule)
        if plants is not None:
            m &= d.plant.isin(plants)
        d = d[m]
        if bin_ is not None:
            d = d[[_in_bin(t, bin_[1], bin_[2]) for t in d.tau]]
        return d

    n_t1 = int((rl.tier == "T1").sum() / 3) if (rl.tier == "T1").any() else 0
    L = [f"PIDBench full evaluation ({SCRIPT_VERSION}, plants {PLANTS_VERSION}) - "
         f"{time.strftime('%Y-%m-%d %H:%M')}",
         f"{len(res)} optimizer runs; plants: " + ", ".join(
             f"{rl[rl.tier == t].plant.nunique()} {t}" for t in sorted(rl.tier.unique()))
         + f"; budgets {budgets}; seeds {sorted(res.seed.unique().tolist())}",
         "Score = geometric mean of (rule IAE / median optimizer IAE over seeds).", "Plant types (T1) by tau = L/(L+T) of the step-test fit: lag-dominant tau < 0.2, balanced 0.2-0.6, delay-dominant >= 0.6; integrating plants separately.",
         "1.10 = the rule's IAE is 10% higher than the optimizer's; below 1.00 = the rule wins.",
         "Reliability = share of runs within 1% of the best IAE any optimizer found "
         "(true plant, same limits).",
         f"Main tables: tier T1 ({n_t1} plants), {bmax} evaluations, settings: {headline_used}.",
         ""]

    # ---------------------------------------------------------- A. ranking
    order = {}
    for variant in ("matched", "step"):
        d = sub(budget=bmax, variant=variant)
        if d.empty:
            continue
        opts_ = sorted(d.opt.unique(), key=lambda o: -gmean(d[d.opt == o].ratio))
        order[variant] = opts_
        L.append(f"=== A. Ranking, '{variant}': {VARIANT_TEXT[variant]} ===")
        hdr = (f"{'optimizer':<16}{'family':<12}{'evals':>7}"
               + "".join(f"{r:>11}" for r in STD_RULES) + f"{'all rules':>11}{'rule wins':>12}")
        if has_stab and variant == "matched":
            L.append("unstable = share of runs whose controller fails the Nyquist test on the "
                     "true plant.")
        hdr += f"{'reliab.':>9}" if variant == "matched" else f"{'true Ms':>9}"
        if has_stab:
            hdr += f"{'unstable':>10}"
        L.append(hdr)
        for o in opts_:
            do = d[d.opt == o]
            line = (f"{o:<16}{_fam(o):<12}{do.evals.median():>7.0f}"
                    + "".join(f"{gmean(do[do.rule == r].ratio):>11.2f}" for r in STD_RULES)
                    + f"{gmean(do.ratio):>11.2f}"
                    + f"{int((do.ratio < 0.98).sum()):>7d}/{len(do):<4d}")
            line += (f"{do.near.mean():>9.0%}" if variant == "matched"
                     else f"{do.Ms.median():>9.2f}")
            if has_stab:
                line += f"{1 - do.stable.mean():>10.1%}"
            L.append(line)
        if variant == "step":
            L.append(f"{'(rules: median true Ms)':<35}{'':>{11 * len(STD_RULES) + 23}}"
                     f"{rl[rl.tier == 'T1'].Ms.median():>9.2f}")
        L.append("'rule wins' = rule-plant pairs where the rule's IAE is more than 2% lower.")
        L.append("")
        L.append(f"  by plant type, all rules pooled ('{variant}'):")
        L.append(f"  {'optimizer':<16}" + "".join(f"{b[0]:>16}" for b in BINS))
        for o in opts_:
            do = d[d.opt == o]
            L.append(f"  {o:<16}" + "".join(
                f"{gmean(do[[_in_bin(t, lo, hi) for t in do.tau]].ratio):>16.2f}"
                for _, lo, hi in BINS))
        L.append("")
        L.append(f"  by algorithm family ('{variant}'):")
        for fam in sorted({_fam(o) for o in opts_}):
            sc = [gmean(d[d.opt == o].ratio) for o in opts_ if _fam(o) == fam]
            L.append(f"  {fam:<12}{len(sc):>3} optimizers   median {np.median(sc):.2f}   "
                     f"range {min(sc):.2f}-{max(sc):.2f}")
        L.append("")

    # ---------------------------------------------------------- B. budget sweep
    # population 30 at every budget, so the budgets are compared like for like
    gb = g[g.tier.eq("T1") & g.variant.eq("matched") & g.rule.isin(STD_RULES)]
    p30 = {o[:-4] for o in gb.opt.unique() if o.endswith("_p30")}
    d_sweep = pd.concat([
        gb[~gb.opt.str.contains("_") & (gb.budget.lt(bmax) | ~gb.opt.isin(p30))],
        gb[gb.opt.str.endswith("_p30")].assign(opt=lambda x: x.opt.str[:-4])])
    if len(budgets) > 1:
        d = d_sweep
        L.append("=== B. Budget sweep (T1, true plant, same Ms and noise gain) ===")
        L.append("Score and reliability at each budget. BO runs only at its own budget.")
        if p30:
            L.append("Population 30 at every budget (population 100 would leave one generation "
                     "at 100 evaluations).")
        def _final(o):
            do = d[d.opt == o]
            return gmean(do[do.budget == do.budget.max()].ratio)
        opts_ = sorted(d.opt.unique(), key=lambda o: -_final(o))
        L.append(f"{'optimizer':<16}" + "".join(f"{'score@' + str(b):>13}" for b in budgets)
                 + "".join(f"{'reliab@' + str(b):>13}" for b in budgets))
        table = {}
        for o in opts_:
            do = d[d.opt == o]
            sc = [gmean(do[do.budget == b].ratio) if (do.budget == b).any() else np.nan
                  for b in budgets]
            rel = [do[do.budget == b].near.mean() if (do.budget == b).any() else np.nan
                   for b in budgets]
            table[o] = sc
            L.append(f"{o:<16}" + "".join(f"{x:>13.2f}" if np.isfinite(x) else f"{'-':>13}"
                                          for x in sc)
                     + "".join(f"{x:>13.0%}" if np.isfinite(x) else f"{'-':>13}" for x in rel))
        tb = pd.DataFrame(table, index=budgets).T
        for b in budgets[:-1]:
            ok = tb[[b, bmax]].dropna()
            if len(ok) > 2:
                L.append(f"Rank correlation (Spearman) of scores, {b} vs {bmax} evaluations: "
                         f"{ok[b].rank().corr(ok[bmax].rank()):.2f}")
        L.append("")

    # ---------------------------------------------------------- C. tuned settings
    if tuned_info and g.tuned.any():
        test_plants = [p for p in rl[rl.tier == "T1"].plant.unique() if p not in TRAIN_IDS]
        L.append("=== C. Tuned settings (T1, true plant; settings searched on the "
                 f"{len(TRAIN_IDS)} training plants) ===")
        L.append(f"{'optimizer':<12}{'default':>9}{'tuned':>9}{'default*':>10}{'tuned*':>9}"
                 f"{'reliab. def':>13}{'reliab. tuned':>15}   chosen settings")
        rows_t = []
        for o, info in sorted(tuned_info.items(), key=lambda kv: kv[0]):
            dd = sub(budget=bmax, variant="matched", opt=o)
            dt = sub(budget=bmax, variant="matched", tuned=True, opt=o + "_tuned")
            if dd.empty or dt.empty:
                continue
            rows_t.append((o, gmean(dd.ratio), gmean(dt.ratio),
                           gmean(dd[dd.plant.isin(test_plants)].ratio),
                           gmean(dt[dt.plant.isin(test_plants)].ratio),
                           dd.near.mean(), dt.near.mean(),
                           "default" if info["cfg"] == 0 else json.dumps(info["params"])))
        for r in sorted(rows_t, key=lambda r: -r[2]):
            L.append(f"{r[0]:<12}{r[1]:>9.2f}{r[2]:>9.2f}{r[3]:>10.2f}{r[4]:>9.2f}"
                     f"{r[5]:>13.0%}{r[6]:>15.0%}   {r[7]}")
        L.append("* = scored only on T1 plants NOT used for the settings search.")
        L.append("")

    # ---------------------------------------------------------- D. fairness rules
    d = sub(budget=bmax, variant=None)
    de = [m for m in ("DE-matched", "DE-step", "DE-Ms-only", "DE-unconstrained")
          if (d.method == m).any()]
    if de:
        L.append("=== D. What each fairness rule changes (differential evolution, T1) ===")
        L.append("  true plant = same Ms and noise; step test = fitted model only; "
                 "Ms only = any noise gain; no limit = unconstrained")
        L.append(f"{'rule':<11}{'bin':<16}{'plants':>7}" + "".join(f"{LABELS[m]:>12}" for m in de))
        for rule in STD_RULES:
            for name, lo, hi in BINS + [("ALL", 0.0, 1.01)]:
                cols = []
                for m in de:
                    dm = d[(d.method == m) & (d.rule == rule)]
                    dm = dm[[_in_bin(t, lo, hi) for t in dm.tau]]
                    cols.append((len(dm), gmean(dm.ratio)))
                if cols[0][0]:
                    L.append(f"{rule:<11}{name:<16}{cols[0][0]:>7}"
                             + "".join(f"{c[1]:>12.2f}" for c in cols))
            L.append("")

    # ---------------------------------------------------------- E. validation
    if val is not None and "H" in g.columns:
        L.append("=== E. Validation: held-out scenario and measurement noise "
                 f"(T1, {bmax} evaluations) ===")
        L.append("Held-out: setpoint step (the controllers were tuned for a load step).")
        L.append("Noisy: tuning scenario with white measurement noise, 1% of the output scale.")
        L.append("u noise x = RMS control action caused by the noise, optimizer / rule "
                 "(median).")
        for variant in [v for v in ("matched", "step") if v in order]:
            d = sub(budget=bmax, variant=variant)
            L.append(f"  '{variant}':")
            L.append(f"  {'optimizer':<16}{'tuning':>9}{'held-out':>10}{'noisy':>9}"
                     f"{'u noise x':>11}")
            for o in order[variant]:
                do = d[d.opt == o]
                L.append(f"  {o:<16}{gmean(do.ratio):>9.2f}{gmean(do.rH / do.H):>10.2f}"
                         f"{gmean(do.rN / do.N):>9.2f}{np.nanmedian(do.U / do.rU):>11.2f}")
            L.append("")

    # ---------------------------------------------------------- F/G. T2 and T3
    def plant_section(tier, title):
        d = g[(g.tier == tier) & (g.budget == bmax) & (~g.tuned)
              & ~g.rule.isin(list(FIXED_TRACKS))]
        if d.empty:
            return
        L.append(f"=== {title} ({bmax} evaluations) ===")
        for pid in sorted(d.plant.unique()):
            L.append(pid)
            for rule in [r for r in RULES if ((rl.plant == pid) & (rl.rule == r)).any()]:
                rr = rl[(rl.plant == pid) & (rl.rule == rule)].iloc[0]
                L.append(f"  {rule:<10} rule IAE {rr.IAE:.4g}, Ms {rr.Ms:.2f}"
                         + ("" if rr.settled else "  (rule loop does not settle)"))
                for variant in ("matched", "step"):
                    dv = d[(d.plant == pid) & (d.rule == rule) & (d.variant == variant)]
                    if dv.empty:
                        continue
                    dv = dv.sort_values("ratio", ascending=False)
                    L.append(f"    {variant:<8} median over {len(dv)} optimizers "
                             f"{dv.ratio.median():.2f}; beat the rule: "
                             f"{int((dv.ratio > 1.02).sum())}; best: "
                             + ", ".join(f"{r.opt} {r.ratio:.2f}" for r in dv.head(4).itertuples())
                             + f"; worst: {dv.iloc[-1].opt} {dv.iloc[-1].ratio:.2f}")
            L.append("")

    fixed_frames = []
    # ---------------------------------------------------------- F. T2
    for tier_, title_ in (("T2", "F. Tier T2: hard linear plants"),
                          ("T3", "F2. Tier T3: unstable nonlinear benchmarks "
                                 "(ball and beam, maglev, pendulum)")):
        d2 = g[g.tier.eq(tier_) & g.budget.eq(bmax) & ~g.tuned & g.rule.isin(list(FIXED_TRACKS))]
        if not d2.empty:
            # reference = best SAFE controller (stable, within the Ms limit): an optimizer
            # that never finds a feasible controller returns an unstable one, which can
            # have a lower IAE and must not set the bar for the others
            rr_ = res[res.tier.eq(tier_) & res.variant.eq("matched")
                      & res.rule.isin(list(FIXED_TRACKS))]
            lim_ = rr_.rule.map(lambda r: FIXED_TRACKS[r][1])
            ok_ = (rr_.stable.eq(1.0) if has_stab else rr_.settled.astype(bool)) \
                & (rr_.Ms <= 1.05 * lim_)
            bk = rr_[ok_].groupby(["plant", "rule"]).IAE.min()
            d2 = d2.join(bk.rename("bestk"), on=["plant", "rule"])
            d2["eff"] = d2.bestk / d2.IAE
            lim = d2.rule.map(lambda r: FIXED_TRACKS[r][1])
            # safe = settles on the true plant in every seed and keeps the Ms limit there
            stable_ok = d2.stable.eq(1.0) if has_stab else d2.settled.eq(1.0)
            d2["safe"] = stable_ok & (d2.Ms <= 1.05 * lim)
            L.append(f"=== {title_} ({bmax} evaluations) ===")
            L.append("Optimizers are compared under FIXED limits (Ms <= 1.4 or <= 2.0; noise gain no")
            L.append("higher than AMIGO's), because on these plants a rule's own loop can be unstable.")
            L.append("Safe = the controller is stable on the TRUE plant (Nyquist test; settling if "
                     "not run)")
            L.append("and keeps the Ms limit there.")
            L.append("Efficiency = best IAE of any SAFE controller found with the true plant / this "
                 "optimizer's IAE,")
            L.append("over safe controllers only (1.00 = matches the best; 0.50 = twice the error).")
            L.append("Overall = mean over all cases of efficiency, counting an unsafe case as 0;")
            L.append("tables are sorted by it (an optimizer that is often unsafe cannot rank high).")
            d2["eff0"] = np.where(d2.safe, d2.eff, 0.0)
            fixed_frames.append(d2.copy())
            for variant in ("matched", "step"):
                dv = d2[d2.variant.eq(variant)]
                if dv.empty:
                    continue
                def _key(o):
                    do = dv[dv.opt == o]
                    return (-do.eff0.mean(), -do.safe.mean())
                opts_ = sorted(dv.opt.unique(), key=_key)
                L.append(f"  '{variant}': {'true plant' if variant == 'matched' else 'step-test model only'}")
                L.append(f"  {'optimizer':<16}{'family':<12}{'overall':>9}{'safe':>8}{'efficiency':>12}{'within 5%':>12}")
                for o in opts_:
                    do = dv[dv.opt == o]
                    ds = do[do.safe]
                    L.append(f"  {o:<16}{_fam(o):<12}{do.eff0.mean():>9.2f}{do.safe.mean():>8.0%}{gmean(ds.eff):>12.2f}"
                             f"{int((ds.eff >= 0.95).sum()):>7d}/{len(do):<4d}")
                L.append("")
            # where do optimizers fail? share of optimizers that are safe, per plant and limit
            dm = d2[d2.variant.eq("matched")]
            if not dm.empty:
                tracks = [t for t in FIXED_TRACKS if t in set(dm.rule)]
                L.append("  Safe share by case ('matched'; share of optimizers whose controller is safe):")
                L.append("  " + f"{'plant':<22}" + "".join(f"{t:>11}" for t in tracks))
                for pid in sorted(dm.plant.unique()):
                    cells = []
                    for t in tracks:
                        c = dm[dm.plant.eq(pid) & dm.rule.eq(t)]
                        cells.append(f"{c.safe.mean():>11.0%}" if not c.empty else f"{'-':>11}")
                    L.append(f"  {pid:<22}" + "".join(cells))
                L.append("")
            L.append(f"  Rules on {tier_}, against the best controller of the same type with Ms <= 2.0:")
            for pid in sorted(d2.plant.unique()):
                parts = []
                for rule in [r for r in RULES if r not in FIXED_TRACKS]:
                    rr = rl[rl.plant.eq(pid) & rl.rule.eq(rule)]
                    if rr.empty:
                        continue
                    rr = rr.iloc[0]
                    b_ = bk.get((pid, f"Ms2.0-{RULES[rule][0]}"), np.nan)
                    unstable = (not rr.stable) if (has_stab and pd.notna(rr.get("stable"))) \
                        else (not rr.settled)
                    if unstable:
                        st = "unstable"
                    elif rr.Ms > 2.0:
                        st = f"Ms {rr.Ms:.2f}"
                    else:
                        st = f"{rr.IAE / b_:.2f}x best" if np.isfinite(b_) else "-"
                    parts.append(f"{rule} {st}")
                step = d2[d2.plant.eq(pid) & d2.variant.eq("step")]
                ss = step[step.safe]
                info = (f"; step-test optimizers: {step.safe.mean():.0%} safe on the true plant"
                        + (f", safe ones reach {ss.eff.median():.2f} of the best" if not ss.empty else "")
                        if not step.empty else "")
                L.append(f"  {pid:<22}" + ", ".join(parts) + info)
            L.append("")

    plant_section("T3", "G. Tier T3: classic benchmark plants")

    # ---------------------------------------------------------- H. population 100
    if g.opt.str.endswith("_p30").any() or g.opt.str.endswith("_p100").any():
        p100_name = (lambda o: o) if g.opt.str.endswith("_p30").any() else (lambda o: o + "_p100")
        p30_name = (lambda o: o + "_p30") if g.opt.str.endswith("_p30").any() else (lambda o: o)
        L.append(f"=== H. Population 30 (this script's default) vs 100 (mealpy's default), "
                 f"T1, {bmax} evaluations ===")
        hdr = (f"{'optimizer':<16}{'family':<12}{'pop 30':>8}{'pop 100':>9}{'reliab 30':>11}"
               f"{'reliab 100':>12}{'step 30':>9}{'step 100':>10}")
        L.append(hdr)
        rows_h = []
        for o in POP_SENSITIVE:
            a30 = sub(budget=bmax, variant="matched", tuned=None, opt=p30_name(o))
            a100 = sub(budget=bmax, variant="matched", tuned=None, opt=p100_name(o))
            if a30.empty or a100.empty:
                continue
            s30 = sub(budget=bmax, variant="step", tuned=None, opt=p30_name(o))
            s100 = sub(budget=bmax, variant="step", tuned=None, opt=p100_name(o))
            rows_h.append((o, gmean(a30.ratio), gmean(a100.ratio), a30.near.mean(),
                           a100.near.mean(), gmean(s30.ratio), gmean(s100.ratio)))
        for r in sorted(rows_h, key=lambda r: -max(r[1], r[2])):
            L.append(f"{r[0]:<16}{_fam(r[0]):<12}{r[1]:>8.2f}{r[2]:>9.2f}{r[3]:>11.0%}"
                     f"{r[4]:>12.0%}{r[5]:>9.2f}{r[6]:>10.2f}")
        if rows_h:
            better = sum(r[2] > r[1] + 0.01 for r in rows_h)
            worse = sum(r[2] < r[1] - 0.01 for r in rows_h)
            L.append(f"Population 100 scores higher for {better}, lower for {worse}, about the same "
                     f"for {len(rows_h) - better - worse} of {len(rows_h)} optimizers.")
        L.append("")

    # ---------------------------------------------------------- checks
    tm = g[(g.variant == "matched") & (g.budget == bmax) & (g.opt != "BO") & g.tier.ne("T2")
           & ~g.rule.isin(list(FIXED_TRACKS))]
    if not tm.empty:
        top = tm.groupby(["plant", "rule"]).ratio.max()
        lost = top[top < 0.98]
        L.append(f"Check: on {len(lost)} rule-plant pairs (T1, T3) NO true-plant optimizer beat "
                 f"the rule (should be ~0; if not, raise the budget).")
        for (p, r), v in lost.sort_values().head(5).items():
            L.append(f"  {v:.2f}  {r} {p}")
    if has_stab:
        for tier in ("T1", "T3"):
            dm = res[res.tier.eq(tier) & res.variant.eq("matched") & res.budget.eq(bmax)]
            if not dm.empty:
                L.append(f"Stability ({tier}, true plant, {bmax} evaluations): "
                         f"{int((dm.stable == 0).sum())} of {len(dm)} optimizer controllers "
                         f"fail the Nyquist test; rules: "
                         f"{int((rl[rl.tier.eq(tier)].stable == False).sum())} of "  # noqa: E712
                         f"{int(rl.tier.eq(tier).sum())}.")
    sp = (g.mx / g.mn)
    sp = sp[g.budget.eq(bmax)]
    L.append(f"Seed spread >5% at {bmax} evaluations: {int((sp > 1.05).sum())} of {len(sp)} "
             "groups (mostly the less reliable optimizers).")
    L += ["",
          "Notes:",
          "- Ms is computed in continuous time on the linear(ized) loop incl. sensor; the",
          "  simulation is discrete. For the DC motor, Ms ignores friction and saturation.",
          "- T1 and T2 have no saturation; the DC motor has saturation and anti-windup.",
          "- T2 uses fixed limits, the main budget only and a horizon of at least 15 time",
          "  constants of the slowest mode; the unstable plant has no step test, so only",
          "  PID with the true plant is run (reference: pole-placement PID).",
          "- BO runs only at its own (low) budget; compare it in the budget sweep.",
          "- Default settings unless marked _tuned; tuned settings come from a random search",
          "  on the training plants (section C)."]
    text = "\n".join(L)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")
    # processed tables for make_figures.py (headline settings already applied)
    g.drop(columns=["inbin"], errors="ignore").to_csv(out / "aggregate.csv", index=False)
    if fixed_frames:
        pd.concat(fixed_frames).to_csv(out / "fixed_tracks.csv", index=False)
    if d_sweep is not None and len(d_sweep):
        d_sweep.to_csv(out / "budget_sweep.csv", index=False)
    rl.to_csv(out / "rules_scored.csv", index=False)
    try:
        _plots(out, g, order, sub, budgets, bmax, rl, tuned_info, val is not None, d_sweep)
    except Exception as exc:
        print(f"(plots skipped: {exc})")


def _plots(out, g, order, sub, budgets, bmax, rl, tuned_info, has_val, d_sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in COLORS.values()]
    saved = []

    if order:   # ranking
        nmax = max(len(v) for v in order.values())
        fig, axes = plt.subplots(1, len(order), figsize=(5.2 * len(order), 1.4 + 0.24 * nmax),
                                 squeeze=False)
        for ax, (variant, opts_) in zip(axes[0], order.items()):
            d = sub(budget=bmax, variant=variant)
            o_r = opts_[::-1]
            kw = (dict(orientation="horizontal") if "orientation" in
                  inspect.signature(ax.boxplot).parameters else dict(vert=False))
            bp = ax.boxplot([d[d.opt == o].ratio.values for o in o_r], showfliers=False,
                            patch_artist=True, widths=0.6, medianprops=dict(color="black"), **kw)
            for patch, o in zip(bp["boxes"], o_r):
                patch.set_facecolor(COLORS.get(_fam(o), "#999999"))
                patch.set_alpha(0.75)
            ax.set_yticks(range(1, len(o_r) + 1), o_r, fontsize=8)
            ax.axvline(1.0, color="black", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("rule IAE / optimizer IAE  (>1: optimizer better)", fontsize=8)
            ax.set_title("optimizer sees true plant" if variant == "matched"
                         else "optimizer sees step-test model only", fontsize=10)
        fig.legend(handles, list(COLORS), fontsize=8, loc="lower center", ncol=4, frameon=False)
        fig.suptitle(f"Tier T1, all rules pooled, {bmax} evaluations; same Ms and noise gain "
                     "as the rule", fontsize=10)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / "ranking.png", dpi=150)
        plt.close(fig)
        saved.append("ranking.png")

    d = d_sweep
    if len(budgets) > 1 and not d.empty:   # budget sweep
        fig, ax = plt.subplots(figsize=(8, 7))
        for o in d.opt.unique():
            do = d[d.opt == o]
            bs = sorted(do.budget.unique())
            ys = [gmean(do[do.budget == b].ratio) for b in bs]
            ax.plot(bs, ys, "-o", ms=3, lw=1, color=COLORS.get(_fam(o), "#999999"), alpha=0.8)
            ax.annotate(o, (bs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=6, va="center")
        ax.axhline(1.0, color="black", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.set_xlabel("evaluations per run")
        ax.set_ylabel("score: rule IAE / optimizer IAE (>1: optimizer better)")
        ax.set_title("Tier T1, true plant, same Ms and noise gain", fontsize=10)
        ax.legend(handles, list(COLORS), fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "budget.png", dpi=150)
        plt.close(fig)
        saved.append("budget.png")

    if tuned_info and g.tuned.any():   # tuned vs default
        rows = []
        for o in tuned_info:
            dd = sub(budget=bmax, variant="matched", opt=o)
            dt = sub(budget=bmax, variant="matched", tuned=True, opt=o + "_tuned")
            if not dd.empty and not dt.empty:
                rows.append((o, gmean(dd.ratio), gmean(dt.ratio)))
        rows.sort(key=lambda r: r[2])
        if rows:
            fig, ax = plt.subplots(figsize=(7, 0.8 + 0.3 * len(rows)))
            for i, (o, a, b) in enumerate(rows):
                ax.plot([a, b], [i, i], color="gray", lw=1)
                ax.plot(a, i, "o", color="#999999", ms=5)
                ax.plot(b, i, "o", color=COLORS.get(_fam(o), "#333333"), ms=6)
            ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
            ax.axvline(1.0, color="black", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("score (grey: default settings, colour: tuned settings)", fontsize=8)
            ax.set_title(f"Tier T1, true plant, {bmax} evaluations", fontsize=10)
            fig.tight_layout()
            fig.savefig(out / "tuned.png", dpi=150)
            plt.close(fig)
            saved.append("tuned.png")

    if has_val and "matched" in order:   # held-out and noise
        d = sub(budget=bmax, variant="matched")
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
        for ax, (col, rcol, lab) in zip(axes, [("H", "rH", "held-out scenario score"),
                                               ("N", "rN", "score with measurement noise")]):
            for o in d.opt.unique():
                do = d[d.opt == o]
                x, y = gmean(do.ratio), gmean(do[rcol] / do[col])
                ax.plot(x, y, "o", color=COLORS.get(_fam(o), "#999999"), ms=5)
                ax.annotate(o, (x, y), xytext=(3, 2), textcoords="offset points", fontsize=6)
            lim = ax.get_xlim()
            ax.plot(lim, lim, color="gray", lw=0.6, ls=":")
            ax.axhline(1.0, color="black", lw=0.6)
            ax.axvline(1.0, color="black", lw=0.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("score on the tuning scenario")
            ax.set_ylabel(lab)
        axes[0].legend(handles, list(COLORS), fontsize=8, loc="lower right")
        fig.suptitle(f"Tier T1, true plant, {bmax} evaluations: does the ranking hold up?",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "validation.png", dpi=150)
        plt.close(fig)
        saved.append("validation.png")

    dd = g[(g.tier == "T1") & (g.budget == bmax) & (g.opt == "DE")]
    if not dd.empty:   # fairness rules
        style = {"unconstrained": ("o", 10), "Ms-only": ("^", 10), "matched": ("s", 12),
                 "step": ("D", 12)}
        fig, axes = plt.subplots(1, len(STD_RULES), figsize=(4.4 * len(STD_RULES), 3.8),
                                 sharey=True)
        for ax, rule in zip(axes, STD_RULES):
            for v in ("unconstrained", "Ms-only", "step", "matched"):
                dv = dd[(dd.rule == rule) & (dd.variant == v) & np.isfinite(dd.tau)]
                if not dv.empty:
                    ax.scatter(dv.tau, dv.ratio, s=style[v][1], marker=style[v][0],
                               label=f"vs DE, {LABELS['DE-' + v]}")
            ax.axhline(1.0, color="gray", lw=0.8)
            for x in (0.2, 0.6):
                ax.axvline(x, color="gray", lw=0.6, ls=":")
            ax.set_yscale("log")
            ax.set_title(rule)
            ax.set_xlabel("normalized dead time tau = L/(L+T)")
        axes[0].set_ylabel("rule IAE / DE IAE (log scale)")
        axes[0].legend(fontsize=8)
        fig.suptitle("Tier T1 without the integrating plants (P6)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fairness_rules.png", dpi=150)
        plt.close(fig)
        saved.append("fairness_rules.png")
    print("\nSaved summary.txt, " + ", ".join(saved) + f" in {out}")


# =================================================================== CLI ===

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="pidbench_results", help="results folder (resumable)")
    ap.add_argument("--tiers", default="T1,T2,T3",
                    help="T1 (test batch), T2 (hard linear), T3 (AVR, DC motor)")
    ap.add_argument("--quick", action="store_true", help="23-plant subset for a smoke test")
    ap.add_argument("--optimizers", default="all",
                    help="'all', 'core' (" + ",".join(CORE) + "), names, or a mix, e.g. core,JADE")
    ap.add_argument("--variants", default="matched,step",
                    help="comma list from: " + ", ".join(VARIANTS))
    ap.add_argument("--budgets", default="100,500,5000",
                    help="evaluations per optimizer run; the largest is the main budget")
    ap.add_argument("--bo-budget", type=int, default=100,
                    help="evaluations for Bayesian optimization (it scales cubically)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-ablation", action="store_true",
                    help="skip the extra DE-Ms-only and DE-unconstrained runs")
    ap.add_argument("--no-tune", action="store_true", help="skip the tuned-settings study")
    ap.add_argument("--tune-configs", type=int, default=12,
                    help="settings tried per optimizer in the tuned-settings study")
    ap.add_argument("--no-validate", action="store_true",
                    help="skip held-out and noise validation")
    ap.add_argument("--no-stability", action="store_true",
                    help="skip the Nyquist stability check of every controller")
    ap.add_argument("--no-pop100", action="store_true",
                    help="skip the population-100 reruns")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--report", action="store_true",
                    help="only (re)build the report from the results folder")
    ap.add_argument("--headline", choices=["library", "pop30"], default="library",
                    help="settings for the main tables: library defaults (population 100) "
                         "or this script's population 30")
    ap.add_argument("--list", action="store_true", help="list optimizers and plants, then exit")
    args = ap.parse_args()
    if args.list:
        print("Optimizers:")
        for o in OPT_NAMES:
            print(f"  {o:<16}{FAMILY[o]}{'' if o not in MEALPY else '  (mealpy)'}"
                  f"{'  [settings tuned]' if o in TUNE_SPACE else ''}")
        print("Plants:")
        for s in all_specs():
            print(f"  {s['id']}")
        return
    if args.report:
        report(args.out, args.headline)
        return
    run(args)


if __name__ == "__main__":
    main()
