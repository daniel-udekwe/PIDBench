#!/usr/bin/env python3
"""Conceptual figures for the PIDBench paper, computed with the benchmark's own
plants, simulator, rules and DE (no results files needed).

    python make_concept_figures.py --out paper

Writes paper/figures/fig_loopshape, fig_landscape, fig_tradeoff, fig_suite (.pdf/.png).
Needs pidbench_full.py and make_figures.py in the same folder. Takes a few minutes.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as P
import make_figures as MF     # shared style (rcParams, palette, save())

SLOT, INK, INK2 = MF.SLOT, MF.INK, MF.INK2
N = P.N_FILTER
BUDGET = 3000


def plant(pid):
    return P.build(next(s for s in P.all_specs(("T1",)) if s["id"] == pid))


def C_of(w, Kp, Ki, Kd):
    s = 1j * w
    Tf = Kd / (Kp * N) if Kd > 0 else 0.0
    return Kp + Ki / s + (Kd * s / (Tf * s + 1.0) if Kd > 0 else 0.0)


def rule_gains(pl, name):
    return P.RULES[name][1](pl)


def de(pl, track, ms, noise, seed=1, budget=BUDGET):
    Kp, Ki, Kd, _ = P.run_de(pl, track, ms, seed, budget, noise)
    return Kp, Ki, Kd


def iae(pl, g):
    return float(P.simulate(pl, *g)[0][0])


# --------------------------------------------------------------- figure 1 --
def fig_loopshape(out):
    """Nyquist curve with Ms circles, |S| and |C| for one plant and four controllers."""
    pl = plant("T1/P7 T=1,L1=0.1")
    rule = rule_gains(pl, "AMIGO-PID")
    ms_r = float(P.max_sensitivity(pl, *rule)[0])
    kn_r = float(P.noise_gain(rule[0], rule[2]))
    cands = [("AMIGO-PID", rule, INK, "--"),
             ("DE, matched $M_s$ and noise gain", de(pl, "PID", ms_r, kn_r), SLOT[0], "-"),
             ("DE, matched $M_s$ only", de(pl, "PID", ms_r, None), SLOT[1], "-"),
             ("DE, no limits", de(pl, "PID", None, None), SLOT[7], "-")]
    num, den, dl = pl["tf"]
    Gf = lambda w: np.polyval(num, 1j * w) / np.polyval(den, 1j * w) * np.exp(-dl * 1j * w)
    w = np.logspace(-2, 4, 6000)
    G = Gf(w)

    fig, ax = plt.subplots(1, 3, figsize=(MF.COL2, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1, 1]))
    a = ax[0]
    th = np.linspace(0, 2 * np.pi, 300)
    a.plot(-1 + np.cos(th) / ms_r, np.sin(th) / ms_r, color=INK2, lw=0.8)
    a.plot(-1 + np.cos(th) / 2.0, np.sin(th) / 2.0, color=INK2, lw=0.7, ls=":")
    a.annotate(f"$M_s={ms_r:.2f}$", (-1 - 0.6 / ms_r, 0.8 / ms_r), (-2.5, 0.8), fontsize=6.3,
               color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    a.annotate("$M_s=2$", (-1 + 0.1, -0.49), (0.05, -1.75), fontsize=6.3, color=INK2,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    a.plot([-1], [0], "+", color=INK, ms=7, mew=1.2)
    wn = np.logspace(-2, 2.2, 4000)
    for lab, g, c, ls in cands:
        Lw = C_of(wn, *g) * Gf(wn)
        a.plot(Lw.real, Lw.imag, color=c, ls=ls, lw=1.1)
    a.set_xlim(-2.6, 1.2); a.set_ylim(-2.6, 1.2); a.set_aspect("equal")
    a.set_xlabel("Re $L(i\\omega)$"); a.set_ylabel("Im $L(i\\omega)$")
    a.set_title("Nyquist curves", loc="left")

    a = ax[1]
    for lab, g, c, ls in cands:
        S = 1.0 / (1.0 + C_of(w, *g) * G)
        a.loglog(w, np.abs(S), color=c, ls=ls, lw=1.1)
    a.axhline(ms_r, color=INK2, lw=0.7)
    a.text(1.2e-2, ms_r * 1.2, "$M_s$ of AMIGO-PID", fontsize=6.3, color=INK2)
    a.set_ylim(0.03, 6); a.set_xlim(1e-2, 1e3)
    a.minorticks_off()
    a.set_xlabel("Frequency $\\omega$"); a.set_ylabel("$|S(i\\omega)|$")
    a.set_title("Sensitivity", loc="left")

    a = ax[2]
    for lab, g, c, ls in cands:
        a.loglog(w, np.abs(C_of(w, *g)), color=c, ls=ls, lw=1.1)
    a.axhline(kn_r, color=INK2, lw=0.7)
    a.text(1e4, kn_r * 0.6, "noise gain of\nAMIGO-PID", fontsize=6.3, color=INK2, ha="right", va="top")
    a.set_xlim(1e-2, 1e4)
    a.minorticks_off()
    a.set_xlabel("Frequency $\\omega$"); a.set_ylabel("$|C(i\\omega)|$")
    a.set_title("Controller gain", loc="left")

    handles = [Line2D([], [], color=c, ls=ls, lw=1.2) for _, _, c, ls in cands]
    labels = []
    for lab, g, _, _ in cands:
        labels.append(f"{lab}\nIAE {iae(pl, g):.3f}, $M_s$ {float(P.max_sensitivity(pl, *g)[0]):.2f}, "
                      f"noise gain {float(P.noise_gain(g[0], g[2])):.0f}")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=6.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    MF.save(fig, out / "figures", "fig_loopshape")


# --------------------------------------------------------------- figure 2 --
def fig_landscape(out):
    """log IAE over the PI gain plane with the Ms and noise-gain constraints."""
    pl = plant("T1/P1 T=1")
    kp0, ki0, _ = rule_gains(pl, "AMIGO-PI")
    ms_r = float(P.max_sensitivity(pl, kp0, ki0, 0.0)[0])
    lkp = np.linspace(np.log10(kp0) - 1.0, np.log10(kp0) + 0.9, 140)
    lki = np.linspace(np.log10(ki0) - 1.2, np.log10(ki0) + 0.9, 140)
    KP, KI = np.meshgrid(10 ** lkp, 10 ** lki)
    kp, ki = KP.ravel(), KI.ravel()
    J, _ = P.simulate(pl, kp, ki, np.zeros_like(kp))
    ms = P.max_sensitivity(pl, kp, ki, np.zeros_like(kp))
    st = np.array([P.nyquist_stable(pl, x, y, 0.0)[0] for x, y in zip(kp, ki)])
    Z = np.log10(np.where(st, J, np.nan)).reshape(KP.shape)
    MS = np.where(st, ms, np.nan).reshape(KP.shape)

    g_m = de(pl, "PI", ms_r, kp0)
    g_ms = de(pl, "PI", 2.0, None)
    g_f = de(pl, "PI", None, None)
    simc = rule_gains(pl, "SIMC-PI")

    fig, a = plt.subplots(figsize=(MF.COL1, 3.3))
    vmin, vmax = np.nanpercentile(Z, 1), np.nanpercentile(Z, 95)
    im = a.pcolormesh(KP, KI, Z, cmap=MF.CMAP_SEQ.reversed(), vmin=vmin, vmax=vmax, shading="auto",
                      rasterized=True)
    U = np.isnan(Z).astype(float)
    a.contourf(KP, KI, U, levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=2)
    a.contour(KP, KI, U, levels=[0.5], colors=INK2, linewidths=0.6)
    a.contour(KP, KI, MS, levels=[ms_r], colors=INK, linestyles="-", linewidths=1.0)
    a.contour(KP, KI, MS, levels=[2.0], colors=INK, linestyles=":", linewidths=1.1)
    a.axvline(kp0, color=SLOT[7], lw=1.0, ls="--")
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    a.text(kp0 * 1.06, KI.min() * 1.6, "$k_p = k_p^{\\mathrm{AMIGO}}$\n(noise-gain limit)", color=SLOT[7],
           fontsize=6.2, bbox=box)
    a.text(KP.min() * 1.15, ki0 * 0.72, f"$M_s={ms_r:.2f}$", fontsize=6.2, bbox=box)
    a.text(KP.min() * 2.5, ki0 * 2.6, "$M_s=2$", fontsize=6.2, bbox=box)
    a.text(KP.min() * 1.15, KI.max() * 0.62, "unstable", fontsize=6.4, bbox=box)
    pts = [("AMIGO-PI", (kp0, ki0), "o", "none", 9), ("SIMC-PI", simc[:2], "s", "white", 5),
           ("DE, matched $M_s$ and noise gain", g_m[:2], "*", SLOT[0], 6.5),
           ("DE, $M_s\\leq 2$ only", g_ms[:2], "D", SLOT[1], 5),
           ("DE, no limits", g_f[:2], "X", SLOT[7], 5.5)]
    for lab, (x, y), m, fc, sz in pts:
        a.plot(x, y, m, mfc=fc, mec=INK, ms=sz, mew=0.9, zorder=5, label=lab, ls="none")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(KP.min(), KP.max()); a.set_ylim(KI.min(), KI.max())
    a.set_xlabel("Proportional gain $k_p$"); a.set_ylabel("Integral gain $k_i$")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, pad=0.02, fraction=0.05)
    cb.set_label("$\\log_{10}$ IAE, unit load step"); cb.outline.set_visible(False)
    a.legend(loc="upper center", bbox_to_anchor=(0.55, -0.17), ncol=2, fontsize=6.0,
             handletextpad=0.3, columnspacing=0.8)
    a.set_title("PI control of $e^{-s}/(s+1)$", loc="left", fontsize=7.5)
    fig.tight_layout()
    MF.save(fig, out / "figures", "fig_landscape")


# --------------------------------------------------------------- figure 3 --
def fig_tradeoff(out):
    """Minimum IAE as a function of the Ms limit (PI, and PID with AMIGO-PID's noise
    gain), with the rules at their own Ms."""
    plants = [("T1/P1 T=10", "Lag-dominant: $e^{-s}/(10s+1)$"),
              ("T1/P1 T=1", "Balanced: $e^{-s}/(s+1)$"),
              ("T1/P1 T=0.1", "Delay-dominant: $e^{-s}/(0.1s+1)$")]
    levels = np.array([1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2])
    fig, ax = plt.subplots(1, 3, figsize=(MF.COL2, 2.25))
    for a, (pid, title) in zip(ax, plants):
        pl = plant(pid)
        rid = rule_gains(pl, "AMIGO-PID")
        kn = float(P.noise_gain(rid[0], rid[2]))
        def front(track, noise):
            # best of three seeds; the optimum cannot increase as the Ms limit is relaxed,
            # so take the running minimum over the levels
            v = [min(iae(pl, de(pl, track, m, noise, seed=k, budget=5000)) for k in (1, 2, 3))
                 for m in levels]
            return np.minimum.accumulate(v)
        pi_front = front("PI", None)
        pid_front = front("PID", kn)
        pid_free = front("PID", None)
        a.plot(levels, pi_front, "-o", color=SLOT[0], ms=3, label="Optimal PI (no noise limit)")
        a.plot(levels, pid_front, "-o", color=SLOT[1], ms=3, label="Optimal PID, AMIGO-PID noise gain")
        a.plot(levels, pid_free, "--", color=SLOT[1], lw=1.0, label="Optimal PID, no noise limit")
        for nm, m, c in (("SIMC-PI", "s", SLOT[0]), ("AMIGO-PI", "o", SLOT[0]), ("AMIGO-PID", "D", SLOT[1])):
            g = rule_gains(pl, nm)
            a.plot(float(P.max_sensitivity(pl, *g)[0]), iae(pl, g), m, mfc="white", mec=c, mew=1.1, ms=5.5,
                   ls="none", label=nm)
        a.set_yscale("log"); a.set_title(title, loc="left", fontsize=7.5)
        a.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
        a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("$M_s$ limit")
    ax[0].set_ylabel("IAE, unit load step")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02), fontsize=6.3,
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    MF.save(fig, out / "figures", "fig_tradeoff")


# --------------------------------------------------------------- figure 4 --
def fig_suite(out):
    """The T1 batch: normalized delay by family, and normalized step responses."""
    specs = P.all_specs(("T1",))
    fams = [f"P{i}" for i in range(1, 10)]
    names = {"P1": "FOTD", "P2": "2nd-order + delay", "P3": "3rd-order lag", "P4": "equal lags",
             "P5": "spread lags", "P6": "integrating", "P7": "two lags + delay",
             "P8": "RHP zero", "P9": "lag + damped pair"}
    fig, ax = plt.subplots(1, 2, figsize=(MF.COL2, 2.5), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    a = ax[0]
    rng = np.random.default_rng(0)
    for b, (lab, lo, hi) in enumerate(MF.BINS):
        a.axvspan(lo, min(hi, 1.0), color=["#f3f8fe", "#ffffff", "#fff7f2"][b], zorder=0)
        a.text((lo + min(hi, 1.0)) / 2, 9.75, lab, ha="center", fontsize=6.3, color=INK2)
    for i, f in enumerate(fams):
        fs = [s for s in specs if s["family"] == f]
        for s in fs:
            pl = P.build(s)
            if pl["integrating"]:
                a.plot(1.03 + 0.03 * rng.random(), 9 - i, "o", color=SLOT[2], ms=3.2, alpha=0.9)
            else:
                a.plot(pl["tau"], 9 - i + 0.18 * (rng.random() - 0.5), "o", color=SLOT[0], ms=3.2, alpha=0.75)
    a.set_yticks(range(9, 0, -1)); a.set_yticklabels([f"{f} {names[f]}" for f in fams], fontsize=6.3)
    a.set_xlim(-0.02, 1.1); a.set_ylim(0.4, 10.2)
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.text(1.045, 8.35, "integ.", ha="center", fontsize=5.8, color=SLOT[2])
    a.set_xlabel("Normalized delay $\\tau = L/(L+T)$ of the step-test model")
    a.grid(axis="y", visible=False)
    a.set_title("134 test-batch models", loc="left")

    a = ax[1]
    pick = [("T1/P1 T=10", SLOT[0]), ("T1/P2 T=1", SLOT[1]), ("T1/P4 n=8", SLOT[2]),
            ("T1/P8 a=1.0", SLOT[3]), ("T1/P9 T=1.0", SLOT[4]), ("T1/P1 T=0.1", SLOT[6])]
    ids = {s["id"] for s in specs}
    for pid, c in pick:
        if pid not in ids:
            continue
        s = next(x for x in specs if x["id"] == pid)
        num, den, delay = s["num"], s["den"], s.get("delay", 0.0)
        pl = P.build(s)
        scale = pl["L"] + pl["T"]
        t = np.linspace(0, 6 * scale, 1500)
        _, y = signal.step(signal.lti(num, den), T=t)
        y = np.interp(t - delay, t, y, left=0.0)
        a.plot(t / scale, y / pl["K"], color=c, lw=1.2, label=pid.split("/")[1])
    a.set_xlabel("Time $t/(L+T)$"); a.set_ylabel("Step response $y/K$")
    a.set_xlim(0, 6)
    a.legend(fontsize=6.2, loc="lower right")
    a.set_title("Normalized step responses", loc="left")
    fig.tight_layout()
    MF.save(fig, out / "figures", "fig_suite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for f in (fig_suite, fig_loopshape, fig_landscape, fig_tradeoff):
        if a.only and f.__name__ not in a.only:
            continue
        print("making", f.__name__, flush=True)
        f(out)


if __name__ == "__main__":
    main()
