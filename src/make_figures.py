"""Figures and LaTeX tables for the PIDBench paper.

Reads the files that  pidbench_full.py --report  writes (version 1.0 or later):
aggregate.csv, fixed_tracks.csv, budget_sweep.csv, rules_scored.csv, results.csv,
and optionally garp_check.csv (from garp_check.py). Writes PDF + PNG figures to
<out>/figures and complete LaTeX table environments to <out>/tables.

    python make_figures.py                       # reads ./pidbench_results, writes ./paper
    python make_figures.py --res RESULTS --out PAPER_DIR

Every figure is static (print), light background, one shared palette:
categorical slots blue / orange / aqua / yellow / magenta / green / violet / red, a
blue-red diverging scale with a grey midpoint at 1.0 (rule = optimizer), and a single
blue sequential scale.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------ style ---
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RULE_INK = "#191919"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_LO = ["#a3251f", "#ec4647", "#f5a3a3"]     # red arm (rule better)
DIV_HI = ["#9dc8f7", "#257de0", "#0e3d7e"]     # blue arm (optimizer better)
MID = "#efefef"
CMAP_DIV = LinearSegmentedColormap.from_list("div", DIV_LO + [MID] + DIV_HI)
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", SEQ)
FAMILY_COLOR = {"DE variant": SLOT[0], "Pre-2014": SLOT[1], "2014+": SLOT[2]}
COL1, COL2 = 3.45, 7.16          # inches: one column, full width (CAS double column)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
})

FAMILY = {"DE variant": "DE variant", "pre-2014": "Pre-2014", "2014+": "2014+"}
STD_RULES = ["SIMC-PI", "AMIGO-PI", "AMIGO-PID"]
BINS = [("Lag-dominant", 0.0, 0.2), ("Balanced", 0.2, 0.6), ("Delay-dominant", 0.6, 1.01)]
HIGHLIGHT = ["LSHADEcnEpSin", "DE", "CMA", "PSO", "MPA", "GWO", "Cuckoo", "Bat"]
HCOLOR = {o: SLOT[i] for i, o in enumerate(HIGHLIGHT)}     # colour follows the optimizer


def gmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if x.size else np.nan


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("  wrote", name)


def bin_of(tau):
    if not np.isfinite(tau):
        return "Integrating"
    for name, lo, hi in BINS:
        if lo <= tau < hi:
            return name
    return "Delay-dominant"


# ------------------------------------------------------------------- data ---
class Data:
    def __init__(self, res_dir):
        r = Path(res_dir)
        self.dir = r
        self.g = pd.read_csv(r / "aggregate.csv")
        self.g["opt"] = self.g.method.str.split("-", n=1).str[0]
        self.g["variant"] = self.g.method.str.split("-", n=1).str[1]
        self.g["tuned"] = self.g.opt.str.contains("_")
        self.bmax = int(self.g.budget.max())
        # strict, per-seed safety from reanalysis.py if available
        fx = r / "fixed_tracks_strict.csv"
        fx = fx if fx.exists() else r / "fixed_tracks.csv"
        self.fixed = pd.read_csv(fx) if fx.exists() else None
        if self.fixed is not None:
            print("  T2/T3 safety from", fx.name)
        self.sweep = pd.read_csv(r / "budget_sweep.csv") if (r / "budget_sweep.csv").exists() else None
        self.rules = pd.read_csv(r / "rules_scored.csv")
        self.fam = {}
        try:
            import pidbench_full as pb
            self.fam = {o: FAMILY.get(v, v) for o, v in pb.FAMILY.items()}
        except Exception:
            pass

    def t1(self, variant="matched", budget=None, tuned=False, data=None):
        d = self.g if data is None else data
        m = d.tier.eq("T1") & d.rule.isin(STD_RULES) & d.variant.eq(variant)
        m &= d.budget.eq(budget if budget is not None else self.bmax)
        if tuned is not None and "tuned" in d:
            m &= d.tuned.eq(tuned)
        return d[m]

    def family(self, o):
        return self.fam.get(o, "Pre-2014")


def boot_ci(df, n=2000, seed=0):
    """95% bootstrap interval of the geometric-mean ratio over plants (resampling plants,
    keeping each plant's rules together)."""
    rng = np.random.default_rng(seed)
    plants = df.plant.unique()
    lr = df.groupby("plant").ratio.apply(lambda v: np.log(v.clip(lower=1e-9)).values)
    arrs = [lr[p] for p in plants]
    k = len(plants)
    out = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, k, k)
        out[b] = np.exp(np.mean(np.concatenate([arrs[i] for i in idx])))
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- figures ---
def fig_ranking(D, out):
    """Dot plot: pooled score of every optimizer, true plant vs step test, with 95% CIs."""
    tp, st = D.t1("matched"), D.t1("step")
    opts = [o for o in tp.opt.unique() if o != "BO"]
    rows = []
    for o in opts:
        a, b = tp[tp.opt.eq(o)], st[st.opt.eq(o)]
        rows.append(dict(opt=o, s=gmean(a.ratio), ci=boot_ci(a), s2=gmean(b.ratio) if len(b) else np.nan,
                         ci2=boot_ci(b) if len(b) else (np.nan, np.nan),
                         rel=a.near.mean() if "near" in a else np.nan))
    R = pd.DataFrame(rows).sort_values("s")
    h = max(2.4, 0.135 * len(R) + 0.6)
    fig, ax = plt.subplots(figsize=(COL1, h))
    y = np.arange(len(R))
    ax.axvline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.hlines(y + 0.17, [c[0] for c in R.ci], [c[1] for c in R.ci], color=SLOT[0], lw=1.0, zorder=2)
    ax.hlines(y - 0.17, [c[0] for c in R.ci2], [c[1] for c in R.ci2], color=SLOT[1], lw=1.0, zorder=2)
    ax.scatter(R.s, y + 0.17, s=14, color=SLOT[0], edgecolor="white", linewidth=0.5, zorder=3,
               label="True plant")
    ax.scatter(R.s2, y - 0.17, s=14, color=SLOT[1], edgecolor="white", linewidth=0.5, zorder=3,
               marker="D", label="Step-test model")
    ax.set_yticks(y)
    ax.set_yticklabels(R.opt, fontsize=6.3, color=INK)
    ax.set_ylim(-0.7, len(R) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score vs. rules  (rule IAE / optimizer IAE, geometric mean)")
    ax.text(1.0, len(R) - 0.2, " rules", color=INK2, fontsize=6.5, va="bottom", ha="left")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    save(fig, out, "fig_ranking")
    return R


def fig_cd(D, out):
    """Critical-difference diagram (Friedman + Nemenyi) over T1 rule-plant pairs."""
    from scipy import stats
    tp = D.t1("matched")
    tp = tp[tp.opt.ne("BO")]
    M = tp.pivot_table(index=["plant", "rule"], columns="opt", values="IAE")
    M = M.dropna(axis=0)
    k, n = M.shape[1], M.shape[0]
    ranks = M.rank(axis=1, method="average").mean().sort_values()
    chi = stats.friedmanchisquare(*[M[c].values for c in M.columns])
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    fig, ax = plt.subplots(figsize=(COL2, 3.3))
    ax.set_xlim(1, k)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([1, k], [0.86, 0.86], color=AXIS, lw=0.8)
    for t in range(1, k + 1, 2):
        ax.plot([t, t], [0.86, 0.885], color=AXIS, lw=0.6)
        ax.text(t, 0.90, str(t), ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax.text(1, 0.98, "Mean rank (1 = lowest IAE)", fontsize=6.8, color=INK2, va="bottom")
    # CD bar
    ax.plot([k - cd, k], [0.98, 0.98], color=INK, lw=1.2)
    ax.text(k - cd / 2, 1.0, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    names = list(ranks.index)
    half = (len(names) + 1) // 2
    left, right = names[:half], names[half:]
    yl = np.linspace(0.62, 0.02, len(left))
    yr = np.linspace(0.62, 0.02, len(right))
    for nm, yy in zip(left, yl):
        r = ranks[nm]
        ax.plot([r, r], [0.86, yy], color=AXIS, lw=0.5)
        ax.plot([r, 0.6], [yy, yy], color=AXIS, lw=0.5)
        ax.text(0.5, yy, f"{nm}  {r:.1f}", ha="right", va="center", fontsize=6.0,
                color=FAMILY_COLOR.get(D.family(nm), INK) if False else INK)
    for nm, yy in zip(right, yr):
        r = ranks[nm]
        ax.plot([r, r], [0.86, yy], color=AXIS, lw=0.5)
        ax.plot([r, k + 0.4], [yy, yy], color=AXIS, lw=0.5)
        ax.text(k + 0.5, yy, f"{r:.1f}  {nm}", ha="left", va="center", fontsize=6.0)
    # cliques: maximal groups whose rank span < CD
    r = ranks.values
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for c, (a, b) in enumerate(cliques):
        yy = 0.835 - 0.024 * (c % 8)
        ax.plot([r[a] - 0.05, r[b] + 0.05], [yy, yy], color=SLOT[0], lw=2.0, solid_capstyle="round")
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, out, "fig_cd")
    return dict(k=k, n=n, cd=cd, chi=chi.statistic, p=chi.pvalue, ranks=ranks)


def fig_bins(D, out, order):
    """Heatmap: score by plant type (true plant), diverging at 1.0."""
    tp = D.t1("matched").copy()
    tp["bin"] = [bin_of(t) for t in tp.tau]
    cols = [b[0] for b in BINS] + ["Integrating"]
    M = pd.DataFrame({c: tp[tp.bin.eq(c)].groupby("opt").ratio.apply(gmean) for c in cols})
    M = M.loc[[o for o in order if o in M.index]]
    st = D.t1("step").copy()
    st["bin"] = [bin_of(t) for t in st.tau]
    M2 = pd.DataFrame({c: st[st.bin.eq(c)].groupby("opt").ratio.apply(gmean) for c in cols})
    M2 = M2.reindex(M.index)
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 0.135 * len(M) + 1.0), sharey=True)
    norm = TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=1.5)
    for ax, mat, title in ((axes[0], M, "True plant"), (axes[1], M2, "Step-test model")):
        im = ax.imshow(mat.values, aspect="auto", cmap=CMAP_DIV, norm=norm)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["Lag", "Bal.", "Delay", "Integ."], fontsize=6.3)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=7, color=INK, pad=14)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if np.isfinite(v):
                    dark = abs(v - 1) > 0.28
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.8,
                            color="white" if dark else INK)
    axes[0].set_yticks(range(len(M)))
    axes[0].set_yticklabels(M.index, fontsize=6.0, color=INK)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.025, pad=0.02, aspect=40)
    cb.set_label("Score (< 1: rule better, > 1: optimizer better)", fontsize=6.5, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig_bins")


def fig_profiles(D, out):
    """Performance profiles (Dolan-More) on T1, true plant, matched limits."""
    tp = D.t1("matched")
    tp = tp[tp.opt.ne("BO")]
    best = tp.groupby(["plant", "rule"]).IAE.min().rename("b")
    tp = tp.join(best, on=["plant", "rule"])
    tp["r"] = tp.IAE / tp.b
    taus = np.logspace(0, np.log10(2.0), 300)
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    shown = [o for o in HIGHLIGHT if o in set(tp.opt)]
    for i, o in enumerate(shown):
        r = tp[tp.opt.eq(o)].r.values
        ax.plot(taus, [(r <= t).mean() for t in taus], color=HCOLOR[o], lw=1.3, label=o)
    # the rules themselves, against the same best
    rr = D.rules[D.rules.tier.eq("T1") & D.rules.rule.isin(STD_RULES)][["plant", "rule", "IAE"]]
    rr = rr.join(best, on=["plant", "rule"])
    rv = (rr.IAE / rr.b).values
    ax.plot(taus, [(rv <= t).mean() for t in taus], color=RULE_INK, lw=1.2, ls=(0, (3, 2)),
            label="Tuning rule")
    ax.set_xscale("log")
    ax.set_xticks([1, 1.1, 1.25, 1.5, 2])
    ax.set_xticklabels(["1", "1.1", "1.25", "1.5", "2"])
    ax.minorticks_off()
    ax.set_xlim(1, 2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\tau$  (IAE / best IAE found)")
    ax.set_ylabel(r"Share of rule–plant pairs within $\tau$")
    ax.legend(ncol=2, loc="lower right", fontsize=6.2, handlelength=1.6, columnspacing=0.8)
    save(fig, out, "fig_profiles")


def fig_budget(D, out, order):
    if D.sweep is None:
        return
    sw = D.sweep.copy()
    if "opt" not in sw:
        sw["opt"] = sw.method.str.split("-", n=1).str[0]
    sw = sw[sw.tier.eq("T1") & sw.rule.isin(STD_RULES)]
    budgets = sorted(sw.budget.unique())
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    ax.axhline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(budgets[0], 1.01, "rules", color=INK2, fontsize=6.5, va="bottom")
    # all optimizers as faint context
    for o in sw.opt.unique():
        s = [gmean(sw[sw.opt.eq(o) & sw.budget.eq(b)].ratio) for b in budgets]
        ax.plot(budgets, s, color=GRID, lw=0.8, zorder=1)
    shown = [o for o in HIGHLIGHT if o in set(sw.opt)]
    for i, o in enumerate(shown):
        s = [gmean(sw[sw.opt.eq(o) & sw.budget.eq(b)].ratio) for b in budgets]
        ax.plot(budgets, s, color=HCOLOR[o], lw=1.4, marker="o", ms=3.5, label=o, zorder=3)
    bo = D.g[D.g.tier.eq("T1") & D.g.rule.isin(STD_RULES) & D.g.opt.eq("BO") & D.g.variant.eq("matched")]
    if len(bo):
        ax.scatter([bo.budget.iloc[0]], [gmean(bo.ratio)], marker="*", s=60, color=INK, zorder=4,
                   label="BO")
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b:,}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("Evaluation budget (closed-loop simulations)")
    ax.set_ylabel("Score vs. rules")
    ax.legend(ncol=5, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              handlelength=1.4, columnspacing=0.8)
    save(fig, out, "fig_budget")



def fig_bump(D, out):
    """Rank of every optimizer at each budget (slope chart): rankings are budget-specific."""
    if D.sweep is None:
        return
    sw = D.sweep.copy()
    if "opt" not in sw:
        sw["opt"] = sw.method.str.split("-", n=1).str[0]
    sw = sw[sw.tier.eq("T1") & sw.rule.isin(STD_RULES) & sw.opt.ne("BO")]
    budgets = sorted(sw.budget.unique())
    S = pd.DataFrame({b: sw[sw.budget.eq(b)].groupby("opt").ratio.apply(gmean) for b in budgets}).dropna()
    Rk = S.rank(ascending=False, method="first")
    n = len(Rk)
    fig, ax = plt.subplots(figsize=(COL1, 3.6))
    x = np.arange(len(budgets))
    for o in Rk.index:
        hl = o in HCOLOR
        ax.plot(x, Rk.loc[o].values, color=HCOLOR.get(o, "#d4d4d4"), lw=1.5 if hl else 0.8,
                marker="o", ms=3 if hl else 1.8, zorder=3 if hl else 1)
        for j, side in ((0, "right"), (len(budgets) - 1, "left")):
            dx = -0.06 if side == "right" else 0.06
            ax.text(x[j] + dx, Rk.loc[o].values[j], o, ha=side, va="center", fontsize=5.2,
                    color=HCOLOR.get(o, INK2), fontweight="bold" if hl else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b:,}\nevaluations" for b in budgets])
    ax.set_xlim(-0.75, len(budgets) - 0.25)
    ax.set_ylim(n + 0.8, 0.2)
    ax.set_yticks([1, 10, 20, 30, n] if n > 30 else [1, n])
    ax.set_ylabel("Rank by score (1 = best)")
    ax.grid(axis="x", visible=False)
    from scipy.stats import spearmanr
    rhos = [spearmanr(S[budgets[i]], S[budgets[-1]])[0] for i in range(len(budgets) - 1)]
    ax.set_title("Spearman $\\rho$ with the largest budget: " +
                 ", ".join(f"{b:,}: {r:.2f}" for b, r in zip(budgets[:-1], rhos)), fontsize=6.5, loc="left")
    save(fig, out, "fig_bump")


def fig_runs(D, out, order):
    """Run-level distribution of IAE relative to the best IAE found, per optimizer
    (T1, true plant, matched limits, largest budget): median, interquartile range and
    5-95% range over all seeds and rule-plant pairs."""
    p = D.dir / "results.csv"
    if not p.exists():
        return
    R = pd.read_csv(p, usecols=["plant", "tier", "rule", "method", "seed", "budget", "IAE"])
    R = R[R.tier.eq("T1") & R.rule.isin(STD_RULES) & R.budget.eq(D.bmax)]
    R["opt"] = R.method.str.split("-", n=1).str[0]
    R["variant"] = R.method.str.split("-", n=1).str[1]
    R = R[R.variant.eq("matched") & ~R.opt.str.contains("_") & R.opt.ne("BO")]
    best = R.groupby(["plant", "rule"]).IAE.min().rename("b")
    R = R.join(best, on=["plant", "rule"])
    R["r"] = np.log10((R.IAE / R.b).clip(lower=1.0))
    opts = [o for o in order if o in set(R.opt)]
    fig, ax = plt.subplots(figsize=(COL1, 4.6))
    for i, o in enumerate(opts):
        v = R[R.opt.eq(o)].r.values
        q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
        c = FAMILY_COLOR.get(D.family(o), SLOT[1])
        y = len(opts) - i
        ax.plot([q5, q95], [y, y], color=c, lw=0.8, alpha=0.7)
        ax.add_patch(plt.Rectangle((q25, y - 0.32), max(q75 - q25, 1e-4), 0.64, color=c, alpha=0.55, lw=0))
        ax.plot([q50], [y], "|", color=INK, ms=5, mew=1.2)
        ax.text(-0.004, y, o, ha="right", va="center", fontsize=5.6, color=INK)
    ticks = [1, 1.05, 1.2, 1.5, 2, 3]
    ax.set_xticks(np.log10(ticks)); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(-0.002, np.log10(3.2))
    ax.axvline(np.log10(1.01), color=INK2, lw=0.6, ls=":")
    ax.set_yticks([]); ax.set_ylim(0.3, len(opts) + 0.7)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Run IAE / best IAE found (log scale)")
    ax.grid(axis="y", visible=False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.55) for c in FAMILY_COLOR.values()]
    ax.legend(hs, list(FAMILY_COLOR.keys()), loc="lower right", fontsize=6)
    fig.subplots_adjust(left=0.24)
    save(fig, out, "fig_runs")


def fig_msshift(D, out):
    """Robustness actually delivered on the true plant: optimizer Ms against the rule's Ms,
    true-plant mode versus step-test mode (T1, largest budget, median-seed controllers)."""
    fig, ax = plt.subplots(1, 2, figsize=(COL2 * 0.62, 2.35), sharey=True)
    for a, (var, title) in zip(ax, (("matched", "True plant"), ("step", "Step-test model"))):
        d = D.t1(var)
        d = d[d.opt.ne("BO") & np.isfinite(d.Ms) & np.isfinite(d.rule_Ms)]
        hb = a.hexbin(d.rule_Ms, d.Ms, gridsize=40, bins="log", cmap=CMAP_SEQ, mincnt=1,
                      extent=(1.0, 2.6, 1.0, 2.6), linewidths=0)
        a.plot([1, 2.6], [1, 2.6], color=INK, lw=0.8, ls="--")
        frac = float(np.mean(d.Ms > 1.02 * d.rule_Ms))
        a.set_title(f"{title}\n{100 * frac:.0f}% of controllers above the rule's $M_s$", loc="left", fontsize=6.8)
        a.set_xlabel("$M_s$ of the rule (true plant)")
        a.set_xlim(1.0, 2.6); a.set_ylim(1.0, 2.6); a.set_aspect("equal")
        a.grid(False)
    ax[0].set_ylabel("$M_s$ of the optimizer's controller")
    cb = fig.colorbar(hb, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("controllers (log)"); cb.outline.set_visible(False)
    save(fig, out, "fig_msshift")

def fig_reliability(D, out, R):
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    ax.axvline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)))
    for fam, col in FAMILY_COLOR.items():
        sub = R[[D.family(o) == fam for o in R.opt]]
        ax.scatter(sub.s, 100 * sub.rel, s=22, color=col, edgecolor="white", linewidth=0.7,
                   label=fam, zorder=3)
    lab = set(R.nlargest(4, "rel").opt) | set(R.nsmallest(3, "s").opt) | {"GWO", "PSO", "WOA"}
    for _, r in R.iterrows():
        if r.opt in lab:
            ax.annotate(r.opt, (r.s, 100 * r.rel), xytext=(3, 2), textcoords="offset points",
                        fontsize=5.8, color=INK)
    ax.set_xlabel("Score vs. rules (true plant)")
    ax.set_ylabel("Reliability (% runs within 1% of best)")
    ax.set_ylim(-3, 103)
    ax.legend(loc="upper left", handletextpad=0.2)
    save(fig, out, "fig_reliability")


def fig_fairness(D, out):
    """DE score per rule as fairness limits are removed (log scale)."""
    g = D.g
    conds = [("matched", "True plant,\nmatched $M_s$ + noise"), ("step", "Step-test\nmodel"),
             ("Ms-only", "$M_s$ only"), ("unconstrained", "No limits")]
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    w = 0.2
    x = np.arange(len(STD_RULES))
    for i, (v, lab) in enumerate(conds):
        vals = []
        for rule in STD_RULES:
            d = g[g.tier.eq("T1") & g.rule.eq(rule) & g.budget.eq(D.bmax) & g.method.eq(f"DE-{v}")]
            vals.append(gmean(d.ratio))
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w * 0.9, color=SLOT[i], label=lab.replace("\n", " "),
                      edgecolor="white", linewidth=0.6, zorder=3)
        for b, v_ in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v_ * 1.04, f"{v_:.2f}", ha="center", va="bottom",
                    fontsize=5.3, color=INK)
    ax.axhline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8])
    ax.set_yticklabels(["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels(STD_RULES)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("DE score vs. rule (log)")
    ax.set_ylim(0.8, 14)
    ax.legend(fontsize=6.0, ncol=2, loc="upper left", handlelength=1.0, columnspacing=0.8)
    save(fig, out, "fig_fairness")


def fig_safety(D, out, order):
    """T2 and T3: efficiency of each optimizer per case; unsafe cases marked."""
    if D.fixed is None:
        return
    f = D.fixed[D.fixed.variant.eq("matched")].copy()
    f["opt"] = f.method.str.split("-", n=1).str[0] if "opt" not in f else f.opt
    f = f[~f.opt.str.contains("_")]
    short = {"T2/CondStable": "Cond. st.", "T2/FastSlow": "Fast/slow", "T2/Osc w0=1": "Osc 1",
             "T2/Osc w0=2": "Osc 2", "T2/Osc w0=5": "Osc 5", "T2/Osc w0=10": "Osc 10",
             "T2/RHPzero lambda=2": "RHP 2", "T2/RHPzero lambda=5": "RHP 5", "T2/Unstable": "Unstable",
             "T3/BallBeam": "Ball+beam", "T3/Maglev": "Maglev", "T3/Pendulum": "Pendulum"}
    cases = []
    for p in short:
        for t in ("Ms1.4-PI", "Ms2.0-PI", "Ms1.4-PID", "Ms2.0-PID"):
            if ((f.plant == p) & (f.rule == t)).any():
                cases.append((p, t))
    opts = [o for o in order if o in set(f.opt)]
    E = np.full((len(opts), len(cases)), np.nan)
    U = np.zeros_like(E, bool)
    for j, (p, t) in enumerate(cases):
        c = f[f.plant.eq(p) & f.rule.eq(t)].set_index("opt")
        for i, o in enumerate(opts):
            if o in c.index:
                row = c.loc[o]
                E[i, j] = row.eff if bool(row.safe) else np.nan
                U[i, j] = not bool(row.safe)
    fig, ax = plt.subplots(figsize=(COL2, 0.125 * len(opts) + 1.2))
    im = ax.imshow(E, aspect="auto", cmap=CMAP_SEQ, vmin=0.3, vmax=1.0)
    ii, jj = np.where(U)
    ax.scatter(jj, ii, marker="x", s=10, color="#dc3c3d", linewidth=0.9, zorder=3)
    ax.set_yticks(range(len(opts)))
    ax.set_yticklabels(opts, fontsize=5.8, color=INK)
    labels = [f"{short[p]}\n{t.split('-')[1]} {t.split('-')[0][2:]}" for p, t in cases]
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(labels, fontsize=5.0, rotation=90)
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # separate T2 and T3
    nt2 = sum(1 for p, _ in cases if p.startswith("T2"))
    ax.axvline(nt2 - 0.5, color=INK, lw=0.8)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03, pad=0.01, aspect=50)
    cb.set_label("Efficiency of a safe controller (best safe IAE / IAE);  red cross = unsafe "
                 "(unstable or above the $M_s$ limit)", fontsize=6.3, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig_safety")


def fig_validation(D, out, order):
    tp = D.t1("matched")
    if "H" not in tp:
        return
    rows = []
    for o in order:
        d = tp[tp.opt.eq(o)]
        if d.empty:
            continue
        rows.append(dict(opt=o, tune=gmean(d.ratio), held=gmean(d.rH / d.H), noisy=gmean(d.rN / d.N)))
    V = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL1, 0.13 * len(V) + 0.8))
    y = np.arange(len(V))
    ax.axvline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)))
    ax.hlines(y, V[["tune", "held"]].min(axis=1), V[["tune", "held"]].max(axis=1), color=GRID, lw=1.6)
    ax.scatter(V.tune, y, s=13, color=SLOT[0], zorder=3, label="Tuning scenario (load step)")
    ax.scatter(V.held, y, s=13, color=SLOT[1], marker="D", zorder=3, label="Held-out (setpoint step)")
    ax.scatter(V.noisy, y, s=13, color=SLOT[2], marker="^", zorder=3, label="With 1% measurement noise")
    ax.set_yticks(y)
    ax.set_yticklabels(V.opt, fontsize=6.0, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score vs. rules")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.0,
              handletextpad=0.2, columnspacing=0.8)
    save(fig, out, "fig_validation")


def fig_avr(out):
    """The AVR chain: published controllers' ITSE (papers' own setting) against year,
    and their Ms once the derivative is filtered."""
    try:
        import rep_avr_step2 as r2
        import pidbench_full as pb
    except Exception as e:
        print("  skip fig_avr:", e)
        return
    years = {"Gaing 2004": 2004, "Gozde & Taplamacioglu 2011": 2011, "Chiha et al. 2012": 2012,
             "Guvenc et al. 2016": 2016, "Duman et al. 2016": 2016.3, "Bingul & Karahan 2018": 2018,
             "Hekimoglu 2019": 2019, "Ekinci & Hekimoglu 2019": 2019.3, "Kose 2020": 2020}
    spec = [s for s in pb.tier3() if s["id"] == "T3/AVR"][0]
    pl = pb.build(spec)
    best = 0.0055318
    rows = []
    for name, src, kp, ki, kd in r2.PUBLISHED:
        rows.append(dict(m=name, y=years[src], itse=r2.itse_exact(kp, ki, kd) / best,
                         ms0=r2.ms_of(pl, kp, ki, kd), ms10=r2.ms_of(pl, kp, ki, kd, N=10)))
    A = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.2))
    a1.axhline(1.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)))
    a1.text(2003.4, 0.965, "optimum reached by every optimizer\nunder equal conditions", fontsize=6.0,
            color=INK2, va="top", ha="left")
    a1.plot(A.y, A.itse, color=GRID, lw=1.0, zorder=1)
    a1.scatter(A.y, A.itse, s=24, color=SLOT[0], edgecolor="white", linewidth=0.7, zorder=3)
    offs = {"SCA": (-14, 5), "IKA": (2, 6), "TSA": (5, -3), "GSA": (-20, 4), "BBO": (4, 2)}
    for _, r in A.iterrows():
        a1.annotate(r.m, (r.y, r.itse), xytext=offs.get(r.m, (3, 3)), textcoords="offset points",
                    fontsize=6.0)
    a1.set_xticks([2004, 2008, 2012, 2016, 2020])
    a1.set_xlim(2003, 2021)
    a1.set_ylim(0.85, 5.2)
    a1.set_yscale("log")
    a1.set_yticks([1, 1.5, 2, 3, 4])
    a1.set_yticklabels(["1", "1.5", "2", "3", "4"])
    a1.minorticks_off()
    a1.set_ylabel("Published ITSE / optimum")
    a1.set_xlabel("Year of publication")
    a1.set_title("Papers' own setting (ideal PID, ITSE)", fontsize=7, color=INK, loc="left")
    xs = np.arange(len(A))
    a2.bar(xs - 0.2, A.ms0, width=0.38, color=SLOT[0], edgecolor="white", linewidth=0.6,
           label="Ideal derivative", zorder=3)
    a2.bar(xs + 0.2, A.ms10, width=0.38, color=SLOT[1], edgecolor="white", linewidth=0.6,
           label="Filtered, N = 10", zorder=3)
    a2.axhline(2.0, color=RULE_INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    a2.text(5.5, 2.06, "$M_s$ = 2", fontsize=6.2, color=INK2, ha="center", va="bottom")
    a2.set_xticks(xs)
    a2.set_xticklabels(A.m, fontsize=6.3)
    a2.grid(axis="x", visible=False)
    a2.set_ylabel("Maximum sensitivity $M_s$")
    a2.set_title("Robustness of the published controllers", fontsize=7, color=INK, loc="left")
    a2.legend(loc="upper left", fontsize=6.2)
    save(fig, out, "fig_avr")


def fig_garpinger(D, out):
    p = D.dir / "garp_check.csv"
    if not p.exists():
        p = Path("garp_check.csv")
    if not p.exists():
        print("  skip fig_garpinger: garp_check.csv not found")
        return
    G = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.9))
    for ax, ctrl in zip(axes, ("PI", "PID")):
        d = G[G.ctrl.eq(ctrl)]
        for i, M in enumerate(sorted(d.M.unique())):
            s = d[d.M.eq(M)]
            ax.scatter(s.IAE, s.IAE_ours, s=6, color=SLOT[i], alpha=0.85, linewidth=0,
                       label=f"$M_s=M_t$ = {M:g}")
        lim = [d[["IAE", "IAE_ours"]].min().min() * 0.7, d[["IAE", "IAE_ours"]].max().max() * 1.4]
        ax.plot(lim, lim, color=RULE_INK, lw=0.7, ls=(0, (3, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"Unfiltered {ctrl}", fontsize=7, color=INK, loc="left")
        ax.set_xlabel("IAE, Garpinger (2015)")
    axes[0].set_ylabel("IAE, PIDBench simulator")
    axes[1].legend(fontsize=5.5, loc="upper left", handletextpad=0.1, markerscale=1.5)
    save(fig, out, "fig_garpinger")


def fig_responses(D, out):
    """Load-step responses on three plants: rule vs best optimizer (true plant / step test)."""
    try:
        import pidbench_full as pb
    except Exception as e:
        print("  skip fig_responses:", e)
        return
    resf = D.dir / "results.csv"
    if not resf.exists():
        return
    picks = [("T1/P1 T=10", "Lag-dominant: $e^{-s}/(10s+1)$"),
             ("T1/P2 T=1", "Balanced: $e^{-s}/(s+1)^2$"),
             ("T1/P6 L1=0.5", r"Integrating: $e^{-0.5s}/(s(0.5s+1))$")]
    want = {p for p, _ in picks}
    R = pd.read_csv(resf, usecols=["plant", "rule", "method", "seed", "budget", "Kp", "Ki", "Kd", "IAE"])
    R = R[R.plant.isin(want) & R.rule.eq("AMIGO-PID") & R.budget.eq(R.budget.max())]
    specs = {s["id"]: s for s in pb.tier1()}
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.85))
    for ax, (pid, title) in zip(axes, picks):
        if pid not in specs:
            continue
        pl = pb.build(specs[pid])
        series = [("AMIGO-PID", pb.amigo_pid(pl), RULE_INK, (0, (3, 2)))]
        for meth, col, lab in (("DE-matched", SLOT[0], "DE, true plant"),
                               ("DE-step", SLOT[1], "DE, step-test model")):
            c = R[R.plant.eq(pid) & R.method.eq(meth)]
            if c.empty:
                continue
            row = c.iloc[(c.IAE - c.IAE.median()).abs().argsort().iloc[0]]
            series.append((lab, (row.Kp, row.Ki, row.Kd), col, "-"))
        tend = 0.0
        for lab, (kp, ki, kd), col, ls in series:
            t, y = simulate_load(pl, kp, ki, kd)
            ax.plot(t, y, color=col, ls=ls, lw=1.2, label=lab)
            big = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]
            tend = max(tend, t[big[-1]] if big.size else t[-1])
        ax.set_xlim(0, min(t[-1], 1.3 * tend))
        ax.axhline(0, color=AXIS, lw=0.6)
        ax.set_title(title, fontsize=6.8, color=INK, loc="left")
        ax.set_xlabel("Time")
    axes[0].set_ylabel("Output after a unit load step")
    axes[0].legend(fontsize=5.8, loc="upper right")
    save(fig, out, "fig_responses")


def simulate_load(pl, Kp, Ki, Kd, n_mult=1.0):
    """Same discretization as the benchmark kernel (derivative on measurement, filter Td/N)."""
    import pidbench_full as pb
    Ad, Bd, Cm, Cy, d, h = pl["Ad"], pl["Bd"], pl["Cm"], pl["Cy"], pl["d"], pl["h"]
    n = int(pl["n"] * n_mult)
    x = np.zeros(Ad.shape[0])
    buf = np.zeros(max(d, 1))
    idx, ym, ym_prev, integ, der = 0, 0.0, 0.0, 0.0, 0.0
    if Kd > 0:
        Tf = Kd / (Kp * pb.N_FILTER)
        ad, bd = Tf / (Tf + h), Kd / (Tf + h)
    else:
        ad = bd = 0.0
    out = np.empty(n)
    for k in range(n):
        e = -ym
        der = ad * der - bd * (ym - ym_prev)
        u = Kp * e + integ + der
        integ += Ki * h * e
        v = u + 1.0
        if d > 0:
            ud = buf[idx]
            buf[idx] = v
            idx = (idx + 1) % d
        else:
            ud = v
        x = Ad @ x + Bd * ud
        ym_prev = ym
        ym = float(Cm @ x)
        out[k] = float(Cy @ x)
    return np.arange(1, n + 1) * h, out


# ----------------------------------------------------------------- tables ---
def tab_main(D, out, R):
    tp = D.t1("matched")
    f = D.fixed[D.fixed.variant.eq("matched")] if D.fixed is not None else None
    lines = []
    for _, r in R.sort_values("s", ascending=False).iterrows():
        o = r.opt
        t2 = t3 = t3s = np.nan
        if f is not None:
            fo = f[f.method.str.split("-", n=1).str[0].eq(o)]
            a, b = fo[fo.tier.eq("T2")], fo[fo.tier.eq("T3")]
            t2 = a.eff0.mean() if len(a) else np.nan
            t3, t3s = (b.eff0.mean(), b.safe.mean()) if len(b) else (np.nan, np.nan)
        ci = f"[{r.ci[0]:.2f}, {r.ci[1]:.2f}]"
        lines.append(f"{o} & {D.family(o)} & {r.s:.2f} & {ci} & {r.s2:.2f} & {100 * r.rel:.0f}\\% & "
                     f"{t2:.2f} & {t3:.2f} & {100 * t3s:.0f}\\% \\\\")
    n1 = tp.plant.nunique()
    txt = rf"""\begin{{table*}}[t]
\caption{{Main results at {D.bmax:,} evaluations, library-default settings. T1: score against the three rules pooled (geometric mean over {n1} plants and three rules of rule IAE / optimizer IAE) with 95\% bootstrap interval over plants, the score when the optimizer sees only the step-test model, and reliability (share of runs within 1\% of the best IAE found). T2 and T3 nonlinear (ball and beam, maglev, pendulum): overall score, the mean efficiency with an unsafe case counted as 0, and for T3 the share of safe cases; a case is safe only if the controller of every seed is stable and keeps the $\Ms$ limit.}}\label{{tab:main}}
\small
\begin{{tabular*}}{{\tblwidth}}{{@{{\extracolsep{{\fill}}}}llccccccc@{{}}}}
\toprule
 & & \multicolumn{{4}}{{c}}{{T1 ({n1} plants)}} & T2 & \multicolumn{{2}}{{c}}{{T3 nonlinear}} \\
\cmidrule(lr){{3-6}}\cmidrule(lr){{7-7}}\cmidrule(lr){{8-9}}
Optimizer & Family & True plant & 95\% CI & Step test & Reliab. & Overall & Overall & Safe \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    (out / "tabmain.tex").write_text(txt)
    print("  wrote tabmain.tex")


def tab_ablation(D, out):
    g = D.g
    rows = []
    for rule in STD_RULES:
        v = []
        for m in ("matched", "step", "Ms-only", "unconstrained"):
            d = g[g.tier.eq("T1") & g.rule.eq(rule) & g.budget.eq(D.bmax) & g.method.eq(f"DE-{m}")]
            v.append(f"{gmean(d.ratio):.2f}")
        rows.append(f"{rule} & " + " & ".join(v) + r" \\")
    n1 = g[g.tier.eq("T1")].plant.nunique()
    txt = rf"""\begin{{table}}[t]
\caption{{What each fairness rule changes: DE score against each rule on T1 ({n1} plants) as limits are removed.}}\label{{tab:ablation}}
\begin{{tabular*}}{{\tblwidth}}{{@{{\extracolsep{{\fill}}}}lcccc@{{}}}}
\toprule
Rule & True plant & Step test & $M_s$ only & No limit \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    (out / "tabablation.tex").write_text(txt)
    print("  wrote tabablation.tex")


def tab_t2rules(D, out):
    """Rules on T2: ratio to the best safe controller of the same type (Ms <= 2.0) or why not safe."""
    if D.fixed is None:
        return
    rl = D.rules[D.rules.tier.eq("T2")]
    f = D.fixed[D.fixed.variant.eq("matched") & D.fixed.tier.eq("T2")]
    best = f[f.safe.astype(bool)].groupby(["plant", "rule"]).IAE.min()
    names = {"T2/CondStable": "Cond.\\ stable", "T2/FastSlow": "Fast/slow",
             "T2/Osc w0=1": "Osc.\\ $\\omega_0=1$", "T2/Osc w0=2": "Osc.\\ $\\omega_0=2$",
             "T2/Osc w0=5": "Osc.\\ $\\omega_0=5$", "T2/Osc w0=10": "Osc.\\ $\\omega_0=10$",
             "T2/RHPzero lambda=2": "RHP zero $\\lambda=2$", "T2/RHPzero lambda=5": "RHP zero $\\lambda=5$"}
    rows = []
    for p, nm in names.items():
        cells = []
        for rule in STD_RULES:
            r = rl[rl.plant.eq(p) & rl.rule.eq(rule)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            stable = bool(r.stable) if "stable" in r and pd.notna(r.stable) else bool(r.settled)
            typ = "PID" if rule.endswith("PID") else "PI"
            b = best.get((p, f"Ms2.0-{typ}"), np.nan)
            if not stable:
                cells.append("unstable")
            elif r.Ms > 2.0:
                cells.append(f"$M_s$ {r.Ms:.2f}")
            else:
                cells.append(f"{r.IAE / b:.2f}" if np.isfinite(b) else "--")
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
    txt = r"""\begin{table}[t]
\caption{Tier T2: each rule's IAE relative to the best safe controller of the same type with $M_s\le2.0$, or why the rule's loop is not safe.}\label{tab:t2}
\small
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}llll@{}}
\toprule
Plant & SIMC-PI & AMIGO-PI & AMIGO-PID \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    (out / "tabt2.tex").write_text(txt)
    print("  wrote tabt2.tex")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="pidbench_results")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    D = Data(a.res)
    F, T = out / "figures", out / "tables"
    print("Figures ->", F)
    R = fig_ranking(D, F)
    order = list(R.sort_values("s", ascending=False).opt)
    stats_cd = fig_cd(D, F)
    fig_bins(D, F, order)
    fig_profiles(D, F)
    fig_budget(D, F, order)
    fig_bump(D, F)
    fig_runs(D, F, order)
    fig_msshift(D, F)
    fig_reliability(D, F, R)
    fig_fairness(D, F)
    fig_safety(D, F, order)
    fig_validation(D, F, order)
    fig_avr(F)
    fig_garpinger(D, F)
    fig_responses(D, F)
    print("Tables ->", T)
    tab_main(D, T, R)
    tab_ablation(D, T)
    tab_t2rules(D, T)
    with open(T / "stats.tex", "w") as fh:
        fh.write(f"% Friedman test over T1 rule-plant pairs\n"
                 f"\\newcommand{{\\friedmanchi}}{{{stats_cd['chi']:.0f}}}\n"
                 f"\\newcommand{{\\friedmank}}{{{stats_cd['k']}}}\n"
                 f"\\newcommand{{\\friedmann}}{{{stats_cd['n']}}}\n"
                 f"\\newcommand{{\\friedmanp}}{{{stats_cd['p']:.1e}}}\n"
                 f"\\newcommand{{\\nemenyicd}}{{{stats_cd['cd']:.2f}}}\n")
    print("  wrote stats.tex")


if __name__ == "__main__":
    main()
