#!/usr/bin/env python3
"""Reanalysis of a finished PIDBench run for the revision (no optimizer is rerun).

    python reanalysis.py --res pidbench_results --out paper

Reads results.csv, rules.csv, stability.csv and validation.csv (and, if present,
noise_check.csv from noise_check.py and overhead.csv from overhead.py) and writes

  <res>/fixed_tracks_strict.csv   T2/T3 cases with the strict, per-seed safety
                                  definition (make_figures.py uses it if present)
  <res>/reanalysis_*.csv          the numbers behind every table below
  <out>/tables/reanalysis.tex     LaTeX macros used in the text
  <out>/tables/tabsafety.tex      T2/T3: strict safety, stability and Ms reliability
  <out>/tables/tabeffects.tex     pairwise effect sizes among the top optimizers
  <out>/tables/tabcost.tex        wall-clock cost per run
  <out>/figures/fig_effects, fig_noise, fig_cost (.pdf/.png)

Definitions (Section 5 of the paper):
  safe run      stable on the true plant (Nyquist) and Ms <= TOL * limit
  safe case     every seed's run is safe (strict); reported for TOL = 1.05 and 1.01
  J_n           (1/pi) int_0^{pi/h} |C S|^2 d omega: variance of u per unit white
                measurement noise band-limited to the Nyquist frequency of the loop
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as P
import make_figures as MF

STD = ["SIMC-PI", "AMIGO-PI", "AMIGO-PID"]
FIXED = {"Ms1.4-PI": 1.4, "Ms2.0-PI": 2.0, "Ms1.4-PID": 1.4, "Ms2.0-PID": 2.0}
ROPE = np.log(1.01)          # practical equivalence: IAE within 1%
N_TOP = 12


# ------------------------------------------------------------------ load ---
def load(res):
    r = pd.read_csv(res / "results.csv")
    st = pd.read_csv(res / "stability.csv") if (res / "stability.csv").exists() else None
    val = pd.read_csv(res / "validation.csv") if (res / "validation.csv").exists() else None
    rules = pd.read_csv(res / "rules.csv")
    if st is not None:
        st = st.drop_duplicates("key", keep="last")
        r = r.merge(st[["key", "stable"]], on="key", how="left")
        rules = rules.merge(st[["key", "stable"]], on="key", how="left")
    else:
        r["stable"] = np.nan
    if val is not None:
        val = val.drop_duplicates("key", keep="last")
        r = r.merge(val, on="key", how="left")
        rules = rules.merge(val, on="key", how="left")
    r["stable"] = r.stable.map(lambda v: np.nan if pd.isna(v) else float(str(v) in ("True", "1", "1.0")))
    r["opt"] = r.method.str.split("-", n=1).str[0]
    r["variant"] = r.method.str.split("-", n=1).str[1]
    # headline = library defaults, exactly as pidbench_full.report(): at the main budget
    # X_p100 becomes X and the population-30 runs become X_p30
    bmax = int(r.budget.max())
    for o in P.POP_SENSITIVE:
        for v in r.variant.dropna().unique():
            m30, m100 = f"{o}-{v}", f"{o}_p100-{v}"
            if r.method.eq(m100).any():
                r.loc[r.method.eq(m30) & r.budget.eq(bmax), "method"] = f"{o}_p30-{v}"
                r.loc[r.method.eq(m100), "method"] = m30
    r["opt"] = r.method.str.split("-", n=1).str[0]
    r["variant"] = r.method.str.split("-", n=1).str[1]
    r["base"] = ~r.opt.str.contains("_")
    return r, rules, bmax


def gmean(x):
    return MF.gmean(x)


# ---------------------------------------------------------------- safety ---
def safety(r, res, bmax, T):
    d = r[r.tier.isin(["T2", "T3"]) & r.rule.isin(list(FIXED)) & r.variant.eq("matched")
          & r.budget.eq(bmax) & r.base].copy()
    if d.empty:
        return {}, None
    d["lim"] = d.rule.map(FIXED)
    stab = d.stable.where(d.stable.notna(), d.settled.astype(float))
    d["stab"] = stab.astype(bool)
    out = {}
    rows = []
    for tol in (1.05, 1.01):
        d["within"] = d.Ms <= tol * d.lim
        d["safe_run"] = d.stab & d.within
        best = d[d.safe_run].groupby(["plant", "rule"]).IAE.min().rename("bestk")
        g = d.groupby(["plant", "rule", "opt"]).agg(
            IAE=("IAE", "median"), Ms=("Ms", "median"), stab_rel=("stab", "mean"),
            ms_rel=("within", "mean"), safe_all=("safe_run", "all"),
            safe_share=("safe_run", "mean"),
            stab_all=("stab", "all"), ms_med_ok=("Ms", "median")).reset_index()
        g["safe_median_def"] = g.stab_all & (g.ms_med_ok <= tol * g.rule.map(FIXED))
        g = g.join(best, on=["plant", "rule"])
        g["eff"] = g.bestk / g.IAE
        g["eff0"] = np.where(g.safe_all, g.eff, 0.0)
        g["tier"] = g.plant.str.split("/").str[0]
        g["tol"] = tol
        rows.append(g)
    G = pd.concat(rows)
    G.to_csv(res / "reanalysis_safety.csv", index=False)

    # strict frame in the layout make_figures.py expects (tolerance 1.05)
    ft = res / "fixed_tracks.csv"
    if ft.exists():
        F = pd.read_csv(ft)
        F["opt"] = F.method.str.split("-", n=1).str[0]
        s = G[G.tol.eq(1.05)].set_index(["plant", "rule", "opt"])
        key = list(zip(F.plant, F.rule, F.opt))
        F["safe_median_def"] = F.safe
        F["safe"] = [bool(s.safe_all.get(k, False)) for k in key]
        F["bestk"] = [s.bestk.get(k, np.nan) for k in key]
        F["eff"] = F.bestk / F.IAE
        F["eff0"] = np.where(F.safe, F.eff, 0.0)
        F.to_csv(res / "fixed_tracks_strict.csv", index=False)

    # table: per optimizer, T2 and T3 overall (strict), T3 safe cases, run-level reliabilities
    g5, g1 = G[G.tol.eq(1.05)], G[G.tol.eq(1.01)]
    tab = []
    for o, a in g5.groupby("opt"):
        t2, t3 = a[a.tier.eq("T2")], a[a.tier.eq("T3")]
        t3b = g1[g1.opt.eq(o) & g1.tier.eq("T3")]
        t3m = t3.safe_median_def.mean() if len(t3) else np.nan
        tab.append(dict(opt=o, O2=t2.eff0.mean(), O3=t3.eff0.mean(), safe3=t3.safe_all.mean(),
                        safe3_med=t3m, safe3_101=t3b.safe_all.mean(),
                        stab=a.stab_rel.mean(), msrel=a.ms_rel.mean(),
                        stab3=t3.stab_rel.mean(), msrel3=t3.ms_rel.mean()))
    tab = pd.DataFrame(tab).sort_values(["O3", "O2"], ascending=False)
    tab.to_csv(res / "reanalysis_safety_table.csv", index=False)

    n3 = g5[g5.tier.eq("T3")].groupby(["plant", "rule"]).ngroups
    always = tab[np.isclose(tab.safe3, 1.0)].opt.tolist()
    always_med = tab[np.isclose(tab.safe3_med, 1.0)].opt.tolist()
    always_101 = tab[np.isclose(tab.safe3_101, 1.0)].opt.tolist()
    out.update(nThreeCases=n3, nAlwaysSafe=len(always), alwaysSafe=", ".join(always) or "none",
               nAlwaysSafeMedian=len(always_med), nAlwaysSafeTight=len(always_101),
               alwaysSafeTight=", ".join(always_101) or "none")
    if len(tab):
        b = tab.iloc[0]
        out.update(bestOverallThree=f"{b.O3:.2f}")
    # per-case safe shares (strict), T3
    cs = g5[g5.tier.eq("T3")].groupby(["plant", "rule"]).safe_all.mean()
    for (p, rl), v in cs.items():
        nm = (p.split("/")[1].replace(" ", "") + ("Tight" if FIXED[rl] < 1.5 else "Loose")
              + rl.split("-")[1])
        out["safeShare" + nm] = f"{100 * v:.0f}"
    t2 = tab[tab.O2.notna()]
    g2 = g5[g5.tier.eq("T2")].groupby("opt").safe_all.mean()
    if len(g2):
        out.update(nAlwaysSafeTwo=int(np.isclose(g2, 1.0).sum()), nOptTwo=len(g2),
                   notAlwaysSafeTwo=", ".join(g2[~np.isclose(g2, 1.0)].index) or "none")
    for o in ("CMA", "PSO", "DE"):
        x = g5[g5.tier.eq("T3") & g5.opt.eq(o)]
        if len(x):
            out[f"safeCases{o}"] = int(x.safe_all.sum())
    # T2 step-test mode: share of runs safe on the true plant, per optimizer
    ds = r[r.tier.eq("T2") & r.rule.isin(list(FIXED)) & r.variant.eq("step") & r.budget.eq(bmax) & r.base].copy()
    if len(ds):
        st_ = ds.stable.where(ds.stable.notna(), ds.settled.astype(float)).astype(bool)
        ds["ok"] = st_ & (ds.Ms <= 1.05 * ds.rule.map(FIXED))
        sh = ds.groupby("opt").ok.mean()
        out.update(stepSafeTwoMin=f"{100 * sh.min():.0f}", stepSafeTwoMax=f"{100 * sh.max():.0f}")
    out["runStabRelThree"] = f"{100 * g5[g5.tier.eq('T3')].stab_rel.mean():.0f}"
    out["runMsRelThree"] = f"{100 * g5[g5.tier.eq('T3')].ms_rel.mean():.0f}"

    # LaTeX table
    L = [r"\begin{table}", r"\caption{Tiers T2 and T3 with the strict safety definition: a case is safe only if "
         r"the controller of every seed is stable on the true plant and keeps the $\Ms$ limit (within 5\%). "
         r"Overall: mean efficiency with an unsafe case counted as 0. Run-level reliabilities: share of all "
         r"runs that are stable, and that keep the $\Ms$ limit. Last column: T3 cases safe with a 1\% "
         r"tolerance.}\label{tab:safety}", r"\footnotesize",
         r"\begin{tabular*}{\tblwidth}{@{}l@{\extracolsep{\fill}}rrrrrr@{}}", r"\toprule",
         r" & T2 & \multicolumn{5}{c}{T3 nonlinear} \\ \cmidrule(lr){2-2}\cmidrule(lr){3-7}",
         r"Optimizer & Overall & Overall & Safe & Stable runs & $\Ms$ kept & Safe (1\%) \\", r"\midrule"]
    for t in tab.itertuples():
        L.append(f"{t.opt} & {t.O2:.2f} & {t.O3:.2f} & {100 * t.safe3:.0f}\\% & {100 * t.stab3:.0f}\\% & "
                 f"{100 * t.msrel3:.0f}\\% & {100 * t.safe3_101:.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    (T / "tabsafety.tex").write_text("\n".join(L) + "\n")
    return out, tab


# ----------------------------------------------------------------- noise ---
def _plants(ids):
    specs = {s["id"]: s for s in P.all_specs(("T1",))}
    return {i: P.build(specs[i]) for i in ids if i in specs}


def jn(pl, Kp, Ki, Kd, n=3000):
    """(1/pi) int_0^{pi/h} |C S|^2 dw, vectorized over gains; inf if not finite."""
    num, den, dl = pl["tf"]
    L, T = pl["L"], pl["T"]
    w = np.logspace(np.log10(1e-4 / (L + T)), np.log10(np.pi / pl["h"]), n)
    s = 1j * w
    G = np.polyval(num, s) / np.polyval(den, s) * np.exp(-dl * s)
    Kp, Ki, Kd = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (Kp, Ki, Kd))
    Tf = np.where(Kd > 0, Kd / (Kp * P.N_FILTER), 1.0)
    C = Kp + Ki / s + np.where(Kd > 0, Kd * s / (Tf * s + 1.0), 0.0)
    CS = C / (1.0 + C * G)
    v = np.trapezoid(np.abs(CS) ** 2, w, axis=1) / np.pi
    return np.where(np.isfinite(v), v, np.inf)


def median_seed(df):
    """The run with the median IAE over seeds (lower median) per group."""
    df = df.sort_values("IAE")
    return df.groupby(["plant", "rule", "method"], group_keys=False).apply(
        lambda g: g.iloc[(len(g) - 1) // 2], include_groups=False).reset_index()


def noise(r, rules, res, bmax, T, F):
    d = r[r.tier.eq("T1") & r.rule.isin(STD) & r.budget.eq(bmax)
          & (r.base | r.opt.eq("DE")) & r.variant.isin(["matched", "step", "Ms-only", "unconstrained"])]
    if d.empty:
        return {}
    d = median_seed(d)
    d["opt"] = d.method.str.split("-", n=1).str[0]
    d["variant"] = d.method.str.split("-", n=1).str[1]
    pls = _plants(d.plant.unique())
    rr = rules[rules.tier.eq("T1") & rules.rule.isin(STD)].set_index(["plant", "rule"])
    d["Jn"] = np.nan
    d["Jn_rule"] = np.nan
    for pid, a in d.groupby("plant"):
        pl = pls[pid]
        d.loc[a.index, "Jn"] = jn(pl, a.Kp.values, a.Ki.values, a.Kd.values)
        for rl in a.rule.unique():
            g = rr.loc[(pid, rl)]
            d.loc[a.index[a.rule.eq(rl)], "Jn_rule"] = jn(pl, g.Kp, g.Ki, g.Kd)[0]
    d["Jn_ratio"] = d.Jn / d.Jn_rule
    d.to_csv(res / "reanalysis_noise.csv", index=False)
    out = {}
    m = d[d.variant.eq("matched") & d.opt.ne("BO")]
    q = np.nanpercentile(m.Jn_ratio, [50, 90])
    out.update(jnMedMatched=f"{q[0]:.2f}", jnNinetyMatched=f"{q[1]:.2f}",
               jnShareAbove=f"{100 * np.mean(m.Jn_ratio > 1.10):.0f}")
    for rl in STD:
        x = m[m.rule.eq(rl)].Jn_ratio
        out["jnMed" + rl.replace("-", "")] = f"{np.nanmedian(x):.2f}"
    for v, nm in (("Ms-only", "MsOnly"), ("unconstrained", "Free")):
        x = d[d.opt.eq("DE") & d.variant.eq(v)]
        if len(x):
            out["jnMedDE" + nm] = f"{np.nanmedian(x.Jn_ratio):.2f}"
            out["jnMedDE" + nm + "PID"] = f"{np.nanmedian(x[x.rule.eq('AMIGO-PID')].Jn_ratio):.2f}"
    # rank correlation of J_n with the simulated noise-induced control activity
    if "u_noise_rms" in d:
        from scipy.stats import spearmanr
        ok = d.u_noise_rms.notna() & np.isfinite(d.Jn)
        if ok.sum() > 10:
            out["jnSpearmanU"] = f"{spearmanr(d.Jn[ok], d.u_noise_rms[ok] ** 2)[0]:.2f}"

    # figure: distribution of J_n(opt)/J_n(rule) by constraint set
    fig, ax = plt.subplots(figsize=(MF.COL1, 2.4))
    sets = [("matched", "Matched $M_s$ and $k_n$", MF.SLOT[0]), ("step", "Step-test model", MF.SLOT[2]),
            ("Ms-only", "DE, $M_s$ only", MF.SLOT[1]), ("unconstrained", "DE, no limits", MF.SLOT[7])]
    bins = np.linspace(-1.0, 2.5, 71)
    for v, lab, c in sets:
        x = d[d.variant.eq(v) & d.opt.ne("BO")]
        if v in ("Ms-only", "unconstrained"):
            x = x[x.opt.eq("DE")]
        x = np.log10(x.Jn_ratio[np.isfinite(x.Jn_ratio) & (x.Jn_ratio > 0)])
        if len(x) < 3:
            continue
        xs = np.sort(x)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, lw=1.3, label=lab)
    ax.axvline(0, color=MF.INK, lw=0.7, ls="--")
    ticks = [0.1, 0.3, 1, 3, 10, 30, 100]
    ax.set_xticks(np.log10(ticks)); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(-1.0, 2.3); ax.set_ylim(0, 1.01)
    ax.set_xlabel("$J_n$ of optimizer controller / $J_n$ of rule")
    ax.set_ylabel("Share of rule–plant pairs")
    ax.legend(fontsize=6.2, loc="lower right")
    MF.save(fig, F, "fig_noise")
    return out


# --------------------------------------------------------------- effects ---
def bayes_sign(z, rope=ROPE, n=20000, seed=0):
    """Bayesian sign test with a region of practical equivalence (Benavoli et al.).
    z: paired log differences (A - B; negative = A better). Returns P(A better),
    P(equivalent), P(B better)."""
    k = np.array([(z < -rope).sum(), (np.abs(z) <= rope).sum(), (z > rope).sum()], float)
    k[1] += 1.0                                   # prior pseudo-observation in the rope
    th = np.random.default_rng(seed).dirichlet(k, n)
    win = np.argmax(th, axis=1)
    return [(win == i).mean() for i in range(3)]


def effects(r, res, bmax, T, F):
    d = r[r.tier.eq("T1") & r.rule.isin(STD) & r.budget.eq(bmax) & r.variant.eq("matched")
          & r.base & r.opt.ne("BO")]
    if d.empty:
        return {}
    med = d.groupby(["plant", "rule", "opt"]).IAE.median().unstack("opt")
    # score per optimizer = gmean(rule IAE / opt IAE); ranking by mean log IAE is identical
    order = np.log(med).mean().sort_values().index.tolist()
    top = order[:min(N_TOP, len(order))]
    rows = []
    pv = []
    for a, b in itertools.combinations(top, 2):
        z = (np.log(med[a]) - np.log(med[b])).dropna().values
        if len(z) < 5:
            continue
        nz = z[np.abs(z) > 1e-12]
        p = wilcoxon(nz).pvalue if len(nz) >= 5 else 1.0
        rng = np.random.default_rng(1)
        zz = pd.Series(np.log(med[a]) - np.log(med[b]), index=med.index).dropna()
        groups = [g.values for _, g in zz.groupby(level=0)]
        bs = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
              for _ in range(1000)]
        pa, pe, pb = bayes_sign(z)
        rows.append(dict(A=a, B=b, n=len(z), med_pct=100 * (np.exp(np.median(z)) - 1),
                         lo_pct=100 * (np.exp(np.percentile(bs, 2.5)) - 1),
                         hi_pct=100 * (np.exp(np.percentile(bs, 97.5)) - 1),
                         share_diff=np.mean(np.abs(z) > ROPE), p=p, pA=pa, pEq=pe, pB=pb))
        pv.append(p)
    E = pd.DataFrame(rows)
    # Holm correction
    o = np.argsort(E.p.values)
    m = len(o)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (m - rank) * E.p.values[i]))
        adj[i] = run
    E["p_holm"] = adj
    E.to_csv(res / "reanalysis_effects.csv", index=False)

    out = {}
    t4 = top[:4]
    sub = E[E.A.isin(t4) & E.B.isin(t4)]
    if len(sub):
        out.update(topFour=", ".join(t4),
                   topFourMaxDiff=f"{np.abs(sub.med_pct).max():.1f}",
                   topFourMinEq=f"{sub.pEq.min():.2f}",
                   topFourShareDiff=f"{100 * sub.share_diff.max():.0f}")
    out.update(nTopPairs=len(E), nSigHolm=int((E.p_holm < 0.05).sum()),
               nPracticalEq=int((E.pEq > 0.95).sum()),
               nPracticalDiff=int(((E.pA > 0.95) | (E.pB > 0.95)).sum()))

    # figure: lower triangle median paired IAE difference, upper triangle P(equivalent)
    k = len(top)
    M = np.full((k, k), np.nan)
    Q = np.full((k, k), np.nan)
    S = np.zeros((k, k), bool)
    for e in E.itertuples():
        i, j = top.index(e.A), top.index(e.B)
        M[j, i] = e.med_pct           # row B, column A: IAE of A relative to B (%)
        S[j, i] = e.p_holm < 0.05
        Q[i, j] = e.pEq
    fig, ax = plt.subplots(figsize=(MF.COL1, MF.COL1 * 0.95))
    lim = max(1.0, np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0)
    ax.imshow(np.where(np.isnan(M), np.nan, M), cmap=MF.CMAP_DIV.reversed(), vmin=-lim, vmax=lim)
    ax.imshow(np.where(np.isnan(Q), np.nan, Q), cmap="Greens", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}" + ("*" if S[i, j] else ""), ha="center", va="center",
                        fontsize=4.8, color=MF.INK)
            if np.isfinite(Q[i, j]):
                ax.text(j, i, f"{Q[i, j]:.2f}", ha="center", va="center", fontsize=4.8,
                        color="white" if Q[i, j] > 0.6 else MF.INK)
    ax.set_xticks(range(k)); ax.set_xticklabels(top, rotation=90, fontsize=5.8)
    ax.set_yticks(range(k)); ax.set_yticklabels(top, fontsize=5.8)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("below: median IAE of column vs. row (%), * Holm $p<0.05$;\n"
                 "above: P(practically equivalent, within 1%)", fontsize=6.2, loc="left")
    MF.save(fig, F, "fig_effects")

    # LaTeX table for the top four
    L = [r"\begin{table}", r"\caption{Pairwise comparison of the four highest-scoring optimizers on T1 "
         r"(true plant, matched limits): median paired difference in IAE over rule--plant pairs with a 95\% "
         r"bootstrap interval over plants, share of pairs differing by more than 1\%, Holm-corrected "
         r"Wilcoxon $p$, and the Bayesian sign test with a 1\% region of practical equivalence.}\label{tab:effects}",
         r"\footnotesize", r"\begin{tabular*}{\tblwidth}{@{}l@{\extracolsep{\fill}}rrrrr@{}}", r"\toprule",
         r"Pair & $\Delta$IAE & 95\% CI & $>1\%$ & $p_{\mathrm{Holm}}$ & P(equiv.) \\", r"\midrule"]
    for e in sub.itertuples():
        L.append(f"{e.A}--{e.B} & {e.med_pct:+.2f}\\% & [{e.lo_pct:+.2f}, {e.hi_pct:+.2f}] & "
                 f"{100 * e.share_diff:.0f}\\% & {e.p_holm:.2g} & {e.pEq:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    (T / "tabeffects.tex").write_text("\n".join(L) + "\n")
    return out


# ------------------------------------------------------------------ cost ---
def cost(r, res, bmax, T, F):
    d = r[r.tier.eq("T1") & r.rule.isin(STD) & r.variant.eq("matched") & r.opt.ne("BO")
          & (r.base | r.opt.str.endswith("_p30"))].copy()
    d["optb"] = d.opt.str.replace("_p30", "", regex=False)
    ov = pd.read_csv(res / "overhead.csv") if (res / "overhead.csv").exists() else None
    main = d[d.base & d.budget.eq(bmax)]
    if main.empty:
        return {}
    c = main.groupby("opt").agg(sec=("seconds", "median"), evals=("evals", "median")).reset_index()
    c["eps"] = c.evals / c.sec.clip(lower=1e-3)
    if ov is not None:
        o = ov[ov.budget.eq(bmax)].groupby("opt").overhead_s.median()
        c["overhead"] = c.opt.map(o)
    c.to_csv(res / "reanalysis_cost.csv", index=False)
    out = dict(secMin=f"{c.sec.min():.2f}", secMax=f"{c.sec.max():.2f}",
               secFastest=c.sort_values("sec").opt.iloc[0], secSlowest=c.sort_values("sec").opt.iloc[-1],
               secDE=f"{c.set_index('opt').sec.get('DE', np.nan):.2f}",
               secCMA=f"{c.set_index('opt').sec.get('CMA', np.nan):.2f}")
    if ov is not None and c.overhead.notna().any():
        frac = (c.overhead / c.sec).clip(upper=1)
        out.update(overheadMedPct=f"{100 * frac.median():.0f}", overheadMaxPct=f"{100 * frac.max():.0f}",
                   overheadMaxOpt=c.opt[frac.idxmax()])
    L = [r"\begin{table}", r"\caption{Computational cost on T1 at " + f"{bmax:,}" + r" evaluations (true plant, "
         r"matched limits): median wall-clock time per run, evaluations per second, and the optimizer's own "
         r"overhead measured on a trivial objective with the same budget"
         + ("" if ov is not None else " (not measured)") + r". Runs used 23 parallel workers on a 24-core laptop.}"
         r"\label{tab:cost}", r"\footnotesize",
         r"\begin{tabular*}{\tblwidth}{@{}l@{\extracolsep{\fill}}rrr@{}}", r"\toprule",
         r"Optimizer & s per run & evaluations/s & overhead (s) \\", r"\midrule"]
    for t in c.sort_values("sec").itertuples():
        ovs = f"{t.overhead:.3f}" if ov is not None and np.isfinite(getattr(t, "overhead", np.nan)) else "--"
        L.append(f"{t.opt} & {t.sec:.2f} & {t.eps:,.0f} & {ovs} \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    (T / "tabcost.tex").write_text("\n".join(L) + "\n")
    return out


def cost_figure(r, rules, res, bmax, F):
    """Score against median wall-clock time per run, at each budget."""
    d = r[r.tier.eq("T1") & r.rule.isin(STD) & r.variant.eq("matched") & r.opt.ne("BO")].copy()
    # budgets below the maximum use population 30; at the maximum, the headline settings
    d = d[(d.budget.lt(bmax) & d.opt.str.endswith("_p30").eq(False) & d.base) | (d.budget.eq(bmax) & d.base)]
    ri = rules[rules.tier.eq("T1") & rules.rule.isin(STD)].set_index(["plant", "rule"]).IAE.rename("rIAE")
    m = d.groupby(["opt", "budget", "plant", "rule"]).agg(IAE=("IAE", "median"), sec=("seconds", "median"))
    m = m.reset_index().join(ri, on=["plant", "rule"])
    s = m.groupby(["opt", "budget"]).apply(
        lambda a: pd.Series(dict(score=gmean(a.rIAE / a.IAE), sec=a.sec.median())), include_groups=False
    ).reset_index()
    fig, ax = plt.subplots(figsize=(MF.COL1, 2.5))
    ax.axhline(1.0, color=MF.INK, lw=0.7, ls="--")
    for o, a in s.groupby("opt"):
        a = a.sort_values("budget")
        hl = o in MF.HCOLOR
        ax.plot(a.sec.clip(lower=1e-3), a.score, "-o", color=MF.HCOLOR.get(o, "#d4d4d4"),
                lw=1.3 if hl else 0.7, ms=3 if hl else 1.8, zorder=3 if hl else 1, label=o if hl else None)
    ax.set_xscale("log")
    ax.set_xlabel("Median wall-clock time per run (s)")
    ax.set_ylabel("Score vs. rules")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    MF.save(fig, F, "fig_cost")


# ------------------------------------------------------------- noise run ---
def noise_check_summary(r, res, rules, bmax):
    """DE score against each rule with the integrated noise limit (noise_check.py) next
    to the same DE with the high-frequency noise-gain limit (main run)."""
    p = res / "noise_check.csv"
    if not p.exists():
        return {}
    c = pd.read_csv(p)
    ri = rules[rules.tier.eq("T1") & rules.rule.isin(STD)].set_index(["plant", "rule"]).IAE.rename("rIAE")
    kn = r[r.tier.eq("T1") & r.rule.isin(STD) & r.method.eq("DE-matched") & r.budget.eq(bmax)]
    out = {}
    for lab, d in (("Jn", c), ("Kn", kn)):
        m = d.groupby(["plant", "rule"]).IAE.median().reset_index().join(ri, on=["plant", "rule"])
        m = m[m.set_index(["plant", "rule"]).index.isin(c.set_index(["plant", "rule"]).index)]
        for rl, a in m.groupby("rule"):
            out[f"nc{lab}{rl.replace('-', '')}"] = f"{gmean(a.rIAE / a.IAE):.2f}"
        out[f"nc{lab}All"] = f"{gmean(m.rIAE / m.IAE):.2f}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="pidbench_results")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    T, F = out / "tables", out / "figures"
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    r, rules, bmax = load(res)
    M = {}
    print("safety ...", flush=True)
    M.update(safety(r, res, bmax, T)[0])
    print("noise ...", flush=True)
    M.update(noise(r, rules, res, bmax, T, F))
    print("effects ...", flush=True)
    M.update(effects(r, res, bmax, T, F))
    print("cost ...", flush=True)
    M.update(cost(r, res, bmax, T, F))
    cost_figure(r, rules, res, bmax, F)
    M.update(noise_check_summary(r, res, rules, bmax))
    lines = ["% generated by reanalysis.py"]
    for k, v in M.items():
        k = "".join(ch for ch in k if ch.isalpha())
        lines.append(f"\\providecommand{{\\ra{k}}}{{{v}}}")
    (T / "reanalysis.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(M)} macros to {T / 'reanalysis.tex'}")
    for k, v in M.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
