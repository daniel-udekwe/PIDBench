#!/usr/bin/env python3
"""Export the PIDBench definition to plain, versioned files (no simulation needed).

    python src/export_benchmark.py --out benchmark

Writes
  benchmark/plants.json      every plant: identifier, tier, family, model, scenario,
                             step-test fit, simulation settings, rules, search box
  benchmark/plants.csv       the same, one row per plant (models as strings)
  benchmark/optimizers.json  every optimizer: implementation, family, settings at each
                             budget, population, tuned-settings search space
  benchmark/protocol.json    constraints, budgets, seeds, seeding scheme, versions

The files are generated from pidbench_full.py, which remains the single source of
truth; rerun this script after any change and bump PLANTS_VERSION / SCRIPT_VERSION.
"""
import argparse
import csv
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as P   # noqa: E402

SEEDS = list(range(10))
BUDGETS = [100, 500, 5000]


def js(v):
    """JSON-safe copy."""
    if isinstance(v, dict):
        return {str(k): js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [js(x) for x in v]
    if isinstance(v, np.ndarray):
        return [js(x) for x in v.tolist()]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def poly_str(c):
    c = np.atleast_1d(np.asarray(c, float))
    n = len(c) - 1
    terms = []
    for i, a in enumerate(c):
        if a == 0:
            continue
        p = n - i
        terms.append(f"{a:g}" + ("" if p == 0 else "*s" if p == 1 else f"*s^{p}"))
    return " + ".join(terms) or "0"


def plant_record(spec):
    pl = P.build(spec)
    rec = dict(
        id=spec["id"], tier=spec["tier"], family=spec["family"], kind=spec["kind"],
        plants_version=P.PLANTS_VERSION,
        model=dict(num=js(spec["num"]), den=js(spec["den"]), delay=js(spec["delay"]),
                   sensor_time_constant=js(spec.get("sensor_tc", 0.0)),
                   transfer_function=f"({poly_str(spec['num'])}) / ({poly_str(spec['den'])})"
                   + (f" * exp(-{spec['delay']:g}*s)" if spec["delay"] else "")
                   + (f" * 1/({spec['sensor_tc']:g}*s + 1) [sensor]" if spec.get("sensor_tc") else ""),
                   note=("linear transfer function" if spec["kind"] == "linear" else
                         "linearization at the operating point; simulated with the nonlinear model "
                         "and parameters below")),
        nonlinear_parameters=js(spec.get("params")) if spec["kind"] != "linear" else None,
        scenario="unit setpoint step" if spec.get("setpoint") else "unit load step at the plant input",
        integrating=bool(pl["integrating"]), open_loop_unstable=bool(pl.get("unstable", False)),
        step_test_fit=dict(K=js(pl["K"]), L=js(pl["L"]), T=js(pl["T"]), tau=js(pl["tau"])),
        simulation=dict(sampling_period=js(pl["h"]), samples=int(pl["n"]),
                        horizon=js(pl["h"] * pl["n"]), delay_samples=int(pl.get("d", 0) or 0)),
        rules=list(pl["rules"]), rules_from_step_test=list(pl.get("info_rules", [])),
        search_box_log10={trk: js(P.search_bounds(pl, trk)) for trk in pl["center"]},
        search_box_centre={trk: js(v) for trk, v in pl["center"].items()},
        search_box_shift_seed=int(zlib.crc32(pl["box_key"].encode())),
        noise_seed=int(zlib.crc32(spec["id"].encode())),
        reference_controller=js(spec.get("pp")) if spec.get("pp") is not None else None,
        heldout_scenario=js(pl.get("heldout")),
        training_plant=spec["id"] in P.TRAIN_IDS,
    )
    return rec


def optimizer_records():
    out = []
    for o in P.OPT_NAMES:
        r = dict(name=o, family=P.FAMILY[o])
        if o in P.MEALPY:
            mod, cls, _ = P.MEALPY[o]
            r.update(implementation=f"mealpy.{mod}.{cls}", library="mealpy",
                     settings="library defaults except pop_size",
                     pop_size={"100 and 500 evaluations": P.MEALPY_POP, "5000 evaluations (headline)": 100,
                               "5000 evaluations (sensitivity check)": P.MEALPY_POP},
                     epochs="calibrated so that the schedule ends at the budget; termination max_fe = budget",
                     seed="mealpy seed = rng.integers(1, 2**31-1) with rng = numpy default_rng([seed, sum(map(ord, name))])")
        elif o == "DE":
            r.update(implementation="scipy.optimize.differential_evolution", library="scipy",
                     settings=dict(strategy="best1bin", popsize=15, mutation="(0.5, 1) dithered",
                                   recombination=0.7, tol=0, polish=False, vectorized=True,
                                   updating="deferred", init="latinhypercube"),
                     maxiter="budget // (15 * D) - 1", seed="seed (scipy rng/seed argument)")
        elif o == "CMA":
            r.update(implementation="pycma CMAEvolutionStrategy with IPOP restarts", library="cma",
                     settings=dict(sigma0=0.3, bounds=[0, 1], x0="uniform random", restarts="IPOP, popsize doubled",
                                   maxfevals="remaining budget"),
                     seed="cma seed = rng.integers(1, 2**31-1), rng = default_rng([seed, sum(map(ord, 'CMA'))])")
        elif o == "BO":
            r.update(implementation="pidbench_full.opt_bo (scikit-learn Gaussian process, expected improvement)",
                     library="scikit-learn", settings=dict(n_init=10, n_cand=2000, refit_every=10),
                     budget="100 evaluations only")
        else:
            defaults = {"PSO": dict(n=30, w=0.7298, c=1.49618), "GWO": dict(n=30),
                        "GA": dict(n=50, elite=2, pc=0.9, eta_c=15.0, eta_m=20.0)}[o]
            r.update(implementation=f"pidbench_full.opt_{o.lower()}", library="this repository",
                     settings=defaults, population_at_5000_headline=100,
                     seed="numpy default_rng([seed, sum(map(ord, name))])")
        if o in P.TUNE_SPACE:
            r["tuned_settings_search_space"] = js(P.TUNE_SPACE[o])
            r["tuned_settings_candidates"] = "tune_configs(name, 12): config 0 = default, others drawn with random.Random(crc32(name))"
        out.append(r)
    return out


def protocol():
    return dict(
        script_version=P.SCRIPT_VERSION, plants_version=P.PLANTS_VERSION,
        controller=dict(form="parallel PID, derivative on measurement, first-order filter Tf = Td/N",
                        N=P.N_FILTER, tracks=["PI", "PID"]),
        objective="IAE on the true plant after the tier's scenario; finite horizon, ZOH discretization",
        penalized_cost="IAE + 1e3*tail + 1e6*(1+violation) per violated constraint (see paper, Eq. penalty)",
        constraints=dict(matched="Ms <= Ms(rule) and noise gain kp(1+N) (PID) or kp (PI) <= rule's",
                         step="as matched, but optimized and constrained on the fitted step-test model",
                         **{"Ms-only": "Ms <= Ms(rule) only (DE ablation)",
                            "unconstrained": "no constraints (DE ablation)"},
                         fixed_tracks={k: v for k, v in P.FIXED_TRACKS.items()}),
        budgets=BUDGETS, bo_budget=100, seeds=SEEDS,
        seeding=dict(
            optimizer="numpy default_rng([seed, sum(map(ord, optimizer_name))]); DE uses seed directly",
            search_box_shift="numpy default_rng(crc32(plant_id)).uniform(-1, 1, 3) decades",
            measurement_noise="numpy default_rng(crc32(plant_id))",
            tuned_settings_candidates="random.Random(crc32(optimizer_name))",
            tuned_settings_runs="seed 100 on the 18 training plants"),
        safety=dict(run="stable (Nyquist) and Ms <= 1.05 * limit", case="every seed safe"),
        reliability="share of runs with IAE <= 1.01 * best IAE found under the same limits",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmark")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plants = [plant_record(s) for s in P.all_specs()]
    (out / "plants.json").write_text(json.dumps(dict(plants_version=P.PLANTS_VERSION,
                                                     script_version=P.SCRIPT_VERSION,
                                                     n_plants=len(plants), plants=plants), indent=1))
    cols = ["id", "tier", "family", "kind", "transfer_function", "scenario", "integrating",
            "open_loop_unstable", "K", "L", "T", "tau", "sampling_period", "horizon", "rules",
            "training_plant", "plants_version"]
    with open(out / "plants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in plants:
            w.writerow(dict(id=p["id"], tier=p["tier"], family=p["family"], kind=p["kind"],
                            transfer_function=p["model"]["transfer_function"], scenario=p["scenario"],
                            integrating=p["integrating"], open_loop_unstable=p["open_loop_unstable"],
                            K=p["step_test_fit"]["K"], L=p["step_test_fit"]["L"], T=p["step_test_fit"]["T"],
                            tau=p["step_test_fit"]["tau"], sampling_period=p["simulation"]["sampling_period"],
                            horizon=p["simulation"]["horizon"], rules=";".join(p["rules"]),
                            training_plant=p["training_plant"], plants_version=p["plants_version"]))
    (out / "optimizers.json").write_text(json.dumps(optimizer_records(), indent=1))
    (out / "protocol.json").write_text(json.dumps(js(protocol()), indent=1))
    print(f"wrote {len(plants)} plants, {len(P.OPT_NAMES)} optimizers to {out}/")


if __name__ == "__main__":
    main()
