# Where each table and figure comes from

Run the commands of README section A first. "Text" means numbers quoted in the prose,
written as LaTeX macros.

| Paper item | Produced by | Output |
|---|---|---|
| Fig. 1, loop block diagram | drawn in LaTeX (TikZ) | — |
| Loop-shape figure (Nyquist, sensitivity, controller gain) | `make_concept_figures.py` | `fig_loopshape` |
| Cost landscape over (kp, ki) | `make_concept_figures.py` | `fig_landscape` |
| Optimal IAE against the Ms limit | `make_concept_figures.py` | `fig_tradeoff` |
| Plant-suite overview | `make_concept_figures.py` | `fig_suite` |
| Table of plant tiers | written by hand from `benchmark/plants.csv` | — |
| Table of tuning rules | the formulas in `pidbench_full.py` (`simc_pi`, `amigo_pi`, `amigo_pid`) | — |
| Garpinger validation table and figure | `garp_check.py` (needs the report), then `make_figures.py` | `garp_check.csv`, `fig_garpinger` |
| Main results table | `make_figures.py` (after `reanalysis.py`) | `tables/tabmain.tex` |
| Fairness ablation table and figure | `make_figures.py` | `tables/tabablation.tex`, `fig_fairness` |
| Score by plant type | `make_figures.py` | `fig_bins` |
| Ranking with bootstrap intervals | `make_figures.py` | `fig_ranking` |
| Load responses of three plants | `make_figures.py` | `fig_responses` |
| Ms delivered on the true plant | `make_figures.py` | `fig_msshift` |
| Friedman/Nemenyi diagram, test statistics | `make_figures.py` | `fig_cd`, `tables/stats.tex` |
| Performance profiles | `make_figures.py` | `fig_profiles` |
| Score against reliability | `make_figures.py` | `fig_reliability` |
| Run-level IAE distributions | `make_figures.py` | `fig_runs` |
| Budget sweep and rank changes | `make_figures.py` | `fig_budget`, `fig_bump` |
| Held-out and noise validation | `make_figures.py` | `fig_validation` |
| T2 rule table | `make_figures.py` | `tables/tabt2.tex` |
| T2/T3 safety figure | `make_figures.py` (strict safety from `reanalysis.py`) | `fig_safety` |
| T2/T3 strict safety table | `reanalysis.py` | `tables/tabsafety.tex` |
| Pairwise effect sizes, table and figure | `reanalysis.py` | `tables/tabeffects.tex`, `fig_effects` |
| Integrated noise sensitivity | `reanalysis.py` (+ `noise_check.py`) | `fig_noise` |
| Computational cost, table and figure | `reanalysis.py` (+ `overhead.py`) | `tables/tabcost.tex`, `fig_cost` |
| AVR table and figure | `rep_avr.py`, `rep_avr_step2.py`, then `make_figures.py` | `rep_avr.json`, `rep_avr_step2.csv`, `fig_avr` |
| Numbers in the text | `pidbench_full.py --report` (`summary.txt`), `make_figures.py` (`stats.tex`), `reanalysis.py` (`reanalysis.tex`) | — |
