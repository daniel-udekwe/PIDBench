# Released results

The data files are attached to the GitHub release `v1.0`
(https://github.com/daniel-udekwe/PIDBench/releases/tag/v1.0). Download all its assets
into this folder; this folder in the repository holds only `manifest.json` and
`SHA256SUMS`, against which `results_tool.py verify` checks them.

Raw results of the run reported in the paper (script `pidbench-full 1.0`, plants `0.5`,
10 seeds), as gzip files. Files larger than 45 MB are split into numbered parts
(`results.csv.gz.part00`, `.part01`, ...). `manifest.json` lists every file with its row
count, size, SHA-256 of the uncompressed file, the run configuration and the package
versions of the machine that ran it; `SHA256SUMS` covers the stored files.

    python src/results_tool.py verify --from results
    python src/results_tool.py unpack --from results --to pidbench_results

| File | Content |
|---|---|
| results.csv | one row per optimizer run: plant, rule, method (optimizer-variant), seed, budget, gains, IAE, Ms, noise gain, settled, evaluations, seconds |
| rules.csv | the tuning rules' controllers and scores |
| stability.csv | Nyquist test of every controller (key, stable, number of unstable closed-loop poles) |
| validation.csv | held-out scenario IAE, IAE with measurement noise, rms control activity due to noise |
| tuning.csv, tuned_settings.json | tuned-settings study (if present) |
| aggregate.csv, fixed_tracks.csv, budget_sweep.csv, rules_scored.csv | processed tables written by `--report` |
| noise_check.csv, overhead.csv | check runs of the revision |
| config.json, summary.txt | run configuration and the text report |

Rows are joined on `key = plant|rule|method|seed|budget`. Method names: `X-matched`,
`X-step`, `DE-Ms-only`, `DE-unconstrained`; at the main budget `X_p100` is the
library-default population (the headline setting) and `X` the population-30 run;
`X_tuned` uses the tuned settings. `pidbench_full.py --report` applies this mapping.

Licence: CC BY 4.0.
