# Results

`final_consolidated_report.json` holds the results of the forward-pass gate studies pre-registered in [`experiments/PREREG_V4.md`](../experiments/PREREG_V4.md). It was built by reading each run's `results.json` in the run directories on the lab server; no value in it is estimated.

| Study | Task | Arms | Seeds per arm |
|---|---|---|---|
| Confirmatory run, skip rate 0.60 | QNLI | full fine-tuning, gate, uniform control, reduced steps | 24 |
| Replication, skip rate 0.60 | SST-2 | the same four arms | 10 |
| E3, skip rate 0.60 | MRPC, RTE | the same four arms | 12 |
| E1 Pareto | QNLI | reduced steps at 1,309, 3,928 and 5,238 steps | 6 |
| Timing cells | QNLI | the same four arms | 3 |

For each arm the file gives the mean and standard deviation of accuracy, the per-seed accuracies, wall-clock seconds, milliseconds per step, the numbers of forward and backward passes, and the realized skip percentage. `paired_statistics` holds the paired comparisons: a two-sided paired t-test on the per-seed accuracy difference, alpha 0.05. On QNLI the gate scored 0.14 points above the uniform control over 24 seed pairs (t = 2.346, p = 0.028).

`correction_applied` refers to the rerun of the E3 reduced-steps arms on 22 October 2026, described in section 12 of [`docs/preregistration/DEVIATIONS_LOG.md`](../docs/preregistration/DEVIATIONS_LOG.md). The `source_dir` fields name the run directories on the lab server.

Every Stage 0 and Stage 2 run used the probe set in [`experiments/probe_indices_v4.json`](../experiments/probe_indices_v4.json). The runners check it by its `ids_sha256` field (fix B1 in `PREREG_V4.md`), not by the hash of the file itself. The Stage 0 score selection is recorded in [`docs/gate_a_decision.md`](../docs/gate_a_decision.md).

`step5_main_check_report.json` is the check report of the Step 5 main study (216 runs: 9 arms × 24 seeds on QNLI, fp32), copied unchanged from its run archive in the tag `thesis-records-2026-11-12`. Its `analysis.co_primary` entries are the two pre-registered comparisons quoted in the main README.

The README figures are drawn from these two files by `scripts/make_readme_figures.py`.
