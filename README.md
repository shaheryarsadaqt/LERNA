# LERNA: Learning Efficiency Ratio Navigation and Adaptation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](setup.py) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Pre-registered](https://img.shields.io/badge/studies-pre--registered-6a4ce2)](docs/preregistration/README.md)

Master's thesis research at Harbin Institute of Technology, Shenzhen, on whether a transformer fine-tuning run can skip a set share of its mini-batch backward passes and keep its validation accuracy.

> **Status:** research prototype. A journal manuscript is in preparation. All numbers below are validation accuracy on GLUE tasks with one 150M-parameter encoder.

## What LERNA does

Every scheduled batch gets a forward pass. After it, a controller decides whether the batch also gets a backward pass:

```mermaid
flowchart LR
    B["Mini-batch"] --> F["Forward pass<br/>(every batch)"]
    F --> C{"Controller<br/>skip budget, phase quotas,<br/>batch score"}
    C -- keep --> K["Backward pass<br/>+ AdamW step"]
    C -- skip --> S["No backward pass,<br/>no optimizer step"]
    K --> L["LR scheduler step"]
    S -. "depends on the policy" .-> L
```

| Operation | Kept batch | Skipped batch |
|---|:---:|:---:|
| Forward pass | yes | yes |
| Backward pass | yes | no |
| AdamW optimizer step | yes | no |
| Learning-rate scheduler step | yes | depends on the scheduler policy |

The controller spends a fixed skip budget. Temporal quotas set how many skips each phase of training may use, and a score decides which batches inside a phase are skipped. The score is either a lagged learning-efficiency observation or a score computed from the current forward pass. The trainer records which backward, optimizer and scheduler operations actually ran, so a run's measured compute can be checked against its target.

The gate tested in the later studies uses the forward-pass score alone. The learning-efficiency ratio that gives the project its name is not part of it.

## Results

Model: Ettin-150M (`jhu-clsp/ettin-encoder-150m`) on Tesla V100-SXM2-32GB GPUs.

### About a third of the backward passes skipped (282 runs, fp16)

Validation accuracy in percent, mean ± standard deviation over *n* runs.

| Controller | MRPC *n* | MRPC | QNLI *n* | QNLI |
|---|---:|---:|---:|---:|
| Full fine-tuning | 33 | 86.86 ± 2.67 | 27 | 93.19 ± 0.23 |
| Exact random skipping | 31 | 86.18 ± 1.55 | 21 | 93.08 ± 0.11 |
| Fixed phase | 30 | 86.40 ± 1.86 | – | – |
| Guarded phase | 33 | 86.16 ± 1.26 | 24 | 93.03 ± 0.21 |
| LER-guided safe | 28 | 86.36 ± 1.52 | – | – |
| LERNA gate | 31 | 86.79 ± 1.27 | 24 | 93.04 ± 0.20 |

The gate skipped 34.5% of backward passes on MRPC and 30.0% on QNLI. On MRPC it scored 0.61 points above random skipping and 0.07 below full fine-tuning; on QNLI it was 0.04 below random skipping. These are descriptive results: the arms have unequal run counts, and on MRPC the standard deviations are larger than any difference between arms.

### 60% of the backward passes skipped (QNLI, 24 seeds, fp32)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/qnli_accuracy_vs_time_dark.svg">
  <img alt="QNLI validation accuracy against training time: plain training with fewer steps forms a curve from 91.5% at 7 minutes to 93.1% at 28 minutes; the LERNA gate (92.65%) and random skipping (92.51%) sit below that curve at about 17 minutes" src="figures/readme/qnli_accuracy_vs_time_light.svg" width="760">
</picture>
</p>

| Arm | Accuracy (%) | Backward passes | Forward passes | Elapsed time |
|---|---:|---:|---:|---:|
| Full fine-tuning | 93.13 | 6,548 | 6,548 | 1,706 s |
| LERNA gate | 92.65 | 2,619 | 6,548 | 1,038 s |
| Random skipping | 92.51 | 2,619 | 6,548 | 1,036 s |
| Plain training, fewer steps | 92.64 | 2,619 | 2,619 | 682 s |

In the pre-registered Step 5 study on the same setting (216 runs: 9 arms × 24 seeds, fp32; [`results/step5_main_check_report.json`](results/step5_main_check_report.json)), the gate scored 0.14 points above random skipping (95% CI +0.02 to +0.26). Against plain training that used the same measured compute, it scored 0.32 points lower (95% CI −0.45 to −0.19).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/paired_differences_dark.svg">
  <img alt="Paired differences with 95% confidence intervals: gate minus random skipping is +0.14 on QNLI, 0.00 on SST-2, -0.39 on MRPC and -0.24 on RTE; gate minus plain training at equal compute on QNLI is -0.32" src="figures/readme/paired_differences_light.svg" width="760">
</picture>
</p>

### Across four GLUE tasks (60% skipped)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/cost_by_task_dark.svg">
  <img alt="Accuracy relative to full fine-tuning: about half a point lower on QNLI and SST-2, and 7 to 9 points lower on MRPC and RTE, for the gate, random skipping and plain training alike" src="figures/readme/cost_by_task_light.svg" width="760">
</picture>
</p>

Validation accuracy in percent, mean over seeds. Plain training uses as many backward passes as the gate.

| Task | Seeds | Full fine-tuning | LERNA gate | Random skipping | Plain training |
|---|---:|---:|---:|---:|---:|
| QNLI | 24 | 93.13 | 92.65 | 92.51 | 92.64 |
| SST-2 | 10 | 94.38 | 93.53 | 93.53 | 93.44 |
| MRPC | 12 | 83.80 | 76.37 | 76.76 | 76.25 |
| RTE | 12 | 68.02 | 60.14 | 60.38 | 59.12 |

On QNLI and SST-2 skipping costs less than one point. On the two small tasks, MRPC and RTE, the gate, random skipping and plain training all lose 7 to 9 points against full fine-tuning.

### What this means

The gate's score picks batches better than chance, but the forward passes it spends on skipped batches cost compute. Plain training with fewer steps reaches the same accuracy for less time, and plain training at the same compute does better. Within this setup, skipping whole backward passes is a weaker use of compute than spending the same compute on plain training.

## Repository layout

```
lerna/               the Python package
  trainers/          the skipping Trainer and the skip policies
  utils/             forward-pass gate, budget selection, compared methods, run provenance, model loading
  callbacks/         Trainer callbacks: efficiency and power telemetry, LER feed, simple baselines, logging
scripts/             run launchers, result checks and statistics for every study
  diagnostics/       AMP and diagnostic-overhead harnesses
tests/               unit and integration tests
configs/             experiment, LoRA and W&B configuration
requirements/        requirement files
experiments/         PREREG_V4.md, the v4 pre-registration
docs/                design notes, decisions and the v4 supervisor sign-off
  preregistration/   pre-registrations v1 to v3 and the deviations log
  project_notes/     roadmaps, plans and working notes from the project
figures/phase1_1/    figures from the Phase 1.1 study
figures/readme/      README figures, drawn from results/ by scripts/make_readme_figures.py
results/             consolidated results of the v4 studies and the Step 5 study
```

## Code

- `lerna/trainers/true_skip_trainer.py`: Hugging Face `Trainer` subclass that skips the backward pass, the optimizer step and, by policy, the scheduler step, with mixed-precision support and per-operation instrumentation.
- `lerna/trainers/policies.py`: skip controllers (exact random, gradient-norm, phase-stratified, guarded stochastic and LER-based policies).
- `lerna/utils/forward_gate.py`: the forward-pass gate tested in the later studies.
- `lerna/utils/budget_selection.py`, `stale_selection.py`, `compared_methods.py` and `swdpp.py`: the methods of the final comparison (Rounds 12 to 20).
- `lerna/utils/run_provenance.py`: run identity and provenance records.
- `scripts/`: run launchers, result aggregation and the statistics (bootstrap intervals, equivalence and significance tests).
- `tests/`: tests for the trainer, the policies and the gate, run identity and provenance, and result validation.

## Studies and their scripts

| Study | Launcher | Plan and records |
|---|---|---|
| Phase 1.1 baselines (ModernBERT-base, GLUE) | `scripts/run_baseline_glue.py` | tag `phase1.1-pilot-frozen` |
| Phase 1.2 baselines (Ettin-150M) | `scripts/run_phase1_2_ettin.py`, `scripts/run_phase1_2_simple_baselines.py`; statistics in `scripts/phase1_2_*.py` | tag `prereg-v1` |
| Phase 1.3 matched-budget controller matrix | `scripts/run_ablation_study.py` | `docs/preregistration/` |
| Forward-pass gate (v4): Stage 0 oracle probe, Stage 2 QNLI confirmatory run, SST-2 replication | `scripts/stage0_oracle_probe.py`, `scripts/stage2_confirmatory.py`, `scripts/stage2_sst2_replication.py` | `experiments/PREREG_V4.md`, Stage 0 decision in `docs/gate_a_decision.md`, results in `results/`; tags `v4-prereg-r3` and `v4-results-final` |
| Rounds 12 to 20: compared methods, UltraBERT, causal LMs, small batch, SwDPP | `scripts/run_controller_ablation.py` | run archives in tags `thesis-records-2026-11-12` and `thesis-records-2026-11-13` |

Each launcher's docstring gives its exact command line. The pre-registered runners check that the checkout matches their pre-registration tag before they start. [`docs/preregistration/README.md`](docs/preregistration/README.md) lists the pre-registered plans, the deviations log and what each git tag marks.

## Install

```bash
git clone https://github.com/shaheryarsadaqt/LERNA.git
cd LERNA
pip install -r requirements/requirements.txt
pip install -e .
```

Python 3.10 or newer.

## Tests

```bash
pip install -e ".[dev]"
pytest tests
```

## Note on earlier versions

An earlier version of this README listed results that the experiments above do not support, including 35 to 40% energy savings and models up to 70B parameters. It was replaced in November 2026. The old text is still in the git history.

## License

MIT. See [`LICENSE`](LICENSE).

## Contact

Sheheryar Sadaqat · [LinkedIn](https://linkedin.com/in/shaheryar-sadaqat) · shaheryarsadaqat.jxt@gmail.com
