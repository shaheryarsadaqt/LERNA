# LERNA: Learning Efficiency Ratio Navigation and Adaptation

Master's thesis research at Harbin Institute of Technology, Shenzhen, on whether a transformer fine-tuning run can skip a set share of its mini-batch backward passes and keep its validation accuracy.

> **Status:** research prototype. A journal manuscript is in preparation. All numbers below are validation accuracy on GLUE tasks with one 150M-parameter encoder.

## What LERNA does

Every scheduled batch gets a forward pass. After it, a controller decides whether the batch also gets a backward pass:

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

### 60% of the backward passes skipped (QNLI, 24 seeds)

| Arm | Accuracy (%) | Backward passes | Forward passes | Elapsed time |
|---|---:|---:|---:|---:|
| Full fine-tuning | 93.13 | 6,548 | 6,548 | 1,706 s |
| LERNA gate | 92.65 | 2,619 | 6,548 | 1,038 s |
| Random skipping | 92.51 | 2,619 | 6,548 | 1,036 s |
| Plain training, fewer steps | 92.64 | 2,619 | 2,619 | 682 s |

In a pre-registered follow-up on the same setting (216 runs, fp32), the gate scored 0.14 points above random skipping (95% CI +0.02 to +0.26). Against plain training that used the same measured compute, it scored 0.32 points lower (95% CI −0.45 to −0.19).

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
results/             consolidated results of the v4 forward-pass gate studies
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
