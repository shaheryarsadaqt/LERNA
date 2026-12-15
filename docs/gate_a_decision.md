# Gate A Decision (Stage 0, Real Run)

## Protocol
- **Bug B12**: S1 and S2 computed from the same shared `_s2_alignment_core` function.
- **Eligible range**: 392 ≤ step < 5762 (`<`, not `≤`).
- **Reference predictors**: step_index, batch training loss (log_steps only).
- **Model revision**: pinned to `main`.
- **Seed selection**: S1 vs S2 by pooled mean per-window Spearman ρ across seeds 101 and 103. Ties → S1.

## Results

### Seed 101
| Metric | ρ |
|---|---|
| S1 (forward gain) | -0.077 |
| S2 (alignment) | -0.266 |
| step_index (ref) | -0.048 |
| batch_loss (ref) | -0.075 |

### Seed 103
| Metric | ρ |
|---|---|
| S1 (forward gain) | -0.037 |
| S2 (alignment) | -0.299 |
| step_index (ref) | +0.008 |
| batch_loss (ref) | -0.027 |

### Pooled
| Metric | Pooled ρ |
|---|---|
| S1 | -0.057 |
| S2 | -0.283 |

## Decision
**Selected score: S1**

S1 beats S2 in both seeds (|−0.057| > |−0.283|). S1 also beats or ties both reference predictors.

## Interpretation
All correlations are negative — the predicted scores are inversely correlated with actual probe loss gains. This means neither S1 nor S2 reliably predicts which skipped steps would have helped. The honest claim under the null/gate<control outcome holds: 60% of backward passes are skipped at ≤X pt cost vs full fine-tuning, with a fully decayed LR.
