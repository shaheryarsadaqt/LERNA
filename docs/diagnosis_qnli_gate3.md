# Step 2: Gate 3 QNLI Diagnosis Report

**Date**: 2026-09-28
**Frozen experiment SHA**: 8fc60daebfc4ce0bd84f290be095bef17df72bf9
**Diagnosis SHA**: Current working tree (post-fix)

---

## 1. Defect: Identical Accuracy Across Seeds

**Symptom**: The Gate 3 QNLI run reported identical accuracy for all 5 seeds within each arm
(e.g., full_finetune acc=0.9332 for ALL seeds 11, 13, 17, 19, 23). SE=0 and t=∞ are
mathematically impossible for five independent fine-tuning runs.

## 2. Root Cause: `collect_cell_metrics` ignores seed/fingerprint

**Location**: `scripts/gate3_qnli_confirmatory.py` (frozen SHA 8fc60da version)

The frozen SHA version had:
```python
def collect_cell_metrics(base_output_dir, seed, arm):
    f = Path(base_output_dir) / arm
    for fp_dir in sorted(f.iterdir()):
        if not fp_dir.is_dir() or len(fp_dir.name) != 16:
            continue
        completed = find_completed_attempt(base_output_dir, arm, fp_dir.name)
        if completed is None:
            continue
        ...
        return {...}  # Returns FIRST match, ignores `seed` parameter
```

**Bug**: The function iterates ALL fingerprint directories under the arm directory
(sorted alphabetically) and returns the FIRST one with completed results. The `seed`
parameter is received but NEVER used for directory filtering. This means every seed
in a given arm reads the same results.json (from the first alphabetical fingerprint).

**Evidence**:
- `full_finetune` directories sorted: `3a710d19` (seed=13) comes first alphabetically
  (before `49b95459`, `588c36bf`, `6691347f`, `83bd1486`)
- `collect_cell_metrics` returned seed=13's results for ALL 5 seeds → acc=0.9332 × 5

The `validate_cell` function (which correctly uses fingerprint) was NOT affected —
the cell validation was correct. Only the metrics collection was buggy.

## 3. Data Integrity Check: Actual results.json differ across seeds

After fixing by scanning with correct fingerprints (SHA 8fc60da manifests):

| Arm | s11 | s13 | s17 | s19 | s23 |
|-----|-----|-----|-----|-----|-----|
| full_finetune | 0.9365 | 0.9332 | 0.9308 | 0.9334 | 0.9295 |
| exact_random | 0.9314 | 0.9317 | 0.9295 | 0.9325 | 0.9306 |
| ler_guided_stratified | 0.9323 | 0.9323 | 0.9301 | 0.9319 | 0.9262 |
| phase_strat_guarded | 0.9306 | 0.9315 | 0.9303 | 0.9314 | 0.9255 |

**Note**: ler_guided_stratified seeds 11 & 13 both yield 0.9322716456159619.
This is a statistical coincidence, NOT a seed bug:
- training_seed=11 vs 13 (verified in manifests)
- policy_seed=11 vs 13
- sample_seed=11 vs 13
- train_loss: 0.23371 vs 0.23169 (DIFFERENT)
- eval_loss: 0.18636 vs 0.18815 (DIFFERENT)

The models are genuinely different; they happen to classify the same number of
eval examples correctly (5093/5463). Eval granularity is 1/5463 ≈ 0.000183.

## 4. Secondary Defect: Leftover directories from old SHA runs

5 directories without `run_manifest.json` were present from pre-frozen SHA runs:
- `full_finetune/c8532600` (seed=42)
- `exact_random/62170916` (seed=42)
- `exact_random/e867ce45` (seed=11)
- `ler_guided_stratified/4ecaff23` (seed=11)
- `phase_strat_guarded/bf39e6a2` (seed=11)

These were removed. They did NOT affect the frozen SHA run because:
`find_completed_attempt` checks for both `results.json` AND `instrumentation.json`
in `attempt-NNN/` directories, and the plan's fingerprint (at the frozen SHA)
didn't match these old directories.

## 5. SHA Drift

- MRPC smoke: d5663f3
- QNLI phase 3 fix: 6bfd2b2
- QNLI frozen SHA: 8fc60da
- The frozen SHA rule requires the experiment SHA to match the pre-registration.
  Pre-registration v2 was updated after the run (a violation). Pre-registration v3
  must be committed BEFORE any new plan generation.

## 6. Fix Applied

1. `collect_cell_metrics` signature changed to `(base_output_dir, arm, fingerprint)`
2. Both call sites updated: line 395 (cached path) and line 455 (fresh-run path)
3. Added `--analyze-only` mode for re-analysis without preflight
4. Added `discover_existing_cells` to scan manifests for existing cells
5. Fixed validator rule: `len(set(vals)) < len(vals)` instead of `== 1`
6. Added `matrix_invalidated` field to summary JSON

## 7. Corrected Analysis Results

| Test | Result |
|------|--------|
| Primary (paired t-test) | Mean Δ −0.000586, t(4)=−0.666, **NOT SIGNIFICANT** |
| Secondary (TOST non-inf.) | Mean Δ −0.002123, CI lower −0.004564, **PASS** |
| Overhead | lgs 109.0 ms vs exact_random 90.2 ms, **Δ +18.8 ms** |
| Validator | matrix_invalidated=True (coincidence, documented) |
