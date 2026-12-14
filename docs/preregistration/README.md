# Pre-registration records

The confirmatory studies were pre-registered: each plan was written down and frozen in git before the runs it covers.

| Document | What it covers |
|---|---|
| `FULL_EXPERIMENT_PREREGISTRATION.md` | Phase 1.3 full experiment, pre-registered on 25 September 2026 after the Gate 2 pilot re-run |
| `FULL_EXPERIMENT_PREREGISTATION_V2.md` | Amendment v2 (27 September 2026) for the QNLI confirmatory run |
| `FULL_EXPERIMENT_PREREGISTATION_V3.md` | Amendment v3 (28 September 2026), binding for the corrected QNLI confirmatory run |
| [`experiments/PREREG_V4.md`](../../experiments/PREREG_V4.md) | v4 pre-registration of the forward-pass gate studies: Stage 0, the Stage 2 QNLI confirmatory run and the SST-2 replication |
| [`docs/supervisor_signoff_v4.md`](../supervisor_signoff_v4.md) | Supervisor sign-off for v4 |
| `DEVIATIONS_LOG.md` | Deviations from the v4 plan, including each move of the `v4-prereg-r3` tag |

The V2 and V3 file names keep their original spelling ("PREREGISTATION"), because `PREREG_V4.md` cites them by that name. For the same reason, `PREREG_V4.md` and the supervisor sign-off stay at their original paths.

## Git tags

| Tag | What it marks |
|---|---|
| `prereg-v1` | Pre-registration frozen before the Phase 1.2 evaluation |
| `v4-prereg-r2`, `v4-prereg-r3` | Revisions of the v4 pre-registration (see the revision table in `PREREG_V4.md`) |
| `v4-results-final` | Analysis freeze of the v4 results |
| `prereg-history/...` | Earlier versions of the pre-registration tags (`v4-prereg`, `v4-prereg-r1`, `v4-prereg-r2`, `v4-prereg-r3`). These are the original annotated tag objects, unchanged; only their ref names were tidied in December 2026. `DEVIATIONS_LOG.md` explains why the tags moved. |
