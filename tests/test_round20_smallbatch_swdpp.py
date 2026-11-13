"""Round 20 runner extensions (13 November 2026): a fixed smaller batch, and SwDPP in its published form.

Covers lerna/utils/swdpp.py (the sampling probabilities, the draw, the epochs, the weights, the learning
states and the sampler), the trainer's _get_train_sampler hook, and the two new arms of the runner
(smallbatch_b035 and swdpp_r065) executed end to end on the CPU fixtures. All CPU-only.
"""

import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.run_controller_ablation as runner  # noqa: E402
from lerna.trainers.true_skip_trainer import TrueBackwardSkippingTrainer  # noqa: E402
from lerna.utils.stale_selection import StoredScoreError  # noqa: E402
from lerna.utils.swdpp import (  # noqa: E402
    SWDPP_LOSS_FLOOR,
    SwDPPPolicy,
    _SwDPPSampler,
    swdpp_horizon,
    swdpp_subset_size,
    weighted_sample_without_replacement,
)
from scripts.run_controller_ablation import (  # noqa: E402
    ARMS,
    COMPARED_ARMS,
    EXAMPLE_SELECTION_ARMS,
    GATE_ARMS,
    PLAIN_ARMS,
    SMALLBATCH_ARMS,
    STORED_SCORE_ARMS,
    SWDPP_ARMS,
    ExperimentConfig,
    run_dry_run,
    run_execution,
)

# the production sizes: full fine-tuning's steps and the training rows (QNLI after its probe exclusions)
PRODUCTION = {"qnli": (6548, 104231), "sst-2": (4210, 67349), "mrpc": (1150, 3668), "rte": (780, 2490)}


# --------------------------------------------------------------------------- arm lists
def test_round20_arm_lists():
    assert {"smallbatch_b035", "swdpp_r065"} <= set(ARMS) and len(ARMS) == len(set(ARMS))
    assert SMALLBATCH_ARMS == {"smallbatch_b035": {"qnli": 13, "sst-2": 13, "mrpc": 12, "rte": 13}}
    assert SWDPP_ARMS == {"swdpp_r065": 0.65}
    assert {"smallbatch_b035", "swdpp_r065"} <= set(PLAIN_ARMS)
    assert set(GATE_ARMS) | set(PLAIN_ARMS) == set(ARMS) and not set(GATE_ARMS) & set(PLAIN_ARMS)
    # SwDPP keeps per-example losses and weights its batches through the selection hook
    assert "swdpp_r065" in STORED_SCORE_ARMS and "swdpp_r065" in EXAMPLE_SELECTION_ARMS
    assert "swdpp_r065" not in COMPARED_ARMS
    # the small-batch arm is ordinary training
    assert "smallbatch_b035" not in STORED_SCORE_ARMS and "smallbatch_b035" not in EXAMPLE_SELECTION_ARMS
    assert set(SMALLBATCH_ARMS["smallbatch_b035"]) == set(runner.TASK_INPUTS)


# --------------------------------------------------------------------------- subset size and horizon
@pytest.mark.parametrize("task,m,k_sub,k_full,steps", [
    ("qnli", 36480, 1140, 3258, 2291), ("sst-2", 23572, 737, 2105, 1474),
    ("mrpc", 1283, 41, 115, 410), ("rte", 871, 28, 78, 280)])
def test_swdpp_subset_and_horizon_at_the_production_sizes(task, m, k_sub, k_full, steps):
    T, N = PRODUCTION[task]
    assert swdpp_subset_size(N, 0.65) == m == math.floor(0.35 * N)
    assert math.ceil(m / 32) == k_sub and math.ceil(N / 32) == k_full
    assert swdpp_horizon(T, N, 32, 0.65) == steps == int(math.floor(T * k_sub / k_full + 0.5))
    # about 35% of full fine-tuning's examples per epoch
    assert abs(m / N - 0.35) < 1e-3


def test_swdpp_horizon_is_whole_epochs_when_t_is():
    for e in (1, 2, 3, 10):
        for N, n in ((2490, 32), (3668, 32), (1000, 7), (64, 8)):
            T = e * math.ceil(N / n)
            m = swdpp_subset_size(N, 0.65)
            assert swdpp_horizon(T, N, n, 0.65) == e * math.ceil(m / n)


def test_swdpp_sizes_are_validated():
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), True, "0.5"):
        with pytest.raises(ValueError):
            swdpp_subset_size(100, bad)
    with pytest.raises(ValueError):
        swdpp_subset_size(1, 0.65)  # floor(0.35) = 0 examples
    for args in ((0, 100, 32, 0.65), (10, 0, 32, 0.65), (10, 100, 0, 0.65), (10.0, 100, 32, 0.65)):
        with pytest.raises(ValueError):
            swdpp_horizon(*args)
    with pytest.raises(ValueError):
        SwDPPPolicy(total_steps=24, num_examples=64, batch_size=8, full_total_steps=64, loss_floor=0.0)
    with pytest.raises(ValueError):  # the horizon must be SwDPP's for full fine-tuning's steps
        SwDPPPolicy(total_steps=25, num_examples=64, batch_size=8, full_total_steps=64)
    pol = SwDPPPolicy(total_steps=24, num_examples=64, batch_size=8, full_total_steps=64)
    assert (pol.subset_size, pol.batches_per_epoch, pol.epochs_planned) == (22, 3, 8)


# --------------------------------------------------------------------------- sampling probabilities and the draw
def test_sampling_probabilities_follow_equation_4():
    pol = SwDPPPolicy(total_steps=24, num_examples=64, batch_size=8)
    M = pol.subset_size
    p0 = pol.sampling_probabilities()
    assert np.allclose(p0, 1.0 - (1.0 - 1.0 / 64) ** M, rtol=0, atol=1e-15)  # W = 1 at the start
    rng = np.random.default_rng(5)
    w = rng.uniform(1e-6, 3.0, size=64)
    pol._w[:] = w
    p = pol.sampling_probabilities()
    assert np.allclose(p, 1.0 - (1.0 - w / w.sum()) ** M, rtol=1e-7, atol=0)  # the direct form loses digits
    assert np.all((p > 0) & (p <= 1))
    order = np.argsort(w)
    assert np.all(np.diff(p[order]) >= 0)  # higher loss, higher probability
    # tiny learning states still give a positive probability (float64, log1p/expm1)
    pol._w[:] = 1.0
    pol._w[0] = SWDPP_LOSS_FLOOR
    assert 0.0 < pol.sampling_probabilities()[0] < 1e-12


def _successive_inclusion(w, m):
    """Exact inclusion probabilities of successive sampling (each draw proportional to w among the rest)."""
    n = len(w)
    incl = np.zeros(n)
    for perm in itertools.permutations(range(n), m):
        pr, rest = 1.0, sum(w)
        for i in perm:
            pr *= w[i] / rest
            rest -= w[i]
        for i in perm:
            incl[i] += pr
    return incl


def test_weighted_sample_without_replacement_is_successive_sampling():
    w = np.array([0.5, 0.3, 0.15, 0.04, 0.01])
    exact = _successive_inclusion(w, 2)
    rng = np.random.default_rng(123)
    counts = np.zeros(5)
    reps = 40000
    for _ in range(reps):
        s = weighted_sample_without_replacement(w, 2, rng)
        assert len(s) == 2 and len(set(s.tolist())) == 2 and list(s) == sorted(s)
        counts[s] += 1
    assert np.max(np.abs(counts / reps - exact)) < 0.012
    assert abs(exact.sum() - 2.0) < 1e-12
    with pytest.raises(ValueError):
        weighted_sample_without_replacement(w, 6, rng)
    with pytest.raises(ValueError):
        weighted_sample_without_replacement(np.array([1.0, 0.0]), 1, rng)
    assert list(weighted_sample_without_replacement(w, 5, rng)) == [0, 1, 2, 3, 4]


def test_the_draw_keeps_the_high_loss_examples_and_is_seeded():
    pol = SwDPPPolicy(total_steps=10, num_examples=100, batch_size=10, prune_ratio=0.8, policy_seed=4)
    assert pol.subset_size == 20
    pol._w[:] = 0.01
    pol._w[:10] = 10.0
    order = pol.draw_epoch(0)
    assert len(order) == 20 and len(set(order)) == 20
    assert set(range(10)) <= set(order)  # P ~ 0.88 against ~0.002
    again = SwDPPPolicy(total_steps=10, num_examples=100, batch_size=10, prune_ratio=0.8, policy_seed=4)
    again._w[:] = pol._w
    again._w[:] = 0.01
    again._w[:10] = 10.0
    assert again.draw_epoch(0) == order  # same seed, same states: same draw and order
    other = SwDPPPolicy(total_steps=10, num_examples=100, batch_size=10, prune_ratio=0.8, policy_seed=5)
    other._w[:] = 0.01
    other._w[:10] = 10.0
    assert other.draw_epoch(0) != order


def test_epochs_are_drawn_in_order_and_once():
    pol = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6)  # M = 8, 2 steps per epoch
    with pytest.raises(StoredScoreError):
        pol.draw_epoch(1)
    first = pol.draw_epoch(0)
    assert pol.draw_epoch(0) == first and pol.epochs_drawn == 1  # the same epoch again: the same draw
    with pytest.raises(StoredScoreError):  # epoch 0 has not been trained yet
        pol.draw_epoch(1)
    tr = _trainer()
    _train_epoch(pol, tr, first)
    second = pol.draw_epoch(1)
    _train_epoch(pol, tr, second)
    _train_epoch(pol, tr, pol.draw_epoch(2))
    assert pol.epochs_drawn == pol.epochs_planned == 3 and pol.steps_seen == 6
    with pytest.raises(StoredScoreError):  # the run has three epochs
        pol.draw_epoch(3)


# --------------------------------------------------------------------------- the hooks
class _Instr:
    def __init__(self):
        self.batches_seen = 0


def _trainer():
    return SimpleNamespace(instr=_Instr(), _lerna_batch_uids=None)


def _logits_for(losses):
    """Two-class logits whose label-1 cross-entropy is the given value."""
    rows = []
    for L in losses:
        p1 = math.exp(-float(L))
        rows.append([0.0, math.log(p1 / (1.0 - p1)) if p1 < 1.0 else 50.0])
    return torch.tensor(rows, dtype=torch.float32)


def _train_epoch(pol, tr, order, loss_of=None):
    """Feed one drawn epoch to the policy in batches, as the Trainer does."""
    weights = []
    for b in range(0, len(order), pol.batch_size):
        uids = order[b:b + pol.batch_size]
        tr.instr.batches_seen += 1
        tr._lerna_batch_uids = list(uids)
        keep, w = pol.select_examples(tr, {"input_ids": torch.zeros((len(uids), 3), dtype=torch.long)})
        assert keep == list(range(len(uids)))
        weights.append(w)
        losses = [loss_of(u) if loss_of else 0.5 for u in uids]
        pol.observe_forward(tr, {"labels": torch.ones(len(uids), dtype=torch.long)}, _logits_for(losses))
    return weights


def test_select_examples_weights_the_batch_by_one_over_p():
    pol = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6, policy_seed=1)
    tr = _trainer()
    order = pol.draw_epoch(0)
    p0 = pol.sampling_probabilities()
    _train_epoch(pol, tr, order, loss_of=lambda u: 0.05 + 0.1 * u)
    order1 = pol.draw_epoch(1)
    p1 = pol._P.copy()
    # the learning states: trained examples got their loss (float64 from the logits), the others stayed 1
    trained = set(order)
    for u in range(20):
        want = 0.05 + 0.1 * u if u in trained else 1.0
        assert pol._w[u] == pytest.approx(want, rel=1e-5)
    assert not np.allclose(p1, p0)
    ws = _train_epoch(pol, tr, order1)
    flat = [x for w in ws for x in w]
    assert flat == pytest.approx([1.0 / p1[u] for u in order1], rel=1e-12)
    d = pol.get_diagnostics()
    assert d["max_weight"] == pytest.approx(max(1.0 / p0.min(), 1.0 / p1[order1].min()))
    assert d["pruned_examples"] == 0 and d["examples_left_out"] == 2 * (20 - 8)
    assert d["epochs"][0]["trained"] == d["epochs"][1]["trained"] == 8
    assert d["mixup"] is False and d["policy"] == "swdpp"
    json.dumps(d)  # the manifest must be able to hold it


def test_a_batch_that_is_not_the_next_slice_of_the_draw_fails():
    pol = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6)
    tr = _trainer()
    order = pol.draw_epoch(0)
    tr.instr.batches_seen = 1
    tr._lerna_batch_uids = list(order[4:8])  # the second slice first
    with pytest.raises(StoredScoreError):
        pol.select_examples(tr, {})
    pol2 = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6)
    tr2 = _trainer()
    tr2.instr.batches_seen = 1
    tr2._lerna_batch_uids = [0, 1, 2, 3]
    with pytest.raises(StoredScoreError):  # no epoch drawn: the sampler is not in use
        pol2.select_examples(tr2, {})


def test_learning_states_are_float64_and_floored():
    pol = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6)
    tr = _trainer()
    tr._lerna_batch_uids = [3, 7]
    logits = torch.tensor([[0.0, 30.0], [0.0, 2000.0]], dtype=torch.float32)  # float32 CE would be 0 for both
    pol.observe_forward(tr, {"labels": torch.ones(2, dtype=torch.long)}, logits)
    assert pol._w[3] == pytest.approx(math.log1p(math.exp(-30.0)), rel=1e-9)  # ~9.4e-14, kept
    assert pol._w[7] == SWDPP_LOSS_FLOOR  # exactly 0 in float64: floored
    tr._lerna_batch_uids = [1, 2, 4]
    with pytest.raises(StoredScoreError):
        pol.observe_forward(tr, {"labels": torch.ones(2, dtype=torch.long)}, logits)


def test_the_sampler_yields_each_epochs_draw():
    pol = SwDPPPolicy(total_steps=6, num_examples=20, batch_size=4, prune_ratio=0.6)
    s = pol.make_train_sampler(list(range(20)))
    assert isinstance(s, _SwDPPSampler) and len(s) == 8
    with pytest.raises(StoredScoreError):
        pol.make_train_sampler(list(range(21)))
    s.set_epoch(0)
    first = list(iter(s))
    assert first == [int(u) for u in pol._order] and len(set(first)) == 8
    assert list(iter(s)) == first  # a second iteration of epoch 0 reuses its draw
    loader = torch.utils.data.DataLoader(list(range(20)), batch_size=4, sampler=s)
    assert len(loader) == 2
    tr = _trainer()
    _train_epoch(pol, tr, first)
    s.set_epoch(1)
    batches = [b.tolist() for b in loader]
    assert [u for b in batches for u in b] == [int(u) for u in pol._order] and pol.current_epoch == 1


# --------------------------------------------------------------------------- the trainer's hook
def test_the_trainer_keeps_its_own_sampler_for_every_other_policy(tmp_path):
    from transformers import TrainingArguments
    from lerna.trainers.policies import AlwaysFalsePolicy

    data = [{"input_ids": torch.tensor([0.1, 0.2]), "labels": torch.tensor(0)} for _ in range(10)]
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=2, use_cpu=True,
                             report_to=[], save_strategy="no", logging_strategy="no")
    model = runner.TinyModel(hidden=2)
    tr = TrueBackwardSkippingTrainer(model=model, args=args, train_dataset=data, skip_policy=AlwaysFalsePolicy())
    s = tr._get_train_sampler(data)
    assert isinstance(s, torch.utils.data.Sampler) and not isinstance(s, _SwDPPSampler)
    pol = SwDPPPolicy(total_steps=2, num_examples=10, batch_size=2, prune_ratio=0.65)
    tr2 = TrueBackwardSkippingTrainer(model=model, args=args, train_dataset=data, skip_policy=pol)
    assert isinstance(tr2._get_train_sampler(data), _SwDPPSampler)


# --------------------------------------------------------------------------- the runner, end to end
def _cfg(arm, total_steps=64, **kw):
    d = dict(
        task="qnli", arm=arm, controller_version="legacy_v4", score_source="uniform",
        total_steps=total_steps, min_step=4, n_phases=1, max_consecutive_skips=4, policy_seed=0,
        target_skip_rate=0.5, output_dir="/tmp/test_round20", attempt_id="t20", capture_logits=True,
        lr_warmup_steps=0, probe_exclusions_file=None, probe_exclusions_hash=None, dry_run=True,
        train_batch_size=8, lr_schedule_shape="linear", lr_warmup_ratio=0.06,
    )
    d.update(kw)
    return ExperimentConfig(**d)


@pytest.mark.parametrize("T,steps,full_epochs,rest", [(64, 24, 8, 0), (60, 23, 7, 2)])
def test_swdpp_arm_executes_its_published_form(T, steps, full_epochs, rest):
    # the fixtures have one example per full fine-tuning step: N = T, batch 8
    result = run_execution(_cfg("swdpp_r065", total_steps=T))
    assert result["status"] == "OK", result.get("reason")
    res = result["result"]
    M = math.floor(0.35 * T)
    assert res["effective_total"] == steps == swdpp_horizon(T, T, 8, 0.65)
    assert res["forwards"] == res["backwards"] == res["optimizer_updates"] == res["scheduler_advances"] == steps
    assert res["skipped"] == 0 and res["forward_skipped"] == 0 and res["examples_dropped_before_forward"] == 0
    assert res["lr_warmup_steps"] == int(math.floor(0.06 * steps + 1e-9))
    assert res["final_learning_rate"] == 0.0
    sel = res["selection"]
    assert sel["policy"] == "swdpp" and sel["subset_size"] == M and sel["num_examples"] == T
    assert sel["batches_per_epoch"] == math.ceil(M / 8) and sel["full_total_steps"] == T
    assert sel["steps_seen"] == steps and sel["epochs_drawn"] == full_epochs + (1 if rest else 0)
    assert all(e["trained"] == M for e in sel["epochs"][:full_epochs])
    log = result["batch_log"]
    sizes = [r[3] for r in log]
    per_epoch = [8] * (M // 8) + ([M % 8] if M % 8 else [])
    assert sizes == (per_epoch * (full_epochs + 1))[:steps]
    assert sel["examples_trained"] == sum(sizes)
    if rest:
        assert sel["epochs"][-1]["trained"] == sum(per_epoch[:rest])
    # every example is trained whole: the scheduled batch is the trained one
    assert all(r[3] == r[7] and r[2] == r[8] for r in log)
    assert sel["max_weight"] >= sel["mean_weight"] >= sel["min_weight"] > 1.0


def test_swdpp_fails_loudly_when_the_trainer_does_not_use_its_sampler(monkeypatch):
    monkeypatch.setattr(SwDPPPolicy, "make_train_sampler", None)
    result = run_execution(_cfg("swdpp_r065"))
    assert result["status"] == "REJECTED" and result["reason"] == "policy_decision_failure"


def test_swdpp_is_reproducible_and_seed_dependent():
    a = run_execution(_cfg("swdpp_r065", policy_seed=5))
    b = run_execution(_cfg("swdpp_r065", policy_seed=5))
    c = run_execution(_cfg("swdpp_r065", policy_seed=6))
    sa, sb, sc = (x["result"]["selection"] for x in (a, b, c))
    assert sa["epochs"] == sb["epochs"] and a["batch_log"] == b["batch_log"]
    assert sa["epochs"] != sc["epochs"]


@pytest.mark.parametrize("task", ["qnli", "sst-2", "mrpc", "rte"])
def test_smallbatch_arm_trains_all_steps_on_its_tasks_batch(task):
    k = SMALLBATCH_ARMS["smallbatch_b035"][task]
    result = run_execution(_cfg("smallbatch_b035", task=task, train_batch_size=k))
    assert result["status"] == "OK", result.get("reason")
    res = result["result"]
    assert res["effective_total"] == res["forwards"] == res["backwards"] == res["scheduler_advances"] == 64
    assert res["lr_warmup_steps"] == 3 and res["final_learning_rate"] == 0.0
    assert res["selection"] is None and res["examples_dropped_before_forward"] == 0
    assert "compute_accounting" not in res
    sizes = [r[3] for r in result["batch_log"]]
    # N = 64 fixture examples per epoch, in batches of k, the last one partial
    per_epoch = [k] * (64 // k) + ([64 % k] if 64 % k else [])
    assert sizes == (per_epoch * 64)[:64]
    assert result["config"]["train_batch_size"] == k


@pytest.mark.parametrize("bs", [8, 12, 32])
def test_smallbatch_arm_refuses_another_batch_size(bs):
    result = run_execution(_cfg("smallbatch_b035", task="rte", train_batch_size=bs))
    assert result["status"] == "FAILED" and result["failure_stage"] == "train_batch_size"


def test_the_batch_size_option_is_only_for_the_small_batch_arm():
    ns = SimpleNamespace
    assert runner._batch_size_option_problem(ns(arm="smallbatch_b035", train_batch_size=13)) is None
    assert runner._batch_size_option_problem(ns(arm="full_finetune", train_batch_size=None)) is None
    assert "needs --train-batch-size" in runner._batch_size_option_problem(ns(arm="smallbatch_b035", train_batch_size=None))
    assert "only for" in runner._batch_size_option_problem(ns(arm="swdpp_r065", train_batch_size=16))
    assert "only for" in runner._batch_size_option_problem(ns(arm="lerna2_nolr_b035", train_batch_size=32))


def _main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["run_controller_ablation.py"] + argv)
    return runner.main()


def test_the_cli_takes_the_small_batch_and_refuses_it_elsewhere(monkeypatch, tmp_path, capsys):
    base = ["--task", "mrpc", "--score-source", "uniform", "--total-steps", "1150", "--min-step", "69", "--dry-run",
            "--lr-schedule-shape", "linear", "--lr-warmup-ratio", "0.06"]
    rc = _main(monkeypatch, base + ["--arm", "smallbatch_b035", "--train-batch-size", "12",
                                    "--output-dir", str(tmp_path / "a")])
    out = capsys.readouterr().out
    assert rc == 0 and json.loads(out)["config"]["train_batch_size"] == 12
    rc = _main(monkeypatch, base + ["--arm", "smallbatch_b035", "--output-dir", str(tmp_path / "b")])
    assert rc == 1 and "needs --train-batch-size" in capsys.readouterr().out
    rc = _main(monkeypatch, base + ["--arm", "plain_035", "--train-batch-size", "12", "--output-dir", str(tmp_path / "c")])
    assert rc == 1 and "only for" in capsys.readouterr().out
    rc = _main(monkeypatch, base + ["--arm", "swdpp_r065", "--output-dir", str(tmp_path / "d")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["config"]["train_batch_size"] == 32 and out["result"]["total_steps"] is None
    assert not (tmp_path / "b").exists() and not (tmp_path / "c").exists()


def test_dry_run_describes_the_round20_arms():
    r = run_dry_run(_cfg("smallbatch_b035", total_steps=6548, train_batch_size=13))
    assert r["status"] == "OK" and r["result"]["total_steps"] == 6548
    assert r["result"]["note"].endswith(runner.ROUND20_NOTES["smallbatch_b035"])
    r = run_dry_run(_cfg("swdpp_r065", total_steps=6548))
    assert r["status"] == "OK" and r["result"]["total_steps"] is None
    assert r["result"]["note"].endswith(runner.ROUND20_NOTES["swdpp_r065"])
    assert "LERNA v2)" not in r["result"]["note"]


# --------------------------------------------------------------------------- the production data path
class _WordTokenizer:
    """Tokenizer stand-in: a CLS-like 1, then one id per word, a SEP-like 2 between and after the texts."""

    pad_token_id = 0
    padding_side = "right"

    @staticmethod
    def _ids(text):
        return [3 + (sum(map(ord, w)) % 50) for w in str(text).split()]

    def __call__(self, first, second=None, truncation=True, max_length=512, **kw):
        if isinstance(first, list):
            outs = [self(a, None if second is None else b, truncation=truncation, max_length=max_length)
                    for a, b in zip(first, second if second is not None else [None] * len(first))]
            return {"input_ids": [o["input_ids"] for o in outs], "attention_mask": [o["attention_mask"] for o in outs]}
        ids = [1] + self._ids(first) + [2] + (self._ids(second) + [2] if second is not None else [])
        ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class _BagModel(torch.nn.Module):
    """Model stand-in for padded token batches: mean of the real tokens' embeddings, then a linear head."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = torch.nn.Embedding(64, 8)
        self.head = torch.nn.Linear(8, 2)

    def forward(self, input_ids, attention_mask=None, labels=None, **kw):
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        h = (self.emb(input_ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        logits = self.head(h)
        loss = torch.nn.functional.cross_entropy(logits, labels.view(-1)) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits)


@pytest.mark.parametrize("arm", ["swdpp_r065", "smallbatch_b035"])
def test_the_production_data_path_on_cpu(tmp_path, monkeypatch, arm):
    """QNLI through the production loaders: the probe exclusions, lerna_uid, the HF dataset and the collator."""
    import datasets

    def load_dataset(path, name=None, split=None, revision=None, **kw):
        n = 40 if split == "train" else 6
        return datasets.Dataset.from_dict({
            "question": [f"what is item {i} made of {'and why ' * (i % 3)}".strip() for i in range(n)],
            "sentence": [f"item {i} is made of wood {'and glue ' * (i % 4)}".strip() for i in range(n)],
            "label": [i % 2 for i in range(n)], "idx": list(range(n))})

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    monkeypatch.setattr(runner, "_load_tokenizer_production", lambda cfg: _WordTokenizer())
    monkeypatch.setattr(runner, "_load_model_production", lambda cfg: _BagModel(cfg.policy_seed))
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"probe_s_ids": [1], "probe_e_ids": [3]}))
    sha = runner._source_hash(probe)
    k = SMALLBATCH_ARMS["smallbatch_b035"]["qnli"]
    cfg = _cfg(arm, total_steps=10, dry_run=False, device="cpu", model_revision="a" * 40,
               tokenizer_revision="b" * 40, dataset_revision="c" * 40, probe_exclusions_file=str(probe),
               probe_exclusions_hash=sha, output_dir=str(tmp_path / "out"),
               train_batch_size=(k if arm == "smallbatch_b035" else 8))
    result = run_execution(cfg)
    assert result["status"] == "OK", result.get("reason")
    res = result["result"]
    sizes = [r[3] for r in result["batch_log"]]
    if arm == "swdpp_r065":
        # N = 38 after the exclusions, batch 8: 5 batches per pass; M = 13, 2 steps per epoch; T = 10 -> 4 steps
        sel = res["selection"]
        assert sel["num_examples"] == 38 and sel["subset_size"] == 13 and sel["batches_per_epoch"] == 2
        assert res["effective_total"] == 4 == swdpp_horizon(10, 38, 8, 0.65) and sizes == [8, 5, 8, 5]
        assert sel["epochs_drawn"] == 2 and [e["trained"] for e in sel["epochs"]] == [13, 13]
    else:
        assert res["effective_total"] == 10 and res["selection"] is None
        assert sizes == ([13, 13, 12] * 4)[:10]
    assert res["final_learning_rate"] == 0.0 and 0.0 <= res["final_eval_accuracy"] <= 1.0
