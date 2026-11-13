"""Round 20 (13 Nov 2026): SwDPP in its published form, under LERNA's protocol.

SwDPP: Huang, Zhou, Huang and Ding, "Efficient Training Acceleration via Sample-Wise Dynamic
Probabilistic Pruning", IEEE Signal Processing Letters 31:3034-3038, 2024. Its Section II and
Algorithm 1:
  - every example i has a learning state w_i, its loss at its last forward pass; W = 1 at the start;
  - each epoch t draws a subset S_t of M = (1 - r) N examples (r the pruning rate, N the data) according
    to the sampling probability
        P_t(z_i) = 1 - (1 - w_i / sum_j w_j)^M                                        (eq. 4);
  - S_t is cut into mini-batches of the usual size, so an epoch has ceil(M / n) optimizer steps instead
    of ceil(N / n): the run trains fewer steps, each on a full batch;
  - each example's loss is rescaled by xi_t = 1 / P_t (eq. 10, "as in InfoBatch"), the batch loss being
    the mean over the batch;
  - after the forward pass the learning states of the trained examples are updated; the others keep
    their values;
  - at its high pruning rate (70%) part of each batch is mixed with pruned images (probabilistic Mixup).

Here:
  - the pruning rate is r = 0.65, so M = floor(0.35 N) and an epoch costs about 35% of a full epoch, the
    compute of LERNA v2 at 35%;
  - the run trains as many epochs as full fine-tuning: round(T x ceil(M / n) / ceil(N / n)) steps, T being
    full fine-tuning's steps and n the batch size (swdpp_horizon), with its own learning-rate schedule
    over them, as the paper's OneCycle schedule runs over its pruned epochs and as plain training on
    35% of the steps does;
  - S_t holds M distinct examples, drawn without replacement with probability proportional to P_t
    (Algorithm 1, step 3, which says no more), by Efraimidis and Spirakis's keys u^(1 / P): the M
    largest of log(u) / P. Their order is then shuffled. Each epoch's draw uses its own random stream,
    seeded by the policy seed and the epoch;
  - the learning state is each example's cross-entropy computed in float64 from its logits at its last
    forward pass, floored at 1e-12 so that P_t > 0;
  - no Mixup: the paper uses it only at its high pruning rate, and it mixes images, for which token
    sequences have no direct counterpart.

The policy supplies the Trainer's sampler (make_train_sampler; the trainer's _get_train_sampler hook).
The sampler draws S_t when an epoch's iteration starts, so the draw sees every loss of the epoch before.
select_examples keeps every example of a batch and returns its weights 1 / P_t; it also checks that the
batch is the next slice of the epoch's drawn order, so a run fails loudly if the sampler is not the one
the Trainer uses. Nothing is dropped inside a batch (pruned_examples stays 0): the pruning is the
examples left out of each epoch's draw (examples_left_out).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from lerna.utils.stale_selection import StoredScoreError, _batch_uids

SWDPP_LOSS_FLOOR = 1e-12
SWDPP_SEED_TAG = 2020  # separates the draws' random streams from every other policy's


def _positive_int(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} must be a positive int, got {v!r}")
    return int(v)


def _prune_ratio(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
            or not 0.0 < float(v) < 1.0:
        raise ValueError(f"prune_ratio must be a finite number in (0, 1), got {v!r}")
    return float(v)


def swdpp_subset_size(num_examples: int, prune_ratio: float) -> int:
    """M = floor((1 - r) N), the examples drawn for each epoch (at least 1)."""
    n_ex = _positive_int("num_examples", num_examples)
    r = _prune_ratio(prune_ratio)
    m = int(math.floor((1.0 - r) * n_ex + 1e-9))
    if m < 1:
        raise ValueError(f"pruning rate {r} leaves no example of {n_ex}")
    return m


def weighted_sample_without_replacement(weights: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m distinct indices drawn one after another, each with probability proportional to its weight among
    those not yet drawn (successive sampling), by Efraimidis and Spirakis's keys: the m largest of
    log(u) / weight, u uniform. Returned sorted (the draw is a set; the caller orders it)."""
    w = np.asarray(weights, dtype=np.float64)
    n = int(w.shape[0])
    if not 1 <= int(m) <= n:
        raise ValueError(f"cannot draw {m} of {n}")
    if not np.all(np.isfinite(w)) or not np.all(w > 0.0):
        raise ValueError("weights must be positive and finite")
    u = rng.random(n)
    with np.errstate(divide="ignore"):
        keys = np.log(u) / w  # log of u^(1/w); u = 0 gives -inf, never among the largest unless needed
    if int(m) == n:
        return np.arange(n)
    return np.sort(np.argpartition(keys, n - int(m))[n - int(m):])


def swdpp_horizon(total_steps: int, num_examples: int, batch_size: int, prune_ratio: float) -> int:
    """SwDPP's steps when full fine-tuning runs total_steps: as many epochs, each of ceil(M / n) steps.

    round(T x ceil(M / n) / ceil(N / n)), rounding halves up. With T a whole number E of epochs this is
    E x ceil(M / n).
    """
    t = _positive_int("total_steps", total_steps)
    n = _positive_int("batch_size", batch_size)
    m = swdpp_subset_size(num_examples, prune_ratio)
    full_epoch = int(math.ceil(int(num_examples) / n))
    sub_epoch = int(math.ceil(m / n))
    return max(1, int(math.floor(t * sub_epoch / full_epoch + 0.5)))


class _SwDPPSampler(torch.utils.data.Sampler):
    """The Trainer's sampler for SwDPP: each epoch yields that epoch's drawn subset, in its shuffled order.

    The Trainer (through accelerate's DataLoaderShard) calls set_epoch(e) before each epoch's iteration;
    without it, the next undrawn epoch is used. A second iteration in the same epoch reuses that epoch's
    draw.
    """

    def __init__(self, policy: "SwDPPPolicy"):
        # torch's Sampler.__init__ does nothing that this sampler needs (and its signature varies)
        self.policy = policy
        self._epoch: Optional[int] = None

    def __len__(self) -> int:
        return self.policy.subset_size

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        epoch = self._epoch if self._epoch is not None else self.policy.epochs_drawn
        return iter(self.policy.draw_epoch(epoch))


class SwDPPPolicy:
    """SwDPP: each epoch, M examples drawn by P_t = 1 - (1 - w / sum w)^M, trained in full batches, weighted 1 / P_t."""

    name = "swdpp"

    def __init__(
        self,
        *,
        total_steps: int,
        num_examples: int,
        batch_size: int,
        prune_ratio: float = 0.65,
        full_total_steps: Optional[int] = None,
        policy_seed: int = 0,
        loss_floor: float = SWDPP_LOSS_FLOOR,
    ):
        self.total_steps = _positive_int("total_steps", total_steps)
        self.num_examples = _positive_int("num_examples", num_examples)
        self.batch_size = _positive_int("batch_size", batch_size)
        self.prune_ratio = _prune_ratio(prune_ratio)
        if isinstance(loss_floor, bool) or not isinstance(loss_floor, (int, float)) \
                or not math.isfinite(float(loss_floor)) or not float(loss_floor) > 0.0:
            raise ValueError(f"loss_floor must be a positive finite number, got {loss_floor!r}")
        if isinstance(policy_seed, bool) or not isinstance(policy_seed, int) or policy_seed < 0:
            raise ValueError(f"policy_seed must be a non-negative int, got {policy_seed!r}")
        self.loss_floor = float(loss_floor)
        self.policy_seed = int(policy_seed)
        self.subset_size = swdpp_subset_size(self.num_examples, self.prune_ratio)
        self.batches_per_epoch = int(math.ceil(self.subset_size / self.batch_size))
        self.full_batches_per_epoch = int(math.ceil(self.num_examples / self.batch_size))
        self.full_total_steps = None
        if full_total_steps is not None:
            self.full_total_steps = _positive_int("full_total_steps", full_total_steps)
            want = swdpp_horizon(self.full_total_steps, self.num_examples, self.batch_size, self.prune_ratio)
            if want != self.total_steps:
                raise ValueError(
                    f"total_steps={self.total_steps}, but SwDPP's horizon for {self.full_total_steps} full steps, "
                    f"{self.num_examples} examples and batch {self.batch_size} is {want}"
                )
        self.epochs_planned = int(math.ceil(self.total_steps / self.batches_per_epoch))
        # learning states: W = 1 (Algorithm 1, step 1)
        self._w = np.ones(self.num_examples, dtype=np.float64)
        self._P: Optional[np.ndarray] = None
        self._order: Optional[np.ndarray] = None
        self._seen_epoch: Optional[np.ndarray] = None
        self._pos = 0
        self.current_epoch = -1
        self.epochs_drawn = 0
        self.epoch_stats: List[Dict] = []
        self.steps_seen = 0
        self.examples_trained = 0
        self.examples_left_out = 0
        self.pruned_examples = 0  # nothing is dropped inside a batch
        self.extra_forward_padded_tokens = 0  # no scoring pass: the losses come from the training forward
        self.max_weight: Optional[float] = None
        self.min_weight: Optional[float] = None
        self.weight_sum = 0.0
        self.states_updated = 0
        self.ever_trained = np.zeros(self.num_examples, dtype=bool)

    # ------------------------------------------------------------------ the draw
    def sampling_probabilities(self) -> np.ndarray:
        """P_t(z_i) = 1 - (1 - w_i / sum_j w_j)^M from the current learning states (float64)."""
        w = self._w
        q = w / float(w.sum())
        p = -np.expm1(float(self.subset_size) * np.log1p(-q))
        if not np.all(np.isfinite(p)) or not np.all(p > 0.0) or not np.all(p <= 1.0):
            raise StoredScoreError("SwDPP sampling probabilities outside (0, 1]")
        return p

    def draw_epoch(self, epoch: int) -> List[int]:
        """Draw (or return the already drawn) subset of `epoch`, in its training order."""
        epoch = int(epoch)
        if epoch == self.current_epoch and self._order is not None:
            return [int(u) for u in self._order]
        if epoch != self.epochs_drawn:
            raise StoredScoreError(
                f"SwDPP epoch {epoch} requested after {self.epochs_drawn} drawn epochs (the epochs must be drawn in order)"
            )
        if self.current_epoch >= 0 and self._pos != self.subset_size:
            raise StoredScoreError(
                f"SwDPP epoch {self.current_epoch} ended after {self._pos} of its {self.subset_size} examples"
            )
        if self.epochs_drawn >= self.epochs_planned:
            raise StoredScoreError(f"SwDPP was asked for epoch {epoch}, but the run has {self.epochs_planned} epochs")
        p = self.sampling_probabilities()
        rng = np.random.default_rng([self.policy_seed, SWDPP_SEED_TAG, epoch])
        m, n_ex = self.subset_size, self.num_examples
        chosen = weighted_sample_without_replacement(p, m, rng)
        order = rng.permutation(chosen)
        if order.shape[0] != m or np.unique(order).shape[0] != m:
            raise StoredScoreError("SwDPP drew a subset of the wrong size")
        self._P = p
        self._order = order
        self._seen_epoch = np.zeros(n_ex, dtype=bool)
        self._pos = 0
        self.current_epoch = epoch
        self.epochs_drawn += 1
        self.examples_left_out += n_ex - m
        xi = 1.0 / p[order]
        self.epoch_stats.append({
            "epoch": epoch,
            "drawn": int(m),
            "trained": 0,
            "p_sum": float(p.sum()),
            "p_min": float(p.min()),
            "p_max": float(p.max()),
            "w_mean": float(self._w.mean()),
            "w_min": float(self._w.min()),
            "w_max": float(self._w.max()),
            "xi_min_drawn": float(xi.min()),
            "xi_max_drawn": float(xi.max()),
            "xi_mean_drawn": float(xi.mean()),
            "never_trained_before": int((~self.ever_trained).sum()),
        })
        return [int(x) for x in order]

    # ------------------------------------------------------------------ the trainer's hooks
    def make_train_sampler(self, train_dataset=None, *args, **kwargs) -> _SwDPPSampler:
        if train_dataset is not None:
            try:
                n = len(train_dataset)
            except TypeError:
                n = None
            if n is not None and n != self.num_examples:
                raise StoredScoreError(f"SwDPP was built for {self.num_examples} examples; the training data has {n}")
        return _SwDPPSampler(self)

    def _decision_index(self, trainer) -> int:
        seen = int(trainer.instr.batches_seen)
        if seen < 1:
            raise StoredScoreError("selection requested before any batch was seen")
        return seen - 1

    def select_examples(self, trainer, inputs):
        """Keep the whole batch; weight each example 1 / P_t. The batch must be the epoch's next slice."""
        t = self._decision_index(trainer)
        if t != self.steps_seen:
            raise StoredScoreError(f"SwDPP got decision {t} after {self.steps_seen} batches")
        if self._order is None:
            raise StoredScoreError("SwDPP got a batch before any epoch was drawn (is its sampler in use?)")
        uids = _batch_uids(trainer)
        n = len(uids)
        if n < 1 or n > self.batch_size:
            raise StoredScoreError(f"SwDPP got a batch of {n} examples (batch size {self.batch_size})")
        want = [int(u) for u in self._order[self._pos:self._pos + n]]
        if uids != want:
            raise StoredScoreError(
                f"SwDPP batch {t} is not the next slice of epoch {self.current_epoch}'s draw "
                f"(position {self._pos}); the Trainer is not using the SwDPP sampler"
            )
        self._pos += n
        self.steps_seen += 1
        self.examples_trained += n
        self.epoch_stats[-1]["trained"] += n
        idx = np.asarray(uids, dtype=np.int64)
        self._seen_epoch[idx] = True
        self.ever_trained[idx] = True
        weights = (1.0 / self._P[idx]).astype(np.float64)
        wmax, wmin = float(weights.max()), float(weights.min())
        self.max_weight = wmax if self.max_weight is None else max(self.max_weight, wmax)
        self.min_weight = wmin if self.min_weight is None else min(self.min_weight, wmin)
        self.weight_sum += float(weights.sum())
        return list(range(n)), [float(x) for x in weights]

    def observe_forward(self, trainer, inputs, logits) -> None:
        """Update the learning states of the examples the forward pass trained on (Algorithm 1, step 13)."""
        uids = _batch_uids(trainer)
        labels = inputs.get("labels") if hasattr(inputs, "get") else None
        if not isinstance(logits, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise StoredScoreError("SwDPP needs the batch's logits and labels")
        with torch.no_grad():
            ce = torch.nn.functional.cross_entropy(
                logits.detach().to(torch.float64), labels.view(-1).long(), reduction="none"
            )
        losses = ce.to("cpu").numpy()
        if losses.shape[0] != len(uids):
            raise StoredScoreError(f"{losses.shape[0]} losses for {len(uids)} ids")
        if not np.all(np.isfinite(losses)):
            raise StoredScoreError("non-finite per-example loss")
        self._w[np.asarray(uids, dtype=np.int64)] = np.maximum(losses, self.loss_floor)
        self.states_updated += len(uids)

    def should_skip(self, trainer, model, inputs) -> bool:
        return False

    def get_diagnostics(self) -> dict:
        return {
            "policy": self.name,
            "prune_ratio": self.prune_ratio,
            "num_examples": self.num_examples,
            "subset_size": self.subset_size,
            "batch_size": self.batch_size,
            "batches_per_epoch": self.batches_per_epoch,
            "full_batches_per_epoch": self.full_batches_per_epoch,
            "total_steps": self.total_steps,
            "full_total_steps": self.full_total_steps,
            "epochs_planned": self.epochs_planned,
            "epochs_drawn": self.epochs_drawn,
            "steps_seen": self.steps_seen,
            "examples_trained": self.examples_trained,
            "examples_left_out": self.examples_left_out,
            "examples_never_trained": int((~self.ever_trained).sum()),
            "pruned_examples": self.pruned_examples,
            "extra_forward_padded_tokens": self.extra_forward_padded_tokens,
            "states_updated": self.states_updated,
            "loss_floor": self.loss_floor,
            "mixup": False,
            "sampling": "without replacement, proportional to P_t (Efraimidis-Spirakis keys)",
            "max_weight": self.max_weight,
            "min_weight": self.min_weight,
            "mean_weight": (self.weight_sum / self.examples_trained) if self.examples_trained else None,
            "epochs": [dict(e) for e in self.epoch_stats],
        }


__all__ = ["SwDPPPolicy", "swdpp_horizon", "swdpp_subset_size", "weighted_sample_without_replacement",
           "SWDPP_LOSS_FLOOR"]
