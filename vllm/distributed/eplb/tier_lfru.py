# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frequency and recency of logical experts for single-rank memory tiers."""

import math

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["step"])
def _observe(
    counts,
    physical_to_logical,
    frequency,
    last_seen,
    fast_slots,
    access_counts,
    step,
    decay: tl.constexpr,
    num_experts: tl.constexpr,
    block: tl.constexpr,
):
    layer = tl.program_id(0)
    slot = tl.arange(0, block)
    valid = slot < num_experts
    physical = layer * num_experts + slot
    logical = tl.load(physical_to_logical + physical, valid, 0)
    offset = layer * num_experts + logical
    count = tl.load(counts + physical, valid, 0).to(tl.int64)
    used = count > 0
    old_frequency = tl.load(frequency + offset, valid, 0)
    old_last_seen = tl.load(last_seen + offset, valid, 0)
    tl.store(frequency + offset, old_frequency * decay + used, valid)
    tl.store(last_seen + offset, tl.where(used, step, old_last_seen), valid)
    fast = slot < tl.load(fast_slots + layer)
    totals = access_counts + layer * 4
    tl.store(totals, tl.load(totals) + tl.sum(tl.where(fast, count, 0)))
    tl.store(totals + 1, tl.load(totals + 1) + tl.sum(count))
    tl.store(totals + 2, tl.load(totals + 2) + tl.sum((used & fast).to(tl.int64)))
    tl.store(totals + 3, tl.load(totals + 3) + tl.sum(used.to(tl.int64)))


class TierLfruHistory:
    """One observation per real forward, including nonresident experts.

    Each selected expert contributes once regardless of token multiplicity.
    `physical_to_logical` must be a permutation, sampled before EPLB publishes
    the next placement. History is indexed by logical identity throughout.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        device: torch.device,
        half_life: float,
        recency_scale: float,
        fast_slots: list[int] | None = None,
    ) -> None:
        if half_life <= 0 or recency_scale <= 0:
            raise ValueError("LFRU half-life and recency scale must be positive")
        self.frequency = torch.zeros(
            (num_layers, num_experts), dtype=torch.float32, device=device
        )
        self.last_seen = torch.zeros(
            (num_layers, num_experts), dtype=torch.int64, device=device
        )
        if fast_slots is None:
            fast_slots = [num_experts] * num_layers
        if len(fast_slots) != num_layers or any(
            not 0 <= fast <= num_experts for fast in fast_slots
        ):
            raise ValueError("LFRU needs a valid fast-slot count per layer")
        self.fast_slots = torch.tensor(fast_slots, device=device, dtype=torch.int32)
        self.access_counts = torch.zeros(
            (num_layers, 4), device=device, dtype=torch.int64
        )
        """Per layer: fast/total routed tokens, fast/total distinct expert accesses."""
        self.step = 0
        self.decay = math.exp2(-1.0 / half_life)
        self.recency_scale = recency_scale

    def warmup(self, counts: torch.Tensor, physical_to_logical: torch.Tensor) -> None:
        """Compile with the serving buffers before accepting requests."""
        self.observe(counts, physical_to_logical)
        self.frequency.zero_()
        self.last_seen.zero_()
        self.access_counts.zero_()
        self.step = 0

    def observe(self, counts: torch.Tensor, physical_to_logical: torch.Tensor) -> None:
        if counts.shape != self.frequency.shape or not counts.is_contiguous():
            raise ValueError("LFRU needs one contiguous counter per expert slot")
        if (
            physical_to_logical.shape != counts.shape
            or not physical_to_logical.is_contiguous()
        ):
            raise ValueError("LFRU needs a contiguous physical-to-logical permutation")
        self.step += 1
        _observe[(counts.shape[0],)](
            counts,
            physical_to_logical,
            self.frequency,
            self.last_seen,
            self.fast_slots,
            self.access_counts,
            self.step,
            self.decay,
            counts.shape[1],
            triton.next_power_of_2(counts.shape[1]),
            enable_fp_fusion=False,
        )

    def scores(self) -> torch.Tensor:
        """An immutable device snapshot for the asynchronous placement worker."""
        age = (self.step - self.last_seen).float()
        return self.frequency / (1 + age / self.recency_scale)
