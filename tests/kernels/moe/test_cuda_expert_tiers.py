# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import weakref

import pytest
import torch

from vllm.distributed.eplb.expert_weights import TieredExpertWeight
from vllm.distributed.eplb.rebalance_execute import copy_rows
from vllm.model_executor.layers.fused_moe.cuda_expert_tiers import MixedExpertAllocation
from vllm.model_executor.offloader.uva import UVAExpertStager


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
@pytest.mark.parametrize("num_fast", [1, 3, 6])
def test_mixed_slots_preserve_logical_rows_after_graph_replay(dtype, num_fast):
    """Moving rows across tiers must preserve captured logical expert lookups."""
    shape = (8, 3 * 2**20 + 128)
    allocation = MixedExpertAllocation(shape, dtype, num_fast, 0)
    weight = allocation.tensor()
    assert allocation.hbm_bytes >= num_fast * shape[1] * dtype.itemsize
    assert allocation.host_bytes > 0
    reference = torch.arange(8, dtype=dtype, device="cuda")[:, None].expand(shape)
    weight.copy_(reference)
    address = weight.data_ptr()
    logical_to_physical = torch.arange(8, device="cuda")
    output = torch.empty_like(weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.index_select(weight, 0, logical_to_physical, out=output)
    for hot, cold in [(0, 7), (num_fast - 1, num_fast), (0, 6), (0, 7)]:
        row = weight[hot].clone()
        weight[hot].copy_(weight[cold])
        weight[cold].copy_(row)
        logical_to_physical.copy_(
            torch.where(
                logical_to_physical == hot,
                cold,
                torch.where(logical_to_physical == cold, hot, logical_to_physical),
            )
        )
        graph.replay()
        assert weight.data_ptr() == address
        torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_mixed_allocation_lives_until_last_tensor_view_is_released():
    allocation = MixedExpertAllocation((4, 2**21), torch.uint8, 2, 0)
    owner = weakref.ref(allocation)
    weight = allocation.tensor()
    view = weight[3]
    del allocation, weight
    gc.collect()
    assert owner() is not None
    view.fill_(17)
    assert view.sum().item() == 17 * 2**21
    del view
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("slots", [[0], [3], [0, 3]])
def test_mixed_slot_writes_invalidate_the_whole_prefetched_weight(slots):
    allocation = MixedExpertAllocation((4, 2**21), torch.uint8, 2, 0)
    weight = allocation.tensor()
    weight.fill_(3)
    weight._vllm_is_uva_offloaded = True
    stager = UVAExpertStager(min_tokens=1, prefetch=True)
    before = stager.maybe_stage(weight, 1, "w13").clone()
    tiered = TieredExpertWeight([weight[:2], weight[2:]], lambda _: stager.invalidate())
    replacement = torch.full_like(weight, 7)
    copy_rows([tiered], slots, [replacement], slots)
    after = stager.maybe_stage(weight, 1, "w13").clone()
    torch.testing.assert_close(before, torch.full_like(before, 3), rtol=0, atol=0)
    torch.testing.assert_close(after, weight, rtol=0, atol=0)
