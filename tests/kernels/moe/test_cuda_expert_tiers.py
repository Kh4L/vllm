# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import weakref

import pytest
import torch

from types import SimpleNamespace

from vllm.distributed.eplb.expert_weights import TieredExpertWeight
from vllm.distributed.eplb.rebalance_execute import copy_rows
from vllm.model_executor.layers.fused_moe.cuda_expert_tiers import (
    CudaExpertTiers,
    MixedExpertAllocation,
    _num_moe_layers,
)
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


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_staging_aliases_hot_bytes_and_copies_the_partial_cold_row(dtype):
    shape = (4, 3 * 2**20 + 128)
    allocation = MixedExpertAllocation(shape, dtype, 2, 0)
    weight = allocation.tensor()
    weight.fill_(3)
    buffer = allocation.staging_buffer()
    assert 0 < buffer.allocated_bytes < allocation.reserved_bytes
    assert buffer.allocated_bytes == allocation.host_bytes
    assert allocation.hbm_bytes % (shape[1] * dtype.itemsize) != 0
    buffer.copy_(weight, non_blocking=True)
    staged = buffer.for_weight(weight)
    torch.testing.assert_close(staged, weight, rtol=0, atol=0)

    # Ordered writes through the original hot mapping are visible in its alias.
    weight[0].fill_(11)
    weight[-1].fill_(13)
    torch.testing.assert_close(staged[0], weight[0], rtol=0, atol=0)
    assert staged[-1, -1].item() == 3
    buffer.copy_(weight, non_blocking=True)
    torch.testing.assert_close(staged, weight, rtol=0, atol=0)


def _tiered_layer(value, shape=(4, 1024, 3073), host_budget=8 * 2**20):
    layer = torch.nn.Module()
    for name in ("w13_weight", "w2_weight"):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.full(shape, value, dtype=torch.uint8, device="cuda"),
                requires_grad=False,
            ),
        )
    tiers = CudaExpertTiers(shape[0], host_budget)
    tiers.attach(layer)
    tiers.finalize(layer, None)
    return layer, tiers


@pytest.mark.parametrize("prefetch", [False, True])
def test_staged_layers_keep_their_hot_rows_when_cold_storage_is_reused(prefetch):
    layers = [_tiered_layer(value)[0] for value in (3, 7, 11)]
    stager = UVAExpertStager(min_tokens=1, prefetch=prefetch)
    snapshots = []
    for step in range(4):
        for layer in layers:
            weight = layer.w13_weight
            staged = stager.maybe_stage(weight, 1, "w13")
            snapshots.append((staged.clone(), weight.clone()))
        for index, layer in enumerate(layers):
            layer.w13_weight[0].fill_(20 + step + index)
            layer.w13_weight[-1].fill_(40 + step + index)
        stager.invalidate()
    for staged, reference in snapshots:
        torch.testing.assert_close(staged, reference, rtol=0, atol=0)


def test_staged_view_keeps_hot_and_cold_backing_alive_after_buffer_release():
    allocation = MixedExpertAllocation((4, 2**21), torch.uint8, 2, 0)
    owner = weakref.ref(allocation)
    weight = allocation.tensor()
    weight.fill_(3)
    buffer = allocation.staging_buffer()
    buffer.copy_(weight, non_blocking=True)
    staged = buffer.for_weight(weight)
    del allocation, weight, buffer
    gc.collect()
    assert owner() is not None
    staged.fill_(17)
    assert staged.sum().item() == 17 * staged.numel()
    del staged
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("prefetch", [False, True])
def test_no_staging_copy_when_page_rounding_keeps_every_byte_in_hbm(prefetch):
    layer, tiers = _tiered_layer(3, shape=(4, 16, 16), host_budget=1024)
    assert tiers.num_fast < 4 and tiers.host_bytes == 0
    stager = UVAExpertStager(min_tokens=1, prefetch=prefetch)
    assert stager.maybe_stage(layer.w13_weight, 1, "w13") is layer.w13_weight


def test_finalized_replacement_parameter_preserves_the_staging_mapping():
    layer, tiers = _tiered_layer(3)
    address = layer.w13_weight.data_ptr()
    layer.w13_weight = torch.nn.Parameter(
        torch.full_like(layer.w13_weight, 7), requires_grad=False
    )
    tiers.finalize(layer, None)
    assert layer.w13_weight.data_ptr() == address
    stager = UVAExpertStager(min_tokens=1, prefetch=True)
    staged = stager.maybe_stage(layer.w13_weight, 1, "w13")
    torch.testing.assert_close(staged, torch.full_like(staged, 7), rtol=0, atol=0)


def test_num_moe_layers_handles_hybrid_patterns_and_dense_prefixes():
    assert _num_moe_layers(SimpleNamespace(num_hidden_layers=52, first_k_dense_replace=4)) == 48
    assert (
        _num_moe_layers(
            SimpleNamespace(
                num_hidden_layers=52,
                ffn_layer_types=["dense"] * 16 + ["moe"] * 36,
            )
        )
        == 36
    )
    assert (
        _num_moe_layers(
            SimpleNamespace(
                num_hidden_layers=4,
                hybrid_layer_pattern="M-ME*EM-",
            )
        )
        == 2
    )
    assert (
        _num_moe_layers(
            SimpleNamespace(
                num_hidden_layers=4,
                hybrid_override_pattern="MEM*E",
            )
        )
        == 2
    )
    with pytest.raises(ValueError, match="consecutive MoE decoder layers"):
        _num_moe_layers(SimpleNamespace(num_hidden_layers=32, moe_layer_freq=2))

