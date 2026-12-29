# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When `--cpu-offload-per-expert` puts routed expert slots in tiers: only with
the flag, a budget, UVA and a platform that implements the tiers, and only
with EPLB, which places the experts."""

import pytest
from transformers import PreTrainedConfig

import vllm.config.parallel as parallel_config_module
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig
from vllm.config.parallel import EPLBConfig
from vllm.model_executor.layers.fused_moe import expert_slot_tiers as est
from vllm.model_executor.layers.fused_moe.cuda_expert_tiers import _num_moe_layers
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_mxfp4_moe import (
    FlashInferCuteDSLMxfp4Experts,
)
from vllm.platforms.interface import Platform, PlatformEnum


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ({"first_k_dense_replace": 1}, 3),
        ({"ffn_layer_types": ["dense", "moe", "dense", "moe"]}, 2),
        ({"hybrid_layer_pattern": "M-ME*EM-"}, 2),
        ({"hybrid_override_pattern": "MEM*E"}, 2),
    ],
)
def test_cuda_tiers_budget_only_moe_layers(layout, expected):
    assert _num_moe_layers(PreTrainedConfig(num_hidden_layers=4, **layout)) == expected


def test_cuda_tiers_reject_unsupported_moe_frequency():
    with pytest.raises(ValueError, match="consecutive MoE decoder layers"):
        _num_moe_layers(PreTrainedConfig(num_hidden_layers=4, moe_layer_freq=2))


def _config(gb=1.0, per_expert=True, **kwargs) -> OffloadConfig:
    uva = UVAOffloadConfig(cpu_offload_gb=gb, cpu_offload_per_expert=per_expert)
    return OffloadConfig(uva=uva, **kwargs)


class _TierPlatform(Platform):
    """A platform with EPLB and expert slot tiers; `tiers` is what it returns
    for every layer."""

    _enum = PlatformEnum.OOT
    tiers: object = None

    @classmethod
    def supports_eplb(cls) -> bool:
        return True

    @classmethod
    def supports_expert_slot_tiers(cls) -> bool:
        return True

    @classmethod
    def get_expert_slot_tiers(cls, *args, **kwargs):
        return cls.tiers


class _NoTierPlatform(_TierPlatform):
    @classmethod
    def supports_expert_slot_tiers(cls) -> bool:
        return False


@pytest.fixture
def tiered(monkeypatch):
    monkeypatch.setattr(est, "current_platform", _TierPlatform())
    monkeypatch.setattr(parallel_config_module, "current_platform", _TierPlatform())
    monkeypatch.setattr("vllm.config.vllm.current_platform", _TierPlatform())
    monkeypatch.setattr(
        "vllm.utils.platform_utils.is_uva_available", lambda: True, raising=True
    )
    monkeypatch.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", raising=False)
    return monkeypatch


def _vllm_config(offload: OffloadConfig, eplb: bool, **parallel) -> VllmConfig:
    parallel_config = ParallelConfig(
        enable_eplb=eplb,
        enable_expert_parallel=eplb,
        eplb_config=EPLBConfig(communicator="torch_gloo", use_async=False),
        **parallel,
    )
    return VllmConfig(parallel_config=parallel_config, offload_config=offload)


def test_tier_communicator_auto_avoids_nixl(tiered):
    tiered.setattr("vllm.distributed.nixl_utils.is_nixl_available", lambda: True)
    pc = ParallelConfig(enable_eplb=True, enable_expert_parallel=True)
    assert pc.eplb_config.communicator == "nixl"
    config = VllmConfig(parallel_config=pc, offload_config=_config())
    assert config.parallel_config.eplb_config.communicator == "torch_gloo"


@pytest.mark.parametrize("backend", ["nixl", "symm_mem"])
def test_tier_communicator_rejects_explicit_registration(tiered, backend):
    pc = ParallelConfig(
        enable_eplb=True,
        enable_expert_parallel=True,
        eplb_config=EPLBConfig(communicator=backend),
    )
    with pytest.raises(ValueError, match="cannot register tiered"):
        VllmConfig(parallel_config=pc, offload_config=_config())


def test_selected_only_with_the_flag_a_budget_and_a_platform(tiered):
    assert est.selects_expert_tiers(_config())
    assert not est.selects_expert_tiers(_config(gb=0))
    assert not est.selects_expert_tiers(_config(per_expert=False))
    assert not est.selects_expert_tiers(
        _config(prefetch=PrefetchOffloadConfig(offload_group_size=4))
    )
    tiered.setattr(est, "current_platform", _NoTierPlatform())
    assert not est.selects_expert_tiers(_config())


def test_refused_when_uva_is_disabled_or_unavailable(tiered):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    tiered.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    with pytest.raises(ValueError, match="VLLM_WEIGHT_OFFLOADING_DISABLE_UVA"):
        create_offloader(_config())
    # Without the flag the regular offloader takes it, with its copy fallback.
    offloader = create_offloader(_config(per_expert=False))
    assert isinstance(offloader, UVAOffloader) and not offloader.uva_offloading
    tiered.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA")
    tiered.setattr("vllm.utils.platform_utils.is_uva_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        est.selects_expert_tiers(_config())


def test_the_offloader_leaves_the_budget_to_the_slots(tiered):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    offloader = create_offloader(_config(gb=8))
    assert isinstance(offloader, UVAOffloader)
    assert offloader.cpu_offload_max_bytes == 0


def test_needs_eplb_before_any_weight_loads(tiered):
    with pytest.raises(ValueError, match="--enable-eplb"):
        _vllm_config(_config(), eplb=False)


def test_refuses_elastic_ep(tiered):
    # Elastic EP reshards experts by data_ptr(); tiered slots have none.
    with pytest.raises(ValueError, match="elastic EP"):
        _vllm_config(_config(), eplb=True, enable_elastic_ep=True)


def test_one_ep_rank_needs_tiers(tiered):
    _vllm_config(_config(), eplb=True)  # one rank, tiers: allowed
    with pytest.raises(ValueError, match="EPLB requires"):
        _vllm_config(_config(per_expert=False), eplb=True)
    # The flag on a platform without tiers falls back to module order, and
    # EPLB on one rank would have nothing to do.
    tiered.setattr(est, "current_platform", _NoTierPlatform())
    with pytest.raises(ValueError, match="EPLB requires"):
        _vllm_config(_config(), eplb=True)


def test_the_platform_decides_per_layer(tiered):
    tiers = object()
    tiered.setattr(_TierPlatform, "tiers", tiers)
    with set_current_vllm_config(_vllm_config(_config(), eplb=True)):
        assert est.maybe_expert_slot_tiers("layer", None, None, None, {}) is tiers
    with set_current_vllm_config(_vllm_config(_config(per_expert=False), eplb=False)):
        assert est.maybe_expert_slot_tiers("layer", None, None, None, {}) is None


def test_cutedsl_mxfp4_eplb_requires_single_rank_tiers(tiered):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    supports = FlashInferCuteDSLMxfp4Experts._supports_parallel_config
    parallel = FusedMoEParallelConfig.make_no_parallel()
    assert supports(parallel)
    parallel.enable_eplb = True
    assert not supports(parallel)
    with set_current_vllm_config(_vllm_config(_config(), eplb=True)):
        assert supports(parallel)
        parallel.ep_size = 2
        assert not supports(parallel)


def test_cutedsl_mxfp4_rebalance_updates_live_packed_weights_and_scales():
    import torch

    from vllm.model_executor.layers.fused_moe.cuda_expert_tiers import CudaExpertTiers

    layer = torch.nn.Module()
    packed = torch.zeros(4, 256, 128, dtype=torch.uint8)
    scales = torch.arange(4 * 256 * 8, dtype=torch.uint8).view(4, 256, 8)
    w1, w2, s1, s2, _, _ = FlashInferCuteDSLMxfp4Experts.prepare_mxfp4_weights(
        layer, packed, packed.clone(), scales, scales.clone(), None, None, None
    )
    layer.w13_weight, layer.w2_weight = w1, w2
    layer.w13_weight_scale, layer.w2_weight_scale = s1, s2
    layer.expert_tiers = CudaExpertTiers(num_slots=4, host_budget=0)
    layer.expert_tiers.num_fast = 3
    weights = FlashInferCuteDSLMxfp4Experts.eplb_expert_weights(layer)
    assert weights is not None and len(weights) == 4
    for weight, tensor in zip(weights, (w1, w2, s1, s2)):
        assert weight.tier_sizes == (3, 1)
        assert weight[0].data_ptr() == tensor.data_ptr()
        weight[3].fill_(17)
        expert_axis = -1 if tensor.ndim == 6 else 0
        assert torch.all(tensor.select(expert_axis, 3) == 17)
        assert not torch.all(tensor.select(expert_axis, 2) == 17)
