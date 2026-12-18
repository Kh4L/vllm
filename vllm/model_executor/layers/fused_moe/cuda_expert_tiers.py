# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-address CUDA expert slots backed by device and host NUMA memory."""

import math
import sys
from contextlib import suppress
from typing import Any

import torch

from vllm.distributed.eplb.expert_weights import ExpertWeight, TieredExpertWeight
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.expert_slot_tiers import ExpertSlotTiers
from vllm.utils.vmm_driver import CudaVmmDriver, get_vmm_driver

logger = init_logger(__name__)


class _MappedExpertTensor:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device_index: int
    num_bytes: int
    reserved_bytes: int
    base_ptr: int
    _driver: CudaVmmDriver
    _mappings: list[tuple[int, int, int | None]]

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": (self.num_bytes,),
            "strides": None,
            "typestr": "|u1",
            "data": (self.base_ptr, False),
            "version": 3,
        }

    def tensor(self) -> torch.Tensor:
        return (
            torch.as_tensor(self, device=torch.device("cuda", self.device_index))
            .view(self.dtype)
            .view(self.shape)
        )

    def _release(self) -> None:
        driver = self._driver
        driver.ensure_context(self.device_index)
        if self._mappings:
            torch.accelerator.synchronize(self.device_index)
        while self._mappings:
            offset, size, owned_handle = self._mappings[-1]
            driver.unmap(self.base_ptr + offset, size)
            if owned_handle is not None:
                driver.release(owned_handle)
            self._mappings.pop()
        if self.base_ptr:
            driver.free_reserved(self.base_ptr, self.reserved_bytes)
            self.base_ptr = 0

    def __del__(self) -> None:
        if not sys.is_finalizing() and hasattr(self, "_driver"):
            with suppress(Exception):
                self._release()


class MixedExpertAllocation(_MappedExpertTensor):
    """A contiguous tensor with an HBM prefix and a host-backed suffix.

    Physical backing never changes during execution. EPLB moves expert contents
    between slots, keeping the tensor addresses used by CUDA graphs unchanged.
    The importing tensor's storage owns this object through CUDA array interface.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        num_fast: int,
        device_index: int,
    ) -> None:
        if len(shape) < 2 or any(d <= 0 for d in shape):
            raise ValueError(f"Expected nonempty expert rows, got {shape}")
        if not 0 <= num_fast <= shape[0]:
            raise ValueError(f"Invalid fast slot count {num_fast} for {shape[0]} rows")
        self.shape = shape
        self.dtype = dtype
        self.device_index = device_index
        self.num_bytes = math.prod(shape) * dtype.itemsize
        self.base_ptr = 0
        self._mappings = []
        driver = get_vmm_driver()
        if not isinstance(driver, CudaVmmDriver):
            raise ValueError("Mixed expert allocations require CUDA")
        self._driver = driver
        driver.ensure_context(device_index)
        numa = driver.host_numa_node(device_index)
        if numa is None:
            raise ValueError(
                "CUDA expert tiers require host NUMA virtual memory support"
            )
        granularity = math.lcm(
            driver.granularity(device_index), driver.host_granularity(numa)
        )
        self.reserved_bytes = -(-self.num_bytes // granularity) * granularity
        fast_bytes = num_fast * (self.num_bytes // shape[0])
        self.hbm_bytes = -(-fast_bytes // granularity) * granularity
        self.host_bytes = self.reserved_bytes - self.hbm_bytes
        try:
            self.base_ptr = driver.reserve(self.reserved_bytes)
            for offset, size, host in (
                (0, self.hbm_bytes, False),
                (self.hbm_bytes, self.host_bytes, True),
            ):
                if size == 0:
                    continue
                handle = (
                    driver.create_host(size, numa)
                    if host
                    else driver.create(size, device_index)
                )
                try:
                    driver.map(self.base_ptr + offset, size, handle)
                except BaseException:
                    driver.release(handle)
                    raise
                self._mappings.append((offset, size, handle))
            driver.set_access(self.base_ptr, self.reserved_bytes, device_index)
        except BaseException:
            self._release()
            raise

    def tensor(self) -> torch.Tensor:
        tensor = super().tensor()
        tensor._vllm_mixed_expert_allocation = self
        return tensor

    def staging_buffer(self) -> "CudaExpertStagingBuffer":
        return CudaExpertStagingBuffer(self)


class _DeviceStagingStorage:
    def __init__(self, source: MixedExpertAllocation) -> None:
        self.driver = source._driver
        self.device_index = source.device_index
        self.num_bytes = source.host_bytes
        self.handle: int | None = None
        self.driver.ensure_context(self.device_index)
        self.handle = self.driver.create(self.num_bytes, self.device_index)

    def __del__(self) -> None:
        if not sys.is_finalizing() and self.handle is not None:
            with suppress(Exception):
                self.driver.ensure_context(self.device_index)
                self.driver.release(self.handle)
                self.handle = None


class _StagedExpertView(_MappedExpertTensor):
    def __init__(
        self, source: MixedExpertAllocation, cold: _DeviceStagingStorage
    ) -> None:
        self.shape, self.dtype = source.shape, source.dtype
        self.device_index = source.device_index
        self.num_bytes, self.reserved_bytes = source.num_bytes, source.reserved_bytes
        self.base_ptr = 0
        self._mappings = []
        self._driver = source._driver
        # Pin borrowed handles until the last tensor releases this mapping.
        self._owners = (source, cold)  # unref: ignore[unused-attribute]
        driver = self._driver
        driver.ensure_context(self.device_index)
        try:
            self.base_ptr = driver.reserve(self.reserved_bytes)
            if source.hbm_bytes:
                handle = source._mappings[0][2]
                assert handle is not None
                driver.map(self.base_ptr, source.hbm_bytes, handle)
                self._mappings.append((0, source.hbm_bytes, None))
            assert cold.handle is not None
            driver.map(self.base_ptr + source.hbm_bytes, cold.num_bytes, cold.handle)
            self._mappings.append((source.hbm_bytes, cold.num_bytes, None))
            driver.set_access(self.base_ptr, self.reserved_bytes, self.device_index)
        except BaseException:
            self._release()
            raise


class CudaExpertStagingBuffer:
    """One reusable cold buffer with a fixed hot-prefix alias for each weight.

    The caller orders copies, consumers and migration writes with streams/events.
    Views retain both backing allocations and never remap during execution.
    """

    def __init__(self, source: MixedExpertAllocation) -> None:
        if source.host_bytes == 0:
            raise ValueError("Staging needs a nonempty host-backed suffix")
        self._cold = _DeviceStagingStorage(source)
        self._layout = self._layout_of(source)
        self._views: dict[MixedExpertAllocation, torch.Tensor] = {}
        self.allocated_bytes = source.host_bytes

    @staticmethod
    def _layout_of(source: MixedExpertAllocation) -> tuple:
        return (
            source.shape,
            source.dtype,
            source.device_index,
            source.hbm_bytes,
            source.host_bytes,
        )

    def for_weight(self, weight: torch.Tensor) -> torch.Tensor:
        source = getattr(weight, "_vllm_mixed_expert_allocation", None)
        if (
            not isinstance(source, MixedExpertAllocation)
            or self._layout_of(source) != self._layout
            or weight.data_ptr() != source.base_ptr
            or tuple(weight.shape) != source.shape
            or weight.dtype != source.dtype
            or not weight.is_contiguous()
        ):
            raise ValueError("Staging requires the original mixed expert layout")
        view = self._views.get(source)
        if view is None:
            view = self._views[source] = _StagedExpertView(source, self._cold).tensor()
        return view

    def copy_(self, weight: torch.Tensor, *, non_blocking: bool) -> None:
        view = self.for_weight(weight)
        start = self._layout[3]
        view.view(-1).view(torch.uint8)[start:].copy_(
            weight.view(-1).view(torch.uint8)[start:], non_blocking=non_blocking
        )


class CudaExpertTiers(ExpertSlotTiers):
    def __init__(self, num_slots: int, host_budget: int) -> None:
        self.num_slots = num_slots
        self.num_fast = num_slots
        self.host_budget = host_budget
        self.hbm_bytes = 0
        self.host_bytes = 0
        self._weights: dict[str, torch.Tensor] = {}
        self._allocations: dict[str, MixedExpertAllocation] = {}

    @property
    def num_weight_slots(self) -> int:
        return self.num_slots

    def attach(self, layer: torch.nn.Module) -> None:
        names = ("w13_weight", "w2_weight")
        params = [getattr(layer, name) for name in names]
        if any(
            p.ndim != 3 or p.shape[0] != self.num_slots or not p.is_contiguous()
            for p in params
        ):
            raise ValueError("CUDA tiers need contiguous expert-major packed weights")
        row_bytes = sum(p.numel() * p.element_size() for p in params) // self.num_slots
        num_slow = min(self.host_budget // row_bytes, self.num_slots - 1)
        self.num_fast = self.num_slots - num_slow
        if num_slow == 0:
            self.hbm_bytes = row_bytes * self.num_slots
            return
        host_bytes = hbm_bytes = 0
        for name, param in zip(names, params):
            if param.device.type != "cuda" or param.device.index is None:
                raise ValueError("CUDA tiers require weights on a CUDA device")
            allocation = MixedExpertAllocation(
                tuple(param.shape), param.dtype, self.num_fast, param.device.index
            )
            data = allocation.tensor()
            data.copy_(param.data)
            param.data = data
            param._vllm_is_uva_offloaded = True
            param._vllm_mixed_expert_allocation = allocation
            self._weights[name] = data
            self._allocations[name] = allocation
            host_bytes += allocation.host_bytes
            hbm_bytes += allocation.hbm_bytes
        self.hbm_bytes = hbm_bytes
        self.host_bytes = host_bytes
        logger.info(
            "CUDA expert tiers: %d/%d fast slots, packed weights %.3f GiB HBM "
            "and %.3f GiB host; scales remain in HBM",
            self.num_fast,
            self.num_slots,
            hbm_bytes / 2**30,
            host_bytes / 2**30,
        )

    def route(
        self, param: torch.nn.Parameter, slot: int
    ) -> tuple[torch.nn.Parameter, int]:
        return param, slot

    def finalize(self, layer: torch.nn.Module, moe_kernel: Any) -> None:
        for name, data in self._weights.items():
            param = getattr(layer, name)
            if (
                param.shape != data.shape
                or param.dtype != data.dtype
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"CUDA expert tiers cannot restore a changed packed layout: {name}"
                )
            if param.data_ptr() != data.data_ptr():
                data.copy_(param.data)
                param.data = data
            param._vllm_is_uva_offloaded = True
            param._vllm_mixed_expert_allocation = self._allocations[name]

    def expert_weights(self, weights: list[torch.Tensor]) -> list[ExpertWeight]:
        from vllm.model_executor.offloader import get_offloader

        def invalidate(_: list[int]) -> None:
            get_offloader().invalidate_staged()

        return [
            TieredExpertWeight(
                [weight[: self.num_fast], weight[self.num_fast :]], invalidate
            )
            for weight in weights
        ]


def _num_moe_layers(hf: Any) -> int:
    ffn_layer_types = getattr(hf, "ffn_layer_types", None)
    if ffn_layer_types is not None:
        count = sum(layer_type == "moe" for layer_type in ffn_layer_types)
        if count > 0:
            return count
    pattern = getattr(hf, "hybrid_layer_pattern", None) or getattr(
        hf, "hybrid_override_pattern", None
    )
    if isinstance(pattern, str) and "E" in pattern:
        return pattern.count("E")
    if getattr(hf, "moe_layer_freq", 1) != 1:
        raise ValueError("CUDA expert tiers require consecutive MoE decoder layers")
    return hf.num_hidden_layers - getattr(hf, "first_k_dense_replace", 0)


def maybe_tier(
    layer_name: str,
    moe_config: Any,
    expert_map_manager: Any,
    quant_method: Any,
    moe_quant_params: dict[str, Any],
    offload_config: Any,
) -> CudaExpertTiers | None:
    import regex as re

    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    config = get_current_vllm_config()
    if not moe_config.moe_parallel_config.enable_eplb:
        return None
    hf = config.model_config.hf_text_config
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer_name)
    if match is None or int(match[1]) >= hf.num_hidden_layers:
        return None
    if not isinstance(quant_method, (ModelOptNvFp4FusedMoE, Mxfp4MoEMethod)):
        raise ValueError("CUDA expert tiers currently require NVFP4 or MXFP4 experts")
    parallel = config.parallel_config
    if parallel.world_size * parallel.data_parallel_size != 1:
        raise ValueError("CUDA expert tiers currently require a single GPU")
    if expert_map_manager.num_fused_shared_experts:
        raise ValueError("CUDA expert tiers do not support fused shared expert slots")
    num_layers = _num_moe_layers(hf)
    return CudaExpertTiers(
        moe_config.num_local_experts,
        int(offload_config.uva.cpu_offload_gb * 2**30) // num_layers,
    )
