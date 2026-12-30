# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from functools import lru_cache

import torch
from tilelang.backend.target import determine_target
from tilelang.ppu.target import target_has_aiu_copy, target_is_ppu


def should_enable_aiu(jit) -> bool:
    target = determine_target(jit.target, return_object=True)
    return target_is_ppu(target) and target_has_aiu_copy(target)


@lru_cache(maxsize=128)
def _reorder_scans(counts: tuple[int, ...], heads: int, slots: int) -> bool:
    """Reorder only when the estimated last CTA finishes sufficiently earlier."""
    if len(counts) * heads <= slots or min(counts) == 0:
        return False
    longest_first = tuple(sorted(counts, reverse=True))
    if longest_first == counts:
        return False

    from ..cp.autocp.utils import schedule_depth

    def depth(sizes):
        return schedule_depth(((n, 1) for n in sizes), heads, slots)

    # Cover the fixed cost of sorting both scans and leave headroom for
    # prediction error on long batches. Depth is in 64-token chunks.
    original = depth(counts)
    return original - depth(longest_first) >= max(8, 0.02 * original)


@lru_cache(maxsize=16)
def _scan_slots(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def scan_offsets(
    offsets: torch.Tensor, counts: tuple[int, ...], heads: int
) -> tuple[torch.Tensor, bool]:
    """Keep N+1 offsets first and append N sequence IDs only for reordered scans."""
    # Avoid host planning when even the longest scan is short.
    if not counts or max(counts) < 32:
        return offsets, False
    if not _reorder_scans(counts, heads, _scan_slots(offsets.device)):
        return offsets, False
    order = offsets.diff().argsort(descending=True, stable=True)
    return torch.cat((offsets, order.to(offsets.dtype))), True


def warmup_scan_order(cfg):
    """Uniform warmup batches never select the reordered backward kernels."""
    from .fused_bwd import tilelang_fused_chunk_gdr_bwd
    from .prepare_h import tilelang_prepare_h

    shape = (cfg.H, cfg.Hg, cfg.K, cfg.V, cfg.chunk_size)
    common = dict(
        qkva_dtype=cfg.dtype,
        g_dtype=cfg.gate_dtype,
        b_dtype=cfg.beta_dtype,
        h_dtype=cfg.dtype,
        seqlen_dtype=cfg.cu_seqlens_dtype,
        accum_dtype="float32",
        is_varlen=True,
        state_v_first=cfg.state_v_first,
        reorder=True,
    )
    # Intra-CP supplies the starting state and terminal gradient of each partition.
    initial = {cfg.use_initial_state} if cfg.is_varlen else set()
    if cfg.enable_intra:
        initial.add(True)
    for use_h0 in initial:
        tilelang_prepare_h(
            *shape,
            h0_dtype=torch.float32,
            ht_dtype=torch.float32,
            use_initial_state=use_h0,
            store_final_state=False,
            store_h=True,
            is_cp=False,
            enable_aiu=should_enable_aiu(tilelang_prepare_h),
            **common,
        )
    for use_dht in (True, False) if cfg.is_varlen else (True,):
        tilelang_fused_chunk_gdr_bwd(
            *shape,
            cfg.scale or cfg.K ** (-0.5),
            o_dtype=cfg.dtype,
            use_dht=use_dht,
            store_dh0=cfg.use_initial_state,
            enable_aiu=should_enable_aiu(tilelang_fused_chunk_gdr_bwd),
            **common,
        )
