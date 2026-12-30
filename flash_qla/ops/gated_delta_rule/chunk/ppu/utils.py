# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from bisect import bisect_left, insort
from functools import lru_cache
from math import ceil

import torch
from tilelang.backend.target import determine_target
from tilelang.ppu.target import target_has_aiu_copy, target_is_ppu


def should_enable_aiu(jit) -> bool:
    target = determine_target(jit.target, return_object=True)
    return target_is_ppu(target) and target_has_aiu_copy(target)


def _interleave_heads(
    counts: tuple[int, ...], sequences: list[int], heads: int, slots: int, limit: int
) -> tuple[int, ...]:
    """Try to fit each whole head scan in the smallest available gap."""
    # Group slots with the same remaining capacity to avoid a search per head.
    free = [(limit, slots)]
    runs = []
    for seq in sequences:
        size = counts[seq]
        first = seq * heads
        end = first + heads
        while first < end:
            i = bisect_left(free, (size,))
            if i == len(free):
                return ()
            space, available = free.pop(i)
            per_slot = min(space // size, end - first)
            n = min(available, (end - first) // per_slot)
            if available > n:
                insort(free, (space, available - n))
            if space > per_slot * size:
                insort(free, (space - per_slot * size, n))
            for step in range(per_slot):
                runs.append((limit - space + step * size, first, n))
                first += n

    # Issue scans by planned start time. The hardware assigns the actual CUs.
    return tuple(i for _, start, n in sorted(runs) for i in range(start, start + n))


@lru_cache(maxsize=128)
def _scan_order(counts: tuple[int, ...], heads: int, slots: int) -> tuple[int, ...]:
    """Return flattened (sequence, value head) IDs, or () for the default order."""
    if len(counts) * heads <= slots or min(counts) <= 0:
        return ()
    if min(counts) == max(counts):
        return ()

    from ..cp.autocp.utils import schedule_depth

    sequences = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)
    original = schedule_depth(((n, 1) for n in counts), heads, slots)
    longest = original
    if sequences != list(range(len(counts))):
        longest = schedule_depth(((counts[i], 1) for i in sequences), heads, slots)

    # Try one packing with enough margin to pay for host planning. Depth is
    # measured in 64-token chunks. Skip it if even a perfect schedule cannot fit.
    best = int(min(original, longest))
    limit = best - max(3, ceil(0.02 * best))
    if max(counts) <= limit and sum(counts) * heads <= limit * slots:
        order = _interleave_heads(counts, sequences, heads, slots, limit)
        if order:
            return order
    if original - longest >= max(8, 0.02 * original):
        return tuple(i * heads + h for i in sequences for h in range(heads))
    return ()


@lru_cache(maxsize=16)
def _scan_slots(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def scan_offsets(
    offsets: torch.Tensor, counts: tuple[int, ...], heads: int
) -> tuple[torch.Tensor, bool]:
    """Append a permutation of the independent scans after the live chunk offsets."""
    if not counts or max(counts) < 32:
        return offsets, False
    order = _scan_order(counts, heads, _scan_slots(offsets.device))
    if not order:
        return offsets, False

    # Keep the immutable permutation with its offsets for both scans and graph
    # replay. A prepared batch can enter capture without an eager warmup.
    stream = torch.cuda.current_stream(offsets.device)
    cached = getattr(offsets, "_flash_qla_scan_order", None)
    if cached is not None and cached[0] == order and cached[1] == stream:
        indices = cached[2]
    else:
        if torch.cuda.is_current_stream_capturing():
            return offsets, False
        host = torch.tensor(order, dtype=offsets.dtype, device="cpu", pin_memory=True)
        indices = host.to(offsets.device, non_blocking=True)
        if cached is None:
            offsets._flash_qla_scan_order = (order, stream, indices)
    return torch.cat((offsets, indices)), True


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
