# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(
    # out_idx=[-1],
)
def tilelang_group_reduce_vector(
    H,
    Hg,
    DK,
    accum_dtype,
    qkva_dtype,
    block_size: int = 16,
    by_head: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")

    if by_head and Hg % block_size:
        raise ValueError("Head tiling requires a whole number of tiles")
    group_size = H // Hg

    buffer_shape = (batch_size, num_tokens, H, DK)
    dqk_shape = (batch_size, num_tokens, Hg, DK)

    # With a full tile of heads, one CTA can read consecutive groups of a
    # single token instead of striding over the entire head dimension.
    grid_t = num_tokens if by_head else tilelang.cdiv(num_tokens, block_size)
    grid_h = Hg // block_size if by_head else Hg

    @T.prim_func
    def tilelang_group_reduce_vector_kernel(
        buffer: T.Tensor(buffer_shape, dtype=qkva_dtype),
        result: T.Tensor(dqk_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(grid_t, grid_h, batch_size, threads=128) as (bt, bhg, bb):
            result_fragment = T.alloc_fragment((block_size, DK), dtype=accum_dtype)

            T.clear(result_fragment)
            for i in T.serial(group_size):
                # Predicated direct accumulation avoids OOB zero-fill broadcasts
                # (which trigger a TileLang sm100 pack_float16x4(__half) bug on
                # fp16 256-bit T.copy) while preserving 256-bit global loads/stores
                # and avoiding any shared-memory staging.
                for j, k in T.Parallel(block_size, DK):
                    token = bt if by_head else bt * block_size + j
                    head = bhg * block_size + j if by_head else bhg
                    if by_head or token < num_tokens:
                        result_fragment[j, k] += buffer[
                            bb,
                            token,
                            head * group_size + i,
                            k,
                        ]
            for j, k in T.Parallel(block_size, DK):
                token = bt if by_head else bt * block_size + j
                head = bhg * block_size + j if by_head else bhg
                if by_head or token < num_tokens:
                    result[bb, token, head, k] = result_fragment[j, k]

    return tilelang_group_reduce_vector_kernel


def group_reduce_vector(
    buffer: torch.Tensor,
    Hg: int,
    *,
    by_head: bool = False,
):
    batch_size, num_tokens, H, K = buffer.shape

    result = torch.empty(
        (batch_size, num_tokens, Hg, K), dtype=buffer.dtype, device=buffer.device
    )

    tilelang_group_reduce_vector_kernel = tilelang_group_reduce_vector(
        H,
        Hg,
        K,
        qkva_dtype=buffer.dtype,
        accum_dtype="float32",
        by_head=by_head,
    )
    tilelang_group_reduce_vector_kernel(buffer, result)

    return result
