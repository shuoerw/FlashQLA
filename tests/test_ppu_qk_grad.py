# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import pytest
import torch

from flash_qla.ops.gated_delta_rule.chunk import _qk_l2norm_bwd, _reduce_qk_grad
from flash_qla.ops.utils import group_reduce_vector
from flash_qla.utils import l2norm_bwd, l2norm_fwd


@pytest.mark.gpu
@pytest.mark.m890p
@pytest.mark.parametrize("hq,hv", [(16, 32), (16, 48), (4, 16)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qk_gradient_reduction_and_rounding(hq, hv, dtype):
    x = torch.randn(2, 65, hq, 128, dtype=dtype, device="cuda")
    dy = torch.randn(2, 65, hv, 128, dtype=dtype, device="cuda")
    y, rstd = l2norm_fwd(x)

    # The grouped gradient rounds to the input dtype before normalization.
    ref = group_reduce_vector(dy, hq)
    expected = l2norm_bwd(y, rstd, ref)
    assert expected.dtype == torch.float32

    reduced = _reduce_qk_grad(dy, hq)
    assert reduced.dtype == ref.dtype
    assert torch.equal(reduced, ref)
    dx = _qk_l2norm_bwd(y, rstd, reduced)
    if dtype == torch.bfloat16:
        assert dx.dtype == dtype
    assert torch.equal(dx.to(dtype), expected.to(dtype))
