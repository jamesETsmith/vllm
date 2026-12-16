# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import pytest
import torch
from vllm.platforms import current_platform

from vllm._aiter_ops import rocm_aiter_ops


@pytest.mark.parametrize(
    "rows,heads,topk,block_size", [(2, 7, 17, 1), (10, 32, 2048, 1), (129, 17, 65, 16)]
)
def test_gfx1250_fp8_sparse_mla(rows, heads, topk, block_size):
    if not current_platform.is_rocm():
        pytest.skip("gfx1250 ROCm kernel")
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        pytest.skip("requires gfx1250")
    torch.manual_seed(31)
    slots = max(512, topk * 2)
    dev = "cuda"
    q = torch.randn((rows, heads, 576), device=dev, dtype=torch.bfloat16)
    a = torch.randn((slots, 512), device=dev).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-2, 3, (slots, 4), device=dev).float())
    rope = torch.randn((slots, 64), device=dev, dtype=torch.bfloat16)
    cache = torch.cat(
        (a.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)), dim=-1
    ).view(-1, block_size, 656)
    lengths = torch.randint(0, topk + 1, (rows,), dtype=torch.int32)
    lengths[0] = 0
    lengths[-1] = topk
    offsets = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32))
    )
    ind = torch.randint(slots, (offsets[-1],), device=dev, dtype=torch.int32)
    ind[::11] = -1
    out = torch.empty_like(q[:, :, :512])
    scale = 1 / math.sqrt(576)
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        q, cache, out, scale, offsets.to(dev), ind, return_lse=True
    )

    latent = (a.float() * scales.repeat_interleave(128, dim=-1)).bfloat16().float()
    keys = torch.cat((latent, rope.float()), dim=-1)
    for row in range(rows):
        ids = ind[offsets[row] : offsets[row + 1]]
        ids = ids[ids >= 0].long()
        if ids.numel():
            scores = (q[row].float() @ keys[ids].T) * scale
            ref = scores.softmax(dim=-1) @ latent[ids]
            ref_lse = scores.logsumexp(dim=-1)
        else:
            ref = torch.zeros_like(out[row]).float()
            ref_lse = torch.full((heads,), -torch.inf, device=dev)
        torch.testing.assert_close(out[row].float(), ref, atol=0.035, rtol=0.025)
        torch.testing.assert_close(lse[row], ref_lse, atol=0.003, rtol=0.001)
