# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 sparse attention over selected BF16 or E4M3 [K | V] rows."""

import torch

from vllm.logger import init_logger
from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    GROUP_SIZE,
    HEAD_SIZE,
)
from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)

_BLOCK_H = 16
_BLOCK_N = 32
_D = tl.constexpr(HEAD_SIZE)
_GROUP = tl.constexpr(GROUP_SIZE)
_LN2 = tl.constexpr(LOGE2)


@triton.jit
def _read_half(cache, row, cols, valid, V: tl.constexpr):
    part = _D if V else 0
    addr = cache + row[:, None] + part + cols[None, :]
    return tl.load(addr, valid[:, None], 0)


@triton.jit
def _read_fp8_group(cache, row, cols, valid, part: tl.constexpr):
    addr = cache + row[:, None] + part + cols[None, :]
    return (
        tl.load(addr, valid[:, None], 0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.bfloat16)
    )


@triton.jit
def _sparse_mqa(
    q,
    cache,
    scale_ptr,
    indices,
    counts,
    out,
    max_out,
    lse_out,
    q_token_stride,
    q_head_stride,
    row_stride,
    index_stride,
    out_token_stride,
    out_head_stride,
    num_rows,
    num_heads,
    topk,
    scale_log2,
    FP8: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    cols = tl.arange(0, _D)
    group_cols = tl.arange(0, _GROUP)
    if FP8:
        query0 = tl.load(
            q
            + token * q_token_stride
            + heads[:, None] * q_head_stride
            + group_cols[None, :],
            head_mask[:, None],
            0,
        )
        query1 = tl.load(
            q
            + token * q_token_stride
            + heads[:, None] * q_head_stride
            + _GROUP
            + group_cols[None, :],
            head_mask[:, None],
            0,
        )
        acc0 = tl.full((BLOCK_H, _GROUP), 0, tl.float32)
        acc1 = tl.full((BLOCK_H, _GROUP), 0, tl.float32)
    else:
        query = tl.load(
            q
            + token * q_token_stride
            + heads[:, None] * q_head_stride
            + cols[None, :],
            head_mask[:, None],
            0,
        )
        acc = tl.full((BLOCK_H, _D), 0, tl.float32)
    max_logit = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    total = tl.full((BLOCK_H,), 0, tl.float32)
    chunk = tl.cdiv(topk, SPLITS * BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, topk)
    if HAS_COUNTS:
        hi = tl.minimum(hi, tl.load(counts + token))
    for pos in range(lo, hi, BLOCK_N):
        offs = pos + tl.arange(0, BLOCK_N)
        rows = tl.load(indices + token * index_stride + offs, offs < hi, -1)
        valid = (rows >= 0) & (rows < num_rows)
        row = rows.to(tl.int64) * row_stride
        if FP8:
            scales = (
                scale_ptr.to(tl.pointer_type(tl.float32))
                + row // 4
                + (2 * _D) // 4
            )
            sk0 = tl.load(scales, valid, 0.0)
            sk1 = tl.load(scales + 1, valid, 0.0)
            sv0 = tl.load(scales + 2, valid, 0.0)
            sv1 = tl.load(scales + 3, valid, 0.0)
            k0 = _read_fp8_group(cache, row, group_cols, valid, 0)
            k1 = _read_fp8_group(cache, row, group_cols, valid, _GROUP)
            logits = (
                tl.dot(query0, tl.trans(k0)) * sk0[None, :]
                + tl.dot(query1, tl.trans(k1)) * sk1[None, :]
            ) * scale_log2
        else:
            k = _read_half(cache, row, cols, valid, False)
            logits = tl.dot(query, tl.trans(k)) * scale_log2
        mask = head_mask[:, None] & valid[None, :]
        logits = tl.where(mask, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(max_logit - safe_max)
        probs = tl.where(mask, tl.exp2(logits - safe_max[:, None]), 0.0)
        if FP8:
            v0 = _read_fp8_group(cache, row, group_cols, valid, 2 * _GROUP)
            v1 = _read_fp8_group(cache, row, group_cols, valid, 3 * _GROUP)
            acc0 = acc0 * rescale[:, None] + tl.dot(
                (probs * sv0[None, :]).to(tl.bfloat16), v0
            )
            acc1 = acc1 * rescale[:, None] + tl.dot(
                (probs * sv1[None, :]).to(tl.bfloat16), v1
            )
        else:
            v = _read_half(cache, row, cols, valid, True)
            acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        total = total * rescale + tl.sum(probs, 1)
        max_logit = next_max

    nonempty = total > 0
    denom = tl.where(nonempty, total, 1.0)
    if FP8:
        norm0 = acc0 / denom[:, None]
        norm1 = acc1 / denom[:, None]
    else:
        norm = acc / denom[:, None]
    lse = (max_logit + tl.log2(denom)) * _LN2
    max_logit *= _LN2
    if SPLITS == 1:
        dst = token * out_token_stride + heads[:, None] * out_head_stride
        lse = tl.where(nonempty, lse, float("inf"))
        scalar_dst = token * num_heads + heads
    else:
        scalar_dst = (token * num_heads + heads) * SPLITS + split
        dst = scalar_dst[:, None] * _D
    if FP8:
        tl.store(
            out + dst + group_cols[None, :], norm0, head_mask[:, None]
        )
        tl.store(
            out + dst + _GROUP + group_cols[None, :],
            norm1,
            head_mask[:, None],
        )
    else:
        tl.store(out + dst + cols[None, :], norm, head_mask[:, None])
    tl.store(lse_out + scalar_dst, lse, head_mask)
    tl.store(max_out + scalar_dst, max_logit, head_mask)


@triton.jit
def _merge_splits(
    mid,
    mid_max,
    mid_lse,
    out,
    max_out,
    lse_out,
    num_heads,
    out_token_stride,
    out_head_stride,
    SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = token * num_heads + head
    splits = tl.arange(0, SPLITS)
    cols = tl.arange(0, _D)
    src = row * SPLITS + splits
    lse = tl.load(mid_lse + src)
    max_lse = tl.max(lse, 0)
    valid = max_lse != -float("inf")
    weights = tl.exp(lse - tl.where(valid, max_lse, 0.0))
    total = tl.sum(weights, 0)
    partial = tl.load(mid + src[:, None] * _D + cols[None, :])
    val = tl.sum(partial * weights[:, None], 0) / tl.where(valid, total, 1.0)
    tl.store(out + token * out_token_stride + head * out_head_stride + cols, val)
    tl.store(max_out + row, tl.max(tl.load(mid_max + src), 0))
    tl.store(lse_out + row, tl.where(valid, max_lse + tl.log(total), float("inf")))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_sink is not None:
        raise NotImplementedError("gfx950 sparse MQA does not support attention sinks")
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.shape[-1] == HEAD_SIZE
    assert q.stride(-1) == 1
    tokens, heads, _ = q.shape
    assert kv.shape[1:] == (1, FP8_ROW_BYTES if fp8 else 2 * HEAD_SIZE)
    assert kv.dtype == (torch.uint8 if fp8 else torch.bfloat16) and kv.stride(-1) == 1
    assert indices.shape[:2] == (tokens, 1) and indices.stride(-1) == 1
    if topk_length is not None:
        assert topk_length.shape == (tokens,) and topk_length.is_contiguous()
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    assert out.shape == q.shape and out.stride(-1) == 1
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if tokens == 0:
        return out, max_logits, lse
    topk = indices.shape[-1]
    groups = triton.cdiv(heads, _BLOCK_H)
    if num_splits is None:
        # Increase parallelism for few query rows; keep prefill scratch bounded.
        target = min(
            num_compute_units(q.device.index) // (tokens * groups), topk // 128
        )
        num_splits = max(s for s in (1, 2, 4, 8, 16) if s <= max(target, 1))
    assert num_splits in (1, 2, 4, 8, 16)
    dst, dst_max, dst_lse = out, max_logits, lse
    if num_splits > 1:
        dst = torch.empty(
            (tokens, heads, num_splits, HEAD_SIZE), dtype=torch.float32, device=q.device
        )
        dst_lse = torch.empty(
            (tokens, heads, num_splits), dtype=torch.float32, device=q.device
        )
        dst_max = torch.empty_like(dst_lse)
    if fp8:
        logger.info_once("AMD sparse MQA uses scale-factored direct FP8 dots.")
    _sparse_mqa[(tokens, groups, num_splits)](
        q,
        kv,
        kv,
        indices,
        topk_length,
        dst,
        dst_max,
        dst_lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        kv.shape[0],
        heads,
        topk,
        sm_scale * LOG2E,
        FP8=fp8,
        HAS_COUNTS=topk_length is not None,
        SPLITS=num_splits,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )
    if num_splits > 1:
        _merge_splits[(tokens, heads)](
            dst,
            dst_max,
            dst_lse,
            out,
            max_logits,
            lse,
            heads,
            out.stride(0),
            out.stride(1),
            SPLITS=num_splits,
            num_warps=4,
        )
    return out, max_logits, lse


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits, fp8=False
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits, fp8=True
    )
