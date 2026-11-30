# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Skinny bf16 GEMM tasks of the Ripple decode monokernel: Y[S, N] = X[S, K] W[N, K]^T.

A task is 16 RT output rows x KC of K. Wave w of a CTA owns row tile w % RT and K part
w // RT (WAVES // RT parts), streams its 16 weight rows x 128 K a step straight into the
16x16x32 MFMA A operand (`w_tile`, nontemporal: every weight byte is read once a step)
with PF steps in flight, and reads the matching X columns (S rows, 16 a token group) from
L2 as the B operand. The K parts of a task are summed in LDS in wave order, so a task's
result does not depend on scheduling. `stream_build` wraps one task loop as a kernel of
its own, for the bandwidth micro-benchmark.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from .dev import BLOCKS, CM_NT, THREADS, WAVES, ld_vec, mfma_bf16, rsrc, traced

KSTEP = 128  # K a wave consumes a step (4 MFMAs of K 32)


def w_tile(wbase, row16, ldk, k, lane, cm=CM_NT):
    """16 rows (row16 ..) x 128 K (k ..) of a row-major bf16 [*, ldk] weight in the 16x16x32
    MFMA A-operand layout: element qq is MFMA step qq's operand (lane l: row l % 16,
    K 32 qq + 8 (l / 16) .. + 8)."""
    rowm = row16 + lane % 16
    kk = k + 8 * (lane // 16)
    return [ld_vec(wbase, (rowm * ldk + kk + 32 * qq) // 2, 4, cm) for qq in range_constexpr(4)]


def w_tile_shuf(wbase, row16, K, k, lane, cm=0):
    """`w_tile` of a weight shuffled to MFMA operand order (`shuffle`): 16 rows x 32 K one
    contiguous 1 KB block (lane-major), so each load is 1 KB contiguous."""
    blk = (row16 // 16) * (K // 32) + k // 32
    return [ld_vec(wbase, ((blk + qq) * 512 + lane * 8) // 2, 4, cm) for qq in range_constexpr(4)]


def shuffle(w):
    """[N, K] row-major -> the `w_tile_shuf` order (a torch tensor of the same shape)."""
    N, K = w.shape
    # [N/16, 16 rows, K/32, 4 groups, 8] -> [N/16, K/32, 4 groups, 16 rows, 8]
    return w.reshape(N // 16, 16, K // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous().reshape(N, K)


def x_tile(xbase, ldk, k, lane, nt, cm=0):
    """The B operands of one step: token group j (tokens 16 j + lane % 16), K 32 qq + 8 (l / 16) .."""
    t = lane % 16
    kk = k + 8 * (lane // 16)
    return [
        [ld_vec(xbase, ((t + 16 * j) * ldk + kk + 32 * qq) // 2, 4, cm) for qq in range_constexpr(4)]
        for j in range_constexpr(nt)
    ]


@dataclass(frozen=True, slots=True)
class Gemm:
    """One GEMM stage's shape and decomposition (all compile time)."""

    S: int  # X rows (tokens), a multiple of 16
    N: int  # W rows (outputs)
    K: int
    RT: int  # 16-row tiles a task (waves on rows); WAVES // RT waves split the task's K
    KSPLIT: int  # tasks along K (partials summed by the consumer)
    PF: int = 2  # K steps in flight a wave
    RW: int = 1  # 16-row tiles a wave (sharing one X load)
    WCM: int = 0  # weight load cache modifier (nontemporal is slower: lines are split across loads)
    CTAS: int = BLOCKS  # grid (the monokernel's is BLOCKS; more only in the micro-benchmark)
    LDK: int = 0  # weight row stride in elements (0: K)
    SHUF: bool = False  # weight in `shuffle` order
    KIL: bool = True  # K parts interleaved by step (a CTA's waves read contiguous K) vs blocked

    @property
    def WK(self):
        return WAVES // self.RT

    @property
    def KC(self):
        return self.K // self.KSPLIT

    @property
    def KW(self):
        return self.KC // self.WK

    @property
    def STEPS(self):
        return self.KW // KSTEP

    @property
    def NT(self):
        return self.S // 16

    @property
    def tasks(self):
        return self.N // (16 * self.RT * self.RW) * self.KSPLIT

    def check(self):
        assert WAVES % self.RT == 0, self
        assert self.S % 16 == 0 and self.N % (16 * self.RT * self.RW) == 0, self
        assert self.K % (self.KSPLIT * self.WK * KSTEP) == 0, self
        assert 1 <= self.PF <= self.STEPS, self
        return self

    def red_words(self):
        """LDS f32 words of the in-CTA K-part reduction."""
        return WAVES * self.RW * self.NT * 64 * 4 if self.WK > 1 else 4


@traced
def gemm_rounds(g, bid, x, w, lane, wave, red, epilogue):
    """All of CTA `bid`'s tasks (bid, bid + BLOCKS, ..) of `g` as one compile-time unrolled
    stream, the PF-step weight prefetch running across task boundaries. After a task's
    K-part reduction, `epilogue(accs, row16, ks, owner)` runs for it; owner: wave wk == 0
    of a task < g.tasks. accs [RW][NT] f32x4: lane l of row tile r, token group j holds
    rows row16 + 16 r + 4 (l / 16) .. + 4 of token 16 j + l % 16 (all K of the task)."""
    rt = wave % g.RT
    wk = wave // g.RT
    rounds = -(-g.tasks // g.CTAS)
    tiles = []
    for rd in range_constexpr(rounds):
        task = bid + g.CTAS * rd
        if const_expr((rd + 1) * g.CTAS > g.tasks):
            task = task % g.tasks  # past the end: a valid task's loads, its result dropped
        rb = task // g.KSPLIT
        ks = task % g.KSPLIT
        tiles.append(((rb * g.RT + rt) * (16 * g.RW), ks, ks * g.KC + wk * (KSTEP if g.KIL else g.KW)))
    seq = [(rd, s) for rd in range_constexpr(rounds) for s in range_constexpr(g.STEPS)]

    def load(i):
        rd, s = seq[i]
        row16, _, k0 = tiles[rd]
        k = k0 + KSTEP * s * (g.WK if g.KIL else 1)
        return (
            [
                w_tile_shuf(w, row16 + 16 * r, g.K, k, lane, g.WCM)
                if const_expr(g.SHUF)
                else w_tile(w, row16 + 16 * r, g.LDK or g.K, k, lane, g.WCM)
                for r in range_constexpr(g.RW)
            ],
            x_tile(x, g.K, k, lane, g.NT),
        )

    inflight = [load(i) for i in range_constexpr(min(g.PF, len(seq)))]
    vt = fx.Vector.make_type(4, fx.Float32)

    def slot(wv, r, j):
        return red + (((wv * g.RW + r) * g.NT + j) * 64 + lane) * 4

    for rd in range_constexpr(rounds):
        accs = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(g.NT)] for _ in range_constexpr(g.RW)]
        for s in range_constexpr(g.STEPS):
            i = rd * g.STEPS + s
            if const_expr(i + g.PF < len(seq)):
                inflight.append(load(i + g.PF))
            rocdl.sched_barrier(0)  # hold the prefetch distance at PF (no hoisting: spills)
            ops, xs = inflight[i]
            for qq in range_constexpr(4):
                for r in range_constexpr(g.RW):
                    a = ops[r][qq].bitcast(fx.BFloat16)
                    for j in range_constexpr(g.NT):
                        accs[r][j] = mfma_bf16(a, xs[j][qq].bitcast(fx.BFloat16), accs[r][j])
            inflight[i] = None
        if const_expr(g.WK > 1):
            for r in range_constexpr(g.RW):
                for j in range_constexpr(g.NT):
                    fx.ptr_store(accs[r][j], slot(wave, r, j))
            gpu.barrier()
            if wk == 0:
                for r in range_constexpr(g.RW):
                    for j in range_constexpr(g.NT):
                        acc = fx.Vector(fx.ptr_load(slot(rt, r, j), result_type=vt))
                        for p in range_constexpr(1, g.WK):
                            acc = acc + fx.Vector(fx.ptr_load(slot(p * g.RT + rt, r, j), result_type=vt))
                        accs[r][j] = acc
            gpu.barrier()
        owner = wk == 0
        if const_expr((rd + 1) * g.CTAS > g.tasks):
            owner = owner & (bid + g.CTAS * rd < g.tasks)
        epilogue(accs, tiles[rd][0], tiles[rd][1], owner)


def store_partial(g, accs, row16, ks, lane, p, cm=0):
    """Partial [ks][token][row] f32 (rows 4 (l / 16) .. + 4 as one 16 B store)."""
    for r in range_constexpr(g.RW):
        for j in range_constexpr(g.NT):
            t = lane % 16 + 16 * j
            bo.buffer_store(
                accs[r][j], rsrc(p), ((ks * g.S + t) * g.N + row16 + 16 * r + 4 * (lane // 16)), cache_modifier=cm
            )


_BUILDS = {}


def stream_build(g: Gemm):
    """A kernel of one GEMM stage: P[KSPLIT, S, N] f32 partials of X W^T."""
    g.check()
    if g in _BUILDS:
        return _BUILDS[g]
    _KEYSTR = repr(g)

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, g.red_words(), 16]

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def stream_k(x: Int64, w: Int64, p: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        alloc = fx.SharedAllocator()
        red = alloc.allocate(Lds).peek().red.ptr
        def epi(accs, row16, ks, owner):
            if owner:
                store_partial(g, accs, row16, ks, lane, p)

        gemm_rounds(g, bid, x, w, lane, wave, red, epi)

    @flyc.jit
    def launch(x: Int64, w: Int64, p: Int64, stream: fx.Stream = fx.Stream(None)):
        _ = _KEYSTR
        stream_k(x, w, p).launch(grid=(g.CTAS,), block=(THREADS,), stream=stream)

    _BUILDS[g] = launch
    return launch
