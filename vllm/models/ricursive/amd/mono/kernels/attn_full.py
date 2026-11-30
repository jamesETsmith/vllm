# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E741
"""Verify attention of Ripple's full-attention (NoPE) layers: NR requests of NQ query tokens
(the K + 1 verify rows) against their whole paged context.

Shapes: 80 q heads, 8 kv heads (QPK 10), head dim 128. K / V bf16 in vLLM's LBHNC cache
`[block][kv head][64 tokens][K 128 | V 128]`; block_table int32 `[NR][stride]`, seq_lens int32
`[NR]` (keys including the NQ new ones, already inserted); q `[NQ NR, 80 x 128]` bf16
(normed, unscaled); out `[NQ NR, 80 x 128]` bf16. Query token t of a request sees keys
<= seq_len - NQ + t.

Split: group = (request, kv head), CPG CTAs a group (256 // groups); CTA j of a group takes
the 64-key tiles [j tps, (j + 1) tps) (tps = ceil(tiles / CPG) at run time). 10 waves, wave w
= q head 10 kvh + w; lane l holds token l % 16. A step is one tile (one block): 512 threads
load its 32 KB (contiguous) global -> VGPR, PD steps ahead -> LDS; S^T = K Q^T (16x16x32 bf16
MFMA), online softmax in the exp2 domain, O^T = V^T P^T (P^T lane-local by a key permutation
inside each 32-key chunk, V^T from LDS by ds_read_b64_tr_b16). Each CTA writes (m, l,
unnormalized o) of its 160 rows; `merge_build`'s kernel combines a group's segments.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T, Int32, Int64, as_ir_value

from .dev import BLOCKS, OOB_BOUND, ballot, bf16_pair, hw_exp2, ld_i32, ld_vec, ld_vec_if, mfma_bf16, rsrc, uniform, xred

HKV, QPK, HD, BS = 8, 10, 128, 64
NH = HKV * QPK
KP = HD + 8  # LDS row stride (bf16) of the K / V tiles (register path)
# LDS tile: 32 slots (key pairs) of SLOT bytes, slot = [16 B chunk 0 .. 31 (K 0 .. 15 | V)][key & 1][16 B];
# one DMA a slot (two whole 512 B key rows: coalesced). SLOT / 4 = 24 mod 64 dwords: the K operand
# reads (16 keys) and the V^T tr16 reads (4 keys x 2 chunks) are conflict-free.
SLOT = 1120
TILEB = 32 * SLOT
DMAW = 4  # waves issuing a tile's 32 chunk DMAs (8 each)
NEG = float("-inf")


@dataclass(frozen=True, slots=True)
class Attn:
    NR: int  # requests (graph batch); seq_len 0 = padding (no keys, zero rows)
    NQ: int = 16
    CAUSAL: bool = True
    PD: int = 2  # tiles in flight
    KCM: int = 0  # K / V load cache policy
    FUSED: bool = False  # merge in the split kernel (else merge_build's kernel)
    MAXK: int = 1 << 18  # keys a request the page-id staging covers
    NB: int = 3  # LDS tile buffers (NB - 1 tiles' DMAs in flight)
    PIPE: bool = True  # software-pipelined QK (needs NB >= 3)
    DBG: int = 0  # micro-benchmark only: 1 DMA only (no compute), 2 compute only (no DMA); 3 / 4 also no V / K LDS reads
    HPW: int = 1  # q heads a wave (QPK // HPW waves; 2: 256 VGPRs a wave, K / V^T operands shared)
    DW: bool = True  # DMA from the waves of the less loaded SIMDs
    LAZY: bool = True  # rescale acc only when some row's max grew (wave-uniform branch)

    @property
    def THREADS(self):
        return 64 * QPK // self.HPW


    @property
    def G(self):
        return self.NR * HKV

    @property
    def CPG(self):
        return max(1, BLOCKS // self.G)

    @property
    def ROWS(self):
        return QPK * self.NQ  # partial rows a group (wave-major: w * NQ + token)

    def check(self):
        assert self.NQ == 16, self  # a lane a token
        assert QPK % self.HPW == 0, self
        assert not self.PIPE or self.NB >= 3, self
        assert self.G <= BLOCKS, self
        return self

    def part_floats(self):
        """Partials: o [seg][ROWS][128] then (m, l) [seg][ROWS]."""
        segs = self.G * self.CPG
        return segs * self.ROWS * (HD + 2)


def scale_word(scale):
    import struct

    return struct.unpack("<i", struct.pack("<f", float(scale) * LOG2E))[0]


def _tr16(kvl_base, byte):
    ptr = fx.to_llvm_ptr(fx.inttoptr(kvl_base.type, fx.Int64(byte)))
    return fx.Vector(rocdl.ds_read_tr16_b64(T.vec(4, T.bf16), ptr).result, (4,), fx.BFloat16)


def _lds_dma(src, dst):
    """global_load_lds_dwordx4: lane i's 16 B at global `src` -> LDS byte `dst` (uniform) + 16 i.
    Inline asm: LLVM would wait out every DMA in flight before any LDS read (s_nop: M0 hazard)."""
    llvm.inline_asm(
        None,
        [as_ir_value(fx.Int64(src)), as_ir_value(uniform(dst))],
        "s_mov_b32 m0, $1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 $0, off",
        "v,s,~{m0},~{memory}",
        has_side_effects=True,
    )


def _vmwait(n):
    llvm.inline_asm(None, [], f"s_waitcnt vmcnt({n})", "~{memory}", has_side_effects=True)


def _fmax(a, b):
    return (a > b).select(a, b)


def _vmax(a, b):
    return fx.Float32(fx.maxnumf(a, b))


def _fadd(a, b):
    return a + b


_BUILDS = {}
SPIN_MAX = 1 << 22  # polls of a group counter before giving up (sets the health word)


def _gptr(addr):
    return fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4), fx.Int64(addr))


def split_build(a: Attn):
    """The split kernel; FUSED: it also merges (a group counter, int32 [G], zeroed once, counts
    finished CTAs, so it never needs resetting), else `merge_build`'s kernel does."""
    a.check()
    key = ("split", a)
    if key in _BUILDS:
        return _BUILDS[key]
    NQ, PD, CPG, ROWS, HPW = a.NQ, a.PD, a.CPG, a.ROWS, a.HPW
    THREADS = a.THREADS
    P_ML = a.G * CPG * ROWS * HD  # float offset of (m, l)
    PGN = -(-(-(-a.MAXK // BS)) // CPG)  # page ids a CTA at MAXK keys
    QPG = ROWS * HD // 4  # output quads a group
    QPC = -(-QPG // CPG)  # quads a CTA merges
    _KEYSTR = repr(a)

    @fx.struct
    class Lds:
        kv: fx.Array[fx.Int32, a.NB * TILEB // 4, 16]  # [buffer][chunk][key][16 B]
        pg: fx.Array[fx.Int32, PGN, 16]
        bc: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def split_k(
        q: Int64,
        kv: Int64,
        bstride: Int64,
        bt: Int64,
        pts: Int32,
        lens: Int64,
        part: Int64,
        qks_bits: Int32,
        out: Int64,
        cnt: Int64,
        health: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Lds).peek()
        kvl = lds.kv.ptr
        pgl = lds.pg.ptr
        kvbase = fx.Int32(fx.ptrtoint(kvl))
        qks = fx.Int32(qks_bits).bitcast(fx.Float32)
        grp = bid // CPG
        jseg = bid % CPG
        req = grp // HKV
        kvh = grp % HKV
        if grp < a.G:
            seq_len = fx.min(uniform(ld_i32(lens, req)), fx.Int32(a.MAXK))
            if const_expr(a.CAUSAL):
                ctx = seq_len - NQ
            else:
                ctx = seq_len - 1
            n_t = (seq_len + BS - 1) // BS
            tps = fx.max((n_t + CPG - 1) // CPG, 1)
            t0 = jseg * tps
            t1 = fx.min(t0 + tps, n_t)
            if t0 < t1:
                nst = t1 - t0
                for i in range(tid, nst, THREADS):
                    fx.ptr_store(ld_i32(bt, req * pts + t0 + i), pgl + i)
                gpu.barrier()
                r16 = lane % 16
                g = lane // 16
                if const_expr(a.CAUSAL):
                    qpos = ctx + r16
                else:
                    qpos = ctx
                qb = [
                    [
                        ld_vec(
                            q, ((NQ * req + r16) * (NH * HD) + (kvh * QPK + HPW * wave + hh) * HD + 32 * c + 8 * g) // 2, 4
                        ).bitcast(fx.BFloat16)
                        for c in range(4)
                    ]
                    for hh in range(HPW)
                ]
                # DMA lane = key; a tile's keys past seq_len (and steps past nst) read a real row
                last_key = seq_len - 1 - (n_t - 1) * BS  # keys of the last tile - 1

                # DMA waves: 0 .. 3, or (DW) 2, 3, 6, 7 (waves go round-robin to SIMDs; SIMDs 2, 3 hold 2 of the 10)
                if const_expr(a.DW):
                    is_dw = (wave % 4 >= 2) & (wave < 8)
                    dwi = wave % 4 - 2 + 2 * (wave // 4)
                else:
                    is_dw = wave < DMAW
                    dwi = wave

                def dma(sx, buf):
                    if is_dw & (a.DBG < 2):
                        sc = fx.min(sx, nst - 1)
                        pg = uniform(fx.ptr_load(pgl + sc))
                        kmax = ((t0 + sc) == n_t - 1).select(last_key, fx.Int32(BS - 1))
                        tb = kv + (fx.Int64(pg) * bstride + fx.Int64(kvh * (BS * 2 * HD))) * fx.Int64(2)
                        for i in range_constexpr(32 // DMAW):
                            sl = dwi * (32 // DMAW) + i
                            key = fx.min(2 * sl + lane % 2, kmax)
                            src = tb + fx.Int64(key * (4 * HD) + 16 * (lane // 2))
                            _lds_dma(src, kvbase + buf * TILEB + sl * SLOT)

                def qk(buf):
                    """S^T of the tile in `buf`: [HPW][4 key groups] f32x4 (lane: token r16, keys 16 n + 4 g + i)."""
                    sv = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)] for _ in range(HPW)]
                    for n in range_constexpr(4):
                        for c in range_constexpr(4):
                            ka = fx.Vector(
                                fx.ptr_load(
                                    kvl + (buf * TILEB + (8 * n + r16 // 2) * SLOT + (4 * c + g) * 32 + (r16 % 2) * 16) // 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            ).bitcast(fx.BFloat16)
                            if const_expr(a.DBG == 4):
                                ka = qb[0][(c + n) % 4]
                            for hh in range_constexpr(HPW):
                                sv[hh][n] = mfma_bf16(ka, qb[hh][c], sv[hh][n])
                    return sv

                def sm_pv(s, buf, sv, m, l, acc, masked):
                    """Online softmax of tile s's raw scores sv (m: log2 domain), then O^T += V^T P^T
                    from `buf`; `masked`: the tile has keys past some row's position."""
                    kb = (t0 + s) * BS
                    pbs = []
                    m2, l2, acc2 = [], [], []
                    for hh in range_constexpr(HPW):
                        xs = []
                        mx = fx.Float32(NEG)
                        for n in range_constexpr(4):
                            for i in range_constexpr(4):
                                x = sv[hh][n][i]
                                if const_expr(masked):
                                    x = (kb + 16 * n + 4 * g + i <= qpos).select(x, fx.Float32(NEG))
                                xs.append(x)
                        mx = xs[0]
                        for x in xs[1:]:
                            mx = _vmax(mx, x)
                        mx = xred(mx, 16, _vmax)
                        mx = xred(mx, 32, _vmax)
                        mj = _vmax(m[hh], mx * qks)
                        if const_expr(masked):
                            mj = (mj > fx.Float32(NEG)).select(mj, fx.Float32(0.0))
                        nmj = fx.Float32(0.0) - mj
                        ps = [hw_exp2(fx.Float32(fx.fma(x, qks, nmj))) for x in xs]
                        alpha = hw_exp2(m[hh] - mj)
                        pv = [fx.Vector.from_elements([ps[2 * k], ps[2 * k + 1]], fx.Float32) for k in range(8)]
                        for _ in range_constexpr(3):
                            pv = [pv[2 * k] + pv[2 * k + 1] for k in range(len(pv) // 2)]
                        psum = pv[0][0] + pv[0][1]
                        l2.append(l[hh] * alpha + psum)
                        if const_expr(a.LAZY):
                            a0, a1, a2, a3, a4, a5, a6, a7 = acc[hh]
                            if ballot(mj > m[hh]) != fx.Int64(0):
                                a0, a1, a2, a3, a4, a5, a6, a7 = [
                                    fx.Vector.from_elements([v[i] * alpha for i in range(4)], fx.Float32)
                                    for v in (a0, a1, a2, a3, a4, a5, a6, a7)
                                ]
                            acc2.append([a0, a1, a2, a3, a4, a5, a6, a7])
                        else:
                            acc2.append(
                                [fx.Vector.from_elements([acc[hh][j][i] * alpha for i in range(4)], fx.Float32) for j in range(8)]
                            )
                        m2.append(mj)
                        pbs.append(
                            [
                                fx.Vector.from_elements(
                                    [
                                        bf16_pair(ps[(2 * c) * 4 + 0], ps[(2 * c) * 4 + 1]),
                                        bf16_pair(ps[(2 * c) * 4 + 2], ps[(2 * c) * 4 + 3]),
                                        bf16_pair(ps[(2 * c + 1) * 4 + 0], ps[(2 * c + 1) * 4 + 1]),
                                        bf16_pair(ps[(2 * c + 1) * 4 + 2], ps[(2 * c + 1) * 4 + 3]),
                                    ],
                                    fx.Int32,
                                ).bitcast(fx.BFloat16)
                                for c in range(2)
                            ]
                        )
                    for c in range_constexpr(2):
                        for j in range_constexpr(8):
                            row1 = 32 * c + 4 * g + r16 // 4
                            col = 16 * j + 4 * (r16 % 4)
                            vb = kvbase + buf * TILEB + (row1 // 2) * SLOT + (16 + col // 8) * 32 + (row1 % 2) * 16 + (col % 8) * 2
                            lo_ = _tr16(kvl, vb)
                            hi_ = _tr16(kvl, vb + 8 * SLOT)
                            va = lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7])
                            if const_expr(a.DBG == 3):
                                va = qb[0][j % 4]
                            for hh in range_constexpr(HPW):
                                acc2[hh][j] = mfma_bf16(va, pbs[hh][c], acc2[hh][j])
                    return m2, l2, acc2

                NB = a.NB
                for i in range_constexpr(NB - 1):
                    dma(fx.Int32(i), i)
                m = [fx.Float32(NEG) for _ in range(HPW)]
                l = [fx.Float32(0.0) for _ in range(HPW)]
                acc = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(8)] for _ in range(HPW)]
                # steps [0, nfull): every key <= ctx (no mask); [nfull, nst): the last <= 2 tiles
                nfull = fx.min(fx.max((ctx + 1) // BS - t0, 0), nst)
                if const_expr(a.PIPE):
                    # QK of tile s + 1 overlaps the softmax / PV of tile s (NB >= 3)
                    _vmwait((NB - 2) * (32 // DMAW))
                    gpu.barrier()
                    sv = qk(0)
                    s = fx.Int32(0)
                    while s < nfull:
                        # tile s + 1 landed; all waves past tile s - 1 (its buffer is the DMA's)
                        _vmwait((NB - 3) * (32 // DMAW))
                        gpu.barrier()
                        dma(s + NB - 1, (s + NB - 1) % NB)
                        rocdl.sched_barrier(0)
                        svn = qk((s + 1) % NB)
                        m, l, acc = sm_pv(s, s % NB, sv, m, l, acc, False)
                        sv = svn
                        rocdl.sched_barrier(0)
                        s = s + 1
                    while s < nst:
                        _vmwait((NB - 3) * (32 // DMAW))
                        gpu.barrier()
                        dma(s + NB - 1, (s + NB - 1) % NB)
                        rocdl.sched_barrier(0)
                        svn = qk((s + 1) % NB)
                        m, l, acc = sm_pv(s, s % NB, sv, m, l, acc, True)
                        sv = svn
                        rocdl.sched_barrier(0)
                        s = s + 1
                else:
                    s = fx.Int32(0)
                    while s < nfull:
                        # tile s landed (NB - 2 younger tiles may fly); all waves past tile s - 1
                        _vmwait((NB - 2) * (32 // DMAW))
                        gpu.barrier()
                        dma(s + NB - 1, (s + NB - 1) % NB)
                        rocdl.sched_barrier(0)
                        if const_expr(a.DBG != 1):
                            m, l, acc = sm_pv(s, s % NB, qk(s % NB), m, l, acc, False)
                        rocdl.sched_barrier(0)
                        s = s + 1
                    while s < nst:
                        _vmwait((NB - 2) * (32 // DMAW))
                        gpu.barrier()
                        dma(s + NB - 1, (s + NB - 1) % NB)
                        rocdl.sched_barrier(0)
                        if const_expr(a.DBG != 1):
                            m, l, acc = sm_pv(s, s % NB, qk(s % NB), m, l, acc, True)
                        rocdl.sched_barrier(0)
                        s = s + 1
                _vmwait(0)
                seg = grp * CPG + jseg
                for hh in range_constexpr(HPW):
                    lt = xred(l[hh], 16, _fadd)
                    lt = xred(lt, 32, _fadd)
                    row = (HPW * wave + hh) * NQ + r16
                    for j in range_constexpr(8):
                        bo.buffer_store(
                            fx.Vector.from_elements([acc[hh][j][i].bitcast(fx.Int32) for i in range(4)], fx.Int32),
                            rsrc(part),
                            (seg * ROWS + row) * HD + 16 * j + 4 * g,
                        )
                    if g == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements([m[hh].bitcast(fx.Int32), lt.bitcast(fx.Int32)], fx.Int32),
                            rsrc(part),
                            P_ML + (seg * ROWS + row) * 2,
                        )
            if const_expr(a.FUSED):
                fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="agent")
                gpu.barrier()
                bcl = lds.bc.ptr
                if tid == 0:
                    old = fx.atomic_add(_gptr(cnt + fx.Int64(4) * fx.Int64(grp)), fx.Int32(1), syncscope="agent",
                                        ordering=fx.AtomicOrdering.AcqRel)
                    target = (old // CPG + 1) * CPG
                    v = old + 1
                    it = fx.Int32(0)
                    while (v - target < 0) & (it < SPIN_MAX):
                        v = fx.generic_load(_gptr(cnt + fx.Int64(4) * fx.Int64(grp)),
                                            memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent")
                        it = it + 1
                    if it >= SPIN_MAX:
                        fx.ptr_store(fx.Int32(1), _gptr(health))
                gpu.barrier()
                fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")
                nseg = (n_t + tps - 1) // tps
                for r in range_constexpr(-(-QPC // THREADS)):
                    u = jseg * QPC + tid + THREADS * r
                    if (tid + THREADS * r < QPC) & (u < QPG):
                        mrow = u // (HD // 4)
                        dq = u % (HD // 4)
                        M = fx.Float32(NEG)
                        mls = []
                        for k in range_constexpr(CPG):
                            ok = k < nseg
                            sg = grp * CPG + k
                            ml = ld_vec_if(ok, part, P_ML + (sg * ROWS + mrow) * 2, 2, OOB_BOUND)
                            mls.append((ok, ml))
                            M = ok.select(_fmax(M, ml[0].bitcast(fx.Float32)), M)
                        L = fx.Float32(0.0)
                        A = [fx.Float32(0.0) for _ in range(4)]
                        for k in range_constexpr(CPG):
                            ok, ml = mls[k]
                            sg = grp * CPG + k
                            ov = ld_vec_if(ok, part, (sg * ROWS + mrow) * HD + 4 * dq, 4, OOB_BOUND)
                            w = ok.select(hw_exp2(ml[0].bitcast(fx.Float32) - M), fx.Float32(0.0))
                            L = L + w * ml[1].bitcast(fx.Float32)
                            A = [A[i] + w * ov[i].bitcast(fx.Float32) for i in range(4)]
                        f = fx.Float32(1.0) / (L > fx.Float32(0.0)).select(L, fx.Float32(1.0))
                        w2 = fx.Vector.from_elements(
                            [bf16_pair(A[0] * f, A[1] * f), bf16_pair(A[2] * f, A[3] * f)], fx.Int32
                        )
                        tok = mrow % NQ
                        hd_ = kvh * QPK + mrow // NQ
                        bo.buffer_store(w2, rsrc(out), ((NQ * req + tok) * (NH * HD) + hd_ * HD + 4 * dq) // 2)

    @flyc.jit
    def launch(
        q: Int64,
        kv: Int64,
        bstride: Int64,
        bt: Int64,
        pts: Int32,
        lens: Int64,
        part: Int64,
        qks_bits: Int32,
        out: Int64,
        cnt: Int64,
        health: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = _KEYSTR
        split_k(q, kv, bstride, bt, pts, lens, part, qks_bits, out, cnt, health).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    _BUILDS[key] = launch
    return launch


MT = 256  # merge threads a CTA: 8 rows x 32 d-quads


def merge_build(a: Attn):
    """out[NQ req + tok][head 128 + d] = sum_seg o w / sum_seg l w (w = 2^(m - M))."""
    a.check()
    key = ("merge", a)
    if key in _BUILDS:
        return _BUILDS[key]
    NQ, CPG, ROWS = a.NQ, a.CPG, a.ROWS
    P_ML = a.G * CPG * ROWS * HD
    NROWS = a.NR * NQ * NH
    _KEYSTR = repr(a)

    @flyc.kernel(known_block_size=(MT, 1, 1))
    def merge_k(lens: Int64, part: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        item = bid * (MT // 32) + tid // 32
        dq = tid % 32
        if item < NROWS:
            req = item // (NQ * NH)
            tok = (item // NH) % NQ
            head = item % NH
            kvh = head // QPK
            grp = req * HKV + kvh
            row = (head % QPK) * NQ + tok
            seq_len = fx.min(ld_i32(lens, req), fx.Int32(a.MAXK))
            n_t = (seq_len + BS - 1) // BS
            tps = fx.max((n_t + CPG - 1) // CPG, 1)
            nseg = (n_t + tps - 1) // tps
            M = fx.Float32(NEG)
            mls = []
            for k in range_constexpr(CPG):
                ok = k < nseg
                seg = grp * CPG + k
                ml = ld_vec_if(ok, part, P_ML + (seg * ROWS + row) * 2, 2, OOB_BOUND)
                mls.append((ok, ml))
                M = ok.select(_fmax(M, ml[0].bitcast(fx.Float32)), M)
            L = fx.Float32(0.0)
            A = [fx.Float32(0.0) for _ in range(4)]
            for k in range_constexpr(CPG):
                ok, ml = mls[k]
                seg = grp * CPG + k
                ov = ld_vec_if(ok, part, (seg * ROWS + row) * HD + 4 * dq, 4, OOB_BOUND)
                w = ok.select(hw_exp2(ml[0].bitcast(fx.Float32) - M), fx.Float32(0.0))
                L = L + w * ml[1].bitcast(fx.Float32)
                A = [A[i] + w * ov[i].bitcast(fx.Float32) for i in range(4)]
            f = fx.Float32(1.0) / (L > fx.Float32(0.0)).select(L, fx.Float32(1.0))
            w2 = fx.Vector.from_elements([bf16_pair(A[0] * f, A[1] * f), bf16_pair(A[2] * f, A[3] * f)], fx.Int32)
            bo.buffer_store(w2, rsrc(out), ((NQ * req + tok) * (NH * HD) + head * HD + 4 * dq) // 2)

    @flyc.jit
    def launch(lens: Int64, part: Int64, out: Int64, stream: fx.Stream = fx.Stream(None)):
        _ = _KEYSTR
        merge_k(lens, part, out).launch(grid=(-(-NROWS // (MT // 32)),), block=(MT,), stream=stream)

    _BUILDS[key] = launch
    return launch



_RT = {}  # runtime: "part" buffer, compiled (split, merge) by NR


def eligible(num_heads, num_kv_heads, head_size, block_size, kv_dtype):
    import torch

    return (num_heads, num_kv_heads, head_size, block_size) == (NH, HKV, HD, BS) and kv_dtype == torch.bfloat16


def max_nr():
    return BLOCKS // HKV


def reserve(device):
    """The partials buffer, shared by every layer (allocate before graph capture)."""
    import torch

    if "part" not in _RT:
        _RT["part"] = torch.empty(Attn(NR=1, NB=4, FUSED=False).part_floats(), dtype=torch.float32, device=device)
    return _RT["part"]


def run(q, kv, bt, seq_lens, out, scale, nr, causal=True):
    """Verify attention of `nr` requests of 16 query rows each (row 16 r + t).
    q / out [>= 16 nr, 80 x 128] bf16 (row stride 10240); kv the layer's LBHNC cache
    [blocks][8][64][256] bf16; bt int32 [>= nr][stride]; seq_lens int32 [>= nr]."""
    import torch

    part = reserve(q.device)
    st = torch.cuda.current_stream()
    cache_key = (nr, causal)
    fns = _RT.get(cache_key)
    args = (q.data_ptr(), kv.data_ptr(), kv.stride(0), bt.data_ptr(), bt.stride(0), seq_lens.data_ptr(),
            part.data_ptr(), scale_word(scale), out.data_ptr(), part.data_ptr(), part.data_ptr(), st)
    margs = (seq_lens.data_ptr(), part.data_ptr(), out.data_ptr(), st)
    if fns is None:
        cfg = Attn(NR=nr, CAUSAL=causal, NB=4, FUSED=False)
        assert cfg.part_floats() <= part.numel()
        fns = _RT[cache_key] = (flyc.compile(split_build(cfg), *args), flyc.compile(merge_build(cfg), *margs))
    fns[0](*args)
    fns[1](*margs)
