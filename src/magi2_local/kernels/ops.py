"""Fused SM89 Triton kernels and cuDNN GQA attention-with-sinks for MAGI-2.

All row/head pointer offsets use 64-bit integer arithmetic (`tl.int64`) so long sequences
(720p 10s–30s @ 25fps, >87K–680K tokens) never overflow 32-bit offsets.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from . import ensure_writable_triton_cache

ensure_writable_triton_cache()


# ---------------------------------------------------------------------------
# 1. Fused Clamped SwiGLU (swiglu7)
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu7_kernel(
    GateUp_ptr,  # [M, 2 * F] bf16
    Out_ptr,     # [M, F] bf16
    M,
    F_dim,
    stride_in_m,
    stride_out_m,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
    mask = (row < M) & (offs < F_dim)

    base_in = GateUp_ptr + row * stride_in_m
    g = tl.load(base_in + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base_in + F_dim + offs, mask=mask, other=0.0).to(tl.float32)

    g = tl.minimum(g, 7.0)
    u = tl.maximum(tl.minimum(u, 7.0), -7.0)
    y = g * tl.sigmoid(1.702 * g) * (u + 1.0)
    tl.store(Out_ptr + row * stride_out_m + offs, y.to(tl.bfloat16), mask=mask)


def swiglu7_fused(gate_up: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Clamped SwiGLU matching magi2.swiglu7: [M, 2*F] -> [M, F] bf16."""
    assert gate_up.dim() == 2 and gate_up.shape[1] % 2 == 0
    if gate_up.stride(-1) != 1:
        gate_up = gate_up.contiguous()
    M, two_F = gate_up.shape
    F_dim = two_F // 2
    if out is None:
        out = torch.empty((M, F_dim), dtype=gate_up.dtype, device=gate_up.device)
    else:
        assert out.stride(-1) == 1
    if M == 0:
        return out
    if F_dim >= 2048:
        BLOCK_F, num_warps = 2048, 8
    elif F_dim >= 1024:
        BLOCK_F, num_warps = 1024, 4
    else:
        BLOCK_F, num_warps = 256, 4
    grid = (M, triton.cdiv(F_dim, BLOCK_F))
    _swiglu7_kernel[grid](
        gate_up,
        out,
        M,
        F_dim,
        gate_up.stride(0),
        out.stride(0),
        BLOCK_F=BLOCK_F,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused RMSNorm (single- or 3-modality without repeat_interleave)
# ---------------------------------------------------------------------------


@triton.jit
def _rms_norm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    N_rows,
    D: tl.constexpr,
    stride_xm,
    stride_ym,
    s0,
    s1,
    has_weight: tl.constexpr,
    multi_mod: tl.constexpr,
    out_fp32: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= N_rows:
        return
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd
    if has_weight:
        if multi_mod:
            m_idx = tl.where(row < s0, 0, tl.where(row < s0 + s1, 1, 2)).to(tl.int64)
            w = tl.load(W_ptr + m_idx * D + offs, mask=mask, other=1.0).to(tl.float32)
        else:
            w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if out_fp32:
        tl.store(Y_ptr + row * stride_ym + offs, y, mask=mask)
    else:
        tl.store(Y_ptr + row * stride_ym + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _rms_norm_tiled_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    N_rows,
    D: tl.constexpr,
    stride_xm,
    stride_ym,
    s0,
    s1,
    has_weight: tl.constexpr,
    multi_mod: tl.constexpr,
    out_fp32: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """2-pass tiled RMSNorm for very wide rows (e.g. D=24576) to avoid SM89 register spilling."""
    row = tl.program_id(0).to(tl.int64)
    if row >= N_rows:
        return
    x_base = X_ptr + row * stride_xm
    y_base = Y_ptr + row * stride_ym

    sum_sq = 0.0
    for c0 in range(0, D, BLOCK_D):
        offs = c0 + tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(sum_sq / D + eps)

    m_idx = tl.where(row < s0, 0, tl.where(row < s0 + s1, 1, 2)).to(tl.int64)
    for c0 in range(0, D, BLOCK_D):
        offs = c0 + tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        if has_weight:
            if multi_mod:
                w = tl.load(W_ptr + m_idx * D + offs, mask=mask, other=1.0).to(tl.float32)
            else:
                w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if out_fp32:
            tl.store(y_base + offs, y, mask=mask)
        else:
            tl.store(y_base + offs, y.to(tl.bfloat16), mask=mask)


def rms_norm_fused(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    sizes: list[int],
    eps: float = 1e-6,
    out_dtype: Optional[torch.dtype] = None,
    in_place: bool = False,
) -> torch.Tensor:
    """Fused RMSNorm supporting 2D [S, D] and 3D [S, H, D] with optional 3-modality weights."""
    target_dtype = out_dtype or x.dtype
    orig_shape = x.shape
    D = orig_shape[-1]
    if x.dim() == 3:
        S, H, _ = orig_shape
        x_2d = x.reshape(S * H, D).contiguous()
        eff_s0 = sizes[0] * H if len(sizes) >= 1 else S * H
        eff_s1 = sizes[1] * H if len(sizes) >= 2 else 0
    else:
        x_2d = x.contiguous()
        eff_s0 = sizes[0] if len(sizes) >= 1 else x_2d.shape[0]
        eff_s1 = sizes[1] if len(sizes) >= 2 else 0

    N_rows = x_2d.shape[0]
    if in_place and target_dtype == x_2d.dtype:
        y_2d = x_2d
    else:
        y_2d = torch.empty((N_rows, D), dtype=target_dtype, device=x.device)
    if N_rows == 0:
        return y_2d.view(orig_shape)

    has_weight = weight is not None
    w_c = weight.contiguous() if has_weight else x_2d
    multi_mod = has_weight and (w_c.numel() > D)

    if D > 8192:
        _rms_norm_tiled_kernel[(N_rows,)](
            x_2d,
            w_c,
            y_2d,
            N_rows,
            D,
            x_2d.stride(0),
            y_2d.stride(0),
            eff_s0,
            eff_s1,
            has_weight=has_weight,
            multi_mod=multi_mod,
            out_fp32=(target_dtype == torch.float32),
            eps=eps,
            BLOCK_D=4096,
            num_warps=8,
        )
    else:
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 8 if BLOCK_D >= 4096 else (4 if BLOCK_D >= 1024 else 2)
        _rms_norm_kernel[(N_rows,)](
            x_2d,
            w_c,
            y_2d,
            N_rows,
            D,
            x_2d.stride(0),
            y_2d.stride(0),
            eff_s0,
            eff_s1,
            has_weight=has_weight,
            multi_mod=multi_mod,
            out_fp32=(target_dtype == torch.float32),
            eps=eps,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
        )
    return y_2d.view(orig_shape)


# ---------------------------------------------------------------------------
# 3. Fused mHC (4-stream Sinkhorn 20 iters + Pre/Post Stream Mixing)
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_sinkhorn_4x4_kernel(
    H_ptr,       # [T, 24] fp32  (pre[4] | post[4] | res[16])
    Bias_ptr,    # [24] fp32
    Pre_ptr,     # [T, 4] bf16  (sigmoid(pre).to(bf16))
    Post_ptr,    # [T, 4] bf16  (2 * sigmoid(post).to(bf16))
    Res_ptr,     # [T, 16] bf16 (doubly stochastic 4x4)
    T,
    eps: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    base = H_ptr + row * 24

    i4 = tl.arange(0, 4).to(tl.int64)
    pre_v = tl.load(base + i4) + tl.load(Bias_ptr + i4)
    post_v = tl.load(base + 4 + i4) + tl.load(Bias_ptr + 4 + i4)
    tl.store(Pre_ptr + row * 4 + i4, tl.sigmoid(pre_v).to(tl.bfloat16))
    tl.store(Post_ptr + row * 4 + i4, (2.0 * tl.sigmoid(post_v)).to(tl.bfloat16))

    r = tl.arange(0, 4)[:, None].to(tl.int64)
    c = tl.arange(0, 4)[None, :].to(tl.int64)
    idx16 = r * 4 + c
    logits = tl.load(base + 8 + idx16) + tl.load(Bias_ptr + 8 + idx16)
    row_max = tl.max(logits, axis=1)[:, None]
    ex = tl.exp(logits - row_max)
    m = ex / tl.sum(ex, axis=1)[:, None] + eps

    for _ in range(SINKHORN_ITERS):
        m = m / (tl.sum(m, axis=0)[None, :] + eps)
        m = m / (tl.sum(m, axis=1)[:, None] + eps)

    tl.store(Res_ptr + row * 16 + idx16, m.to(tl.bfloat16))


@triton.jit
def _mhc_pre_mix_kernel(
    S_ptr,      # [T, 4, C] bf16
    Pre_ptr,    # [T, 4] bf16
    Out_ptr,    # [T, C] bf16
    T,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = (row < T) & (offs < C)

    w0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    w1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    w2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    w3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)

    c64 = tl.full((), C, dtype=tl.int64)
    s_base = S_ptr + row * (4 * c64) + offs
    acc = (
        w0 * tl.load(s_base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
        + w1 * tl.load(s_base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
        + w2 * tl.load(s_base + 2 * c64, mask=mask, other=0.0).to(tl.float32)
        + w3 * tl.load(s_base + 3 * c64, mask=mask, other=0.0).to(tl.float32)
    )
    tl.store(Out_ptr + row * c64 + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_mix_kernel(
    S_ptr,      # [T, 4, C] bf16
    Branch_ptr, # [T, C] bf16
    Post_ptr,   # [T, 4] bf16
    Res_ptr,    # [T, 4, 4] bf16
    Out_ptr,    # [T, 4, C] bf16
    T,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = (row < T) & (offs < C)

    c64 = tl.full((), C, dtype=tl.int64)
    s_base = S_ptr + row * (4 * c64) + offs
    s0 = tl.load(s_base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * c64, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * c64, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Branch_ptr + row * c64 + offs, mask=mask, other=0.0).to(tl.float32)

    p_base = Post_ptr + row * 4
    r_base = Res_ptr + row * 16
    o_base = Out_ptr + row * (4 * c64) + offs

    for i in tl.static_range(4):
        pi = tl.load(p_base + i).to(tl.float32)
        r0 = tl.load(r_base + i * 4 + 0).to(tl.float32)
        r1 = tl.load(r_base + i * 4 + 1).to(tl.float32)
        r2 = tl.load(r_base + i * 4 + 2).to(tl.float32)
        r3 = tl.load(r_base + i * 4 + 3).to(tl.float32)
        val = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + pi * b
        tl.store(o_base + i * c64, val.to(tl.bfloat16), mask=mask)


def mhc_pre_fused(
    s: torch.Tensor,
    h_logits: torch.Tensor,
    bias: torch.Tensor,
    sinkhorn_iters: int = 20,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 4-stream Sinkhorn + pre-mixing. s: [T, 4, C] bf16, h_logits: [T, 24] fp32."""
    T, n, C = s.shape
    assert n == 4 and h_logits.shape == (T, 24)
    h_pre = torch.empty((T, 4), dtype=torch.bfloat16, device=s.device)
    h_post = torch.empty((T, 4), dtype=torch.bfloat16, device=s.device)
    h_res = torch.empty((T, 4, 4), dtype=torch.bfloat16, device=s.device)
    mixed = torch.empty((T, C), dtype=torch.bfloat16, device=s.device)
    if T == 0:
        return h_post, h_res, mixed

    _mhc_sinkhorn_4x4_kernel[(T,)](
        h_logits.contiguous(),
        bias.contiguous(),
        h_pre,
        h_post,
        h_res,
        T,
        eps=eps,
        SINKHORN_ITERS=sinkhorn_iters,
        num_warps=1,
    )
    BLOCK_C = 512
    _mhc_pre_mix_kernel[(T, triton.cdiv(C, BLOCK_C))](
        s.contiguous(), h_pre, mixed, T, C, BLOCK_C=BLOCK_C, num_warps=4
    )
    return h_post, h_res, mixed


def mhc_post_fused(
    s: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    in_place: bool = False,
) -> torch.Tensor:
    """Fused 4-stream post-mixing. Safe to run in_place=True since all 4 streams are loaded into registers first."""
    T, n, C = s.shape
    assert n == 4
    s_contig = s.contiguous()
    res_out = s_contig if in_place else torch.empty_like(s_contig)
    if T == 0:
        return res_out
    BLOCK_C = 512
    _mhc_post_mix_kernel[(T, triton.cdiv(C, BLOCK_C))](
        s_contig,
        out.contiguous(),
        h_post.contiguous(),
        h_res.contiguous(),
        res_out,
        T,
        C,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return res_out


# ---------------------------------------------------------------------------
# 4. Fused QK-Norm + Permute + RoPE -> [1, H, valid, D] & Sink + Gate + Perm
# ---------------------------------------------------------------------------


@triton.jit
def _qk_norm_rope_to_bhsd_kernel(
    In_ptr,       # [S, ...], row r head h starts at r * stride_in_r + h * D
    W_ptr,        # [num_mod * D] fp32
    Rope_ptr,     # [S, 2 * half] fp32  ([sin | cos])
    InvPerm_ptr,  # [S] int64  (seq pos s -> modality-sorted row r)
    Out_ptr,      # [H, valid, D] bf16
    valid,
    s0,
    s1,
    stride_in_r,
    stride_rope_s,
    stride_out_h,
    stride_out_s,
    D: tl.constexpr,
    HALF: tl.constexpr,
    multi_mod: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if s >= valid:
        return

    r = tl.load(InvPerm_ptr + s).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D

    x_base = In_ptr + r * stride_in_r + h * D
    x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    if multi_mod:
        m_idx = tl.where(r < s0, 0, tl.where(r < s0 + s1, 1, 2)).to(tl.int64)
        w = tl.load(W_ptr + m_idx * D + offs, mask=mask, other=1.0).to(tl.float32)
    else:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    xn = x * rstd * w

    out_base = Out_ptr + h * stride_out_h + s * stride_out_s
    tl.store(out_base + offs, xn.to(tl.bfloat16), mask=(offs >= 2 * HALF) & mask)

    j = tl.arange(0, BLOCK_D // 2).to(tl.int64)
    hmask = j < HALF
    x1 = tl.load(x_base + j, mask=hmask, other=0.0).to(tl.float32) * rstd
    x2 = tl.load(x_base + HALF + j, mask=hmask, other=0.0).to(tl.float32) * rstd
    if multi_mod:
        m_idx = tl.where(r < s0, 0, tl.where(r < s0 + s1, 1, 2)).to(tl.int64)
        w1 = tl.load(W_ptr + m_idx * D + j, mask=hmask, other=1.0).to(tl.float32)
        w2 = tl.load(W_ptr + m_idx * D + HALF + j, mask=hmask, other=1.0).to(tl.float32)
    else:
        w1 = tl.load(W_ptr + j, mask=hmask, other=1.0).to(tl.float32)
        w2 = tl.load(W_ptr + HALF + j, mask=hmask, other=1.0).to(tl.float32)
    x1 = x1 * w1
    x2 = x2 * w2

    rope_base = Rope_ptr + s * stride_rope_s
    sin = tl.load(rope_base + j, mask=hmask, other=0.0).to(tl.float32)
    cos = tl.load(rope_base + HALF + j, mask=hmask, other=0.0).to(tl.float32)

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    tl.store(out_base + j, y1.to(tl.bfloat16), mask=hmask)
    tl.store(out_base + HALF + j, y2.to(tl.bfloat16), mask=hmask)


def qk_norm_rope_to_bhsd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rope: torch.Tensor,
    inv_perm: torch.Tensor,
    sizes: list[int],
    num_heads: int,
    head_dim: int,
    valid: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused QK RMSNorm + inv_perm + partial RoPE + [1, H, valid, D] layout for cuDNN SDPA."""
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    rope_c = rope.contiguous()
    weight_c = weight.contiguous()
    inv_perm_c = inv_perm.contiguous()

    half = rope_c.shape[-1] // 2
    out = torch.empty((1, num_heads, valid, head_dim), dtype=torch.bfloat16, device=x_2d.device)
    if valid == 0:
        return out
    multi_mod = weight_c.numel() > head_dim
    s0 = sizes[0] if len(sizes) >= 1 else x_2d.shape[0]
    s1 = sizes[1] if len(sizes) >= 2 else 0
    BLOCK_D = triton.next_power_of_2(head_dim)
    _qk_norm_rope_to_bhsd_kernel[(valid, num_heads)](
        x_2d,
        weight_c,
        rope_c,
        inv_perm_c,
        out[0],
        valid,
        s0,
        s1,
        x_2d.stride(0),
        rope_c.stride(0),
        out.stride(1),
        out.stride(2),
        D=head_dim,
        HALF=half,
        multi_mod=multi_mod,
        eps=eps,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )
    return out


@triton.jit
def _v_perm_to_bhsd_kernel(
    V_ptr,        # [S, H*D] bf16 (strided slice of qkv)
    InvPerm_ptr,  # [S] int64
    Out_ptr,      # [H, valid, D] bf16
    valid,
    stride_in_r,
    stride_out_h,
    stride_out_s,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if s >= valid:
        return
    r = tl.load(InvPerm_ptr + s).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    v = tl.load(V_ptr + r * stride_in_r + h * D + offs, mask=mask, other=0.0)
    tl.store(Out_ptr + h * stride_out_h + s * stride_out_s + offs, v, mask=mask)


def v_perm_to_bhsd(
    v_2d: torch.Tensor,
    inv_perm: torch.Tensor,
    num_heads: int,
    head_dim: int,
    valid: int,
) -> torch.Tensor:
    if v_2d.stride(-1) != 1:
        v_2d = v_2d.contiguous()
    out = torch.empty((1, num_heads, valid, head_dim), dtype=torch.bfloat16, device=v_2d.device)
    if valid == 0:
        return out
    BLOCK_D = triton.next_power_of_2(head_dim)
    _v_perm_to_bhsd_kernel[(valid, num_heads)](
        v_2d,
        inv_perm.contiguous(),
        out[0],
        valid,
        v_2d.stride(0),
        out.stride(1),
        out.stride(2),
        D=head_dim,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )
    return out


@triton.jit
def _sink_gate_perm_kernel(
    Out_bhsd_ptr,  # [H, valid, D] bf16
    Lse_ptr,       # [H, valid] fp32
    Sinks_ptr,     # [H] fp32
    Gate_ptr,      # [S, H] fp32 (raw linear_g output before sigmoid)
    Perm_ptr,      # [S] int64  (modality-sorted row r -> seq pos s)
    Dst_ptr,       # [S, H * D] bf16
    S,
    valid,
    stride_o_h,
    stride_o_s,
    stride_lse_h,
    stride_g_r,
    stride_dst_r,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if r >= S:
        return
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    dst_base = Dst_ptr + r * stride_dst_r + h * D

    s = tl.load(Perm_ptr + r).to(tl.int64)
    if s >= valid:
        tl.store(dst_base + offs, tl.zeros((BLOCK_D,), dtype=tl.bfloat16), mask=mask)
        return

    o = tl.load(Out_bhsd_ptr + h * stride_o_h + s * stride_o_s + offs, mask=mask, other=0.0).to(tl.float32)
    lse = tl.load(Lse_ptr + h * stride_lse_h + s).to(tl.float32)
    sink = tl.load(Sinks_ptr + h).to(tl.float32)
    g_raw = tl.load(Gate_ptr + r * stride_g_r + h).to(tl.float32)

    scale = tl.sigmoid(lse - sink) * tl.sigmoid(g_raw)
    tl.store(dst_base + offs, (o * scale).to(tl.bfloat16), mask=mask)


def _normalize_lse_2d(lse: torch.Tensor) -> torch.Tensor:
    """Normalize cuDNN SDPA LSE output ([1, H, L, 1] or [1, H, L]) -> contiguous [H, L] fp32."""
    if lse.ndim == 4:
        return lse[0, :, :, 0].float().contiguous()
    if lse.ndim == 3:
        return lse[0].float().contiguous()
    raise ValueError(f"Unexpected LSE shape from cuDNN SDPA: {tuple(lse.shape)}")


def attention_with_sinks_and_gate_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    sinks: torch.Tensor,
    g_raw: torch.Tensor,
    perm: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    """Run cuDNN 9 GQA SDPA + fused (sink rescaling * output gate * permute -> [S, H*D] bf16)."""
    _, H, _, D = q_bhsd.shape
    S = perm.shape[0]
    dst = torch.empty((S, H * D), dtype=torch.bfloat16, device=q_bhsd.device)
    if S == 0:
        return dst
    if valid == 0:
        dst.zero_()
        return dst

    out_bhsd, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        q_bhsd, k_bhsd, v_bhsd, None, True, 0.0, False, scale=D**-0.5
    )
    lse_2d = _normalize_lse_2d(lse)
    g_c = g_raw.contiguous()
    sinks_c = sinks.contiguous()
    perm_c = perm.contiguous()

    BLOCK_D = triton.next_power_of_2(D)
    _sink_gate_perm_kernel[(S, H)](
        out_bhsd[0],
        lse_2d,
        sinks_c,
        g_c,
        perm_c,
        dst,
        S,
        valid,
        out_bhsd.stride(1),
        out_bhsd.stride(2),
        lse_2d.stride(0),
        g_c.stride(0),
        dst.stride(0),
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )
    return dst


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    """Exact MAGI-2 GQA (64:8) attention with attention sinks via cuDNN SDPA returning LSE.

    Inputs: q [S, Hq, D], k [S, Hkv, D], v [S, Hkv, D] in bf16; sinks [Hq] in fp32.
    Returns: [S, Hq, D] in bf16 (zeros on padding rows >= valid).
    """
    S, H, D = q.shape
    if S == 0 or valid == 0:
        return torch.zeros((S, H, D), dtype=q.dtype, device=q.device)
    qv = q[:valid].transpose(0, 1).unsqueeze(0).contiguous()
    kv = k[:valid].transpose(0, 1).unsqueeze(0).contiguous()
    vv = v[:valid].transpose(0, 1).unsqueeze(0).contiguous()

    out_bhsd, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        qv, kv, vv, None, True, 0.0, False, scale=D**-0.5
    )
    lse_2d = _normalize_lse_2d(lse)  # [H, valid]
    weight = torch.sigmoid(lse_2d - sinks.float().view(H, 1)).view(1, H, valid, 1)
    out_valid = (out_bhsd.float() * weight).to(q.dtype)[0].transpose(0, 1).contiguous()
    if valid == S:
        return out_valid
    out_full = torch.zeros((S, H, D), dtype=q.dtype, device=q.device)
    out_full[:valid].copy_(out_valid)
    return out_full
