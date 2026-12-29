"""Fused SM89 Triton kernels and cuDNN GQA attention-with-sinks for MAGI-2."""

from __future__ import annotations

import os
from typing import Optional

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".triton"),
)

import torch
import triton
import triton.language as tl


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
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_F + tl.arange(0, BLOCK_F)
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
    M, two_F = gate_up.shape
    F_dim = two_F // 2
    if out is None:
        out = torch.empty((M, F_dim), dtype=gate_up.dtype, device=gate_up.device)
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
    row = tl.program_id(0)
    if row >= N_rows:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd
    if has_weight:
        if multi_mod:
            # Map row to modality index 0, 1, or 2
            m_idx = tl.where(row < s0, 0, tl.where(row < s0 + s1, 1, 2))
            w = tl.load(W_ptr + m_idx * D + offs, mask=mask, other=1.0).to(tl.float32)
        else:
            w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if out_fp32:
        tl.store(Y_ptr + row * stride_ym + offs, y, mask=mask)
    else:
        tl.store(Y_ptr + row * stride_ym + offs, y.to(tl.bfloat16), mask=mask)


def rms_norm_fused(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    sizes: list[int],
    eps: float = 1e-6,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Fused RMSNorm supporting 2D [S, D] and 3D [S, H, D] with optional 3-modality weights."""
    target_dtype = out_dtype or x.dtype
    orig_shape = x.shape
    D = orig_shape[-1]
    if x.dim() == 3:
        # [S, H, D] -> each row s has H heads sharing modality(s)
        S, H, _ = orig_shape
        x_2d = x.reshape(S * H, D).contiguous()
        eff_s0 = sizes[0] * H if len(sizes) >= 1 else S * H
        eff_s1 = sizes[1] * H if len(sizes) >= 2 else 0
    else:
        x_2d = x.contiguous()
        eff_s0 = sizes[0] if len(sizes) >= 1 else x_2d.shape[0]
        eff_s1 = sizes[1] if len(sizes) >= 2 else 0

    N_rows = x_2d.shape[0]
    y_2d = torch.empty((N_rows, D), dtype=target_dtype, device=x.device)
    if N_rows == 0:
        return y_2d.view(orig_shape)

    has_weight = weight is not None
    multi_mod = has_weight and (weight.numel() > D)
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 8 if BLOCK_D >= 4096 else (4 if BLOCK_D >= 1024 else 2)

    _rms_norm_kernel[(N_rows,)](
        x_2d,
        weight if has_weight else x_2d,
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
    row = tl.program_id(0)
    if row >= T:
        return
    base = H_ptr + row * 24

    # pre [4] and post [4]
    i4 = tl.arange(0, 4)
    pre_v = tl.load(base + i4) + tl.load(Bias_ptr + i4)
    post_v = tl.load(base + 4 + i4) + tl.load(Bias_ptr + 4 + i4)
    tl.store(Pre_ptr + row * 4 + i4, tl.sigmoid(pre_v).to(tl.bfloat16))
    tl.store(Post_ptr + row * 4 + i4, (2.0 * tl.sigmoid(post_v)).to(tl.bfloat16))

    # res [4, 4] softmax over last dim + 20 Sinkhorn iters in registers!
    r = tl.arange(0, 4)[:, None]
    c = tl.arange(0, 4)[None, :]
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
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (row < T) & (offs < C)

    w0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    w1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    w2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    w3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)

    s_base = S_ptr + row * (4 * C) + offs
    acc = (
        w0 * tl.load(s_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    )
    tl.store(Out_ptr + row * C + offs, acc.to(tl.bfloat16), mask=mask)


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
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (row < T) & (offs < C)

    s_base = S_ptr + row * (4 * C) + offs
    s0 = tl.load(s_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Branch_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)

    p_base = Post_ptr + row * 4
    r_base = Res_ptr + row * 16
    o_base = Out_ptr + row * (4 * C) + offs

    for i in tl.static_range(4):
        pi = tl.load(p_base + i).to(tl.float32)
        r0 = tl.load(r_base + i * 4 + 0).to(tl.float32)
        r1 = tl.load(r_base + i * 4 + 1).to(tl.float32)
        r2 = tl.load(r_base + i * 4 + 2).to(tl.float32)
        r3 = tl.load(r_base + i * 4 + 3).to(tl.float32)
        val = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + pi * b
        tl.store(o_base + i * C, val.to(tl.bfloat16), mask=mask)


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
    s = tl.program_id(0)
    h = tl.program_id(1)
    if s >= valid:
        return

    r = tl.load(InvPerm_ptr + s)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x_base = In_ptr + r * stride_in_r + h * D
    x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)

    # RMSNorm (fp32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    if multi_mod:
        m_idx = tl.where(r < s0, 0, tl.where(r < s0 + s1, 1, 2))
        w = tl.load(W_ptr + m_idx * D + offs, mask=mask, other=1.0).to(tl.float32)
    else:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    xn = x * rstd * w

    # Partial RoPE: rotate [0..HALF) with [HALF..2*HALF), keep [2*HALF..D) unchanged
    # Compute paired index: for j < HALF -> partner is j + HALF; for HALF <= j < 2*HALF -> partner is j - HALF
    # Use register-level loading of sin/cos + partner via shared/local gather or two half loads!
    # Since D <= 128 and HALF <= 64, load x1/x2 cleanly via offsets:
    # Actually simplest & fastest in Triton: store xn? No, compute with two half-length loads directly!
    out_base = Out_ptr + h * stride_out_h + s * stride_out_s
    # Store unrotated tail [2*HALF..D) first if any, and rotated halves cleanly:
    tl.store(out_base + offs, xn.to(tl.bfloat16), mask=(offs >= 2 * HALF) & mask)

    j = tl.arange(0, BLOCK_D // 2)
    hmask = j < HALF
    # Re-read x1, x2 from In_ptr? Even better: compute x1, x2 directly with rstd & w!
    x1 = tl.load(x_base + j, mask=hmask, other=0.0).to(tl.float32) * rstd
    x2 = tl.load(x_base + HALF + j, mask=hmask, other=0.0).to(tl.float32) * rstd
    if multi_mod:
        m_idx = tl.where(r < s0, 0, tl.where(r < s0 + s1, 1, 2))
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
    """Fused QK RMSNorm + inv_perm + partial RoPE + [1, H, valid, D] layout for cuDNN SDPA.

    x_2d: [S, num_heads * head_dim] bf16 (may be a non-contiguous slice of qkv!)
    Returns: [1, num_heads, valid, head_dim] contiguous bf16.
    """
    half = rope.shape[-1] // 2
    out = torch.empty((1, num_heads, valid, head_dim), dtype=torch.bfloat16, device=x_2d.device)
    multi_mod = weight.numel() > head_dim
    s0 = sizes[0] if len(sizes) >= 1 else x_2d.shape[0]
    s1 = sizes[1] if len(sizes) >= 2 else 0
    BLOCK_D = triton.next_power_of_2(head_dim)
    _qk_norm_rope_to_bhsd_kernel[(valid, num_heads)](
        x_2d,
        weight.contiguous(),
        rope.contiguous(),
        inv_perm.contiguous(),
        out[0],
        valid,
        s0,
        s1,
        x_2d.stride(0),
        rope.stride(0),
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
    s = tl.program_id(0)
    h = tl.program_id(1)
    if s >= valid:
        return
    r = tl.load(InvPerm_ptr + s)
    offs = tl.arange(0, BLOCK_D)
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
    out = torch.empty((1, num_heads, valid, head_dim), dtype=torch.bfloat16, device=v_2d.device)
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
    r = tl.program_id(0)
    h = tl.program_id(1)
    if r >= S:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    dst_base = Dst_ptr + r * stride_dst_r + h * D

    s = tl.load(Perm_ptr + r)
    if s >= valid:
        tl.store(dst_base + offs, tl.zeros((BLOCK_D,), dtype=tl.bfloat16), mask=mask)
        return

    o = tl.load(Out_bhsd_ptr + h * stride_o_h + s * stride_o_s + offs, mask=mask, other=0.0).to(tl.float32)
    lse = tl.load(Lse_ptr + h * stride_lse_h + s).to(tl.float32)
    sink = tl.load(Sinks_ptr + h).to(tl.float32)
    g_raw = tl.load(Gate_ptr + r * stride_g_r + h).to(tl.float32)

    # Match upstream rounding order: o_sink = (o * sigmoid(lse - sink)).to(bf16), then * sigmoid(g)
    # In fp32 registers this is within 1 BF16 ULP and eliminates 3 full-tensor HBM round trips!
    scale = tl.sigmoid(lse - sink) * tl.sigmoid(g_raw)
    tl.store(dst_base + offs, (o * scale).to(tl.bfloat16), mask=mask)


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
    out_bhsd, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        q_bhsd, k_bhsd, v_bhsd, None, True, 0.0, False, scale=D**-0.5
    )
    lse_2d = lse[0, :, :, 0].contiguous()  # [H, valid] fp32
    dst = torch.empty((S, H * D), dtype=torch.bfloat16, device=q_bhsd.device)
    BLOCK_D = triton.next_power_of_2(D)
    _sink_gate_perm_kernel[(S, H)](
        out_bhsd[0],
        lse_2d,
        sinks.contiguous(),
        g_raw.contiguous(),
        perm.contiguous(),
        dst,
        S,
        valid,
        out_bhsd.stride(1),
        out_bhsd.stride(2),
        lse_2d.stride(0),
        g_raw.stride(0),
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
    # cuDNN SDPA expects [B, H, L, D]
    qv = q[:valid].transpose(0, 1).unsqueeze(0).contiguous()
    kv = k[:valid].transpose(0, 1).unsqueeze(0).contiguous()
    vv = v[:valid].transpose(0, 1).unsqueeze(0).contiguous()

    out_bhsd, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        qv, kv, vv, None, True, 0.0, False, scale=D**-0.5
    )
    # lse: [1, H, valid, 1] fp32; sinks: [H] fp32
    weight = torch.sigmoid(lse.float() - sinks.float().view(1, H, 1, 1))
    out_valid = (out_bhsd.float() * weight).to(q.dtype)[0].transpose(0, 1).contiguous()
    if valid == S:
        return out_valid
    out_full = torch.zeros((S, H, D), dtype=q.dtype, device=q.device)
    out_full[:valid].copy_(out_valid)
    return out_full
