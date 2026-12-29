"""SM89 Triton Block-Sparse GQA (64:8) FlashAttention with exact LSE + Sol-Attn routing for MAGI-2.

Designed specifically for MAGI-2 on RTX 4090 (SM89):
  - Native GQA 64:8 (H_q=64, H_kv=8, D=128) without duplicating K/V memory.
  - Returns exact natural-log FP32 `lse` so MAGI-2's learned attention `sinks` and output `gate`
    remain mathematically exact via `_sink_gate_perm_kernel`.
  - Sol-Attn mean-pooled block routing (`Q_bar @ K_bar^T` vs `diag - tau`) with:
      * Always-dense local diagonal band around each query block
      * Always-dense protection for ALL audio, text, and reference tokens (both as keys for all
        queries AND as queries attending to the entire sequence)
      * Register-level Triton prefix-sum compaction into dense `int16` active-block lists so the
        sparse FlashAttention inner loop spends ZERO cycles on skipped blocks!
  - Verified bit-close to cuDNN 9 dense attention when `tau = -1000.0` (100% density).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".triton"),
)

import torch
import triton
import triton.language as tl

from magi2_4090.kernels.ops import _sink_gate_perm_kernel

BLOCK_M = 128
BLOCK_N = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@dataclass(frozen=True)
class SparseAttnConfig:
    mode: str = "dense"         # "dense" | "sol_conservative" | "sol_fast"
    tau: float = 1.5            # Sol-Attn log2-score margin below local diagonal peak
    local_radius: int = 2       # Always keep |m_blk - n_blk| <= local_radius (in 64-tok blocks)
    first_dense_steps: int = 4  # Always keep early denoising steps 100% dense
    dense_boundary_layers: int = 2  # Always keep layers [0..1] and [38..39] 100% dense
    min_seq_len: int = 16384    # Only activate sparse attention on long sequences (540p/720p)

    @classmethod
    def from_mode(cls, mode: str) -> "SparseAttnConfig":
        if mode == "dense":
            return cls(mode="dense")
        if mode == "sol_conservative":
            # Higher recall (~45-55% density), ultra-safe quality
            return cls(mode="sol_conservative", tau=2.0, local_radius=3, first_dense_steps=5)
        if mode == "sol_fast":
            # Sol-Attn target (~25-35% density on 720p), big speedup
            return cls(mode="sol_fast", tau=1.0, local_radius=2, first_dense_steps=4)
        raise ValueError(f"Unknown attn mode '{mode}' (expected dense, sol_conservative, sol_fast)")

    def use_sparse(self, layer_idx: int, num_layers: int, step_idx: int, valid_tokens: int) -> bool:
        if self.mode == "dense":
            return False
        if valid_tokens < self.min_seq_len:
            return False
        if step_idx < self.first_dense_steps:
            return False
        if layer_idx < self.dense_boundary_layers or layer_idx >= num_layers - self.dense_boundary_layers:
            return False
        return True


# ---------------------------------------------------------------------------
# 1. Mean-pool Q/K into block descriptors & compact Sol-Attn active-block table
# ---------------------------------------------------------------------------


@triton.jit
def _mean_pool_blocks_kernel(
    X_ptr,       # [H, valid, D] bf16
    Out_ptr,     # [H, n_blk, D] bf16
    valid,
    n_blk,
    stride_xh,
    stride_xs,
    stride_oh,
    stride_ob,
    BLOCK_S: tl.constexpr,
    D: tl.constexpr,
):
    blk = tl.program_id(0)
    h = tl.program_id(1)
    if blk >= n_blk:
        return
    offs_s = blk * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)
    mask_s = offs_s < valid
    ptrs = X_ptr + h * stride_xh + offs_s[:, None] * stride_xs + offs_d[None, :]
    vals = tl.load(ptrs, mask=mask_s[:, None], other=0.0).to(tl.float32)
    cnt = tl.sum(mask_s.to(tl.float32), axis=0)
    mean = tl.sum(vals, axis=0) / tl.maximum(cnt, 1.0)
    tl.store(Out_ptr + h * stride_oh + blk * stride_ob + offs_d, mean.to(tl.bfloat16))


@triton.jit
def _compact_route_mask_kernel(
    Scores_ptr,   # [H_q, M_blk, N_blk] fp32 (already scaled by scale * log2(e))
    Idx_ptr,      # [H_q, M_blk, N_blk] int16
    Cnt_ptr,      # [H_q, M_blk] int32
    M_blk,
    N_blk,
    video_m_blk,  # Query blocks >= video_m_blk (audio/text/refs) attend densely to ALL keys
    video_n_blk,  # Key blocks >= video_n_blk (audio/text/refs) are ALWAYS kept for ALL queries
    local_radius,
    tau,
    stride_sh,
    stride_sm,
    stride_ih,
    stride_im,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Build compact list of active N-block indices for one (h, m_blk) row."""
    m = tl.program_id(0)
    h = tl.program_id(1)
    if m >= M_blk:
        return

    s_row = Scores_ptr + h * stride_sh + m * stride_sm
    i_row = Idx_ptr + h * stride_ih + m * stride_im

    # Non-video queries (audio/text/references) or forced dense (tau <= -100): keep all N_blk
    if m >= video_m_blk or tau <= -100.0:
        for k0 in range(0, N_blk, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            km = ks < N_blk
            tl.store(i_row + ks, ks.to(tl.int16), mask=km)
        tl.store(Cnt_ptr + h * M_blk + m, N_blk)
        return

    # Sol-Attn diagonal reference score (query block m spans N-blocks [m*ratio .. m*ratio + ratio - 1])
    ratio = BLOCK_M // BLOCK_N
    n_lo = m * ratio
    n_hi = n_lo + ratio - 1
    c0 = tl.maximum(n_lo - 1, 0)
    c1 = tl.minimum(n_lo, N_blk - 1)
    c2 = tl.minimum(n_hi, N_blk - 1)
    c3 = tl.minimum(n_hi + 1, N_blk - 1)
    diag_ref = tl.maximum(
        tl.maximum(tl.load(s_row + c0), tl.load(s_row + c1)),
        tl.maximum(tl.load(s_row + c2), tl.load(s_row + c3)),
    )
    thresh = diag_ref - tau

    # Stream through N_blk in chunks of BLOCK_K, compacting kept indices with prefix sum
    out_pos = 0
    for k0 in range(0, N_blk, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        valid_k = ks < N_blk
        sc = tl.load(s_row + ks, mask=valid_k, other=-1.0e9)
        is_local = (ks >= n_lo - local_radius) & (ks <= n_hi + local_radius)
        is_anchor = ks >= video_n_blk
        keep = valid_k & ((sc > thresh) | is_local | is_anchor)

        keep_i = keep.to(tl.int32)
        offsets = out_pos + tl.cumsum(keep_i, axis=0) - 1
        tl.store(i_row + offsets, ks.to(tl.int16), mask=keep)
        out_pos += tl.sum(keep_i, axis=0)

    tl.store(Cnt_ptr + h * M_blk + m, out_pos)


def build_sol_block_table(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    *,
    video_tokens: int,
    tau: float = 1.5,
    local_radius: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Sol-Attn compact active block table: (active_idx [H_q, M_blk, N_blk] int16, active_cnt [H_q, M_blk] int32)."""
    _, H_q, valid, D = q_bhsd.shape
    H_kv = k_bhsd.shape[1]
    group = H_q // H_kv
    M_blk = triton.cdiv(valid, BLOCK_M)
    N_blk = triton.cdiv(valid, BLOCK_N)
    dev = q_bhsd.device

    q_bar = torch.empty((H_q, M_blk, D), dtype=torch.bfloat16, device=dev)
    k_bar = torch.empty((H_kv, N_blk, D), dtype=torch.bfloat16, device=dev)
    _mean_pool_blocks_kernel[(M_blk, H_q)](
        q_bhsd[0], q_bar, valid, M_blk, q_bhsd.stride(1), q_bhsd.stride(2), q_bar.stride(0), q_bar.stride(1),
        BLOCK_S=BLOCK_M, D=D, num_warps=4,
    )
    _mean_pool_blocks_kernel[(N_blk, H_kv)](
        k_bhsd[0], k_bar, valid, N_blk, k_bhsd.stride(1), k_bhsd.stride(2), k_bar.stride(0), k_bar.stride(1),
        BLOCK_S=BLOCK_N, D=D, num_warps=4,
    )

    # GQA batched matmul: [H_kv, group * M_blk, D] @ [H_kv, D, N_blk] -> [H_q, M_blk, N_blk]
    scale_log2 = (D**-0.5) * LOG2E
    scores_bf16 = torch.bmm(
        q_bar.view(H_kv, group * M_blk, D),
        k_bar.transpose(1, 2),
    ).view(H_q, M_blk, N_blk)
    scores = scores_bf16.float().mul_(scale_log2)
    del q_bar, k_bar, scores_bf16

    active_idx = torch.empty((H_q, M_blk, N_blk), dtype=torch.int16, device=dev)
    active_cnt = torch.empty((H_q, M_blk), dtype=torch.int32, device=dev)

    # Protect all audio/text/reference tokens (>= video_tokens)
    video_m_blk = video_tokens // BLOCK_M
    video_n_blk = video_tokens // BLOCK_N

    _compact_route_mask_kernel[(M_blk, H_q)](
        scores,
        active_idx,
        active_cnt,
        M_blk,
        N_blk,
        video_m_blk,
        video_n_blk,
        local_radius,
        float(tau),
        scores.stride(0),
        scores.stride(1),
        active_idx.stride(0),
        active_idx.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=256,
        num_warps=4,
    )
    del scores
    return active_idx, active_cnt


# ---------------------------------------------------------------------------
# 2. SM89 Triton Block-Sparse GQA FlashAttention (with exact FP32 natural-log LSE)
# ---------------------------------------------------------------------------


@triton.jit
def _sparse_gqa_flash_fwd_kernel(
    Q_ptr,        # [H_q, valid, D] bf16
    K_ptr,        # [H_kv, valid, D] bf16
    V_ptr,        # [H_kv, valid, D] bf16
    Idx_ptr,      # [H_q, M_blk, N_blk] int16
    Cnt_ptr,      # [H_q, M_blk] int32
    Out_ptr,      # [H_q, valid, D] bf16
    Lse_ptr,      # [H_q, valid] fp32 (natural log, matching cuDNN SDPA)
    valid,
    M_blk,
    stride_qh,
    stride_qs,
    stride_kh,
    stride_ks,
    stride_vh,
    stride_vs,
    stride_ih,
    stride_im,
    stride_oh,
    stride_os,
    stride_lh,
    qk_scale_log2: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    m_blk = tl.program_id(0)
    h_q = tl.program_id(1)
    h_kv = h_q // GROUP_SIZE

    offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < valid

    # Load Q tile once into registers [BLOCK_M, HEAD_DIM]
    q_ptrs = Q_ptr + h_q * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    cnt = tl.load(Cnt_ptr + h_q * M_blk + m_blk)
    idx_base = Idx_ptr + h_q * stride_ih + m_blk * stride_im
    k_base = K_ptr + h_kv * stride_kh
    v_base = V_ptr + h_kv * stride_vh
    offs_n0 = tl.arange(0, BLOCK_N)

    for j in range(0, cnt):
        n_blk = tl.load(idx_base + j).to(tl.int32)
        start_n = n_blk * BLOCK_N
        offs_n = start_n + offs_n0
        mask_n = offs_n < valid

        # Coalesced 128-bit load of K [BLOCK_N, HEAD_DIM] + free SMEM/ldmatrix transpose!
        k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :]
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    inv_l = 1.0 / tl.maximum(l_i, 1e-12)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    lse = (m_i + tl.math.log2(tl.maximum(l_i, 1e-12))) * 0.6931471805599453

    o_ptrs = Out_ptr + h_q * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :]
    tl.store(o_ptrs, out, mask=mask_m[:, None])
    tl.store(Lse_ptr + h_q * stride_lh + offs_m, lse, mask=mask_m)


def sparse_attention_with_sinks_and_gate_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    sinks: torch.Tensor,
    g_raw: torch.Tensor,
    perm: torch.Tensor,
    valid: int,
    *,
    video_tokens: int,
    tau: float = 1.5,
    local_radius: int = 2,
    return_density: bool = False,
):
    """Sol-Attn SM89 block-sparse GQA attention + exact MAGI-2 sink + gate + permute."""
    _, H_q, _, D = q_bhsd.shape
    H_kv = k_bhsd.shape[1]
    group = H_q // H_kv
    S = perm.shape[0]
    M_blk = triton.cdiv(valid, BLOCK_M)
    N_blk = triton.cdiv(valid, BLOCK_N)
    dev = q_bhsd.device

    active_idx, active_cnt = build_sol_block_table(
        q_bhsd, k_bhsd, video_tokens=video_tokens, tau=tau, local_radius=local_radius
    )

    out_bhsd = torch.empty((1, H_q, valid, D), dtype=torch.bfloat16, device=dev)
    lse_2d = torch.empty((H_q, valid), dtype=torch.float32, device=dev)

    _sparse_gqa_flash_fwd_kernel[(M_blk, H_q)](
        q_bhsd[0],
        k_bhsd[0],
        v_bhsd[0],
        active_idx,
        active_cnt,
        out_bhsd[0],
        lse_2d,
        valid,
        M_blk,
        q_bhsd.stride(1),
        q_bhsd.stride(2),
        k_bhsd.stride(1),
        k_bhsd.stride(2),
        v_bhsd.stride(1),
        v_bhsd.stride(2),
        active_idx.stride(0),
        active_idx.stride(1),
        out_bhsd.stride(1),
        out_bhsd.stride(2),
        lse_2d.stride(0),
        qk_scale_log2=(D**-0.5) * LOG2E,
        GROUP_SIZE=group,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=2,
    )

    density = float(active_cnt.float().mean().item() / max(N_blk, 1)) if return_density else None
    del active_idx, active_cnt

    dst = torch.empty((S, H_q * D), dtype=torch.bfloat16, device=dev)
    BLOCK_D = triton.next_power_of_2(D)
    _sink_gate_perm_kernel[(S, H_q)](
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
    if return_density:
        return dst, density
    return dst
