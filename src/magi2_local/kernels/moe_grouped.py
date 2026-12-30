"""Grouped MultiHeadMoE execution on RTX 4090 (SM89) using Triton NVFP4 unpack + torch._grouped_mm
+ zero-atomic deterministic Triton gather-reduce with strictly ZERO per-chunk GPU->CPU syncs.
"""

from __future__ import annotations

import itertools
from typing import Optional

import torch
import triton
import triton.language as tl

from . import ensure_writable_triton_cache
from .nvfp4 import unpack_nvfp4_linear
from .ops import swiglu7_fused

ensure_writable_triton_cache()


@triton.jit
def _moe_gather_reduce_kernel(
    YSorted_ptr,   # [S * top_k, D] bf16
    InvOrder_ptr,  # [S * top_k] int32/int64  (flat_pos = s*top_k + k -> sorted_pos)
    Probs_ptr,     # [S, top_k] fp32
    Out_ptr,       # [S, D] bf16
    S,
    stride_y_r,
    stride_p_s,
    stride_o_s,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    if s >= S:
        return
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    inv_base = InvOrder_ptr + s * TOP_K
    p_base = Probs_ptr + s * stride_p_s

    for k in tl.static_range(TOP_K):
        sorted_pos = tl.load(inv_base + k).to(tl.int64)
        w = tl.load(p_base + k).to(tl.float32)
        y = tl.load(YSorted_ptr + sorted_pos * stride_y_r + offs, mask=mask, other=0.0).to(tl.float32)
        acc += w * y

    tl.store(Out_ptr + s * stride_o_s + offs, acc.to(tl.bfloat16), mask=mask)


def moe_gather_reduce(
    y_sorted: torch.Tensor,
    inv_order: torch.Tensor,
    probs_h: torch.Tensor,
) -> torch.Tensor:
    """Deterministic, zero-atomic weighted reduction over top_k routed expert outputs.

    y_sorted:  [S * top_k, d_head] bf16
    inv_order: [S * top_k] int64
    probs_h:   [S, top_k] fp32
    Returns:   [S, d_head] bf16
    """
    S, top_k = probs_h.shape
    D = y_sorted.shape[1]
    out = torch.empty((S, D), dtype=y_sorted.dtype, device=y_sorted.device)
    if S == 0:
        return out
    y_c = y_sorted.contiguous() if y_sorted.stride(-1) != 1 else y_sorted
    inv_c = inv_order.contiguous()
    probs_c = probs_h.contiguous()
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D >= 256 else 2
    _moe_gather_reduce_kernel[(S,)](
        y_c,
        inv_c,
        probs_c,
        out,
        S,
        y_c.stride(0),
        probs_c.stride(0),
        out.stride(0),
        D=D,
        TOP_K=top_k,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
    )
    return out


class MoEScratchpad:
    """Reusable BF16 scratch buffers for unpacking E_batch experts (~201 MiB for E_batch=32)
    plus lazily-sized routing buffers for zero-atomic gather-reduce.
    """

    def __init__(
        self,
        e_batch: int = 32,
        d_head: int = 512,
        d_expert: int = 2048,
        device: torch.device | str = "cuda",
    ) -> None:
        if e_batch < 1:
            raise ValueError(f"e_batch must be >= 1, got {e_batch}")
        self.e_batch = e_batch
        self.d_head = d_head
        self.d_expert = d_expert
        self.device = torch.device(device)
        self.w_gu = torch.empty((e_batch, 2 * d_expert, d_head), dtype=torch.bfloat16, device=self.device)
        self.w_dn = torch.empty((e_batch, d_head, d_expert), dtype=torch.bfloat16, device=self.device)
        self._y_sorted: Optional[torch.Tensor] = None
        self._inv_order: Optional[torch.Tensor] = None
        self._arange: Optional[torch.Tensor] = None

    def get_routing_buffers(self, total_routed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._y_sorted is None or self._y_sorted.shape[0] < total_routed:
            self._y_sorted = torch.empty((total_routed, self.d_head), dtype=torch.bfloat16, device=self.device)
            self._inv_order = torch.empty((total_routed,), dtype=torch.int64, device=self.device)
            self._arange = torch.arange(total_routed, dtype=torch.int64, device=self.device)
        return self._y_sorted[:total_routed], self._inv_order[:total_routed], self._arange[:total_routed]


def _run_grouped_chunk(
    x_chunk: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    counts_chunk: torch.Tensor,
    counts_chunk_cpu: list[int],
) -> torch.Tensor:
    """Execute SwiGLU MLP on a chunk of E_c experts using torch._grouped_mm with ZERO GPU->CPU syncs."""
    if all(c > 0 for c in counts_chunk_cpu):
        offs = counts_chunk.cumsum(0, dtype=torch.int32)
    else:
        active_list = [i for i, c in enumerate(counts_chunk_cpu) if c > 0]
        if not active_list:
            return x_chunk.new_empty(0, x_chunk.shape[1])
        active_idx = torch.tensor(active_list, dtype=torch.long, device=x_chunk.device)
        w_gu = w_gu.index_select(0, active_idx)
        w_dn = w_dn.index_select(0, active_idx)
        offs_list = list(itertools.accumulate(counts_chunk_cpu[i] for i in active_list))
        offs = torch.tensor(offs_list, dtype=torch.int32, device=x_chunk.device)

    gu = torch._grouped_mm(x_chunk, w_gu.transpose(1, 2), offs=offs)
    hid = swiglu7_fused(gu)
    del gu
    return torch._grouped_mm(hid, w_dn.transpose(1, 2), offs=offs)


def run_moe_head_nvfp4(
    x_h: torch.Tensor,
    probs_h: torch.Tensor,
    ids_h: torch.Tensor,
    gu_q: torch.Tensor,
    gu_s: torch.Tensor,
    dn_q: torch.Tensor,
    dn_s: torch.Tensor,
    scratch: MoEScratchpad,
    inv_global_gain: float = 1.0 / 1024.0,
    counts: Optional[torch.Tensor] = None,
    counts_cpu: Optional[list[int]] = None,
) -> torch.Tensor:
    """Run one MAGI-2 MoE head (256 NVFP4 experts) on x_h [S, d_head] bf16 -> [S, d_head] bf16.

    When `counts` and `counts_cpu` are precomputed once per layer for all 16 heads, this function
    issues strictly ZERO GPU->CPU synchronizations.
    """
    S, d_head = x_h.shape
    if S == 0:
        return torch.empty_like(x_h)
    num_experts = gu_q.shape[0]
    top_k = ids_h.shape[1]
    total_routed = S * top_k

    flat_ids = ids_h.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tokens = order // top_k
    if counts is None:
        counts = torch.bincount(flat_ids, minlength=num_experts)
    if counts_cpu is None:
        counts_cpu = counts.cpu().tolist()

    y_sorted, inv_order, arange_idx = scratch.get_routing_buffers(total_routed)
    inv_order.scatter_(0, order, arange_idx)

    e_batch = scratch.e_batch
    tok_start = 0

    for e0 in range(0, num_experts, e_batch):
        e1 = min(e0 + e_batch, num_experts)
        ec = e1 - e0
        c_slice_cpu = counts_cpu[e0:e1]
        m_chunk = sum(c_slice_cpu)
        if m_chunk == 0:
            continue

        tok_end = tok_start + m_chunk
        chunk_tokens = tokens[tok_start:tok_end]
        x_chunk = x_h.index_select(0, chunk_tokens)

        w_gu = scratch.w_gu[:ec]
        w_dn = scratch.w_dn[:ec]
        unpack_nvfp4_linear(gu_q[e0:e1].contiguous(), gu_s[e0:e1].contiguous(), w_gu, inv_global_gain)
        unpack_nvfp4_linear(dn_q[e0:e1].contiguous(), dn_s[e0:e1].contiguous(), w_dn, inv_global_gain)

        y_chunk = _run_grouped_chunk(x_chunk, w_gu, w_dn, counts[e0:e1], c_slice_cpu)
        y_sorted[tok_start:tok_end].copy_(y_chunk)
        tok_start = tok_end

    return moe_gather_reduce(y_sorted, inv_order, probs_h)


def run_moe_head_bf16(
    x_h: torch.Tensor,
    probs_h: torch.Tensor,
    ids_h: torch.Tensor,
    w_gate_up_h: torch.Tensor,
    w_down_h: torch.Tensor,
    e_batch: int = 32,
) -> torch.Tensor:
    """Same grouped + deterministic gather-reduce path directly on BF16 expert weights."""
    S, d_head = x_h.shape
    if S == 0:
        return torch.empty_like(x_h)
    if e_batch < 1:
        raise ValueError(f"e_batch must be >= 1, got {e_batch}")
    num_experts = w_gate_up_h.shape[0]
    top_k = ids_h.shape[1]
    total_routed = S * top_k

    flat_ids = ids_h.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tokens = order // top_k
    counts = torch.bincount(flat_ids, minlength=num_experts)
    counts_cpu = counts.cpu().tolist()

    y_sorted = torch.empty((total_routed, d_head), dtype=x_h.dtype, device=x_h.device)
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(total_routed, dtype=order.dtype, device=order.device))

    tok_start = 0
    for e0 in range(0, num_experts, e_batch):
        e1 = min(e0 + e_batch, num_experts)
        c_slice_cpu = counts_cpu[e0:e1]
        m_chunk = sum(c_slice_cpu)
        if m_chunk == 0:
            continue

        tok_end = tok_start + m_chunk
        chunk_tokens = tokens[tok_start:tok_end]
        x_chunk = x_h.index_select(0, chunk_tokens)

        y_chunk = _run_grouped_chunk(
            x_chunk,
            w_gate_up_h[e0:e1].contiguous(),
            w_down_h[e0:e1].contiguous(),
            counts[e0:e1],
            c_slice_cpu,
        )
        y_sorted[tok_start:tok_end].copy_(y_chunk)
        tok_start = tok_end

    return moe_gather_reduce(y_sorted, inv_order, probs_h)
