"""Grouped MultiHeadMoE execution on RTX 4090 (SM89) using Triton NVFP4 unpack + torch._grouped_mm."""

from __future__ import annotations

import torch

from .nvfp4 import unpack_nvfp4_linear
from .ops import swiglu7_fused


class MoEScratchpad:
    """Reusable BF16 scratch buffers for unpacking E_batch experts at a time (~201 MiB for E_batch=32)."""

    def __init__(
        self,
        e_batch: int = 32,
        d_head: int = 512,
        d_expert: int = 2048,
        device: torch.device | str = "cuda",
    ) -> None:
        self.e_batch = e_batch
        self.d_head = d_head
        self.d_expert = d_expert
        self.device = torch.device(device)
        self.w_gu = torch.empty((e_batch, 2 * d_expert, d_head), dtype=torch.bfloat16, device=self.device)
        self.w_dn = torch.empty((e_batch, d_head, d_expert), dtype=torch.bfloat16, device=self.device)


def _run_grouped_chunk(
    x_chunk: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    counts_chunk: torch.Tensor,
) -> torch.Tensor:
    """Execute SwiGLU MLP on a chunk of E_c experts using torch._grouped_mm.

    x_chunk: [M_chunk, d_head] bf16 (sorted by expert within chunk)
    w_gu:    [E_c, 2*d_expert, d_head] bf16
    w_dn:    [E_c, d_head, d_expert] bf16
    counts_chunk: [E_c] int64 token counts per expert in this chunk
    """
    # Compact out zero-count experts so torch._grouped_mm never sees empty groups
    nonzero = counts_chunk > 0
    if not nonzero.all():
        active_idx = nonzero.nonzero(as_tuple=False).squeeze(1)
        if active_idx.numel() == 0:
            return x_chunk.new_empty(0, x_chunk.shape[1])
        w_gu = w_gu.index_select(0, active_idx)
        w_dn = w_dn.index_select(0, active_idx)
        counts_chunk = counts_chunk.index_select(0, active_idx)

    offs = counts_chunk.cumsum(0, dtype=torch.int32)
    # _grouped_mm: [M, K] @ [G, K, N] -> [M, N]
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
) -> torch.Tensor:
    """Run one MAGI-2 MoE head (256 NVFP4 experts) on x_h [S, d_head] bf16 -> [S, d_head] bf16.

    Processes experts in batches of `scratch.e_batch` (default 32), keeping peak intermediate
    VRAM tiny (~200 MiB weights + 1/8th of routed token activations).
    """
    S, d_head = x_h.shape
    num_experts = gu_q.shape[0]
    top_k = ids_h.shape[1]

    flat_ids = ids_h.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tokens = order // top_k
    weights = probs_h.reshape(-1).index_select(0, order).float()
    counts = torch.bincount(flat_ids, minlength=num_experts)
    counts_cpu = counts.cpu().tolist()

    out = torch.zeros((S, d_head), dtype=torch.float32, device=x_h.device)
    e_batch = scratch.e_batch
    tok_start = 0

    for e0 in range(0, num_experts, e_batch):
        e1 = min(e0 + e_batch, num_experts)
        ec = e1 - e0
        m_chunk = sum(counts_cpu[e0:e1])
        if m_chunk == 0:
            continue

        tok_end = tok_start + m_chunk
        chunk_tokens = tokens[tok_start:tok_end]
        chunk_weights = weights[tok_start:tok_end]
        x_chunk = x_h.index_select(0, chunk_tokens)

        w_gu = scratch.w_gu[:ec]
        w_dn = scratch.w_dn[:ec]
        unpack_nvfp4_linear(gu_q[e0:e1].contiguous(), gu_s[e0:e1].contiguous(), w_gu, inv_global_gain)
        unpack_nvfp4_linear(dn_q[e0:e1].contiguous(), dn_s[e0:e1].contiguous(), w_dn, inv_global_gain)

        y_chunk = _run_grouped_chunk(x_chunk, w_gu, w_dn, counts[e0:e1])
        out.index_add_(0, chunk_tokens, y_chunk.float() * chunk_weights.unsqueeze(1))
        tok_start = tok_end

    return out.to(x_h.dtype)


def run_moe_head_bf16(
    x_h: torch.Tensor,
    probs_h: torch.Tensor,
    ids_h: torch.Tensor,
    w_gate_up_h: torch.Tensor,
    w_down_h: torch.Tensor,
    e_batch: int = 32,
) -> torch.Tensor:
    """Same grouped execution path directly on BF16 expert weights (for exact parity tests)."""
    S, d_head = x_h.shape
    num_experts = w_gate_up_h.shape[0]
    top_k = ids_h.shape[1]

    flat_ids = ids_h.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tokens = order // top_k
    weights = probs_h.reshape(-1).index_select(0, order).float()
    counts = torch.bincount(flat_ids, minlength=num_experts)
    counts_cpu = counts.cpu().tolist()

    out = torch.zeros((S, d_head), dtype=torch.float32, device=x_h.device)
    tok_start = 0

    for e0 in range(0, num_experts, e_batch):
        e1 = min(e0 + e_batch, num_experts)
        m_chunk = sum(counts_cpu[e0:e1])
        if m_chunk == 0:
            continue

        tok_end = tok_start + m_chunk
        chunk_tokens = tokens[tok_start:tok_end]
        chunk_weights = weights[tok_start:tok_end]
        x_chunk = x_h.index_select(0, chunk_tokens)

        y_chunk = _run_grouped_chunk(
            x_chunk,
            w_gate_up_h[e0:e1].contiguous(),
            w_down_h[e0:e1].contiguous(),
            counts[e0:e1],
        )
        out.index_add_(0, chunk_tokens, y_chunk.float() * chunk_weights.unsqueeze(1))
        tok_start = tok_end

    return out.to(x_h.dtype)
