"""Single-GPU RTX 4090 MAGI-2 Diffusion Transformer with 3-stage NVMe/RAM/VRAM streaming.

Faithfully mirrors SandAI-org/MAGI-2 (`inference/model/magi2.py`) for single-GPU execution,
replacing distributed collectives and the 4,096-iteration Python MoE loop with:
  - cuDNN 9 GQA (64:8) attention returning exact LSE for attention sinks
  - Fused Triton RMSNorm (zero repeat_interleave allocations), clamped SwiGLU, and 4-stream mHC
  - Coalesced 888 GB/s Triton NVFP4 unpack + native PyTorch 2.11 `torch._grouped_mm`
  - Optional 3-stage AsyncHeadStreamer (1 or 2 NVMe drives -> Pinned RAM -> VRAM Ring)
    plus layerwise CPU->GPU offloading for non-expert weights so all 40 layers fit in 24 GiB VRAM.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from magi2_local.io_engine.streamer import AsyncHeadStreamer
from magi2_local.kernels.moe_grouped import MoEScratchpad, run_moe_head_bf16, run_moe_head_nvfp4
from magi2_local.kernels.ops import (
    attention_with_sinks,
    attention_with_sinks_and_gate_bhsd,
    mhc_post_fused,
    mhc_pre_fused,
    qk_norm_rope_to_bhsd,
    rms_norm_fused,
    swiglu7_fused,
    v_perm_to_bhsd,
)
from magi2_local.kernels.sparse_attn import SparseAttnConfig, sparse_attention_with_sinks_and_gate_bhsd

from .config import Magi2ModelConfig, MoEConfig

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


class ForwardContext:
    """Modality permutation and contiguous slice lengths for one denoising forward."""

    def __init__(
        self,
        modality: torch.Tensor,
        valid: int,
        *,
        video_tokens: int = 0,
        step_idx: int = 0,
        num_layers: int = 40,
        sparse_cfg: Optional[SparseAttnConfig] = None,
    ) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid
        self.video_tokens = video_tokens if video_tokens > 0 else self.sizes[VIDEO]
        self.step_idx = step_idx
        self.num_layers = num_layers
        self.sparse_cfg = sparse_cfg


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int], *, in_place: bool = False) -> torch.Tensor:
        return rms_norm_fused(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype, in_place=in_place)


class GroupedLinear(nn.Module):
    """Bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first rope.shape[-1] features of x [rows, heads, head_dim] by [sin | cos]."""
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


class Attention(nn.Module):
    def __init__(self, config: Magi2ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = D
        self.q_size = self.num_heads_q * D
        self.kv_size = self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def _grouped_slice_linear(
        self, x: torch.Tensor, sizes: list[int], row_start: int, row_end: int
    ) -> torch.Tensor:
        """Project `x` through rows `[row_start:row_end]` of `self.linear_qkv.weight` without materializing full QKV."""
        out_dim = row_end - row_start
        if self.linear_qkv.num_modality == 1:
            return F.linear(x, self.linear_qkv.weight[row_start:row_end])
        w = self.linear_qkv.weight.view(
            self.linear_qkv.num_modality, self.linear_qkv.out_features, self.linear_qkv.in_features
        )[:, row_start:row_end, :]
        out = x.new_empty(x.shape[0], out_dim)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, w[i].t(), out=out_rows)
        return out

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        layer_idx: int = 0,
        chunk_tokens: int = 8192,
        in_place_norm: bool = False,
    ) -> torch.Tensor:
        H, G, D = self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes, in_place=in_place_norm)
        # Chunk FP32 gate projection to avoid a multi-GiB x.float() buffer on 100K+ token 720p R2V sequences
        S = x.shape[0]
        if S <= chunk_tokens:
            g = self.linear_g(x.float(), ctx.sizes)
        else:
            g = torch.empty((S, self.num_heads_q), dtype=torch.float32, device=x.device)
            if self.linear_g.num_modality == 1:
                wg = self.linear_g.weight
                for start in range(0, S, chunk_tokens):
                    end = min(start + chunk_tokens, S)
                    g[start:end] = F.linear(x[start:end].float(), wg)
            else:
                wg = self.linear_g.weight.view(self.linear_g.num_modality, self.num_heads_q, self.linear_g.in_features)
                offset = 0
                for m, sz in enumerate(ctx.sizes):
                    if sz == 0:
                        continue
                    for start in range(0, sz, chunk_tokens):
                        end = min(start + chunk_tokens, sz)
                        g[offset + start : offset + end] = F.linear(x[offset + start : offset + end].float(), wg[m])
                    offset += sz

        # Project K, V, then Q separately and free `x` before allocating `q_bhsd` to cut ~2.5 GiB peak VRAM!
        k_raw = self._grouped_slice_linear(x, ctx.sizes, self.q_size, self.q_size + self.kv_size)
        k_bhsd = qk_norm_rope_to_bhsd(
            k_raw, self.k_norm.weight, rope, ctx.inv_perm, ctx.sizes, G, D, ctx.valid, self.k_norm.eps
        )
        del k_raw

        v_raw = self._grouped_slice_linear(x, ctx.sizes, self.q_size + self.kv_size, self.q_size + 2 * self.kv_size)
        v_bhsd = v_perm_to_bhsd(v_raw, ctx.inv_perm, G, D, ctx.valid)
        del v_raw

        q_raw = self._grouped_slice_linear(x, ctx.sizes, 0, self.q_size)
        del x
        q_bhsd = qk_norm_rope_to_bhsd(
            q_raw, self.q_norm.weight, rope, ctx.inv_perm, ctx.sizes, H, D, ctx.valid, self.q_norm.eps
        )
        del q_raw

        if ctx.sparse_cfg is not None and ctx.sparse_cfg.use_sparse(layer_idx, ctx.num_layers, ctx.step_idx, ctx.valid):
            out_gated = sparse_attention_with_sinks_and_gate_bhsd(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                self.sinks,
                g,
                ctx.perm,
                ctx.valid,
                video_tokens=ctx.video_tokens,
                tau=ctx.sparse_cfg.tau,
                local_radius=ctx.sparse_cfg.local_radius,
            )
        else:
            out_gated = attention_with_sinks_and_gate_bhsd(q_bhsd, k_bhsd, v_bhsd, self.sinks, g, ctx.perm, ctx.valid)
        del q_bhsd, k_bhsd, v_bhsd, g
        return self.linear_proj(out_gated, ctx.sizes)


class DenseMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext, chunk_tokens: int = 8192, *, in_place_norm: bool = False) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes, in_place=in_place_norm)
        S = x.shape[0]
        if S <= chunk_tokens:
            gu = self.gate_up_proj(x, ctx.sizes)
            hid = swiglu7_fused(gu)
            del gu
            return self.down_proj(hid, ctx.sizes)
        # Process per modality in chunks so [chunk, 2*16384] intermediate stays <= 512 MiB even at 720p!
        out = torch.empty_like(x)
        w_gu = self.gate_up_proj.weight.view(self.gate_up_proj.num_modality, 2 * self.down_proj.in_features, self.gate_up_proj.in_features)
        w_dn = self.down_proj.weight.view(self.down_proj.num_modality, self.down_proj.out_features, self.down_proj.in_features)
        offset = 0
        for m, sz in enumerate(ctx.sizes):
            if sz == 0:
                continue
            wm = 0 if self.gate_up_proj.num_modality == 1 else m
            for start in range(0, sz, chunk_tokens):
                end = min(start + chunk_tokens, sz)
                xm = x[offset + start : offset + end]
                gu = F.linear(xm, w_gu[wm])
                hid = swiglu7_fused(gu)
                del gu
                out[offset + start : offset + end] = F.linear(hid, w_dn[wm])
                del hid
            offset += sz
        return out


class MultiHeadMoE(nn.Module):
    """Single-GPU MultiHeadMoE supporting either in-memory BF16 weights or NVMe-streamed NVFP4 weights."""

    def __init__(self, hidden: int, config: MoEConfig, layer_idx: int, allocate_bf16_experts: bool = True) -> None:
        super().__init__()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.layer_idx = layer_idx
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.route_scale = config.route_scale
        self.d_head = hidden // config.num_heads
        self.d_expert = config.expert_intermediate_size

        total_e = self.num_heads * self.num_experts
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(total_e, self.d_head, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(total_e, dtype=torch.float32))

        if allocate_bf16_experts:
            self.W_gate_up: Optional[nn.Parameter] = nn.Parameter(
                torch.empty(total_e, 2 * self.d_expert, self.d_head, dtype=torch.bfloat16)
            )
            self.W_down: Optional[nn.Parameter] = nn.Parameter(
                torch.empty(total_e, self.d_head, self.d_expert, dtype=torch.bfloat16)
            )
        else:
            self.register_parameter("W_gate_up", None)
            self.register_parameter("W_down", None)

    def route(self, heads: torch.Tensor, chunk_tokens: int = 16384) -> Tuple[torch.Tensor, torch.Tensor]:
        """heads [S, H, d_head] -> (probs [H, S, top_k], ids [H, S, top_k]).

        Chunks along `S` on long sequences (720p/10s-30s) so transient FP32 routing logits stay small.
        """
        S = heads.shape[0]
        H, E = self.num_heads, self.num_experts
        gate_t = self.router.weight.view(H, E, self.d_head).float().transpose(1, 2)  # [H, d_head, E]
        bias_h = self.router.expert_bias.view(H, 1, E)

        if S <= chunk_tokens:
            heads_hsd = heads.transpose(0, 1).contiguous().float()
            scores = torch.sigmoid(torch.bmm(heads_hsd, gate_t))
            biased = scores + bias_h
            ids = biased.topk(self.top_k, dim=-1).indices
            probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
            return probs, ids

        probs = torch.empty((H, S, self.top_k), dtype=torch.float32, device=heads.device)
        ids = torch.empty((H, S, self.top_k), dtype=torch.int64, device=heads.device)
        for start in range(0, S, chunk_tokens):
            end = min(start + chunk_tokens, S)
            h_c = heads[start:end].transpose(0, 1).contiguous().float()
            sc = torch.sigmoid(torch.bmm(h_c, gate_t))
            id_c = (sc + bias_h).topk(self.top_k, dim=-1).indices
            ids[:, start:end] = id_c
            probs[:, start:end] = F.normalize(sc.gather(-1, id_c), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def forward(
        self,
        x: torch.Tensor,
        *,
        streamer: Optional[AsyncHeadStreamer] = None,
        scratch: Optional[MoEScratchpad] = None,
        schedule: Optional[List[Tuple[int, int]]] = None,
        schedule_cursor: Optional[List[int]] = None,
        nvme_lookahead: int = 4,
    ) -> torch.Tensor:
        S = x.shape[0]
        heads = x.view(S, self.num_heads, self.d_head)
        probs, ids = self.route(heads)
        out = torch.empty_like(heads)

        if streamer is not None:
            assert scratch is not None
            inv_gain = 1.0 / streamer.manifest.global_gain
            assert schedule is not None and schedule_cursor is not None
            base_idx = schedule_cursor[0]
            sched_len = len(schedule)

            # Batch ALL 16 heads' expert token counts in ONE single GPU->CPU transfer (32 KiB)
            # so the 16-head loop executes with ZERO GPU->CPU sync stalls!
            all_counts = torch.stack(
                [torch.bincount(ids[h].reshape(-1), minlength=self.num_experts) for h in range(self.num_heads)],
                dim=0,
            )
            all_counts_cpu = all_counts.cpu().tolist()

            # Ensure head 0 H2D is started (likely already kicked off during attention!)
            streamer.start_h2d(self.layer_idx, 0)

            for h in range(self.num_heads):
                cur_pos = base_idx + h
                # 1. Keep NVMe prefetch ring full ahead of current schedule position (strictly non-blocking!)
                for la in range(1, nvme_lookahead + 1):
                    nxt = cur_pos + la
                    if nxt < sched_len:
                        streamer.prefetch_nvme(*schedule[nxt])

                # 2. Acquire current head in VRAM (GPU-side wait on H2D event, zero CPU block)
                (gu_q, gu_s, dn_q, dn_s), vslot = streamer.acquire_head(self.layer_idx, h)

                # 3. Start async H2D for head h+1 BEFORE launching head h compute so the 17 ms PCIe DMA
                #    on copy_stream overlaps 100% with the 22 ms GPU compute of head h!
                #    (With nvme_lookahead=12, head h+1 is already complete in pinned RAM -> 0 ms io.wait!)
                if cur_pos + 1 < sched_len:
                    streamer.start_h2d(*schedule[cur_pos + 1])

                # 4. Launch ALL GPU kernels for head h (async, zero GPU->CPU sync!)
                out[:, h] = run_moe_head_nvfp4(
                    heads[:, h].contiguous(),
                    probs[h],
                    ids[h],
                    gu_q,
                    gu_s,
                    dn_q,
                    dn_s,
                    scratch,
                    inv_global_gain=inv_gain,
                    counts=all_counts[h],
                    counts_cpu=all_counts_cpu[h],
                )

                # 5. Release VRAM ring slot (records compute_done event on GPU stream)
                streamer.release_head(vslot)

            schedule_cursor[0] = base_idx + self.num_heads
            return out.reshape(S, -1)

        # In-memory BF16 grouped path (used for unit/parity tests)
        assert self.W_gate_up is not None and self.W_down is not None
        E = self.num_experts
        for h in range(self.num_heads):
            e0, e1 = h * E, (h + 1) * E
            out[:, h] = run_moe_head_bf16(
                heads[:, h].contiguous(),
                probs[h],
                ids[h],
                self.W_gate_up[e0:e1],
                self.W_down[e0:e1],
            )
        return out.reshape(S, -1)


class MoELayer(nn.Module):
    def __init__(self, config: Magi2ModelConfig, layer_idx: int, allocate_bf16_experts: bool = True) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe, layer_idx=layer_idx, allocate_bf16_experts=allocate_bf16_experts)
        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(
        self,
        x: torch.Tensor,
        ctx: ForwardContext,
        *,
        streamer: Optional[AsyncHeadStreamer] = None,
        scratch: Optional[MoEScratchpad] = None,
        schedule: Optional[List[Tuple[int, int]]] = None,
        schedule_cursor: Optional[List[int]] = None,
        nvme_lookahead: int = 4,
        chunk_tokens: int = 8192,
        in_place_norm: bool = False,
    ) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes, in_place=in_place_norm)
        split_x = self.split_linear(x)
        moe_out = self.moe_mlp(
            split_x,
            streamer=streamer,
            scratch=scratch,
            schedule=schedule,
            schedule_cursor=schedule_cursor,
            nvme_lookahead=nvme_lookahead,
        )
        del split_x
        routed = self.merge_linear(moe_out)
        del moe_out

        # Accumulate shared & modality-specific SwiGLU experts in chunks directly into `routed`
        # so 100K+ token 720p R2V sequences avoid ~5 GiB of simultaneous BF16 intermediates.
        S = x.shape[0]
        if S <= chunk_tokens:
            shared = self.shared_down_proj(swiglu7_fused(self.shared_gate_up_proj(x)))
            routed.add_(shared)
            del shared
            specific = swiglu7_fused(self.modality_gate_up_proj(x, ctx.sizes))
            routed.add_(self.modality_down_proj(specific, ctx.sizes))
            del specific, x
            return routed

        w_sgu = self.shared_gate_up_proj.weight
        w_sdn = self.shared_down_proj.weight
        for start in range(0, S, chunk_tokens):
            end = min(start + chunk_tokens, S)
            gu = F.linear(x[start:end], w_sgu)
            hid = swiglu7_fused(gu)
            del gu
            routed[start:end].add_(F.linear(hid, w_sdn))
            del hid

        w_mgu = self.modality_gate_up_proj.weight.view(
            self.modality_gate_up_proj.num_modality,
            self.modality_gate_up_proj.out_features,
            self.modality_gate_up_proj.in_features,
        )
        w_mdn = self.modality_down_proj.weight.view(
            self.modality_down_proj.num_modality,
            self.modality_down_proj.out_features,
            self.modality_down_proj.in_features,
        )
        offset = 0
        for m, sz in enumerate(ctx.sizes):
            if sz == 0:
                continue
            for start in range(0, sz, chunk_tokens):
                end = min(start + chunk_tokens, sz)
                gu = F.linear(x[offset + start : offset + end], w_mgu[m])
                hid = swiglu7_fused(gu)
                del gu
                routed[offset + start : offset + end].add_(F.linear(hid, w_mdn[m]))
                del hid
            offset += sz
        del x
        return routed


class HyperConnection(nn.Module):
    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(
        self, s: torch.Tensor, ctx: ForwardContext, chunk_tokens: int = 4096
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Chunk RMSNorm(fp32) + proj([T, 4*C] -> [T, 24]) to avoid a multi-GiB fp32 [T, 24576] buffer at 720p!
        T = s.shape[0]
        s_flat = s.flatten(1)
        out_dim = self.proj.out_features
        h_logits = torch.empty((T, out_dim), dtype=torch.float32, device=s.device)
        if self.proj.num_modality == 1:
            w = self.proj.weight
            for start in range(0, T, chunk_tokens):
                end = min(start + chunk_tokens, T)
                xc = rms_norm_fused(s_flat[start:end], None, [], 1e-6, torch.float32)
                h_logits[start:end] = F.linear(xc, w)
        else:
            w = self.proj.weight.view(self.proj.num_modality, out_dim, self.proj.in_features)
            offset = 0
            for m, sz in enumerate(ctx.sizes):
                if sz == 0:
                    continue
                for start in range(0, sz, chunk_tokens):
                    end = min(start + chunk_tokens, sz)
                    xc = rms_norm_fused(s_flat[offset + start : offset + end], None, [], 1e-6, torch.float32)
                    h_logits[offset + start : offset + end] = F.linear(xc, w[m])
                offset += sz

        if self.n == 4:
            return mhc_pre_fused(s, h_logits, self.bias, self.SINKHORN_ITERS, self.EPS)
        # Fallback for non-4 stream counts in synthetic small tests
        n = self.n
        h = h_logits + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    @staticmethod
    def post(
        s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, in_place: bool = True
    ) -> torch.Tensor:
        if s.shape[1] == 4:
            return mhc_post_fused(s, out, h_post, h_res, in_place=in_place)
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    def __init__(self, config: Magi2ModelConfig, layer_idx: int, allocate_bf16_experts: bool = True) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx in config.moe_config.moe_layers
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if self.is_moe:
            self.mlp: nn.Module = MoELayer(config, layer_idx=layer_idx, allocate_bf16_experts=allocate_bf16_experts)
        else:
            self.mlp = DenseMLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        streamer: Optional[AsyncHeadStreamer] = None,
        scratch: Optional[MoEScratchpad] = None,
        schedule: Optional[List[Tuple[int, int]]] = None,
        schedule_cursor: Optional[List[int]] = None,
        nvme_lookahead: int = 4,
        profile: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)

        # While Attention runs on a MoE layer, keep NVMe prefetch ring full AND kick off H2D of head 0!
        if self.is_moe and streamer is not None:
            if schedule is not None and schedule_cursor is not None:
                base_idx = schedule_cursor[0]
                sched_len = len(schedule)
                for la in range(nvme_lookahead):
                    if base_idx + la < sched_len:
                        streamer.prefetch_nvme(*schedule[base_idx + la])
            streamer.start_h2d(self.layer_idx, 0)

        t0 = time.perf_counter() if profile is not None else 0.0
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        attn_out = self.attention(inp, rope, ctx, layer_idx=self.layer_idx, in_place_norm=True)
        del inp
        s = HyperConnection.post(s, attn_out, h_post, h_res)
        del attn_out
        if profile is not None:
            torch.cuda.synchronize()
            profile["attn_s"] = profile.get("attn_s", 0.0) + (time.perf_counter() - t0)

        t1 = time.perf_counter() if profile is not None else 0.0
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        if self.is_moe:
            mlp_out = self.mlp(
                inp,
                ctx,
                streamer=streamer,
                scratch=scratch,
                schedule=schedule,
                schedule_cursor=schedule_cursor,
                nvme_lookahead=nvme_lookahead,
                in_place_norm=True,
            )
        else:
            mlp_out = self.mlp(inp, ctx, in_place_norm=True)
        del inp
        s = HyperConnection.post(s, mlp_out, h_post, h_res)
        del mlp_out
        if profile is not None:
            torch.cuda.synchronize()
            key = "moe_s" if self.is_moe else "dense_mlp_s"
            profile[key] = profile.get(key, 0.0) + (time.perf_counter() - t1)

        return s.reshape(x.shape[0], -1)


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.multimodal = multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw = coords[:, first : first + 3]
        sizes = coords[:, first + 3 : first + 6]
        refs = coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor, chunk_tokens: int = 8192) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        text_rows = (modality == TEXT).nonzero().flatten()
        if text_rows.numel():
            for start in range(0, text_rows.numel(), chunk_tokens):
                end = min(start + chunk_tokens, text_rows.numel())
                out[text_rows[start:end]] = self.text_embedder(text[start:end].float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            n_rows = rows.numel()
            if n_rows == 0:
                continue
            for start in range(0, n_rows, chunk_tokens):
                end = min(start + chunk_tokens, n_rows)
                r_chunk = rows[start:end]
                out[r_chunk] = linear(x[r_chunk, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor, chunk_tokens: int = 4096) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            n_rows = rows.numel()
            if n_rows == 0:
                continue
            w = linear.weight.float()
            # Chunk FP32 RMSNorm over width=24576 to avoid multi-GiB transient OOM on 720p/10s-30s!
            for start in range(0, n_rows, chunk_tokens):
                end = min(start + chunk_tokens, n_rows)
                r_chunk = rows[start:end]
                y = F.linear(rms_norm_fused(x[r_chunk], None, [], 1e-6, torch.float32), w)
                out[r_chunk, : linear.out_features] = y
        return out


class _Block(nn.Module):
    def __init__(self, config: Magi2ModelConfig, allocate_bf16_experts: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerLayer(config, i, allocate_bf16_experts=allocate_bf16_experts) for i in range(config.num_layers)]
        )


class Magi2Transformer(nn.Module):
    """Single-GPU MAGI-2 Diffusion Transformer.

    Supports:
      - In-memory BF16 mode (`allocate_bf16_experts=True`, for parity tests / small models)
      - Full 482B streaming NVFP4 mode (`allocate_bf16_experts=False`, `offload_non_experts=True`),
        where non-expert weights stay in pinned host RAM (copied layer-by-layer onto GPU) and
        routed MoE expert heads stream via `AsyncHeadStreamer` across 1 or 2 NVMe drives.
    """

    def __init__(
        self,
        config: Magi2ModelConfig,
        *,
        allocate_bf16_experts: bool = True,
        offload_non_experts: bool = False,
        device: torch.device | str = "cuda",
        e_batch: int = 32,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        self.offload_non_experts = offload_non_experts
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config, allocate_bf16_experts=allocate_bf16_experts)
        self._scratch: Optional[MoEScratchpad] = None
        self._pinned_host: Dict[int, Dict[str, torch.Tensor]] = {}
        self._active_gpu_layer: Optional[int] = None
        if not allocate_bf16_experts:
            moe = config.moe_config
            mid = moe.split_merge_intermediate_size or config.hidden_size
            self._scratch = MoEScratchpad(
                e_batch=e_batch,
                d_head=mid // moe.num_heads,
                d_expert=moe.expert_intermediate_size,
                device=self.device,
            )

    def pin_non_experts(self) -> None:
        """Pin all layer non-expert weights in host RAM for zero-D2H 26.8 GB/s H2D streaming."""
        self._pinned_host.clear()
        for idx, layer in enumerate(self.block.layers):
            layer_host: Dict[str, torch.Tensor] = {}
            for name, t in [*layer.named_parameters(), *layer.named_buffers()]:
                if t is None:
                    continue
                pinned = t.detach().cpu().contiguous().pin_memory()
                t.data = pinned
                layer_host[name] = pinned
            self._pinned_host[idx] = layer_host

    def _load_layer_to_gpu(self, layer_idx: int) -> None:
        layer = self.block.layers[layer_idx]
        host_map = self._pinned_host.get(layer_idx)
        if host_map is not None:
            for name, t in [*layer.named_parameters(), *layer.named_buffers()]:
                if name in host_map:
                    t.data = host_map[name].to(self.device, non_blocking=True)
        else:
            layer.to(self.device, non_blocking=True)

    def _release_layer_from_gpu(self, layer_idx: int) -> None:
        """Release GPU copies immediately by pointing params back to pinned host memory (zero D2H)."""
        layer = self.block.layers[layer_idx]
        host_map = self._pinned_host.get(layer_idx)
        if host_map is not None:
            for name, t in [*layer.named_parameters(), *layer.named_buffers()]:
                if name in host_map:
                    t.data = host_map[name]
        else:
            layer.to("cpu")

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        *,
        streamer: Optional[AsyncHeadStreamer] = None,
        nvme_lookahead: int = 4,
        profile: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        if self.offload_non_experts:
            self.pre_adapter.to(self.device)
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)
        if self.offload_non_experts:
            self.pre_adapter.to("cpu")

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.perm]

        schedule: Optional[List[Tuple[int, int]]] = None
        schedule_cursor: Optional[List[int]] = None
        if streamer is not None:
            moe_layers = [l.layer_idx for l in self.block.layers if l.is_moe]
            num_heads = self.config.moe_config.num_heads
            schedule = [(L, h) for L in moe_layers for h in range(num_heads)]
            schedule_cursor = [0]
            # Prime NVMe prefetch ring immediately so Dense Layers 0 & 1 overlap with first NVMe reads!
            for idx in range(min(nvme_lookahead, len(schedule))):
                streamer.prefetch_nvme(*schedule[idx])

        for layer in self.block.layers:
            if self.offload_non_experts:
                t_off = time.perf_counter() if profile is not None else 0.0
                self._load_layer_to_gpu(layer.layer_idx)
                if profile is not None:
                    torch.cuda.synchronize()
                    profile["non_expert_h2d_s"] = profile.get("non_expert_h2d_s", 0.0) + (time.perf_counter() - t_off)

            hidden = layer(
                hidden,
                rope,
                ctx,
                streamer=streamer,
                scratch=self._scratch,
                schedule=schedule,
                schedule_cursor=schedule_cursor,
                nvme_lookahead=nvme_lookahead,
                profile=profile,
            )

            if self.offload_non_experts:
                self._release_layer_from_gpu(layer.layer_idx)

        hidden = hidden[ctx.inv_perm]
        if self.offload_non_experts:
            self.post_adapter.to(self.device)
        out = self.post_adapter(hidden, modality)
        if self.offload_non_experts:
            self.post_adapter.to("cpu")
        return out

    def reset_buffers(self) -> None:
        self.pre_adapter.rope.reset_buffers()
