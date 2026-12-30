#!/usr/bin/env python3
"""Fine-grained per-operator GPU latency profiler for 1 real-sized MAGI-2 MoE layer (S=30,944)."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from magi2_local.kernels.moe_grouped import MoEScratchpad, _run_grouped_chunk
from magi2_local.kernels.nvfp4 import unpack_nvfp4_linear
from magi2_local.kernels.ops import (
    attention_with_sinks,
    mhc_post_fused,
    mhc_pre_fused,
    rms_norm_fused,
    swiglu7_fused,
)
from magi2_local.model.config import Magi2ModelConfig
from magi2_local.model.magi2 import ForwardContext, TransformerLayer, apply_rope


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = fn()
    torch.cuda.synchronize()
    return res, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def main():
    torch.manual_seed(42)
    cfg = Magi2ModelConfig()
    device = torch.device("cuda")
    S, V, A, L = 30944, 30464, 224, 256

    layer = TransformerLayer(cfg, layer_idx=2, allocate_bf16_experts=False).to(device).eval()
    for p in layer.parameters():
        if p.dtype in (torch.bfloat16, torch.float32):
            p.data.normal_(0.0, 0.01)

    modality = torch.cat([torch.zeros(V, dtype=torch.long), torch.ones(A, dtype=torch.long), torch.full((L,), 2, dtype=torch.long)]).to(device)
    ctx = ForwardContext(modality, valid=S)
    rope = torch.randn(S, cfg.head_dim, dtype=torch.float32, device=device).sin()
    x = torch.randn(S, 4 * cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1

    # One real-sized NVFP4 head (432 MiB)
    gu_q = torch.full((256, 4096, 256), 0x19, dtype=torch.uint8, device=device)
    gu_s = torch.ones((256, 4096, 32), dtype=torch.float8_e4m3fn, device=device)
    dn_q = torch.full((256, 512, 1024), 0x19, dtype=torch.uint8, device=device)
    dn_s = torch.ones((256, 512, 128), dtype=torch.float8_e4m3fn, device=device)
    scratch = MoEScratchpad(e_batch=32, d_head=512, d_expert=2048, device=device)

    # Warmup
    s = x.view(S, 4, cfg.hidden_size)
    h_post, h_res, inp = layer.mhc_attn.pre(s, ctx)
    _ = layer.attention(inp, rope, ctx)
    _ = layer.mhc_attn.post(s, inp, h_post, h_res)

    print(f"=== Per-Op GPU Profile for 1 MoE Layer at 540p 5s@12.5fps (S={S}) ===")
    # 1. Attention block breakdown
    (h_post, h_res, inp), t_mhc_pre1 = timed(lambda: layer.mhc_attn.pre(s, ctx))
    attn = layer.attention
    x_norm, t_aprenorm = timed(lambda: attn.pre_norm(inp, ctx.sizes))
    g, t_ling = timed(lambda: attn.linear_g(x_norm.float(), ctx.sizes))
    qkv, t_qkv = timed(lambda: attn.linear_qkv(x_norm, ctx.sizes))
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=1)

    def do_qknorm_rope():
        q_ = apply_rope(attn.q_norm(q.reshape(S, 64, 128), ctx.sizes)[ctx.inv_perm], rope)
        k_ = apply_rope(attn.k_norm(k.reshape(S, 8, 128), ctx.sizes)[ctx.inv_perm], rope)
        v_ = v.reshape(S, 8, 128)[ctx.inv_perm]
        return q_, k_, v_

    (qr, kr, vr), t_qknorm_rope = timed(do_qknorm_rope)

    # Split cuDNN SDPA vs sink+transpose
    def do_sdpa_only():
        qv = qr.transpose(0, 1).unsqueeze(0).contiguous()
        kv = kr.transpose(0, 1).unsqueeze(0).contiguous()
        vv = vr.transpose(0, 1).unsqueeze(0).contiguous()
        return torch.ops.aten._scaled_dot_product_cudnn_attention(qv, kv, vv, None, True, 0.0, False, scale=128**-0.5)

    (out_bhsd, lse, *_), t_sdpa = timed(do_sdpa_only)

    def do_sink_gate():
        w = torch.sigmoid(lse.float() - attn.sinks.float().view(1, 64, 1, 1))
        o = (out_bhsd.float() * w).to(qr.dtype)[0].transpose(0, 1).contiguous()
        gate = torch.sigmoid(g).view(S, 64)
        return (o[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()

    o_gated, t_sink_gate = timed(do_sink_gate)
    attn_out, t_oproj = timed(lambda: attn.linear_proj(o_gated, ctx.sizes))
    s, t_mhc_post1 = timed(lambda: layer.mhc_attn.post(s, attn_out, h_post, h_res))

    t_attn_total = t_mhc_pre1 + t_aprenorm + t_ling + t_qkv + t_qknorm_rope + t_sdpa + t_sink_gate + t_oproj + t_mhc_post1
    print(f"\n[ATTENTION BLOCK] Total = {t_attn_total:.1f} ms (x40 layers = {t_attn_total*40/1000:.2f} s/step)")
    print(f"  mhc_attn.pre      : {t_mhc_pre1:6.2f} ms")
    print(f"  attn.pre_norm     : {t_aprenorm:6.2f} ms")
    print(f"  linear_g (fp32)   : {t_ling:6.2f} ms")
    print(f"  linear_qkv        : {t_qkv:6.2f} ms")
    print(f"  qk_norm+perm+RoPE : {t_qknorm_rope:6.2f} ms  <-- FUSION TARGET!")
    print(f"  cuDNN 9 SDPA+xpose: {t_sdpa:6.2f} ms")
    print(f"  sink+perm+gate    : {t_sink_gate:6.2f} ms  <-- FUSION TARGET!")
    print(f"  linear_proj       : {t_oproj:6.2f} ms")
    print(f"  mhc_attn.post     : {t_mhc_post1:6.2f} ms")

    del qkv, qr, kr, vr, out_bhsd, lse, o_gated, attn_out

    # 2. MoE block breakdown
    mlp = layer.mlp
    (h_post, h_res, inp), t_mhc_pre2 = timed(lambda: layer.mhc_mlp.pre(s, ctx))
    xm, t_mprenorm = timed(lambda: mlp.pre_norm(inp, ctx.sizes))
    spl, t_split = timed(lambda: mlp.split_linear(xm))
    heads = spl.view(S, 16, 512)
    (probs, ids), t_route = timed(lambda: mlp.moe_mlp.route(heads))

    # Detailed 1-head MoE breakdown (then multiply by 16!)
    xh = heads[:, 0].contiguous()
    ph, ih = probs[0], ids[0]

    # Warmup 1 head
    flat_ids = ih.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    tokens = order // 8
    weights = ph.reshape(-1).index_select(0, order).float()
    counts = torch.bincount(flat_ids, minlength=256)
    counts_cpu = counts.cpu().tolist()

    # Now time each step of 1 head
    def do_sort():
        fi = ih.reshape(-1)
        od = torch.argsort(fi, stable=True)
        tk = od // 8
        wt = ph.reshape(-1).index_select(0, od).float()
        ct = torch.bincount(fi, minlength=256)
        return od, tk, wt, ct, ct.cpu().tolist()

    (order, tokens, weights, counts, counts_cpu), t_sort = timed(do_sort)

    t_gather = t_unpack = t_gmm1 = t_swiglu = t_gmm2 = t_scatter = 0.0
    out_h = torch.zeros((S, 512), dtype=torch.float32, device=device)
    tok_start = 0
    for e0 in range(0, 256, 32):
        e1 = e0 + 32
        m_chunk = sum(counts_cpu[e0:e1])
        if m_chunk == 0:
            continue
        tok_end = tok_start + m_chunk
        ctok = tokens[tok_start:tok_end]
        cw = weights[tok_start:tok_end]

        xc, dt = timed(lambda: xh.index_select(0, ctok))
        t_gather += dt

        _, dt = timed(lambda: (unpack_nvfp4_linear(gu_q[e0:e1], gu_s[e0:e1], scratch.w_gu), unpack_nvfp4_linear(dn_q[e0:e1], dn_s[e0:e1], scratch.w_dn)))
        t_unpack += dt

        offs = counts[e0:e1].cumsum(0, dtype=torch.int32)
        gu_out, dt = timed(lambda: torch._grouped_mm(xc, scratch.w_gu.transpose(1, 2), offs=offs))
        t_gmm1 += dt

        hid, dt = timed(lambda: swiglu7_fused(gu_out))
        t_swiglu += dt
        del gu_out

        yc, dt = timed(lambda: torch._grouped_mm(hid, scratch.w_dn.transpose(1, 2), offs=offs))
        t_gmm2 += dt
        del hid

        _, dt = timed(lambda: out_h.index_add_(0, ctok, yc.float() * cw.unsqueeze(1)))
        t_scatter += dt
        tok_start = tok_end

    t_head_tot = t_sort + t_gather + t_unpack + t_gmm1 + t_swiglu + t_gmm2 + t_scatter
    t_16heads = t_head_tot * 16

    routed, t_merge = timed(lambda: mlp.merge_linear(spl))
    shared, t_shared = timed(lambda: mlp.shared_down_proj(swiglu7_fused(mlp.shared_gate_up_proj(xm))))
    spec, t_spec = timed(lambda: mlp.modality_down_proj(swiglu7_fused(mlp.modality_gate_up_proj(xm, ctx.sizes)), ctx.sizes))
    s, t_mhc_post2 = timed(lambda: layer.mhc_mlp.post(s, routed + shared + spec, h_post, h_res))

    t_moe_layer = t_mhc_pre2 + t_mprenorm + t_split + t_route + t_16heads + t_merge + t_shared + t_spec + t_mhc_post2
    print(f"\n[MoE BLOCK] Total = {t_moe_layer:.1f} ms (x36 layers = {t_moe_layer*36/1000:.2f} s/step)")
    print(f"  mhc_mlp.pre       : {t_mhc_pre2:6.2f} ms")
    print(f"  mlp.pre_norm      : {t_mprenorm:6.2f} ms")
    print(f"  split_linear      : {t_split:6.2f} ms")
    print(f"  router (16 heads) : {t_route:6.2f} ms")
    print(f"  16x MoE heads     : {t_16heads:6.2f} ms  ({t_head_tot:.2f} ms/head):")
    print(f"      sort+bincount : {t_sort*16:6.2f} ms ({t_sort:.2f} ms/head)")
    print(f"      gather        : {t_gather*16:6.2f} ms ({t_gather:.2f} ms/head)")
    print(f"      NVFP4 unpack  : {t_unpack*16:6.2f} ms ({t_unpack:.2f} ms/head)")
    print(f"      _grouped_mm 1 : {t_gmm1*16:6.2f} ms ({t_gmm1:.2f} ms/head)")
    print(f"      swiglu7_fused : {t_swiglu*16:6.2f} ms ({t_swiglu:.2f} ms/head)")
    print(f"      _grouped_mm 2 : {t_gmm2*16:6.2f} ms ({t_gmm2:.2f} ms/head)")
    print(f"      scatter add   : {t_scatter*16:6.2f} ms ({t_scatter:.2f} ms/head)")
    print(f"  merge_linear      : {t_merge:6.2f} ms")
    print(f"  shared_expert     : {t_shared:6.2f} ms")
    print(f"  modality_expert   : {t_spec:6.2f} ms")
    print(f"  mhc_mlp.post      : {t_mhc_post2:6.2f} ms")
    print(f"\n[ESTIMATED 40-LAYER PURE GPU COMPUTE]: {(t_attn_total*40 + t_moe_layer*36)/1000:.2f} s/step")


if __name__ == "__main__":
    main()
