#!/usr/bin/env python3
"""Parity test suite verifying our RTX 4090 kernels, io_engine, and Magi2Transformer
against exact PyTorch / upstream SandAI-org/MAGI-2 reference math.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from magi2_local.io_engine.shard_format import HeadLocation, NVMeStoreManifest
from magi2_local.io_engine.streamer import AsyncHeadStreamer, NVMeIOEngine
from magi2_local.kernels.moe_grouped import MoEScratchpad, run_moe_head_bf16, run_moe_head_nvfp4
from magi2_local.kernels.nvfp4 import quantize_bf16_to_nvfp4, unpack_nvfp4_linear, unswizzle_cute_scales
from magi2_local.kernels.ops import (
    attention_with_sinks,
    mhc_post_fused,
    mhc_pre_fused,
    rms_norm_fused,
    swiglu7_fused,
)
from magi2_local.model.config import MHCConfig, Magi2ModelConfig, MoEConfig
from magi2_local.model.magi2 import Magi2Transformer


def _check_close(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float = 0.9999, max_rel_l2: float = 0.01):
    diff = (got.float() - ref.float()).abs()
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    rel_l2 = (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.float()).clamp_min(1e-12)).item()
    print(f"  [PASS? {name:34s}] cos={cos:.7f} rel_l2={rel_l2:.6f} max_abs={diff.max().item():.6f}")
    assert cos >= min_cos, f"{name}: cosine {cos} < {min_cos}"
    assert rel_l2 <= max_rel_l2, f"{name}: rel_l2 {rel_l2} > {max_rel_l2}"


def test_nvfp4_unpack_and_quant():
    print("1. NVFP4 unpack (bit-exact) & quantize round-trip")
    torch.manual_seed(0)
    w = torch.randn(4, 256, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    w_q, w_s = quantize_bf16_to_nvfp4(w, global_gain=1024.0)

    # Exact PyTorch LUT decode
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cuda",
        dtype=torch.float32,
    )
    lo = lut[(w_q & 0xF).to(torch.int64)]
    hi = lut[((w_q >> 4) & 0xF).to(torch.int64)]
    ref_deq = (torch.stack([lo, hi], dim=-1).reshape_as(w) * (w_s.float().repeat_interleave(16, dim=-1) / 1024.0)).to(
        torch.bfloat16
    )

    got_deq = unpack_nvfp4_linear(w_q, w_s, inv_global_gain=1.0 / 1024.0)
    max_diff = (got_deq.float() - ref_deq.float()).abs().max().item()
    print(f"  [BIT-EXACT nvfp4 unpack] max_diff={max_diff}")
    assert max_diff == 0.0, f"NVFP4 unpack not bit-exact: {max_diff}"

    # Verify quantization quality matches DAGroup-PKU (~0.996+ cos, ~0.08 rel_l2)
    _check_close("nvfp4 quantize vs orig bf16", got_deq, w, min_cos=0.995, max_rel_l2=0.10)

    # Verify CuTe 32x4x4 unswizzle round-trip
    E, N, K = 2, 256, 512
    lin = torch.randint(0, 127, (E, N, K // 16), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    swizzled = (
        lin.reshape(E, N // 128, 4, 32, (K // 16) // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(E, N * (K // 16))
        .view(torch.uint8)
        .contiguous()
    )
    unswiz = unswizzle_cute_scales(swizzled, N, K)
    assert torch.equal(unswiz.view(torch.uint8), lin.view(torch.uint8)), "CuTe unswizzle mismatch!"
    print("  [BIT-EXACT CuTe 32x4x4 unswizzle] PASS")


def test_fused_ops():
    print("2. Fused Triton ops (swiglu7, rms_norm, mHC, attention_with_sinks)")
    torch.manual_seed(1)

    # swiglu7
    gu = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda") * 3.0
    g, u = gu.chunk(2, dim=-1)
    ref_sw = (g.float().clamp(max=7.0) * torch.sigmoid(1.702 * g.float().clamp(max=7.0)) * (u.float().clamp(-7.0, 7.0) + 1.0)).to(
        torch.bfloat16
    )
    got_sw = swiglu7_fused(gu)
    _check_close("swiglu7_fused", got_sw, ref_sw, min_cos=0.999999, max_rel_l2=0.002)

    # rms_norm 3-modality 2D and 3D
    sizes = [300, 120, 80]
    x2 = torch.randn(sum(sizes), 6144, dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn(3 * 6144, dtype=torch.float32, device="cuda")
    # Upstream reference
    t = x2.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)
    w_rep = w2.view(3, 6144).repeat_interleave(torch.tensor(sizes, device="cuda"), dim=0)
    ref_rn2 = (t * w_rep).to(torch.bfloat16)
    got_rn2 = rms_norm_fused(x2, w2, sizes, 1e-6, torch.bfloat16)
    _check_close("rms_norm_fused 3-mod 2D", got_rn2, ref_rn2, min_cos=0.999999, max_rel_l2=0.002)

    x3 = torch.randn(sum(sizes), 64, 128, dtype=torch.bfloat16, device="cuda")
    w3 = torch.randn(3 * 128, dtype=torch.float32, device="cuda")
    t3 = x3.float()
    t3 = t3 * torch.rsqrt(t3.pow(2).mean(-1, keepdim=True) + 1e-6)
    w3_rep = w3.view(3, 128).repeat_interleave(torch.tensor(sizes, device="cuda"), dim=0).unsqueeze(1)
    ref_rn3 = (t3 * w3_rep).to(torch.float32)
    got_rn3 = rms_norm_fused(x3, w3, sizes, 1e-6, torch.float32)
    _check_close("rms_norm_fused 3-mod 3D", got_rn3, ref_rn3, min_cos=0.9999999, max_rel_l2=1e-5)

    # mHC pre + post
    T, C = 512, 1024
    s = torch.randn(T, 4, C, dtype=torch.bfloat16, device="cuda")
    h_logits = torch.randn(T, 24, dtype=torch.float32, device="cuda")
    bias = torch.randn(24, dtype=torch.float32, device="cuda")
    # Upstream reference
    h = h_logits + bias
    pre, post, res = h.split([4, 4, 16], dim=-1)
    m = torch.softmax(res.view(T, 4, 4), dim=-1) + 1e-12
    for _ in range(20):
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
    ref_mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(torch.bfloat16).float(), s.float()).to(torch.bfloat16)
    ref_post = (2 * torch.sigmoid(post)).to(torch.bfloat16)
    ref_res = m.to(torch.bfloat16)

    got_post, got_res, got_mixed = mhc_pre_fused(s, h_logits, bias)
    _check_close("mhc_pre mixed", got_mixed, ref_mixed, min_cos=0.999999, max_rel_l2=0.002)
    _check_close("mhc_pre h_res", got_res, ref_res, min_cos=0.999999, max_rel_l2=0.003)

    branch_out = torch.randn(T, C, dtype=torch.bfloat16, device="cuda")
    ref_s2 = (
        torch.einsum("tij,tjc->tic", ref_res.float(), s.float())
        + torch.einsum("tn,tc->tnc", ref_post.float(), branch_out.float())
    ).to(torch.bfloat16)
    got_s2 = mhc_post_fused(s, branch_out, got_post, got_res)
    _check_close("mhc_post output", got_s2, ref_s2, min_cos=0.999999, max_rel_l2=0.002)

    # attention_with_sinks (including padding rows valid < S)
    S, valid, Hq, Hkv, D = 520, 500, 64, 8, 128
    q = torch.randn(S, Hq, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(S, Hkv, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(S, Hkv, D, dtype=torch.bfloat16, device="cuda")
    sinks = torch.randn(Hq, dtype=torch.float32, device="cuda")

    got_attn = attention_with_sinks(q, k, v, sinks, valid)
    # Exact FP32 sink attention reference
    qv = q[:valid].transpose(0, 1).float()
    kv = k[:valid].transpose(0, 1).repeat_interleave(Hq // Hkv, dim=0).float()
    vv = v[:valid].transpose(0, 1).repeat_interleave(Hq // Hkv, dim=0).float()
    scores = torch.matmul(qv, kv.transpose(-2, -1)) / math.sqrt(D)
    scores_sink = torch.cat([scores, sinks.view(Hq, 1, 1).expand(Hq, valid, 1)], dim=-1)
    probs = torch.softmax(scores_sink, dim=-1)[..., :-1]
    ref_valid = torch.matmul(probs, vv).transpose(0, 1).to(torch.bfloat16)
    ref_attn = torch.cat([ref_valid, torch.zeros(S - valid, Hq, D, dtype=torch.bfloat16, device="cuda")])
    _check_close("attention_with_sinks (cuDNN LSE)", got_attn, ref_attn, min_cos=0.99999, max_rel_l2=0.005)
    assert torch.all(got_attn[valid:] == 0), "Padding rows must be zero!"


def test_grouped_moe_parity():
    print("3. Grouped MoE (BF16 & NVFP4) vs upstream Python expert loop")
    torch.manual_seed(2)
    S, E, top_k, d_head, d_exp = 512, 64, 4, 128, 256
    x_h = torch.randn(S, d_head, dtype=torch.bfloat16, device="cuda")
    # Force some experts to have 0 tokens to test empty-group compaction!
    ids_h = torch.randint(0, E - 10, (S, top_k), device="cuda")
    probs_h = F.softmax(torch.randn(S, top_k, device="cuda"), dim=-1) * 5.16
    w_gu = torch.randn(E, 2 * d_exp, d_head, dtype=torch.bfloat16, device="cuda") * 0.05
    w_dn = torch.randn(E, d_head, d_exp, dtype=torch.bfloat16, device="cuda") * 0.05

    # Upstream reference loop (exact copy of SandAI-org/MAGI-2 inference/model/magi2.py)
    flat = ids_h.flatten()
    order = torch.argsort(flat, stable=True)
    tokens = order // top_k
    weights = probs_h.flatten()[order]
    inputs = x_h.index_select(0, tokens)
    outputs = torch.empty_like(inputs)
    start = 0
    for e, n in enumerate(torch.bincount(flat, minlength=E).tolist()):
        if n:
            rows = inputs[start : start + n]
            wg = w_gu[e, :d_exp].t()
            wu = w_gu[e, d_exp:].t()
            wd = w_dn[e].t()
            g = (rows @ wg).float().clamp(max=7.0)
            u = (rows @ wu).float().clamp(-7.0, 7.0)
            hid = (g * torch.sigmoid(1.702 * g) * (u + 1.0)).to(torch.bfloat16)
            outputs[start : start + n] = hid @ wd
            start += n
    ref_out = torch.zeros(S, d_head, dtype=torch.float32, device="cuda")
    ref_out.index_add_(0, tokens, outputs.float() * weights[:, None])
    ref_out = ref_out.to(torch.bfloat16)

    got_bf16 = run_moe_head_bf16(x_h, probs_h, ids_h, w_gu, w_dn, e_batch=16)
    _check_close("grouped MoE BF16 vs upstream loop", got_bf16, ref_out, min_cos=0.99995, max_rel_l2=0.01)

    # Quantize w_gu, w_dn to NVFP4 and verify NVFP4 grouped path matches BF16-of-dequantized!
    gu_q, gu_s = quantize_bf16_to_nvfp4(w_gu, global_gain=1024.0)
    dn_q, dn_s = quantize_bf16_to_nvfp4(w_dn, global_gain=1024.0)
    w_gu_deq = unpack_nvfp4_linear(gu_q, gu_s)
    w_dn_deq = unpack_nvfp4_linear(dn_q, dn_s)
    ref_deq = run_moe_head_bf16(x_h, probs_h, ids_h, w_gu_deq, w_dn_deq, e_batch=16)

    scratch = MoEScratchpad(e_batch=16, d_head=d_head, d_expert=d_exp, device="cuda")
    got_nvfp4 = run_moe_head_nvfp4(x_h, probs_h, ids_h, gu_q, gu_s, dn_q, dn_s, scratch)
    _check_close("grouped MoE NVFP4 vs deq BF16", got_nvfp4, ref_deq, min_cos=0.999999, max_rel_l2=0.002)
    assert torch.equal(got_nvfp4, ref_deq), "NVFP4 unpack+gmm should match BF16-of-deq bit-for-bit!"
    print("  [BIT-EXACT NVFP4 grouped == BF16(dequant) grouped] PASS")


def test_io_engine_and_full_model_streaming():
    print("4. End-to-end C O_DIRECT NVMeIOEngine + AsyncHeadStreamer + 4-layer Magi2Transformer")
    torch.manual_seed(3)

    # Small valid MAGI-2 model: 4 layers (0 dense, 1-2 MoE, 3 dense), 4 MoE heads, 32 experts/head, d_head=64, d_exp=128
    # Note: head_bytes must be a multiple of 4096!
    # E=32, 2*d_exp=256, d_head/2=32 -> gu_q = 262,144 B (256 KiB)
    # gu_s = 32*256*4 = 32,768 B (32 KiB)
    # dn_q = 32*64*64 = 131,072 B (128 KiB)
    # dn_s = 32*64*8  = 16,384 B (16 KiB)
    # Total per head = 442,368 B (432 KiB — exact 1/1024th scale of real 432 MiB!)
    cfg = Magi2ModelConfig(
        num_layers=4,
        hidden_size=256,
        head_dim=64,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=128,
        intermediate_size=512,
        mm_layers=[0, 3],
        use_multimodal_rope=True,
        mhc_config=MHCConfig(num_stream=4),
        moe_config=MoEConfig(
            num_experts=32,
            top_k=4,
            route_scale=5.16,
            num_heads=4,
            moe_layers=[1, 2],
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_specific_expert_intermediate_size=128,
            split_merge_intermediate_size=256,
        ),
    )

    # Build in-memory BF16 reference model
    ref_model = Magi2Transformer(cfg, allocate_bf16_experts=True, offload_non_experts=False, device="cuda").cuda().eval()
    for p in ref_model.parameters():
        if p.dtype in (torch.bfloat16, torch.float32):
            p.data.normal_(0.0, 0.02)

    # Build streaming model sharing identical non-expert weights, with NVFP4 experts written to O_DIRECT temp files!
    stream_model = Magi2Transformer(cfg, allocate_bf16_experts=False, offload_non_experts=True, device="cuda", e_batch=16).eval()
    ref_sd = ref_model.state_dict()
    stream_sd = stream_model.state_dict()
    for k, v in stream_sd.items():
        v.copy_(ref_sd[k])
    stream_model.pin_non_experts()

    # Quantize ref_model's experts to NVFP4, replace ref_model's experts with their exact dequantized BF16
    # so we test 100% streaming + offloading parity without quantization noise!
    head_bytes = 432 * 1024  # 442,368 B (multiple of 4096)
    with tempfile.TemporaryDirectory(dir=".") as tmpdir:
        d0 = Path(tmpdir) / "drv0"
        d1 = Path(tmpdir) / "drv1"
        d0.mkdir()
        d1.mkdir()
        locs = {}
        for L in [1, 2]:
            moe = ref_model.block.layers[L].mlp.moe_mlp
            w_gu_all = moe.W_gate_up.data
            w_dn_all = moe.W_down.data
            bufs_per_drive = {0: bytearray(), 1: bytearray()}
            for h in range(4):
                e0, e1 = h * 32, (h + 1) * 32
                gu_q, gu_s = quantize_bf16_to_nvfp4(w_gu_all[e0:e1])
                dn_q, dn_s = quantize_bf16_to_nvfp4(w_dn_all[e0:e1])
                # Put exact dequantized values back in ref_model so streaming parity is exact!
                w_gu_all[e0:e1].copy_(unpack_nvfp4_linear(gu_q, gu_s))
                w_dn_all[e0:e1].copy_(unpack_nvfp4_linear(dn_q, dn_s))

                d = h % 2
                off = len(bufs_per_drive[d])
                bufs_per_drive[d] += gu_q.cpu().numpy().tobytes()
                bufs_per_drive[d] += gu_s.view(torch.uint8).cpu().numpy().tobytes()
                bufs_per_drive[d] += dn_q.cpu().numpy().tobytes()
                bufs_per_drive[d] += dn_s.view(torch.uint8).cpu().numpy().tobytes()
                fpath = str((d0 if d == 0 else d1) / f"layer_{L:02d}_d{d}.m2nvme")
                locs[(L, h)] = HeadLocation(drive_idx=d, file_path=fpath, file_offset=off, nbytes=head_bytes)

            for d, data in bufs_per_drive.items():
                assert len(data) == 2 * head_bytes
                fpath = (d0 if d == 0 else d1) / f"layer_{L:02d}_d{d}.m2nvme"
                fpath.write_bytes(data)

        # Monkey-patch tiny slice function for this 1/1024th scale test
        import magi2_local.io_engine.streamer as st_mod

        orig_slice = st_mod.slice_head_nvfp4

        def tiny_slice(flat_u8: torch.Tensor):
            o0 = 0
            o1 = o0 + 262144
            o2 = o1 + 32768
            o3 = o2 + 131072
            o4 = o3 + 16384
            return (
                flat_u8[o0:o1].view(32, 256, 32),
                flat_u8[o1:o2].view(torch.float8_e4m3fn).view(32, 256, 4),
                flat_u8[o2:o3].view(32, 64, 64),
                flat_u8[o3:o4].view(torch.float8_e4m3fn).view(32, 64, 8),
            )

        st_mod.slice_head_nvfp4 = tiny_slice
        try:
            manifest = NVMeStoreManifest(drive_dirs=[str(d0), str(d1)], head_bytes=head_bytes, global_gain=1024.0, locations=locs)
            streamer = AsyncHeadStreamer(
                manifest,
                device="cuda",
                pinned_ring_slots=4,
                vram_ring_slots=2,
                vram_cache_layers={1},  # Test VRAM cache on Layer 1 + pure NVMe on Layer 2!
                ram_cache_layers={2},   # Test RAM cache on Layer 2!
            )

            S, valid = 256, 240
            modality = torch.cat([torch.zeros(160, dtype=torch.long), torch.ones(40, dtype=torch.long), torch.full((56,), 2, dtype=torch.long)]).cuda()
            x = torch.randn(S, 64, dtype=torch.float32, device="cuda")
            text = torch.randn(56, 128, dtype=torch.bfloat16, device="cuda")
            coords = torch.randn(S, 10, dtype=torch.float32, device="cuda").abs() + 1.0
            time_feat = torch.randn(S, 64, dtype=torch.float32, device="cuda")

            ref_out = ref_model(x, text, coords, modality, time_feat, valid)
            # Step 1 (cold NVMe -> fills VRAM cache for Layer 1 & RAM cache for Layer 2)
            out1 = stream_model(x, text, coords, modality, time_feat, valid, streamer=streamer)
            _check_close("4-layer streaming Step 1 (cold NVMe)", out1, ref_out, min_cos=0.999999, max_rel_l2=0.001)
            assert streamer.stats.nvme_reads == 8 and streamer.stats.ram_hits == 0

            # Step 2 (warm: Layer 1 hits VRAM cache, Layer 2 hits RAM cache!)
            streamer.reset_stats()
            out2 = stream_model(x, text, coords, modality, time_feat, valid, streamer=streamer)
            _check_close("4-layer streaming Step 2 (VRAM+RAM)", out2, ref_out, min_cos=0.999999, max_rel_l2=0.001)
            assert streamer.stats.vram_hits == 4 and streamer.stats.ram_hits == 4 and streamer.stats.nvme_reads == 0
            assert torch.equal(out1, out2), "Step 1 and Step 2 outputs must match identically!"
            print(f"  [PASS] Step 1->2 VRAM+RAM streaming identical! io_uring={streamer.io.using_uring}, vram_hits={streamer.stats.vram_hits}, ram_hits={streamer.stats.ram_hits}")
            streamer.close()
        finally:
            st_mod.slice_head_nvfp4 = orig_slice


if __name__ == "__main__":
    test_nvfp4_unpack_and_quant()
    test_fused_ops()
    test_grouped_moe_parity()
    test_io_engine_and_full_model_streaming()
    print("\nALL PARITY TESTS PASSED!")
