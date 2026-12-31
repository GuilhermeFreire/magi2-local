#!/usr/bin/env python3
"""Security & correctness regression tests covering all adversarial audit fixes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from magi2_local.io_engine.shard_format import HeadLocation, NVMeStoreManifest
from magi2_local.io_engine.streamer import NVMeIOEngine
from magi2_local.kernels.moe_grouped import moe_gather_reduce
from magi2_local.kernels.nvfp4 import unswizzle_cute_scales
from magi2_local.kernels.ops import (
    attention_with_sinks_and_gate_bhsd,
    mhc_post_fused,
    mhc_pre_fused,
    qk_norm_rope_to_bhsd,
    rms_norm_fused,
    v_perm_to_bhsd,
)
from magi2_local.kernels.sparse_attn import sparse_attention_with_sinks_and_gate_bhsd
from magi2_local.model.config import MHCConfig, Magi2ModelConfig, MoEConfig
from magi2_local.model.magi2 import MultiHeadMoE, PostAdapter, PreAdapter
from magi2_local.pipeline.references import parse_groups
from magi2_local.pipeline.runner import GenerationRequest, save_video
from magi2_local.pipeline.step_cache import StepCacheConfig, StepVelocityCache
from magi2_local.pipeline.text_encoder import _ShardWeightReader
import tools.repack_nvme as repacker


def _expect_raises(exc_types, fn, label: str) -> None:
    try:
        fn()
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} for: {label}")


def test_manifest_and_io_bounds() -> None:
    print("1. Verify manifest validation, C I/O bounds, and EOF error detection")
    with tempfile.TemporaryDirectory(dir=".") as td:
        base = Path(td)
        valid_file = base / "layer_02_d0.m2nvme"
        valid_file.write_bytes(b"\x00" * 8192)

        # Path traversal rejected
        bad_path = NVMeStoreManifest(
            drive_dirs=[str(base)],
            head_bytes=8192,
            global_gain=1024.0,
            locations={(2, 0): HeadLocation(0, str(base / ".." / "etc" / "passwd"), 0, 8192)},
        )
        _expect_raises(ValueError, lambda: bad_path.validate(strict_paths=True), "manifest path traversal")

        # Mismatched loc.nbytes != head_bytes rejected
        bad_size = NVMeStoreManifest(
            drive_dirs=[str(base)],
            head_bytes=4096,
            global_gain=1024.0,
            locations={(2, 0): HeadLocation(0, str(valid_file), 0, 8192)},
        )
        _expect_raises(ValueError, lambda: bad_size.validate(strict_paths=True), "manifest nbytes mismatch")

        # NVMeIOEngine rejects oversized read & detects EOF on truncated shard
        io = NVMeIOEngine(num_drives=1, qd_per_drive=8, prefer_uring=True)
        buf = torch.empty(4096, dtype=torch.uint8, pin_memory=True)
        _expect_raises(
            ValueError,
            lambda: io.submit_read(0, str(valid_file), 0, buf, nbytes=8192),
            "oversized submit_read",
        )
        _expect_raises(
            ValueError,
            lambda: io.submit_read(0, str(valid_file), 0, buf, nbytes=0),
            "zero-byte submit_read",
        )
        # Reading past EOF must fail with OSError (-EIO), never succeed silently!
        buf16 = torch.empty(16384, dtype=torch.uint8, pin_memory=True)
        tok = io.submit_read(0, str(valid_file), 0, buf16, nbytes=16384)
        _expect_raises(OSError, lambda: io.wait(tok), "truncated shard EOF")
        io.close()
    print("  [Manifest validation + C I/O bounds + EOF rejection] PASS")


def test_triton_noncontiguous_strides_and_tiled_rmsnorm() -> None:
    print("2. Verify non-contiguous strides, 0-row guards, and tiled D=24576 RMSNorm")
    torch.manual_seed(0)
    dev = torch.device("cuda")

    # Non-contiguous probs_h (transposed!)
    S, top_k, D = 64, 8, 128
    y_sorted = torch.randn((S * top_k, D), dtype=torch.bfloat16, device=dev)
    order = torch.randperm(S * top_k, device=dev)
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(S * top_k, device=dev))
    probs_t = torch.rand((top_k, S), dtype=torch.float32, device=dev).t()  # non-contiguous [S, top_k]!
    assert not probs_t.is_contiguous()
    got = moe_gather_reduce(y_sorted, inv_order, probs_t)
    ref = moe_gather_reduce(y_sorted, inv_order, probs_t.contiguous())
    assert torch.equal(got, ref), "moe_gather_reduce failed on non-contiguous probs!"

    # Non-contiguous rope and g_raw
    Hq, Hkv, Dh = 8, 2, 128
    x_q = torch.randn((S, Hq * Dh), dtype=torch.bfloat16, device=dev)
    w_q = torch.randn((Dh,), dtype=torch.float32, device=dev)
    rope_nc = torch.randn((Dh, S), dtype=torch.float32, device=dev).t()
    assert not rope_nc.is_contiguous()
    inv_perm = torch.arange(S, device=dev)
    q1 = qk_norm_rope_to_bhsd(x_q, w_q, rope_nc, inv_perm, [S, 0, 0], Hq, Dh, S)
    q2 = qk_norm_rope_to_bhsd(x_q, w_q, rope_nc.contiguous(), inv_perm, [S, 0, 0], Hq, Dh, S)
    assert torch.equal(q1, q2), "qk_norm_rope_to_bhsd failed on non-contiguous rope!"

    k_b = torch.randn((1, Hkv, S, Dh), dtype=torch.bfloat16, device=dev)
    v_b = torch.randn((1, Hkv, S, Dh), dtype=torch.bfloat16, device=dev)
    sinks = torch.randn((Hq,), dtype=torch.float32, device=dev)
    g_nc = torch.randn((Hq, S), dtype=torch.float32, device=dev).t()
    assert not g_nc.is_contiguous()
    o1 = attention_with_sinks_and_gate_bhsd(q1, k_b, v_b, sinks, g_nc, inv_perm, S)
    o2 = attention_with_sinks_and_gate_bhsd(q1, k_b, v_b, sinks, g_nc.contiguous(), inv_perm, S)
    assert torch.equal(o1, o2), "attention_with_sinks_and_gate_bhsd failed on non-contiguous g_raw!"

    so1 = sparse_attention_with_sinks_and_gate_bhsd(q1, k_b, v_b, sinks, g_nc, inv_perm, S, video_tokens=S, tau=-1000.0)
    so2 = sparse_attention_with_sinks_and_gate_bhsd(q1, k_b, v_b, sinks, g_nc.contiguous(), inv_perm, S, video_tokens=S, tau=-1000.0)
    assert torch.equal(so1, so2), "sparse_attention failed on non-contiguous g_raw!"

    # Tiled D=24576 RMSNorm parity
    x_wide = torch.randn((32, 24576), dtype=torch.bfloat16, device=dev)
    y_tiled = rms_norm_fused(x_wide, None, [], 1e-6, torch.float32)
    xf = x_wide.float()
    y_ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert (y_tiled - y_ref).abs().max().item() < 1e-4

    # 0-row guards
    empty_s = torch.empty((0, 4, 64), dtype=torch.bfloat16, device=dev)
    hp, hr, mx = mhc_pre_fused(empty_s, torch.empty((0, 24), device=dev), torch.zeros(24, device=dev))
    assert mx.shape == (0, 64)
    assert mhc_post_fused(empty_s, mx, hp, hr).shape == (0, 4, 64)
    assert v_perm_to_bhsd(torch.empty((0, 128), dtype=torch.bfloat16, device=dev), torch.empty(0, dtype=torch.long, device=dev), 2, 64, 0).shape == (1, 2, 0, 64)

    # unswizzle shape assertion
    _expect_raises(ValueError, lambda: unswizzle_cute_scales(torch.zeros((1, 64), dtype=torch.uint8), 64, 32), "unswizzle dim check")
    print("  [Non-contiguous strides + tiled D=24576 RMSNorm + 0-row guards] PASS")


def test_chunked_post_adapter_and_route_parity() -> None:
    print("3. Verify chunked PostAdapter and chunked MultiHeadMoE.route match unchunked exactly")
    torch.manual_seed(1)
    dev = torch.device("cuda")
    cfg = Magi2ModelConfig(
        num_layers=2, hidden_size=256, head_dim=64, num_heads_q=4, num_heads_kv=2,
        video_in_channels=48, audio_in_channels=64, text_in_channels=128, intermediate_size=512,
        mm_layers=[0], use_multimodal_rope=True, mhc_config=MHCConfig(num_stream=4),
        moe_config=MoEConfig(num_experts=16, top_k=4, route_scale=5.16, num_heads=4, moe_layers=[1],
                             expert_intermediate_size=128, shared_expert_intermediate_size=128,
                             modality_specific_expert_intermediate_size=128, split_merge_intermediate_size=256),
    )
    pre = PreAdapter(cfg).to(dev).eval()
    x_lat = torch.randn((50, 64), dtype=torch.float32, device=dev)
    txt = torch.randn((10, 128), dtype=torch.bfloat16, device=dev)
    mod = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(10, dtype=torch.long), torch.full((10,), 2, dtype=torch.long)]).to(dev)
    with torch.no_grad():
        p_full_pre = pre(x_lat, txt, mod, chunk_tokens=1000)
        p_chunk_pre = pre(x_lat, txt, mod, chunk_tokens=7)
    assert (p_full_pre.float() - p_chunk_pre.float()).abs().max().item() <= 2e-3, (
        f"PreAdapter chunk mismatch: {(p_full_pre - p_chunk_pre).abs().max()}"
    )

    post = PostAdapter(cfg).to(dev).eval()
    x = torch.randn((50, 4 * 256), dtype=torch.bfloat16, device=dev)
    with torch.no_grad():
        y_full = post(x, mod, chunk_tokens=1000)
        y_chunk = post(x, mod, chunk_tokens=7)
    assert (y_full - y_chunk).abs().max().item() < 1e-5

    moe = MultiHeadMoE(256, cfg.moe_config, layer_idx=1, allocate_bf16_experts=False).to(dev).eval()
    moe.router.weight.data.normal_(0, 0.05)
    heads = torch.randn((50, 4, 64), dtype=torch.bfloat16, device=dev)
    with torch.no_grad():
        p_full, i_full = moe.route(heads, chunk_tokens=1000)
        p_chunk, i_chunk = moe.route(heads, chunk_tokens=11)
    assert torch.equal(i_full, i_chunk) and (p_full - p_chunk).abs().max().item() < 1e-6
    print("  [Chunked PostAdapter & MultiHeadMoE.route parity] PASS")


def test_step_cache_non16_and_security_guards() -> None:
    print("4. Verify StepVelocityCache non-16 cap, path traversal, URL rejection, and CLI validation")
    # Non-16 step cache must never exceed max consecutive skips
    for steps in (8, 9, 10, 12, 20):
        c = StepVelocityCache(StepCacheConfig.from_mode("s8"), steps)
        max_run, run = 0, 0
        for s in range(steps):
            if s in c.skip_set:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        cap = 2 if steps < 12 else 3
        assert max_run <= cap, f"steps={steps} had {max_run} consecutive skips (cap={cap}): {sorted(c.skip_set)}"

    # _ShardWeightReader path traversal rejection
    with tempfile.TemporaryDirectory(dir=".") as td:
        p = Path(td)
        (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "../../etc/passwd"}}))
        _expect_raises(ValueError, lambda: _ShardWeightReader(p), "index.json path traversal")

        # Paired audio_path URL rejection in references.parse_groups
        dummy_vid = p / "v.mp4"
        dummy_vid.write_bytes(b"")
        _expect_raises(
            (ValueError, FileNotFoundError, OSError),
            lambda: parse_groups([{"video_path": str(dummy_vid), "audio_path": "http://127.0.0.1/evil.wav"}]),
            "paired audio URL injection",
        )

        # save_video refuses directory and symlink targets
        frames = np.zeros((1, 16, 16, 3), dtype=np.uint8)
        _expect_raises(IsADirectoryError, lambda: save_video(str(p), frames, 12.5), "save_video directory target")
        sym = p / "link.mp4"
        sym.symlink_to(p / "target.mp4")
        _expect_raises(ValueError, lambda: save_video(str(sym), frames, 12.5), "save_video symlink target")

        # CPU-only mmap O_DIRECT write (no CUDA required)
        out_f = p / "cpu_odirect.m2nvme"
        buf = torch.randint(0, 256, (8192,), dtype=torch.uint8)
        written = repacker.write_odirect_aligned(out_f, [buf])
        assert written == 8192 and out_f.read_bytes() == buf.numpy().tobytes()

    # GenerationRequest validation
    _expect_raises(ValueError, lambda: GenerationRequest(prompt="x", output_path="o.mp4", steps=0), "steps=0")
    _expect_raises(ValueError, lambda: GenerationRequest(prompt="x", output_path="o.mp4", seconds=-1.0), "seconds=-1")
    _expect_raises(
        ValueError,
        lambda: GenerationRequest(prompt="x", output_path="o.mp4", resolution="480p", aspect_ratio="1:1"),
        "480p 1:1 invalid ratio",
    )
    print("  [Step cache cap + path traversal + URL rejection + save_video + CLI validation] PASS")


def test_chunked_attention_and_moe_layer_parity() -> None:
    from magi2_local.model.config import Magi2ModelConfig, MoEConfig, MHCConfig
    from magi2_local.model.magi2 import Attention, ForwardContext, MoELayer

    torch.manual_seed(7)
    cfg = Magi2ModelConfig(
        num_layers=4,
        hidden_size=256,
        intermediate_size=512,
        num_heads_q=8,
        num_heads_kv=2,
        head_dim=32,
        mm_layers=(0, 1, 2, 3),
        moe_config=MoEConfig(
            moe_layers=(1, 2),
            num_heads=4,
            num_experts=8,
            top_k=2,
            expert_intermediate_size=64,
            split_merge_intermediate_size=256,
            shared_expert_intermediate_size=128,
            modality_specific_expert_intermediate_size=128,
            route_scale=1.0,
        ),
        mhc_config=MHCConfig(num_stream=4),
    )
    dev = torch.device("cuda")
    S = 300
    modality = torch.tensor([0] * 180 + [1] * 70 + [2] * 50, device=dev, dtype=torch.int64)
    ctx = ForwardContext(modality, S)
    x = torch.randn((S, 256), device=dev, dtype=torch.bfloat16)
    rope = torch.randn((S, 32), device=dev, dtype=torch.float32)

    attn = Attention(cfg, num_modality=3).to(dev).eval()
    for p in attn.parameters():
        torch.nn.init.normal_(p, std=0.02)
    with torch.no_grad():
        y_full = attn(x, rope, ctx, chunk_tokens=1024)
        y_chunk = attn(x, rope, ctx, chunk_tokens=64)
    max_diff_attn = (y_full - y_chunk).abs().max().item()
    assert max_diff_attn <= 1e-3, f"Chunked Attention mismatch: {max_diff_attn}"

    moe = MoELayer(cfg, layer_idx=1, allocate_bf16_experts=True).to(dev).eval()
    for p in moe.parameters():
        torch.nn.init.normal_(p, std=0.02)
    with torch.no_grad():
        m_full = moe(x, ctx, chunk_tokens=1024)
        m_chunk = moe(x, ctx, chunk_tokens=64)
    max_diff_moe = (m_full - m_chunk).abs().max().item()
    assert max_diff_moe <= 2e-2, f"Chunked MoELayer mismatch: {max_diff_moe}"
    print(f"  [Chunked Attention (diff={max_diff_attn:.6f}) + MoELayer (diff={max_diff_moe:.6f}) parity] PASS")


if __name__ == "__main__":
    test_manifest_and_io_bounds()
    test_triton_noncontiguous_strides_and_tiled_rmsnorm()
    test_chunked_post_adapter_and_route_parity()
    test_step_cache_non16_and_security_guards()
    test_chunked_attention_and_moe_layer_parity()
    print("\nALL HARDENING REGRESSION TESTS PASSED!")
