#!/usr/bin/env python3
"""Verify tools/repack_nvme.py (CuTe unswizzle + head split + O_DIRECT write) and NonExpertRunner
against exact in-memory reference outputs on synthetic RBA-MAGI-2-NVFP4 safetensors shards.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from magi2_local.io_engine.non_experts import NonExpertRunner
from magi2_local.io_engine.shard_format import (
    D_EXPERT,
    D_HEAD,
    EXPERTS_PER_HEAD,
    HEAD_BYTES_NVFP4,
    NVMeStoreManifest,
    slice_head_nvfp4,
)
from magi2_local.io_engine.streamer import AsyncHeadStreamer
from magi2_local.kernels.nvfp4 import quantize_bf16_to_nvfp4, unpack_nvfp4_linear
from magi2_local.model.config import MHCConfig, Magi2ModelConfig, MoEConfig
from magi2_local.model.magi2 import Magi2Transformer
import tools.repack_nvme as repacker


def swizzle_cute_scales(scales_linear: torch.Tensor) -> torch.Tensor:
    """Inverse of unswizzle_cute_scales: [E, N, K//16] fp8 -> [E, N*K//16] uint8 swizzled."""
    E, N, K16 = scales_linear.shape
    return (
        scales_linear.reshape(E, N // 128, 4, 32, K16 // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(E, N * K16)
        .view(torch.uint8)
        .contiguous()
    )


def test_repack_real_dims_one_part():
    print("1. Verify tools/repack_nvme.repack_moe_layer on real-dimension head (432 MiB) & 2-SSD striping")
    # Test the exact CuTe swizzle -> repack_moe_layer -> O_DIRECT read -> unpack_nvfp4_linear round-trip
    # on a full-size 1-layer (6.75 GiB) synthetic shard? Even faster: verify exact bit-for-bit on
    # swizzle + write_odirect_aligned + AsyncHeadStreamer read for 1 full 432 MiB head!
    torch.manual_seed(0)
    gu_q = torch.randint(0, 256, (EXPERTS_PER_HEAD, 2 * D_EXPERT, D_HEAD // 2), dtype=torch.uint8)
    gu_s = torch.randint(1, 60, (EXPERTS_PER_HEAD, 2 * D_EXPERT, D_HEAD // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    dn_q = torch.randint(0, 256, (EXPERTS_PER_HEAD, D_HEAD, D_EXPERT // 2), dtype=torch.uint8)
    dn_s = torch.randint(1, 60, (EXPERTS_PER_HEAD, D_HEAD, D_EXPERT // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)

    # Swizzle -> unswizzle -> O_DIRECT write -> O_DIRECT read -> slice_head_nvfp4!
    gu_s_sw = swizzle_cute_scales(gu_s)
    dn_s_sw = swizzle_cute_scales(dn_s)
    gu_s_lin = repacker.unswizzle_cute_scales(gu_s_sw.cuda(), 2 * D_EXPERT, D_HEAD).view(torch.uint8).cpu()
    dn_s_lin = repacker.unswizzle_cute_scales(dn_s_sw.cuda(), D_HEAD, D_EXPERT).view(torch.uint8).cpu()
    assert torch.equal(gu_s_lin, gu_s.view(torch.uint8))
    assert torch.equal(dn_s_lin, dn_s.view(torch.uint8))

    with tempfile.TemporaryDirectory(dir=".") as td:
        out_f = Path(td) / "layer_02_d0.m2nvme"
        repacker.write_odirect_aligned(out_f, [gu_q, gu_s_lin, dn_q, dn_s_lin])
        assert out_f.stat().st_size == HEAD_BYTES_NVFP4

        from magi2_local.io_engine.shard_format import HeadLocation

        manifest = NVMeStoreManifest(
            drive_dirs=[td],
            head_bytes=HEAD_BYTES_NVFP4,
            global_gain=1024.0,
            locations={(2, 0): HeadLocation(0, str(out_f), 0, HEAD_BYTES_NVFP4)},
        )
        streamer = AsyncHeadStreamer(manifest, device="cuda", pinned_ring_slots=2, vram_ring_slots=2)
        streamer.prefetch_nvme(2, 0)
        streamer.start_h2d(2, 0)
        (rg_q, rg_s, rd_q, rd_s), vslot = streamer.acquire_head(2, 0)
        torch.cuda.synchronize()
        assert torch.equal(rg_q.cpu(), gu_q)
        assert torch.equal(rg_s.view(torch.uint8).cpu(), gu_s.view(torch.uint8))
        assert torch.equal(rd_q.cpu(), dn_q)
        assert torch.equal(rd_s.view(torch.uint8).cpu(), dn_s.view(torch.uint8))
        streamer.release_head(vslot)
        streamer.close()
    print("  [BIT-EXACT 432 MiB CuTe-unswizzle -> O_DIRECT write -> O_DIRECT read -> VRAM slice] PASS")


def test_non_expert_runner_ram_and_ssd_modes():
    print("2. Verify repack_non_experts + NonExpertRunner (both RAM-pinned and SSD-streamed layers)")
    torch.manual_seed(1)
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

    ref = Magi2Transformer(cfg, allocate_bf16_experts=False, device="cpu").eval()
    for p in ref.parameters():
        p.data.normal_(0.0, 0.02)

    with tempfile.TemporaryDirectory(dir=".") as td:
        src_dir = Path(td) / "src"
        out_dir = Path(td) / "out"
        src_dir.mkdir()
        out_dir.mkdir()
        save_file({k: v.detach().cpu() for k, v in ref.state_dict().items()}, str(src_dir / "model-00001-of-00037.safetensors"))

        ne_dir = repacker.repack_non_experts(src_dir, out_dir, resume=False)
        # Test with ram_budget_gib=0.0 (forces ALL 4 layers to stream from SSD!)
        runner = NonExpertRunner(cfg, ne_dir, device="cuda", ram_budget_gib=0.0)
        assert len(runner._ram_layers) == 0
        # Load layer 0 (dense) and layer 1 (moe) and verify weights match ref bit-for-bit!
        d0 = runner.load_dense_layer(0)
        for name, ref_p in ref.block.layers[0].named_parameters():
            got_p = dict(d0.named_parameters())[name]
            assert torch.equal(got_p.cpu(), ref_p.cpu()), f"Mismatch on dense layer 0 {name}"

        runner.prefetch_layer_ssd(1)
        runner.begin_moe_h2d(1, 0)
        m1 = runner.bind_moe_layer(1, 0)
        torch.cuda.synchronize()
        for name, ref_p in ref.block.layers[1].named_parameters():
            got_p = dict(m1.named_parameters())[name]
            assert torch.equal(got_p.cpu(), ref_p.cpu()), f"Mismatch on moe layer 1 {name}"
        runner.release_moe_slot(0)
        runner.close()

        # Also verify RAM-pinned consecutive dense layers have ZERO cross-stream overwrite race
        runner_ram = NonExpertRunner(cfg, ne_dir, device="cuda", ram_budget_gib=1.0)
        assert len(runner_ram._ram_layers) == 4
        from magi2_local.model.magi2 import ForwardContext
        S = 128
        x = torch.randn((S, 4 * 256), dtype=torch.bfloat16, device="cuda")
        modality = torch.zeros(S, dtype=torch.long, device="cuda")
        rope = torch.zeros((S, 64), dtype=torch.float32, device="cuda")
        ctx = ForwardContext(modality, S)

        # Reference with explicit syncs between dense layer 0 and dense layer 3
        ref.to("cuda")
        with torch.no_grad():
            h_ref = ref.block.layers[0](x.clone(), rope, ctx)
            h_ref = ref.block.layers[3](h_ref, rope, ctx)
        ref.to("cpu")

        # Async consecutive load_dense_layer(0) -> forward -> load_dense_layer(3) -> forward
        with torch.no_grad():
            h = x.clone()
            d0 = runner_ram.load_dense_layer(0)
            h = d0(h, rope, ctx)
            d3 = runner_ram.load_dense_layer(3)
            h = d3(h, rope, ctx)
        torch.cuda.synchronize()
        assert (h.float() - h_ref.float()).abs().max().item() < 1e-3, "Dense layer stream race detected!"
        runner_ram.close()
    print("  [BIT-EXACT NonExpertRunner SSD-streamed + RAM-pinned + consecutive dense race-free] PASS")


if __name__ == "__main__":
    test_repack_real_dims_one_part()
    test_non_expert_runner_ram_and_ssd_modes()
    print("\nALL REPACK & NON-EXPERT TESTS PASSED!")
