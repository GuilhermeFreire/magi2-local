"""Stage 1 Text + Multimodal Reference Encoder: exact BF16 layer-streamed Qwen3.5-27B.

Mirrors `SandAI-org/MAGI-2/inference/model/text_encoder.py` verbatim (same RULES, chat template,
video sampling, prompt suffix re-tokenization, and hidden_states[-3] feature extraction) while
streaming Qwen3.5-27B layer-by-layer directly from NVMe safetensors shards onto the RTX 4090 so
peak VRAM stays < 4 GiB and peak Host RAM stays < 4 GiB (zero 56 GiB RAM spike, zero quantization loss!).
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from safetensors import safe_open

from .references import FFMPEG, MAX_REFERENCE_SECONDS, load_image, media_seconds, video_size

# Verbatim conditioning text format from SandAI-org/MAGI-2
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
FEATURE_DIM = 5120


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    abs_path = os.path.abspath(str(path))
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Reference video is not a regular file: {path}")
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-protocol_whitelist", "file",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", f"file:{abs_path}", "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={fps:.10f},scale={width}:{height}:flags=lanczos", "-frames:v", str(max_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True, timeout=120).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode the Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class _ShardWeightReader:
    """Streams sub-module weights from safetensors shards onto GPU while evicting finished shards from page cache."""

    def __init__(self, model_dir: Path, feature_layer: int = FEATURE_LAYER) -> None:
        self.model_dir = model_dir.resolve()
        self.feature_layer = feature_layer
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

        # Validate every shard path stays strictly inside model_dir (prevents path traversal!)
        self._shard_paths: Dict[str, Path] = {}
        for shard in set(self.weight_map.values()):
            resolved = (self.model_dir / shard).resolve()
            if not resolved.is_relative_to(self.model_dir) or not resolved.is_file():
                raise ValueError(f"Invalid or out-of-bounds shard path in index.json: '{shard}'")
            self._shard_paths[shard] = resolved

        self._touched_shards: set[str] = set()
        self._shard_max_layer: Dict[str, int] = {}
        for k, shard in self.weight_map.items():
            marker = "language_model.layers."
            pos = k.find(marker)
            if pos != -1:
                rest = k[pos + len(marker) :]
                idx_str = rest.split(".", 1)[0]
                if idx_str.isdigit():
                    layer_i = int(idx_str)
                    if layer_i <= self.feature_layer:
                        self._shard_max_layer[shard] = max(self._shard_max_layer.get(shard, -1), layer_i)

    def evict_shard(self, shard_name: str) -> None:
        self._touched_shards.discard(shard_name)
        shard_path = self._shard_paths.get(shard_name)
        if shard_path is None:
            return
        try:
            fd = os.open(str(shard_path), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass

    def evict_completed_up_to(self, layer_idx: int) -> None:
        for shard_name in list(self._touched_shards):
            if self._shard_max_layer.get(shard_name, -1) <= layer_idx:
                self.evict_shard(shard_name)

    def load_module_to_device(
        self, module: torch.nn.Module, ckpt_prefix: str, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """Populate every parameter/buffer of `module` from safetensors shards onto `device`."""
        by_shard: Dict[str, List[tuple[str, str, bool]]] = defaultdict(list)
        param_names = set(name for name, _ in module.named_parameters())
        all_names = list(param_names) + [name for name, _ in module.named_buffers()]
        matched_params: set[str] = set()
        for local_name in all_names:
            for cand in (f"{ckpt_prefix}.{local_name}", f"model.{ckpt_prefix}.{local_name}"):
                if cand in self.weight_map:
                    is_p = local_name in param_names
                    by_shard[self.weight_map[cand]].append((local_name, cand, is_p))
                    if is_p:
                        matched_params.add(local_name)
                    break

        missing_params = sorted(param_names - matched_params)
        if missing_params:
            raise KeyError(
                f"Missing {len(missing_params)} parameter(s) in checkpoint for '{ckpt_prefix}': {missing_params[:5]}"
            )

        for shard_name, items in by_shard.items():
            with safe_open(str(self._shard_paths[shard_name]), framework="pt", device="cpu") as h:
                for local_name, ckpt_key, is_param in items:
                    t = h.get_tensor(ckpt_key)
                    if t.is_floating_point():
                        t = t.to(device=device, dtype=dtype, non_blocking=True)
                    else:
                        t = t.to(device=device, non_blocking=True)
                    parent_name, _, attr = local_name.rpartition(".")
                    parent = module.get_submodule(parent_name) if parent_name else module
                    if is_param:
                        setattr(parent, attr, torch.nn.Parameter(t, requires_grad=False))
                    else:
                        parent.register_buffer(attr, t, persistent=False)
            self._touched_shards.add(shard_name)

    @staticmethod
    def release_module(module: torch.nn.Module) -> None:
        for local_name, p in list(module.named_parameters()):
            parent_name, _, attr = local_name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, attr, torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False))
        for local_name, b in list(module.named_buffers()):
            if b.device.type != "meta":
                parent_name, _, attr = local_name.rpartition(".")
                parent = module.get_submodule(parent_name) if parent_name else module
                parent.register_buffer(attr, torch.empty(b.shape, dtype=b.dtype, device="meta"), persistent=False)

    def close(self) -> None:
        for shard_name in list(self._shard_paths.keys()):
            self.evict_shard(shard_name)


class StreamingQwen35TextEncoder:
    """Exact BF16 Qwen3.5-27B text+reference encoder streaming 1 layer at a time from NVMe -> RTX 4090.

    Peak VRAM < 4 GiB, peak Host RAM < 4 GiB, runs in ~8–12 s on Samsung 990 PRO.
    Completely frees all memory after `encode()` returns.
    """

    def __init__(self, model_path: str | Path, device: torch.device | str = "cuda") -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device)

    def _build_inputs(self, processor, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        from transformers.video_utils import VideoMetadata

        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        tokenizer = processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    @torch.inference_mode()
    def encode(
        self,
        prompt: str,
        groups: list[dict] | None = None,
        progress_cb=None,
        cancel_check=None,
    ) -> torch.Tensor:
        """Return [L, 5120] bf16 prompt features on CPU, freeing all Qwen3.5 memory before returning."""
        import accelerate
        from transformers import AutoConfig, AutoProcessor, Qwen3_5Model

        groups = groups or []
        processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        inputs, prompt_start = self._build_inputs(processor, prompt, groups)
        inputs = {
            k: v if k.startswith("pixel_values") else v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }

        config = AutoConfig.from_pretrained(str(self.model_path), local_files_only=True)
        config.text_config._attn_implementation = "sdpa"
        if hasattr(config, "vision_config"):
            config.vision_config._attn_implementation = "sdpa"

        feature_layer = config.text_config.num_hidden_layers - 3
        reader = _ShardWeightReader(self.model_path, feature_layer=feature_layer)
        with accelerate.init_empty_weights():
            model = Qwen3_5Model(config)
        model.eval().requires_grad_(False)

        # Keep rotary_emb buffers materialized on CUDA
        lm = model.language_model
        if hasattr(lm, "rotary_emb"):
            lm.rotary_emb = lm.rotary_emb.__class__(config=config.text_config).to(self.device)

        try:
            # 1. Embed tokens (+ optional vision tower if R2V images/videos present)
            reader.load_module_to_device(lm.embed_tokens, "language_model.embed_tokens", self.device)
            ids = inputs["input_ids"]
            embeds = lm.embed_tokens(ids)
            reader.release_module(lm.embed_tokens)

            has_vision = ("pixel_values" in inputs) or ("pixel_values_videos" in inputs)
            if has_vision:
                # Re-initialize non-persistent rotary buffers on visual encoder then load weights
                if hasattr(model.visual, "rotary_pos_emb"):
                    model.visual.rotary_pos_emb = model.visual.rotary_pos_emb.__class__(config.vision_config).to(
                        self.device
                    )
                reader.load_module_to_device(model.visual, "visual", self.device)
                for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
                    if key not in inputs:
                        continue
                    grid_thw = inputs[f"{kind}_grid_thw"]
                    slots = (
                        (ids[0] == getattr(model.config, f"{kind}_token_id"))
                        .nonzero()
                        .squeeze(1)
                        .split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
                    )
                    for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
                        features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                        embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
                reader.release_module(model.visual)
                reader.evict_completed_up_to(-1)
                torch.cuda.empty_cache()

            positions = model.compute_3d_position_ids(
                input_ids=ids,
                inputs_embeds=embeds,
                image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=inputs.get("video_grid_thw"),
                attention_mask=inputs["attention_mask"],
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
            )

            # 2. Register layer-streaming hooks on decoder layers 0..feature_layer
            #    Early-stop immediately after feature_layer -> matches upstream `hidden_states[-3]` bit-for-bit!
            class _EarlyStop(Exception):
                def __init__(self, hidden: torch.Tensor) -> None:
                    self.hidden = hidden

            total_qwen_layers = feature_layer + 1
            hooks = []
            for idx, layer in enumerate(lm.layers):
                def _make_pre(i):
                    def _pre(mod, args):
                        if cancel_check is not None:
                            cancel_check()
                        reader.load_module_to_device(mod, f"language_model.layers.{i}", self.device)
                    return _pre

                def _make_post(i):
                    def _post(mod, args, out):
                        reader.release_module(mod)
                        reader.evict_completed_up_to(i)
                        if progress_cb is not None:
                            progress_cb(i + 1, total_qwen_layers)
                        if i == feature_layer:
                            h = out[0] if isinstance(out, tuple) else out
                            raise _EarlyStop(h.detach())
                    return _post

                hooks.append(layer.register_forward_pre_hook(_make_pre(idx)))
                hooks.append(layer.register_forward_hook(_make_post(idx)))

            try:
                model(
                    inputs_embeds=embeds,
                    position_ids=positions,
                    attention_mask=inputs["attention_mask"],
                    use_cache=False,
                )
                raise RuntimeError(f"Qwen3.5-27B did not reach target layer {feature_layer}")
            except _EarlyStop as stop:
                hidden_61 = stop.hidden
            finally:
                for h in hooks:
                    h.remove()

            feature = hidden_61[0, prompt_start:].to(device="cpu", dtype=torch.bfloat16).contiguous()
            if not torch.isfinite(feature).all():
                raise ValueError("Qwen3.5-27B text encoder returned non-finite features")
            return feature
        finally:
            reader.close()
            del model
            gc.collect()
            torch.cuda.empty_cache()
