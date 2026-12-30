"""3-stage asynchronous NVMe -> Pinned RAM -> VRAM streamer for MAGI-2 MoE heads."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch

from .shard_format import NVMeStoreManifest, slice_head_nvfp4


def _user_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "magi2-local"
    try:
        base.mkdir(parents=True, exist_ok=True)
        os.chmod(base, 0o700)
        # Verify directory is actually writable (handles read-only sandboxes)
        probe = base / f".probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return base
    except OSError:
        fallback = Path(tempfile.gettempdir()) / f"magi2_local_{os.getuid()}"
        fallback.mkdir(parents=True, exist_ok=True)
        os.chmod(fallback, 0o700)
        return fallback


def _build_or_load_lib() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    src = here / "_nvme_io.c"
    if not src.is_file():
        raise FileNotFoundError(f"Missing C source {_nvme_io_c_path := src}")
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    cache_dir = _user_cache_dir()
    so = cache_dir / f"_nvme_io_{src_hash}.so"

    if not so.is_file():
        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found on PATH; required to compile _nvme_io.c")
        fd, tmp_name = tempfile.mkstemp(prefix="_nvme_io_", suffix=".so.tmp", dir=str(cache_dir))
        os.close(fd)
        tmp_so = Path(tmp_name)
        try:
            subprocess.run(
                [gcc, "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", "-pthread", str(src), "-o", str(tmp_so)],
                check=True,
            )
            os.chmod(tmp_so, 0o700)
            os.replace(str(tmp_so), str(so))
        except BaseException:
            tmp_so.unlink(missing_ok=True)
            raise

    lib = ctypes.CDLL(str(so))
    lib.nvme_engine_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
    lib.nvme_engine_create.restype = ctypes.c_void_p
    lib.nvme_engine_using_uring.argtypes = [ctypes.c_void_p]
    lib.nvme_engine_using_uring.restype = ctypes.c_int
    lib.nvme_open_odirect.argtypes = [ctypes.c_char_p]
    lib.nvme_open_odirect.restype = ctypes.c_int
    lib.nvme_close_fd.argtypes = [ctypes.c_int]
    lib.nvme_close_fd.restype = ctypes.c_int
    lib.nvme_submit_read.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.nvme_submit_read.restype = ctypes.c_uint64
    lib.nvme_wait.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.nvme_wait.restype = ctypes.c_int
    lib.nvme_is_done.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nvme_is_done.restype = ctypes.c_int
    lib.nvme_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.nvme_engine_destroy.restype = None
    return lib


def _alloc_aligned_pinned(nbytes: int) -> torch.Tensor:
    """Allocate a guaranteed 4 KiB-aligned CUDA pinned uint8 buffer of exact size `nbytes`."""
    raw = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    if raw.data_ptr() % 4096 == 0:
        return raw
    # Fallback: over-allocate by 4096 B and slice to a 4 KiB-aligned view
    padded = torch.empty(nbytes + 4096, dtype=torch.uint8, pin_memory=True)
    rem = padded.data_ptr() % 4096
    off = 0 if rem == 0 else (4096 - rem)
    return padded[off : off + nbytes]


class NVMeIOEngine:
    """Thin Python wrapper around the native C io_uring / pread O_DIRECT reader."""

    def __init__(
        self,
        num_drives: int,
        qd_per_drive: int = 32,
        chunk_bytes: int = 1 << 20,
        prefer_uring: bool = True,
    ) -> None:
        self._lib = _build_or_load_lib()
        self._handle = self._lib.nvme_engine_create(
            num_drives, qd_per_drive, chunk_bytes, 1 if prefer_uring else 0
        )
        if not self._handle:
            raise RuntimeError("Failed to initialize NVMeIOEngine")
        self.num_drives = num_drives
        self.using_uring = bool(self._lib.nvme_engine_using_uring(self._handle))
        self._fds: Dict[str, int] = {}

    def open_file(self, path: str) -> int:
        if path in self._fds:
            return self._fds[path]
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"NVMe shard path is not a regular file: {path}")
        fd = self._lib.nvme_open_odirect(path.encode("utf-8"))
        if fd < 0:
            raise OSError(-fd, os.strerror(-fd), path)
        self._fds[path] = fd
        return fd

    def submit_read(
        self,
        drive_idx: int,
        file_path: str,
        file_offset: int,
        pinned_tensor: torch.Tensor,
        nbytes: Optional[int] = None,
    ) -> Tuple[int, int]:
        if not self._handle:
            raise RuntimeError("NVMeIOEngine is closed")
        buf_bytes = pinned_tensor.numel() * pinned_tensor.element_size()
        size = buf_bytes if nbytes is None else int(nbytes)
        if size <= 0 or size > buf_bytes:
            raise ValueError(f"Invalid read size {size} for pinned buffer of {buf_bytes} bytes")
        if file_offset < 0 or (file_offset % 4096) != 0 or (size % 4096) != 0:
            raise ValueError(f"O_DIRECT requires non-negative 4 KiB-aligned offset/size ({file_offset}, {size})")
        ptr = pinned_tensor.data_ptr()
        if ptr == 0 or (ptr % 4096) != 0:
            raise ValueError(f"Pinned buffer pointer {ptr:#x} is null or not 4 KiB aligned")
        fd = self.open_file(file_path)
        job_id = self._lib.nvme_submit_read(self._handle, drive_idx, fd, file_offset, ptr, size)
        if job_id == 0:
            raise RuntimeError(f"nvme_submit_read failed for {file_path}@{file_offset} ({size} B)")
        return drive_idx, int(job_id)

    def wait(self, token: Tuple[int, int]) -> None:
        drive_idx, job_id = token
        rc = self._lib.nvme_wait(self._handle, drive_idx, job_id)
        if rc < 0:
            raise OSError(-rc, f"O_DIRECT read failed: {os.strerror(-rc)}")

    def is_done(self, token: Tuple[int, int]) -> bool:
        _, job_id = token
        return bool(self._lib.nvme_is_done(self._handle, job_id))

    def close(self) -> None:
        # Stop & join all C worker threads BEFORE closing file descriptors (prevents use-after-close)!
        if self._handle:
            self._lib.nvme_engine_destroy(self._handle)
            self._handle = None
        for fd in self._fds.values():
            self._lib.nvme_close_fd(fd)
        self._fds.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class StreamerStats:
    nvme_reads: int = 0
    nvme_bytes: int = 0
    ram_hits: int = 0
    vram_hits: int = 0
    nvme_wait_s: float = 0.0
    h2d_wait_s: float = 0.0


class AsyncHeadStreamer:
    """3-stage pipeline: [Dual/Single NVMe O_DIRECT -> Pinned RAM Ring] || [PCIe H2D -> VRAM Ring] || [Compute].

    Also supports static hot-layer caching in VRAM and/or pinned host RAM so the earliest
    MoE layers run with zero SSD latency while NVMe pre-fills the prefetch ring for later layers.
    """

    def __init__(
        self,
        manifest: NVMeStoreManifest,
        *,
        device: torch.device | str = "cuda",
        pinned_ring_slots: int = 4,
        vram_ring_slots: int = 2,
        ram_cache_layers: Optional[Set[int]] = None,
        vram_cache_layers: Optional[Set[int]] = None,
        qd_per_drive: int = 32,
        prefer_uring: bool = True,
    ) -> None:
        manifest.validate(strict_paths=True)
        self.manifest = manifest
        self.device = torch.device(device)
        self.head_bytes = manifest.head_bytes
        self.ram_cache_layers: Set[int] = set(ram_cache_layers or ())
        self.vram_cache_layers: Set[int] = set(vram_cache_layers or ())
        overlap = self.ram_cache_layers & self.vram_cache_layers
        if overlap:
            raise ValueError(f"ram_cache_layers and vram_cache_layers must be disjoint, overlap={sorted(overlap)}")
        if pinned_ring_slots < 1 or vram_ring_slots < 1:
            raise ValueError("pinned_ring_slots and vram_ring_slots must be >= 1")

        self.io = NVMeIOEngine(
            num_drives=manifest.num_drives,
            qd_per_drive=qd_per_drive,
            chunk_bytes=1 << 20,
            prefer_uring=prefer_uring,
        )

        # Pre-allocate 4 KiB-aligned CUDA pinned host ring buffers
        self.pinned_ring: List[torch.Tensor] = [
            _alloc_aligned_pinned(self.head_bytes) for _ in range(pinned_ring_slots)
        ]

        # Pre-allocate VRAM ring buffers + synchronization events
        self.vram_ring: List[torch.Tensor] = [
            torch.empty(self.head_bytes, dtype=torch.uint8, device=self.device)
            for _ in range(vram_ring_slots)
        ]
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.h2d_done_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in range(vram_ring_slots)]
        self.compute_done_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in range(vram_ring_slots)]
        self.pinned_free_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in range(pinned_ring_slots)]

        # Static hot caches: pre-allocate buffers at init to avoid mid-step cudaHostAlloc/cudaMalloc
        # stalls and prevent any cross-stream PyTorch caching-allocator reuse races.
        self._ram_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._vram_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._vram_just_populated: Set[Tuple[int, int]] = set()
        self._ram_cache_pool: Dict[Tuple[int, int], torch.Tensor] = {
            key: _alloc_aligned_pinned(self.head_bytes)
            for key in manifest.locations
            if key[0] in self.ram_cache_layers
        }
        self._vram_cache_pool: Dict[Tuple[int, int], torch.Tensor] = {
            key: torch.empty(self.head_bytes, dtype=torch.uint8, device=self.device)
            for key in manifest.locations
            if key[0] in self.vram_cache_layers
        }

        # In-flight tracking
        self._free_pinned: deque[int] = deque(range(pinned_ring_slots))
        self._free_vram: deque[int] = deque(range(vram_ring_slots))
        # (layer, head) -> (pinned_slot, io_token)
        self._inflight_nvme: Dict[Tuple[int, int], Tuple[int, Tuple[int, int]]] = {}
        # (layer, head) -> (vram_slot, pinned_slot_or_none)
        self._inflight_h2d: Dict[Tuple[int, int], Tuple[int, Optional[int]]] = {}

        self.stats = StreamerStats()

    @property
    def pinned_ram_bytes(self) -> int:
        return (len(self.pinned_ring) + len(self._ram_cache_pool)) * self.head_bytes

    def reset_stats(self) -> None:
        self.stats = StreamerStats()
        self._vram_just_populated.clear()

    def _submit_into_slot(self, key: Tuple[int, int], pslot: int) -> None:
        loc = self.manifest.locations[key]
        token = self.io.submit_read(
            loc.drive_idx, loc.file_path, loc.file_offset, self.pinned_ring[pslot], loc.nbytes
        )
        self._inflight_nvme[key] = (pslot, token)
        self.stats.nvme_reads += 1
        self.stats.nvme_bytes += loc.nbytes

    def prefetch_nvme(self, layer_idx: int, head_idx: int) -> bool:
        """Non-blocking submission of an NVMe read into a free pinned ring slot. Returns True if submitted."""
        key = (layer_idx, head_idx)
        if key in self._vram_cache or key in self._ram_cache:
            return False
        if key in self._inflight_nvme or key in self._inflight_h2d:
            return False
        if not self._free_pinned:
            return False
        # Pick a free pinned slot whose previous H2D has already completed (non-blocking, zero CPU stall!)
        pslot: Optional[int] = None
        for _ in range(len(self._free_pinned)):
            cand = self._free_pinned.popleft()
            if self.pinned_free_events[cand].query():
                pslot = cand
                break
            self._free_pinned.append(cand)
        if pslot is None:
            return False
        self._submit_into_slot(key, pslot)
        return True

    def start_h2d(self, layer_idx: int, head_idx: int) -> None:
        """Ensure head is in host memory (waiting on NVMe if needed) and kick off async H2D to VRAM ring."""
        key = (layer_idx, head_idx)
        if key in self._vram_cache or key in self._inflight_h2d:
            return

        if key in self._ram_cache:
            self.stats.ram_hits += 1
            host_buf = self._ram_cache[key]
            pslot: Optional[int] = None
        else:
            if key not in self._inflight_nvme:
                # Synchronous fallback submit if caller didn't prefetch (or all slots had pending H2D)
                if not self.prefetch_nvme(layer_idx, head_idx):
                    if not self._free_pinned:
                        raise RuntimeError("No free pinned slots available for NVMe read")
                    pslot_sync = self._free_pinned.popleft()
                    self.pinned_free_events[pslot_sync].synchronize()
                    self._submit_into_slot(key, pslot_sync)
            pslot, token = self._inflight_nvme.pop(key)
            t0 = time.perf_counter()
            self.io.wait(token)
            self.stats.nvme_wait_s += time.perf_counter() - t0
            host_buf = self.pinned_ring[pslot]

            # Populate pre-allocated RAM hot cache on Step 1 if this layer is configured to be RAM-cached
            if layer_idx in self.ram_cache_layers and key not in self._ram_cache:
                cached = self._ram_cache_pool[key]
                cached.copy_(host_buf)
                self._ram_cache[key] = cached

        # If this layer should be cached in VRAM permanently, fill its pre-allocated VRAM buffer on Step 1
        if layer_idx in self.vram_cache_layers:
            vbuf = self._vram_cache_pool[key]
            with torch.cuda.stream(self.copy_stream):
                vbuf.copy_(host_buf, non_blocking=True)
                if pslot is not None:
                    self.pinned_free_events[pslot].record(self.copy_stream)
            self.copy_stream.synchronize()
            self._vram_cache[key] = vbuf
            self._vram_just_populated.add(key)
            if pslot is not None:
                self._free_pinned.append(pslot)
            return

        if not self._free_vram:
            raise RuntimeError("No free VRAM ring slots; did you forget release_head()?")
        vslot = self._free_vram.popleft()
        with torch.cuda.stream(self.copy_stream):
            # Do not overwrite vslot until compute stream finished using it
            self.copy_stream.wait_event(self.compute_done_events[vslot])
            self.vram_ring[vslot].copy_(host_buf, non_blocking=True)
            self.h2d_done_events[vslot].record(self.copy_stream)
            if pslot is not None:
                self.pinned_free_events[pslot].record(self.copy_stream)
        self._inflight_h2d[key] = (vslot, pslot)

    def acquire_head(
        self, layer_idx: int, head_idx: int
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Optional[int]]:
        """Wait (on GPU stream) for head to arrive in VRAM and return ((gu_q, gu_s, dn_q, dn_s), vslot_handle)."""
        key = (layer_idx, head_idx)
        if key in self._vram_cache:
            if key in self._vram_just_populated:
                self._vram_just_populated.discard(key)
            else:
                self.stats.vram_hits += 1
            return slice_head_nvfp4(self._vram_cache[key]), None

        if key not in self._inflight_h2d:
            self.start_h2d(layer_idx, head_idx)
            if key in self._vram_cache:
                self._vram_just_populated.discard(key)
                return slice_head_nvfp4(self._vram_cache[key]), None

        vslot, pslot = self._inflight_h2d.pop(key)
        # Return pinned slot to free pool (its pinned_free_events[pslot] protects against premature NVMe overwrite)
        if pslot is not None:
            self._free_pinned.append(pslot)

        compute_stream = torch.cuda.current_stream(self.device)
        compute_stream.wait_event(self.h2d_done_events[vslot])
        return slice_head_nvfp4(self.vram_ring[vslot]), vslot

    def release_head(self, vslot: Optional[int]) -> None:
        """Mark VRAM ring slot free once queued compute on current stream finishes."""
        if vslot is None:
            return
        compute_stream = torch.cuda.current_stream(self.device)
        self.compute_done_events[vslot].record(compute_stream)
        self._free_vram.append(vslot)

    def close(self) -> None:
        self.io.close()
        self._inflight_nvme.clear()
        self._inflight_h2d.clear()
        self._ram_cache.clear()
        self._vram_cache.clear()
        self._vram_just_populated.clear()
        self._ram_cache_pool.clear()
        self._vram_cache_pool.clear()
