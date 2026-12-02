#!/usr/bin/env python3
"""
LaMosca-VQ — Decodificatore Neurale Super-Token (ONNX Runtime DirectML / CPU)
=============================================================================
Modulo runtime ultra-leggero che esegue `lmvq_restorer.onnx` sulla GPU piu'
veloce disponibile via DirectML (es. NVIDIA GTX 965M `device_id=1` invece di
Intel HD 530 `device_id=0`), con fallback trasparente a CPU.

API principale:
  - `SuperTokenRestorer(onnx_path=..., prefer_gpu=True)`
  - `restorer.restore_frame(bgr_u8) -> bgr_u8`
  - `restorer.restore_sequence(frames_bgr) -> (restored_frames, stats_dict)`
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "lmvq_restorer.onnx"

_CACHE_LOCK = threading.Lock()
_BEST_PROVIDER_CACHE: dict[str, tuple[str, Optional[int], str, dict[str, float]]] = {}


def _gpu_names_windows() -> list[str]:
    """Best-effort lookup of GPU adapter names on Windows for human-readable labels."""
    if sys.platform != "win32":
        return []
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=0x08000000,
        )
        if res.returncode == 0:
            return [line.strip() for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


def _format_gpu_label(dev_id: int, gpu_names: list[str]) -> str:
    if len(gpu_names) == 1:
        return f"GPU DirectML #{dev_id} ({gpu_names[0]})"
    if dev_id > 0:
        discrete = next(
            (n for n in gpu_names if any(k in n.upper() for k in ("NVIDIA", "RADEON", "RTX", "GTX", "RX "))),
            None,
        )
        if discrete:
            return f"GPU DirectML #{dev_id} ({discrete})"
    elif dev_id == 0:
        igpu = next(
            (n for n in gpu_names if any(k in n.upper() for k in ("INTEL", "UHD", "IRIS", "VEGA"))),
            None,
        )
        if igpu:
            return f"GPU DirectML #{dev_id} ({igpu})"
    return f"GPU DirectML #{dev_id}"


def _make_session_options() -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.log_severity_level = 3  # suppress non-fatal shape-node assignment info logs
    return so


def select_best_restorer_provider(
    onnx_path: Path,
    prefer_gpu: bool = True,
    force_refresh: bool = False,
) -> tuple[str, Optional[int], str, dict[str, float]]:
    """Benchmark available DirectML adapters (device_id 0, 1, ...) vs CPU and pick the fastest."""
    cache_key = f"{onnx_path.resolve()}::gpu={int(prefer_gpu)}"
    with _CACHE_LOCK:
        if not force_refresh and cache_key in _BEST_PROVIDER_CACHE:
            return _BEST_PROVIDER_CACHE[cache_key]

        avail = ort.get_available_providers()
        test_in = np.zeros((1, 3, 256, 256), dtype=np.float32)
        probe_ms: dict[str, float] = {}
        so = _make_session_options()

        best_time = float("inf")
        best_provider = "CPUExecutionProvider"
        best_dev_id: Optional[int] = None
        best_label = "CPU (ONNX)"

        if prefer_gpu and "DmlExecutionProvider" in avail:
            gpu_names = _gpu_names_windows()
            max_ids = max(2, min(3, len(gpu_names))) if gpu_names else 2
            for dev_id in range(max_ids):
                try:
                    sess = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=so,
                        providers=[("DmlExecutionProvider", {"device_id": dev_id})],
                    )
                    iname = sess.get_inputs()[0].name
                    _ = sess.run(None, {iname: test_in})  # warmup
                    t0 = time.perf_counter()
                    for _ in range(3):
                        _ = sess.run(None, {iname: test_in})
                    dt = (time.perf_counter() - t0) / 3.0
                    probe_ms[f"DmlExecutionProvider:{dev_id}"] = dt * 1000.0
                    if dt < best_time:
                        best_time = dt
                        best_provider = "DmlExecutionProvider"
                        best_dev_id = dev_id
                        best_label = _format_gpu_label(dev_id, gpu_names)
                except Exception:
                    continue

        # Also time CPU so we fall back cleanly if DirectML is unavailable or slower
        try:
            sess_cpu = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            iname = sess_cpu.get_inputs()[0].name
            _ = sess_cpu.run(None, {iname: test_in})  # warmup
            t0 = time.perf_counter()
            for _ in range(2):
                _ = sess_cpu.run(None, {iname: test_in})
            dt_cpu = (time.perf_counter() - t0) / 2.0
            probe_ms["CPUExecutionProvider"] = dt_cpu * 1000.0
            if (not prefer_gpu) or (dt_cpu < best_time):
                best_time = dt_cpu
                best_provider = "CPUExecutionProvider"
                best_dev_id = None
                best_label = "CPU (ONNX)"
        except Exception:
            pass

        result = (best_provider, best_dev_id, best_label, probe_ms)
        _BEST_PROVIDER_CACHE[cache_key] = result
        return result


class SuperTokenRestorer:
    """Fast GPU-accelerated (DirectML) / CPU neural artifact restorer for LaMosca-VQ frames."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX_PATH,
        prefer_gpu: bool = True,
        device_id: Optional[int] = None,
        tile_size: int = 768,
        tile_overlap: int = 16,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Modello ONNX SuperTokenRestorer non trovato: {self.onnx_path}")

        # Keep tile_size & tile_overlap aligned to 8x8 codec block boundaries
        self.tile_size = max(64, int(tile_size) & ~7)
        self.tile_overlap = max(8, int(tile_overlap) & ~7)
        self.probe_ms: dict[str, float] = {}

        avail = ort.get_available_providers()
        if not prefer_gpu:
            self.provider = "CPUExecutionProvider"
            self.device_id: Optional[int] = None
            self.provider_label = "CPU (ONNX)"
        elif device_id is not None:
            if "DmlExecutionProvider" not in avail:
                raise RuntimeError("DmlExecutionProvider non disponibile in questa installazione ONNX Runtime.")
            self.provider = "DmlExecutionProvider"
            self.device_id = int(device_id)
            self.provider_label = _format_gpu_label(self.device_id, _gpu_names_windows())
        else:
            prov, dev_id, label, probe_ms = select_best_restorer_provider(self.onnx_path, prefer_gpu=True)
            self.provider = prov
            self.device_id = dev_id
            self.provider_label = label
            self.probe_ms = probe_ms

        providers: list[Any]
        if self.provider == "DmlExecutionProvider" and self.device_id is not None:
            providers = [("DmlExecutionProvider", {"device_id": self.device_id})]
        else:
            providers = [self.provider]

        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=_make_session_options(), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _run_rgb_patch(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Run ONNX inference on one uint8 RGB patch (pads non-mult-of-8 H/W cleanly via reflect pad)."""
        h, w, _ = rgb_u8.shape
        pad_h = (-h) % 8
        pad_w = (-w) % 8
        if pad_h or pad_w:
            rgb_in = cv2.copyMakeBorder(rgb_u8, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        else:
            rgb_in = rgb_u8

        inp = np.ascontiguousarray(rgb_in.transpose(2, 0, 1)[None, ...], dtype=np.float32) * (1.0 / 255.0)
        out = self.session.run([self.output_name], {self.input_name: inp})[0][0]
        out_u8 = np.clip(out.transpose(1, 2, 0) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        if pad_h or pad_w:
            out_u8 = out_u8[:h, :w]
        return out_u8

    def restore_frame(self, bgr_u8: np.ndarray) -> np.ndarray:
        """Restore a single BGR uint8 frame (H, W, 3) -> restored BGR uint8 frame (H, W, 3)."""
        if bgr_u8.ndim != 3 or bgr_u8.shape[2] != 3:
            raise ValueError(f"Atteso frame BGR (H, W, 3), ricevuto shape={bgr_u8.shape}")

        rgb_u8 = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb_u8.shape

        # Single-pass inference for up to 720p (~921K px); VRAM-safe 8x8-aligned tiling for 1080p/4K
        if h * w <= 1280 * 720:
            restored_rgb = self._run_rgb_patch(rgb_u8)
        else:
            restored_rgb = np.empty_like(rgb_u8)
            ts = self.tile_size
            ov = self.tile_overlap
            for y0 in range(0, h, ts):
                y1 = min(h, y0 + ts)
                iy0 = max(0, y0 - ov) & ~7
                iy1 = min(h, y1 + ov)
                for x0 in range(0, w, ts):
                    x1 = min(w, x0 + ts)
                    ix0 = max(0, x0 - ov) & ~7
                    ix1 = min(w, x1 + ov)
                    pred = self._run_rgb_patch(rgb_u8[iy0:iy1, ix0:ix1])
                    cy0 = y0 - iy0
                    cx0 = x0 - ix0
                    restored_rgb[y0:y1, x0:x1] = pred[cy0 : cy0 + (y1 - y0), cx0 : cx0 + (x1 - x0)]

        return cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)

    def restore_sequence(
        self,
        frames_bgr: Sequence[np.ndarray],
        warmup: bool = False,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        """Restore a sequence of BGR uint8 frames and report real wall-clock throughput."""
        if not frames_bgr:
            return [], {
                "provider": self.provider,
                "device_id": self.device_id,
                "provider_label": self.provider_label,
                "frame_count": 0,
                "total_sec": 0.0,
                "ms_per_frame": 0.0,
                "fps": 0.0,
            }

        if warmup:
            _ = self.restore_frame(frames_bgr[0])

        t0 = time.perf_counter()
        restored = [self.restore_frame(f) for f in frames_bgr]
        total_sec = time.perf_counter() - t0
        n = len(restored)
        ms_per_frame = (total_sec / n) * 1000.0
        fps = n / max(total_sec, 1e-9)

        stats = {
            "provider": self.provider,
            "device_id": self.device_id,
            "provider_label": self.provider_label,
            "frame_count": n,
            "total_sec": total_sec,
            "ms_per_frame": ms_per_frame,
            "fps": fps,
        }
        return restored, stats


def _run_self_benchmark(onnx_path: Path = DEFAULT_ONNX_PATH) -> None:
    """Verify arbitrary resolutions (640x360 & 360x640), GPU vs CPU parity, and real speeds."""
    print(f"=== SuperTokenRestorer Benchmark ({onnx_path.name}, {onnx_path.stat().st_size / 1024:.1f} KB) ===", flush=True)
    rng = np.random.default_rng(42)

    auto = SuperTokenRestorer(onnx_path, prefer_gpu=True)
    print(f"Auto-selected provider: {auto.provider} (device_id={auto.device_id}) -> {auto.provider_label}", flush=True)
    if auto.probe_ms:
        print("  Mini-probe 256x256:", {k: f"{v:.2f} ms" for k, v in auto.probe_ms.items()}, flush=True)

    cpu_restorer = SuperTokenRestorer(onnx_path, prefer_gpu=False)

    for label_res, (h, w) in [("Landscape 640x360", (360, 640)), ("Portrait 360x640", (640, 360))]:
        print(f"\n--- Risoluzione: {label_res} ({w}x{h}) ---", flush=True)
        frames = [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(15)]

        # CPU reference
        ref_cpu, st_cpu = cpu_restorer.restore_sequence(frames[:6], warmup=True)
        print(
            f"  CPU (ONNX)          : {st_cpu['ms_per_frame']:6.2f} ms/frame | {st_cpu['fps']:6.1f} FPS",
            flush=True,
        )

        # DirectML device_id=0 and device_id=1
        avail = ort.get_available_providers()
        if "DmlExecutionProvider" in avail:
            for dev_id in (0, 1):
                try:
                    gpu_r = SuperTokenRestorer(onnx_path, prefer_gpu=True, device_id=dev_id)
                    n_run = 15 if dev_id == 1 else 6
                    out_gpu, st_gpu = gpu_r.restore_sequence(frames[:n_run], warmup=True)
                    max_diff = max(
                        int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))
                        for a, b in zip(out_gpu[: len(ref_cpu)], ref_cpu)
                    )
                    mean_diff = float(
                        np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(out_gpu[: len(ref_cpu)], ref_cpu)])
                    )
                    print(
                        f"  DirectML dev_id={dev_id}   : {st_gpu['ms_per_frame']:6.2f} ms/frame | "
                        f"{st_gpu['fps']:6.1f} FPS | vs CPU max_diff={max_diff}, mean_diff={mean_diff:.4f} | {gpu_r.provider_label}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  DirectML dev_id={dev_id}   : ERRORE ({exc})", flush=True)


if __name__ == "__main__":
    _run_self_benchmark()
