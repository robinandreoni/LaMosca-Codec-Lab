#!/usr/bin/env python3
"""
LaMosca Lab — Il Giudice Imparziale (`eval_bdrate.py`) + Registro Anti-Allucinazione
====================================================================================
Standard scientifico rigoroso (livello MPEG/JVET/AOMedia/CVPR):
  - Calcola il vero **BD-Rate % di Bjøntegaard** con `PchipInterpolator` monotonico su `log(bpp)` vs `PSNR`/`SSIM`
    (valore NEGATIVO = meno bit del riferimento a parità di qualità = VITTORIA REALE!).
  - Confronta SEMPRE a parità di risoluzione e dichiara esplicitamente lo spazio colore (`4:2:0` vs `4:4:4` / `RGB`).
  - Riferimenti reali via FFmpeg 8.1:
      * STILL (1 frame): JPEG, JPEG XL (`libjxl`), HEVC-Intra 4:4:4 (`libx265`), AV1-Intra 4:4:4 (`libaom-av1`)
      * VIDEO: H.264 (`libx264`), H.265 (`libx265` 4:2:0 & 4:4:4), AV1 (`libsvtav1` 4:2:0),
               AV1 4:4:4 Screen (`libaom-av1`), H.266/VVC (`libvvenc` 4:2:0)
  - Salva tutti i risultati verificati in `lab/ledger.json` e rigenera `docs/LEADERBOARD.md`
    così né l'agente né l'utente perdono mai il filo tra gli esperimenti!
"""

from __future__ import annotations

import datetime
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "lab"
VQ_DIR = ROOT / "legacy_vq"
APP_DIR = ROOT / "lab"
ANCHORS_CACHE_PATH = LAB_DIR / "anchors_cache.json"
LEDGER_PATH = LAB_DIR / "ledger.json"
LEADERBOARD_PATH = ROOT / "docs" / "LEADERBOARD.md"

for _p in (str(VQ_DIR), str(APP_DIR), str(LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import os
import shutil

def _find_ffmpeg() -> str:
    ff = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")
    if not ff:
        raise FileNotFoundError("ffmpeg not found in PATH (set FFMPEG_PATH or install FFmpeg)")
    return ff
import pixel_duration_baseline as pdb  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Canonical Quality Metrics (RGB PSNR, Luma Y PSNR, Gaussian SSIM)
# ---------------------------------------------------------------------------

def eval_quality_bgr(orig_frames: Sequence[np.ndarray], rec_frames: Sequence[np.ndarray]) -> Dict[str, float]:
    """Exact canonical quality evaluator shared by ALL codecs and anchors."""
    n = min(len(orig_frames), len(rec_frames))
    if n == 0:
        raise ValueError("Empty frame list")
    se_rgb = 0.0
    se_y = 0.0
    n_rgb = 0
    n_y = 0
    ssims: List[float] = []
    for i in range(n):
        o_bgr = orig_frames[i]
        r_bgr = rec_frames[i]
        o_rgb = cv2.cvtColor(o_bgr, cv2.COLOR_BGR2RGB)
        r_rgb = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB)
        d = o_rgb.astype(np.float32) - r_rgb.astype(np.float32)
        se_rgb += float(np.sum(d * d))
        n_rgb += o_rgb.size

        o_y = cv2.cvtColor(o_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
        r_y = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
        dy = o_y - r_y
        se_y += float(np.sum(dy * dy))
        n_y += o_y.size

        ssims.append(float(pdb._frame_ssim_rgb(o_rgb, r_rgb)))

    mse_rgb = se_rgb / max(1, n_rgb)
    mse_y = se_y / max(1, n_y)
    psnr_rgb = 99.99 if mse_rgb <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse_rgb))
    psnr_y = 99.99 if mse_y <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse_y))
    return {
        "psnr_rgb": round(psnr_rgb, 4),
        "psnr_y": round(psnr_y, 4),
        "ssim": round(float(np.mean(ssims)), 5),
    }


# ---------------------------------------------------------------------------
# 2. Exact Monotonic Bjøntegaard Delta Rate (BD-Rate %, JVET/PCHIP standard)
# ---------------------------------------------------------------------------

def compute_bd_rate(
    anchor_points: Sequence[Dict[str, float]],
    test_points: Sequence[Dict[str, float]],
    metric: str = "psnr_rgb",
) -> Optional[float]:
    """
    Compute exact Bjøntegaard Delta Rate (%) of `test_points` relative to `anchor_points`.
    Each point needs `bpp` (>0) and `metric` (`psnr_rgb` or `ssim`).
    Returns percentage (e.g. -18.5 means test uses 18.5% LESS bitrate than anchor at equal quality;
    +35.0 means test uses 35.0% MORE bitrate). Returns `None` if curves have insufficient overlap.
    """
    def _clean(pts: Sequence[Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
        valid = sorted(
            [(float(p[metric]), float(p["bpp"])) for p in pts if p.get("bpp", 0) > 0 and np.isfinite(p.get(metric, np.nan))],
            key=lambda x: x[0],
        )
        # Ensure strictly increasing metric values for PCHIP
        xs: List[float] = []
        ys: List[float] = []
        for q, r in valid:
            if not xs or q > xs[-1] + 1e-6:
                xs.append(q)
                ys.append(np.log(r))
            else:
                # Keep lower bitrate if identical quality
                ys[-1] = min(ys[-1], np.log(r))
        return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)

    q1, lr1 = _clean(anchor_points)
    q2, lr2 = _clean(test_points)
    if q1.size < 2 or q2.size < 2:
        return None

    min_q = max(float(q1[0]), float(q2[0]))
    max_q = min(float(q1[-1]), float(q2[-1]))
    span_anchor = float(q1[-1] - q1[0])
    # Require meaningful overlap (at least 0.5 dB for PSNR or 0.005 for SSIM, or 15% of span)
    min_ov = 0.4 if "psnr" in metric else 0.003
    if max_q - min_q < min(min_ov, 0.15 * max(span_anchor, 1e-6)):
        return None

    p1 = PchipInterpolator(q1, lr1)
    p2 = PchipInterpolator(q2, lr2)
    grid = np.linspace(min_q, max_q, 1000)
    int1 = float(np.trapezoid(p1(grid), grid))
    int2 = float(np.trapezoid(p2(grid), grid))
    avg_diff = (int2 - int1) / (max_q - min_q)
    return round(float((np.exp(avg_diff) - 1.0) * 100.0), 2)


# ---------------------------------------------------------------------------
# 3. Canonical Datasets (Exact Same Pixels for ALL Experiments!)
# ---------------------------------------------------------------------------

def _read_video_frames(
    path: Path, start_sec: float, n_frames: int, target_w: int, target_h: int, force_portrait: bool = False
) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 24.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_sec * fps)))
    frames: List[np.ndarray] = []
    for _ in range(n_frames):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if force_portrait and fr.shape[1] > fr.shape[0]:
            fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
        if fr.shape[1] != target_w or fr.shape[0] != target_h:
            fr = cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        frames.append(fr)
    cap.release()
    return frames, fps


def _read_video_frame_crop43(
    path: Path, start_sec: float, target_w: int, target_h: int, force_portrait: bool = False
) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_sec * fps)))
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        raise RuntimeError(f"Cannot read frame at {start_sec}s from {path}")
    if force_portrait and fr.shape[1] > fr.shape[0]:
        fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
    h, w = fr.shape[:2]
    want_aspect = float(target_w) / float(target_h)
    cur_aspect = float(w) / float(h)
    if cur_aspect > want_aspect:
        nw = int(round(h * want_aspect))
        x0 = (w - nw) // 2
        fr = fr[:, x0 : x0 + nw]
    else:
        nh = int(round(w / want_aspect))
        y0 = (h - nh) // 2
        fr = fr[y0 : y0 + nh, :]
    return cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def get_hd_still_benchmarks() -> Dict[str, Dict[str, Any]]:
    """
    4 real higher-resolution benchmark photos (`512x384` / `384x512` = 196,608 px, 3.2x larger
    than the legacy 320x192 thumbnails, exact multiples of 64 -> supports 7-scale pyramids!):
      - `hd_meadow`: 4K UHD alpine lake + grass + mountains (dense natural textures)
      - `hd_portrait`: 4K UHD studio human portrait + smooth pastel backdrop (skin + gradients)
      - `hd_gym`: Real smartphone indoor photo with crisp text + white walls + people (384x512 upright!)
      - `hd_slide`: Crisp presentation slide + vector charts + PiP (UI/screen content)
    """
    import slide_generator as bm4

    meadow = _read_video_frame_crop43(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_uhd_meadow.mp4", 5.0, 512, 384)
    portrait = _read_video_frame_crop43(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_uhd_portrait.mp4", 2.0, 512, 384)
    gym = _read_video_frame_crop43(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_handheld_phone.mp4", 17.5, 384, 512, force_portrait=True)
    lec_all, _ = bm4.generate_lecture_pip_clip(n_frames=120, fps=24.0)
    slide = cv2.resize(lec_all[116], (512, 384), interpolation=cv2.INTER_AREA)

    return {
        "hd_meadow": {"label": "HD 4K Prato+Lago Alpino (512x384)", "frames": [meadow], "fps": 1.0},
        "hd_portrait": {"label": "HD 4K Ritratto Studio (512x384)", "frames": [portrait], "fps": 1.0},
        "hd_gym": {"label": "HD Smartphone Palestra+Testo (384x512)", "frames": [gym], "fps": 1.0},
        "hd_slide": {"label": "HD Slide Grafico+Testo (512x384)", "frames": [slide], "fps": 1.0},
    }


def get_still_benchmarks() -> Dict[str, Dict[str, Any]]:
    """
    3 canonical still images (256x192 / 256x256 / 320x180 -> fast for C3 & GS overfitting,
    diverse content: natural photo, handheld phone scene with text/faces, crisp UI/slide!).
    Using 320x192 (exact multiple of 32 and 16!) so C3, GS, VQ, AV1, JXL, HEVC align 100%!
    """
    import slide_generator as bm4

    w, h = 320, 192  # Exact multiple of 32 (61,440 px) -> blazingly fast for C3/GS research!
    photo_f, _ = _read_video_frames(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_hd_mountain.mp4", 1.0, 1, w, h)
    phone_f, _ = _read_video_frames(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_handheld_phone.mp4", 17.5, 1, 192, 320, force_portrait=True)
    lec_all, _ = bm4.generate_lecture_pip_clip(n_frames=120, fps=24.0)
    slide_f = [cv2.resize(lec_all[116], (w, h), interpolation=cv2.INTER_AREA)]

    return {
        "still_photo": {"label": "Still Natura/Montagna (320x192)", "frames": photo_f, "fps": 1.0},
        "still_phone": {"label": "Still Smartphone Palestra+Testo (192x320)", "frames": phone_f, "fps": 1.0},
        "still_screen": {"label": "Still Slide Grafico+Testo (320x192)", "frames": slide_f, "fps": 1.0},
    }


def get_video_benchmarks() -> Dict[str, Dict[str, Any]]:
    """
    Canonical video benchmarks:
      - `vid_lecture_640` (192f @ 640x360): Fair audit of v5.0 vs AV1 4:4:4 Screen, H.265 4:4:4, VVC!
      - `vid_phone_640` (150f @ 360x640): Fair audit of v5.0 on shaky camera vs AV1, H.265, VVC!
      - `vid_phone_mini` (12f @ 192x320): Fast canonical 12-frame clip for Exp A (C3) & Exp B (GS)!
      - `vid_future_mini` (12f @ 320x192): Fast canonical 12-frame animation clip for Exp A & Exp B!
    """
    import slide_generator as bm4

    lec_192, lec_fps = bm4.generate_lecture_pip_clip(n_frames=192, fps=24.0)
    ph_150, ph_fps = _read_video_frames(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_handheld_phone.mp4", 15.0, 150, 360, 640, force_portrait=True)
    ph_mini, _ = _read_video_frames(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_handheld_phone.mp4", 15.0, 12, 192, 320, force_portrait=True)
    fut_mini, fut_fps = _read_video_frames(Path(os.getenv("LAMOSCA_DATA_DIR", str(ROOT / "sample_media"))) / "sample_music_b.mp4", 31.0, 12, 320, 192, force_portrait=False)

    return {
        "vid_lecture_640": {"label": "Lezione 2 Slide + PiP (640x360, 192f)", "frames": lec_192, "fps": lec_fps},
        "vid_phone_640": {"label": "Smartphone Verticale (360x640, 150f)", "frames": ph_150, "fps": ph_fps},
        "vid_phone_mini": {"label": "Mini Smartphone (192x320, 12f)", "frames": ph_mini, "fps": ph_fps},
        "vid_future_mini": {"label": "Mini Future Animazione (320x192, 12f)", "frames": fut_mini, "fps": fut_fps},
    }


# ---------------------------------------------------------------------------
# 4. Reference Codec Runners (JPEG, JXL, x264, x265 420/444, AV1 420/444, VVC)
# ---------------------------------------------------------------------------

def _run_ffmpeg_video_point(
    frames_bgr: Sequence[np.ndarray],
    fps: float,
    encoder_args: List[str],
    out_ext: str,
) -> Dict[str, Any]:
    ff = _find_ffmpeg()
    h, w = frames_bgr[0].shape[:2]
    n = len(frames_bgr)
    with tempfile.TemporaryDirectory(prefix="lab_ref_") as tmp:
        out_path = Path(tmp) / f"enc{out_ext}"
        cmd_e = [
            ff, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", f"{fps:.4f}",
            "-i", "-",
            *encoder_args,
            "-an", str(out_path),
        ]
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd_e, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert p.stdin is not None
        for f in frames_bgr:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        err = p.stderr.read().decode("utf-8", errors="replace") if p.stderr else ""
        rc = p.wait()
        enc_sec = max(1e-6, time.perf_counter() - t0)
        if rc != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg anchor failed ({encoder_args}): {err}")
        n_bytes = out_path.stat().st_size

        t1 = time.perf_counter()
        raw_out = subprocess.check_output(
            [ff, "-v", "error", "-i", str(out_path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        )
        dec_sec = max(1e-6, time.perf_counter() - t1)
        fs = h * w * 3
        rec = [
            np.frombuffer(raw_out[i * fs : (i + 1) * fs], dtype=np.uint8).reshape(h, w, 3).copy()
            for i in range(min(n, len(raw_out) // fs))
        ]
        if len(rec) != n:
            raise RuntimeError(f"FFmpeg decoded {len(rec)}/{n} frames for {encoder_args} ({out_ext})")
        q = eval_quality_bgr(frames_bgr, rec)

    return {
        "bytes": int(n_bytes),
        "bpp": round((n_bytes * 8.0) / float(n * h * w), 6),
        "psnr_rgb": q["psnr_rgb"],
        "psnr_y": q["psnr_y"],
        "ssim": q["ssim"],
        "enc_fps": round(n / enc_sec, 2),
        "dec_fps": round(n / dec_sec, 2),
    }


def _run_jpeg_still_curve(frame_bgr: np.ndarray, qualities: Sequence[int]) -> List[Dict[str, Any]]:
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    pts = []
    for qv in qualities:
        buf = io.BytesIO()
        t0 = time.perf_counter()
        pil_im.save(buf, format="JPEG", quality=int(qv), subsampling=0)  # 4:4:4 JPEG!
        enc_s = max(1e-6, time.perf_counter() - t0)
        data = buf.getvalue()
        t1 = time.perf_counter()
        rec_rgb = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        dec_s = max(1e-6, time.perf_counter() - t1)
        q = eval_quality_bgr([frame_bgr], [cv2.cvtColor(rec_rgb, cv2.COLOR_RGB2BGR)])
        pts.append({
            "param": f"q={qv}",
            "bytes": len(data),
            "bpp": round((len(data) * 8.0) / (h * w), 6),
            "psnr_rgb": q["psnr_rgb"],
            "psnr_y": q["psnr_y"],
            "ssim": q["ssim"],
            "enc_fps": round(1.0 / enc_s, 1),
            "dec_fps": round(1.0 / dec_s, 1),
        })
    return pts


def _run_jxl_still_curve(frame_bgr: np.ndarray, distances: Sequence[float]) -> List[Dict[str, Any]]:
    ff = _find_ffmpeg()
    h, w = frame_bgr.shape[:2]
    pts = []
    for dist in distances:
        with tempfile.TemporaryDirectory(prefix="lab_jxl_") as tmp:
            out_jxl = Path(tmp) / "im.jxl"
            cmd = [
                ff, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-i", "-",
                "-c:v", "libjxl", "-distance", f"{dist}", "-effort", "7",
                str(out_jxl),
            ]
            t0 = time.perf_counter()
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert p.stdin is not None
            p.stdin.write(frame_bgr.tobytes())
            p.stdin.close()
            rc = p.wait()
            enc_s = max(1e-6, time.perf_counter() - t0)
            if rc != 0 or not out_jxl.exists():
                continue
            n_b = out_jxl.stat().st_size
            t1 = time.perf_counter()
            raw = subprocess.check_output([ff, "-v", "error", "-i", str(out_jxl), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
            dec_s = max(1e-6, time.perf_counter() - t1)
            rec = np.frombuffer(raw[: h * w * 3], dtype=np.uint8).reshape(h, w, 3).copy()
            q = eval_quality_bgr([frame_bgr], [rec])
            pts.append({
                "param": f"d={dist}",
                "bytes": n_b,
                "bpp": round((n_b * 8.0) / (h * w), 6),
                "psnr_rgb": q["psnr_rgb"],
                "psnr_y": q["psnr_y"],
                "ssim": q["ssim"],
                "enc_fps": round(1.0 / enc_s, 1),
                "dec_fps": round(1.0 / dec_s, 1),
            })
    return pts


def build_or_load_anchors(force_rebuild: bool = False) -> Dict[str, Any]:
    """Build and cache 4-point R-D anchor curves for all canonical still & video datasets (resumable!)."""
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Any] = (
        json.loads(ANCHORS_CACHE_PATH.read_text(encoding="utf-8"))
        if (ANCHORS_CACHE_PATH.exists() and not force_rebuild)
        else {"still": {}, "video": {}}
    )
    cache.setdefault("still", {})
    cache.setdefault("video", {})

    stills = {**get_still_benchmarks(), **get_hd_still_benchmarks()}
    vids = get_video_benchmarks()
    if (
        not force_rebuild
        and all(k in cache["still"] for k in stills)
        and all(k in cache["video"] for k in vids)
    ):
        return cache

    print("=== Costruzione Curve Anchor Imparziali (STILL 4:4:4) ===", flush=True)
    for sid, item in stills.items():
        if sid in cache["still"] and not force_rebuild:
            print(f"  [STILL] {sid} (cached OK)", flush=True)
            continue
        fr = item["frames"][0]
        h, w = fr.shape[:2]
        print(f"  [STILL] {sid} ({w}x{h})...", flush=True)
        entry: Dict[str, Any] = {"label": item["label"], "w": w, "h": h, "anchors": {}}
        entry["anchors"]["jpeg_444"] = _run_jpeg_still_curve(fr, [25, 50, 75, 90])
        entry["anchors"]["jxl_444"] = _run_jxl_still_curve(fr, [6.0, 3.0, 1.5, 0.7])
        entry["anchors"]["hevc_444"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point([fr], 1.0, ["-c:v", "libx265", "-crf", str(c), "-pix_fmt", "yuv444p", "-x265-params", "log-level=error"], ".mkv")}
            for c in (42, 34, 26, 18)
        ]
        entry["anchors"]["av1_444"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point([fr], 1.0, ["-c:v", "libaom-av1", "-crf", str(c), "-b:v", "0", "-cpu-used", "8", "-row-mt", "1", "-threads", "8", "-pix_fmt", "yuv444p", "-aom-params", "enable-intrabc=1:enable-palette=1"], ".mkv")}
            for c in (48, 38, 28, 20)
        ]
        cache["still"][sid] = entry
        ANCHORS_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    print("=== Costruzione Curve Anchor Imparziali (VIDEO 4:2:0 & 4:4:4 & VVC) ===", flush=True)
    for vid, item in vids.items():
        if vid in cache["video"] and not force_rebuild:
            print(f"  [VIDEO] {vid} (cached OK)", flush=True)
            continue
        frs = item["frames"]
        fps = item["fps"]
        h, w = frs[0].shape[:2]
        print(f"  [VIDEO] {vid} ({w}x{h}, {len(frs)}f)...", flush=True)
        entry = {"label": item["label"], "w": w, "h": h, "n_frames": len(frs), "fps": fps, "anchors": {}}
        print("    -> x264_420...", flush=True)
        entry["anchors"]["x264_420"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libx264", "-crf", str(c), "-preset", "medium", "-pix_fmt", "yuv420p"], ".mp4")}
            for c in (36, 30, 24, 18)
        ]
        print("    -> x265_420...", flush=True)
        entry["anchors"]["x265_420"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libx265", "-crf", str(c), "-preset", "fast", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error"], ".mkv")}
            for c in (38, 32, 26, 20)
        ]
        print("    -> x265_444...", flush=True)
        entry["anchors"]["x265_444"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libx265", "-crf", str(c), "-preset", "fast", "-pix_fmt", "yuv444p", "-x265-params", "log-level=error"], ".mkv")}
            for c in (38, 32, 26, 20)
        ]
        print("    -> av1_420 (SVT-AV1)...", flush=True)
        entry["anchors"]["av1_420"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libsvtav1", "-crf", str(c), "-preset", "8", "-pix_fmt", "yuv420p10le"], ".mkv")}
            for c in (46, 38, 30, 22)
        ]
        print("    -> av1_444_screen (libaom-av1 8-thread)...", flush=True)
        entry["anchors"]["av1_444_screen"] = [
            {"param": f"crf={c}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libaom-av1", "-crf", str(c), "-b:v", "0", "-cpu-used", "8", "-row-mt", "1", "-threads", "8", "-pix_fmt", "yuv444p", "-aom-params", "enable-intrabc=1:enable-palette=1:tune-content=screen"], ".mkv")}
            for c in (46, 38, 30, 22)
        ]
        if len(frs) <= 32:
            print("    -> vvc_420 (libvvenc 4-thread, .mp4)...", flush=True)
            try:
                entry["anchors"]["vvc_420"] = [
                    {"param": f"qp={q}", **_run_ffmpeg_video_point(frs, fps, ["-c:v", "libvvenc", "-qp", str(q), "-preset", "faster", "-threads", "4", "-pix_fmt", "yuv420p10le"], ".mp4")}
                    for q in (42, 36, 30, 24)
                ]
            except Exception as exc:
                print(f"    (VVC skip su {vid}: {exc})", flush=True)
        cache["video"][vid] = entry
        ANCHORS_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    ANCHORS_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Anchors salvati in {ANCHORS_CACHE_PATH}", flush=True)
    return cache


# ---------------------------------------------------------------------------
# 5. Anti-Hallucination Lab Ledger (`ledger.json` + `LEADERBOARD.md`)
# ---------------------------------------------------------------------------

def record_experiment(
    exp_id: str,
    name: str,
    track: str,
    domain: str,  # "still" or "video"
    dataset_id: str,
    color_space: str,
    rd_points: List[Dict[str, Any]],
    notes: str = "",
    verdict: str = "TESTING",
) -> Dict[str, Any]:
    """
    Record an experiment in `ledger.json`, automatically compute exact BD-Rate (%) against
    ALL canonical anchors of that dataset, and regenerate `LEADERBOARD.md`.
    """
    anchors_db = build_or_load_anchors()
    ds_anchors = anchors_db[domain][dataset_id]["anchors"]

    bd_psnr: Dict[str, Optional[float]] = {}
    bd_ssim: Dict[str, Optional[float]] = {}
    for aname, apts in ds_anchors.items():
        bd_psnr[aname] = compute_bd_rate(apts, rd_points, metric="psnr_rgb")
        bd_ssim[aname] = compute_bd_rate(apts, rd_points, metric="ssim")

    entry = {
        "exp_id": exp_id,
        "name": name,
        "track": track,
        "domain": domain,
        "dataset_id": dataset_id,
        "color_space": color_space,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "rd_points": rd_points,
        "bd_rate_psnr_pct": bd_psnr,
        "bd_rate_ssim_pct": bd_ssim,
        "notes": notes,
        "verdict": verdict,
    }

    ledger: Dict[str, Any] = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"experiments": []}
    # Upsert by (exp_id, dataset_id)
    exps = [e for e in ledger["experiments"] if not (e["exp_id"] == exp_id and e["dataset_id"] == dataset_id)]
    exps.append(entry)
    ledger["experiments"] = exps
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    regenerate_leaderboard(ledger)
    return entry


def regenerate_leaderboard(ledger: Dict[str, Any]) -> None:
    """Regenerate human-readable Markdown leaderboard directly from verified `ledger.json`."""
    lines = [
        "# LaMosca Lab — Leaderboard Imparziale (`BD-Rate %` di Bjøntegaard)",
        "",
        "> **Come leggere il `BD-Rate %`:** valore **NEGATIVO** (es. `-18%`) = il nostro codec usa **MENO byte** del riferimento a parità esatta di qualità (**VITTORIA**). Valore **POSITIVO** (es. `+45%`) = usa **PIÙ byte** del riferimento. `N/O` = curva qualità non sovrapposta.",
        "",
    ]

    for dom in ("still", "video"):
        subset = [e for e in ledger["experiments"] if e["domain"] == dom]
        if not subset:
            continue
        lines.append(f"## {dom.upper()} Benchmarks")
        lines.append("")
        if dom == "still":
            lines.append("| Exp ID | Metodo | Dataset | Colore | Range bpp / PSNR | vs JPEG 4:4:4 | vs HEVC 4:4:4 | vs AV1 4:4:4 | vs JXL 4:4:4 | Verdetto |")
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---|")
            for e in subset:
                pts = e["rd_points"]
                rng_s = f"{min(p['bpp'] for p in pts):.3f}–{max(p['bpp'] for p in pts):.3f} bpp / {min(p['psnr_rgb'] for p in pts):.1f}–{max(p['psnr_rgb'] for p in pts):.1f} dB"
                bd = e["bd_rate_psnr_pct"]
                fmt = lambda k: f"**{bd[k]:+.1f}%**" if (bd.get(k) is not None and bd[k] < 0) else (f"{bd[k]:+.1f}%" if bd.get(k) is not None else "N/O")
                lines.append(
                    f"| `{e['exp_id']}` | {e['name']} | `{e['dataset_id']}` | `{e['color_space']}` | {rng_s} | "
                    f"{fmt('jpeg_444')} | {fmt('hevc_444')} | {fmt('av1_444')} | {fmt('jxl_444')} | {e['verdict']} |"
                )
        else:
            lines.append("| Exp ID | Metodo | Dataset | Colore | Range bpp / PSNR | vs x264 | vs x265 420 | vs x265 444 | vs AV1 420 | vs AV1 444 Scr | vs VVC | Verdetto |")
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
            for e in subset:
                pts = e["rd_points"]
                rng_s = f"{min(p['bpp'] for p in pts):.3f}–{max(p['bpp'] for p in pts):.3f} bpp / {min(p['psnr_rgb'] for p in pts):.1f}–{max(p['psnr_rgb'] for p in pts):.1f} dB"
                bd = e["bd_rate_psnr_pct"]
                fmt = lambda k: f"**{bd[k]:+.1f}%**" if (bd.get(k) is not None and bd[k] < 0) else (f"{bd[k]:+.1f}%" if bd.get(k) is not None else "N/O")
                lines.append(
                    f"| `{e['exp_id']}` | {e['name']} | `{e['dataset_id']}` | `{e['color_space']}` | {rng_s} | "
                    f"{fmt('x264_420')} | {fmt('x265_420')} | {fmt('x265_444')} | {fmt('av1_420')} | {fmt('av1_444_screen')} | {fmt('vvc_420')} | {e['verdict']} |"
                )
        lines.append("")

    LEADERBOARD_PATH.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Audit Leale #0: Misura Oggettiva di `LaMosca-VQ v5.0` contro TUTTI gli Anchor
# ---------------------------------------------------------------------------

def run_fair_audit_v5() -> None:
    import lmvq_v5

    cb_path = VQ_DIR / "universal_codebook.npz"
    vids = get_video_benchmarks()
    print("\n=== AUDIT LEALE #0: LaMosca-VQ v5.0 sotto il Giudice Imparziale ===", flush=True)

    for vid in ("vid_lecture_640", "vid_phone_640"):
        item = vids[vid]
        frs = item["frames"]
        fps = item["fps"]
        h, w = frs[0].shape[:2]
        n = len(frs)
        pts = []
        with tempfile.TemporaryDirectory(prefix="audit_v5_") as tmp:
            for prof in ("compact", "balanced", "faithful"):
                out_f = Path(tmp) / f"{vid}_{prof}.lmvq5"
                diag = lmvq_v5.encode_frames_v5(frs, out_f, cb_path, profile=prof, fps=fps)
                dec = lmvq_v5.decode_lmvq_v5(out_f, cb_path)
                q = eval_quality_bgr(frs, dec["frames_bgr"])
                pts.append({
                    "param": prof,
                    "bytes": int(diag["video_bytes"]),
                    "bpp": round((diag["video_bytes"] * 8.0) / float(n * h * w), 6),
                    "psnr_rgb": q["psnr_rgb"],
                    "psnr_y": q["psnr_y"],
                    "ssim": q["ssim"],
                    "enc_fps": round(diag["encode_fps"], 2),
                    "dec_fps": round(dec["decode_fps"], 2),
                })
        cspace = "hybrid_444_bg" if vid == "vid_lecture_640" else "4:2:0"
        res = record_experiment(
            exp_id="E10_v5",
            name="LaMosca-VQ v5.0 (Baseline)",
            track="VQ-Baseline",
            domain="video",
            dataset_id=vid,
            color_space=cspace,
            rd_points=pts,
            notes="Audit imparziale BD-Rate contro x264, x265 420/444, AV1 420, AV1 444 Screen, VVC.",
            verdict="BASELINE_AUDITED",
        )
        print(f"  [{vid}] BD-Rate PSNR (%): {res['bd_rate_psnr_pct']}", flush=True)
        print(f"  [{vid}] BD-Rate SSIM (%): {res['bd_rate_ssim_pct']}", flush=True)


if __name__ == "__main__":
    build_or_load_anchors(force_rebuild=False)
    run_fair_audit_v5()
    print(f"\nLeaderboard rigenerata in {LEADERBOARD_PATH}", flush=True)
