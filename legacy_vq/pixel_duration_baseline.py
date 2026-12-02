"""
LaMosca-VQ — Baseline Empirica "Libreria Colori + Durata per singolo pixel"
===========================================================================
Implementa e misura l'idea originale di codifica temporale per singolo pixel
`(colore, durata_in_fotogrammi)` compressa con LZMA puro (zero codec video / zero FFmpeg):

1. `pixel_rle_lossless`:
   - 100.000% lossless (errore = 0, PSNR = inf, SSIM = 1.0)
   - Ogni pixel (y, x) emette una nuova coppia (RGB24, durata) solo quando cambia.
2. `pixel_rle_tolerant`:
   - Tolleranza percettiva `delta=8` su ciascun canale RGB (assorbe il rumore del sensore)
   - Palette universale a 15-bit RGB555 (32.768 colori, 2 byte per colore)
   - Errore strettamente limitato (confronto col colore ricostruito della run attiva -> zero drift).
"""

from __future__ import annotations

import lzma
import struct
import time
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Helper RGB555 (palette universale 15-bit: 32.768 colori)
# ---------------------------------------------------------------------------
def quantize_rgb555(rgb_u8: np.ndarray) -> np.ndarray:
    """Converte array (..., 3) uint8 RGB in indici palette 15-bit uint16."""
    r5 = (rgb_u8[..., 0].astype(np.uint16) >> 3) & 0x1F
    g5 = (rgb_u8[..., 1].astype(np.uint16) >> 3) & 0x1F
    b5 = (rgb_u8[..., 2].astype(np.uint16) >> 3) & 0x1F
    return (r5 << 10) | (g5 << 5) | b5


def dequantize_rgb555(c555: np.ndarray) -> np.ndarray:
    """Ricostruisce RGB uint8 (..., 3) da indici 15-bit RGB555 (0->0, 31->255)."""
    r5 = ((c555 >> 10) & 0x1F).astype(np.uint8)
    g5 = ((c555 >> 5) & 0x1F).astype(np.uint8)
    b5 = (c555 & 0x1F).astype(np.uint8)
    r = (r5 << 3) | (r5 >> 2)
    g = (g5 << 3) | (g5 >> 2)
    b = (b5 << 3) | (b5 >> 2)
    return np.stack([r, g, b], axis=-1)


# ---------------------------------------------------------------------------
# Metriche PSNR & SSIM (Wang et al. 2004 con finestra Gaussiana 11x11)
# ---------------------------------------------------------------------------
def _frame_ssim_rgb(orig_rgb: np.ndarray, recon_rgb: np.ndarray) -> float:
    """Calcola SSIM medio sui 3 canali RGB (finestra Gaussiana 11x11, sigma=1.5)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    x = orig_rgb.astype(np.float32)
    y = recon_rgb.astype(np.float32)

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-8)

    # Ritaglia il bordo 5px come da implementazione standard Wang et al.
    if ssim_map.shape[0] > 12 and ssim_map.shape[1] > 12:
        ssim_map = ssim_map[5:-5, 5:-5]
    return float(ssim_map.mean())


def _compute_sequence_quality(
    frames_rgb: list[np.ndarray],
    recon_rgb: list[np.ndarray],
) -> tuple[float, float]:
    """Calcola PSNR globale (dB) e SSIM medio su una sequenza di frame RGB."""
    total_se = 0.0
    total_vals = 0
    ssim_vals: list[float] = []

    for orig, rec in zip(frames_rgb, recon_rgb):
        diff = orig.astype(np.float32) - rec.astype(np.float32)
        total_se += float(np.sum(diff * diff))
        total_vals += orig.size
        ssim_vals.append(_frame_ssim_rgb(orig, rec))

    mse = total_se / max(1, total_vals)
    psnr_db = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse))
    mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else 1.0
    return psnr_db, mean_ssim


# ---------------------------------------------------------------------------
# 1. Codifica pixel+durata 100% lossless
# ---------------------------------------------------------------------------
def _run_pixel_rle_lossless(
    frames_rgb: list[np.ndarray],
    lzma_preset: int = 1,
    strip_rows: int = 64,
) -> dict:
    t0 = time.perf_counter()
    num_frames = len(frames_rgb)
    h, w = frames_rgb[0].shape[:2]
    raw_bytes = num_frames * h * w * 3
    dur_dtype = np.uint8 if num_frames <= 256 else np.uint16
    dur_width = 1 if dur_dtype == np.uint8 else 2

    r_chunks: list[np.ndarray] = []
    g_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []

    total_runs = 0
    total_static_transitions = 0
    total_transitions = (num_frames - 1) * h * w

    # Elaborazione a strisce orizzontali per mantenere bassa la RAM anche su 4K
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        p_s = (y1 - y0) * w

        # Impacchetta RGB24 in uint32 di shape (P_s, T) in ordine pixel-major
        block = np.empty((p_s, num_frames), dtype=np.uint32)
        for t, fr in enumerate(frames_rgb):
            s = fr[y0:y1].reshape(p_s, 3)
            block[:, t] = (
                (s[:, 0].astype(np.uint32) << 16)
                | (s[:, 1].astype(np.uint32) << 8)
                | s[:, 2].astype(np.uint32)
            )

        starts = np.ones((p_s, num_frames), dtype=bool)
        if num_frames > 1:
            same = block[:, 1:] == block[:, :-1]
            total_static_transitions += int(same.sum())
            starts[:, 1:] = ~same

        flat_starts = np.flatnonzero(starts.ravel())
        # Poiche starts[:, 0] e sempre True, le run non attraversano mai due pixel diversi
        durations = np.diff(np.append(flat_starts, p_s * num_frames))
        colors = block.ravel()[flat_starts]

        total_runs += len(colors)
        r_chunks.append(((colors >> 16) & 0xFF).astype(np.uint8))
        g_chunks.append(((colors >> 8) & 0xFF).astype(np.uint8))
        b_chunks.append((colors & 0xFF).astype(np.uint8))
        d_chunks.append((durations - 1).astype(dur_dtype))

    # Serializzazione flusso puro (header + R + G + B + durate) + compressione LZMA
    header = struct.pack("<HHBB", w, h, 0, dur_width) + struct.pack("<I", num_frames)
    payload = b"".join(
        [
            header,
            np.concatenate(r_chunks).tobytes(),
            np.concatenate(g_chunks).tobytes(),
            np.concatenate(b_chunks).tobytes(),
            np.concatenate(d_chunks).tobytes(),
        ]
    )
    compressed = lzma.compress(payload, preset=lzma_preset)
    comp_bytes = len(compressed)

    total_pixel_samples = num_frames * h * w
    avg_run_length = float(total_pixel_samples) / max(1, total_runs)
    pct_static = (
        100.0 * total_static_transitions / total_transitions
        if total_transitions > 0
        else 0.0
    )

    return {
        "avg_run_length": round(avg_run_length, 4),
        "pct_static_pixels": round(pct_static, 3),
        "num_runs": int(total_runs),
        "raw_bytes": int(raw_bytes),
        "uncompressed_rle_bytes": int(len(payload)),
        "compressed_bytes": int(comp_bytes),
        "ratio_vs_raw": round(raw_bytes / max(1, comp_bytes), 4),
        "bpp": round((comp_bytes * 8.0) / max(1, total_pixel_samples), 4),
        "psnr_db": float("inf"),
        "ssim": 1.0,
        "encode_time_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 2. Codifica pixel+durata con tolleranza delta=8 + palette 15-bit RGB555
# ---------------------------------------------------------------------------
def _run_pixel_rle_tolerant(
    frames_rgb: list[np.ndarray],
    delta: int = 8,
    lzma_preset: int = 1,
    strip_rows: int = 64,
) -> dict:
    t0 = time.perf_counter()
    num_frames = len(frames_rgb)
    h, w = frames_rgb[0].shape[:2]
    raw_bytes = num_frames * h * w * 3
    dur_dtype = np.uint8 if num_frames <= 256 else np.uint16
    dur_width = 1 if dur_dtype == np.uint8 else 2

    c_hi_chunks: list[np.ndarray] = []
    c_lo_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []

    recon_frames = [np.empty((h, w, 3), dtype=np.uint8) for _ in range(num_frames)]

    total_runs = 0
    total_static_transitions = 0
    total_transitions = (num_frames - 1) * h * w

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        sh = y1 - y0
        p_s = sh * w

        starts = np.zeros((p_s, num_frames), dtype=bool)
        run_c555 = np.empty((p_s, num_frames), dtype=np.uint16)

        # Frame 0: inizializza ogni pixel con il colore RGB555 quantizzato
        f0 = frames_rgb[0][y0:y1].reshape(p_s, 3)
        c0 = quantize_rgb555(f0)
        ref_rgb_u8 = dequantize_rgb555(c0)
        ref_rgb = ref_rgb_u8.astype(np.int16)

        starts[:, 0] = True
        run_c555[:, 0] = c0
        recon_frames[0][y0:y1] = ref_rgb_u8.reshape(sh, w, 3)

        # Frame 1..T-1: mantieni la run attiva finche |cur - ref_rgb555| <= delta su R,G,B
        for t in range(1, num_frames):
            ft = frames_rgb[t][y0:y1].reshape(p_s, 3)
            diff = np.abs(ft.astype(np.int16) - ref_rgb)
            changed = (diff[:, 0] > delta) | (diff[:, 1] > delta) | (diff[:, 2] > delta)
            total_static_transitions += int(p_s - int(changed.sum()))
            starts[:, t] = changed

            if np.any(changed):
                new_c = quantize_rgb555(ft[changed])
                run_c555[changed, t] = new_c
                new_u8 = dequantize_rgb555(new_c)
                ref_rgb_u8[changed] = new_u8
                ref_rgb[changed] = new_u8.astype(np.int16)

            recon_frames[t][y0:y1] = ref_rgb_u8.reshape(sh, w, 3)

        flat_starts = np.flatnonzero(starts.ravel())
        durations = np.diff(np.append(flat_starts, p_s * num_frames))
        colors555 = run_c555.ravel()[flat_starts]

        total_runs += len(colors555)
        # Separazione byte alto / byte basso dei codici RGB555 per compressione LZMA pulita
        c_hi_chunks.append(((colors555 >> 8) & 0xFF).astype(np.uint8))
        c_lo_chunks.append((colors555 & 0xFF).astype(np.uint8))
        d_chunks.append((durations - 1).astype(dur_dtype))

    header = struct.pack("<HHBB", w, h, 1, dur_width) + struct.pack("<IB", num_frames, delta)
    payload = b"".join(
        [
            header,
            np.concatenate(c_hi_chunks).tobytes(),
            np.concatenate(c_lo_chunks).tobytes(),
            np.concatenate(d_chunks).tobytes(),
        ]
    )
    compressed = lzma.compress(payload, preset=lzma_preset)
    comp_bytes = len(compressed)

    psnr_db, ssim_val = _compute_sequence_quality(frames_rgb, recon_frames)

    total_pixel_samples = num_frames * h * w
    avg_run_length = float(total_pixel_samples) / max(1, total_runs)
    pct_static = (
        100.0 * total_static_transitions / total_transitions
        if total_transitions > 0
        else 0.0
    )

    return {
        "delta": int(delta),
        "palette_bits": 15,
        "avg_run_length": round(avg_run_length, 4),
        "pct_static_pixels": round(pct_static, 3),
        "num_runs": int(total_runs),
        "raw_bytes": int(raw_bytes),
        "uncompressed_rle_bytes": int(len(payload)),
        "compressed_bytes": int(comp_bytes),
        "ratio_vs_raw": round(raw_bytes / max(1, comp_bytes), 4),
        "bpp": round((comp_bytes * 8.0) / max(1, total_pixel_samples), 4),
        "psnr_db": round(psnr_db, 3) if np.isfinite(psnr_db) else float("inf"),
        "ssim": round(ssim_val, 5),
        "encode_time_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# API pubblica riutilizzabile
# ---------------------------------------------------------------------------
def benchmark_pixel_duration(
    frames_bgr: list[np.ndarray],
    delta: int = 8,
    lzma_preset: int = 1,
) -> dict:
    """
    Testa l'idea '1 numero per pixel + Durata temporale' su una sequenza di frame BGR.

    Parametri:
        frames_bgr: lista di frame uint8 di shape (H, W, 3) in ordine BGR (OpenCV).
        delta: tolleranza per canale RGB per la modalita `pixel_rle_tolerant` (default 8).
        lzma_preset: livello di compressione LZMA (default 1, ottimo compromesso velocita/rapporto).

    Ritorna:
        dizionario con metadati + `pixel_rle_lossless` e `pixel_rle_tolerant`.
    """
    if not frames_bgr:
        raise ValueError("frames_bgr non puo essere vuoto.")

    h, w = frames_bgr[0].shape[:2]
    frames_rgb: list[np.ndarray] = []
    for i, fr in enumerate(frames_bgr):
        if fr.shape[:2] != (h, w) or fr.ndim != 3 or fr.shape[2] != 3:
            raise ValueError(f"Frame {i} ha shape {fr.shape}, atteso ({h}, {w}, 3).")
        frames_rgb.append(np.ascontiguousarray(fr[..., ::-1], dtype=np.uint8))

    lossless_res = _run_pixel_rle_lossless(frames_rgb, lzma_preset=lzma_preset)
    tolerant_res = _run_pixel_rle_tolerant(frames_rgb, delta=delta, lzma_preset=lzma_preset)

    return {
        "num_frames": len(frames_rgb),
        "height": int(h),
        "width": int(w),
        "raw_bytes": int(len(frames_rgb) * h * w * 3),
        "pixel_rle_lossless": lossless_res,
        "pixel_rle_tolerant": tolerant_res,
    }


# ---------------------------------------------------------------------------
# Smoke-test CLI su 10 frame reali di un video di training
# ---------------------------------------------------------------------------
def _smoke_test(video_path: Path, n_frames: int = 10, max_width: int | None = None) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = min(max(0, total // 4), max(0, total - n_frames))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    frames: list[np.ndarray] = []
    for _ in range(n_frames):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if max_width is not None and fr.shape[1] > max_width:
            scale = max_width / fr.shape[1]
            fr = cv2.resize(
                fr,
                (max_width, int(round(fr.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        frames.append(fr)
    cap.release()

    print(
        f"Smoke-test pixel_duration_baseline su {video_path.name} "
        f"({len(frames)} frame, {frames[0].shape[1]}x{frames[0].shape[0]})..."
    )
    res = benchmark_pixel_duration(frames)
    for mode in ("pixel_rle_lossless", "pixel_rle_tolerant"):
        m = res[mode]
        print(f"\n[{mode}]")
        for k, v in m.items():
            print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    default_vid = Path(r"<REPO_ROOT>\sample_hd_mountain.mp4")
    _smoke_test(default_vid, n_frames=10, max_width=None)
