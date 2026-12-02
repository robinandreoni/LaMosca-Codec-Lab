#!/usr/bin/env python3
"""
LaMosca-VQ (LMVQ) v5.0 — Multi-Background + Screen Tools (IBC & Palette) + Contextual rANS
==========================================================================================
100% Proprietary Video Codec (Pure Python / NumPy / PyTorch) — ZERO FFmpeg for video
compression or decompression! 100% Bit-Exact Encoder == Decoder (`max_abs_diff == 0`).

Upgrades over v4.0:
  1. Automatic Multi-Background Cache (`MULTI_BG`, up to 4 distinct slides / static scenes):
     - Fast 40x24 thumbnail clustering separates multiple slides/camera scenes automatically.
     - Per-cluster temporal median erases moving pointers, popups, and passing people.
     - 1 byte/frame (`STREAM_FRAME_BG_SLOT`) directs all `BG_COPY` blocks in frame `t` to the
       matching background slot with ZERO extra bits per block!
  2. Screen-Aware Ultra-Crisp Background Codec (`FLAT`, causal `IBC`, `PAL2`, `PAL4`, `DCT-48`):
     - Keeps slide text, code, UI, and OSD razor-sharp (40-50+ dB!).
     - Automatically detects screen content (`bg_screen_mode`) and disables blurry deblocking
       when crisp palette/IBC text is present.
  3. Adaptive Scene Mini-Dictionary sizing:
     - Uses compact 32-64 scene atoms when `MULTI_BG` already handles the static background,
       saving ~9 KB on compact lecture/surveillance files while keeping full 256 atoms on camera video.
  4. True Contextual 32-bit `rANS` Entropy Coding (`rans_coder.py`):
     - Competes Order-1 / Order-0 `rANS` vs `LZMA2` on every stream and picks the strictly smallest!
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lmvq_codec import (  # noqa: E402
    BLOCK_SIZE,
    FOOTER_STRUCT,
    HEADER_STRUCT,
    MV_SEARCH_RADIUS,
    STREAM_HDR_STRUCT,
    UniversalCodebook,
    blocks_to_plane,
    build_gain_lut,
    delta_decode_u8,
    delta_encode_u8,
    plane_to_blocks,
    ycrcb_420_to_bgr,
)
from lmvq_v2 import build_halfpel_padded_planes, dequantize_scene_dict  # noqa: E402
from lmvq_v3 import (  # noqa: E402
    AUDIO_CODEC_ID_TO_NAME,
    AUDIO_CODEC_NAME_TO_ID,
    AUDIO_CODEC_NONE,
    _round_half_away_div2,
    bgr_to_ycrcb_420_v3,
    export_decoded_mp4,
    extract_audio_from_video,
    pad_dimensions_32,
    train_scene_dictionary_v3,
)
from lmvq_v4 import (  # noqa: E402
    FTYPE_B,
    FTYPE_I,
    FTYPE_P,
    K_CDCT,
    PROFILES_V4,
    PROFILE_V4_BY_ID,
    ProfileConfigV4,
    QT_BG_COPY,
    QT_BI_AVG,
    QT_GLOBAL,
    QT_HOLD_NEXT,
    QT_HOLD_PREV,
    QT_SHIFT_BI,
    QT_SHIFT_BWD,
    QT_SHIFT_FWD,
    QT_SPLIT,
    T64_DCT,
    Y8_BG_COPY,
    Y8_BG_RES_DCT,
    Y8_BI_AVG,
    Y8_GLOBAL,
    Y8_GLOBAL_RES_DCT,
    Y8_GLOBAL_RES_S,
    Y8_GLOBAL_RES_U,
    Y8_HOLD_NEXT,
    Y8_HOLD_PREV,
    Y8_INTRA_DCT,
    Y8_INTRA_FLAT,
    Y8_INTRA_SCENE,
    Y8_INTRA_UNIV_S1,
    Y8_SHIFT_BI,
    Y8_SHIFT_BI_RES_DCT,
    Y8_SHIFT_BWD,
    Y8_SHIFT_BWD_RES_DCT,
    Y8_SHIFT_FWD,
    Y8_SHIFT_FWD_RES_DCT,
    Y8_SHIFT_FWD_RES_S,
    Y8_SHIFT_FWD_RES_U,
    ZZ_IDX,
    _T64_ZZ_CACHE,
    _encode_chroma_plane_v4,
    _encode_y_frame_v4,
    build_coding_schedule,
    dct_dequantize_blocks,
    dct_quantize_blocks,
    derive_chroma_mvs_v4,
    reconstruct_chroma_plane_v4,
    reconstruct_y_plane_v4,
    render_v4_overlay,
)
from rans_coder import (  # noqa: E402
    decode_palette2_blocks,
    decode_palette4_blocks,
    encode_palette_blocks,
    search_ibc_frame,
    smart_entropy_compress,
    smart_entropy_decompress,
)

# Register 48-band high-fidelity BG DCT basis into shared cache
if 48 not in _T64_ZZ_CACHE:
    _b48 = np.ascontiguousarray(T64_DCT[ZZ_IDX[:48]], dtype=np.float32)
    _T64_ZZ_CACHE[48] = (np.ascontiguousarray(_b48.T, dtype=np.float32), _b48)

# ---------------------------------------------------------------------------
# Constants & Container Layout (.lmvq5 v5.0)
# ---------------------------------------------------------------------------

LMVQ5_MAGIC = b"LMV5"
LMVQ5_VERSION = 5

FLAG_V5_MULTI_BG = 1 << 0
FLAG_V5_BFRAMES = 1 << 1
FLAG_V5_HYBRID_DCT = 1 << 2
FLAG_V5_SCENE_DICT = 1 << 3
FLAG_V5_DEBLOCK = 1 << 4
FLAG_V5_HAS_AUDIO = 1 << 5
FLAG_V5_SCREEN_MODE = 1 << 6

# Background 8x8 tile modes (v5 screen-aware BG codec)
BG_MODE_FLAT = 0
BG_MODE_IBC = 1
BG_MODE_PAL2 = 2
BG_MODE_PAL4 = 3
BG_MODE_DCT = 4

# High-fidelity BG DCT bands (Y=48, Chroma=24)
K_BG5_Y_DCT = 48
K_BG5_C_DCT = 24

# Stream IDs (24 streams)
S5_MULTI_BG = 0
S5_FRAME_BG_SLOT = 1
S5_Q32_MODES = 2
S5_Q16_MODES = 3
S5_Y8_MODES = 4
S5_GLOBAL_MV = 5
S5_LOCAL_MVS = 6
S5_Y_MEANS = 7
S5_Y_GAINS1 = 8
S5_Y_ID1_LO = 9
S5_Y_ID1_HI = 10
S5_Y_SCENE_ID = 11
S5_Y_GAINS2 = 12
S5_Y_ID2_LO = 13
S5_Y_ID2_HI = 14
S5_Y_DCT_COEFFS = 15
S5_C_MODES = 16
S5_C_MEANS = 17
S5_C_GAINS1 = 18
S5_C_ID1_LO = 19
S5_C_ID1_HI = 20
S5_C_DCT_COEFFS = 21
S5_SCENE_DICT = 22
S5_AUDIO = 23
NUM_STREAMS_V5 = 24

STREAM_V5_META: List[Tuple[str, str]] = [
    ("multi_bg", "generic"),
    ("frame_bg_slot", "modes"),
    ("q32_modes", "modes"),
    ("q16_modes", "modes"),
    ("y8_modes", "modes"),
    ("global_mv", "mv"),
    ("local_mvs", "mv"),
    ("y_means", "generic"),
    ("y_gains1", "generic"),
    ("y_id1_lo", "generic"),
    ("y_id1_hi", "small_enum"),
    ("y_scene_id", "generic"),
    ("y_gains2", "generic"),
    ("y_id2_lo", "generic"),
    ("y_id2_hi", "small_enum"),
    ("y_dct_coeffs", "dct_band"),
    ("c_modes", "modes"),
    ("c_means", "generic"),
    ("c_gains1", "generic"),
    ("c_id1_lo", "generic"),
    ("c_id1_hi", "small_enum"),
    ("c_dct_coeffs", "dct_band"),
    ("scene_dict", "generic"),
    ("audio", "raw"),
]


# ---------------------------------------------------------------------------
# 1. Screen-Aware Ultra-Crisp Background Plane Codec (FLAT + IBC + PAL2/4 + DCT)
# ---------------------------------------------------------------------------

def _encode_bg_plane_v5(
    plane_f32: np.ndarray,
    k_dct: int,
    q_step: float,
    lam_bg: float,
    enable_screen_tools: bool = True,
) -> Tuple[bytes, np.ndarray, Dict[str, int]]:
    """
    Encode a single cached BG plane (Y, Cr, or Cb) with RDO competition between:
      - `BG_MODE_FLAT`: 1B mean
      - `BG_MODE_IBC`: exact causal Intra Block Copy (1..4095 tile offset, verified bit-exact!)
      - `BG_MODE_PAL2`: 2-color 1-bpp palette (razor-sharp crisp text/code!)
      - `BG_MODE_PAL4`: 4-color 2-bpp palette (crisp anti-aliased text/UI!)
      - `BG_MODE_DCT`: high-fidelity sparse DCT (silky photographic textures!)

    Returns `(payload_bytes, rec_plane_u8, mode_counts)`.
    """
    h, w = plane_f32.shape
    ny, nx = h // 8, w // 8
    plane_u8 = np.clip(np.rint(plane_f32), 0.0, 255.0).astype(np.uint8)
    blocks_u8 = plane_to_blocks(plane_u8)
    blocks_f = blocks_u8.astype(np.float32)
    n_blk = int(blocks_u8.shape[0])

    # 1. FLAT candidate
    means_u8 = np.clip(np.rint(blocks_f.mean(axis=1)), 0.0, 255.0).astype(np.uint8)
    means_f = means_u8.astype(np.float32)
    res_flat = blocks_f - means_f[:, None]
    mse_flat = np.mean(res_flat * res_flat, axis=1)
    cost_flat = mse_flat + np.float32(lam_bg * 5.0)

    # 2. DCT candidate
    q_dct, rec_ac, nnz = dct_quantize_blocks(res_flat, k_dct, q_step)
    rec_dct_u8 = np.clip(np.rint(means_f[:, None] + rec_ac), 0.0, 255.0).astype(np.uint8)
    err_dct = blocks_f - rec_dct_u8.astype(np.float32)
    mse_dct = np.mean(err_dct * err_dct, axis=1)
    cost_dct = mse_dct + np.float32(lam_bg) * (np.float32(6.0) + np.float32(3.6) * nnz)

    # Start with best of FLAT vs DCT (runner-up fallback for IBC)
    best_mode = np.where((cost_dct < cost_flat) & (nnz > 0), BG_MODE_DCT, BG_MODE_FLAT).astype(np.uint8)
    best_cost = np.where(best_mode == BG_MODE_DCT, cost_dct, cost_flat)

    pal2_col = pal2_bits = pal4_col = pal4_bits = None
    rec_pal2 = rec_pal4 = None
    ibc_deltas = np.zeros(n_blk, dtype=np.uint16)

    if enable_screen_tools:
        # 3. PAL2 & PAL4 candidates (only need to compute on non-trivial blocks, fast vectorized!)
        pal = encode_palette_blocks(blocks_u8)
        pal2_col, pal2_bits, rec_pal2 = pal["pal2_colors"], pal["pal2_bits"], pal["rec2"]
        pal4_col, pal4_bits, rec_pal4 = pal["pal4_colors"], pal["pal4_bits"], pal["rec4"]

        cost_pal2 = pal["mse2"] + np.float32(lam_bg * 20.0)
        cost_pal4 = pal["mse4"] + np.float32(lam_bg * 40.0)

        take_p2 = cost_pal2 < best_cost
        best_mode = np.where(take_p2, BG_MODE_PAL2, best_mode)
        best_cost = np.where(take_p2, cost_pal2, best_cost)

        take_p4 = cost_pal4 < best_cost
        best_mode = np.where(take_p4, BG_MODE_PAL4, best_mode)
        best_cost = np.where(take_p4, cost_pal4, best_cost)

        # Keep non-IBC fallback mode & cost
        fallback_mode = best_mode.copy()
        fallback_cost = best_cost.copy()

        # 4. Causal IBC candidate
        cand_deltas, cand_mse, _ = search_ibc_frame(plane_u8, max_delta=4095, min_std=3.0)
        cand_cost = cand_mse + np.float32(lam_bg * 11.5)
        want_ibc = (cand_deltas >= 1) & (cand_cost < fallback_cost)

        # Build exact raster-order reconstruction (verifying IBC against ALREADY-RECONSTRUCTED tiles -> 100% bit-exact!)
        rec_blocks = np.empty((n_blk, 64), dtype=np.uint8)
        # Pre-populate non-IBC reconstructions vectorized
        rec_blocks[fallback_mode == BG_MODE_FLAT] = means_u8[fallback_mode == BG_MODE_FLAT, None]
        rec_blocks[fallback_mode == BG_MODE_DCT] = rec_dct_u8[fallback_mode == BG_MODE_DCT]
        rec_blocks[fallback_mode == BG_MODE_PAL2] = rec_pal2[fallback_mode == BG_MODE_PAL2]
        rec_blocks[fallback_mode == BG_MODE_PAL4] = rec_pal4[fallback_mode == BG_MODE_PAL4]

        ibc_indices = np.flatnonzero(want_ibc)
        for i in ibc_indices.tolist():
            d = int(cand_deltas[i])
            src_blk = rec_blocks[i - d]
            diff_i = blocks_f[i] - src_blk.astype(np.float32)
            real_mse = float(np.mean(diff_i * diff_i))
            if real_mse + lam_bg * 11.5 < float(fallback_cost[i]):
                best_mode[i] = BG_MODE_IBC
                ibc_deltas[i] = d
                rec_blocks[i] = src_blk
            else:
                best_mode[i] = fallback_mode[i]
    else:
        rec_blocks = np.empty((n_blk, 64), dtype=np.uint8)
        rec_blocks[best_mode == BG_MODE_FLAT] = means_u8[best_mode == BG_MODE_FLAT, None]
        rec_blocks[best_mode == BG_MODE_DCT] = rec_dct_u8[best_mode == BG_MODE_DCT]

    # Pack sub-streams with smart_entropy_compress (rANS vs LZMA2!)
    m_flat_dct = (best_mode == BG_MODE_FLAT) | (best_mode == BG_MODE_DCT)
    m_ibc = best_mode == BG_MODE_IBC
    m_p2 = best_mode == BG_MODE_PAL2
    m_p4 = best_mode == BG_MODE_PAL4
    m_dct = best_mode == BG_MODE_DCT

    sub_raws: List[Tuple[bytes, str]] = [
        (best_mode.tobytes(), "modes"),
        (delta_encode_u8(means_u8[m_flat_dct]).tobytes() if np.any(m_flat_dct) else b"", "generic"),
        ((ibc_deltas[m_ibc] & 0xFF).astype(np.uint8).tobytes() if np.any(m_ibc) else b"", "generic"),
        (((ibc_deltas[m_ibc] >> 8) & 0xFF).astype(np.uint8).tobytes() if np.any(m_ibc) else b"", "small_enum"),
        (pal2_col[m_p2].tobytes() if (pal2_col is not None and np.any(m_p2)) else b"", "generic"),
        (pal2_bits[m_p2].tobytes() if (pal2_bits is not None and np.any(m_p2)) else b"", "palette_idx"),
        (pal4_col[m_p4].tobytes() if (pal4_col is not None and np.any(m_p4)) else b"", "generic"),
        (pal4_bits[m_p4].tobytes() if (pal4_bits is not None and np.any(m_p4)) else b"", "palette_idx"),
        (np.ascontiguousarray(q_dct[m_dct].T).tobytes() if np.any(m_dct) else b"", "dct_band"),
    ]

    parts = [struct.pack("<II", n_blk, k_dct)]
    for rb, kind in sub_raws:
        cb, _ = smart_entropy_compress(rb, kind=kind)
        parts.append(struct.pack("<II", len(rb), len(cb)))
        if cb:
            parts.append(cb)

    rec_plane_u8 = blocks_to_plane(rec_blocks, ny, nx).astype(np.uint8)
    counts = {
        "flat": int(np.sum(best_mode == BG_MODE_FLAT)),
        "ibc": int(np.sum(m_ibc)),
        "pal2": int(np.sum(m_p2)),
        "pal4": int(np.sum(m_p4)),
        "dct": int(np.sum(m_dct)),
    }
    return b"".join(parts), rec_plane_u8, counts


def _decode_bg_plane_v5(
    buf: bytes, offset: int, ny: int, nx: int, q_step: float
) -> Tuple[np.ndarray, int]:
    """100% bit-exact inverse of `_encode_bg_plane_v5`."""
    n_blk, k_dct = struct.unpack_from("<II", buf, offset)
    offset += 8
    if n_blk != ny * nx:
        raise ValueError(f"BG v5 block count mismatch: {n_blk} != {ny * nx}")

    subs: List[bytes] = []
    for _ in range(9):
        rlen, clen = struct.unpack_from("<II", buf, offset)
        offset += 8
        cb = buf[offset : offset + clen]
        offset += clen
        subs.append(smart_entropy_decompress(cb, rlen))

    modes = np.frombuffer(subs[0], dtype=np.uint8)
    m_flat_dct = (modes == BG_MODE_FLAT) | (modes == BG_MODE_DCT)
    m_ibc = modes == BG_MODE_IBC
    m_p2 = modes == BG_MODE_PAL2
    m_p4 = modes == BG_MODE_PAL4
    m_dct = modes == BG_MODE_DCT

    rec_blocks = np.zeros((n_blk, 64), dtype=np.uint8)

    if np.any(m_flat_dct):
        means_u8 = delta_decode_u8(np.frombuffer(subs[1], dtype=np.uint8))
        means_full = np.zeros(n_blk, dtype=np.uint8)
        means_full[m_flat_dct] = means_u8
        m_flat_only = modes == BG_MODE_FLAT
        rec_blocks[m_flat_only] = means_full[m_flat_only, None]
        if np.any(m_dct):
            n_d = int(np.sum(m_dct))
            dct_q = np.ascontiguousarray(
                np.frombuffer(subs[8], dtype=np.int8).reshape(k_dct, n_d).T
            )
            ac_rec = dct_dequantize_blocks(dct_q, k_dct, q_step)
            rec_blocks[m_dct] = np.clip(
                np.rint(means_full[m_dct].astype(np.float32)[:, None] + ac_rec), 0.0, 255.0
            ).astype(np.uint8)

    if np.any(m_p2):
        n_p2 = int(np.sum(m_p2))
        p2c = np.frombuffer(subs[4], dtype=np.uint8).reshape(n_p2, 2)
        p2b = np.frombuffer(subs[5], dtype=np.uint8).reshape(n_p2, 8)
        rec_blocks[m_p2] = decode_palette2_blocks(p2c, p2b)

    if np.any(m_p4):
        n_p4 = int(np.sum(m_p4))
        p4c = np.frombuffer(subs[6], dtype=np.uint8).reshape(n_p4, 4)
        p4b = np.frombuffer(subs[7], dtype=np.uint8).reshape(n_p4, 16)
        rec_blocks[m_p4] = decode_palette4_blocks(p4c, p4b)

    # Apply causal IBC in strict raster order (bit-exact!)
    if np.any(m_ibc):
        d_lo = np.frombuffer(subs[2], dtype=np.uint8).astype(np.uint16)
        d_hi = np.frombuffer(subs[3], dtype=np.uint8).astype(np.uint16)
        deltas = d_lo | (d_hi << 8)
        ibc_idx = np.flatnonzero(m_ibc)
        for k_pos, i in enumerate(ibc_idx.tolist()):
            rec_blocks[i] = rec_blocks[i - int(deltas[k_pos])]

    plane_u8 = blocks_to_plane(rec_blocks, ny, nx).astype(np.uint8)
    return plane_u8, offset


# ---------------------------------------------------------------------------
# 2. Automatic Multi-Background Detection & Cache Builder (`0..4` Slots)
# ---------------------------------------------------------------------------

def _bg_q_steps_v5(profile: ProfileConfigV4) -> Tuple[float, float, float]:
    """Fine high-fidelity quantization steps for persistent BG slots (amortized across many frames!)."""
    if profile.name == "compact":
        return 4.0, 4.5, 0.50
    if profile.name == "balanced":
        return 2.5, 3.0, 0.22
    return 1.5, 2.0, 0.10


def detect_and_build_multi_bg(
    frames_bgr: Sequence[np.ndarray],
    y_frames: Sequence[np.ndarray],
    cr_frames: Sequence[np.ndarray],
    cb_frames: Sequence[np.ndarray],
    profile: ProfileConfigV4,
    max_bg_slots: int = 4,
    enable_screen_tools: bool = True,
) -> Dict[str, Any]:
    """
    Cluster clip frames by 40x24 thumbnails -> find up to `max_bg_slots` distinct static
    scenes/slides -> build clean temporal-median backgrounds -> encode with screen-aware v5 codec.
    When screen content is detected (`bg_screen_mode=True`), stores cached slide chroma at full
    4:4:4 resolution (eliminating 4:2:0 text color blur for only ~5 KB/slide!).
    Returns 0 slots (0 bytes overhead!) on shaky handheld / continuously moving video.
    """
    n_frames = len(y_frames)
    empty = {
        "bg_slots_count": 0,
        "multi_bg_payload": b"",
        "bg_y_list": [],
        "bg_cr_list": [],
        "bg_cb_list": [],
        "bg_cr444_list": [],
        "bg_cb444_list": [],
        "frame_bg_slot": np.full(n_frames, 255, dtype=np.uint8),
        "bg_screen_mode": False,
        "screen_tool_pct": {"ibc_bg_pct": 0.0, "pal2_pct": 0.0, "pal4_pct": 0.0},
        "bg_coverage_est": 0.0,
    }
    if n_frames < 8 or max_bg_slots <= 0:
        return empty

    # 1. Fast 40x24 thumbnails for scene clustering
    thumbs = np.stack(
        [cv2.resize(y, (40, 24), interpolation=cv2.INTER_AREA) for y in y_frames],
        axis=0,
    ).astype(np.float32)

    clusters: List[List[int]] = []
    centroids: List[np.ndarray] = []
    for t in range(n_frames):
        th = thumbs[t]
        best_c = -1
        best_mad = 1e9
        for ci, cent in enumerate(centroids):
            mad = float(np.mean(np.abs(th - cent)))
            if mad < best_mad:
                best_mad = mad
                best_c = ci
        if best_c >= 0 and best_mad < 5.5:
            clusters[best_c].append(t)
            k = len(clusters[best_c])
            centroids[best_c] = centroids[best_c] + (th - centroids[best_c]) / float(k)
        else:
            clusters.append([t])
            centroids.append(th.copy())

    # Keep clusters with >= 16 frames (avoids triggering on ultra-short shaky bursts), largest first
    min_cl = 16 if n_frames >= 32 else 8
    cand_clusters = [c for c in clusters if len(c) >= min_cl]
    cand_clusters.sort(key=len, reverse=True)
    cand_clusters = cand_clusters[:max_bg_slots]
    if not cand_clusters:
        return empty

    q_bg_y, q_bg_c, lam_bg = _bg_q_steps_v5(profile)
    orig_h, orig_w = frames_bgr[0].shape[:2]
    pad_h, pad_w, pad_b, pad_r = pad_dimensions_32(orig_h, orig_w)

    slot_payloads: List[bytes] = []
    bg_y_list: List[np.ndarray] = []
    bg_cr_list: List[np.ndarray] = []
    bg_cb_list: List[np.ndarray] = []
    bg_cr444_list: List[Optional[np.ndarray]] = []
    bg_cb444_list: List[Optional[np.ndarray]] = []
    bg_thumbs: List[np.ndarray] = []

    tot_non_flat = 0
    tot_ibc = 0
    tot_pal2 = 0
    tot_pal4 = 0
    tot_bg_tiles = 0
    matched_frame_tiles = 0
    total_checked_tiles = 0

    for c_idx_list in cand_clusters:
        n_c = len(c_idx_list)
        n_samp = min(n_c, 15)
        pick = [c_idx_list[int(i)] for i in np.unique(np.linspace(0, n_c - 1, num=n_samp, dtype=int))]
        ys = np.stack([y_frames[i] for i in pick], axis=0)
        bg_y_orig = np.median(ys, axis=0).astype(np.float32)

        # Dual static-background validation (prevents false activation on handheld shake!)
        bg_blks = plane_to_blocks(bg_y_orig)
        tex_mask = np.std(bg_blks, axis=1) >= 4.0
        n_tex = int(np.sum(tex_mask))
        m_cnt = 0
        t_cnt = 0
        tm_cnt = 0
        tt_cnt = 0
        for j in range(ys.shape[0]):
            d = plane_to_blocks(ys[j]) - bg_blks
            mse = np.mean(d * d, axis=1)
            ok = mse <= 30.0
            m_cnt += int(np.sum(ok))
            t_cnt += int(mse.size)
            if n_tex > 0:
                tm_cnt += int(np.sum(ok & tex_mask))
                tt_cnt += n_tex

        match_ratio = m_cnt / float(max(1, t_cnt))
        tex_ratio = (tm_cnt / float(tt_cnt)) if tt_cnt > 0 else match_ratio
        if match_ratio < 0.25 or tex_ratio < 0.32:
            continue

        matched_frame_tiles += m_cnt
        total_checked_tiles += t_cnt

        py_b, rec_y, cy = _encode_bg_plane_v5(bg_y_orig, K_BG5_Y_DCT, q_bg_y, lam_bg, enable_screen_tools)
        slot_non_flat = cy["ibc"] + cy["pal2"] + cy["pal4"] + cy["dct"]
        slot_is_screen = bool(enable_screen_tools and (cy["ibc"] + cy["pal2"] + cy["pal4"]) / float(max(1, slot_non_flat)) >= 0.12)

        if slot_is_screen:
            # Hybrid 4:4:4 chroma for crisp screen/slide text (0 chroma subsampling blur!)
            ycrcb_samp = []
            for idx_p in pick:
                fr_p = frames_bgr[idx_p]
                if pad_b > 0 or pad_r > 0:
                    fr_p = cv2.copyMakeBorder(fr_p, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)
                ycrcb_samp.append(cv2.cvtColor(fr_p, cv2.COLOR_BGR2YCrCb))
            arr_yc = np.stack(ycrcb_samp, axis=0)
            bg_cr444_orig = np.median(arr_yc[:, :, :, 1], axis=0).astype(np.float32)
            bg_cb444_orig = np.median(arr_yc[:, :, :, 2], axis=0).astype(np.float32)
            pcr_b, rec_cr444, _ = _encode_bg_plane_v5(bg_cr444_orig, K_BG5_C_DCT, q_bg_c, lam_bg * 1.15, True)
            pcb_b, rec_cb444, _ = _encode_bg_plane_v5(bg_cb444_orig, K_BG5_C_DCT, q_bg_c, lam_bg * 1.15, True)
            # Downsample 4:4:4 -> 4:2:0 deterministically for temporal P/B chroma inheritance
            rec_cr = ((rec_cr444[0::2, 0::2].astype(np.uint16) + rec_cr444[0::2, 1::2] + rec_cr444[1::2, 0::2] + rec_cr444[1::2, 1::2] + 2) >> 2).astype(np.uint8)
            rec_cb = ((rec_cb444[0::2, 0::2].astype(np.uint16) + rec_cb444[0::2, 1::2] + rec_cb444[1::2, 0::2] + rec_cb444[1::2, 1::2] + 2) >> 2).astype(np.uint8)
            slot_payloads.append(struct.pack("<B", 1) + py_b + pcr_b + pcb_b)
            bg_cr444_list.append(rec_cr444)
            bg_cb444_list.append(rec_cb444)
        else:
            bg_cr_orig = np.median(np.stack([cr_frames[i] for i in pick], axis=0), axis=0).astype(np.float32)
            bg_cb_orig = np.median(np.stack([cb_frames[i] for i in pick], axis=0), axis=0).astype(np.float32)
            pcr_b, rec_cr, _ = _encode_bg_plane_v5(bg_cr_orig, K_BG5_C_DCT, q_bg_c, lam_bg * 1.25, enable_screen_tools)
            pcb_b, rec_cb, _ = _encode_bg_plane_v5(bg_cb_orig, K_BG5_C_DCT, q_bg_c, lam_bg * 1.25, enable_screen_tools)
            slot_payloads.append(struct.pack("<B", 0) + py_b + pcr_b + pcb_b)
            bg_cr444_list.append(None)
            bg_cb444_list.append(None)

        bg_y_list.append(rec_y)
        bg_cr_list.append(rec_cr)
        bg_cb_list.append(rec_cb)
        bg_thumbs.append(cv2.resize(rec_y.astype(np.float32), (40, 24), interpolation=cv2.INTER_AREA))

        tot_ibc += cy["ibc"]
        tot_pal2 += cy["pal2"]
        tot_pal4 += cy["pal4"]
        tot_non_flat += slot_non_flat
        tot_bg_tiles += cy["flat"] + slot_non_flat

    n_slots = len(slot_payloads)
    if n_slots == 0:
        return empty

    # Assign each frame its closest active BG slot (0..n_slots-1)
    frame_bg_slot = np.zeros(n_frames, dtype=np.uint8)
    for t in range(n_frames):
        th = thumbs[t]
        best_s = 0
        best_d = 1e9
        for s_i, bth in enumerate(bg_thumbs):
            d = float(np.mean(np.abs(th - bth)))
            if d < best_d:
                best_d = d
                best_s = s_i
        frame_bg_slot[t] = best_s

    screen_ratio = (tot_ibc + tot_pal2 + tot_pal4) / float(max(1, tot_non_flat))
    bg_screen_mode = bool(enable_screen_tools and screen_ratio >= 0.12)

    multi_bg_payload = struct.pack("<B", n_slots) + b"".join(slot_payloads)

    return {
        "bg_slots_count": n_slots,
        "multi_bg_payload": multi_bg_payload,
        "bg_y_list": bg_y_list,
        "bg_cr_list": bg_cr_list,
        "bg_cb_list": bg_cb_list,
        "bg_cr444_list": bg_cr444_list,
        "bg_cb444_list": bg_cb444_list,
        "frame_bg_slot": frame_bg_slot,
        "bg_screen_mode": bg_screen_mode,
        "screen_tool_pct": {
            "ibc_bg_pct": 100.0 * tot_ibc / float(max(1, tot_bg_tiles)),
            "pal2_pct": 100.0 * tot_pal2 / float(max(1, tot_bg_tiles)),
            "pal4_pct": 100.0 * tot_pal4 / float(max(1, tot_bg_tiles)),
        },
        "bg_coverage_est": matched_frame_tiles / float(max(1, total_checked_tiles)),
    }


def decode_multi_bg_payload(
    payload: bytes, ny8: int, nx8: int, profile: ProfileConfigV4
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """Bit-exact decoder for all cached MULTI_BG slots (4:2:0 and Hybrid 4:4:4 screen chroma)."""
    if not payload:
        return [], [], [], [], []
    (n_slots,) = struct.unpack_from("<B", payload, 0)
    off = 1
    ncy, ncx = ny8 // 2, nx8 // 2
    q_bg_y, q_bg_c, _ = _bg_q_steps_v5(profile)
    ys, crs, cbs, crs444, cbs444 = [], [], [], [], []
    for _ in range(n_slots):
        (is_444,) = struct.unpack_from("<B", payload, off)
        off += 1
        by, off = _decode_bg_plane_v5(payload, off, ny8, nx8, q_bg_y)
        if is_444 == 1:
            bcr444, off = _decode_bg_plane_v5(payload, off, ny8, nx8, q_bg_c)
            bcb444, off = _decode_bg_plane_v5(payload, off, ny8, nx8, q_bg_c)
            bcr = ((bcr444[0::2, 0::2].astype(np.uint16) + bcr444[0::2, 1::2] + bcr444[1::2, 0::2] + bcr444[1::2, 1::2] + 2) >> 2).astype(np.uint8)
            bcb = ((bcb444[0::2, 0::2].astype(np.uint16) + bcb444[0::2, 1::2] + bcb444[1::2, 0::2] + bcb444[1::2, 1::2] + 2) >> 2).astype(np.uint8)
            crs444.append(bcr444)
            cbs444.append(bcb444)
        else:
            bcr, off = _decode_bg_plane_v5(payload, off, ncy, ncx, q_bg_c)
            bcb, off = _decode_bg_plane_v5(payload, off, ncy, ncx, q_bg_c)
            crs444.append(None)
            cbs444.append(None)
        ys.append(by)
        crs.append(bcr)
        cbs.append(bcb)
    return ys, crs, cbs, crs444, cbs444


# ---------------------------------------------------------------------------
# 3. Public API: `encode_frames_v5` & `decode_lmvq_v5`
# ---------------------------------------------------------------------------

def encode_frames_v5(
    frames_bgr: Sequence[np.ndarray],
    out_lmvq5: Union[str, Path],
    codebook_path: Union[str, Path],
    profile: str = "balanced",
    fps: float = 24.0,
    enable_multi_bg: bool = True,
    max_bg_slots: int = 4,
    enable_bframes: bool = True,
    enable_screen_tools: bool = True,
    enable_hybrid_dct: bool = True,
    enable_scene_dict: bool = True,
    scene_dict_size: int = 256,
    audio_bytes: Optional[bytes] = None,
    audio_codec: Optional[str] = None,
    return_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Encode a BGR frame sequence into `.lmvq5` (ZERO FFmpeg video, 100% bit-exact!)."""
    t_total0 = time.perf_counter()
    if profile not in PROFILES_V4:
        raise ValueError(f"Unknown profile {profile!r}")
    base_prof = PROFILES_V4[profile]
    n_frames = len(frames_bgr)
    if n_frames == 0:
        raise ValueError("frames_bgr is empty")

    orig_h, orig_w = frames_bgr[0].shape[:2]
    pad_h, pad_w, _, _ = pad_dimensions_32(orig_h, orig_w)
    ny32, nx32 = pad_h // 32, pad_w // 32
    ny8, nx8 = ny32 * 4, nx32 * 4
    ncy, ncx = ny8 // 2, nx8 // 2
    n_q32 = ny32 * nx32
    n_ctiles = ncy * ncx

    codebook = UniversalCodebook(str(codebook_path))
    pos_lut_y1, full_lut_y1 = build_gain_lut(base_prof.gain_step_y1)
    pos_lut_y2, full_lut_y2 = build_gain_lut(base_prof.gain_step_y2)
    pos_lut_c, full_lut_c = build_gain_lut(base_prof.gain_step_c)

    y_frames: List[np.ndarray] = []
    cr_frames: List[np.ndarray] = []
    cb_frames: List[np.ndarray] = []
    for fr in frames_bgr:
        yf, crf, cbf = bgr_to_ycrcb_420_v3(fr)
        y_frames.append(yf)
        cr_frames.append(crf)
        cb_frames.append(cbf)

    # 1. Automatic Multi-Background Cache (`0..4` slots)
    if enable_multi_bg:
        mbg = detect_and_build_multi_bg(
            frames_bgr, y_frames, cr_frames, cb_frames, base_prof,
            max_bg_slots=max_bg_slots, enable_screen_tools=enable_screen_tools,
        )
    else:
        mbg = {
            "bg_slots_count": 0,
            "multi_bg_payload": b"",
            "bg_y_list": [],
            "bg_cr_list": [],
            "bg_cb_list": [],
            "frame_bg_slot": np.full(n_frames, 255, dtype=np.uint8),
            "bg_screen_mode": False,
            "screen_tool_pct": {"ibc_bg_pct": 0.0, "pal2_pct": 0.0, "pal4_pct": 0.0},
            "bg_coverage_est": 0.0,
        }

    bg_slots_count = int(mbg["bg_slots_count"])
    bg_screen_mode = bool(mbg["bg_screen_mode"])
    frame_bg_slot: np.ndarray = mbg["frame_bg_slot"]

    # Disable blurry deblocking when screen content (crisp text/UI) is detected!
    eff_deblock = bool(base_prof.deblock_enabled and not bg_screen_mode)
    prof = dataclasses.replace(base_prof, deblock_enabled=eff_deblock)

    # 2. Smart Adaptive Scene Dictionary sizing (saves ~9 KB on static-BG lectures/surveillance!)
    eff_scene_req = scene_dict_size
    if bg_slots_count > 0 and mbg["bg_coverage_est"] >= 0.45:
        eff_scene_req = min(scene_dict_size, 32 if profile == "compact" else 64)

    scene_atoms_i8 = np.empty((0, 64), dtype=np.int8)
    scene_atoms_rec: Optional[np.ndarray] = None
    scene_atoms_T: Optional[torch.Tensor] = None
    scene_dict_train_sec = 0.0
    actual_scene_k = 0
    if enable_scene_dict and eff_scene_req > 0:
        scene_atoms_i8, atoms_f32, scene_dict_train_sec = train_scene_dictionary_v3(
            frames_bgr, codebook, scene_dict_size=eff_scene_req
        )
        if scene_atoms_i8.shape[0] > 0:
            actual_scene_k = int(scene_atoms_i8.shape[0])
            scene_atoms_rec = atoms_f32
            scene_atoms_T = torch.from_numpy(np.ascontiguousarray(atoms_f32.T))

    # 3. Hierarchical I-B-P-B-P Schedule + per-frame BG slot binding
    schedule = build_coding_schedule(n_frames, prof.keyint, enable_bframes)

    rec_y_cache: Dict[int, np.ndarray] = {}
    rec_y_hp_cache: Dict[int, Tuple[np.ndarray, int, int]] = {}
    rec_cr_cache: Dict[int, np.ndarray] = {}
    rec_cb_cache: Dict[int, np.ndarray] = {}

    q32_list: List[np.ndarray] = []
    q16_list: List[np.ndarray] = []
    y8_list: List[np.ndarray] = []
    gmv_bytes_list: List[np.ndarray] = []
    local_mv_list: List[np.ndarray] = []
    y_means_list: List[np.ndarray] = []
    y_gains1_list: List[np.ndarray] = []
    y_id1_lo_list: List[np.ndarray] = []
    y_id1_hi_list: List[np.ndarray] = []
    y_scene_id_list: List[np.ndarray] = []
    y_gains2_list: List[np.ndarray] = []
    y_id2_lo_list: List[np.ndarray] = []
    y_id2_hi_list: List[np.ndarray] = []
    y_dct_list: List[np.ndarray] = []

    c_modes_cr_list: List[np.ndarray] = []
    c_modes_cb_list: List[np.ndarray] = []
    c_means_list: List[np.ndarray] = []
    c_gains1_list: List[np.ndarray] = []
    c_id1_lo_list: List[np.ndarray] = []
    c_id1_hi_list: List[np.ndarray] = []
    c_dct_list: List[np.ndarray] = []

    cnt_q32 = cnt_q16 = cnt_leaf = 0
    cnt_hp = cnt_bg = cnt_bi = cnt_sh = cnt_in = 0
    cnt_r_none = cnt_r_sc = cnt_r_un = cnt_r_dc = 0
    prev_p_gmv_hp: Tuple[int, int] = (0, 0)

    def _get_y_hp(ref_idx: int) -> Tuple[np.ndarray, int, int]:
        if ref_idx not in rec_y_hp_cache:
            rec_y_hp_cache[ref_idx] = build_halfpel_padded_planes(rec_y_cache[ref_idx], MV_SEARCH_RADIUS)
        return rec_y_hp_cache[ref_idx]

    for fidx, ftype, ref0, ref1 in schedule:
        prev_y_u8 = rec_y_cache[ref0] if ref0 >= 0 else None
        prev_y_hp = _get_y_hp(ref0) if ref0 >= 0 else None
        next_y_u8 = rec_y_cache[ref1] if ref1 >= 0 else None
        next_y_hp = _get_y_hp(ref1) if ref1 >= 0 else None

        slot = int(frame_bg_slot[fidx])
        bg_y_cur = mbg["bg_y_list"][slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        bg_cr_cur = mbg["bg_cr_list"][slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        bg_cb_cur = mbg["bg_cb_list"][slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None

        y_res = _encode_y_frame_v4(
            cur_y_f32=y_frames[fidx],
            frame_type=ftype,
            prev_y_u8=prev_y_u8,
            prev_y_hp=prev_y_hp,
            next_y_u8=next_y_u8,
            next_y_hp=next_y_hp,
            bg_y_u8=bg_y_cur,
            codebook=codebook,
            scene_atoms_rec=scene_atoms_rec,
            scene_atoms_T=scene_atoms_T,
            profile=prof,
            enable_hybrid_dct=enable_hybrid_dct,
            pos_lut_y1=pos_lut_y1,
            full_lut_y1=full_lut_y1,
            pos_lut_y2=pos_lut_y2,
            full_lut_y2=full_lut_y2,
            prev_gmv_hp=prev_p_gmv_hp if ftype == FTYPE_P else (0, 0),
        )
        if ftype == FTYPE_P:
            prev_p_gmv_hp = y_res["gmv_fwd_hp"]

        q32_1d = y_res["q32_1d"]
        q16_2d = y_res["q16_2d"]
        y8_2d = y_res["y8_2d"]
        q32_list.append(q32_1d)
        if y_res["q16_emitted"].size > 0:
            q16_list.append(y_res["q16_emitted"])
        if y_res["y8_emitted"].size > 0:
            y8_list.append(y_res["y8_emitted"])

        gf, gb = y_res["gmv_fwd_hp"], y_res["gmv_bwd_hp"]
        if ftype == FTYPE_P:
            gmv_bytes_list.append(np.array([gf[0], gf[1]], dtype=np.int8))
        elif ftype == FTYPE_B:
            gmv_bytes_list.append(np.array([gf[0], gf[1], gb[0], gb[1]], dtype=np.int8))

        if y_res["local_mv_dx"].size > 0:
            rel_dx = ((y_res["local_mv_dx"].astype(np.int32) - gf[0]) & 0xFF).astype(np.uint8)
            rel_dy = ((y_res["local_mv_dy"].astype(np.int32) - gf[1]) & 0xFF).astype(np.uint8)
            local_mv_list.append(delta_encode_u8(rel_dx))
            local_mv_list.append(delta_encode_u8(rel_dy))

        if y_res["means_q"].size > 0:
            y_means_list.append(delta_encode_u8(y_res["means_q"]))
        if y_res["gains1_q"].size > 0:
            y_gains1_list.append(y_res["gains1_q"])
        if y_res["ids1"].size > 0:
            y_id1_lo_list.append((y_res["ids1"] & 0xFF).astype(np.uint8))
            y_id1_hi_list.append(((y_res["ids1"] >> 8) & 0xFF).astype(np.uint8))
        if y_res["scene_ids"].size > 0:
            y_scene_id_list.append(y_res["scene_ids"])
        if y_res["gains2_q"].size > 0:
            y_gains2_list.append(y_res["gains2_q"])
        if y_res["ids2"].size > 0:
            y_id2_lo_list.append((y_res["ids2"] & 0xFF).astype(np.uint8))
            y_id2_hi_list.append(((y_res["ids2"] >> 8) & 0xFF).astype(np.uint8))
        if y_res["dct_q"].shape[0] > 0:
            y_dct_list.append(y_res["dct_q"])

        # Diagnostics
        q32_2d = q32_1d.reshape(ny32, nx32)
        q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
        q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)
        cnt_q32 += int(np.sum(q32_2d != QT_SPLIT)) * 16
        cnt_q16 += int(np.sum((q16_2d != QT_SPLIT) & (q16_2d != 255))) * 4
        cnt_leaf += int(np.sum(y8_2d != 255))

        cnt_hp += int(np.sum((q32_at_8 == QT_HOLD_PREV) | (q16_at_8 == QT_HOLD_PREV) | (y8_2d == Y8_HOLD_PREV)))
        cnt_bg += int(np.sum((q32_at_8 == QT_BG_COPY) | (q16_at_8 == QT_BG_COPY) | (y8_2d == Y8_BG_COPY) | (y8_2d == Y8_BG_RES_DCT)))
        cnt_bi += int(np.sum(
            (q32_at_8 == QT_GLOBAL) | (q16_at_8 == QT_GLOBAL)
            | (q32_at_8 == QT_HOLD_NEXT) | (q16_at_8 == QT_HOLD_NEXT)
            | (q32_at_8 == QT_BI_AVG) | (q16_at_8 == QT_BI_AVG)
            | (y8_2d == Y8_GLOBAL) | (y8_2d == Y8_HOLD_NEXT) | (y8_2d == Y8_BI_AVG)
            | (y8_2d == Y8_GLOBAL_RES_S) | (y8_2d == Y8_GLOBAL_RES_U) | (y8_2d == Y8_GLOBAL_RES_DCT)
        ))
        cnt_sh += int(np.sum(
            (q32_at_8 == QT_SHIFT_FWD) | (q32_at_8 == QT_SHIFT_BWD) | (q32_at_8 == QT_SHIFT_BI)
            | (q16_at_8 == QT_SHIFT_FWD) | (q16_at_8 == QT_SHIFT_BWD) | (q16_at_8 == QT_SHIFT_BI)
            | (y8_2d == Y8_SHIFT_FWD) | (y8_2d == Y8_SHIFT_BWD) | (y8_2d == Y8_SHIFT_BI)
            | (y8_2d == Y8_SHIFT_FWD_RES_S) | (y8_2d == Y8_SHIFT_FWD_RES_U)
            | (y8_2d == Y8_SHIFT_FWD_RES_DCT) | (y8_2d == Y8_SHIFT_BI_RES_DCT) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
        ))
        cnt_in += int(np.sum(
            (y8_2d == Y8_INTRA_FLAT) | (y8_2d == Y8_INTRA_SCENE) | (y8_2d == Y8_INTRA_UNIV_S1) | (y8_2d == Y8_INTRA_DCT)
        ))
        r_sc = int(np.sum((y8_2d == Y8_GLOBAL_RES_S) | (y8_2d == Y8_SHIFT_FWD_RES_S) | (y8_2d == Y8_INTRA_SCENE)))
        r_un = int(np.sum((y8_2d == Y8_GLOBAL_RES_U) | (y8_2d == Y8_SHIFT_FWD_RES_U) | (y8_2d == Y8_INTRA_UNIV_S1)))
        r_dc = int(np.sum(
            (y8_2d == Y8_GLOBAL_RES_DCT) | (y8_2d == Y8_SHIFT_FWD_RES_DCT)
            | (y8_2d == Y8_SHIFT_BI_RES_DCT) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
            | (y8_2d == Y8_BG_RES_DCT) | (y8_2d == Y8_INTRA_DCT)
        ))
        cnt_r_sc += r_sc
        cnt_r_un += r_un
        cnt_r_dc += r_dc
        cnt_r_none += (ny8 * nx8) - (r_sc + r_un + r_dc)

        # Chroma Cr & Cb
        cgmv_fwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gf[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gf[1]))),
        )
        cgmv_bwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gb[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gb[1]))),
        )
        c_dir_2d, cdx_2d, cdy_2d = derive_chroma_mvs_v4(
            y_res["eff_dir_2d"], y_res["eff_dx_2d"], y_res["eff_dy_2d"]
        )
        c_dir_1d, cdx_1d, cdy_1d = c_dir_2d.ravel(), cdx_2d.ravel(), cdy_2d.ravel()

        cr_res = _encode_chroma_plane_v4(
            cr_frames[fidx], ftype,
            rec_cr_cache[ref0] if ref0 >= 0 else None,
            rec_cr_cache[ref1] if ref1 >= 0 else None,
            bg_cr_cur, cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
            codebook, prof, enable_hybrid_dct, pos_lut_c, full_lut_c,
        )
        cb_res = _encode_chroma_plane_v4(
            cb_frames[fidx], ftype,
            rec_cb_cache[ref0] if ref0 >= 0 else None,
            rec_cb_cache[ref1] if ref1 >= 0 else None,
            bg_cb_cur, cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
            codebook, prof, enable_hybrid_dct, pos_lut_c, full_lut_c,
        )

        c_modes_cr_list.append(cr_res["modes_1d"])
        c_modes_cb_list.append(cb_res["modes_1d"])
        for cres in (cr_res, cb_res):
            if cres["means_q"].size > 0:
                c_means_list.append(delta_encode_u8(cres["means_q"]))
            if cres["gains1_q"].size > 0:
                c_gains1_list.append(cres["gains1_q"])
                c_id1_lo_list.append((cres["ids1"] & 0xFF).astype(np.uint8))
                c_id1_hi_list.append(((cres["ids1"] >> 8) & 0xFF).astype(np.uint8))
            if cres["dct_q"].shape[0] > 0:
                c_dct_list.append(cres["dct_q"])

        if ftype != FTYPE_B:
            rec_y_cache[fidx] = y_res["rec_y_u8"]
            rec_cr_cache[fidx] = cr_res["rec_c_u8"]
            rec_cb_cache[fidx] = cb_res["rec_c_u8"]
        if ftype == FTYPE_B and ref0 >= 0:
            rec_y_cache.pop(ref0, None)
            rec_y_hp_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)
        elif ftype == FTYPE_I:
            for k_old in list(rec_y_cache.keys()):
                if k_old != fidx:
                    rec_y_cache.pop(k_old, None)
                    rec_y_hp_cache.pop(k_old, None)
                    rec_cr_cache.pop(k_old, None)
                    rec_cb_cache.pop(k_old, None)
        elif not enable_bframes and ref0 >= 0:
            rec_y_cache.pop(ref0, None)
            rec_y_hp_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)

    # 4. Assemble & Smart-Entropy Compress All 24 Streams (`rANS` O0/O1 vs `LZMA2`!)
    def _cat(lst: List[np.ndarray]) -> bytes:
        return np.concatenate(lst).tobytes() if lst else b""

    q32_raw = np.ascontiguousarray(np.stack(q32_list, axis=0).T).tobytes()
    c_modes_raw = (
        np.ascontiguousarray(np.stack(c_modes_cr_list, axis=0).T).tobytes()
        + np.ascontiguousarray(np.stack(c_modes_cb_list, axis=0).T).tobytes()
    )
    y_dct_raw = np.ascontiguousarray(np.concatenate(y_dct_list, axis=0).T).tobytes() if y_dct_list else b""
    c_dct_raw = np.ascontiguousarray(np.concatenate(c_dct_list, axis=0).T).tobytes() if c_dct_list else b""
    audio_raw = audio_bytes if (audio_bytes is not None and len(audio_bytes) > 0) else b""
    audio_codec_id = AUDIO_CODEC_NAME_TO_ID.get((audio_codec or "").lower(), AUDIO_CODEC_NONE) if audio_raw else AUDIO_CODEC_NONE

    raw_streams: List[bytes] = [
        mbg["multi_bg_payload"],                        # 0: S5_MULTI_BG (already internally smart-compressed!)
        frame_bg_slot.tobytes() if bg_slots_count > 0 else b"",  # 1: S5_FRAME_BG_SLOT
        q32_raw,                                        # 2: S5_Q32_MODES
        _cat(q16_list),                                 # 3: S5_Q16_MODES
        _cat(y8_list),                                  # 4: S5_Y8_MODES
        _cat(gmv_bytes_list),                           # 5: S5_GLOBAL_MV
        _cat(local_mv_list),                            # 6: S5_LOCAL_MVS
        _cat(y_means_list),                             # 7: S5_Y_MEANS
        _cat(y_gains1_list),                            # 8: S5_Y_GAINS1
        _cat(y_id1_lo_list),                            # 9: S5_Y_ID1_LO
        _cat(y_id1_hi_list),                            # 10: S5_Y_ID1_HI
        _cat(y_scene_id_list),                          # 11: S5_Y_SCENE_ID
        _cat(y_gains2_list),                            # 12: S5_Y_GAINS2
        _cat(y_id2_lo_list),                            # 13: S5_Y_ID2_LO
        _cat(y_id2_hi_list),                            # 14: S5_Y_ID2_HI
        y_dct_raw,                                      # 15: S5_Y_DCT_COEFFS
        c_modes_raw,                                    # 16: S5_C_MODES
        _cat(c_means_list),                             # 17: S5_C_MEANS
        _cat(c_gains1_list),                            # 18: S5_C_GAINS1
        _cat(c_id1_lo_list),                            # 19: S5_C_ID1_LO
        _cat(c_id1_hi_list),                            # 20: S5_C_ID1_HI
        c_dct_raw,                                      # 21: S5_C_DCT_COEFFS
        scene_atoms_i8.tobytes() if actual_scene_k > 0 else b"",  # 22: S5_SCENE_DICT
        audio_raw,                                      # 23: S5_AUDIO
    ]
    assert len(raw_streams) == NUM_STREAMS_V5

    flags = 0
    if bg_slots_count > 0:
        flags |= FLAG_V5_MULTI_BG
    if enable_bframes:
        flags |= FLAG_V5_BFRAMES
    if enable_hybrid_dct:
        flags |= FLAG_V5_HYBRID_DCT
    if actual_scene_k > 0:
        flags |= FLAG_V5_SCENE_DICT
    if eff_deblock:
        flags |= FLAG_V5_DEBLOCK
    if audio_raw:
        flags |= FLAG_V5_HAS_AUDIO
    if bg_screen_mode:
        flags |= FLAG_V5_SCREEN_MODE

    fps_den = 10000
    fps_num = max(1, int(round(fps * fps_den)))
    header_bytes = HEADER_STRUCT.pack(
        LMVQ5_MAGIC,
        LMVQ5_VERSION,
        base_prof.profile_id,
        flags,
        orig_w,
        orig_h,
        fps_num,
        fps_den,
        n_frames,
        prof.keyint,
        BLOCK_SIZE,
        audio_codec_id,
        codebook.codebook_hash,
        NUM_STREAMS_V5,
        actual_scene_k,
    )

    body_chunks: List[bytes] = [header_bytes]
    stream_disk_sizes: Dict[str, int] = {}
    rans_wins = 0
    lzma_wins = 0
    rans_bytes = 0
    lzma_bytes = 0
    stream_winners: Dict[str, str] = {}

    for sid, raw_b in enumerate(raw_streams):
        sname, skind = STREAM_V5_META[sid]
        if sid in (S5_MULTI_BG, S5_AUDIO):
            # MULTI_BG is already smart-compressed per sub-stream; AUDIO is already compressed
            comp_b = raw_b
            winner = "multi_bg_smart" if sid == S5_MULTI_BG else "raw_audio"
        else:
            comp_b, winner = smart_entropy_compress(raw_b, kind=skind)
            if raw_b:
                if winner.startswith("rans"):
                    rans_wins += 1
                    rans_bytes += len(comp_b)
                elif winner == "lzma2":
                    lzma_wins += 1
                    lzma_bytes += len(comp_b)
        stream_winners[sname] = winner
        shdr = STREAM_HDR_STRUCT.pack(sid, len(raw_b), len(comp_b))
        body_chunks.append(shdr)
        if comp_b:
            body_chunks.append(comp_b)
        stream_disk_sizes[sname] = len(comp_b)

    body = b"".join(body_chunks)
    total_size = len(body) + FOOTER_STRUCT.size
    blake2b_digest = hashlib.blake2b(body, digest_size=32).digest()
    crc32_val = zlib.crc32(body) & 0xFFFFFFFF
    footer = FOOTER_STRUCT.pack(total_size, blake2b_digest, crc32_val)
    full_bytes = body + footer
    assert len(full_bytes) == total_size

    out_path = Path(out_lmvq5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_bytes)

    encode_sec = max(1e-9, time.perf_counter() - t_total0)
    raw_bytes = n_frames * orig_h * orig_w * 3
    audio_sz = len(audio_raw)
    video_bytes = total_size - audio_sz
    hdr_ftr_sz = HEADER_STRUCT.size + FOOTER_STRUCT.size + NUM_STREAMS_V5 * STREAM_HDR_STRUCT.size
    stream_disk_sizes["header_footer"] = hdr_ftr_sz
    assert sum(stream_disk_sizes.values()) == total_size

    tot_tiles = max(1, n_frames * ny8 * nx8)
    dur_sec = n_frames / max(fps, 1e-6)

    if not return_diagnostics:
        return {"lmvq_bytes": total_size, "video_bytes": video_bytes}

    return {
        "file": str(out_path),
        "raw_bytes": raw_bytes,
        "lmvq_bytes": total_size,
        "video_bytes": video_bytes,
        "audio_bytes": audio_sz,
        "compression_ratio_vs_raw": raw_bytes / float(max(1, video_bytes)),
        "bpp": (video_bytes * 8.0) / float(max(1, n_frames * orig_h * orig_w)),
        "bitrate_kbps": (video_bytes * 8.0) / max(dur_sec, 1e-6) / 1000.0,
        "encode_sec": encode_sec,
        "encode_fps": n_frames / encode_sec,
        "bg_slots_count": bg_slots_count,
        "bg_total_bytes": stream_disk_sizes["multi_bg"],
        "bg_screen_mode": bg_screen_mode,
        "scene_dict_train_sec": scene_dict_train_sec,
        "scene_dict_bytes": stream_disk_sizes["scene_dict"],
        "quadtree_pct": {
            "q32": 100.0 * cnt_q32 / tot_tiles,
            "q16": 100.0 * cnt_q16 / tot_tiles,
            "leaf_8x8": 100.0 * cnt_leaf / tot_tiles,
        },
        "predictor_pct": {
            "hold_prev": 100.0 * cnt_hp / tot_tiles,
            "bg_copy": 100.0 * cnt_bg / tot_tiles,
            "bi_avg_or_gmc": 100.0 * cnt_bi / tot_tiles,
            "shift": 100.0 * cnt_sh / tot_tiles,
            "intra": 100.0 * cnt_in / tot_tiles,
        },
        "screen_tool_pct": mbg["screen_tool_pct"],
        "residual_pct": {
            "none": 100.0 * cnt_r_none / tot_tiles,
            "scene_dict": 100.0 * cnt_r_sc / tot_tiles,
            "univ_dict": 100.0 * cnt_r_un / tot_tiles,
            "hybrid_dct": 100.0 * cnt_r_dc / tot_tiles,
        },
        "entropy_stats": {
            "rans_wins": rans_wins,
            "lzma_wins": lzma_wins,
            "rans_bytes": rans_bytes,
            "lzma_bytes": lzma_bytes,
            "stream_winners": stream_winners,
        },
        "stream_breakdown_bytes": stream_disk_sizes,
    }


def decode_lmvq_v5(
    in_lmvq5: Union[str, Path],
    codebook_path: Union[str, Path],
    return_overlay_maps: bool = False,
) -> Dict[str, Any]:
    """Verify CRC32 + BLAKE2b-256 + codebook_hash and decode `.lmvq5` 100% bit-exact!"""
    t_total0 = time.perf_counter()

    # 1. Verify container
    t0 = time.perf_counter()
    data = Path(in_lmvq5).read_bytes()
    if len(data) < HEADER_STRUCT.size + FOOTER_STRUCT.size:
        raise ValueError("File .lmvq5 troncato")
    body = data[: -FOOTER_STRUCT.size]
    footer = data[-FOOTER_STRUCT.size :]
    total_size, exp_b2, exp_crc = FOOTER_STRUCT.unpack(footer)
    if total_size != len(data):
        raise ValueError(f"Dimensione file .lmvq5 errata: {len(data)} != {total_size}")
    if (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
        raise ValueError("Verifica CRC32 .lmvq5 FALLITA!")
    if hashlib.blake2b(body, digest_size=32).digest() != exp_b2:
        raise ValueError("Verifica BLAKE2b-256 .lmvq5 FALLITA!")

    (
        magic, version, profile_id, flags, orig_w, orig_h,
        fps_num, fps_den, n_frames, keyint, block_size,
        audio_codec_id, cb_hash, stream_count, k_scene,
    ) = HEADER_STRUCT.unpack_from(body, 0)
    if magic != LMVQ5_MAGIC or version != LMVQ5_VERSION:
        raise ValueError(f"Header .lmvq5 non valido: {magic!r} v{version}")
    if stream_count != NUM_STREAMS_V5:
        raise ValueError(f"Conteggio stream inatteso: {stream_count}")

    codebook = UniversalCodebook(str(codebook_path))
    if codebook.codebook_hash != cb_hash:
        raise ValueError("Codebook hash mismatch!")

    off = HEADER_STRUCT.size
    comp_streams: List[Tuple[int, bytes]] = []
    for exp_sid in range(NUM_STREAMS_V5):
        sid, rlen, clen = STREAM_HDR_STRUCT.unpack_from(body, off)
        off += STREAM_HDR_STRUCT.size
        if sid != exp_sid:
            raise ValueError(f"Stream ID mismatch: {sid} != {exp_sid}")
        comp_streams.append((rlen, body[off : off + clen]))
        off += clen
    verify_and_read_sec = max(1e-9, time.perf_counter() - t0)

    # 2. Decompress all streams (rANS / LZMA2)
    t1 = time.perf_counter()
    raw_streams: List[bytes] = []
    for sid, (rlen, cb) in enumerate(comp_streams):
        if sid in (S5_MULTI_BG, S5_AUDIO):
            raw_streams.append(cb)
        else:
            raw_streams.append(smart_entropy_decompress(cb, rlen))
    entropy_decompress_sec = max(1e-9, time.perf_counter() - t1)

    # 3. Reconstruct frames in coding order
    t2 = time.perf_counter()
    base_prof = PROFILE_V4_BY_ID[profile_id]
    eff_deblock = bool(flags & FLAG_V5_DEBLOCK)
    prof = dataclasses.replace(base_prof, deblock_enabled=eff_deblock)

    pad_h, pad_w, _, _ = pad_dimensions_32(orig_h, orig_w)
    ny32, nx32 = pad_h // 32, pad_w // 32
    ny8, nx8 = ny32 * 4, nx32 * 4
    ncy, ncx = ny8 // 2, nx8 // 2
    n_q32 = ny32 * nx32
    n_ctiles = ncy * ncx

    _, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    _, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    _, full_lut_c = build_gain_lut(prof.gain_step_c)

    # Multi-BG cache (with Hybrid 4:4:4 crisp screen chroma when active!)
    bg_y_list: List[np.ndarray] = []
    bg_cr_list: List[np.ndarray] = []
    bg_cb_list: List[np.ndarray] = []
    bg_cr444_list: List[Optional[np.ndarray]] = []
    bg_cb444_list: List[Optional[np.ndarray]] = []
    bg_frames_bgr: List[np.ndarray] = []
    if (flags & FLAG_V5_MULTI_BG) and raw_streams[S5_MULTI_BG]:
        bg_y_list, bg_cr_list, bg_cb_list, bg_cr444_list, bg_cb444_list = decode_multi_bg_payload(
            raw_streams[S5_MULTI_BG], ny8, nx8, base_prof
        )
        for by, bcr, bcb, bcr4, bcb4 in zip(bg_y_list, bg_cr_list, bg_cb_list, bg_cr444_list, bg_cb444_list):
            if bcr4 is not None and bcb4 is not None:
                yc = np.stack([by, bcr4, bcb4], axis=-1)
                bg_frames_bgr.append(cv2.cvtColor(yc, cv2.COLOR_YCrCb2BGR)[:orig_h, :orig_w])
            else:
                bg_frames_bgr.append(ycrcb_420_to_bgr(by, bcr, bcb, orig_h, orig_w))
    bg_slots_count = len(bg_y_list)
    frame_bg_slot = (
        np.frombuffer(raw_streams[S5_FRAME_BG_SLOT], dtype=np.uint8)
        if (bg_slots_count > 0 and raw_streams[S5_FRAME_BG_SLOT])
        else np.full(n_frames, 255, dtype=np.uint8)
    )

    scene_atoms_rec: Optional[np.ndarray] = None
    if k_scene > 0 and raw_streams[S5_SCENE_DICT]:
        scene_i8 = np.frombuffer(raw_streams[S5_SCENE_DICT], dtype=np.int8).reshape(k_scene, 64)
        scene_atoms_rec = dequantize_scene_dict(scene_i8)

    q32_frames = np.ascontiguousarray(
        np.frombuffer(raw_streams[S5_Q32_MODES], dtype=np.uint8).reshape(n_q32, n_frames).T
    )
    all_q16 = np.frombuffer(raw_streams[S5_Q16_MODES], dtype=np.uint8)
    all_y8 = np.frombuffer(raw_streams[S5_Y8_MODES], dtype=np.uint8)
    all_gmv = np.frombuffer(raw_streams[S5_GLOBAL_MV], dtype=np.int8)
    all_lmvs = np.frombuffer(raw_streams[S5_LOCAL_MVS], dtype=np.uint8)
    all_y_means = np.frombuffer(raw_streams[S5_Y_MEANS], dtype=np.uint8)
    all_y_gains1 = np.frombuffer(raw_streams[S5_Y_GAINS1], dtype=np.int8)
    all_y_id1 = (
        np.frombuffer(raw_streams[S5_Y_ID1_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[S5_Y_ID1_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )
    all_y_scene = np.frombuffer(raw_streams[S5_Y_SCENE_ID], dtype=np.uint8)
    all_y_gains2 = np.frombuffer(raw_streams[S5_Y_GAINS2], dtype=np.int8)
    all_y_id2 = (
        np.frombuffer(raw_streams[S5_Y_ID2_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[S5_Y_ID2_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )

    k_dct = prof.k_dct
    if raw_streams[S5_Y_DCT_COEFFS]:
        n_yd = len(raw_streams[S5_Y_DCT_COEFFS]) // k_dct
        all_y_dct = np.ascontiguousarray(
            np.frombuffer(raw_streams[S5_Y_DCT_COEFFS], dtype=np.int8).reshape(k_dct, n_yd).T
        )
    else:
        all_y_dct = np.empty((0, k_dct), dtype=np.int8)

    c_modes_raw = np.frombuffer(raw_streams[S5_C_MODES], dtype=np.uint8)
    half_c = n_ctiles * n_frames
    c_modes_cr = np.ascontiguousarray(c_modes_raw[:half_c].reshape(n_ctiles, n_frames).T)
    c_modes_cb = np.ascontiguousarray(c_modes_raw[half_c : 2 * half_c].reshape(n_ctiles, n_frames).T)

    all_c_means = np.frombuffer(raw_streams[S5_C_MEANS], dtype=np.uint8)
    all_c_gains1 = np.frombuffer(raw_streams[S5_C_GAINS1], dtype=np.int8)
    all_c_id1 = (
        np.frombuffer(raw_streams[S5_C_ID1_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[S5_C_ID1_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )
    if raw_streams[S5_C_DCT_COEFFS]:
        n_cd = len(raw_streams[S5_C_DCT_COEFFS]) // K_CDCT
        all_c_dct = np.ascontiguousarray(
            np.frombuffer(raw_streams[S5_C_DCT_COEFFS], dtype=np.int8).reshape(K_CDCT, n_cd).T
        )
    else:
        all_c_dct = np.empty((0, K_CDCT), dtype=np.int8)

    enable_bframes = bool(flags & FLAG_V5_BFRAMES)
    schedule = build_coding_schedule(n_frames, keyint, enable_bframes)
    frames_bgr: List[Optional[np.ndarray]] = [None] * n_frames
    overlay_maps: Optional[List[Optional[Dict[str, Any]]]] = ([None] * n_frames) if return_overlay_maps else None

    rec_y_cache: Dict[int, np.ndarray] = {}
    rec_cr_cache: Dict[int, np.ndarray] = {}
    rec_cb_cache: Dict[int, np.ndarray] = {}

    p_q16 = p_y8 = p_gmv = p_lmv = p_ym = p_yg1 = p_yid1 = p_ysc = p_yg2 = p_yid2 = p_ydct = 0
    p_cm = p_cg1 = p_cid1 = p_cdct = 0

    for sched_pos, (fidx, ftype, ref0, ref1) in enumerate(schedule):
        q32_1d = q32_frames[sched_pos]
        n_q32_sp = int(np.sum(q32_1d == QT_SPLIT))
        n_q16_em = n_q32_sp * 4
        q16_em = all_q16[p_q16 : p_q16 + n_q16_em]
        p_q16 += n_q16_em

        n_q16_sp = int(np.sum(q16_em == QT_SPLIT))
        n_y8_em = n_q16_sp * 4
        y8_em = all_y8[p_y8 : p_y8 + n_y8_em]
        p_y8 += n_y8_em

        if ftype == FTYPE_P:
            gf = (int(all_gmv[p_gmv]), int(all_gmv[p_gmv + 1]))
            gb = (0, 0)
            p_gmv += 2
        elif ftype == FTYPE_B:
            gf = (int(all_gmv[p_gmv]), int(all_gmv[p_gmv + 1]))
            gb = (int(all_gmv[p_gmv + 2]), int(all_gmv[p_gmv + 3]))
            p_gmv += 4
        else:
            gf, gb = (0, 0), (0, 0)

        n_mv_q32 = int(np.sum((q32_1d == QT_SHIFT_FWD) | (q32_1d == QT_SHIFT_BWD) | (q32_1d == QT_SHIFT_BI)))
        n_mv_q16 = int(np.sum((q16_em == QT_SHIFT_FWD) | (q16_em == QT_SHIFT_BWD) | (q16_em == QT_SHIFT_BI)))
        n_mv_y8 = int(np.sum(
            (y8_em == Y8_SHIFT_FWD) | (y8_em == Y8_SHIFT_BWD) | (y8_em == Y8_SHIFT_BI)
            | (y8_em == Y8_SHIFT_FWD_RES_S) | (y8_em == Y8_SHIFT_FWD_RES_U)
            | (y8_em == Y8_SHIFT_FWD_RES_DCT) | (y8_em == Y8_SHIFT_BI_RES_DCT) | (y8_em == Y8_SHIFT_BWD_RES_DCT)
        ))
        n_mv_tot = n_mv_q32 + n_mv_q16 + n_mv_y8
        if n_mv_tot > 0:
            rel_dx = delta_decode_u8(all_lmvs[p_lmv : p_lmv + n_mv_tot])
            p_lmv += n_mv_tot
            rel_dy = delta_decode_u8(all_lmvs[p_lmv : p_lmv + n_mv_tot])
            p_lmv += n_mv_tot
            lmv_dx = ((rel_dx.astype(np.int32) + gf[0] + 128) % 256 - 128).astype(np.int8)
            lmv_dy = ((rel_dy.astype(np.int32) + gf[1] + 128) % 256 - 128).astype(np.int8)
        else:
            lmv_dx = np.empty(0, dtype=np.int8)
            lmv_dy = np.empty(0, dtype=np.int8)

        n_ym = int(np.sum(
            (y8_em == Y8_INTRA_FLAT) | (y8_em == Y8_INTRA_SCENE) | (y8_em == Y8_INTRA_UNIV_S1) | (y8_em == Y8_INTRA_DCT)
        ))
        f_ym = delta_decode_u8(all_y_means[p_ym : p_ym + n_ym]) if n_ym > 0 else np.empty(0, dtype=np.uint8)
        p_ym += n_ym

        n_yg1 = int(np.sum((y8_em == Y8_INTRA_SCENE) | (y8_em == Y8_INTRA_UNIV_S1)))
        f_yg1 = all_y_gains1[p_yg1 : p_yg1 + n_yg1]
        p_yg1 += n_yg1

        n_yid1 = int(np.sum(y8_em == Y8_INTRA_UNIV_S1))
        f_yid1 = all_y_id1[p_yid1 : p_yid1 + n_yid1]
        p_yid1 += n_yid1

        n_ysc = int(np.sum((y8_em == Y8_INTRA_SCENE) | (y8_em == Y8_GLOBAL_RES_S) | (y8_em == Y8_SHIFT_FWD_RES_S)))
        f_ysc = all_y_scene[p_ysc : p_ysc + n_ysc]
        p_ysc += n_ysc

        n_yg2 = int(np.sum(
            (y8_em == Y8_GLOBAL_RES_S) | (y8_em == Y8_GLOBAL_RES_U)
            | (y8_em == Y8_SHIFT_FWD_RES_S) | (y8_em == Y8_SHIFT_FWD_RES_U)
        ))
        f_yg2 = all_y_gains2[p_yg2 : p_yg2 + n_yg2]
        p_yg2 += n_yg2

        n_yid2 = int(np.sum((y8_em == Y8_GLOBAL_RES_U) | (y8_em == Y8_SHIFT_FWD_RES_U)))
        f_yid2 = all_y_id2[p_yid2 : p_yid2 + n_yid2]
        p_yid2 += n_yid2

        n_ydct = int(np.sum(
            (y8_em == Y8_GLOBAL_RES_DCT) | (y8_em == Y8_SHIFT_FWD_RES_DCT)
            | (y8_em == Y8_SHIFT_BI_RES_DCT) | (y8_em == Y8_SHIFT_BWD_RES_DCT)
            | (y8_em == Y8_BG_RES_DCT) | (y8_em == Y8_INTRA_DCT)
        ))
        f_ydct = all_y_dct[p_ydct : p_ydct + n_ydct]
        p_ydct += n_ydct

        slot = int(frame_bg_slot[fidx])
        bg_y_cur = bg_y_list[slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        bg_cr_cur = bg_cr_list[slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        bg_cb_cur = bg_cb_list[slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None

        rec_y_u8, eff_dir_2d, eff_dx_2d, eff_dy_2d, q16_2d, y8_2d = reconstruct_y_plane_v4(
            ny32=ny32, nx32=nx32, frame_type=ftype,
            gmv_fwd_hp=gf, gmv_bwd_hp=gb,
            q32_modes_1d=q32_1d, q16_modes_emitted=q16_em, y8_modes_emitted=y8_em,
            local_mv_dx_hp=lmv_dx, local_mv_dy_hp=lmv_dy,
            means_q=f_ym, gains1_q=f_yg1, ids1=f_yid1, scene_ids=f_ysc,
            gains2_q=f_yg2, ids2=f_yid2, dct_q=f_ydct,
            prev_y_u8=rec_y_cache[ref0] if ref0 >= 0 else None,
            prev_y_hp=None,
            next_y_u8=rec_y_cache[ref1] if ref1 >= 0 else None,
            next_y_hp=None,
            bg_y_u8=bg_y_cur,
            codebook=codebook, scene_atoms_rec=scene_atoms_rec,
            profile=prof, full_lut_y1=full_lut_y1, full_lut_y2=full_lut_y2,
            deblock_enabled=eff_deblock,
        )

        # Chroma Cr & Cb
        cgmv_fwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gf[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gf[1]))),
        )
        cgmv_bwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gb[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gb[1]))),
        )
        c_dir_2d, cdx_2d, cdy_2d = derive_chroma_mvs_v4(eff_dir_2d, eff_dx_2d, eff_dy_2d)
        c_dir_1d, cdx_1d, cdy_1d = c_dir_2d.ravel(), cdx_2d.ravel(), cdy_2d.ravel()

        def _dec_chroma(cm_1d: np.ndarray, prev_c, next_c, bg_c):
            nonlocal p_cm, p_cg1, p_cid1, p_cdct
            # CMODE4_FLAT=6, CMODE4_DICT_S1=7, CMODE4_DCT_INTRA=8, CMODE4_GLOBAL_DCT=9, CMODE4_SHIFT_DCT=10
            n_m = int(np.sum((cm_1d == 6) | (cm_1d == 7) | (cm_1d == 8)))
            f_m = delta_decode_u8(all_c_means[p_cm : p_cm + n_m]) if n_m > 0 else np.empty(0, dtype=np.uint8)
            p_cm += n_m
            n_g = int(np.sum(cm_1d == 7))
            f_g = all_c_gains1[p_cg1 : p_cg1 + n_g]
            f_id = all_c_id1[p_cid1 : p_cid1 + n_g]
            p_cg1 += n_g
            p_cid1 += n_g
            n_d = int(np.sum((cm_1d == 8) | (cm_1d == 9) | (cm_1d == 10)))
            f_d = all_c_dct[p_cdct : p_cdct + n_d]
            p_cdct += n_d
            return reconstruct_chroma_plane_v4(
                ncy, ncx, ftype, cm_1d, cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
                f_m, f_g, f_id, f_d, prev_c, next_c, bg_c, codebook, prof, full_lut_c,
                deblock_enabled=eff_deblock,
            )

        rec_cr = _dec_chroma(
            c_modes_cr[sched_pos],
            rec_cr_cache[ref0] if ref0 >= 0 else None,
            rec_cr_cache[ref1] if ref1 >= 0 else None,
            bg_cr_cur,
        )
        rec_cb = _dec_chroma(
            c_modes_cb[sched_pos],
            rec_cb_cache[ref0] if ref0 >= 0 else None,
            rec_cb_cache[ref1] if ref1 >= 0 else None,
            bg_cb_cur,
        )

        # Hybrid 4:4:4 screen chroma fusion on BG_COPY / HOLD-of-BG regions!
        cr444_cur = bg_cr444_list[slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        cb444_cur = bg_cb444_list[slot] if (bg_slots_count > 0 and slot < bg_slots_count) else None
        q32_2d_cur = q32_1d.reshape(ny32, nx32)
        if cr444_cur is not None and cb444_cur is not None:
            # Upsample 4:2:0 chroma to full res for dynamic regions (webcam/pointer),
            # then restore exact 4:4:4 slide chroma wherever tile matches BG_COPY or static HOLD on BG!
            cr_full = cv2.resize(rec_cr, (pad_w, pad_h), interpolation=cv2.INTER_LINEAR)
            cb_full = cv2.resize(rec_cb, (pad_w, pad_h), interpolation=cv2.INTER_LINEAR)
            q32_at_8 = np.repeat(np.repeat(q32_2d_cur, 4, axis=0), 4, axis=1)
            q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)
            bg_mask_8 = (
                (q32_at_8 == QT_BG_COPY) | (q16_at_8 == QT_BG_COPY) | (y8_2d == Y8_BG_COPY)
                | (q32_at_8 == QT_HOLD_PREV) | (q16_at_8 == QT_HOLD_PREV) | (y8_2d == Y8_HOLD_PREV)
                | (q32_at_8 == QT_HOLD_NEXT) | (q16_at_8 == QT_HOLD_NEXT) | (y8_2d == Y8_HOLD_NEXT)
                | (q32_at_8 == QT_BI_AVG) | (q16_at_8 == QT_BI_AVG) | (y8_2d == Y8_BI_AVG)
            )
            # Only apply 4:4:4 BG chroma where reconstructed Y actually matches cached BG Y closely!
            y_diff_8 = np.abs(rec_y_u8.astype(np.int16) - bg_y_cur.astype(np.int16)).reshape(ny8, 8, nx8, 8).mean(axis=(1, 3))
            use_444_8 = bg_mask_8 & (y_diff_8 <= 1.5)
            use_444_px = np.repeat(np.repeat(use_444_8, 8, axis=0), 8, axis=1)
            cr_full[use_444_px] = cr444_cur[use_444_px]
            cb_full[use_444_px] = cb444_cur[use_444_px]
            ycrcb_full = np.stack([rec_y_u8, cr_full, cb_full], axis=-1)
            frames_bgr[fidx] = cv2.cvtColor(ycrcb_full, cv2.COLOR_YCrCb2BGR)[:orig_h, :orig_w]
        else:
            frames_bgr[fidx] = ycrcb_420_to_bgr(rec_y_u8, rec_cr, rec_cb, orig_h, orig_w)

        if overlay_maps is not None:
            overlay_maps[fidx] = {
                "frame_type": ftype,
                "q32_modes": q32_2d_cur.copy(),
                "q16_modes": q16_2d.copy(),
                "y8_modes": y8_2d.copy(),
                "bg_slot": slot if (bg_slots_count > 0 and slot < bg_slots_count) else -1,
                "bg_slots_count": bg_slots_count,
                "bg_screen_mode": bool(flags & FLAG_V5_SCREEN_MODE),
            }

        if ftype != FTYPE_B:
            rec_y_cache[fidx] = rec_y_u8
            rec_cr_cache[fidx] = rec_cr
            rec_cb_cache[fidx] = rec_cb
        if ftype == FTYPE_B and ref0 >= 0:
            rec_y_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)
        elif ftype == FTYPE_I:
            for k_old in list(rec_y_cache.keys()):
                if k_old != fidx:
                    rec_y_cache.pop(k_old, None)
                    rec_cr_cache.pop(k_old, None)
                    rec_cb_cache.pop(k_old, None)
        elif not enable_bframes and ref0 >= 0:
            rec_y_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)

    frame_reconstruct_sec = max(1e-9, time.perf_counter() - t2)
    decode_sec = max(1e-9, time.perf_counter() - t_total0)

    return {
        "frames_bgr": frames_bgr,
        "audio_bytes": raw_streams[S5_AUDIO] if raw_streams[S5_AUDIO] else None,
        "audio_codec": AUDIO_CODEC_ID_TO_NAME.get(audio_codec_id),
        "header": {
            "version": version,
            "profile": base_prof.name,
            "width": orig_w,
            "height": orig_h,
            "frame_count": n_frames,
            "bg_slots_count": bg_slots_count,
            "bg_screen_mode": bool(flags & FLAG_V5_SCREEN_MODE),
        },
        "verified": True,
        "decode_sec": decode_sec,
        "decode_fps": n_frames / decode_sec,
        "decode_timing_breakdown": {
            "verify_and_read_sec": verify_and_read_sec,
            "entropy_decompress_sec": entropy_decompress_sec,
            "frame_reconstruct_sec": frame_reconstruct_sec,
        },
        "overlay_maps": overlay_maps,
        "bg_frames_bgr": bg_frames_bgr,
    }


def render_v5_overlay(frame_bgr: np.ndarray, overlay_map: Dict[str, Any]) -> np.ndarray:
    """Render Quadtree + Multi-BG slot badge overlay for v5.0."""
    out = render_v4_overlay(frame_bgr, overlay_map)
    slot = overlay_map.get("bg_slot", -1)
    n_slots = overlay_map.get("bg_slots_count", 0)
    scr = overlay_map.get("bg_screen_mode", False)
    if slot >= 0 and n_slots > 0:
        tag = f"MULTI-BG Slot #{slot}/{n_slots}" + (" [SCREEN]" if scr else " [PHOTO]")
        h, w = out.shape[:2]
        cv2.rectangle(out, (w - 245, 4), (w - 6, 26), (10, 28, 36), -1)
        cv2.rectangle(out, (w - 245, 4), (w - 6, 26), (45, 212, 191), 1)
        cv2.putText(out, tag, (w - 238, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (94, 234, 212), 1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    import tempfile
    import benchmark_lmvq as bm1
    import benchmark_v4 as bm4

    cb_path = _THIS_DIR / "universal_codebook.npz"
    print("=== Smoke-Test LaMosca-VQ v5.0 ===")

    # 1. Multi-slide lecture clip (40 frames: 20 slide 0 + 20 slide 1)
    lec_all, lec_fps = bm4.generate_lecture_pip_clip(n_frames=120, fps=24.0)
    lec_sub = lec_all[:20] + lec_all[96:116]  # 20 frames Slide 0 + 20 frames Slide 1!
    with tempfile.TemporaryDirectory(prefix="lmvq5_smoke_") as tmp:
        f_lec = Path(tmp) / "lec.lmvq5"
        d1 = encode_frames_v5(lec_sub, f_lec, cb_path, profile="balanced", fps=lec_fps)
        dec1 = decode_lmvq_v5(f_lec, cb_path, return_overlay_maps=True)
        psnr1, ssim1 = bm1.eval_psnr_ssim_bgr(lec_sub, dec1["frames_bgr"])
        print(
            f"  [2-Slide Lecture 40f] size={d1['video_bytes']/1024:.1f} KB | "
            f"PSNR={psnr1:.2f} dB | SSIM={ssim1:.4f} | BG_slots={d1['bg_slots_count']} "
            f"(BG_COPY={d1['predictor_pct']['bg_copy']:.1f}%, screen={d1['bg_screen_mode']}) | "
            f"IBC={d1['screen_tool_pct']['ibc_bg_pct']:.1f}% PAL2={d1['screen_tool_pct']['pal2_pct']:.1f}% PAL4={d1['screen_tool_pct']['pal4_pct']:.1f}% | "
            f"rANS_wins={d1['entropy_stats']['rans_wins']} | Dec={dec1['decode_fps']:.1f} fps"
        )
        assert d1["bg_slots_count"] == 2, f"Expected 2 BG slots, got {d1['bg_slots_count']}"
        assert dec1["verified"]

        # 2. Handheld smartphone non-regression (15 frames)
        ph_frames, ph_fps = bm1.load_clip_frames(
            _THIS_DIR.parent / "sample_handheld_phone.mp4",
            start_sec=15.0, duration_sec=0.55, target_max_side=640, force_portrait=True,
        )
        f_ph = Path(tmp) / "ph.lmvq5"
        d2 = encode_frames_v5(ph_frames, f_ph, cb_path, profile="compact", fps=ph_fps)
        dec2 = decode_lmvq_v5(f_ph, cb_path)
        psnr2, ssim2 = bm1.eval_psnr_ssim_bgr(ph_frames, dec2["frames_bgr"])
        print(
            f"  [Phone Handheld 15f ] size={d2['video_bytes']/1024:.1f} KB | "
            f"PSNR={psnr2:.2f} dB | SSIM={ssim2:.4f} | BG_slots={d2['bg_slots_count']} | "
            f"rANS_wins={d2['entropy_stats']['rans_wins']} | Dec={dec2['decode_fps']:.1f} fps"
        )
        assert d2["bg_slots_count"] == 0
    print("SMOKE-TEST v5.0 PASSED 100%!")
