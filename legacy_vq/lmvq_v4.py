#!/usr/bin/env python3
"""
LaMosca-VQ (LMVQ) v4.0 — Hybrid 4th-Generation Proprietary Video Codec
======================================================================
100% Proprietary Video Codec (Pure Python / NumPy / PyTorch) — ZERO FFmpeg for video
compression or decompression! 100% Bit-Exact Encoder == Decoder (`max_abs_diff == 0`).

Unifies in a single fast, clean engine:
  1. Persistent Background Memory (`BG_MEMORY`, auto-detected):
     - Pixel-wise temporal median over up to 15 evenly sampled frames.
     - Automatically activates when >= 18% of sampled 8x8 Y tiles match median with MSE <= 30.
     - Encodes one clean high-quality BG reference frame (`STREAM_BG_FRAME`); 0-byte overhead
       when inactive (handheld / scene-cut clips).
     - Every 32x32, 16x16, and 8x8 block (P, B, and even I frames!) can copy directly from
       `bg_rec` with `BG_COPY` (0 MV bits!) or refine it via `BG_RES_DCT`.

  2. Hierarchical Temporal Bi-Prediction (`I - B - P - B - P ...`):
     - Even frames (`0, 2, 4, ...`) are `I` (at `keyint`) or `P` frames referencing `prev_p`.
     - Odd frames (`1, 3, 5, ...`) are `B` frames coded right after `(prev_p, next_p)` with:
       * Zero-MV predictors at 32/16/8: `HOLD_PREV`, `HOLD_NEXT`, `BI_AVG`, `BI_GMC`, `BG_COPY`.
       * Local half-pixel shifts: `SHIFT_FWD`, `SHIFT_BWD`, and 1-MV mirror `SHIFT_BI`
         (`(shift(prev, +mv) + shift(next, -mv) + 1) >> 1`).
       * Hierarchical RDO (`lambda_b = 1.30 * lambda_p`) — zero temporal error propagation!
     - 4:2:0 Chroma inherits `HOLD_PREV`, `BG_COPY`, `GLOBAL`/`BI_GMC`, `HOLD_NEXT`, `BI_AVG`,
       and `SHIFT` (derived from overlying 2x2 Y MVs) for FREE, plus sparse `CDCT_8`!

  3. Sparse Continuous 8x8 Hybrid DCT Residual (`HYBRID_DCT`, 100% Pure NumPy):
     - Orthonormal 2D DCT-II `T64 = kron(D, D)` + Zig-Zag scan (`K_dct = 16` or `24` for Y,
       `K_cdct = 8` for Cr/Cb), dead-zone quantization to `int8`, band-separated `(K, N)`
       transposition for maximal LZMA2 zero-run compression.
     - Direct Lagrangian RDO competition on every 8x8 leaf between:
       * Pure predictor (0 residual bits)
       * Predictor + Adaptive Scene Mini-Dictionary (1B token)
       * Predictor + Universal `y_stage2` (2B token)
       * Predictor + Sparse `HYBRID_DCT` (`6 + 4 * nnz` bits)
       * Intra (`FLAT`, `SCENE_DICT`, `UNIV_S1`, `HYBRID_DCT_INTRA`).

Container `.lmvq4`:
  - Magic `b"LMV4"`, `version=4`, 48B Header, 23 streams (22 LZMA2 + 1 raw audio),
    44B Footer (`total_size` + `BLAKE2b-256` + `CRC32`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

# Ensure sibling imports work regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
_APP_DIR = _THIS_DIR.parent / "LaMosca_App"
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if _APP_DIR.is_dir() and str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from lmvq_codec import (  # noqa: E402
    BLOCK_SIZE,
    FOOTER_STRUCT,
    HEADER_STRUCT,
    MV_SEARCH_RADIUS,
    STREAM_HDR_STRUCT,
    UniversalCodebook,
    bgr_to_ycrcb_420,
    blocks_to_plane,
    build_gain_lut,
    compress_stream,
    deblock_plane_u8,
    decompress_stream,
    delta_decode_u8,
    delta_encode_u8,
    dequantize_gains,
    plane_to_blocks,
    quantize_gains,
    vq_signed_search,
    ycrcb_420_to_bgr,
)
from lmvq_v2 import (  # noqa: E402
    MV_HP_RADIUS,
    build_halfpel_padded_planes,
    dequantize_scene_dict,
    fetch_halfpel_blocks,
    fetch_halfpel_blocks_direct,
    render_scene_codebook_grid,
)
from lmvq_v3 import (  # noqa: E402
    AUDIO_CODEC_ID_TO_NAME,
    AUDIO_CODEC_NAME_TO_ID,
    AUDIO_CODEC_NONE,
    _build_block_flat_indices,
    _fetch_full_frame_halfpel,
    _plane_to_blocks_sz,
    _round_half_away_div2,
    _search_block_motion_v3,
    bgr_to_ycrcb_420_v3,
    estimate_global_mv_hp,
    export_decoded_mp4,
    extract_audio_from_video,
    pad_dimensions_32,
    train_scene_dictionary_v3,
)

# ---------------------------------------------------------------------------
# Constants & Format Definitions (.lmvq4 v4.0)
# ---------------------------------------------------------------------------

LMVQ4_MAGIC = b"LMV4"
LMVQ4_VERSION = 4
SUPERBLOCK_SIZE = 32

# Frame types
FTYPE_I = 0
FTYPE_P = 1
FTYPE_B = 2

# Header flags (uint8)
FLAG_V4_BG_MEMORY = 1 << 0
FLAG_V4_BFRAMES = 1 << 1
FLAG_V4_HYBRID_DCT = 1 << 2
FLAG_V4_SCENE_DICT = 1 << 3
FLAG_V4_DEBLOCK = 1 << 4
FLAG_V4_HAS_AUDIO = 1 << 5

# Quadtree 32x32 and 16x16 modes (identical enum 0..8 for clean symmetry!)
QT_HOLD_PREV = 0
QT_BG_COPY = 1
QT_GLOBAL = 2       # P: gmc(prev_p, gmv_fwd); B: bi_gmc(prev_p, next_p)
QT_SHIFT_FWD = 3    # 1 local MV on prev_p
QT_HOLD_NEXT = 4    # B only: next_p
QT_BI_AVG = 5       # B only: (prev_p + next_p + 1) >> 1
QT_SHIFT_BWD = 6    # B only: 1 local MV on next_p
QT_SPLIT = 7        # Split into 4 children
QT_SHIFT_BI = 8     # B only: 1 local MV (+mv on prev_p, -mv on next_p) averaged

# Leaf 8x8 Y modes (0..20)
Y8_HOLD_PREV = 0
Y8_BG_COPY = 1
Y8_GLOBAL = 2           # P: GMC; B: BI_GMC
Y8_HOLD_NEXT = 3        # B only
Y8_BI_AVG = 4           # B only
Y8_SHIFT_FWD = 5
Y8_SHIFT_BWD = 6        # B only
Y8_SHIFT_BI = 7         # B only
Y8_GLOBAL_RES_S = 8     # GLOBAL/BI_GMC + Scene Dict atom
Y8_GLOBAL_RES_U = 9     # GLOBAL/BI_GMC + Univ y_stage2 atom
Y8_GLOBAL_RES_DCT = 10  # GLOBAL/BI_GMC + Sparse Hybrid DCT
Y8_SHIFT_FWD_RES_S = 11
Y8_SHIFT_FWD_RES_U = 12
Y8_SHIFT_FWD_RES_DCT = 13
Y8_SHIFT_BI_RES_DCT = 14   # B only: mirror bi-shift + Sparse Hybrid DCT
Y8_SHIFT_BWD_RES_DCT = 15  # B only: bwd shift + Sparse Hybrid DCT
Y8_INTRA_FLAT = 16
Y8_INTRA_SCENE = 17
Y8_INTRA_UNIV_S1 = 18
Y8_INTRA_DCT = 19       # mean + Sparse Hybrid DCT
Y8_BG_RES_DCT = 20      # BG_COPY + Sparse Hybrid DCT
NUM_Y8_MODES_V4 = 21

# Chroma 4:2:0 (8x8 == 16x16 Y) modes (0..10)
CMODE4_HOLD_PREV = 0
CMODE4_BG_COPY = 1
CMODE4_GLOBAL = 2       # P: GMC; B: BI_GMC
CMODE4_SHIFT = 3        # Free inherited 16x16 Y MV (fwd / bwd / bi)
CMODE4_HOLD_NEXT = 4    # B only
CMODE4_BI_AVG = 5       # B only
CMODE4_FLAT = 6
CMODE4_DICT_S1 = 7
CMODE4_DCT_INTRA = 8
CMODE4_GLOBAL_DCT = 9
CMODE4_SHIFT_DCT = 10

# Motion direction codes for chroma inheritance
DIR_NONE = 0
DIR_FWD = 1
DIR_BWD = 2
DIR_BI = 3

# Stream IDs inside .lmvq4 container (23 streams: 0..22)
STREAM_BG_FRAME = 0
STREAM_Q32_MODES = 1
STREAM_Q16_MODES = 2
STREAM_Y8_MODES = 3
STREAM_GLOBAL_MV = 4
STREAM_LOCAL_MVS = 5
STREAM_Y_MEANS = 6
STREAM_Y_GAINS1 = 7
STREAM_Y_ID1_LO = 8
STREAM_Y_ID1_HI = 9
STREAM_Y_SCENE_ID = 10
STREAM_Y_GAINS2 = 11
STREAM_Y_ID2_LO = 12
STREAM_Y_ID2_HI = 13
STREAM_Y_DCT_COEFFS = 14
STREAM_C_MODES = 15
STREAM_C_MEANS = 16
STREAM_C_GAINS1 = 17
STREAM_C_ID1_LO = 18
STREAM_C_ID1_HI = 19
STREAM_C_DCT_COEFFS = 20
STREAM_SCENE_DICT = 21
STREAM_AUDIO = 22
NUM_STREAMS_V4 = 23

# ---------------------------------------------------------------------------
# Pure-NumPy 8x8 Orthonormal 2D DCT-II Basis & Zig-Zag Order (100% Deterministic)
# ---------------------------------------------------------------------------

def _build_dct8_basis() -> Tuple[np.ndarray, np.ndarray]:
    """Return orthonormal 1D DCT-II (8,8) `D` and 2D basis `T64 = kron(D, D)` in float32."""
    n = 8
    k = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    d = np.cos(math.pi * (2.0 * x + 1.0) * k / (2.0 * n))
    d[0, :] *= math.sqrt(1.0 / n)
    d[1:, :] *= math.sqrt(2.0 / n)
    t64 = np.kron(d, d).astype(np.float32)
    return d.astype(np.float32), np.ascontiguousarray(t64)


DCT8_1D, T64_DCT = _build_dct8_basis()

ZZ_IDX = np.array(
    [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)

# Pre-sliced forward/inverse DCT basis tables for every supported K
_T64_ZZ_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
for _k in (8, 12, 16, 24, 32):
    _basis = np.ascontiguousarray(T64_DCT[ZZ_IDX[:_k]], dtype=np.float32)      # (K, 64)
    _basis_T = np.ascontiguousarray(_basis.T, dtype=np.float32)               # (64, K)
    _T64_ZZ_CACHE[_k] = (_basis_T, _basis)

K_CDCT = 8       # Chroma sparse DCT coefficients (top 8 zig-zag)
K_BG_Y_DCT = 32  # Persistent BG frame Y DCT coefficients (high-fidelity, coded once!)
K_BG_C_DCT = 12  # Persistent BG frame Cr/Cb DCT coefficients


def dct_quantize_blocks(
    res_f32: np.ndarray, k_dct: int, q_step: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized forward 8x8 DCT -> top-K zig-zag -> dead-zone int8 quantize -> exact inverse DCT.
    Returns `(q_i8 (N, K), rec_f32 (N, 64), nnz (N,))`.
    """
    basis_T, basis = _T64_ZZ_CACHE[k_dct]
    coeffs = res_f32 @ basis_T
    inv_q = np.float32(1.0 / q_step)
    q_f = np.trunc(coeffs * inv_q + np.sign(coeffs) * np.float32(0.22))
    q_i8 = np.clip(q_f, -127.0, 127.0).astype(np.int8)
    rec = (q_i8.astype(np.float32) * np.float32(q_step)) @ basis
    nnz = np.count_nonzero(q_i8, axis=1).astype(np.float32)
    return q_i8, rec, nnz


def dct_dequantize_blocks(q_i8: np.ndarray, k_dct: int, q_step: float) -> np.ndarray:
    """Deterministic inverse DCT from quantized int8 zig-zag coefficients `(N, K)` -> `(N, 64)`."""
    if q_i8.shape[0] == 0:
        return np.empty((0, 64), dtype=np.float32)
    _, basis = _T64_ZZ_CACHE[k_dct]
    return (q_i8.astype(np.float32) * np.float32(q_step)) @ basis


# ---------------------------------------------------------------------------
# Lagrangian RDO Bit Cost Model (Calibrated to Band-Separated LZMA2 Entropy)
# ---------------------------------------------------------------------------

# 32x32 superblock costs (covers 16 tiles = 1024 px)
BITS_Q32_ZERO_MV = 1.1       # HOLD_PREV / BG_COPY / GLOBAL / HOLD_NEXT / BI_AVG / BI_GMC
BITS_Q32_BG_COPY = 1.05      # Slight tie-break preference for static BG_COPY
BITS_Q32_SHIFT_PRED = 4.2
BITS_Q32_SHIFT_NEAR = 5.6
BITS_Q32_SHIFT = 7.4
BITS_Q32_SPLIT = 2.0

# 16x16 block costs (covers 4 tiles = 256 px)
BITS_Q16_ZERO_MV = 1.5
BITS_Q16_BG_COPY = 1.45
BITS_Q16_SHIFT_PRED = 4.8
BITS_Q16_SHIFT_NEAR = 6.2
BITS_Q16_SHIFT = 8.0
BITS_Q16_SPLIT = 2.2

# 8x8 leaf tile costs
BITS_Y8_ZERO_MV = 2.4
BITS_Y8_BG_COPY = 2.35
BITS_Y8_SHIFT_PRED = 6.6
BITS_Y8_SHIFT_NEAR = 8.2
BITS_Y8_SHIFT = 9.8
BITS_Y8_RES_SCENE_EXTRA = 13.5   # 1B gain2 + 1B scene_id
BITS_Y8_RES_UNIV_EXTRA = 16.5    # 1B gain2 + 10b y_stage2
BITS_Y8_INTRA_FLAT = 8.2
BITS_Y8_INTRA_SCENE = 19.0
BITS_Y8_INTRA_UNIV_S1 = 24.0
BITS_Y8_DCT_BASE = 8.5           # Mode overhead + sparse band context
BITS_Y8_DCT_PER_NNZ = 5.2        # Per non-zero quantized DCT coefficient

# 4:2:0 Chroma 8x8 tile costs
CBITS4_ZERO_MV = 0.9
CBITS4_SHIFT = 1.4
CBITS4_FLAT = 6.5
CBITS4_DICT_S1 = 18.5
CBITS4_DCT_BASE = 7.0
CBITS4_DCT_PER_NNZ = 4.8


# ---------------------------------------------------------------------------
# Codec Profiles (v4.0)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ProfileConfigV4:
    profile_id: int
    name: str
    keyint: int                 # Always even so I-B-P-B-P aligns cleanly!
    lambda_p: float             # Lagrangian multiplier for P & I frames
    lambda_b_scale: float       # Hierarchical B-frame multiplier (1.30x)
    lambda_chroma_scale: float
    k_dct: int                  # 16 (compact/balanced) or 24 (faithful)
    q_dct_y: float              # Uniform dead-zone step for Y Hybrid DCT
    q_dct_c: float              # Uniform dead-zone step for Cr/Cb Hybrid DCT
    q_dct_bg_y: float           # High-fidelity step for persistent BG frame Y
    q_dct_bg_c: float           # High-fidelity step for persistent BG frame Cr/Cb
    q_mean_y: int
    gain_step_y1: float
    gain_step_y2: float
    q_mean_c: int
    gain_step_c: float
    deblock_enabled: bool
    deblock_thresh_y: int
    deblock_max_delta_y: int
    deblock_thresh_c: int
    deblock_max_delta_c: int


PROFILES_V4: Dict[str, ProfileConfigV4] = {
    "compact": ProfileConfigV4(
        profile_id=0,
        name="compact",
        keyint=150,
        lambda_p=3.2,
        lambda_b_scale=1.30,
        lambda_chroma_scale=1.25,
        k_dct=16,
        q_dct_y=26.0,
        q_dct_c=24.0,
        q_dct_bg_y=14.0,
        q_dct_bg_c=14.0,
        q_mean_y=2,
        gain_step_y1=8.0,
        gain_step_y2=7.0,
        q_mean_c=2,
        gain_step_c=7.0,
        deblock_enabled=True,
        deblock_thresh_y=12,
        deblock_max_delta_y=3,
        deblock_thresh_c=8,
        deblock_max_delta_c=2,
    ),
    "balanced": ProfileConfigV4(
        profile_id=1,
        name="balanced",
        keyint=120,
        lambda_p=1.5,
        lambda_b_scale=1.30,
        lambda_chroma_scale=1.20,
        k_dct=16,
        q_dct_y=18.0,
        q_dct_c=16.0,
        q_dct_bg_y=10.0,
        q_dct_bg_c=10.0,
        q_mean_y=1,
        gain_step_y1=5.5,
        gain_step_y2=4.5,
        q_mean_c=2,
        gain_step_c=5.0,
        deblock_enabled=True,
        deblock_thresh_y=10,
        deblock_max_delta_y=2,
        deblock_thresh_c=7,
        deblock_max_delta_c=2,
    ),
    "faithful": ProfileConfigV4(
        profile_id=2,
        name="faithful",
        keyint=90,
        lambda_p=0.55,
        lambda_b_scale=1.30,
        lambda_chroma_scale=1.10,
        k_dct=24,
        q_dct_y=12.0,
        q_dct_c=12.0,
        q_dct_bg_y=8.0,
        q_dct_bg_c=8.0,
        q_mean_y=1,
        gain_step_y1=3.0,
        gain_step_y2=2.5,
        q_mean_c=1,
        gain_step_c=2.5,
        deblock_enabled=True,
        deblock_thresh_y=7,
        deblock_max_delta_y=2,
        deblock_thresh_c=5,
        deblock_max_delta_c=1,
    ),
}

PROFILE_V4_BY_ID: Dict[int, ProfileConfigV4] = {p.profile_id: p for p in PROFILES_V4.values()}


# ---------------------------------------------------------------------------
# Hierarchical Coding Schedule (Exact Same Order in Encoder & Decoder)
# ---------------------------------------------------------------------------

def build_coding_schedule(
    n_frames: int, keyint: int, enable_bframes: bool
) -> List[Tuple[int, int, int, int]]:
    """
    Return deterministic list of `(frame_idx, frame_type, ref0_idx, ref1_idx)` in coding order.
      - `FTYPE_I`: `ref0 = -1, ref1 = -1`
      - `FTYPE_P`: `ref0 = prev_anchor_idx, ref1 = -1`
      - `FTYPE_B`: `ref0 = prev_anchor_idx, ref1 = next_anchor_idx`
    """
    if n_frames <= 0:
        return []
    ki = max(2, int(keyint))
    if ki % 2 != 0:
        ki += 1

    schedule: List[Tuple[int, int, int, int]] = []
    if not enable_bframes:
        for t in range(n_frames):
            if t == 0 or (t % ki == 0):
                schedule.append((t, FTYPE_I, -1, -1))
            else:
                schedule.append((t, FTYPE_P, t - 1, -1))
        return schedule

    for g0 in range(0, n_frames, ki):
        g1 = min(g0 + ki, n_frames)
        schedule.append((g0, FTYPE_I, -1, -1))
        prev_anchor = g0
        p_idx = g0 + 2
        while p_idx < g1:
            schedule.append((p_idx, FTYPE_P, prev_anchor, -1))
            schedule.append((p_idx - 1, FTYPE_B, prev_anchor, p_idx))
            prev_anchor = p_idx
            p_idx += 2
        if prev_anchor < g1 - 1:
            # Odd trailing frame without a following P-frame -> encode as P-frame
            schedule.append((g1 - 1, FTYPE_P, prev_anchor, -1))

    return schedule


# ---------------------------------------------------------------------------
# Innovation 1: Persistent Background Memory (`BG_MEMORY`)
# ---------------------------------------------------------------------------

def _encode_bg_plane(
    plane_f32: np.ndarray, k_dct: int, q_step: float, q_mean: int, lam_bg: float
) -> bytes:
    """Encode a single BG plane (Y, Cr, or Cb) with 8x8 FLAT vs sparse DCT_INTRA."""
    blocks = plane_to_blocks(plane_f32)
    n_blk = blocks.shape[0]
    means = blocks.mean(axis=1)
    means_q = np.clip(np.rint(means / float(q_mean)), 0.0, 255.0).astype(np.uint8)
    means_rec = np.minimum(means_q.astype(np.float32) * np.float32(q_mean), np.float32(255.0))

    res = blocks - means_rec[:, None]
    mse_flat = np.mean(res * res, axis=1)
    q_i8, rec_ac, nnz = dct_quantize_blocks(res, k_dct, q_step)
    err_dct = res - rec_ac
    mse_dct = np.mean(err_dct * err_dct, axis=1)

    cost_flat = mse_flat + np.float32(lam_bg * 1.0)
    cost_dct = mse_dct + np.float32(lam_bg) * (np.float32(2.0) + np.float32(3.5) * nnz)
    use_dct = (cost_dct < cost_flat) & (nnz > 0)

    flags = use_dct.astype(np.uint8)
    dct_active = q_i8[use_dct]  # (n_act, k_dct)
    # Band-separated transpose (k_dct, n_act) for strong LZMA2 compression
    dct_band = np.ascontiguousarray(dct_active.T).tobytes() if dct_active.shape[0] > 0 else b""
    means_delta = delta_encode_u8(means_q).tobytes()
    header = struct.pack("<II", n_blk, int(dct_active.shape[0]))
    return header + flags.tobytes() + means_delta + dct_band


def _decode_bg_plane(
    buf: bytes, offset: int, ny: int, nx: int, k_dct: int, q_step: float, q_mean: int
) -> Tuple[np.ndarray, int]:
    """Deterministic BG plane decoder -> exact uint8 `(ny*8, nx*8)` plane."""
    n_blk, n_act = struct.unpack_from("<II", buf, offset)
    offset += 8
    if n_blk != ny * nx:
        raise ValueError(f"BG plane block count mismatch: {n_blk} != {ny * nx}")
    flags = np.frombuffer(buf, dtype=np.uint8, count=n_blk, offset=offset).copy()
    offset += n_blk
    means_delta = np.frombuffer(buf, dtype=np.uint8, count=n_blk, offset=offset)
    offset += n_blk
    means_q = delta_decode_u8(means_delta)
    means_rec = np.minimum(means_q.astype(np.float32) * np.float32(q_mean), np.float32(255.0))

    rec_blocks = np.broadcast_to(means_rec[:, None], (n_blk, 64)).copy()
    if n_act > 0:
        n_bytes = n_act * k_dct
        dct_band = np.frombuffer(buf, dtype=np.int8, count=n_bytes, offset=offset).reshape(k_dct, n_act)
        offset += n_bytes
        q_i8 = np.ascontiguousarray(dct_band.T)
        rec_blocks[flags == 1] += dct_dequantize_blocks(q_i8, k_dct, q_step)

    plane_u8 = np.clip(np.rint(blocks_to_plane(rec_blocks, ny, nx)), 0.0, 255.0).astype(np.uint8)
    return plane_u8, offset


def encode_bg_frame_payload(
    bg_y_f32: np.ndarray,
    bg_cr_f32: np.ndarray,
    bg_cb_f32: np.ndarray,
    profile: ProfileConfigV4,
) -> bytes:
    """Serialize persistent BG frame (Y, Cr, Cb) into a single compact uncompressed byte buffer."""
    lam_bg_y = max(0.20, profile.lambda_p * 0.40)
    lam_bg_c = max(0.30, profile.lambda_p * 0.55)
    py = _encode_bg_plane(bg_y_f32, K_BG_Y_DCT, profile.q_dct_bg_y, profile.q_mean_y, lam_bg_y)
    pcr = _encode_bg_plane(bg_cr_f32, K_BG_C_DCT, profile.q_dct_bg_c, profile.q_mean_c, lam_bg_c)
    pcb = _encode_bg_plane(bg_cb_f32, K_BG_C_DCT, profile.q_dct_bg_c, profile.q_mean_c, lam_bg_c)
    return py + pcr + pcb


def decode_bg_frame_payload(
    payload: bytes, ny8: int, nx8: int, profile: ProfileConfigV4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode persistent BG frame bit-identically in encoder and decoder."""
    ncy, ncx = ny8 // 2, nx8 // 2
    off = 0
    bg_y, off = _decode_bg_plane(payload, off, ny8, nx8, K_BG_Y_DCT, profile.q_dct_bg_y, profile.q_mean_y)
    bg_cr, off = _decode_bg_plane(payload, off, ncy, ncx, K_BG_C_DCT, profile.q_dct_bg_c, profile.q_mean_c)
    bg_cb, off = _decode_bg_plane(payload, off, ncy, ncx, K_BG_C_DCT, profile.q_dct_bg_c, profile.q_mean_c)
    return bg_y, bg_cr, bg_cb


def detect_and_build_bg_memory(
    y_frames: Sequence[np.ndarray],
    cr_frames: Sequence[np.ndarray],
    cb_frames: Sequence[np.ndarray],
    profile: ProfileConfigV4,
    match_mse_thresh: float = 30.0,
    min_match_ratio: float = 0.18,
    max_samples: int = 15,
) -> Tuple[bool, bytes, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Sample up to 15 evenly spaced frames, compute temporal median, and check the fraction
    of 8x8 Y tiles with MSE <= 30.0. Also checks textured tiles (`std >= 4.0`) so handheld
    camera shake on flat walls/sky does not falsely trigger BG_MEMORY (0B overhead!).
    """
    n_frames = len(y_frames)
    if n_frames < 4:
        return False, b"", None, None, None

    n_samp = min(n_frames, max_samples)
    samp_idx = np.unique(np.linspace(0, n_frames - 1, num=n_samp, dtype=int))
    ys = np.stack([y_frames[int(i)] for i in samp_idx], axis=0)
    bg_y_orig = np.median(ys, axis=0).astype(np.float32)

    bg_blks = plane_to_blocks(bg_y_orig)
    bg_std = np.std(bg_blks, axis=1)
    tex_mask = bg_std >= 4.0
    n_tex = int(np.sum(tex_mask))

    match_count = 0
    total_tiles = 0
    tex_match_count = 0
    tex_total = 0
    for i in range(ys.shape[0]):
        diff = plane_to_blocks(ys[i]) - bg_blks
        mse = np.mean(diff * diff, axis=1)
        m_ok = mse <= match_mse_thresh
        match_count += int(np.sum(m_ok))
        total_tiles += int(mse.size)
        if n_tex > 0:
            tex_match_count += int(np.sum(m_ok & tex_mask))
            tex_total += n_tex

    match_ratio = float(match_count) / float(max(1, total_tiles))
    tex_match_ratio = float(tex_match_count) / float(max(1, tex_total)) if tex_total > 0 else match_ratio
    if match_ratio < min_match_ratio or tex_match_ratio < 0.22:
        return False, b"", None, None, None

    crs = np.stack([cr_frames[int(i)] for i in samp_idx], axis=0)
    cbs = np.stack([cb_frames[int(i)] for i in samp_idx], axis=0)
    bg_cr_orig = np.median(crs, axis=0).astype(np.float32)
    bg_cb_orig = np.median(cbs, axis=0).astype(np.float32)

    h_pad, w_pad = bg_y_orig.shape
    payload = encode_bg_frame_payload(bg_y_orig, bg_cr_orig, bg_cb_orig, profile)
    bg_y_u8, bg_cr_u8, bg_cb_u8 = decode_bg_frame_payload(payload, h_pad // 8, w_pad // 8, profile)
    return True, payload, bg_y_u8, bg_cr_u8, bg_cb_u8


# ---------------------------------------------------------------------------
# Deterministic Integer Bi-Prediction Helpers (100% Bit-Exact!)
# ---------------------------------------------------------------------------

def _avg_u8_det(a_u8: np.ndarray, b_u8: np.ndarray) -> np.ndarray:
    """Exact deterministic integer average: `(a + b + 1) >> 1` as uint8."""
    return ((a_u8.astype(np.uint16) + b_u8.astype(np.uint16) + np.uint16(1)) >> np.uint16(1)).astype(np.uint8)


def _fetch_plane_hp_or_direct(
    plane_u8: np.ndarray,
    plane_hp: Optional[Tuple[np.ndarray, int, int]],
    dx_hp: int,
    dy_hp: int,
) -> np.ndarray:
    """Fetch full shifted plane `(h, w)` uint8 bit-identically via prebuilt hp or direct fetch."""
    if dx_hp == 0 and dy_hp == 0:
        return plane_u8
    h_pad, w_pad = plane_u8.shape
    if plane_hp is not None:
        hp_1d_u8, stride, plane_size = plane_hp
        return _fetch_full_frame_halfpel(
            hp_1d_u8, h_pad, w_pad, stride, plane_size, dx_hp, dy_hp, MV_SEARCH_RADIUS
        )
    # Fast direct full-plane half-pel shift identical to build_halfpel_padded_planes + slice
    hp_1d_u8, stride, plane_size = build_halfpel_padded_planes(plane_u8, MV_SEARCH_RADIUS)
    return _fetch_full_frame_halfpel(
        hp_1d_u8, h_pad, w_pad, stride, plane_size, dx_hp, dy_hp, MV_SEARCH_RADIUS
    )


def _fetch_blocks_hp_or_direct(
    plane_u8: np.ndarray,
    plane_hp: Optional[Tuple[np.ndarray, int, int]],
    tile_idx: np.ndarray,
    nx: int,
    dx_hp: np.ndarray,
    dy_hp: np.ndarray,
) -> np.ndarray:
    """Fetch 8x8 blocks at half-pixel MVs bit-identically via prebuilt hp or direct fetch."""
    if tile_idx.size == 0:
        return np.empty((0, 64), dtype=np.uint8)
    if plane_hp is not None:
        hp_1d_u8, stride, plane_size = plane_hp
        return fetch_halfpel_blocks(
            hp_1d_u8, stride, plane_size, tile_idx, nx, dx_hp, dy_hp, MV_SEARCH_RADIUS
        )
    return fetch_halfpel_blocks_direct(
        plane_u8, tile_idx, nx, dx_hp, dy_hp, MV_SEARCH_RADIUS
    )


def _clip_mv_hp(v: np.ndarray) -> np.ndarray:
    return np.clip(v.astype(np.int32), -MV_HP_RADIUS, MV_HP_RADIUS).astype(np.int8)


def derive_chroma_mvs_v4(
    eff_dir_2d: np.ndarray,
    eff_dx_2d: np.ndarray,
    eff_dy_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive 4:2:0 chroma motion direction (`DIR_NONE/FWD/BWD/BI`) and half-chroma-pel MVs
    `(cdx, cdy)` deterministically from the overlying 2x2 group of 8x8 Y tiles.
    """
    ny8, nx8 = eff_dir_2d.shape
    ncy, ncx = ny8 // 2, nx8 // 2
    d_g = eff_dir_2d.reshape(ncy, 2, ncx, 2)
    dx_g = eff_dx_2d.astype(np.int32).reshape(ncy, 2, ncx, 2)
    dy_g = eff_dy_2d.astype(np.int32).reshape(ncy, 2, ncx, 2)

    cnt_fwd = np.sum(d_g == DIR_FWD, axis=(1, 3))
    cnt_bwd = np.sum(d_g == DIR_BWD, axis=(1, 3))
    cnt_bi = np.sum(d_g == DIR_BI, axis=(1, 3))

    # Majority vote with deterministic tie-break: BI >= FWD >= BWD
    best_cnt = np.maximum(cnt_bi, np.maximum(cnt_fwd, cnt_bwd))
    c_dir = np.zeros((ncy, ncx), dtype=np.uint8)
    c_dir = np.where((cnt_bwd > 0) & (cnt_bwd == best_cnt), np.uint8(DIR_BWD), c_dir)
    c_dir = np.where((cnt_fwd > 0) & (cnt_fwd == best_cnt), np.uint8(DIR_FWD), c_dir)
    c_dir = np.where((cnt_bi > 0) & (cnt_bi == best_cnt), np.uint8(DIR_BI), c_dir)

    match = (d_g == c_dir[:, None, :, None]) & (c_dir[:, None, :, None] != DIR_NONE)
    cnt = np.sum(match, axis=(1, 3))
    sum_dx = np.sum(np.where(match, dx_g, 0), axis=(1, 3))
    sum_dy = np.sum(np.where(match, dy_g, 0), axis=(1, 3))

    denom = np.where(cnt > 0, cnt * 2, 1)
    half_d = cnt
    cdx = np.where(
        cnt > 0,
        np.where(sum_dx >= 0, (sum_dx + half_d) // denom, -((-sum_dx + half_d) // denom)),
        0,
    )
    cdy = np.where(
        cnt > 0,
        np.where(sum_dy >= 0, (sum_dy + half_d) // denom, -((-sum_dy + half_d) // denom)),
        0,
    )
    return (
        c_dir,
        np.clip(cdx, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
        np.clip(cdy, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
    )


# ---------------------------------------------------------------------------
# Deterministic Shared Reconstruction (100% Bit-Exact in Encoder & Decoder!)
# ---------------------------------------------------------------------------

def reconstruct_y_plane_v4(
    ny32: int,
    nx32: int,
    frame_type: int,
    gmv_fwd_hp: Tuple[int, int],
    gmv_bwd_hp: Tuple[int, int],
    q32_modes_1d: np.ndarray,
    q16_modes_emitted: np.ndarray,
    y8_modes_emitted: np.ndarray,
    local_mv_dx_hp: np.ndarray,
    local_mv_dy_hp: np.ndarray,
    means_q: np.ndarray,
    gains1_q: np.ndarray,
    ids1: np.ndarray,
    scene_ids: np.ndarray,
    gains2_q: np.ndarray,
    ids2: np.ndarray,
    dct_q: np.ndarray,
    prev_y_u8: Optional[np.ndarray],
    prev_y_hp: Optional[Tuple[np.ndarray, int, int]],
    next_y_u8: Optional[np.ndarray],
    next_y_hp: Optional[Tuple[np.ndarray, int, int]],
    bg_y_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    profile: ProfileConfigV4,
    full_lut_y1: np.ndarray,
    full_lut_y2: np.ndarray,
    deblock_enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct Y plane (uint8, post-deblocking) strictly from quantized symbols.
    Called identically by BOTH encoder and decoder -> guaranteed `max_abs_diff == 0`!
    """
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_y8 = ny8 * nx8

    q32_2d = q32_modes_1d.reshape(ny32, nx32)
    q16_2d = np.full((ny16, nx16), 255, dtype=np.uint8)
    split32_at_16 = np.repeat(np.repeat(q32_2d == QT_SPLIT, 2, axis=0), 2, axis=1)
    if q16_modes_emitted.size > 0:
        q16_2d[split32_at_16] = q16_modes_emitted

    y8_2d = np.full((ny8, nx8), 255, dtype=np.uint8)
    split16_at_8 = np.repeat(np.repeat(q16_2d == QT_SPLIT, 2, axis=0), 2, axis=1)
    if y8_modes_emitted.size > 0:
        y8_2d[split16_at_8] = y8_modes_emitted

    # Identify local-MV masks in deterministic emission order: [Q32_SHIFT*, Q16_SHIFT*, Y8_SHIFT*]
    q32_shift_mask = (q32_2d == QT_SHIFT_FWD) | (q32_2d == QT_SHIFT_BWD) | (q32_2d == QT_SHIFT_BI)
    q16_shift_mask = (q16_2d == QT_SHIFT_FWD) | (q16_2d == QT_SHIFT_BWD) | (q16_2d == QT_SHIFT_BI)
    y8_fwd_mask = (
        (y8_2d == Y8_SHIFT_FWD)
        | (y8_2d == Y8_SHIFT_FWD_RES_S)
        | (y8_2d == Y8_SHIFT_FWD_RES_U)
        | (y8_2d == Y8_SHIFT_FWD_RES_DCT)
    )
    y8_bwd_mask = (y8_2d == Y8_SHIFT_BWD) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
    y8_bi_mask = (y8_2d == Y8_SHIFT_BI) | (y8_2d == Y8_SHIFT_BI_RES_DCT)
    y8_shift_mask = y8_fwd_mask | y8_bwd_mask | y8_bi_mask

    n_q32_s = int(np.sum(q32_shift_mask))
    n_q16_s = int(np.sum(q16_shift_mask))
    n_y8_s = int(np.sum(y8_shift_mask))

    p = 0
    q32_dx = local_mv_dx_hp[p : p + n_q32_s]
    q32_dy = local_mv_dy_hp[p : p + n_q32_s]
    p += n_q32_s
    q16_dx = local_mv_dx_hp[p : p + n_q16_s]
    q16_dy = local_mv_dy_hp[p : p + n_q16_s]
    p += n_q16_s
    y8_dx = local_mv_dx_hp[p : p + n_y8_s]
    y8_dy = local_mv_dy_hp[p : p + n_y8_s]

    q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
    q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)

    # Effective motion direction & MV per 8x8 tile (for both Y reconstruction & Chroma inheritance!)
    eff_dir_2d = np.zeros((ny8, nx8), dtype=np.uint8)
    eff_dx_2d = np.zeros((ny8, nx8), dtype=np.int8)
    eff_dy_2d = np.zeros((ny8, nx8), dtype=np.int8)

    if n_q32_s > 0:
        g_dx = np.zeros((ny32, nx32), dtype=np.int8)
        g_dy = np.zeros((ny32, nx32), dtype=np.int8)
        g_dx[q32_shift_mask] = q32_dx
        g_dy[q32_shift_mask] = q32_dy
        m32 = (q32_at_8 == QT_SHIFT_FWD) | (q32_at_8 == QT_SHIFT_BWD) | (q32_at_8 == QT_SHIFT_BI)
        eff_dx_2d[m32] = np.repeat(np.repeat(g_dx, 4, axis=0), 4, axis=1)[m32]
        eff_dy_2d[m32] = np.repeat(np.repeat(g_dy, 4, axis=0), 4, axis=1)[m32]
        eff_dir_2d[q32_at_8 == QT_SHIFT_FWD] = DIR_FWD
        eff_dir_2d[q32_at_8 == QT_SHIFT_BWD] = DIR_BWD
        eff_dir_2d[q32_at_8 == QT_SHIFT_BI] = DIR_BI

    if n_q16_s > 0:
        g_dx = np.zeros((ny16, nx16), dtype=np.int8)
        g_dy = np.zeros((ny16, nx16), dtype=np.int8)
        g_dx[q16_shift_mask] = q16_dx
        g_dy[q16_shift_mask] = q16_dy
        m16 = (q16_at_8 == QT_SHIFT_FWD) | (q16_at_8 == QT_SHIFT_BWD) | (q16_at_8 == QT_SHIFT_BI)
        eff_dx_2d[m16] = np.repeat(np.repeat(g_dx, 2, axis=0), 2, axis=1)[m16]
        eff_dy_2d[m16] = np.repeat(np.repeat(g_dy, 2, axis=0), 2, axis=1)[m16]
        eff_dir_2d[q16_at_8 == QT_SHIFT_FWD] = DIR_FWD
        eff_dir_2d[q16_at_8 == QT_SHIFT_BWD] = DIR_BWD
        eff_dir_2d[q16_at_8 == QT_SHIFT_BI] = DIR_BI

    if n_y8_s > 0:
        eff_dx_2d[y8_shift_mask] = y8_dx
        eff_dy_2d[y8_shift_mask] = y8_dy
        eff_dir_2d[y8_fwd_mask] = DIR_FWD
        eff_dir_2d[y8_bwd_mask] = DIR_BWD
        eff_dir_2d[y8_bi_mask] = DIR_BI

    # Also record GLOBAL tiles into eff_dir/mv for chroma inheritance if needed
    tile_is_hold_prev = (q32_at_8 == QT_HOLD_PREV) | (q16_at_8 == QT_HOLD_PREV) | (y8_2d == Y8_HOLD_PREV)
    tile_is_bg = (
        (q32_at_8 == QT_BG_COPY)
        | (q16_at_8 == QT_BG_COPY)
        | (y8_2d == Y8_BG_COPY)
        | (y8_2d == Y8_BG_RES_DCT)
    )
    tile_is_global = (
        (q32_at_8 == QT_GLOBAL)
        | (q16_at_8 == QT_GLOBAL)
        | (y8_2d == Y8_GLOBAL)
        | (y8_2d == Y8_GLOBAL_RES_S)
        | (y8_2d == Y8_GLOBAL_RES_U)
        | (y8_2d == Y8_GLOBAL_RES_DCT)
    )
    tile_is_hold_next = (q32_at_8 == QT_HOLD_NEXT) | (q16_at_8 == QT_HOLD_NEXT) | (y8_2d == Y8_HOLD_NEXT)
    tile_is_bi_avg = (q32_at_8 == QT_BI_AVG) | (q16_at_8 == QT_BI_AVG) | (y8_2d == Y8_BI_AVG)

    # Reconstruct all 8x8 tiles into float32 buffer
    rec_blocks = np.empty((n_y8, 64), dtype=np.float32)
    y8_1d = y8_2d.ravel()

    # 1. HOLD_PREV
    idx = np.flatnonzero(tile_is_hold_prev.ravel())
    if idx.size > 0:
        assert prev_y_u8 is not None
        rec_blocks[idx] = plane_to_blocks(prev_y_u8)[idx].astype(np.float32)

    # 2. BG_COPY (+ base for BG_RES_DCT)
    idx = np.flatnonzero(tile_is_bg.ravel())
    if idx.size > 0:
        assert bg_y_u8 is not None
        rec_blocks[idx] = plane_to_blocks(bg_y_u8)[idx].astype(np.float32)

    # 3. HOLD_NEXT (B only)
    idx = np.flatnonzero(tile_is_hold_next.ravel())
    if idx.size > 0:
        assert next_y_u8 is not None
        rec_blocks[idx] = plane_to_blocks(next_y_u8)[idx].astype(np.float32)

    # 4. BI_AVG (B only)
    idx = np.flatnonzero(tile_is_bi_avg.ravel())
    if idx.size > 0:
        assert prev_y_u8 is not None and next_y_u8 is not None
        bi_avg_u8 = _avg_u8_det(prev_y_u8, next_y_u8)
        rec_blocks[idx] = plane_to_blocks(bi_avg_u8)[idx].astype(np.float32)

    # 5. GLOBAL (P: GMC; B: BI_GMC)
    idx = np.flatnonzero(tile_is_global.ravel())
    if idx.size > 0:
        assert prev_y_u8 is not None
        p_gmc = _fetch_plane_hp_or_direct(prev_y_u8, prev_y_hp, gmv_fwd_hp[0], gmv_fwd_hp[1])
        if frame_type == FTYPE_B:
            assert next_y_u8 is not None
            n_gmc = _fetch_plane_hp_or_direct(next_y_u8, next_y_hp, gmv_bwd_hp[0], gmv_bwd_hp[1])
            glob_u8 = _avg_u8_det(p_gmc, n_gmc)
        else:
            glob_u8 = p_gmc
        rec_blocks[idx] = plane_to_blocks(glob_u8)[idx].astype(np.float32)

    # 6. Local SHIFT_FWD / SHIFT_BWD / SHIFT_BI
    eff_dir_1d = eff_dir_2d.ravel()
    eff_dx_1d = eff_dx_2d.ravel()
    eff_dy_1d = eff_dy_2d.ravel()

    idx = np.flatnonzero(eff_dir_1d == DIR_FWD)
    if idx.size > 0:
        assert prev_y_u8 is not None
        rec_blocks[idx] = _fetch_blocks_hp_or_direct(
            prev_y_u8, prev_y_hp, idx, nx8, eff_dx_1d[idx], eff_dy_1d[idx]
        ).astype(np.float32)

    idx = np.flatnonzero(eff_dir_1d == DIR_BWD)
    if idx.size > 0:
        assert next_y_u8 is not None
        rec_blocks[idx] = _fetch_blocks_hp_or_direct(
            next_y_u8, next_y_hp, idx, nx8, eff_dx_1d[idx], eff_dy_1d[idx]
        ).astype(np.float32)

    idx = np.flatnonzero(eff_dir_1d == DIR_BI)
    if idx.size > 0:
        assert prev_y_u8 is not None and next_y_u8 is not None
        f_u8 = _fetch_blocks_hp_or_direct(
            prev_y_u8, prev_y_hp, idx, nx8, eff_dx_1d[idx], eff_dy_1d[idx]
        )
        b_u8 = _fetch_blocks_hp_or_direct(
            next_y_u8, next_y_hp, idx, nx8,
            _clip_mv_hp(-eff_dx_1d[idx].astype(np.int32)),
            _clip_mv_hp(-eff_dy_1d[idx].astype(np.int32)),
        )
        rec_blocks[idx] = _avg_u8_det(f_u8, b_u8).astype(np.float32)

    # 7. Intra base means (FLAT, SCENE, UNIV_S1, INTRA_DCT)
    intra_mean_idx = np.flatnonzero(
        (y8_1d == Y8_INTRA_FLAT)
        | (y8_1d == Y8_INTRA_SCENE)
        | (y8_1d == Y8_INTRA_UNIV_S1)
        | (y8_1d == Y8_INTRA_DCT)
    )
    if intra_mean_idx.size > 0:
        rec_means = np.minimum(
            means_q.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0)
        )
        rec_blocks[intra_mean_idx] = rec_means[:, None]

    # Map scene_ids across all 3 scene modes: GLOBAL_RES_S, SHIFT_FWD_RES_S, INTRA_SCENE
    scene_all_idx = np.flatnonzero(
        (y8_1d == Y8_GLOBAL_RES_S) | (y8_1d == Y8_SHIFT_FWD_RES_S) | (y8_1d == Y8_INTRA_SCENE)
    )
    scene_id_tile = np.zeros(n_y8, dtype=np.uint8)
    if scene_all_idx.size > 0:
        if scene_atoms_rec is None or scene_atoms_rec.shape[0] == 0:
            raise ValueError("Corrupt stream: scene atom mode without scene dictionary")
        scene_id_tile[scene_all_idx] = scene_ids

    # 8. Intra Stage-1 VQ (INTRA_SCENE, INTRA_UNIV_S1)
    s1_all_idx = np.flatnonzero((y8_1d == Y8_INTRA_SCENE) | (y8_1d == Y8_INTRA_UNIV_S1))
    if s1_all_idx.size > 0:
        g1_tile = np.zeros(n_y8, dtype=np.float32)
        g1_tile[s1_all_idx] = dequantize_gains(gains1_q, full_lut_y1)

        u1_idx = np.flatnonzero(y8_1d == Y8_INTRA_UNIV_S1)
        if u1_idx.size > 0:
            rec_blocks[u1_idx] += g1_tile[u1_idx, None] * codebook.y_stage1[ids1]

        sc_idx = np.flatnonzero(y8_1d == Y8_INTRA_SCENE)
        if sc_idx.size > 0:
            assert scene_atoms_rec is not None
            rec_blocks[sc_idx] += g1_tile[sc_idx, None] * scene_atoms_rec[scene_id_tile[sc_idx]]

    # 9. Inter Residual VQ (GLOBAL_RES_{S,U}, SHIFT_FWD_RES_{S,U})
    res_vq_idx = np.flatnonzero(
        (y8_1d == Y8_GLOBAL_RES_S)
        | (y8_1d == Y8_GLOBAL_RES_U)
        | (y8_1d == Y8_SHIFT_FWD_RES_S)
        | (y8_1d == Y8_SHIFT_FWD_RES_U)
    )
    if res_vq_idx.size > 0:
        g2_tile = np.zeros(n_y8, dtype=np.float32)
        g2_tile[res_vq_idx] = dequantize_gains(gains2_q, full_lut_y2)

        res_u_idx = np.flatnonzero((y8_1d == Y8_GLOBAL_RES_U) | (y8_1d == Y8_SHIFT_FWD_RES_U))
        if res_u_idx.size > 0:
            rec_blocks[res_u_idx] += g2_tile[res_u_idx, None] * codebook.y_stage2[ids2]

        res_s_idx = np.flatnonzero((y8_1d == Y8_GLOBAL_RES_S) | (y8_1d == Y8_SHIFT_FWD_RES_S))
        if res_s_idx.size > 0:
            assert scene_atoms_rec is not None
            rec_blocks[res_s_idx] += g2_tile[res_s_idx, None] * scene_atoms_rec[scene_id_tile[res_s_idx]]

    # 10. Sparse Hybrid 8x8 DCT (GLOBAL_RES_DCT, SHIFT_*_RES_DCT, BG_RES_DCT, INTRA_DCT)
    dct_idx = np.flatnonzero(
        (y8_1d == Y8_GLOBAL_RES_DCT)
        | (y8_1d == Y8_SHIFT_FWD_RES_DCT)
        | (y8_1d == Y8_SHIFT_BI_RES_DCT)
        | (y8_1d == Y8_SHIFT_BWD_RES_DCT)
        | (y8_1d == Y8_BG_RES_DCT)
        | (y8_1d == Y8_INTRA_DCT)
    )
    if dct_idx.size > 0:
        rec_blocks[dct_idx] += dct_dequantize_blocks(dct_q, profile.k_dct, profile.q_dct_y)

    rec_plane_f32 = blocks_to_plane(rec_blocks, ny8, nx8)
    rec_y_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)

    if deblock_enabled:
        rec_y_u8 = deblock_plane_u8(
            rec_y_u8, profile.deblock_thresh_y, profile.deblock_max_delta_y
        )

    # Also populate global MVs into eff_dir/dx/dy for chroma inheritance on P-frames
    if frame_type == FTYPE_P and (gmv_fwd_hp[0] != 0 or gmv_fwd_hp[1] != 0):
        g_only = tile_is_global & (eff_dir_2d == DIR_NONE)
        eff_dir_2d[g_only] = DIR_FWD
        eff_dx_2d[g_only] = np.int8(gmv_fwd_hp[0])
        eff_dy_2d[g_only] = np.int8(gmv_fwd_hp[1])

    return rec_y_u8, eff_dir_2d, eff_dx_2d, eff_dy_2d, q16_2d, y8_2d


def reconstruct_chroma_plane_v4(
    ncy: int,
    ncx: int,
    frame_type: int,
    c_modes_1d: np.ndarray,
    cgmv_fwd_hp: Tuple[int, int],
    cgmv_bwd_hp: Tuple[int, int],
    c_dir_1d: np.ndarray,
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    c_means_q: np.ndarray,
    c_gains1_q: np.ndarray,
    c_ids1: np.ndarray,
    c_dct_q: np.ndarray,
    prev_c_u8: Optional[np.ndarray],
    next_c_u8: Optional[np.ndarray],
    bg_c_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    profile: ProfileConfigV4,
    full_lut_c: np.ndarray,
    deblock_enabled: bool = True,
) -> np.ndarray:
    """Reconstruct a single 4:2:0 chroma plane (Cr or Cb) bit-identically in enc & dec."""
    n_ctiles = ncy * ncx
    rec_blocks = np.empty((n_ctiles, 64), dtype=np.float32)

    idx = np.flatnonzero(c_modes_1d == CMODE4_HOLD_PREV)
    if idx.size > 0:
        assert prev_c_u8 is not None
        rec_blocks[idx] = plane_to_blocks(prev_c_u8)[idx].astype(np.float32)

    idx = np.flatnonzero(c_modes_1d == CMODE4_BG_COPY)
    if idx.size > 0:
        assert bg_c_u8 is not None
        rec_blocks[idx] = plane_to_blocks(bg_c_u8)[idx].astype(np.float32)

    idx = np.flatnonzero(c_modes_1d == CMODE4_HOLD_NEXT)
    if idx.size > 0:
        assert next_c_u8 is not None
        rec_blocks[idx] = plane_to_blocks(next_c_u8)[idx].astype(np.float32)

    idx = np.flatnonzero(c_modes_1d == CMODE4_BI_AVG)
    if idx.size > 0:
        assert prev_c_u8 is not None and next_c_u8 is not None
        rec_blocks[idx] = plane_to_blocks(_avg_u8_det(prev_c_u8, next_c_u8))[idx].astype(np.float32)

    idx = np.flatnonzero((c_modes_1d == CMODE4_GLOBAL) | (c_modes_1d == CMODE4_GLOBAL_DCT))
    if idx.size > 0:
        assert prev_c_u8 is not None
        p_gmc = _fetch_plane_hp_or_direct(prev_c_u8, None, cgmv_fwd_hp[0], cgmv_fwd_hp[1])
        if frame_type == FTYPE_B:
            assert next_c_u8 is not None
            n_gmc = _fetch_plane_hp_or_direct(next_c_u8, None, cgmv_bwd_hp[0], cgmv_bwd_hp[1])
            glob_u8 = _avg_u8_det(p_gmc, n_gmc)
        else:
            glob_u8 = p_gmc
        rec_blocks[idx] = plane_to_blocks(glob_u8)[idx].astype(np.float32)

    idx = np.flatnonzero((c_modes_1d == CMODE4_SHIFT) | (c_modes_1d == CMODE4_SHIFT_DCT))
    if idx.size > 0:
        assert prev_c_u8 is not None
        d_sel = c_dir_1d[idx]
        # DIR_NONE or DIR_FWD
        f_sub = idx[(d_sel == DIR_NONE) | (d_sel == DIR_FWD)]
        if f_sub.size > 0:
            rec_blocks[f_sub] = fetch_halfpel_blocks_direct(
                prev_c_u8, f_sub, ncx, cdx_1d[f_sub], cdy_1d[f_sub], MV_SEARCH_RADIUS
            ).astype(np.float32)
        b_sub = idx[d_sel == DIR_BWD]
        if b_sub.size > 0:
            assert next_c_u8 is not None
            rec_blocks[b_sub] = fetch_halfpel_blocks_direct(
                next_c_u8, b_sub, ncx, cdx_1d[b_sub], cdy_1d[b_sub], MV_SEARCH_RADIUS
            ).astype(np.float32)
        bi_sub = idx[d_sel == DIR_BI]
        if bi_sub.size > 0:
            assert next_c_u8 is not None
            fu = fetch_halfpel_blocks_direct(
                prev_c_u8, bi_sub, ncx, cdx_1d[bi_sub], cdy_1d[bi_sub], MV_SEARCH_RADIUS
            )
            bu = fetch_halfpel_blocks_direct(
                next_c_u8, bi_sub, ncx,
                np.clip(-cdx_1d[bi_sub].astype(np.int32), -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
                np.clip(-cdy_1d[bi_sub].astype(np.int32), -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
                MV_SEARCH_RADIUS,
            )
            rec_blocks[bi_sub] = _avg_u8_det(fu, bu).astype(np.float32)

    # Intra base means (FLAT, DICT_S1, DCT_INTRA)
    intra_idx = np.flatnonzero(
        (c_modes_1d == CMODE4_FLAT)
        | (c_modes_1d == CMODE4_DICT_S1)
        | (c_modes_1d == CMODE4_DCT_INTRA)
    )
    if intra_idx.size > 0:
        rec_means = np.minimum(
            c_means_q.astype(np.float32) * np.float32(profile.q_mean_c), np.float32(255.0)
        )
        rec_blocks[intra_idx] = rec_means[:, None]

    s1_idx = np.flatnonzero(c_modes_1d == CMODE4_DICT_S1)
    if s1_idx.size > 0:
        gc = dequantize_gains(c_gains1_q, full_lut_c)
        rec_blocks[s1_idx] += gc[:, None] * codebook.c_stage1[c_ids1]

    cdct_idx = np.flatnonzero(
        (c_modes_1d == CMODE4_DCT_INTRA)
        | (c_modes_1d == CMODE4_GLOBAL_DCT)
        | (c_modes_1d == CMODE4_SHIFT_DCT)
    )
    if cdct_idx.size > 0:
        rec_blocks[cdct_idx] += dct_dequantize_blocks(c_dct_q, K_CDCT, profile.q_dct_c)

    rec_plane_f32 = blocks_to_plane(rec_blocks, ncy, ncx)
    rec_c_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)
    if deblock_enabled:
        rec_c_u8 = deblock_plane_u8(
            rec_c_u8, profile.deblock_thresh_c, profile.deblock_max_delta_c
        )
    return rec_c_u8


# ---------------------------------------------------------------------------
# Fast Vectorized Frame Encoder (I / P / B + BG_MEMORY + Quadtree + Hybrid DCT)
# ---------------------------------------------------------------------------

def _eval_bi_mirror_candidates(
    cur_blocks_f32: np.ndarray,
    block_indices: np.ndarray,
    nx_blk: int,
    block_sz: int,
    hp_prev_f32: np.ndarray,
    hp_next_f32: np.ndarray,
    stride: int,
    plane_size: int,
    cand_dx_hp: np.ndarray,
    cand_dy_hp: np.ndarray,
) -> np.ndarray:
    """Evaluate mirror bi-shift `(prev(+mv) + next(-mv) + 1) >> 1` distortion `D = SSE/64`."""
    m = int(block_indices.size)
    if m == 0:
        return np.empty(0, dtype=np.float32)
    idx_full = _build_block_flat_indices(block_indices, nx_blk, block_sz, stride, MV_SEARCH_RADIUS, 1)
    dx = cand_dx_hp.astype(np.int32)
    dy = cand_dy_hp.astype(np.int32)
    ndx = np.clip(-dx, -MV_HP_RADIUS, MV_HP_RADIUS)
    ndy = np.clip(-dy, -MV_HP_RADIUS, MV_HP_RADIUS)

    pid_f = ((dy & 1) << 1) | (dx & 1)
    sh_f = (pid_f * plane_size + (dy >> 1) * stride + (dx >> 1))[:, None]
    pid_b = ((ndy & 1) << 1) | (ndx & 1)
    sh_b = (pid_b * plane_size + (ndy >> 1) * stride + (ndx >> 1))[:, None]

    pf = hp_prev_f32[idx_full + sh_f]
    pb = hp_next_f32[idx_full + sh_b]
    # Exact match to integer `(pf + pb + 1) >> 1`
    pred = np.floor((pf + pb + np.float32(1.0)) * np.float32(0.5))
    diff = cur_blocks_f32 - pred
    return np.einsum("ij,ij->i", diff, diff) * np.float32(1.0 / 64.0)


def _encode_y_frame_v4(
    cur_y_f32: np.ndarray,
    frame_type: int,
    prev_y_u8: Optional[np.ndarray],
    prev_y_hp: Optional[Tuple[np.ndarray, int, int]],
    next_y_u8: Optional[np.ndarray],
    next_y_hp: Optional[Tuple[np.ndarray, int, int]],
    bg_y_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    scene_atoms_T: Optional[torch.Tensor],
    profile: ProfileConfigV4,
    enable_hybrid_dct: bool,
    pos_lut_y1: np.ndarray,
    full_lut_y1: np.ndarray,
    pos_lut_y2: np.ndarray,
    full_lut_y2: np.ndarray,
    prev_gmv_hp: Tuple[int, int],
) -> Dict[str, Any]:
    """
    Encode one Y plane (`FTYPE_I`, `FTYPE_P`, or `FTYPE_B`) with:
      - `BG_MEMORY` zero-MV copy at 32/16/8 + `BG_RES_DCT` at 8x8
      - Global Motion Compensation (`GMC` on P, `BI_GMC` on B)
      - Quadtree `32x32 -> 16x16 -> 8x8` bottom-up Lagrangian RDO
      - Hybrid competition on 8x8 leaves (`Scene Dict`, `Univ Dict`, `Sparse Hybrid DCT`).
    """
    h_pad, w_pad = cur_y_f32.shape
    ny32, nx32 = h_pad // 32, w_pad // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_q32 = ny32 * nx32
    n_q16 = ny16 * nx16
    n_y8 = ny8 * nx8

    lam = float(profile.lambda_p * (profile.lambda_b_scale if frame_type == FTYPE_B else 1.0))
    k_dct = profile.k_dct
    q_dct_y = profile.q_dct_y
    has_bg = bg_y_u8 is not None
    has_scene = (
        scene_atoms_rec is not None
        and scene_atoms_T is not None
        and scene_atoms_rec.shape[0] > 0
    )

    cur_blocks_8 = plane_to_blocks(cur_y_f32)
    bg_blocks_8 = plane_to_blocks(bg_y_u8).astype(np.float32) if has_bg else None

    gmv_fwd_hp: Tuple[int, int] = (0, 0)
    gmv_bwd_hp: Tuple[int, int] = (0, 0)

    # Leaf 8x8 state arrays
    best_y8_mode = np.full(n_y8, Y8_INTRA_FLAT, dtype=np.uint8)
    best_y8_cost = np.full(n_y8, np.inf, dtype=np.float32)
    best_y8_mse = np.full(n_y8, np.inf, dtype=np.float32)

    y8_mv_dx_all = np.zeros(n_y8, dtype=np.int8)
    y8_mv_dy_all = np.zeros(n_y8, dtype=np.int8)
    means_q_all = np.zeros(n_y8, dtype=np.uint8)
    gains1_all = np.zeros(n_y8, dtype=np.int8)
    ids1_all = np.zeros(n_y8, dtype=np.uint16)
    scene_ids_all = np.zeros(n_y8, dtype=np.uint8)
    gains2_all = np.zeros(n_y8, dtype=np.int8)
    ids2_all = np.zeros(n_y8, dtype=np.uint16)
    dct_q_all = np.zeros((n_y8, k_dct), dtype=np.int8)

    # Default Quadtree arrays (I-frame starts split except BG_COPY)
    q32_modes_2d = np.full((ny32, nx32), QT_SPLIT, dtype=np.uint8)
    q16_modes_2d = np.full((ny16, nx16), QT_SPLIT, dtype=np.uint8)
    q32_mv_dx_grid = np.zeros(n_q32, dtype=np.int8)
    q32_mv_dy_grid = np.zeros(n_q32, dtype=np.int8)
    q16_mv_dx_grid = np.zeros(n_q16, dtype=np.int8)
    q16_mv_dy_grid = np.zeros(n_q16, dtype=np.int8)

    # Precompute BG distortion if active (used in I, P, AND B frames!)
    if bg_blocks_8 is not None:
        diff_bg = cur_blocks_8 - bg_blocks_8
        bg_mse_8 = np.mean(diff_bg * diff_bg, axis=1)
        bg_max_8 = np.max(np.abs(diff_bg), axis=1)
        bg_mse_2d = bg_mse_8.reshape(ny8, nx8)
        bg_max_2d = bg_max_8.reshape(ny8, nx8)
        D16_bg_2d = bg_mse_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
        max16_bg_mse = bg_mse_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
        max16_bg_abs = bg_max_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
        D32_bg_2d = D16_bg_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
        max32_bg_mse = max16_bg_mse.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
        max32_bg_abs = max16_bg_abs.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
    else:
        bg_mse_8 = None
        D16_bg_2d = None
        D32_bg_2d = None

    fast_mse_thresh = (2.1 if frame_type == FTYPE_B else 1.6) * lam
    fast_abs_guard = max(12.0, (6.0 if frame_type == FTYPE_B else 5.5) * math.sqrt(lam))

    # ------------------------------------------------------------------
    # CASE A: KEY I-FRAME (Intra + Optional BG_COPY / BG_RES_DCT!)
    # ------------------------------------------------------------------
    if frame_type == FTYPE_I:
        q32_fast_bg = np.zeros((ny32, nx32), dtype=bool)
        q16_fast_bg = np.zeros((ny16, nx16), dtype=bool)
        if bg_blocks_8 is not None:
            q32_fast_bg = (max32_bg_mse <= fast_mse_thresh) & (max32_bg_abs <= fast_abs_guard)
            q32_modes_2d[q32_fast_bg] = QT_BG_COPY
            q32_fast_at_16 = np.repeat(np.repeat(q32_fast_bg, 2, axis=0), 2, axis=1)
            q16_fast_bg = (~q32_fast_at_16) & (max16_bg_mse <= fast_mse_thresh) & (max16_bg_abs <= fast_abs_guard)
            q16_modes_2d[q16_fast_bg] = QT_BG_COPY

        q32_skip_at_8 = np.repeat(np.repeat(q32_fast_bg, 4, axis=0), 4, axis=1)
        q16_skip_at_8 = np.repeat(np.repeat(q16_fast_bg, 2, axis=0), 2, axis=1)
        active_leaf_idx = np.flatnonzero(~(q32_skip_at_8 | q16_skip_at_8).ravel())

        if active_leaf_idx.size > 0:
            if bg_blocks_8 is not None:
                c_bg = bg_mse_8[active_leaf_idx] + np.float32(lam * BITS_Y8_BG_COPY)
                best_y8_mode[active_leaf_idx] = Y8_BG_COPY
                best_y8_cost[active_leaf_idx] = c_bg
                best_y8_mse[active_leaf_idx] = bg_mse_8[active_leaf_idx]
                if enable_hybrid_dct:
                    res_bg = cur_blocks_8[active_leaf_idx] - bg_blocks_8[active_leaf_idx]
                    q_bd, rec_bd, nnz_bd = dct_quantize_blocks(res_bg, k_dct, q_dct_y)
                    err_bd = res_bg - rec_bd
                    mse_bd = np.mean(err_bd * err_bd, axis=1)
                    cost_bd = mse_bd + np.float32(lam) * (
                        np.float32(BITS_Y8_DCT_BASE) + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_bd
                    )
                    win = (nnz_bd > 0) & (cost_bd < best_y8_cost[active_leaf_idx])
                    if np.any(win):
                        wi = active_leaf_idx[win]
                        best_y8_mode[wi] = Y8_BG_RES_DCT
                        best_y8_cost[wi] = cost_bd[win]
                        best_y8_mse[wi] = mse_bd[win]
                        dct_q_all[wi] = q_bd[win]

            _compete_intra_leaves_v4(
                leaf_idx=active_leaf_idx,
                cur_blocks_8=cur_blocks_8,
                best_y8_mode=best_y8_mode,
                best_y8_cost=best_y8_cost,
                best_y8_mse=best_y8_mse,
                means_q_all=means_q_all,
                gains1_all=gains1_all,
                ids1_all=ids1_all,
                scene_ids_all=scene_ids_all,
                dct_q_all=dct_q_all,
                codebook=codebook,
                scene_atoms_rec=scene_atoms_rec if has_scene else None,
                scene_atoms_T=scene_atoms_T if has_scene else None,
                profile=profile,
                enable_hybrid_dct=enable_hybrid_dct,
                pos_lut_y1=pos_lut_y1,
                full_lut_y1=full_lut_y1,
                lam=lam,
            )

            # Bottom-up BG_COPY merge on I-frame if bg_blocks_8 active!
            if D16_bg_2d is not None and D32_bg_2d is not None:
                leaf_cost_2d = best_y8_cost.reshape(ny8, nx8)
                split16_cost_2d = leaf_cost_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3)) + np.float32(lam * BITS_Q16_SPLIT)
                bg16_cost_2d = D16_bg_2d + np.float32(lam * BITS_Q16_BG_COPY)
                q16_win_bg = (~q32_fast_at_16) & (~q16_fast_bg) & (bg16_cost_2d < split16_cost_2d)
                q16_modes_2d[q16_win_bg] = QT_BG_COPY
                q16_best_cost_2d = np.where(q16_modes_2d == QT_BG_COPY, bg16_cost_2d, split16_cost_2d)

                split32_cost_2d = q16_best_cost_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3)) + np.float32(lam * BITS_Q32_SPLIT)
                bg32_cost_2d = D32_bg_2d + np.float32(lam * BITS_Q32_BG_COPY)
                q32_win_bg = (~q32_fast_bg) & (bg32_cost_2d < split32_cost_2d)
                q32_modes_2d[q32_win_bg] = QT_BG_COPY

    # ------------------------------------------------------------------
    # CASE B: P-FRAME OR B-FRAME (Zero-MV + GMC/BI_GMC + Quadtree + Hybrid DCT)
    # ------------------------------------------------------------------
    else:
        assert prev_y_u8 is not None and prev_y_hp is not None
        hp_prev_u8, stride, plane_size = prev_y_hp
        hp_prev_f32 = hp_prev_u8.astype(np.float32)

        gmv_fwd_hp = estimate_global_mv_hp(
            cur_y_f32, hp_prev_f32, stride, plane_size, prev_gmv_hp, MV_SEARCH_RADIUS
        )
        prev_blocks_8 = plane_to_blocks(prev_y_u8).astype(np.float32)

        is_b = frame_type == FTYPE_B
        if is_b:
            assert next_y_u8 is not None and next_y_hp is not None
            hp_next_u8, _, _ = next_y_hp
            hp_next_f32 = hp_next_u8.astype(np.float32)
            gmv_bwd_hp = estimate_global_mv_hp(
                cur_y_f32, hp_next_f32, stride, plane_size,
                (-gmv_fwd_hp[0], -gmv_fwd_hp[1]), MV_SEARCH_RADIUS,
            )
            next_blocks_8 = plane_to_blocks(next_y_u8).astype(np.float32)
            bi_avg_u8 = _avg_u8_det(prev_y_u8, next_y_u8)
            bi_avg_blocks_8 = plane_to_blocks(bi_avg_u8).astype(np.float32)

            p_gmc_u8 = _fetch_plane_hp_or_direct(prev_y_u8, prev_y_hp, gmv_fwd_hp[0], gmv_fwd_hp[1])
            n_gmc_u8 = _fetch_plane_hp_or_direct(next_y_u8, next_y_hp, gmv_bwd_hp[0], gmv_bwd_hp[1])
            glob_u8 = _avg_u8_det(p_gmc_u8, n_gmc_u8)
            glob_blocks_8 = plane_to_blocks(glob_u8).astype(np.float32)
        else:
            hp_next_f32 = None
            next_blocks_8 = None
            bi_avg_blocks_8 = None
            if gmv_fwd_hp[0] != 0 or gmv_fwd_hp[1] != 0:
                glob_u8 = _fetch_plane_hp_or_direct(prev_y_u8, prev_y_hp, gmv_fwd_hp[0], gmv_fwd_hp[1])
                glob_blocks_8 = plane_to_blocks(glob_u8).astype(np.float32)
            else:
                glob_blocks_8 = prev_blocks_8

        # Helper to compute 8x8, 16x16, 32x32 distortions & max errors for a zero-MV predictor
        def _zero_mv_stats(pred_8: np.ndarray):
            df = cur_blocks_8 - pred_8
            mse8 = np.mean(df * df, axis=1)
            max8 = np.max(np.abs(df), axis=1)
            m2 = mse8.reshape(ny8, nx8)
            x2 = max8.reshape(ny8, nx8)
            d16 = m2.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
            mx16 = m2.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
            ax16 = x2.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
            d32 = d16.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
            mx32 = mx16.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
            ax32 = ax16.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
            return mse8, d16, mx16, ax16, d32, mx32, ax32

        # Collect all zero-MV predictor candidates: (qt_mode, y8_mode, bits32, bits16, bits8, mse8, d16, mx16, ax16, d32, mx32, ax32)
        zm_cands: List[Tuple[int, int, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        s_hp = _zero_mv_stats(prev_blocks_8)
        zm_cands.append((QT_HOLD_PREV, Y8_HOLD_PREV, BITS_Q32_ZERO_MV, BITS_Q16_ZERO_MV, BITS_Y8_ZERO_MV, *s_hp))

        if bg_blocks_8 is not None:
            zm_cands.append((
                QT_BG_COPY, Y8_BG_COPY, BITS_Q32_BG_COPY, BITS_Q16_BG_COPY, BITS_Y8_BG_COPY,
                bg_mse_8, D16_bg_2d, max16_bg_mse, max16_bg_abs, D32_bg_2d, max32_bg_mse, max32_bg_abs,
            ))

        has_glob_distinct = (gmv_fwd_hp != (0, 0)) or (is_b and gmv_bwd_hp != (0, 0))
        if has_glob_distinct:
            s_gl = _zero_mv_stats(glob_blocks_8)
            zm_cands.append((QT_GLOBAL, Y8_GLOBAL, BITS_Q32_ZERO_MV + 0.1, BITS_Q16_ZERO_MV + 0.1, BITS_Y8_ZERO_MV + 0.05, *s_gl))
        else:
            s_gl = s_hp

        if is_b:
            assert next_blocks_8 is not None and bi_avg_blocks_8 is not None
            s_hn = _zero_mv_stats(next_blocks_8)
            s_ba = _zero_mv_stats(bi_avg_blocks_8)
            zm_cands.append((QT_HOLD_NEXT, Y8_HOLD_NEXT, BITS_Q32_ZERO_MV + 0.05, BITS_Q16_ZERO_MV + 0.05, BITS_Y8_ZERO_MV + 0.05, *s_hn))
            zm_cands.append((QT_BI_AVG, Y8_BI_AVG, BITS_Q32_ZERO_MV + 0.02, BITS_Q16_ZERO_MV + 0.02, BITS_Y8_ZERO_MV + 0.02, *s_ba))

        # Best zero-MV predictor at 32x32, 16x16, and 8x8!
        best32_zm_mode = np.full((ny32, nx32), QT_HOLD_PREV, dtype=np.uint8)
        best32_zm_cost = np.full((ny32, nx32), np.inf, dtype=np.float32)
        q32_fast_skip_2d = np.zeros((ny32, nx32), dtype=bool)

        best16_zm_mode = np.full((ny16, nx16), QT_HOLD_PREV, dtype=np.uint8)
        best16_zm_cost = np.full((ny16, nx16), np.inf, dtype=np.float32)
        q16_clean_2d = np.zeros((ny16, nx16), dtype=bool)

        for qm, y8m, b32, b16, b8, mse8, d16, mx16, ax16, d32, mx32, ax32 in zm_cands:
            c32 = d32 + np.float32(lam * b32)
            w32 = c32 < best32_zm_cost
            best32_zm_cost[w32] = c32[w32]
            best32_zm_mode[w32] = np.uint8(qm)
            q32_fast_skip_2d |= (mx32 <= fast_mse_thresh) & (ax32 <= fast_abs_guard)

            c16 = d16 + np.float32(lam * b16)
            w16 = c16 < best16_zm_cost
            best16_zm_cost[w16] = c16[w16]
            best16_zm_mode[w16] = np.uint8(qm)
            q16_clean_2d |= (mx16 <= fast_mse_thresh) & (ax16 <= fast_abs_guard)

            c8 = mse8 + np.float32(lam * b8)
            w8 = c8 < best_y8_cost
            best_y8_cost[w8] = c8[w8]
            best_y8_mode[w8] = np.uint8(y8m)
            best_y8_mse[w8] = mse8[w8]

        # ---- Level 1: 32x32 Motion Search on non-fast-skipped superblocks ----
        q32_active_idx = np.flatnonzero(~q32_fast_skip_2d.ravel())
        best32_shift_mode = np.full(n_q32, QT_SHIFT_FWD, dtype=np.uint8)
        best32_shift_cost = np.full(n_q32, np.inf, dtype=np.float32)

        if q32_active_idx.size > 0:
            cur_blocks_32 = _plane_to_blocks_sz(cur_y_f32, 32)
            c32_act = cur_blocks_32[q32_active_idx]
            s32_dx, s32_dy, s32_D, s32_bits = _search_block_motion_v3(
                c32_act, q32_active_idx, ny32, nx32, 32,
                hp_prev_f32, stride, plane_size, gmv_fwd_hp, lam,
                BITS_Q32_SHIFT_PRED, BITS_Q32_SHIFT_NEAR, BITS_Q32_SHIFT,
                radius=MV_SEARCH_RADIUS,
            )
            c32_fwd = s32_D + np.float32(lam) * s32_bits
            best32_shift_cost[q32_active_idx] = c32_fwd
            best32_shift_mode[q32_active_idx] = QT_SHIFT_FWD
            q32_mv_dx_grid[q32_active_idx] = s32_dx
            q32_mv_dy_grid[q32_active_idx] = s32_dy

            if is_b and hp_next_f32 is not None:
                # Backward 32x32 shift + mirror bi-shift candidate
                b32_dx, b32_dy, b32_D, b32_bits = _search_block_motion_v3(
                    c32_act, q32_active_idx, ny32, nx32, 32,
                    hp_next_f32, stride, plane_size, gmv_bwd_hp, lam,
                    BITS_Q32_SHIFT_PRED, BITS_Q32_SHIFT_NEAR, BITS_Q32_SHIFT,
                    radius=MV_SEARCH_RADIUS,
                )
                c32_bwd = b32_D + np.float32(lam) * b32_bits
                wb = c32_bwd < best32_shift_cost[q32_active_idx]
                if np.any(wb):
                    wi = q32_active_idx[wb]
                    best32_shift_cost[wi] = c32_bwd[wb]
                    best32_shift_mode[wi] = QT_SHIFT_BWD
                    q32_mv_dx_grid[wi] = b32_dx[wb]
                    q32_mv_dy_grid[wi] = b32_dy[wb]

                # Mirror bi-shift seeded by forward MV!
                bi32_D = _eval_bi_mirror_candidates(
                    c32_act, q32_active_idx, nx32, 32,
                    hp_prev_f32, hp_next_f32, stride, plane_size, s32_dx, s32_dy,
                )
                c32_bi = bi32_D + np.float32(lam) * (s32_bits + np.float32(0.3))
                wbi = c32_bi < best32_shift_cost[q32_active_idx]
                if np.any(wbi):
                    wi = q32_active_idx[wbi]
                    best32_shift_cost[wi] = c32_bi[wbi]
                    best32_shift_mode[wi] = QT_SHIFT_BI
                    q32_mv_dx_grid[wi] = s32_dx[wbi]
                    q32_mv_dy_grid[wi] = s32_dy[wbi]

        best32_shift_cost_2d = best32_shift_cost.reshape(ny32, nx32)
        best32_shift_mode_2d = best32_shift_mode.reshape(ny32, nx32)
        best32_nosplit_cost = np.minimum(best32_zm_cost, best32_shift_cost_2d)
        best32_nosplit_mode = np.where(
            best32_shift_cost_2d < best32_zm_cost, best32_shift_mode_2d, best32_zm_mode
        )

        # ---- Level 2: 16x16 Motion Search on non-skipped 16x16 blocks ----
        q32_skip_at_16 = np.repeat(np.repeat(q32_fast_skip_2d, 2, axis=0), 2, axis=1)
        q16_fast_skip_2d = q32_skip_at_16 | q16_clean_2d
        q16_active_idx = np.flatnonzero(~q16_fast_skip_2d.ravel())

        best16_shift_mode = np.full(n_q16, QT_SHIFT_FWD, dtype=np.uint8)
        best16_shift_cost = np.full(n_q16, np.inf, dtype=np.float32)

        if q16_active_idx.size > 0:
            cur_blocks_16 = _plane_to_blocks_sz(cur_y_f32, 16)
            c16_act = cur_blocks_16[q16_active_idx]
            seed16_dx = np.repeat(np.repeat(q32_mv_dx_grid.reshape(ny32, nx32), 2, axis=0), 2, axis=1).ravel()[q16_active_idx]
            seed16_dy = np.repeat(np.repeat(q32_mv_dy_grid.reshape(ny32, nx32), 2, axis=0), 2, axis=1).ravel()[q16_active_idx]

            s16_dx, s16_dy, s16_D, s16_bits = _search_block_motion_v3(
                c16_act, q16_active_idx, ny16, nx16, 16,
                hp_prev_f32, stride, plane_size, gmv_fwd_hp, lam,
                BITS_Q16_SHIFT_PRED, BITS_Q16_SHIFT_NEAR, BITS_Q16_SHIFT,
                seed_dx_hp=seed16_dx, seed_dy_hp=seed16_dy, radius=MV_SEARCH_RADIUS,
            )
            c16_fwd = s16_D + np.float32(lam) * s16_bits
            best16_shift_cost[q16_active_idx] = c16_fwd
            best16_shift_mode[q16_active_idx] = QT_SHIFT_FWD
            q16_mv_dx_grid[q16_active_idx] = s16_dx
            q16_mv_dy_grid[q16_active_idx] = s16_dy

            if is_b and hp_next_f32 is not None:
                b16_dx, b16_dy, b16_D, b16_bits = _search_block_motion_v3(
                    c16_act, q16_active_idx, ny16, nx16, 16,
                    hp_next_f32, stride, plane_size, gmv_bwd_hp, lam,
                    BITS_Q16_SHIFT_PRED, BITS_Q16_SHIFT_NEAR, BITS_Q16_SHIFT,
                    radius=MV_SEARCH_RADIUS,
                )
                c16_bwd = b16_D + np.float32(lam) * b16_bits
                wb = c16_bwd < best16_shift_cost[q16_active_idx]
                if np.any(wb):
                    wi = q16_active_idx[wb]
                    best16_shift_cost[wi] = c16_bwd[wb]
                    best16_shift_mode[wi] = QT_SHIFT_BWD
                    q16_mv_dx_grid[wi] = b16_dx[wb]
                    q16_mv_dy_grid[wi] = b16_dy[wb]

                bi16_D = _eval_bi_mirror_candidates(
                    c16_act, q16_active_idx, nx16, 16,
                    hp_prev_f32, hp_next_f32, stride, plane_size, s16_dx, s16_dy,
                )
                c16_bi = bi16_D + np.float32(lam) * (s16_bits + np.float32(0.3))
                wbi = c16_bi < best16_shift_cost[q16_active_idx]
                if np.any(wbi):
                    wi = q16_active_idx[wbi]
                    best16_shift_cost[wi] = c16_bi[wbi]
                    best16_shift_mode[wi] = QT_SHIFT_BI
                    q16_mv_dx_grid[wi] = s16_dx[wbi]
                    q16_mv_dy_grid[wi] = s16_dy[wbi]

        best16_shift_cost_2d = best16_shift_cost.reshape(ny16, nx16)
        best16_shift_mode_2d = best16_shift_mode.reshape(ny16, nx16)
        best16_nosplit_cost = np.minimum(best16_zm_cost, best16_shift_cost_2d)
        best16_nosplit_mode = np.where(
            best16_shift_cost_2d < best16_zm_cost, best16_shift_mode_2d, best16_zm_mode
        )

        # ---- Level 3: 8x8 Leaf Search + Hybrid Residual Competition (Scene / Univ / DCT / Intra) ----
        q16_skip_at_8 = np.repeat(np.repeat(q16_fast_skip_2d, 2, axis=0), 2, axis=1)
        leaf_active_idx = np.flatnonzero(~q16_skip_at_8.ravel())

        if leaf_active_idx.size > 0:
            # Only run expensive motion/residual search on leaves where zero-MV isn't already super clean
            leaf_hard_mask = best_y8_mse[leaf_active_idx] > np.float32(1.4 * lam)
            hard_idx = leaf_active_idx[leaf_hard_mask]

            if hard_idx.size > 0:
                c8_hard = cur_blocks_8[hard_idx]
                seed8_dx = np.repeat(np.repeat(q16_mv_dx_grid.reshape(ny16, nx16), 2, axis=0), 2, axis=1).ravel()[hard_idx]
                seed8_dy = np.repeat(np.repeat(q16_mv_dy_grid.reshape(ny16, nx16), 2, axis=0), 2, axis=1).ravel()[hard_idx]

                # 3a. Forward 8x8 local half-pel shift
                f8_dx, f8_dy, f8_D, f8_bits = _search_block_motion_v3(
                    c8_hard, hard_idx, ny8, nx8, 8,
                    hp_prev_f32, stride, plane_size, gmv_fwd_hp, lam,
                    BITS_Y8_SHIFT_PRED, BITS_Y8_SHIFT_NEAR, BITS_Y8_SHIFT,
                    seed_dx_hp=seed8_dx, seed_dy_hp=seed8_dy, radius=MV_SEARCH_RADIUS,
                )
                c8_fwd = f8_D + np.float32(lam) * f8_bits
                wf = c8_fwd < best_y8_cost[hard_idx]
                if np.any(wf):
                    wi = hard_idx[wf]
                    best_y8_mode[wi] = Y8_SHIFT_FWD
                    best_y8_cost[wi] = c8_fwd[wf]
                    best_y8_mse[wi] = f8_D[wf]
                    y8_mv_dx_all[wi] = f8_dx[wf]
                    y8_mv_dy_all[wi] = f8_dy[wf]

                # 3b. B-frame backward & mirror bi-shift at 8x8
                b8_dx = np.zeros(hard_idx.size, dtype=np.int8)
                b8_dy = np.zeros(hard_idx.size, dtype=np.int8)
                b8_bits = np.full(hard_idx.size, BITS_Y8_SHIFT, dtype=np.float32)
                if is_b and hp_next_f32 is not None:
                    b8_dx, b8_dy, b8_D, b8_bits = _search_block_motion_v3(
                        c8_hard, hard_idx, ny8, nx8, 8,
                        hp_next_f32, stride, plane_size, gmv_bwd_hp, lam,
                        BITS_Y8_SHIFT_PRED, BITS_Y8_SHIFT_NEAR, BITS_Y8_SHIFT,
                        radius=MV_SEARCH_RADIUS,
                    )
                    c8_bwd = b8_D + np.float32(lam) * b8_bits
                    wb = c8_bwd < best_y8_cost[hard_idx]
                    if np.any(wb):
                        wi = hard_idx[wb]
                        best_y8_mode[wi] = Y8_SHIFT_BWD
                        best_y8_cost[wi] = c8_bwd[wb]
                        best_y8_mse[wi] = b8_D[wb]
                        y8_mv_dx_all[wi] = b8_dx[wb]
                        y8_mv_dy_all[wi] = b8_dy[wb]

                    bi8_D = _eval_bi_mirror_candidates(
                        c8_hard, hard_idx, nx8, 8,
                        hp_prev_f32, hp_next_f32, stride, plane_size, f8_dx, f8_dy,
                    )
                    c8_bi = bi8_D + np.float32(lam) * (f8_bits + np.float32(0.3))
                    wbi = c8_bi < best_y8_cost[hard_idx]
                    if np.any(wbi):
                        wi = hard_idx[wbi]
                        best_y8_mode[wi] = Y8_SHIFT_BI
                        best_y8_cost[wi] = c8_bi[wbi]
                        best_y8_mse[wi] = bi8_D[wbi]
                        y8_mv_dx_all[wi] = f8_dx[wbi]
                        y8_mv_dy_all[wi] = f8_dy[wbi]

                # 3c. Inter Residuals on leaves that still have non-trivial distortion!
                res_gate = np.float32(5.0 * lam)
                need_res_pos = np.flatnonzero(best_y8_mse[hard_idx] > res_gate)
                if need_res_pos.size > 0:
                    r_idx = hard_idx[need_res_pos]
                    c_r = cur_blocks_8[r_idx]

                    # (i) GLOBAL / BI_GMC + Residual (Scene / UnivS2 / Hybrid DCT)
                    res_glob = c_r - glob_blocks_8[r_idx]
                    _compete_inter_residual_v4(
                        r_idx=r_idx,
                        res_f32=res_glob,
                        base_bits=np.full(r_idx.size, BITS_Y8_ZERO_MV, dtype=np.float32),
                        mode_s=Y8_GLOBAL_RES_S,
                        mode_u=Y8_GLOBAL_RES_U,
                        mode_dct=Y8_GLOBAL_RES_DCT,
                        mv_dx=None,
                        mv_dy=None,
                        best_y8_mode=best_y8_mode,
                        best_y8_cost=best_y8_cost,
                        best_y8_mse=best_y8_mse,
                        y8_mv_dx_all=y8_mv_dx_all,
                        y8_mv_dy_all=y8_mv_dy_all,
                        scene_ids_all=scene_ids_all,
                        gains2_all=gains2_all,
                        ids2_all=ids2_all,
                        dct_q_all=dct_q_all,
                        codebook=codebook,
                        scene_atoms_rec=scene_atoms_rec if has_scene else None,
                        scene_atoms_T=scene_atoms_T if has_scene else None,
                        profile=profile,
                        enable_hybrid_dct=enable_hybrid_dct,
                        pos_lut_y2=pos_lut_y2,
                        full_lut_y2=full_lut_y2,
                        lam=lam,
                    )

                    # (ii) BG_COPY + Hybrid DCT (if BG active — crisp cursor/highlight over static slide!)
                    if bg_blocks_8 is not None and enable_hybrid_dct:
                        res_bg = c_r - bg_blocks_8[r_idx]
                        q_bd, rec_bd, nnz_bd = dct_quantize_blocks(res_bg, k_dct, q_dct_y)
                        err_bd = res_bg - rec_bd
                        mse_bd = np.mean(err_bd * err_bd, axis=1)
                        cost_bd = mse_bd + np.float32(lam) * (
                            np.float32(BITS_Y8_DCT_BASE) + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_bd
                        )
                        win = (nnz_bd > 0) & (cost_bd < best_y8_cost[r_idx])
                        if np.any(win):
                            wi = r_idx[win]
                            best_y8_mode[wi] = Y8_BG_RES_DCT
                            best_y8_cost[wi] = cost_bd[win]
                            best_y8_mse[wi] = mse_bd[win]
                            dct_q_all[wi] = q_bd[win]

                    # (iii) SHIFT_FWD + Residual (Scene / UnivS2 / Hybrid DCT)
                    rf_dx = f8_dx[need_res_pos]
                    rf_dy = f8_dy[need_res_pos]
                    rf_bits = f8_bits[need_res_pos]
                    valid_sf = np.isfinite(f8_D[need_res_pos])
                    if np.any(valid_sf):
                        v_r_idx = r_idx[valid_sf]
                        v_dx = rf_dx[valid_sf]
                        v_dy = rf_dy[valid_sf]
                        v_bits = rf_bits[valid_sf]
                        pred_sf = fetch_halfpel_blocks(
                            hp_prev_u8, stride, plane_size, v_r_idx, nx8, v_dx, v_dy, MV_SEARCH_RADIUS
                        ).astype(np.float32)
                        res_sf = cur_blocks_8[v_r_idx] - pred_sf
                        _compete_inter_residual_v4(
                            r_idx=v_r_idx,
                            res_f32=res_sf,
                            base_bits=v_bits,
                            mode_s=Y8_SHIFT_FWD_RES_S,
                            mode_u=Y8_SHIFT_FWD_RES_U,
                            mode_dct=Y8_SHIFT_FWD_RES_DCT,
                            mv_dx=v_dx,
                            mv_dy=v_dy,
                            best_y8_mode=best_y8_mode,
                            best_y8_cost=best_y8_cost,
                            best_y8_mse=best_y8_mse,
                            y8_mv_dx_all=y8_mv_dx_all,
                            y8_mv_dy_all=y8_mv_dy_all,
                            scene_ids_all=scene_ids_all,
                            gains2_all=gains2_all,
                            ids2_all=ids2_all,
                            dct_q_all=dct_q_all,
                            codebook=codebook,
                            scene_atoms_rec=scene_atoms_rec if has_scene else None,
                            scene_atoms_T=scene_atoms_T if has_scene else None,
                            profile=profile,
                            enable_hybrid_dct=enable_hybrid_dct,
                            pos_lut_y2=pos_lut_y2,
                            full_lut_y2=full_lut_y2,
                            lam=lam,
                        )

                        # (iv) B-frame SHIFT_BI + Hybrid DCT (uses same valid forward MV!)
                        if is_b and enable_hybrid_dct and next_y_hp is not None:
                            hp_n_u8, _, _ = next_y_hp
                            pred_nb = fetch_halfpel_blocks(
                                hp_n_u8, stride, plane_size, v_r_idx, nx8,
                                _clip_mv_hp(-v_dx.astype(np.int32)),
                                _clip_mv_hp(-v_dy.astype(np.int32)),
                                MV_SEARCH_RADIUS,
                            )
                            pred_pf_u8 = fetch_halfpel_blocks(
                                hp_prev_u8, stride, plane_size, v_r_idx, nx8, v_dx, v_dy, MV_SEARCH_RADIUS
                            )
                            pred_bi = _avg_u8_det(pred_pf_u8, pred_nb).astype(np.float32)
                            res_bi = cur_blocks_8[v_r_idx] - pred_bi
                            q_bi, rec_bi, nnz_bi = dct_quantize_blocks(res_bi, k_dct, q_dct_y)
                            err_bi = res_bi - rec_bi
                            mse_bi = np.mean(err_bi * err_bi, axis=1)
                            cost_bi = mse_bi + np.float32(lam) * (
                                v_bits + np.float32(BITS_Y8_DCT_BASE - 1.5) + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_bi
                            )
                            win = (nnz_bi > 0) & (cost_bi < best_y8_cost[v_r_idx])
                            if np.any(win):
                                wi = v_r_idx[win]
                                best_y8_mode[wi] = Y8_SHIFT_BI_RES_DCT
                                best_y8_cost[wi] = cost_bi[win]
                                best_y8_mse[wi] = mse_bi[win]
                                y8_mv_dx_all[wi] = v_dx[win]
                                y8_mv_dy_all[wi] = v_dy[win]
                                dct_q_all[wi] = q_bi[win]

                    # (v) B-frame SHIFT_BWD + Hybrid DCT (handles newly exposed regions!)
                    if is_b and enable_hybrid_dct and next_y_hp is not None:
                        hp_n_u8, _, _ = next_y_hp
                        rb_dx = b8_dx[need_res_pos]
                        rb_dy = b8_dy[need_res_pos]
                        rb_bits = b8_bits[need_res_pos]
                        pred_bwd = fetch_halfpel_blocks(
                            hp_n_u8, stride, plane_size, r_idx, nx8, rb_dx, rb_dy, MV_SEARCH_RADIUS
                        ).astype(np.float32)
                        res_bwd = c_r - pred_bwd
                        q_bw, rec_bw, nnz_bw = dct_quantize_blocks(res_bwd, k_dct, q_dct_y)
                        err_bw = res_bwd - rec_bw
                        mse_bw = np.mean(err_bw * err_bw, axis=1)
                        cost_bw = mse_bw + np.float32(lam) * (
                            rb_bits + np.float32(BITS_Y8_DCT_BASE - 1.5) + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_bw
                        )
                        win = (nnz_bw > 0) & (cost_bw < best_y8_cost[r_idx])
                        if np.any(win):
                            wi = r_idx[win]
                            best_y8_mode[wi] = Y8_SHIFT_BWD_RES_DCT
                            best_y8_cost[wi] = cost_bw[win]
                            best_y8_mse[wi] = mse_bw[win]
                            y8_mv_dx_all[wi] = rb_dx[win]
                            y8_mv_dy_all[wi] = rb_dy[win]
                            dct_q_all[wi] = q_bw[win]

                # 3d. Intra fallback on hard leaves (disocclusions / scene changes!)
                intra_gate = np.float32(BITS_Y8_INTRA_FLAT * lam * 0.75)
                intra_cand_idx = hard_idx[best_y8_cost[hard_idx] > intra_gate]
                if intra_cand_idx.size > 0:
                    _compete_intra_leaves_v4(
                        leaf_idx=intra_cand_idx,
                        cur_blocks_8=cur_blocks_8,
                        best_y8_mode=best_y8_mode,
                        best_y8_cost=best_y8_cost,
                        best_y8_mse=best_y8_mse,
                        means_q_all=means_q_all,
                        gains1_all=gains1_all,
                        ids1_all=ids1_all,
                        scene_ids_all=scene_ids_all,
                        dct_q_all=dct_q_all,
                        codebook=codebook,
                        scene_atoms_rec=scene_atoms_rec if has_scene else None,
                        scene_atoms_T=scene_atoms_T if has_scene else None,
                        profile=profile,
                        enable_hybrid_dct=enable_hybrid_dct,
                        pos_lut_y1=pos_lut_y1,
                        full_lut_y1=full_lut_y1,
                        lam=lam,
                    )

        # ---- Bottom-Up Quadtree Decision: 8x8 -> 16x16 -> 32x32 ----
        leaf_cost_2d = best_y8_cost.reshape(ny8, nx8)
        split16_cost_2d = (
            leaf_cost_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
            + np.float32(lam * BITS_Q16_SPLIT)
        )
        # Fast-skipped 16x16 blocks MUST pick their clean zero-MV mode (never split)
        q16_do_split = (~q16_fast_skip_2d) & (split16_cost_2d < best16_nosplit_cost)
        q16_modes_2d = np.where(q16_do_split, np.uint8(QT_SPLIT), best16_nosplit_mode)
        q16_best_cost_2d = np.where(q16_do_split, split16_cost_2d, best16_nosplit_cost)

        split32_cost_2d = (
            q16_best_cost_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
            + np.float32(lam * BITS_Q32_SPLIT)
        )
        q32_do_split = (~q32_fast_skip_2d) & (split32_cost_2d < best32_nosplit_cost)
        q32_modes_2d = np.where(q32_do_split, np.uint8(QT_SPLIT), best32_nosplit_mode)

    # ------------------------------------------------------------------
    # Emit Quantized Streams Strictly in Canonical Order
    # ------------------------------------------------------------------
    q32_1d = q32_modes_2d.ravel()
    split32_at_16 = np.repeat(np.repeat(q32_modes_2d == QT_SPLIT, 2, axis=0), 2, axis=1)
    q16_emitted = q16_modes_2d[split32_at_16]

    q16_eff_2d = np.where(split32_at_16, q16_modes_2d, np.uint8(255))
    split16_at_8 = np.repeat(np.repeat(q16_eff_2d == QT_SPLIT, 2, axis=0), 2, axis=1)
    y8_full_2d = best_y8_mode.reshape(ny8, nx8)
    y8_emitted = y8_full_2d[split16_at_8]

    y8_eff_2d = np.where(split16_at_8, y8_full_2d, np.uint8(255))
    y8_eff_1d = y8_eff_2d.ravel()

    q32_shift_mask = (q32_modes_2d == QT_SHIFT_FWD) | (q32_modes_2d == QT_SHIFT_BWD) | (q32_modes_2d == QT_SHIFT_BI)
    q16_shift_mask = (q16_eff_2d == QT_SHIFT_FWD) | (q16_eff_2d == QT_SHIFT_BWD) | (q16_eff_2d == QT_SHIFT_BI)
    y8_shift_mask = (
        (y8_eff_2d == Y8_SHIFT_FWD)
        | (y8_eff_2d == Y8_SHIFT_BWD)
        | (y8_eff_2d == Y8_SHIFT_BI)
        | (y8_eff_2d == Y8_SHIFT_FWD_RES_S)
        | (y8_eff_2d == Y8_SHIFT_FWD_RES_U)
        | (y8_eff_2d == Y8_SHIFT_FWD_RES_DCT)
        | (y8_eff_2d == Y8_SHIFT_BI_RES_DCT)
        | (y8_eff_2d == Y8_SHIFT_BWD_RES_DCT)
    )

    local_mv_dx = np.concatenate([
        q32_mv_dx_grid[q32_shift_mask.ravel()],
        q16_mv_dx_grid[q16_shift_mask.ravel()],
        y8_mv_dx_all[y8_shift_mask.ravel()],
    ]).astype(np.int8)
    local_mv_dy = np.concatenate([
        q32_mv_dy_grid[q32_shift_mask.ravel()],
        q16_mv_dy_grid[q16_shift_mask.ravel()],
        y8_mv_dy_all[y8_shift_mask.ravel()],
    ]).astype(np.int8)

    means_mask = (
        (y8_eff_1d == Y8_INTRA_FLAT)
        | (y8_eff_1d == Y8_INTRA_SCENE)
        | (y8_eff_1d == Y8_INTRA_UNIV_S1)
        | (y8_eff_1d == Y8_INTRA_DCT)
    )
    s1_mask = (y8_eff_1d == Y8_INTRA_SCENE) | (y8_eff_1d == Y8_INTRA_UNIV_S1)
    u1_mask = y8_eff_1d == Y8_INTRA_UNIV_S1
    sc_mask = (
        (y8_eff_1d == Y8_GLOBAL_RES_S)
        | (y8_eff_1d == Y8_SHIFT_FWD_RES_S)
        | (y8_eff_1d == Y8_INTRA_SCENE)
    )
    g2_mask = (
        (y8_eff_1d == Y8_GLOBAL_RES_S)
        | (y8_eff_1d == Y8_GLOBAL_RES_U)
        | (y8_eff_1d == Y8_SHIFT_FWD_RES_S)
        | (y8_eff_1d == Y8_SHIFT_FWD_RES_U)
    )
    u2_mask = (y8_eff_1d == Y8_GLOBAL_RES_U) | (y8_eff_1d == Y8_SHIFT_FWD_RES_U)
    dct_mask = (
        (y8_eff_1d == Y8_GLOBAL_RES_DCT)
        | (y8_eff_1d == Y8_SHIFT_FWD_RES_DCT)
        | (y8_eff_1d == Y8_SHIFT_BI_RES_DCT)
        | (y8_eff_1d == Y8_SHIFT_BWD_RES_DCT)
        | (y8_eff_1d == Y8_BG_RES_DCT)
        | (y8_eff_1d == Y8_INTRA_DCT)
    )

    f_means_q = means_q_all[means_mask]
    f_gains1_q = gains1_all[s1_mask]
    f_ids1 = ids1_all[u1_mask]
    f_scene_ids = scene_ids_all[sc_mask]
    f_gains2_q = gains2_all[g2_mask]
    f_ids2 = ids2_all[u2_mask]
    f_dct_q = dct_q_all[dct_mask]

    # Reconstruct strictly via shared deterministic decoder -> ZERO DRIFT!
    rec_y_u8, eff_dir_2d, eff_dx_2d, eff_dy_2d, q16_rec_2d, y8_rec_2d = reconstruct_y_plane_v4(
        ny32=ny32,
        nx32=nx32,
        frame_type=frame_type,
        gmv_fwd_hp=gmv_fwd_hp,
        gmv_bwd_hp=gmv_bwd_hp,
        q32_modes_1d=q32_1d,
        q16_modes_emitted=q16_emitted,
        y8_modes_emitted=y8_emitted,
        local_mv_dx_hp=local_mv_dx,
        local_mv_dy_hp=local_mv_dy,
        means_q=f_means_q,
        gains1_q=f_gains1_q,
        ids1=f_ids1,
        scene_ids=f_scene_ids,
        gains2_q=f_gains2_q,
        ids2=f_ids2,
        dct_q=f_dct_q,
        prev_y_u8=prev_y_u8,
        prev_y_hp=prev_y_hp,
        next_y_u8=next_y_u8,
        next_y_hp=next_y_hp,
        bg_y_u8=bg_y_u8,
        codebook=codebook,
        scene_atoms_rec=scene_atoms_rec,
        profile=profile,
        full_lut_y1=full_lut_y1,
        full_lut_y2=full_lut_y2,
        deblock_enabled=profile.deblock_enabled,
    )

    return {
        "rec_y_u8": rec_y_u8,
        "eff_dir_2d": eff_dir_2d,
        "eff_dx_2d": eff_dx_2d,
        "eff_dy_2d": eff_dy_2d,
        "gmv_fwd_hp": gmv_fwd_hp,
        "gmv_bwd_hp": gmv_bwd_hp,
        "q32_1d": q32_1d,
        "q16_emitted": q16_emitted,
        "y8_emitted": y8_emitted,
        "q16_2d": q16_rec_2d,
        "y8_2d": y8_rec_2d,
        "local_mv_dx": local_mv_dx,
        "local_mv_dy": local_mv_dy,
        "means_q": f_means_q,
        "gains1_q": f_gains1_q,
        "ids1": f_ids1,
        "scene_ids": f_scene_ids,
        "gains2_q": f_gains2_q,
        "ids2": f_ids2,
        "dct_q": f_dct_q,
    }


def _compete_inter_residual_v4(
    r_idx: np.ndarray,
    res_f32: np.ndarray,
    base_bits: np.ndarray,
    mode_s: int,
    mode_u: int,
    mode_dct: int,
    mv_dx: Optional[np.ndarray],
    mv_dy: Optional[np.ndarray],
    best_y8_mode: np.ndarray,
    best_y8_cost: np.ndarray,
    best_y8_mse: np.ndarray,
    y8_mv_dx_all: np.ndarray,
    y8_mv_dy_all: np.ndarray,
    scene_ids_all: np.ndarray,
    gains2_all: np.ndarray,
    ids2_all: np.ndarray,
    dct_q_all: np.ndarray,
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    scene_atoms_T: Optional[torch.Tensor],
    profile: ProfileConfigV4,
    enable_hybrid_dct: bool,
    pos_lut_y2: np.ndarray,
    full_lut_y2: np.ndarray,
    lam: float,
) -> None:
    """RDO competition on inter residuals: Scene Dict (1B) vs Univ y_stage2 (2B) vs Hybrid DCT."""
    # 1. Scene Mini-Dictionary residual (1B)
    if scene_atoms_rec is not None and scene_atoms_T is not None:
        s_ids, s_raw_g = vq_signed_search(res_f32, scene_atoms_T)
        s_gq = quantize_gains(s_raw_g, pos_lut_y2)
        s_g = dequantize_gains(s_gq, full_lut_y2)
        err_s = res_f32 - s_g[:, None] * scene_atoms_rec[s_ids]
        mse_s = np.mean(err_s * err_s, axis=1)
        cost_s = mse_s + np.float32(lam) * (base_bits + np.float32(BITS_Y8_RES_SCENE_EXTRA))
        win = (s_gq != 0) & (cost_s < best_y8_cost[r_idx])
        if np.any(win):
            wi = r_idx[win]
            best_y8_mode[wi] = np.uint8(mode_s)
            best_y8_cost[wi] = cost_s[win]
            best_y8_mse[wi] = mse_s[win]
            scene_ids_all[wi] = s_ids[win].astype(np.uint8)
            gains2_all[wi] = s_gq[win]
            if mv_dx is not None and mv_dy is not None:
                y8_mv_dx_all[wi] = mv_dx[win]
                y8_mv_dy_all[wi] = mv_dy[win]

    # 2. Universal y_stage2 residual (2B)
    u_ids, u_raw_g = vq_signed_search(res_f32, codebook.y_stage2_T)
    u_gq = quantize_gains(u_raw_g, pos_lut_y2)
    u_g = dequantize_gains(u_gq, full_lut_y2)
    err_u = res_f32 - u_g[:, None] * codebook.y_stage2[u_ids]
    mse_u = np.mean(err_u * err_u, axis=1)
    cost_u = mse_u + np.float32(lam) * (base_bits + np.float32(BITS_Y8_RES_UNIV_EXTRA))
    win = (u_gq != 0) & (cost_u < best_y8_cost[r_idx])
    if np.any(win):
        wi = r_idx[win]
        best_y8_mode[wi] = np.uint8(mode_u)
        best_y8_cost[wi] = cost_u[win]
        best_y8_mse[wi] = mse_u[win]
        ids2_all[wi] = u_ids[win].astype(np.uint16)
        gains2_all[wi] = u_gq[win]
        if mv_dx is not None and mv_dy is not None:
            y8_mv_dx_all[wi] = mv_dx[win]
            y8_mv_dy_all[wi] = mv_dy[win]

    # 3. Sparse Continuous Hybrid 8x8 DCT!
    if enable_hybrid_dct:
        q_d, rec_d, nnz_d = dct_quantize_blocks(res_f32, profile.k_dct, profile.q_dct_y)
        err_d = res_f32 - rec_d
        mse_d = np.mean(err_d * err_d, axis=1)
        dct_extra = np.float32(BITS_Y8_DCT_BASE - 2.0) + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_d
        cost_d = mse_d + np.float32(lam) * (base_bits + dct_extra)
        win = (nnz_d > 0) & (cost_d < best_y8_cost[r_idx])
        if np.any(win):
            wi = r_idx[win]
            best_y8_mode[wi] = np.uint8(mode_dct)
            best_y8_cost[wi] = cost_d[win]
            best_y8_mse[wi] = mse_d[win]
            dct_q_all[wi] = q_d[win]
            if mv_dx is not None and mv_dy is not None:
                y8_mv_dx_all[wi] = mv_dx[win]
                y8_mv_dy_all[wi] = mv_dy[win]


def _compete_intra_leaves_v4(
    leaf_idx: np.ndarray,
    cur_blocks_8: np.ndarray,
    best_y8_mode: np.ndarray,
    best_y8_cost: np.ndarray,
    best_y8_mse: np.ndarray,
    means_q_all: np.ndarray,
    gains1_all: np.ndarray,
    ids1_all: np.ndarray,
    scene_ids_all: np.ndarray,
    dct_q_all: np.ndarray,
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    scene_atoms_T: Optional[torch.Tensor],
    profile: ProfileConfigV4,
    enable_hybrid_dct: bool,
    pos_lut_y1: np.ndarray,
    full_lut_y1: np.ndarray,
    lam: float,
) -> None:
    """RDO competition across Intra modes: FLAT, SCENE_DICT, UNIV_S1, and HYBRID_DCT_INTRA."""
    blks = cur_blocks_8[leaf_idx]
    means = blks.mean(axis=1)
    mq = np.clip(np.rint(means / float(profile.q_mean_y)), 0.0, 255.0).astype(np.uint8)
    m_rec = np.minimum(mq.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0))
    ac = blks - m_rec[:, None]

    # 1. INTRA_FLAT
    mse_flat = np.mean(ac * ac, axis=1)
    cost_flat = mse_flat + np.float32(lam * BITS_Y8_INTRA_FLAT)
    win = cost_flat < best_y8_cost[leaf_idx]
    if np.any(win):
        wi = leaf_idx[win]
        best_y8_mode[wi] = Y8_INTRA_FLAT
        best_y8_cost[wi] = cost_flat[win]
        best_y8_mse[wi] = mse_flat[win]
        means_q_all[wi] = mq[win]

    # Only run textured intra on tiles with meaningful AC variance
    tex_pos = np.flatnonzero(mse_flat > np.float32(2.5 * lam))
    if tex_pos.size == 0:
        return
    t_idx = leaf_idx[tex_pos]
    t_ac = ac[tex_pos]
    t_mq = mq[tex_pos]

    # 2. INTRA_SCENE
    if scene_atoms_rec is not None and scene_atoms_T is not None:
        s_ids, s_raw_g = vq_signed_search(t_ac, scene_atoms_T)
        s_gq = quantize_gains(s_raw_g, pos_lut_y1)
        s_g = dequantize_gains(s_gq, full_lut_y1)
        err_s = t_ac - s_g[:, None] * scene_atoms_rec[s_ids]
        mse_s = np.mean(err_s * err_s, axis=1)
        cost_s = mse_s + np.float32(lam * BITS_Y8_INTRA_SCENE)
        win = (s_gq != 0) & (cost_s < best_y8_cost[t_idx])
        if np.any(win):
            wi = t_idx[win]
            best_y8_mode[wi] = Y8_INTRA_SCENE
            best_y8_cost[wi] = cost_s[win]
            best_y8_mse[wi] = mse_s[win]
            means_q_all[wi] = t_mq[win]
            gains1_all[wi] = s_gq[win]
            scene_ids_all[wi] = s_ids[win].astype(np.uint8)

    # 3. INTRA_UNIV_S1
    u_ids, u_raw_g = vq_signed_search(t_ac, codebook.y_stage1_T)
    u_gq = quantize_gains(u_raw_g, pos_lut_y1)
    u_g = dequantize_gains(u_gq, full_lut_y1)
    err_u = t_ac - u_g[:, None] * codebook.y_stage1[u_ids]
    mse_u = np.mean(err_u * err_u, axis=1)
    cost_u = mse_u + np.float32(lam * BITS_Y8_INTRA_UNIV_S1)
    win = (u_gq != 0) & (cost_u < best_y8_cost[t_idx])
    if np.any(win):
        wi = t_idx[win]
        best_y8_mode[wi] = Y8_INTRA_UNIV_S1
        best_y8_cost[wi] = cost_u[win]
        best_y8_mse[wi] = mse_u[win]
        means_q_all[wi] = t_mq[win]
        gains1_all[wi] = u_gq[win]
        ids1_all[wi] = u_ids[win].astype(np.uint16)

    # 4. INTRA_DCT (mean + sparse Hybrid DCT!)
    if enable_hybrid_dct:
        q_d, rec_d, nnz_d = dct_quantize_blocks(t_ac, profile.k_dct, profile.q_dct_y)
        err_d = t_ac - rec_d
        mse_d = np.mean(err_d * err_d, axis=1)
        cost_d = mse_d + np.float32(lam) * (
            np.float32(BITS_Y8_INTRA_FLAT + BITS_Y8_DCT_BASE - 2.0)
            + np.float32(BITS_Y8_DCT_PER_NNZ) * nnz_d
        )
        win = (nnz_d > 0) & (cost_d < best_y8_cost[t_idx])
        if np.any(win):
            wi = t_idx[win]
            best_y8_mode[wi] = Y8_INTRA_DCT
            best_y8_cost[wi] = cost_d[win]
            best_y8_mse[wi] = mse_d[win]
            means_q_all[wi] = t_mq[win]
            dct_q_all[wi] = q_d[win]


def _encode_chroma_plane_v4(
    cur_c_f32: np.ndarray,
    frame_type: int,
    prev_c_u8: Optional[np.ndarray],
    next_c_u8: Optional[np.ndarray],
    bg_c_u8: Optional[np.ndarray],
    cgmv_fwd_hp: Tuple[int, int],
    cgmv_bwd_hp: Tuple[int, int],
    c_dir_1d: np.ndarray,
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    codebook: UniversalCodebook,
    profile: ProfileConfigV4,
    enable_hybrid_dct: bool,
    pos_lut_c: np.ndarray,
    full_lut_c: np.ndarray,
) -> Dict[str, Any]:
    """Encode one 4:2:0 chroma plane (`Cr` or `Cb`) with zero-MV inheritance + sparse CDCT_8."""
    hc, wc = cur_c_f32.shape
    ncy, ncx = hc // 8, wc // 8
    n_c = ncy * ncx

    lam_y = profile.lambda_p * (profile.lambda_b_scale if frame_type == FTYPE_B else 1.0)
    lam_c = float(lam_y * profile.lambda_chroma_scale)

    cur_blks = plane_to_blocks(cur_c_f32)
    best_mode = np.full(n_c, CMODE4_FLAT, dtype=np.uint8)
    best_cost = np.full(n_c, np.inf, dtype=np.float32)
    best_mse = np.full(n_c, np.inf, dtype=np.float32)

    means_q_all = np.zeros(n_c, dtype=np.uint8)
    gains1_all = np.zeros(n_c, dtype=np.int8)
    ids1_all = np.zeros(n_c, dtype=np.uint16)
    cdct_q_all = np.zeros((n_c, K_CDCT), dtype=np.int8)

    # 1. BG_COPY (even on I-frames!)
    if bg_c_u8 is not None:
        bg_blks = plane_to_blocks(bg_c_u8).astype(np.float32)
        mse = np.mean((cur_blks - bg_blks) ** 2, axis=1)
        cost = mse + np.float32(lam_c * CBITS4_ZERO_MV)
        w = cost < best_cost
        best_mode[w] = CMODE4_BG_COPY
        best_cost[w] = cost[w]
        best_mse[w] = mse[w]

    # 2. Inter predictors (P & B)
    glob_blks: Optional[np.ndarray] = None
    shift_blks: Optional[np.ndarray] = None
    if frame_type != FTYPE_I and prev_c_u8 is not None:
        prev_blks = plane_to_blocks(prev_c_u8).astype(np.float32)
        mse_hp = np.mean((cur_blks - prev_blks) ** 2, axis=1)
        c_hp = mse_hp + np.float32(lam_c * CBITS4_ZERO_MV)
        w = c_hp < best_cost
        best_mode[w] = CMODE4_HOLD_PREV
        best_cost[w] = c_hp[w]
        best_mse[w] = mse_hp[w]

        p_gmc = _fetch_plane_hp_or_direct(prev_c_u8, None, cgmv_fwd_hp[0], cgmv_fwd_hp[1])
        if frame_type == FTYPE_B and next_c_u8 is not None:
            next_blks = plane_to_blocks(next_c_u8).astype(np.float32)
            mse_hn = np.mean((cur_blks - next_blks) ** 2, axis=1)
            c_hn = mse_hn + np.float32(lam_c * (CBITS4_ZERO_MV + 0.05))
            w = c_hn < best_cost
            best_mode[w] = CMODE4_HOLD_NEXT
            best_cost[w] = c_hn[w]
            best_mse[w] = mse_hn[w]

            ba_blks = plane_to_blocks(_avg_u8_det(prev_c_u8, next_c_u8)).astype(np.float32)
            mse_ba = np.mean((cur_blks - ba_blks) ** 2, axis=1)
            c_ba = mse_ba + np.float32(lam_c * (CBITS4_ZERO_MV + 0.02))
            w = c_ba < best_cost
            best_mode[w] = CMODE4_BI_AVG
            best_cost[w] = c_ba[w]
            best_mse[w] = mse_ba[w]

            n_gmc = _fetch_plane_hp_or_direct(next_c_u8, None, cgmv_bwd_hp[0], cgmv_bwd_hp[1])
            glob_blks = plane_to_blocks(_avg_u8_det(p_gmc, n_gmc)).astype(np.float32)
        else:
            glob_blks = plane_to_blocks(p_gmc).astype(np.float32)

        mse_gl = np.mean((cur_blks - glob_blks) ** 2, axis=1)
        c_gl = mse_gl + np.float32(lam_c * (CBITS4_ZERO_MV + 0.08))
        w = c_gl < best_cost
        best_mode[w] = CMODE4_GLOBAL
        best_cost[w] = c_gl[w]
        best_mse[w] = mse_gl[w]

        # Inherited SHIFT from overlying 2x2 Y MVs (FREE!)
        has_mv_idx = np.flatnonzero(c_dir_1d != DIR_NONE)
        if has_mv_idx.size > 0:
            shift_blks = prev_blks.copy()
            d_sel = c_dir_1d[has_mv_idx]
            f_sub = has_mv_idx[d_sel == DIR_FWD]
            if f_sub.size > 0:
                shift_blks[f_sub] = fetch_halfpel_blocks_direct(
                    prev_c_u8, f_sub, ncx, cdx_1d[f_sub], cdy_1d[f_sub], MV_SEARCH_RADIUS
                ).astype(np.float32)
            b_sub = has_mv_idx[d_sel == DIR_BWD]
            if b_sub.size > 0 and next_c_u8 is not None:
                shift_blks[b_sub] = fetch_halfpel_blocks_direct(
                    next_c_u8, b_sub, ncx, cdx_1d[b_sub], cdy_1d[b_sub], MV_SEARCH_RADIUS
                ).astype(np.float32)
            bi_sub = has_mv_idx[d_sel == DIR_BI]
            if bi_sub.size > 0 and next_c_u8 is not None:
                fu = fetch_halfpel_blocks_direct(
                    prev_c_u8, bi_sub, ncx, cdx_1d[bi_sub], cdy_1d[bi_sub], MV_SEARCH_RADIUS
                )
                bu = fetch_halfpel_blocks_direct(
                    next_c_u8, bi_sub, ncx,
                    np.clip(-cdx_1d[bi_sub].astype(np.int32), -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
                    np.clip(-cdy_1d[bi_sub].astype(np.int32), -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
                    MV_SEARCH_RADIUS,
                )
                shift_blks[bi_sub] = _avg_u8_det(fu, bu).astype(np.float32)

            mse_sh = np.mean((cur_blks[has_mv_idx] - shift_blks[has_mv_idx]) ** 2, axis=1)
            c_sh = mse_sh + np.float32(lam_c * CBITS4_SHIFT)
            w = c_sh < best_cost[has_mv_idx]
            if np.any(w):
                wi = has_mv_idx[w]
                best_mode[wi] = CMODE4_SHIFT
                best_cost[wi] = c_sh[w]
                best_mse[wi] = mse_sh[w]

        # Inter + Sparse CDCT_8 on high-error chroma tiles
        if enable_hybrid_dct:
            c_res_idx = np.flatnonzero(best_mse > np.float32(5.5 * lam_c))
            if c_res_idx.size > 0:
                if glob_blks is not None:
                    res_g = cur_blks[c_res_idx] - glob_blks[c_res_idx]
                    qg, recg, nnzg = dct_quantize_blocks(res_g, K_CDCT, profile.q_dct_c)
                    mseg = np.mean((res_g - recg) ** 2, axis=1)
                    costg = mseg + np.float32(lam_c) * (
                        np.float32(CBITS4_DCT_BASE) + np.float32(CBITS4_DCT_PER_NNZ) * nnzg
                    )
                    w = (nnzg > 0) & (costg < best_cost[c_res_idx])
                    if np.any(w):
                        wi = c_res_idx[w]
                        best_mode[wi] = CMODE4_GLOBAL_DCT
                        best_cost[wi] = costg[w]
                        best_mse[wi] = mseg[w]
                        cdct_q_all[wi] = qg[w]

                if shift_blks is not None:
                    sh_sub = c_res_idx[c_dir_1d[c_res_idx] != DIR_NONE]
                    if sh_sub.size > 0:
                        res_s = cur_blks[sh_sub] - shift_blks[sh_sub]
                        qs, recs, nnzs = dct_quantize_blocks(res_s, K_CDCT, profile.q_dct_c)
                        mses = np.mean((res_s - recs) ** 2, axis=1)
                        costs = mses + np.float32(lam_c) * (
                            np.float32(CBITS4_DCT_BASE + 0.5) + np.float32(CBITS4_DCT_PER_NNZ) * nnzs
                        )
                        w = (nnzs > 0) & (costs < best_cost[sh_sub])
                        if np.any(w):
                            wi = sh_sub[w]
                            best_mode[wi] = CMODE4_SHIFT_DCT
                            best_cost[wi] = costs[w]
                            best_mse[wi] = mses[w]
                            cdct_q_all[wi] = qs[w]

    # 3. Intra Chroma (FLAT, DICT_S1, DCT_INTRA) on tiles that still exceed intra gate
    intra_cand = np.flatnonzero(
        best_cost > np.float32(lam_c * CBITS4_FLAT * 0.85)
    ) if frame_type != FTYPE_I else np.flatnonzero(best_mse > np.float32(1.5 * lam_c))

    if intra_cand.size > 0:
        blks = cur_blks[intra_cand]
        means = blks.mean(axis=1)
        mq = np.clip(np.rint(means / float(profile.q_mean_c)), 0.0, 255.0).astype(np.uint8)
        m_rec = np.minimum(mq.astype(np.float32) * np.float32(profile.q_mean_c), np.float32(255.0))
        ac = blks - m_rec[:, None]

        mse_f = np.mean(ac * ac, axis=1)
        cost_f = mse_f + np.float32(lam_c * CBITS4_FLAT)
        w = cost_f < best_cost[intra_cand]
        if np.any(w):
            wi = intra_cand[w]
            best_mode[wi] = CMODE4_FLAT
            best_cost[wi] = cost_f[w]
            best_mse[wi] = mse_f[w]
            means_q_all[wi] = mq[w]

        tex_pos = np.flatnonzero(mse_f > np.float32(2.5 * lam_c))
        if tex_pos.size > 0:
            t_idx = intra_cand[tex_pos]
            t_ac = ac[tex_pos]
            t_mq = mq[tex_pos]

            c_ids, c_rg = vq_signed_search(t_ac, codebook.c_stage1_T)
            c_gq = quantize_gains(c_rg, pos_lut_c)
            c_g = dequantize_gains(c_gq, full_lut_c)
            mse_s1 = np.mean((t_ac - c_g[:, None] * codebook.c_stage1[c_ids]) ** 2, axis=1)
            cost_s1 = mse_s1 + np.float32(lam_c * CBITS4_DICT_S1)
            w = (c_gq != 0) & (cost_s1 < best_cost[t_idx])
            if np.any(w):
                wi = t_idx[w]
                best_mode[wi] = CMODE4_DICT_S1
                best_cost[wi] = cost_s1[w]
                best_mse[wi] = mse_s1[w]
                means_q_all[wi] = t_mq[w]
                gains1_all[wi] = c_gq[w]
                ids1_all[wi] = c_ids[w].astype(np.uint16)

            if enable_hybrid_dct:
                qd, recd, nnzd = dct_quantize_blocks(t_ac, K_CDCT, profile.q_dct_c)
                msed = np.mean((t_ac - recd) ** 2, axis=1)
                costd = msed + np.float32(lam_c) * (
                    np.float32(CBITS4_FLAT + CBITS4_DCT_BASE - 1.5)
                    + np.float32(CBITS4_DCT_PER_NNZ) * nnzd
                )
                w = (nnzd > 0) & (costd < best_cost[t_idx])
                if np.any(w):
                    wi = t_idx[w]
                    best_mode[wi] = CMODE4_DCT_INTRA
                    best_cost[wi] = costd[w]
                    best_mse[wi] = msed[w]
                    means_q_all[wi] = t_mq[w]
                    cdct_q_all[wi] = qd[w]

    # Emit streams & reconstruct deterministically!
    m_mask = (best_mode == CMODE4_FLAT) | (best_mode == CMODE4_DICT_S1) | (best_mode == CMODE4_DCT_INTRA)
    s1_mask = best_mode == CMODE4_DICT_S1
    dct_mask = (
        (best_mode == CMODE4_DCT_INTRA)
        | (best_mode == CMODE4_GLOBAL_DCT)
        | (best_mode == CMODE4_SHIFT_DCT)
    )

    f_means = means_q_all[m_mask]
    f_gains1 = gains1_all[s1_mask]
    f_ids1 = ids1_all[s1_mask]
    f_dct = cdct_q_all[dct_mask]

    rec_c_u8 = reconstruct_chroma_plane_v4(
        ncy=ncy,
        ncx=ncx,
        frame_type=frame_type,
        c_modes_1d=best_mode,
        cgmv_fwd_hp=cgmv_fwd_hp,
        cgmv_bwd_hp=cgmv_bwd_hp,
        c_dir_1d=c_dir_1d,
        cdx_1d=cdx_1d,
        cdy_1d=cdy_1d,
        c_means_q=f_means,
        c_gains1_q=f_gains1,
        c_ids1=f_ids1,
        c_dct_q=f_dct,
        prev_c_u8=prev_c_u8,
        next_c_u8=next_c_u8,
        bg_c_u8=bg_c_u8,
        codebook=codebook,
        profile=profile,
        full_lut_c=full_lut_c,
        deblock_enabled=profile.deblock_enabled,
    )

    return {
        "rec_c_u8": rec_c_u8,
        "modes_1d": best_mode,
        "means_q": f_means,
        "gains1_q": f_gains1,
        "ids1": f_ids1,
        "dct_q": f_dct,
    }


# ---------------------------------------------------------------------------
# Public API 1: `encode_frames_v4`
# ---------------------------------------------------------------------------

def encode_frames_v4(
    frames_bgr: Sequence[np.ndarray],
    out_lmvq4: Union[str, Path],
    codebook_path: Union[str, Path],
    profile: str = "balanced",
    fps: float = 24.0,
    enable_bg_memory: bool = True,
    enable_bframes: bool = True,
    enable_hybrid_dct: bool = True,
    enable_scene_dict: bool = True,
    scene_dict_size: int = 256,
    audio_bytes: Optional[bytes] = None,
    audio_codec: Optional[str] = None,
    return_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Encode a sequence of BGR frames into a `.lmvq4` file (100% bit-exact, ZERO FFmpeg video)."""
    t_total0 = time.perf_counter()
    if profile not in PROFILES_V4:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {list(PROFILES_V4)}")
    prof = PROFILES_V4[profile]
    n_frames = len(frames_bgr)
    if n_frames == 0:
        raise ValueError("frames_bgr is empty")

    orig_h, orig_w = frames_bgr[0].shape[:2]
    pad_h, pad_w, _, _ = pad_dimensions_32(orig_h, orig_w)
    ny32, nx32 = pad_h // 32, pad_w // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    ncy, ncx = ny8 // 2, nx8 // 2
    n_q32 = ny32 * nx32
    n_ctiles = ncy * ncx

    codebook = UniversalCodebook(str(codebook_path))
    pos_lut_y1, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    pos_lut_y2, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    pos_lut_c, full_lut_c = build_gain_lut(prof.gain_step_c)

    # Convert all frames to padded YCrCb 4:2:0 once (fast & reused by BG_MEMORY + encoding)
    y_frames: List[np.ndarray] = []
    cr_frames: List[np.ndarray] = []
    cb_frames: List[np.ndarray] = []
    for fr in frames_bgr:
        yf, crf, cbf = bgr_to_ycrcb_420_v3(fr)
        y_frames.append(yf)
        cr_frames.append(crf)
        cb_frames.append(cbf)

    # 1. Persistent Background Memory (auto-detected)
    bg_memory_used = False
    bg_payload = b""
    bg_y_u8: Optional[np.ndarray] = None
    bg_cr_u8: Optional[np.ndarray] = None
    bg_cb_u8: Optional[np.ndarray] = None
    if enable_bg_memory:
        bg_memory_used, bg_payload, bg_y_u8, bg_cr_u8, bg_cb_u8 = detect_and_build_bg_memory(
            y_frames, cr_frames, cb_frames, prof
        )

    # 2. Adaptive Scene Mini-Dictionary
    scene_atoms_i8 = np.empty((0, 64), dtype=np.int8)
    scene_atoms_rec: Optional[np.ndarray] = None
    scene_atoms_T: Optional[torch.Tensor] = None
    scene_dict_train_sec = 0.0
    actual_scene_k = 0
    if enable_scene_dict and scene_dict_size > 0:
        scene_atoms_i8, atoms_f32, scene_dict_train_sec = train_scene_dictionary_v3(
            frames_bgr, codebook, scene_dict_size=scene_dict_size
        )
        if scene_atoms_i8.shape[0] > 0:
            actual_scene_k = int(scene_atoms_i8.shape[0])
            scene_atoms_rec = atoms_f32
            scene_atoms_T = torch.from_numpy(np.ascontiguousarray(atoms_f32.T))

    # 3. Coding Schedule (`I - B - P - B - P ...`)
    schedule = build_coding_schedule(n_frames, prof.keyint, enable_bframes)

    # Reconstructed anchor cache indexed by frame_idx (only anchors need to stay cached!)
    rec_y_cache: Dict[int, np.ndarray] = {}
    rec_y_hp_cache: Dict[int, Tuple[np.ndarray, int, int]] = {}
    rec_cr_cache: Dict[int, np.ndarray] = {}
    rec_cb_cache: Dict[int, np.ndarray] = {}

    # Stream accumulators (in coding order)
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

    # Diagnostics counters (in 8x8 Y tile units)
    cnt_q32_tiles = 0
    cnt_q16_tiles = 0
    cnt_leaf_tiles = 0
    cnt_pred_hold_prev = 0
    cnt_pred_bg_copy = 0
    cnt_pred_bi_or_gmc = 0
    cnt_pred_shift = 0
    cnt_pred_intra = 0
    cnt_res_none = 0
    cnt_res_scene = 0
    cnt_res_univ = 0
    cnt_res_dct = 0

    prev_p_gmv_hp: Tuple[int, int] = (0, 0)

    def _get_y_hp(ref_idx: int) -> Tuple[np.ndarray, int, int]:
        if ref_idx not in rec_y_hp_cache:
            rec_y_hp_cache[ref_idx] = build_halfpel_padded_planes(rec_y_cache[ref_idx], MV_SEARCH_RADIUS)
        return rec_y_hp_cache[ref_idx]

    for sched_pos, (fidx, ftype, ref0, ref1) in enumerate(schedule):
        prev_y_u8 = rec_y_cache[ref0] if ref0 >= 0 else None
        prev_y_hp = _get_y_hp(ref0) if ref0 >= 0 else None
        next_y_u8 = rec_y_cache[ref1] if ref1 >= 0 else None
        next_y_hp = _get_y_hp(ref1) if ref1 >= 0 else None

        y_res = _encode_y_frame_v4(
            cur_y_f32=y_frames[fidx],
            frame_type=ftype,
            prev_y_u8=prev_y_u8,
            prev_y_hp=prev_y_hp,
            next_y_u8=next_y_u8,
            next_y_hp=next_y_hp,
            bg_y_u8=bg_y_u8,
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

        # Append Y streams
        q32_1d = y_res["q32_1d"]
        q16_2d = y_res["q16_2d"]
        y8_2d = y_res["y8_2d"]
        q32_list.append(q32_1d)
        if y_res["q16_emitted"].size > 0:
            q16_list.append(y_res["q16_emitted"])
        if y_res["y8_emitted"].size > 0:
            y8_list.append(y_res["y8_emitted"])

        gf = y_res["gmv_fwd_hp"]
        gb = y_res["gmv_bwd_hp"]
        if ftype == FTYPE_P:
            gmv_bytes_list.append(np.array([gf[0], gf[1]], dtype=np.int8))
        elif ftype == FTYPE_B:
            gmv_bytes_list.append(np.array([gf[0], gf[1], gb[0], gb[1]], dtype=np.int8))

        if y_res["local_mv_dx"].size > 0:
            # Delta-encode local MVs relative to frame's forward GMV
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

        # Update area-weighted diagnostics
        q32_2d = q32_1d.reshape(ny32, nx32)
        q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
        q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)

        cnt_q32_tiles += int(np.sum(q32_2d != QT_SPLIT)) * 16
        cnt_q16_tiles += int(np.sum((q16_2d != QT_SPLIT) & (q16_2d != 255))) * 4
        cnt_leaf_tiles += int(np.sum(y8_2d != 255))

        is_hp = (q32_at_8 == QT_HOLD_PREV) | (q16_at_8 == QT_HOLD_PREV) | (y8_2d == Y8_HOLD_PREV)
        is_bg = (
            (q32_at_8 == QT_BG_COPY) | (q16_at_8 == QT_BG_COPY)
            | (y8_2d == Y8_BG_COPY) | (y8_2d == Y8_BG_RES_DCT)
        )
        is_bi_gmc = (
            (q32_at_8 == QT_GLOBAL) | (q16_at_8 == QT_GLOBAL)
            | (q32_at_8 == QT_HOLD_NEXT) | (q16_at_8 == QT_HOLD_NEXT)
            | (q32_at_8 == QT_BI_AVG) | (q16_at_8 == QT_BI_AVG)
            | (y8_2d == Y8_GLOBAL) | (y8_2d == Y8_HOLD_NEXT) | (y8_2d == Y8_BI_AVG)
            | (y8_2d == Y8_GLOBAL_RES_S) | (y8_2d == Y8_GLOBAL_RES_U) | (y8_2d == Y8_GLOBAL_RES_DCT)
        )
        is_sh = (
            (q32_at_8 == QT_SHIFT_FWD) | (q32_at_8 == QT_SHIFT_BWD) | (q32_at_8 == QT_SHIFT_BI)
            | (q16_at_8 == QT_SHIFT_FWD) | (q16_at_8 == QT_SHIFT_BWD) | (q16_at_8 == QT_SHIFT_BI)
            | (y8_2d == Y8_SHIFT_FWD) | (y8_2d == Y8_SHIFT_BWD) | (y8_2d == Y8_SHIFT_BI)
            | (y8_2d == Y8_SHIFT_FWD_RES_S) | (y8_2d == Y8_SHIFT_FWD_RES_U)
            | (y8_2d == Y8_SHIFT_FWD_RES_DCT) | (y8_2d == Y8_SHIFT_BI_RES_DCT) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
        )
        is_in = (
            (y8_2d == Y8_INTRA_FLAT) | (y8_2d == Y8_INTRA_SCENE)
            | (y8_2d == Y8_INTRA_UNIV_S1) | (y8_2d == Y8_INTRA_DCT)
        )
        cnt_pred_hold_prev += int(np.sum(is_hp))
        cnt_pred_bg_copy += int(np.sum(is_bg))
        cnt_pred_bi_or_gmc += int(np.sum(is_bi_gmc))
        cnt_pred_shift += int(np.sum(is_sh))
        cnt_pred_intra += int(np.sum(is_in))

        r_sc = int(np.sum((y8_2d == Y8_GLOBAL_RES_S) | (y8_2d == Y8_SHIFT_FWD_RES_S) | (y8_2d == Y8_INTRA_SCENE)))
        r_un = int(np.sum((y8_2d == Y8_GLOBAL_RES_U) | (y8_2d == Y8_SHIFT_FWD_RES_U) | (y8_2d == Y8_INTRA_UNIV_S1)))
        r_dc = int(np.sum(
            (y8_2d == Y8_GLOBAL_RES_DCT) | (y8_2d == Y8_SHIFT_FWD_RES_DCT)
            | (y8_2d == Y8_SHIFT_BI_RES_DCT) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
            | (y8_2d == Y8_BG_RES_DCT) | (y8_2d == Y8_INTRA_DCT)
        ))
        cnt_res_scene += r_sc
        cnt_res_univ += r_un
        cnt_res_dct += r_dc
        cnt_res_none += (ny8 * nx8) - (r_sc + r_un + r_dc)

        # Derive chroma MVs from Y and encode Cr + Cb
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

        prev_cr_u8 = rec_cr_cache[ref0] if ref0 >= 0 else None
        next_cr_u8 = rec_cr_cache[ref1] if ref1 >= 0 else None
        prev_cb_u8 = rec_cb_cache[ref0] if ref0 >= 0 else None
        next_cb_u8 = rec_cb_cache[ref1] if ref1 >= 0 else None

        cr_res = _encode_chroma_plane_v4(
            cr_frames[fidx], ftype, prev_cr_u8, next_cr_u8, bg_cr_u8,
            cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
            codebook, prof, enable_hybrid_dct, pos_lut_c, full_lut_c,
        )
        cb_res = _encode_chroma_plane_v4(
            cb_frames[fidx], ftype, prev_cb_u8, next_cb_u8, bg_cb_u8,
            cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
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

        # Cache anchor frames (I and P) and prune old anchors no longer needed
        if ftype != FTYPE_B:
            rec_y_cache[fidx] = y_res["rec_y_u8"]
            rec_cr_cache[fidx] = cr_res["rec_c_u8"]
            rec_cb_cache[fidx] = cb_res["rec_c_u8"]
        if ftype == FTYPE_B and ref0 >= 0:
            # Once B-frame finishes, ref0 is never needed again!
            rec_y_cache.pop(ref0, None)
            rec_y_hp_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)
        elif ftype == FTYPE_I:
            # New GOP clears previous anchors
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

    # ------------------------------------------------------------------
    # Assemble & Compress All 23 Streams into `.lmvq4` Container
    # ------------------------------------------------------------------
    def _cat_bytes(lst: List[np.ndarray]) -> bytes:
        if not lst:
            return b""
        return np.concatenate(lst).tobytes()

    # Temporal transpose of Q32 modes: (n_frames, n_q32) -> (n_q32, n_frames)
    q32_transposed = np.ascontiguousarray(np.stack(q32_list, axis=0).T).tobytes()
    # Temporal transpose of Chroma modes: Cr (n_ctiles, n_frames) + Cb (n_ctiles, n_frames)
    c_modes_transposed = (
        np.ascontiguousarray(np.stack(c_modes_cr_list, axis=0).T).tobytes()
        + np.ascontiguousarray(np.stack(c_modes_cb_list, axis=0).T).tobytes()
    )

    # Band-separated DCT streams: (N_total, K) -> transpose (K, N_total) for massive LZMA2 zero-run gain!
    if y_dct_list:
        y_dct_all = np.concatenate(y_dct_list, axis=0)
        y_dct_raw = np.ascontiguousarray(y_dct_all.T).tobytes()
    else:
        y_dct_raw = b""

    if c_dct_list:
        c_dct_all = np.concatenate(c_dct_list, axis=0)
        c_dct_raw = np.ascontiguousarray(c_dct_all.T).tobytes()
    else:
        c_dct_raw = b""

    audio_raw = audio_bytes if (audio_bytes is not None and len(audio_bytes) > 0) else b""
    audio_codec_norm = (audio_codec or "").lower() if audio_raw else ""
    audio_codec_id = AUDIO_CODEC_NAME_TO_ID.get(audio_codec_norm, AUDIO_CODEC_NONE) if audio_raw else AUDIO_CODEC_NONE

    raw_streams: List[bytes] = [
        bg_payload,                                     # 0: STREAM_BG_FRAME
        q32_transposed,                                 # 1: STREAM_Q32_MODES
        _cat_bytes(q16_list),                           # 2: STREAM_Q16_MODES
        _cat_bytes(y8_list),                            # 3: STREAM_Y8_MODES
        _cat_bytes(gmv_bytes_list),                     # 4: STREAM_GLOBAL_MV
        _cat_bytes(local_mv_list),                      # 5: STREAM_LOCAL_MVS
        _cat_bytes(y_means_list),                       # 6: STREAM_Y_MEANS
        _cat_bytes(y_gains1_list),                      # 7: STREAM_Y_GAINS1
        _cat_bytes(y_id1_lo_list),                      # 8: STREAM_Y_ID1_LO
        _cat_bytes(y_id1_hi_list),                      # 9: STREAM_Y_ID1_HI
        _cat_bytes(y_scene_id_list),                    # 10: STREAM_Y_SCENE_ID
        _cat_bytes(y_gains2_list),                      # 11: STREAM_Y_GAINS2
        _cat_bytes(y_id2_lo_list),                      # 12: STREAM_Y_ID2_LO
        _cat_bytes(y_id2_hi_list),                      # 13: STREAM_Y_ID2_HI
        y_dct_raw,                                      # 14: STREAM_Y_DCT_COEFFS
        c_modes_transposed,                             # 15: STREAM_C_MODES
        _cat_bytes(c_means_list),                       # 16: STREAM_C_MEANS
        _cat_bytes(c_gains1_list),                      # 17: STREAM_C_GAINS1
        _cat_bytes(c_id1_lo_list),                      # 18: STREAM_C_ID1_LO
        _cat_bytes(c_id1_hi_list),                      # 19: STREAM_C_ID1_HI
        c_dct_raw,                                      # 20: STREAM_C_DCT_COEFFS
        scene_atoms_i8.tobytes() if actual_scene_k > 0 else b"",  # 21: STREAM_SCENE_DICT
        audio_raw,                                      # 22: STREAM_AUDIO (raw!)
    ]
    assert len(raw_streams) == NUM_STREAMS_V4

    flags = 0
    if bg_memory_used:
        flags |= FLAG_V4_BG_MEMORY
    if enable_bframes:
        flags |= FLAG_V4_BFRAMES
    if enable_hybrid_dct:
        flags |= FLAG_V4_HYBRID_DCT
    if actual_scene_k > 0:
        flags |= FLAG_V4_SCENE_DICT
    if prof.deblock_enabled:
        flags |= FLAG_V4_DEBLOCK
    if audio_raw:
        flags |= FLAG_V4_HAS_AUDIO

    fps_den = 10000
    fps_num = max(1, int(round(fps * fps_den)))
    header_bytes = HEADER_STRUCT.pack(
        LMVQ4_MAGIC,
        LMVQ4_VERSION,
        prof.profile_id,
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
        NUM_STREAMS_V4,
        actual_scene_k,
    )

    body_chunks: List[bytes] = [header_bytes]
    stream_disk_sizes: List[int] = []
    for sid, raw_b in enumerate(raw_streams):
        if sid == STREAM_AUDIO:
            comp_b = raw_b  # Already compressed audio (Opus/AAC)
        else:
            comp_b = compress_stream(raw_b)
        shdr = STREAM_HDR_STRUCT.pack(sid, len(raw_b), len(comp_b))
        body_chunks.append(shdr)
        if comp_b:
            body_chunks.append(comp_b)
        stream_disk_sizes.append(STREAM_HDR_STRUCT.size + len(comp_b))

    body = b"".join(body_chunks)
    total_size = len(body) + FOOTER_STRUCT.size
    b2 = hashlib.blake2b(body, digest_size=32).digest()
    crc = zlib.crc32(body) & 0xFFFFFFFF
    footer = FOOTER_STRUCT.pack(total_size, b2, crc)
    full_blob = body + footer

    out_path = Path(out_lmvq4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_blob)

    encode_sec = max(1e-9, time.perf_counter() - t_total0)
    raw_bytes = n_frames * orig_h * orig_w * 3
    lmvq_bytes = len(full_blob)
    audio_stream_bytes = stream_disk_sizes[STREAM_AUDIO] if audio_raw else 0
    video_bytes = lmvq_bytes - audio_stream_bytes

    bg_frame_bytes = stream_disk_sizes[STREAM_BG_FRAME] if bg_memory_used else 0
    scene_dict_bytes = stream_disk_sizes[STREAM_SCENE_DICT] if actual_scene_k > 0 else 0

    stream_breakdown_bytes = {
        "bg_frame": stream_disk_sizes[STREAM_BG_FRAME],
        "modes": (
            stream_disk_sizes[STREAM_Q32_MODES]
            + stream_disk_sizes[STREAM_Q16_MODES]
            + stream_disk_sizes[STREAM_Y8_MODES]
        ),
        "mvs": stream_disk_sizes[STREAM_GLOBAL_MV] + stream_disk_sizes[STREAM_LOCAL_MVS],
        "means": stream_disk_sizes[STREAM_Y_MEANS],
        "gains": stream_disk_sizes[STREAM_Y_GAINS1] + stream_disk_sizes[STREAM_Y_GAINS2],
        "tokens_y1": stream_disk_sizes[STREAM_Y_ID1_LO] + stream_disk_sizes[STREAM_Y_ID1_HI],
        "tokens_scene": stream_disk_sizes[STREAM_Y_SCENE_ID],
        "tokens_y2": stream_disk_sizes[STREAM_Y_ID2_LO] + stream_disk_sizes[STREAM_Y_ID2_HI],
        "hybrid_dct_y": stream_disk_sizes[STREAM_Y_DCT_COEFFS],
        "chroma": (
            stream_disk_sizes[STREAM_C_MODES]
            + stream_disk_sizes[STREAM_C_MEANS]
            + stream_disk_sizes[STREAM_C_GAINS1]
            + stream_disk_sizes[STREAM_C_ID1_LO]
            + stream_disk_sizes[STREAM_C_ID1_HI]
            + stream_disk_sizes[STREAM_C_DCT_COEFFS]
        ),
        "scene_dict": stream_disk_sizes[STREAM_SCENE_DICT],
        "audio": stream_disk_sizes[STREAM_AUDIO],
        "header_footer": HEADER_STRUCT.size + FOOTER_STRUCT.size,
    }
    assert sum(stream_breakdown_bytes.values()) == lmvq_bytes

    total_tiles = float(max(1, n_frames * ny8 * nx8))
    diag: Dict[str, Any] = {
        "out_lmvq": str(out_path),
        "profile": profile,
        "width": orig_w,
        "height": orig_h,
        "fps": fps,
        "frame_count": n_frames,
        "raw_bytes": raw_bytes,
        "lmvq_bytes": lmvq_bytes,
        "video_bytes": video_bytes,
        "audio_bytes": len(audio_raw),
        "audio_codec": AUDIO_CODEC_ID_TO_NAME.get(audio_codec_id),
        "compression_ratio_vs_raw": raw_bytes / max(1, video_bytes),
        "bpp": (video_bytes * 8.0) / float(max(1, n_frames * orig_h * orig_w)),
        "bitrate_kbps": (video_bytes * 8.0) / max(1e-6, n_frames / fps) / 1000.0,
        "encode_sec": encode_sec,
        "encode_fps": n_frames / encode_sec,
        "scene_dict_train_sec": scene_dict_train_sec,
        "scene_dict_bytes": scene_dict_bytes,
        "bg_memory_used": bg_memory_used,
        "bg_frame_bytes": bg_frame_bytes,
        "quadtree_pct": {
            "q32": 100.0 * cnt_q32_tiles / total_tiles,
            "q16": 100.0 * cnt_q16_tiles / total_tiles,
            "leaf_8x8": 100.0 * cnt_leaf_tiles / total_tiles,
        },
        "predictor_pct": {
            "hold_prev": 100.0 * cnt_pred_hold_prev / total_tiles,
            "bg_copy": 100.0 * cnt_pred_bg_copy / total_tiles,
            "bi_avg_or_gmc": 100.0 * cnt_pred_bi_or_gmc / total_tiles,
            "shift": 100.0 * cnt_pred_shift / total_tiles,
            "intra": 100.0 * cnt_pred_intra / total_tiles,
        },
        "residual_pct": {
            "none": 100.0 * cnt_res_none / total_tiles,
            "scene_dict": 100.0 * cnt_res_scene / total_tiles,
            "univ_dict": 100.0 * cnt_res_univ / total_tiles,
            "hybrid_dct": 100.0 * cnt_res_dct / total_tiles,
        },
        "stream_breakdown_bytes": stream_breakdown_bytes,
        "scene_atoms_rec": scene_atoms_rec,
    }
    return diag


# ---------------------------------------------------------------------------
# Public API 2: `decode_lmvq_v4` (100% Bit-Exact + Integrity Verified)
# ---------------------------------------------------------------------------

def _read_and_verify_container_v4(in_lmvq4: Union[str, Path]) -> Tuple[Dict[str, Any], List[Tuple[int, int, bytes]]]:
    blob = Path(in_lmvq4).read_bytes()
    min_sz = HEADER_STRUCT.size + FOOTER_STRUCT.size
    if len(blob) < min_sz:
        raise ValueError(f"Truncated .lmvq4 file ({len(blob)} bytes)")

    body = blob[: -FOOTER_STRUCT.size]
    footer = blob[-FOOTER_STRUCT.size :]
    total_size, exp_b2, exp_crc = FOOTER_STRUCT.unpack(footer)

    if total_size != len(blob):
        raise ValueError(f"Container size mismatch: header says {total_size}, actual {len(blob)}")
    act_crc = zlib.crc32(body) & 0xFFFFFFFF
    if act_crc != exp_crc:
        raise ValueError(f"CRC32 mismatch: expected 0x{exp_crc:08x}, got 0x{act_crc:08x}")
    act_b2 = hashlib.blake2b(body, digest_size=32).digest()
    if act_b2 != exp_b2:
        raise ValueError("BLAKE2b-256 integrity verification failed!")

    (
        magic,
        version,
        profile_id,
        flags,
        orig_w,
        orig_h,
        fps_num,
        fps_den,
        n_frames,
        keyint,
        block_size,
        audio_codec_id,
        cb_hash,
        stream_count,
        scene_dict_size,
    ) = HEADER_STRUCT.unpack_from(body, 0)

    if magic != LMVQ4_MAGIC or version != LMVQ4_VERSION:
        raise ValueError(f"Not a valid .lmvq4 v4 container (magic={magic!r}, version={version})")
    if profile_id not in PROFILE_V4_BY_ID:
        raise ValueError(f"Unknown profile_id={profile_id}")
    if stream_count != NUM_STREAMS_V4:
        raise ValueError(f"Expected {NUM_STREAMS_V4} streams, got {stream_count}")

    pad_h, pad_w, _, _ = pad_dimensions_32(orig_h, orig_w)

    prof = PROFILE_V4_BY_ID[profile_id]
    off = HEADER_STRUCT.size
    streams: List[Tuple[int, int, bytes]] = []
    for expected_sid in range(NUM_STREAMS_V4):
        sid, raw_len, comp_len = STREAM_HDR_STRUCT.unpack_from(body, off)
        off += STREAM_HDR_STRUCT.size
        if sid != expected_sid:
            raise ValueError(f"Unexpected stream id {sid}, expected {expected_sid}")
        comp_b = body[off : off + comp_len]
        off += comp_len
        streams.append((raw_len, comp_len, comp_b))

    header = {
        "magic": magic.decode("ascii"),
        "version": version,
        "profile_id": profile_id,
        "profile": prof.name,
        "flags": flags,
        "bg_memory_used": bool(flags & FLAG_V4_BG_MEMORY),
        "enable_bframes": bool(flags & FLAG_V4_BFRAMES),
        "enable_hybrid_dct": bool(flags & FLAG_V4_HYBRID_DCT),
        "enable_scene_dict": bool(flags & FLAG_V4_SCENE_DICT),
        "deblock_enabled": bool(flags & FLAG_V4_DEBLOCK),
        "has_audio": bool(flags & FLAG_V4_HAS_AUDIO),
        "block_size": block_size,
        "width": orig_w,
        "height": orig_h,
        "pad_w": pad_w,
        "pad_h": pad_h,
        "frame_count": n_frames,
        "fps": fps_num / float(max(1, fps_den)),
        "keyint": keyint,
        "scene_dict_size": scene_dict_size,
        "audio_codec_id": audio_codec_id,
        "audio_codec": AUDIO_CODEC_ID_TO_NAME.get(audio_codec_id),
        "codebook_hash": cb_hash,
        "codebook_hash_hex": cb_hash.hex(),
        "blake2b_256_hex": exp_b2.hex(),
        "crc32_hex": f"{exp_crc:08x}",
        "total_size": total_size,
    }
    return header, streams


def decode_lmvq_v4(
    in_lmvq4: Union[str, Path],
    codebook_path: Union[str, Path],
    return_overlay_maps: bool = False,
) -> Dict[str, Any]:
    """
    Verify CRC32 + BLAKE2b-256 + codebook_hash and decode `.lmvq4` bit-identically
    to encoder (`max_abs_diff == 0`), returning frames in display order `0..N-1`.
    """
    t_total0 = time.perf_counter()

    # 1. Verify container integrity & header
    t0 = time.perf_counter()
    header, comp_streams = _read_and_verify_container_v4(in_lmvq4)
    codebook = UniversalCodebook(str(codebook_path))
    if codebook.codebook_hash != header["codebook_hash"]:
        raise ValueError(
            f"Codebook hash mismatch! File expects {header['codebook_hash_hex']}, "
            f"loaded codebook has {codebook.codebook_hash.hex()}"
        )
    verify_and_read_sec = max(1e-9, time.perf_counter() - t0)

    # 2. Decompress all streams
    t1 = time.perf_counter()
    raw_streams: List[bytes] = []
    for sid, (raw_len, _comp_len, comp_b) in enumerate(comp_streams):
        if sid == STREAM_AUDIO:
            raw_streams.append(comp_b)
        else:
            raw_streams.append(decompress_stream(comp_b, raw_len))
    entropy_decompress_sec = max(1e-9, time.perf_counter() - t1)

    # 3. Reconstruct frames in coding order, store into display-order arrays
    t2 = time.perf_counter()
    prof = PROFILE_V4_BY_ID[header["profile_id"]]
    orig_w, orig_h = header["width"], header["height"]
    pad_w, pad_h = header["pad_w"], header["pad_h"]
    n_frames = header["frame_count"]
    ny32, nx32 = pad_h // 32, pad_w // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    ncy, ncx = ny8 // 2, nx8 // 2
    n_q32 = ny32 * nx32
    n_ctiles = ncy * ncx

    _, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    _, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    _, full_lut_c = build_gain_lut(prof.gain_step_c)

    # Persistent BG Memory
    bg_y_u8: Optional[np.ndarray] = None
    bg_cr_u8: Optional[np.ndarray] = None
    bg_cb_u8: Optional[np.ndarray] = None
    bg_frame_bgr: Optional[np.ndarray] = None
    if header["bg_memory_used"] and raw_streams[STREAM_BG_FRAME]:
        bg_y_u8, bg_cr_u8, bg_cb_u8 = decode_bg_frame_payload(
            raw_streams[STREAM_BG_FRAME], ny8, nx8, prof
        )
        bg_frame_bgr = ycrcb_420_to_bgr(bg_y_u8, bg_cr_u8, bg_cb_u8, orig_h, orig_w)

    # Scene Dictionary
    scene_atoms_rec: Optional[np.ndarray] = None
    k_scene = header["scene_dict_size"]
    if k_scene > 0 and raw_streams[STREAM_SCENE_DICT]:
        scene_i8 = np.frombuffer(raw_streams[STREAM_SCENE_DICT], dtype=np.int8).reshape(k_scene, 64)
        scene_atoms_rec = dequantize_scene_dict(scene_i8)

    # Parse transposed & flat arrays
    q32_frames = np.ascontiguousarray(
        np.frombuffer(raw_streams[STREAM_Q32_MODES], dtype=np.uint8).reshape(n_q32, n_frames).T
    )
    all_q16 = np.frombuffer(raw_streams[STREAM_Q16_MODES], dtype=np.uint8)
    all_y8 = np.frombuffer(raw_streams[STREAM_Y8_MODES], dtype=np.uint8)
    all_gmv = np.frombuffer(raw_streams[STREAM_GLOBAL_MV], dtype=np.int8)
    all_local_mvs = np.frombuffer(raw_streams[STREAM_LOCAL_MVS], dtype=np.uint8)
    all_y_means = np.frombuffer(raw_streams[STREAM_Y_MEANS], dtype=np.uint8)
    all_y_gains1 = np.frombuffer(raw_streams[STREAM_Y_GAINS1], dtype=np.int8)
    all_y_id1 = (
        np.frombuffer(raw_streams[STREAM_Y_ID1_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[STREAM_Y_ID1_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )
    all_y_scene_id = np.frombuffer(raw_streams[STREAM_Y_SCENE_ID], dtype=np.uint8)
    all_y_gains2 = np.frombuffer(raw_streams[STREAM_Y_GAINS2], dtype=np.int8)
    all_y_id2 = (
        np.frombuffer(raw_streams[STREAM_Y_ID2_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[STREAM_Y_ID2_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )

    k_dct = prof.k_dct
    if raw_streams[STREAM_Y_DCT_COEFFS]:
        n_y_dct_tot = len(raw_streams[STREAM_Y_DCT_COEFFS]) // k_dct
        all_y_dct = np.ascontiguousarray(
            np.frombuffer(raw_streams[STREAM_Y_DCT_COEFFS], dtype=np.int8).reshape(k_dct, n_y_dct_tot).T
        )
    else:
        all_y_dct = np.empty((0, k_dct), dtype=np.int8)

    c_modes_raw = np.frombuffer(raw_streams[STREAM_C_MODES], dtype=np.uint8)
    half_c = n_ctiles * n_frames
    c_modes_cr = np.ascontiguousarray(c_modes_raw[:half_c].reshape(n_ctiles, n_frames).T)
    c_modes_cb = np.ascontiguousarray(c_modes_raw[half_c : 2 * half_c].reshape(n_ctiles, n_frames).T)

    all_c_means = np.frombuffer(raw_streams[STREAM_C_MEANS], dtype=np.uint8)
    all_c_gains1 = np.frombuffer(raw_streams[STREAM_C_GAINS1], dtype=np.int8)
    all_c_id1 = (
        np.frombuffer(raw_streams[STREAM_C_ID1_LO], dtype=np.uint8).astype(np.uint16)
        | (np.frombuffer(raw_streams[STREAM_C_ID1_HI], dtype=np.uint8).astype(np.uint16) << 8)
    )
    if raw_streams[STREAM_C_DCT_COEFFS]:
        n_c_dct_tot = len(raw_streams[STREAM_C_DCT_COEFFS]) // K_CDCT
        all_c_dct = np.ascontiguousarray(
            np.frombuffer(raw_streams[STREAM_C_DCT_COEFFS], dtype=np.int8).reshape(K_CDCT, n_c_dct_tot).T
        )
    else:
        all_c_dct = np.empty((0, K_CDCT), dtype=np.int8)

    schedule = build_coding_schedule(n_frames, header["keyint"], header["enable_bframes"])
    frames_bgr: List[Optional[np.ndarray]] = [None] * n_frames
    overlay_maps: Optional[List[Optional[Dict[str, Any]]]] = ([None] * n_frames) if return_overlay_maps else None

    rec_y_cache: Dict[int, np.ndarray] = {}
    rec_cr_cache: Dict[int, np.ndarray] = {}
    rec_cb_cache: Dict[int, np.ndarray] = {}

    p_q16 = p_y8 = p_gmv = p_lmv = p_ym = p_yg1 = p_yu1 = p_ysc = p_yg2 = p_yu2 = p_ydct = 0
    p_cm = p_cg1 = p_cdct = 0

    deblock_en = header["deblock_enabled"]
    b_en = header["enable_bframes"]

    for step_i, (fidx, ftype, ref0, ref1) in enumerate(schedule):
        q32_1d = q32_frames[step_i]
        q32_2d = q32_1d.reshape(ny32, nx32)

        n_q16_em = int(np.sum(q32_2d == QT_SPLIT)) * 4
        f_q16 = all_q16[p_q16 : p_q16 + n_q16_em]
        p_q16 += n_q16_em

        n_y8_em = int(np.sum(f_q16 == QT_SPLIT)) * 4 if n_q16_em > 0 else 0
        f_y8 = all_y8[p_y8 : p_y8 + n_y8_em]
        p_y8 += n_y8_em

        if ftype == FTYPE_P:
            gmv_fwd = (int(all_gmv[p_gmv]), int(all_gmv[p_gmv + 1]))
            gmv_bwd = (0, 0)
            p_gmv += 2
        elif ftype == FTYPE_B:
            gmv_fwd = (int(all_gmv[p_gmv]), int(all_gmv[p_gmv + 1]))
            gmv_bwd = (int(all_gmv[p_gmv + 2]), int(all_gmv[p_gmv + 3]))
            p_gmv += 4
        else:
            gmv_fwd = (0, 0)
            gmv_bwd = (0, 0)

        n_q32_s = int(np.sum((q32_1d == QT_SHIFT_FWD) | (q32_1d == QT_SHIFT_BWD) | (q32_1d == QT_SHIFT_BI)))
        n_q16_s = int(np.sum((f_q16 == QT_SHIFT_FWD) | (f_q16 == QT_SHIFT_BWD) | (f_q16 == QT_SHIFT_BI)))
        n_y8_s = int(np.sum(
            (f_y8 == Y8_SHIFT_FWD) | (f_y8 == Y8_SHIFT_BWD) | (f_y8 == Y8_SHIFT_BI)
            | (f_y8 == Y8_SHIFT_FWD_RES_S) | (f_y8 == Y8_SHIFT_FWD_RES_U)
            | (f_y8 == Y8_SHIFT_FWD_RES_DCT) | (f_y8 == Y8_SHIFT_BI_RES_DCT) | (f_y8 == Y8_SHIFT_BWD_RES_DCT)
        ))
        n_mv = n_q32_s + n_q16_s + n_y8_s
        if n_mv > 0:
            rel_dx = delta_decode_u8(all_local_mvs[p_lmv : p_lmv + n_mv]).astype(np.int8).astype(np.int32)
            rel_dy = delta_decode_u8(all_local_mvs[p_lmv + n_mv : p_lmv + 2 * n_mv]).astype(np.int8).astype(np.int32)
            p_lmv += 2 * n_mv
            f_mv_dx = (rel_dx + gmv_fwd[0]).astype(np.int8)
            f_mv_dy = (rel_dy + gmv_fwd[1]).astype(np.int8)
        else:
            f_mv_dx = np.empty(0, dtype=np.int8)
            f_mv_dy = np.empty(0, dtype=np.int8)

        n_ym = int(np.sum(
            (f_y8 == Y8_INTRA_FLAT) | (f_y8 == Y8_INTRA_SCENE)
            | (f_y8 == Y8_INTRA_UNIV_S1) | (f_y8 == Y8_INTRA_DCT)
        ))
        f_means_y = delta_decode_u8(all_y_means[p_ym : p_ym + n_ym]) if n_ym > 0 else np.empty(0, dtype=np.uint8)
        p_ym += n_ym

        n_yg1 = int(np.sum((f_y8 == Y8_INTRA_SCENE) | (f_y8 == Y8_INTRA_UNIV_S1)))
        f_gains1 = all_y_gains1[p_yg1 : p_yg1 + n_yg1]
        p_yg1 += n_yg1

        n_yu1 = int(np.sum(f_y8 == Y8_INTRA_UNIV_S1))
        f_ids1 = all_y_id1[p_yu1 : p_yu1 + n_yu1]
        p_yu1 += n_yu1

        n_ysc = int(np.sum(
            (f_y8 == Y8_GLOBAL_RES_S) | (f_y8 == Y8_SHIFT_FWD_RES_S) | (f_y8 == Y8_INTRA_SCENE)
        ))
        f_scene_ids = all_y_scene_id[p_ysc : p_ysc + n_ysc]
        p_ysc += n_ysc

        n_yg2 = int(np.sum(
            (f_y8 == Y8_GLOBAL_RES_S) | (f_y8 == Y8_GLOBAL_RES_U)
            | (f_y8 == Y8_SHIFT_FWD_RES_S) | (f_y8 == Y8_SHIFT_FWD_RES_U)
        ))
        f_gains2 = all_y_gains2[p_yg2 : p_yg2 + n_yg2]
        p_yg2 += n_yg2

        n_yu2 = int(np.sum((f_y8 == Y8_GLOBAL_RES_U) | (f_y8 == Y8_SHIFT_FWD_RES_U)))
        f_ids2 = all_y_id2[p_yu2 : p_yu2 + n_yu2]
        p_yu2 += n_yu2

        n_ydct = int(np.sum(
            (f_y8 == Y8_GLOBAL_RES_DCT) | (f_y8 == Y8_SHIFT_FWD_RES_DCT)
            | (f_y8 == Y8_SHIFT_BI_RES_DCT) | (f_y8 == Y8_SHIFT_BWD_RES_DCT)
            | (f_y8 == Y8_BG_RES_DCT) | (f_y8 == Y8_INTRA_DCT)
        ))
        f_dct_y = all_y_dct[p_ydct : p_ydct + n_ydct]
        p_ydct += n_ydct

        prev_y_u8 = rec_y_cache[ref0] if ref0 >= 0 else None
        next_y_u8 = rec_y_cache[ref1] if ref1 >= 0 else None

        rec_y_u8, eff_dir_2d, eff_dx_2d, eff_dy_2d, q16_2d, y8_2d = reconstruct_y_plane_v4(
            ny32=ny32,
            nx32=nx32,
            frame_type=ftype,
            gmv_fwd_hp=gmv_fwd,
            gmv_bwd_hp=gmv_bwd,
            q32_modes_1d=q32_1d,
            q16_modes_emitted=f_q16,
            y8_modes_emitted=f_y8,
            local_mv_dx_hp=f_mv_dx,
            local_mv_dy_hp=f_mv_dy,
            means_q=f_means_y,
            gains1_q=f_gains1,
            ids1=f_ids1,
            scene_ids=f_scene_ids,
            gains2_q=f_gains2,
            ids2=f_ids2,
            dct_q=f_dct_y,
            prev_y_u8=prev_y_u8,
            prev_y_hp=None,
            next_y_u8=next_y_u8,
            next_y_hp=None,
            bg_y_u8=bg_y_u8,
            codebook=codebook,
            scene_atoms_rec=scene_atoms_rec,
            profile=prof,
            full_lut_y1=full_lut_y1,
            full_lut_y2=full_lut_y2,
            deblock_enabled=deblock_en,
        )

        if overlay_maps is not None:
            overlay_maps[fidx] = {
                "frame_type": ftype,
                "q32_modes": q32_2d.copy(),
                "q16_modes": q16_2d.copy(),
                "y8_modes": y8_2d.copy(),
                "gmv_fwd_hp": gmv_fwd,
                "gmv_bwd_hp": gmv_bwd,
            }

        cgmv_fwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_fwd[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_fwd[1]))),
        )
        cgmv_bwd = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_bwd[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_bwd[1]))),
        )
        c_dir_2d, cdx_2d, cdy_2d = derive_chroma_mvs_v4(eff_dir_2d, eff_dx_2d, eff_dy_2d)
        c_dir_1d, cdx_1d, cdy_1d = c_dir_2d.ravel(), cdx_2d.ravel(), cdy_2d.ravel()

        def _dec_chroma_one(c_modes: np.ndarray, prev_c: Optional[np.ndarray], next_c: Optional[np.ndarray], bg_c: Optional[np.ndarray]) -> np.ndarray:
            nonlocal p_cm, p_cg1, p_cdct
            nm = int(np.sum((c_modes == CMODE4_FLAT) | (c_modes == CMODE4_DICT_S1) | (c_modes == CMODE4_DCT_INTRA)))
            cm = delta_decode_u8(all_c_means[p_cm : p_cm + nm]) if nm > 0 else np.empty(0, dtype=np.uint8)
            p_cm += nm
            ns1 = int(np.sum(c_modes == CMODE4_DICT_S1))
            cg1 = all_c_gains1[p_cg1 : p_cg1 + ns1]
            ci1 = all_c_id1[p_cg1 : p_cg1 + ns1]
            p_cg1 += ns1
            ndct = int(np.sum((c_modes == CMODE4_DCT_INTRA) | (c_modes == CMODE4_GLOBAL_DCT) | (c_modes == CMODE4_SHIFT_DCT)))
            cdct = all_c_dct[p_cdct : p_cdct + ndct]
            p_cdct += ndct
            return reconstruct_chroma_plane_v4(
                ncy, ncx, ftype, c_modes, cgmv_fwd, cgmv_bwd, c_dir_1d, cdx_1d, cdy_1d,
                cm, cg1, ci1, cdct, prev_c, next_c, bg_c, codebook, prof, full_lut_c, deblock_en,
            )

        rec_cr_u8 = _dec_chroma_one(
            c_modes_cr[step_i],
            rec_cr_cache[ref0] if ref0 >= 0 else None,
            rec_cr_cache[ref1] if ref1 >= 0 else None,
            bg_cr_u8,
        )
        rec_cb_u8 = _dec_chroma_one(
            c_modes_cb[step_i],
            rec_cb_cache[ref0] if ref0 >= 0 else None,
            rec_cb_cache[ref1] if ref1 >= 0 else None,
            bg_cb_u8,
        )

        frames_bgr[fidx] = ycrcb_420_to_bgr(rec_y_u8, rec_cr_u8, rec_cb_u8, orig_h, orig_w)

        if ftype != FTYPE_B:
            rec_y_cache[fidx] = rec_y_u8
            rec_cr_cache[fidx] = rec_cr_u8
            rec_cb_cache[fidx] = rec_cb_u8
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
        elif not b_en and ref0 >= 0:
            rec_y_cache.pop(ref0, None)
            rec_cr_cache.pop(ref0, None)
            rec_cb_cache.pop(ref0, None)

    frame_reconstruct_sec = max(1e-9, time.perf_counter() - t2)
    decode_sec = max(1e-9, time.perf_counter() - t_total0)

    audio_raw = raw_streams[STREAM_AUDIO] if raw_streams[STREAM_AUDIO] else None
    return {
        "frames_bgr": [f for f in frames_bgr if f is not None],
        "audio_bytes": audio_raw,
        "audio_codec": header["audio_codec"],
        "header": header,
        "verified": True,
        "decode_sec": decode_sec,
        "decode_fps": n_frames / decode_sec,
        "decode_timing_breakdown": {
            "verify_and_read_sec": verify_and_read_sec,
            "entropy_decompress_sec": entropy_decompress_sec,
            "frame_reconstruct_sec": frame_reconstruct_sec,
        },
        "overlay_maps": ([m for m in overlay_maps if m is not None] if overlay_maps is not None else None),
        "scene_atoms_rec": scene_atoms_rec,
        "bg_frame_bgr": bg_frame_bgr,
    }


# ---------------------------------------------------------------------------
# Public API 3: `render_v4_overlay` (Quadtree 32/16/8 + v4 Mode Colors)
# ---------------------------------------------------------------------------

def render_v4_overlay(
    frame_bgr: np.ndarray,
    overlay_map: Dict[str, Any],
    alpha: float = 0.38,
    grid_alpha: float = 0.55,
    show_legend: bool = True,
) -> np.ndarray:
    """
    Draw real Quadtree 32/16/8 boundaries + v4.0 mode colors onto `frame_bgr`:
      - Green        = HOLD / Duration
      - Aqua / Teal  = BG_COPY (Persistent Background Memory)
      - Blue/SkyBlue = B-Frame Bi-Pred / GMC / SHIFT
      - Magenta      = Adaptive Scene Mini-Dictionary
      - Yellow       = Sparse Hybrid DCT Residual / Intra
      - Orange       = Universal Dictionary
    """
    h, w = frame_bgr.shape[:2]
    q32_2d: np.ndarray = overlay_map["q32_modes"]
    q16_2d: np.ndarray = overlay_map["q16_modes"]
    y8_2d: np.ndarray = overlay_map["y8_modes"]
    ftype = int(overlay_map.get("frame_type", FTYPE_P))
    ft_lbl = {FTYPE_I: "I", FTYPE_P: "P", FTYPE_B: "B"}.get(ftype, "?")

    ny32, nx32 = q32_2d.shape
    ny8, nx8 = y8_2d.shape
    q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
    q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)

    # Categories: 0=HOLD, 1=BG_COPY, 2=BI/GMC/SHIFT, 3=SCENE, 4=HYBRID_DCT, 5=UNIV
    cat_8 = np.zeros((ny8, nx8), dtype=np.uint8)
    is_hold = (q32_at_8 == QT_HOLD_PREV) | (q16_at_8 == QT_HOLD_PREV) | (y8_2d == Y8_HOLD_PREV)
    is_bg = (q32_at_8 == QT_BG_COPY) | (q16_at_8 == QT_BG_COPY) | (y8_2d == Y8_BG_COPY)
    is_mc = (
        (q32_at_8 == QT_GLOBAL) | (q32_at_8 == QT_HOLD_NEXT) | (q32_at_8 == QT_BI_AVG)
        | (q32_at_8 == QT_SHIFT_FWD) | (q32_at_8 == QT_SHIFT_BWD) | (q32_at_8 == QT_SHIFT_BI)
        | (q16_at_8 == QT_GLOBAL) | (q16_at_8 == QT_HOLD_NEXT) | (q16_at_8 == QT_BI_AVG)
        | (q16_at_8 == QT_SHIFT_FWD) | (q16_at_8 == QT_SHIFT_BWD) | (q16_at_8 == QT_SHIFT_BI)
        | (y8_2d == Y8_GLOBAL) | (y8_2d == Y8_HOLD_NEXT) | (y8_2d == Y8_BI_AVG)
        | (y8_2d == Y8_SHIFT_FWD) | (y8_2d == Y8_SHIFT_BWD) | (y8_2d == Y8_SHIFT_BI)
    )
    is_scene = (y8_2d == Y8_INTRA_SCENE) | (y8_2d == Y8_GLOBAL_RES_S) | (y8_2d == Y8_SHIFT_FWD_RES_S)
    is_dct = (
        (y8_2d == Y8_GLOBAL_RES_DCT) | (y8_2d == Y8_SHIFT_FWD_RES_DCT)
        | (y8_2d == Y8_SHIFT_BI_RES_DCT) | (y8_2d == Y8_SHIFT_BWD_RES_DCT)
        | (y8_2d == Y8_BG_RES_DCT) | (y8_2d == Y8_INTRA_DCT)
    )
    is_univ = (
        (y8_2d == Y8_INTRA_FLAT) | (y8_2d == Y8_INTRA_UNIV_S1)
        | (y8_2d == Y8_GLOBAL_RES_U) | (y8_2d == Y8_SHIFT_FWD_RES_U)
    )

    cat_8[is_hold] = 0
    cat_8[is_bg] = 1
    cat_8[is_mc] = 2
    cat_8[is_scene] = 3
    cat_8[is_dct] = 4
    cat_8[is_univ] = 5

    # BGR palette
    palette = np.array(
        [
            [60, 210, 75],   # 0: HOLD         -> Green
            [210, 225, 45],  # 1: BG_COPY      -> Aqua / Teal
            [235, 145, 35],  # 2: BI/GMC/SHIFT -> Blue
            [220, 60, 205],  # 3: SCENE        -> Magenta
            [40, 230, 250],  # 4: HYBRID_DCT   -> Yellow
            [25, 125, 250],  # 5: UNIV         -> Orange
        ],
        dtype=np.uint8,
    )
    overlay_padded = np.repeat(np.repeat(palette[cat_8], BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)
    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, overlay_padded[:h, :w, :], alpha, 0.0)

    grid_layer = blended.copy()
    c32, c16, c8 = (240, 245, 250), (205, 225, 235), (170, 195, 210)
    for sy in range(ny32):
        y0 = sy * 32
        if y0 >= h:
            break
        y1 = min(h - 1, y0 + 32)
        for sx in range(nx32):
            x0 = sx * 32
            if x0 >= w:
                break
            x1 = min(w - 1, x0 + 32)
            cv2.rectangle(grid_layer, (x0, y0), (x1, y1), c32, 1)
            if q32_2d[sy, sx] == QT_SPLIT:
                xm, ym = x0 + 16, y0 + 16
                if xm < w:
                    cv2.line(grid_layer, (xm, y0), (xm, y1), c16, 1)
                if ym < h:
                    cv2.line(grid_layer, (x0, ym), (x1, ym), c16, 1)
                for dy16 in range(2):
                    by16 = sy * 2 + dy16
                    cy0 = by16 * 16
                    if cy0 >= h:
                        continue
                    cy1 = min(h - 1, cy0 + 16)
                    for dx16 in range(2):
                        bx16 = sx * 2 + dx16
                        cx0 = bx16 * 16
                        if cx0 >= w:
                            continue
                        cx1 = min(w - 1, cx0 + 16)
                        if q16_2d[by16, bx16] == QT_SPLIT:
                            cxm, cym = cx0 + 8, cy0 + 8
                            if cxm < w:
                                cv2.line(grid_layer, (cxm, cy0), (cxm, cy1), c8, 1)
                            if cym < h:
                                cv2.line(grid_layer, (cx0, cym), (cx1, cym), c8, 1)

    out = cv2.addWeighted(blended, 1.0 - grid_alpha, grid_layer, grid_alpha, 0.0)

    if show_legend and h >= 64 and w >= 220:
        tot = float(max(1, ny8 * nx8))
        p_h = 100.0 * float(np.sum(is_hold)) / tot
        p_bg = 100.0 * float(np.sum(is_bg)) / tot
        p_mc = 100.0 * float(np.sum(is_mc)) / tot
        p_dc = 100.0 * float(np.sum(is_dct)) / tot
        p_sc = 100.0 * float(np.sum(is_scene)) / tot
        p_u = 100.0 * float(np.sum(is_univ)) / tot

        p32 = 100.0 * int(np.sum(q32_2d != QT_SPLIT)) * 16 / tot
        p16 = 100.0 * int(np.sum((q16_2d != QT_SPLIT) & (q16_2d != 255))) * 4 / tot
        p8 = 100.0 * int(np.sum(y8_2d != 255)) / tot

        bar_h = 44 if w >= 520 else 58
        bar_w = min(w, 640)
        roi = out[:bar_h, :bar_w]
        out[:bar_h, :bar_w] = cv2.addWeighted(roi, 0.22, np.zeros_like(roi), 0.78, 0.0)
        line1 = f"[{ft_lbl}] H:{p_h:.0f}% BG:{p_bg:.0f}% Bi/Sh:{p_mc:.0f}% DCT:{p_dc:.0f}% Sc:{p_sc:.0f}% U:{p_u:.0f}%"
        line2 = f"QT 32:{p32:.0f}%  16:{p16:.0f}%  8:{p8:.0f}%"
        cv2.putText(out, line1, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(out, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 235, 255), 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Convenience Video Wrapper & CLI
# ---------------------------------------------------------------------------

def encode_video_v4(
    video_path: Union[str, Path],
    out_lmvq4: Union[str, Path],
    codebook_path: Union[str, Path],
    profile: str = "balanced",
    max_frames: Optional[int] = None,
    start_sec: float = 0.0,
    fps: Optional[float] = None,
    enable_bg_memory: bool = True,
    enable_bframes: bool = True,
    enable_hybrid_dct: bool = True,
    enable_scene_dict: bool = True,
    scene_dict_size: int = 256,
    include_audio: bool = True,
    return_diagnostics: bool = True,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 0.0 or math.isnan(src_fps):
        src_fps = 24.0
    use_fps = float(fps) if fps is not None else src_fps
    if start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_sec * src_fps)))
    frames: List[np.ndarray] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from: {video_path}")

    aud_b: Optional[bytes] = None
    aud_c: Optional[str] = None
    if include_audio:
        dur = len(frames) / use_fps
        aud_b, aud_c = extract_audio_from_video(str(video_path), start_sec=start_sec, duration_sec=dur)

    return encode_frames_v4(
        frames_bgr=frames,
        out_lmvq4=out_lmvq4,
        codebook_path=codebook_path,
        profile=profile,
        fps=use_fps,
        enable_bg_memory=enable_bg_memory,
        enable_bframes=enable_bframes,
        enable_hybrid_dct=enable_hybrid_dct,
        enable_scene_dict=enable_scene_dict,
        scene_dict_size=scene_dict_size,
        audio_bytes=aud_b,
        audio_codec=aud_c,
        return_diagnostics=return_diagnostics,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="lmvq_v4.py", description="LaMosca-VQ v4.0 Hybrid Video Codec")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("input_video")
    p_enc.add_argument("output_lmvq4")
    p_enc.add_argument("--codebook", default=str(_THIS_DIR / "universal_codebook.npz"))
    p_enc.add_argument("--profile", choices=list(PROFILES_V4.keys()), default="balanced")
    p_enc.add_argument("--max-frames", type=int, default=None)
    p_enc.add_argument("--start-sec", type=float, default=0.0)
    p_enc.add_argument("--no-bg-memory", action="store_true")
    p_enc.add_argument("--no-bframes", action="store_true")
    p_enc.add_argument("--no-hybrid-dct", action="store_true")
    p_enc.add_argument("--no-scene-dict", action="store_true")
    p_enc.add_argument("--no-audio", action="store_true")

    p_dec = sub.add_parser("decode")
    p_dec.add_argument("input_lmvq4")
    p_dec.add_argument("--codebook", default=str(_THIS_DIR / "universal_codebook.npz"))
    p_dec.add_argument("--out-mp4", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "encode":
        diag = encode_video_v4(
            args.input_video,
            args.output_lmvq4,
            args.codebook,
            profile=args.profile,
            max_frames=args.max_frames,
            start_sec=args.start_sec,
            enable_bg_memory=not args.no_bg_memory,
            enable_bframes=not args.no_bframes,
            enable_hybrid_dct=not args.no_hybrid_dct,
            enable_scene_dict=not args.no_scene_dict,
            include_audio=not args.no_audio,
        )
        print(
            f"[OK] Encoded {diag['frame_count']} frames ({diag['width']}x{diag['height']}) -> "
            f"{diag['lmvq_bytes']:,} B ({diag['compression_ratio_vs_raw']:.1f}x, {diag['bpp']:.3f} bpp) "
            f"| BG={diag['bg_memory_used']} ({diag['predictor_pct']['bg_copy']:.1f}%) "
            f"| Bi/GMC={diag['predictor_pct']['bi_avg_or_gmc']:.1f}% DCT={diag['residual_pct']['hybrid_dct']:.1f}% "
            f"| {diag['encode_fps']:.1f} fps"
        )
        return 0

    if args.cmd == "decode":
        res = decode_lmvq_v4(args.input_lmvq4, args.codebook)
        hdr = res["header"]
        print(
            f"[OK] Decoded {len(res['frames_bgr'])} frames ({hdr['width']}x{hdr['height']}, "
            f"profile={hdr['profile']}) in {res['decode_sec']:.2f}s ({res['decode_fps']:.1f} fps)"
        )
        if args.out_mp4:
            export_decoded_mp4(res["frames_bgr"], hdr["fps"], args.out_mp4, res["audio_bytes"], res["audio_codec"])
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
