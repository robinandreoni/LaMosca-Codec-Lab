#!/usr/bin/env python3
"""
LaMosca-VQ (LMVQ) v3.0 — Quadtree + Global Motion + Dual-Purpose Scene VQ + Integrated Audio
=============================================================================================
100% Proprietary Video Codec (Pure Python / NumPy / PyTorch) — ZERO FFmpeg for video compression
or decompression! (FFmpeg is used strictly for optional audio extraction/remuxing ONLY.)

4 Core Innovations over v2.0 (100% Bit-Exact Encoder == Decoder -> ZERO Drift):
  1. Frame-Level Global Motion Compensation (GMC, half-pixel `[-24, +24]`):
     - Fast sparse 16x16 textured-block motion search -> robust median -> 8-neighbor half-pel
       refinement minimizing trimmed-mean/median error.
     - Costs ONLY 2 bytes/frame (`STREAM_GLOBAL_MV`), eliminating handheld smartphone jitter &
       camera pans across entire backgrounds with 0 per-block MV bits!

  2. Multi-Scale Quadtree (`32x32 -> 16x16 -> 8x8`) with Bottom-Up Lagrangian RDO:
     - Frame padded to multiples of 32 (`pad_dimensions_32`), cropped cleanly to `(orig_w, orig_h)`.
     - Superblocks `32x32` (`Q32_HOLD`, `Q32_GLOBAL`, `Q32_SHIFT`, `Q32_SPLIT`) collapse 16 tiles
       into ~1-1.5 bits (or 1 single MV instead of 16!).
     - Blocks `16x16` (`Q16_HOLD`, `Q16_GLOBAL`, `Q16_SHIFT`, `Q16_SPLIT`) handle medium regions.
     - Leaf `8x8` tiles (12 modes: `HOLD`, `GLOBAL`, `GLOBAL_RES_U`, `GLOBAL_RES_S`, `SHIFT`,
       `SHIFT_RES_U`, `SHIFT_RES_S`, `DICT_FLAT`, `SCENE_DICT`, `SCENE_S2`, `DICT_S1`, `DICT_S2`).
     - All local MVs are coded relative to Global MV (`mv - gmv`) + spatial delta-coding.
     - `STREAM_Q32_MODES` is temporally transposed `(n_q32, n_frames)` for ultra-long LZMA runs.
     - 4:2:0 Chroma (`8x8` == `16x16` Y) inherits Global MV & local `16x16` Y MV for FREE!

  3. Dual-Purpose Adaptive Scene Mini-Dictionary (`K_scene = 256`, 1-byte index):
     - Trained on BOTH hard intra patches AND Global-Motion-Compensated residuals (`cur - gmc(prev)`).
     - Serves both intra `SCENE_DICT`/`SCENE_S2` AND inter residuals `GLOBAL_RES_S`/`SHIFT_RES_S`!

  4. Integrated Faithful Audio in `.lmvq3` Container (`STREAM_AUDIO`):
     - Optional AAC stream copy (if source is AAC <= 160 kbps) or Opus 96 kbps (audio ONLY!).
     - Stored raw inside `STREAM_AUDIO` (no wasted LZMA pass), verified by container CRC32 + BLAKE2b.
     - `export_decoded_mp4` packages reconstructed frames + intact audio for direct playback.

Container `.lmvq3`:
  - Magic `b"LMV3"`, `version=3`, 48B Header (`audio_codec_id` in byte 31, `scene_dict_size`),
    23 streams (22 LZMA2-compressed video streams + 1 raw audio stream),
    44B Footer (`total_size` + `BLAKE2b-256` + `CRC32`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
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
    _normalize_centroids_torch,
    build_halfpel_padded_planes,
    dequantize_scene_dict,
    fetch_halfpel_blocks,
    fetch_halfpel_blocks_direct,
    quantize_scene_dict,
    render_scene_codebook_grid,
)

# ---------------------------------------------------------------------------
# Constants & Format Definitions (.lmvq3 v3.0)
# ---------------------------------------------------------------------------

LMVQ3_MAGIC = b"LMV3"
LMVQ3_VERSION = 3
SUPERBLOCK_SIZE = 32

# Quadtree 32x32 modes (0..3)
Q32_HOLD = 0
Q32_GLOBAL = 1
Q32_SHIFT = 2
Q32_SPLIT = 3

# Quadtree 16x16 modes (0..3)
Q16_HOLD = 0
Q16_GLOBAL = 1
Q16_SHIFT = 2
Q16_SPLIT = 3

# Leaf 8x8 Y modes (0..11)
Y8_HOLD = 0
Y8_GLOBAL = 1
Y8_GLOBAL_RES_U = 2
Y8_GLOBAL_RES_S = 3
Y8_SHIFT = 4
Y8_SHIFT_RES_U = 5
Y8_SHIFT_RES_S = 6
Y8_DICT_FLAT = 7
Y8_SCENE_DICT = 8
Y8_SCENE_S2 = 9
Y8_DICT_S1 = 10
Y8_DICT_S2 = 11
NUM_Y8_MODES_V3 = 12

# Chroma 4:2:0 (8x8 == 16x16 Y) modes (0..5)
CMODE3_HOLD = 0
CMODE3_GLOBAL = 1
CMODE3_SHIFT = 2
CMODE3_DICT_FLAT = 3
CMODE3_DICT_S1 = 4
CMODE3_DICT_S2 = 5
NUM_C_MODES_V3 = 6

# Audio codec IDs stored in header byte 31 (`reserved` slot of HEADER_STRUCT)
AUDIO_CODEC_NONE = 0
AUDIO_CODEC_OPUS = 1
AUDIO_CODEC_AAC = 2

AUDIO_CODEC_ID_TO_NAME: Dict[int, Optional[str]] = {
    AUDIO_CODEC_NONE: None,
    AUDIO_CODEC_OPUS: "opus",
    AUDIO_CODEC_AAC: "aac",
}
AUDIO_CODEC_NAME_TO_ID: Dict[str, int] = {
    "": AUDIO_CODEC_NONE,
    "none": AUDIO_CODEC_NONE,
    "opus": AUDIO_CODEC_OPUS,
    "aac": AUDIO_CODEC_AAC,
}

# Stream IDs inside .lmvq3 payload (23 streams)
STREAM_Q32_MODES = 0
STREAM_Q16_MODES = 1
STREAM_Y8_MODES = 2
STREAM_GLOBAL_MV = 3
STREAM_LOCAL_MVS = 4
STREAM_Y_MEANS = 5
STREAM_Y_GAINS1 = 6
STREAM_Y_ID1_LO = 7
STREAM_Y_ID1_HI = 8
STREAM_Y_SCENE_ID = 9
STREAM_Y_GAINS2 = 10
STREAM_Y_ID2_LO = 11
STREAM_Y_ID2_HI = 12
STREAM_C_MODES = 13
STREAM_C_MEANS = 14
STREAM_C_GAINS = 15
STREAM_C_ID_LO = 16
STREAM_C_ID_HI = 17
STREAM_C_GAINS2 = 18
STREAM_C_ID2_LO = 19
STREAM_C_ID2_HI = 20
STREAM_SCENE_DICT = 21
STREAM_AUDIO = 22

NUM_STREAMS_V3 = 23

# Header flags (uint8)
FLAG_V3_HALFPEL = 1 << 0
FLAG_V3_SCENE_DICT = 1 << 1
FLAG_V3_DEBLOCK = 1 << 2
FLAG_V3_RVQ2 = 1 << 3
FLAG_V3_SHIFT_RES = 1 << 4
FLAG_V3_HAS_AUDIO = 1 << 5

# ---------------------------------------------------------------------------
# Lagrangian RDO Bit Cost Model (calibrated to real LZMA2 entropy in SSE/64 units)
# ---------------------------------------------------------------------------

# 32x32 superblock costs (covers 16 tiles = 1024 pixels)
BITS_Q32_HOLD = 1.0
BITS_Q32_GLOBAL = 1.3
BITS_Q32_SHIFT_PRED = 4.0
BITS_Q32_SHIFT_NEAR = 5.5
BITS_Q32_SHIFT = 7.2
BITS_Q32_SPLIT = 2.0

# 16x16 block costs (covers 4 tiles = 256 pixels)
BITS_Q16_HOLD = 1.4
BITS_Q16_GLOBAL = 1.7
BITS_Q16_SHIFT_PRED = 4.8
BITS_Q16_SHIFT_NEAR = 6.2
BITS_Q16_SHIFT = 7.8
BITS_Q16_SPLIT = 2.2

# 8x8 leaf tile costs (covers 1 tile = 64 pixels; calibrated to sparse-transposed LZMA2)
BITS_Y8_HOLD = 2.4
BITS_Y8_GLOBAL = 2.5
BITS_Y8_GLOBAL_RES_S = 15.5   # 0 MV bits + mode + 1B gain2 + 1B scene_id
BITS_Y8_GLOBAL_RES_U = 18.5   # 0 MV bits + mode + 1B gain2 + 10b y_stage2
BITS_Y8_SHIFT_PRED = 6.6      # mode + matching local MV pair
BITS_Y8_SHIFT_NEAR = 8.2
BITS_Y8_SHIFT = 9.8
BITS_Y8_SHIFT_RES_S_EXTRA = 13.5
BITS_Y8_SHIFT_RES_U_EXTRA = 16.5
BITS_Y8_DICT_FLAT = 8.2
BITS_Y8_SCENE_DICT = 19.0
BITS_Y8_DICT_S1 = 24.0
BITS_Y8_SCENE_S2 = 34.5
BITS_Y8_DICT_S2 = 39.5

# 4:2:0 Chroma 8x8 tile costs
CBITS3_HOLD = 0.8
CBITS3_GLOBAL = 1.0
CBITS3_SHIFT = 1.4
CBITS3_DICT_FLAT = 6.5
CBITS3_DICT_S1 = 19.0
CBITS3_DICT_S2 = 34.0


# ---------------------------------------------------------------------------
# Codec Profiles (v3.0)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ProfileConfigV3:
    profile_id: int
    name: str
    keyint: int
    lambda_rdo: float
    lambda_chroma_scale: float
    q_mean_y: int
    gain_step_y1: float
    gain_step_y2: float
    enable_shift_res: bool
    enable_rvq2: bool
    q_mean_c: int
    gain_step_c: float
    enable_chroma_rvq2: bool
    deblock_enabled: bool
    deblock_thresh_y: int
    deblock_max_delta_y: int
    deblock_thresh_c: int
    deblock_max_delta_c: int


PROFILES_V3: Dict[str, ProfileConfigV3] = {
    "compact": ProfileConfigV3(
        profile_id=0,
        name="compact",
        keyint=150,
        lambda_rdo=3.2,
        lambda_chroma_scale=1.25,
        q_mean_y=2,
        gain_step_y1=8.0,
        gain_step_y2=7.0,
        enable_shift_res=True,
        enable_rvq2=True,
        q_mean_c=2,
        gain_step_c=7.0,
        enable_chroma_rvq2=False,
        deblock_enabled=True,
        deblock_thresh_y=14,
        deblock_max_delta_y=4,
        deblock_thresh_c=10,
        deblock_max_delta_c=3,
    ),
    "balanced": ProfileConfigV3(
        profile_id=1,
        name="balanced",
        keyint=120,
        lambda_rdo=1.4,
        lambda_chroma_scale=1.2,
        q_mean_y=1,
        gain_step_y1=5.5,
        gain_step_y2=4.5,
        enable_shift_res=True,
        enable_rvq2=True,
        q_mean_c=2,
        gain_step_c=5.0,
        enable_chroma_rvq2=True,
        deblock_enabled=True,
        deblock_thresh_y=12,
        deblock_max_delta_y=3,
        deblock_thresh_c=8,
        deblock_max_delta_c=2,
    ),
    "faithful": ProfileConfigV3(
        profile_id=2,
        name="faithful",
        keyint=90,
        lambda_rdo=0.55,
        lambda_chroma_scale=1.1,
        q_mean_y=1,
        gain_step_y1=3.0,
        gain_step_y2=2.5,
        enable_shift_res=True,
        enable_rvq2=True,
        q_mean_c=1,
        gain_step_c=2.5,
        enable_chroma_rvq2=True,
        deblock_enabled=True,
        deblock_thresh_y=8,
        deblock_max_delta_y=2,
        deblock_thresh_c=6,
        deblock_max_delta_c=1,
    ),
}

PROFILE_V3_BY_ID: Dict[int, ProfileConfigV3] = {p.profile_id: p for p in PROFILES_V3.values()}


# ---------------------------------------------------------------------------
# Padding & Color Conversion (Multiples of 32 for 32x32 Quadtree)
# ---------------------------------------------------------------------------

def pad_dimensions_32(h: int, w: int) -> Tuple[int, int, int, int]:
    """Return (h_pad, w_pad, pad_bottom, pad_right) padded to multiples of 32."""
    pad_b = (32 - (h % 32)) % 32
    pad_r = (32 - (w % 32)) % 32
    return h + pad_b, w + pad_r, pad_b, pad_r


def bgr_to_ycrcb_420_v3(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Edge-pad BGR frame to multiples of 32, convert to YCrCb, and subsample Cr/Cb to 4:2:0
    via exact 2x2 averaging.
    Returns (Y, Cr, Cb) float32: Y=(H_pad, W_pad), Cr/Cb=(H_pad//2, W_pad//2).
    """
    h, w = frame_bgr.shape[:2]
    h_pad, w_pad, pad_b, pad_r = pad_dimensions_32(h, w)
    if pad_b or pad_r:
        padded = cv2.copyMakeBorder(
            frame_bgr, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REPLICATE
        )
    else:
        padded = frame_bgr

    ycrcb = cv2.cvtColor(padded, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    cr_full = ycrcb[:, :, 1].astype(np.float32)
    cb_full = ycrcb[:, :, 2].astype(np.float32)

    cr = cr_full.reshape(h_pad // 2, 2, w_pad // 2, 2).mean(axis=(1, 3))
    cb = cb_full.reshape(h_pad // 2, 2, w_pad // 2, 2).mean(axis=(1, 3))
    return np.ascontiguousarray(y), np.ascontiguousarray(cr), np.ascontiguousarray(cb)


def _plane_to_blocks_sz(plane: np.ndarray, block_sz: int) -> np.ndarray:
    """Convert 2D plane (H, W) into (ny*nx, block_sz*block_sz) blocks."""
    h, w = plane.shape
    ny, nx = h // block_sz, w // block_sz
    return np.ascontiguousarray(
        plane.reshape(ny, block_sz, nx, block_sz)
        .transpose(0, 2, 1, 3)
        .reshape(ny * nx, block_sz * block_sz)
    )


def _build_block_flat_indices(
    block_indices: np.ndarray,
    nx_blk: int,
    block_sz: int,
    stride: int,
    radius: int = MV_SEARCH_RADIUS,
    subsample: int = 1,
) -> np.ndarray:
    """
    Compute (M, (block_sz//subsample)^2) flat base indices in an edge-padded plane of width `stride`.
    """
    by = block_indices // nx_blk
    bx = block_indices % nx_blk
    base_flat = (by * block_sz + radius) * stride + (bx * block_sz + radius)
    ar = np.arange(0, block_sz, subsample, dtype=np.int32)
    offsets = (ar[:, None] * stride + ar[None, :]).ravel()
    return base_flat.astype(np.int32)[:, None] + offsets[None, :]


def _fetch_full_frame_halfpel(
    hp_1d_u8: np.ndarray,
    h_pad: int,
    w_pad: int,
    stride: int,
    plane_size: int,
    dx_hp: int,
    dy_hp: int,
    radius: int = MV_SEARCH_RADIUS,
) -> np.ndarray:
    """
    Extract the entire (h_pad, w_pad) uint8 plane shifted by a single global half-pel vector
    `(dx_hp, dy_hp)`. 100% bit-identical to `fetch_halfpel_blocks` / `fetch_halfpel_blocks_direct`!
    """
    ix = int(dx_hp) >> 1
    fx = int(dx_hp) & 1
    iy = int(dy_hp) >> 1
    fy = int(dy_hp) & 1
    pid = (fy << 1) | fx
    h_ext = plane_size // stride
    plane_2d = hp_1d_u8[pid * plane_size : (pid + 1) * plane_size].reshape(h_ext, stride)
    y0 = radius + iy
    x0 = radius + ix
    return np.ascontiguousarray(plane_2d[y0 : y0 + h_pad, x0 : x0 + w_pad])


def _round_half_away_div2(v: int) -> int:
    """Deterministic integer round-half-away-from-zero for `v / 2`."""
    if v >= 0:
        return (v + 1) // 2
    return -((-v + 1) // 2)


# ---------------------------------------------------------------------------
# Innovation 1: Fast Robust Global Motion Estimation (GMC, half-pixel)
# ---------------------------------------------------------------------------

def estimate_global_mv_hp(
    cur_y_f32: np.ndarray,
    hp_1d_f32: np.ndarray,
    stride: int,
    plane_size: int,
    prev_gmv_hp: Tuple[int, int] = (0, 0),
    radius: int = MV_SEARCH_RADIUS,
) -> Tuple[int, int]:
    """
    Fast, foreground-outlier-resistant Global Motion Vector `(gdx_hp, gdy_hp)` in half-pixel
    units `[-2*radius, +2*radius]`:
      1. Samples up to 64 well-distributed 16x16 blocks across the frame, preferring textured
         blocks (`std >= 3.0`) so flat walls/sky don't bias the median to `(0, 0)`.
      2. Runs coarse-to-fine integer search (`step 4 -> 2 -> 1`) on sampled blocks (2x2 subsampled
         for speed in coarse stages) -> takes robust median `(med_ix, med_iy)`.
      3. Evaluates all 8 half-pixel neighbors around `(2*med_ix, 2*med_iy)` (plus `(0,0)` and
         `prev_gmv_hp`) on full 16x16 pixels, picking the candidate minimizing the robust
         60%-trimmed mean MSE (resistant to foreground moving objects!).
    """
    h_pad, w_pad = cur_y_f32.shape
    ny16, nx16 = h_pad // 16, w_pad // 16
    hp_radius = radius * 2

    # Pick interior grid when possible to avoid padded border artifacts
    y_lo = 1 if ny16 >= 5 else 0
    y_hi = (ny16 - 1) if ny16 >= 5 else ny16
    x_lo = 1 if nx16 >= 5 else 0
    x_hi = (nx16 - 1) if nx16 >= 5 else nx16

    grid_ys = np.unique(np.linspace(y_lo, max(y_lo, y_hi - 1), num=min(8, max(1, y_hi - y_lo)), dtype=np.int32))
    grid_xs = np.unique(np.linspace(x_lo, max(x_lo, x_hi - 1), num=min(8, max(1, x_hi - x_lo)), dtype=np.int32))
    yy, xx = np.meshgrid(grid_ys, grid_xs, indexing="ij")
    cand_indices = (yy.ravel() * nx16 + xx.ravel()).astype(np.int64)

    all_16 = _plane_to_blocks_sz(cur_y_f32, 16)
    sampled_full = all_16[cand_indices]  # (M, 256)
    stds = np.std(sampled_full, axis=1)
    tex_mask = stds >= 3.0
    if int(np.sum(tex_mask)) >= 8:
        cand_indices = cand_indices[tex_mask]
        sampled_full = sampled_full[tex_mask]

    m = int(cand_indices.size)
    if m == 0:
        return (0, 0)

    # 2x2 subsampled pixels (64 px per 16x16 block) for lightning-fast integer search
    idx_sub = _build_block_flat_indices(cand_indices, nx16, 16, stride, radius, subsample=2)
    cur_sub = sampled_full.reshape(m, 16, 16)[:, ::2, ::2].reshape(m, 64)
    p00 = hp_1d_f32[:plane_size]

    # Seed with (0, 0)
    diff0 = cur_sub - p00[idx_sub]
    best_sse = np.einsum("ij,ij->i", diff0, diff0)
    best_ix = np.zeros(m, dtype=np.int32)
    best_iy = np.zeros(m, dtype=np.int32)

    coarse_offsets: List[Tuple[int, int]] = [
        (dx, dy)
        for dy in (-8, -4, 0, 4, 8)
        for dx in (-8, -4, 0, 4, 8)
        if not (dx == 0 and dy == 0)
    ]
    coarse_offsets.extend([(-12, 0), (12, 0), (0, -12), (0, 12)])
    pgx_i = max(-radius, min(radius, int(round(prev_gmv_hp[0] / 2.0))))
    pgy_i = max(-radius, min(radius, int(round(prev_gmv_hp[1] / 2.0))))
    if (pgx_i != 0 or pgy_i != 0) and (pgx_i, pgy_i) not in coarse_offsets:
        coarse_offsets.append((pgx_i, pgy_i))

    for dx, dy in coarse_offsets:
        diff = cur_sub - p00[idx_sub + (dy * stride + dx)]
        sse = np.einsum("ij,ij->i", diff, diff)
        better = sse < best_sse
        if np.any(better):
            best_sse[better] = sse[better]
            best_ix[better] = dx
            best_iy[better] = dy

    for step in (2, 1):
        cx = best_ix.copy()
        cy = best_iy.copy()
        for ddy in (-step, 0, step):
            for ddx in (-step, 0, step):
                if ddx == 0 and ddy == 0:
                    continue
                ndx = np.clip(cx + ddx, -radius, radius)
                ndy = np.clip(cy + ddy, -radius, radius)
                shifts = (ndy * stride + ndx)[:, None]
                diff = cur_sub - p00[idx_sub + shifts]
                sse = np.einsum("ij,ij->i", diff, diff)
                better = sse < best_sse
                if np.any(better):
                    best_sse[better] = sse[better]
                    best_ix[better] = ndx[better]
                    best_iy[better] = ndy[better]

    med_ix = int(round(float(np.median(best_ix))))
    med_iy = int(round(float(np.median(best_iy))))
    med_dx_hp = max(-hp_radius, min(hp_radius, med_ix * 2))
    med_dy_hp = max(-hp_radius, min(hp_radius, med_iy * 2))

    # Candidate half-pel vectors: 3x3 around median + (0,0) + prev_gmv_hp + 3x3 around (0,0) if close
    cand_set = set()
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            cand_set.add(
                (
                    max(-hp_radius, min(hp_radius, med_dx_hp + ddx)),
                    max(-hp_radius, min(hp_radius, med_dy_hp + ddy)),
                )
            )
    cand_set.add((0, 0))
    cand_set.add(
        (
            max(-hp_radius, min(hp_radius, int(prev_gmv_hp[0]))),
            max(-hp_radius, min(hp_radius, int(prev_gmv_hp[1]))),
        )
    )
    if abs(med_dx_hp) <= 2 and abs(med_dy_hp) <= 2:
        for ddy in (-1, 0, 1):
            for ddx in (-1, 0, 1):
                cand_set.add((ddx, ddy))

    # Full 256-pixel evaluation on sampled blocks using robust 60% trimmed mean MSE
    idx_full = _build_block_flat_indices(cand_indices, nx16, 16, stride, radius, subsample=1)
    k_trim = max(1, int(math.ceil(m * 0.60)))
    inv256 = np.float32(1.0 / 256.0)

    def eval_cand(dxh: int, dyh: int) -> float:
        ix = dxh >> 1
        fx = dxh & 1
        iy = dyh >> 1
        fy = dyh & 1
        pid = (fy << 1) | fx
        shift = pid * plane_size + iy * stride + ix
        diff = sampled_full - hp_1d_f32[idx_full + shift]
        mses = np.einsum("ij,ij->i", diff, diff) * inv256
        if k_trim < m:
            part = np.partition(mses, k_trim - 1)[:k_trim]
            return float(np.mean(part))
        return float(np.mean(mses))

    zero_score = eval_cand(0, 0)
    best_score = zero_score
    best_gmv = (0, 0)

    for cdx, cdy in cand_set:
        if cdx == 0 and cdy == 0:
            continue
        sc = eval_cand(cdx, cdy)
        # Require a real improvement over (0, 0) while catching 0.5-px handheld micro-shake
        if sc < best_score and sc < zero_score * 0.985 - 0.05:
            best_score = sc
            best_gmv = (cdx, cdy)

    return best_gmv


# ---------------------------------------------------------------------------
# Fast Vectorized Multi-Scale Motion Search (32x32, 16x16, 8x8)
# ---------------------------------------------------------------------------

def _search_block_motion_v3(
    cur_blocks_f32: np.ndarray,
    block_indices: np.ndarray,
    ny_blk: int,
    nx_blk: int,
    block_sz: int,
    hp_1d_f32: np.ndarray,
    stride: int,
    plane_size: int,
    gmv_hp: Tuple[int, int],
    lambda_rdo: float,
    bits_pred: float,
    bits_near: float,
    bits_base: float,
    seed_dx_hp: Optional[np.ndarray] = None,
    seed_dy_hp: Optional[np.ndarray] = None,
    radius: int = MV_SEARCH_RADIUS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized half-pixel motion search for arbitrary block size `block_sz` in {8, 16, 32}.
    Distortion returned is `D_block = SSE_block / 64.0` (exact sum of constituent 8x8 MSEs!).
    Excludes `(0, 0)` and `gmv_hp` (since those are coded cheaper as HOLD / GLOBAL).
    Uses spatial left/top MV predictor + `gmv_hp` proximity RDO refinement so local MVs
    relative to `gmv_hp` collapse to clean zero-delta runs!

    Returns `(best_dx_hp, best_dy_hp, best_D_block, best_bits)`.
    """
    m = int(block_indices.size)
    if m == 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    hp_radius = radius * 2
    gdx_hp, gdy_hp = int(gmv_hp[0]), int(gmv_hp[1])
    gix = max(-radius, min(radius, int(round(gdx_hp / 2.0))))
    giy = max(-radius, min(radius, int(round(gdy_hp / 2.0))))

    # Subsample 4x4 for 32x32 and 2x2 for 16x16 during coarse integer search (64 px/blk -> 4-16x faster!)
    sub_step = 4 if block_sz >= 32 else (2 if block_sz >= 16 else 1)
    use_sub = sub_step > 1
    if use_sub:
        idx_c = _build_block_flat_indices(
            block_indices, nx_blk, block_sz, stride, radius, subsample=sub_step
        )
        cur_c = np.ascontiguousarray(
            cur_blocks_f32.reshape(m, block_sz, block_sz)[:, ::sub_step, ::sub_step].reshape(m, -1)
        )
    else:
        idx_c = _build_block_flat_indices(block_indices, nx_blk, block_sz, stride, radius, subsample=1)
        cur_c = cur_blocks_f32

    p00 = hp_1d_f32[:plane_size]
    best_sse = np.full(m, np.inf, dtype=np.float32)
    best_ix = np.full(m, gix, dtype=np.int32)
    best_iy = np.full(m, giy, dtype=np.int32)

    # Seed coarse search with (0, 0), gmv integer, and optional parent-level seed
    coarse_offsets: List[Tuple[int, int]] = [
        (dx, dy)
        for dy in (-8, -4, 0, 4, 8)
        for dx in (-8, -4, 0, 4, 8)
    ]
    coarse_offsets.extend([(-12, 0), (12, 0), (0, -12), (0, 12)])
    if (gix, giy) not in coarse_offsets:
        coarse_offsets.append((gix, giy))

    for dx, dy in coarse_offsets:
        diff = cur_c - p00[idx_c + (dy * stride + dx)]
        sse = np.einsum("ij,ij->i", diff, diff)
        better = sse < best_sse
        if np.any(better):
            best_sse[better] = sse[better]
            best_ix[better] = dx
            best_iy[better] = dy

    # Also test per-block parent seed (e.g., Q32 MV seeding Q16, or Q16 MV seeding 8x8)
    if seed_dx_hp is not None and seed_dy_hp is not None:
        six = np.clip(seed_dx_hp.astype(np.int32) >> 1, -radius, radius)
        siy = np.clip(seed_dy_hp.astype(np.int32) >> 1, -radius, radius)
        shifts = (siy * stride + six)[:, None]
        diff = cur_c - p00[idx_c + shifts]
        sse = np.einsum("ij,ij->i", diff, diff)
        better = sse < best_sse
        if np.any(better):
            best_sse[better] = sse[better]
            best_ix[better] = six[better]
            best_iy[better] = siy[better]

    # Step 2 (on subsampled grid if 16/32)
    cx = best_ix.copy()
    cy = best_iy.copy()
    for ddy in (-2, 0, 2):
        for ddx in (-2, 0, 2):
            if ddx == 0 and ddy == 0:
                continue
            ndx = np.clip(cx + ddx, -radius, radius)
            ndy = np.clip(cy + ddy, -radius, radius)
            shifts = (ndy * stride + ndx)[:, None]
            diff = cur_c - p00[idx_c + shifts]
            sse = np.einsum("ij,ij->i", diff, diff)
            better = sse < best_sse
            if np.any(better):
                best_sse[better] = sse[better]
                best_ix[better] = ndx[better]
                best_iy[better] = ndy[better]

    # Full-resolution index for exact Step 1, Half-pel, and RDO predictor refinement!
    if use_sub:
        idx_full = _build_block_flat_indices(block_indices, nx_blk, block_sz, stride, radius, subsample=1)
        # Recompute exact full-res SSE at current best integer MV
        shifts0 = (best_iy * stride + best_ix)[:, None]
        diff0 = cur_blocks_f32 - p00[idx_full + shifts0]
        best_sse = np.einsum("ij,ij->i", diff0, diff0)
    else:
        idx_full = idx_c

    # Step 1 (full-res integer refinement)
    cx = best_ix.copy()
    cy = best_iy.copy()
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            if ddx == 0 and ddy == 0:
                continue
            ndx = np.clip(cx + ddx, -radius, radius)
            ndy = np.clip(cy + ddy, -radius, radius)
            shifts = (ndy * stride + ndx)[:, None]
            diff = cur_blocks_f32 - p00[idx_full + shifts]
            sse = np.einsum("ij,ij->i", diff, diff)
            better = sse < best_sse
            if np.any(better):
                best_sse[better] = sse[better]
                best_ix[better] = ndx[better]
                best_iy[better] = ndy[better]

    best_dx_hp = best_ix * 2
    best_dy_hp = best_iy * 2

    # Invalidate (0, 0) and gmv_hp BEFORE half-pel so half-pel picks the best distinct local MV
    def _forbidden_mask(dx_arr: np.ndarray, dy_arr: np.ndarray) -> np.ndarray:
        z = (dx_arr == 0) & (dy_arr == 0)
        if gdx_hp != 0 or gdy_hp != 0:
            z = z | ((dx_arr == gdx_hp) & (dy_arr == gdy_hp))
        return z

    forb0 = _forbidden_mask(best_dx_hp, best_dy_hp)
    if np.any(forb0):
        best_sse[forb0] = np.inf

    # Half-pixel 8-neighbor refinement around winning integer MV (and around gmv_hp for fine local drift!)
    base_x = best_dx_hp.copy()
    base_y = best_dy_hp.copy()
    hp_offsets = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (1, -1), (-1, 1), (1, 1),
    )
    for hdx, hdy in hp_offsets:
        ndx = np.clip(base_x + hdx, -hp_radius, hp_radius)
        ndy = np.clip(base_y + hdy, -hp_radius, hp_radius)
        forb = _forbidden_mask(ndx, ndy)
        ix = ndx >> 1
        fx = ndx & 1
        iy = ndy >> 1
        fy = ndy & 1
        pid = (fy << 1) | fx
        flat_shifts = (pid * plane_size + iy * stride + ix)[:, None]
        diff = cur_blocks_f32 - hp_1d_f32[idx_full + flat_shifts]
        sse = np.einsum("ij,ij->i", diff, diff)
        if np.any(forb):
            sse[forb] = np.inf
        better = sse < best_sse
        if np.any(better):
            best_sse[better] = sse[better]
            best_dx_hp[better] = ndx[better]
            best_dy_hp[better] = ndy[better]

    # Also test parent seed exact half-pel MV if provided
    if seed_dx_hp is not None and seed_dy_hp is not None:
        sdx = np.clip(seed_dx_hp.astype(np.int32), -hp_radius, hp_radius)
        sdy = np.clip(seed_dy_hp.astype(np.int32), -hp_radius, hp_radius)
        valid_s = (~_forbidden_mask(sdx, sdy)) & ((sdx != best_dx_hp) | (sdy != best_dy_hp))
        vpos = np.flatnonzero(valid_s)
        if vpos.size > 0:
            vdx, vdy = sdx[vpos], sdy[vpos]
            ix = vdx >> 1
            fx = vdx & 1
            iy = vdy >> 1
            fy = vdy & 1
            pid = (fy << 1) | fx
            flat_shifts = (pid * plane_size + iy * stride + ix)[:, None]
            diff = cur_blocks_f32[vpos] - hp_1d_f32[idx_full[vpos] + flat_shifts]
            sse = np.einsum("ij,ij->i", diff, diff)
            better = sse < best_sse[vpos]
            if np.any(better):
                win = vpos[better]
                best_sse[win] = sse[better]
                best_dx_hp[win] = vdx[better]
                best_dy_hp[win] = vdy[better]

    inv64 = np.float32(1.0 / 64.0)
    best_D = best_sse * inv64  # Exact sum of constituent 8x8 tile MSEs!

    # Spatial MV predictor RDO smoothing (2 passes: left, top, parent seed)
    n_total = ny_blk * nx_blk
    by = block_indices // nx_blk
    bx = block_indices % nx_blk
    has_left = bx > 0
    has_top = by > 0
    bx_m1 = np.maximum(0, bx - 1)
    by_m1 = np.maximum(0, by - 1)

    def _mv_bits(
        dx_arr: np.ndarray,
        dy_arr: np.ndarray,
        ldx: np.ndarray,
        ldy: np.ndarray,
        tdx: np.ndarray,
        tdy: np.ndarray,
    ) -> np.ndarray:
        exact_l = has_left & (dx_arr == ldx) & (dy_arr == ldy) & (~_forbidden_mask(ldx, ldy))
        exact_t = has_top & (dx_arr == tdx) & (dy_arr == tdy) & (~_forbidden_mask(tdx, tdy))
        l1_l = np.where(has_left, np.abs(dx_arr - ldx) + np.abs(dy_arr - ldy), 99)
        l1_t = np.where(has_top, np.abs(dx_arr - tdx) + np.abs(dy_arr - tdy), 99)
        l1_g = np.abs(dx_arr - gdx_hp) + np.abs(dy_arr - gdy_hp)
        near = (l1_l <= 2) | (l1_t <= 2) | (l1_g <= 2)
        return np.where(
            exact_l | exact_t,
            np.float32(bits_pred),
            np.where(near, np.float32(bits_near), np.float32(bits_base)),
        )

    grid_dx = np.full(n_total, gdx_hp, dtype=np.int32)
    grid_dy = np.full(n_total, gdy_hp, dtype=np.int32)
    best_bits = np.full(m, bits_base, dtype=np.float32)

    for pass_idx in range(2):
        valid_cur = np.isfinite(best_D)
        grid_dx[block_indices[valid_cur]] = best_dx_hp[valid_cur]
        grid_dy[block_indices[valid_cur]] = best_dy_hp[valid_cur]
        grid_dx_2d = grid_dx.reshape(ny_blk, nx_blk)
        grid_dy_2d = grid_dy.reshape(ny_blk, nx_blk)

        left_dx = np.where(has_left, grid_dx_2d[by, bx_m1], gdx_hp)
        left_dy = np.where(has_left, grid_dy_2d[by, bx_m1], gdy_hp)
        top_dx = np.where(has_top, grid_dx_2d[by_m1, bx], gdx_hp)
        top_dy = np.where(has_top, grid_dy_2d[by_m1, bx], gdy_hp)

        best_bits = _mv_bits(best_dx_hp, best_dy_hp, left_dx, left_dy, top_dx, top_dy)
        best_cost = best_D + np.float32(lambda_rdo) * best_bits

        pred_cands: List[Tuple[np.ndarray, np.ndarray, float]] = [
            (left_dx, left_dy, bits_pred),
            (top_dx, top_dy, bits_pred),
        ]
        if pass_idx == 0 and seed_dx_hp is not None and seed_dy_hp is not None:
            pred_cands.append((seed_dx_hp.astype(np.int32), seed_dy_hp.astype(np.int32), bits_pred + 0.5))

        for pdx, pdy, pbits in pred_cands:
            valid = (~_forbidden_mask(pdx, pdy)) & ((pdx != best_dx_hp) | (pdy != best_dy_hp))
            v_pos = np.flatnonzero(valid)
            if v_pos.size == 0:
                continue
            vdx, vdy = pdx[v_pos], pdy[v_pos]
            ix = vdx >> 1
            fx = vdx & 1
            iy = vdy >> 1
            fy = vdy & 1
            pid = (fy << 1) | fx
            flat_shifts = (pid * plane_size + iy * stride + ix)[:, None]
            diff = cur_blocks_f32[v_pos] - hp_1d_f32[idx_full[v_pos] + flat_shifts]
            D_val = np.einsum("ij,ij->i", diff, diff) * inv64
            cost = D_val + np.float32(lambda_rdo * pbits)
            better = cost < best_cost[v_pos]
            if np.any(better):
                win = v_pos[better]
                best_cost[win] = cost[better]
                best_D[win] = D_val[better]
                best_dx_hp[win] = vdx[better]
                best_dy_hp[win] = vdy[better]
                best_bits[win] = np.float32(pbits)

    still_forb = _forbidden_mask(best_dx_hp, best_dy_hp)
    if np.any(still_forb):
        best_D[still_forb] = np.inf

    return (
        best_dx_hp.astype(np.int8),
        best_dy_hp.astype(np.int8),
        best_D,
        best_bits,
    )


# ---------------------------------------------------------------------------
# Innovation 3: Dual-Purpose Adaptive Scene Mini-Dictionary (Intra + GMC Res)
# ---------------------------------------------------------------------------

@torch.no_grad()
def train_scene_dictionary_v3(
    frames_bgr: Sequence[np.ndarray],
    codebook: UniversalCodebook,
    scene_dict_size: int = 256,
    max_sample_frames: int = 16,
    max_intra_patches: int = 32000,
    max_res_patches: int = 18000,
    min_std: float = 3.0,
    min_res_std: float = 2.5,
    n_epochs: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fast (< 1.0s CPU) dual-purpose adaptive scene dictionary trainer:
      - Extracts ~65% hard intra 8x8 Y patches (projected against `y_stage1` 4096).
      - Extracts ~35% GMC motion residual 8x8 patches (`frame[t] - gmc(frame[t-1])`),
        projected against `y_stage2` (1024) to capture scene-specific motion/edge residuals!
      - Runs 15-epoch Signed Spherical K-Means in PyTorch CPU, sorted by descending frequency.
      - Quantizes to `int8` and immediately dequantizes via `dequantize_scene_dict` -> 0 drift!
    """
    t0 = time.perf_counter()
    k_target = int(min(256, max(0, scene_dict_size)))
    n_frames = len(frames_bgr)
    if k_target == 0 or n_frames == 0:
        return (
            np.empty((0, 64), dtype=np.int8),
            np.empty((0, 64), dtype=np.float32),
            max(1e-9, time.perf_counter() - t0),
        )

    rng = np.random.default_rng(seed)
    n_pick = min(n_frames, max_sample_frames)
    f_indices = np.unique(np.linspace(0, n_frames - 1, num=n_pick, dtype=int))

    def _frame_to_y_u8(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        _, _, pad_b, pad_r = pad_dimensions_32(h, w)
        if pad_b or pad_r:
            padded = cv2.copyMakeBorder(frame, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REPLICATE)
        else:
            padded = frame
        return cv2.cvtColor(padded, cv2.COLOR_BGR2YCrCb)[:, :, 0]

    intra_chunks: List[np.ndarray] = []
    intra_var_chunks: List[np.ndarray] = []
    res_chunks: List[np.ndarray] = []
    res_var_chunks: List[np.ndarray] = []

    min_norm = float(min_std * 8.0)
    min_res_norm = float(min_res_std * 8.0)

    for fidx in f_indices:
        fi = int(fidx)
        y_u8 = _frame_to_y_u8(frames_bgr[fi])
        y_f32 = y_u8.astype(np.float32)

        # 1. Intra patches
        blks = plane_to_blocks(y_f32)
        centered = blks - blks.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        keep = norms >= min_norm
        if np.any(keep):
            c_keep = centered[keep]
            n_keep = norms[keep]
            intra_chunks.append((c_keep / n_keep[:, None]).astype(np.float32))
            intra_var_chunks.append(((n_keep * n_keep) / 64.0).astype(np.float32))

        # 2. GMC residual patches (frame[fi] - gmc(frame[fi - 1]))
        if fi > 0:
            prev_u8 = _frame_to_y_u8(frames_bgr[fi - 1])
            hp_u8, stride, plane_size = build_halfpel_padded_planes(prev_u8, MV_SEARCH_RADIUS)
            hp_f32 = hp_u8.astype(np.float32)
            gmv = estimate_global_mv_hp(y_f32, hp_f32, stride, plane_size, (0, 0), MV_SEARCH_RADIUS)
            h_pad, w_pad = y_u8.shape
            gmc_u8 = _fetch_full_frame_halfpel(
                hp_u8, h_pad, w_pad, stride, plane_size, gmv[0], gmv[1], MV_SEARCH_RADIUS
            )
            res_plane = y_f32 - gmc_u8.astype(np.float32)
            r_blks = plane_to_blocks(res_plane)
            r_centered = r_blks - r_blks.mean(axis=1, keepdims=True)
            r_norms = np.linalg.norm(r_centered, axis=1)
            r_keep = r_norms >= min_res_norm
            if np.any(r_keep):
                rc = r_centered[r_keep]
                rn = r_norms[r_keep]
                res_chunks.append((rc / rn[:, None]).astype(np.float32))
                res_var_chunks.append(((rn * rn) / 64.0).astype(np.float32))

    if not intra_chunks and not res_chunks:
        return (
            np.empty((0, 64), dtype=np.int8),
            np.empty((0, 64), dtype=np.float32),
            max(1e-9, time.perf_counter() - t0),
        )

    def _select_hard_pool(
        chunks: List[np.ndarray],
        v_chunks: List[np.ndarray],
        max_raw: int,
        target_n: int,
        ref_T: torch.Tensor,
    ) -> np.ndarray:
        if not chunks:
            return np.empty((0, 64), dtype=np.float32)
        p_all = np.concatenate(chunks, axis=0)
        v_all = np.concatenate(v_chunks, axis=0)
        if p_all.shape[0] > max_raw:
            sel = rng.choice(p_all.shape[0], size=max_raw, replace=False)
            p_all = np.ascontiguousarray(p_all[sel])
            v_all = v_all[sel]
        n_av = int(p_all.shape[0])
        if n_av <= target_n:
            return p_all

        x_t = torch.from_numpy(p_all)
        max_cos = np.empty(n_av, dtype=np.float32)
        for s in range(0, n_av, 8192):
            e = min(s + 8192, n_av)
            dots = torch.mm(x_t[s:e], ref_T)
            max_cos[s:e] = dots.abs().max(dim=1).values.numpy()

        err_unit = np.clip(1.0 - max_cos * max_cos, 1e-6, 1.0)
        err_weight = np.sqrt(np.maximum(v_all, 1.0)) * err_unit

        n_worst = min(n_av // 2, target_n // 2)
        worst_idx = np.argsort(max_cos)[:n_worst]
        n_weighted = target_n - n_worst
        probs = err_weight / float(np.sum(err_weight))
        weighted_idx = rng.choice(n_av, size=n_weighted, replace=False, p=probs)
        return np.ascontiguousarray(p_all[np.concatenate([worst_idx, weighted_idx])], dtype=np.float32)

    intra_pool = _select_hard_pool(intra_chunks, intra_var_chunks, max_intra_patches, 14500, codebook.y_stage1_T)
    res_pool = _select_hard_pool(res_chunks, res_var_chunks, max_res_patches, 8000, codebook.y_stage2_T)

    if intra_pool.size > 0 and res_pool.size > 0:
        x_train_np = np.ascontiguousarray(np.concatenate([intra_pool, res_pool], axis=0), dtype=np.float32)
    elif intra_pool.size > 0:
        x_train_np = intra_pool
    else:
        x_train_np = res_pool

    n_train = int(x_train_np.shape[0])
    if n_train < 16:
        return (
            np.empty((0, 64), dtype=np.int8),
            np.empty((0, 64), dtype=np.float32),
            max(1e-9, time.perf_counter() - t0),
        )

    k_actual = min(k_target, n_train)
    x_t = torch.from_numpy(x_train_np)
    init_perm = rng.choice(n_train, size=k_actual, replace=False)
    centroids = _normalize_centroids_torch(x_t[init_perm].clone())

    counts = torch.zeros(k_actual, dtype=torch.int64)
    batch_size = 8192

    for ep in range(n_epochs):
        new_c = torch.zeros_like(centroids)
        counts.zero_()
        c_T = centroids.t().contiguous()
        worst_score = 2.0
        worst_patches_list: List[torch.Tensor] = []

        for s in range(0, n_train, batch_size):
            xb = x_t[s : min(s + batch_size, n_train)]
            dots = torch.mm(xb, c_T)
            abs_dots = dots.abs()
            best_abs, assign = abs_dots.max(dim=1)
            signed_dots = dots.gather(1, assign.unsqueeze(1)).squeeze(1)
            signs = torch.where(signed_dots >= 0.0, 1.0, -1.0).unsqueeze(1)
            new_c.index_add_(0, assign, xb * signs)
            counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.int64))

            if ep < n_epochs - 1:
                k_low = min(32, int(xb.shape[0]))
                low_vals, low_idx = torch.topk(best_abs, k=k_low, largest=False)
                if float(low_vals[0].item()) <= worst_score or len(worst_patches_list) < 8:
                    worst_score = float(low_vals[0].item())
                    worst_patches_list.append(xb[low_idx])

        dead = counts == 0
        if dead.any():
            dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(1)
            if worst_patches_list:
                pool = torch.cat(worst_patches_list, dim=0)
                pick = torch.randint(0, pool.shape[0], (dead_idx.shape[0],))
                new_c[dead_idx] = pool[pick]
            else:
                pick = torch.randint(0, n_train, (dead_idx.shape[0],))
                new_c[dead_idx] = x_t[pick]

        centroids = _normalize_centroids_torch(new_c)

    sort_order = torch.argsort(counts, descending=True)
    centroids_sorted = centroids[sort_order].numpy()
    atoms_i8 = quantize_scene_dict(centroids_sorted)
    atoms_rec_f32 = dequantize_scene_dict(atoms_i8)

    train_sec = max(1e-9, time.perf_counter() - t0)
    return atoms_i8, atoms_rec_f32, train_sec


# ---------------------------------------------------------------------------
# Deterministic Shared Reconstruction (100% Bit-Exact in Encoder & Decoder)
# ---------------------------------------------------------------------------

def derive_chroma_mvs_v3(
    eff_has_mv_2d: np.ndarray,
    eff_mv_dx_hp_2d: np.ndarray,
    eff_mv_dy_hp_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Derive 4:2:0 chroma motion vectors (ncy, ncx) in deterministic half-chroma-pixel units
    for FREE from the overlying 2x2 group of 8x8 Y tiles (= one 16x16 Y block).
    """
    ny8, nx8 = eff_has_mv_2d.shape
    ncy, ncx = ny8 // 2, nx8 // 2

    act_g = eff_has_mv_2d.reshape(ncy, 2, ncx, 2).astype(np.int32)
    dx_g = np.where(eff_has_mv_2d, eff_mv_dx_hp_2d.astype(np.int32), 0).reshape(ncy, 2, ncx, 2)
    dy_g = np.where(eff_has_mv_2d, eff_mv_dy_hp_2d.astype(np.int32), 0).reshape(ncy, 2, ncx, 2)

    cnt = act_g.sum(axis=(1, 3))
    sum_dx = dx_g.sum(axis=(1, 3))
    sum_dy = dy_g.sum(axis=(1, 3))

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
        np.clip(cdx, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
        np.clip(cdy, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
    )


def reconstruct_y_plane_v3(
    ny32: int,
    nx32: int,
    gmv_hp: Tuple[int, int],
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
    prev_y_u8: Optional[np.ndarray],
    prev_y_hp: Optional[Tuple[np.ndarray, int, int]],
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    profile: ProfileConfigV3,
    full_lut_y1: np.ndarray,
    full_lut_y2: np.ndarray,
    deblock_enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct Y plane (uint8, post-deblocking) strictly from quantized quadtree symbols.
    Called identically by BOTH encoder and decoder -> 100% guaranteed ZERO DRIFT!

    Returns:
      (rec_y_u8, eff_has_mv_2d, eff_mv_dx_2d, eff_mv_dy_2d, q16_2d, y8_2d)
    """
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_y8 = ny8 * nx8
    gdx_hp, gdy_hp = int(gmv_hp[0]), int(gmv_hp[1])

    q32_2d = q32_modes_1d.reshape(ny32, nx32)

    q16_2d = np.full((ny16, nx16), 255, dtype=np.uint8)
    split32_at_16 = np.repeat(np.repeat(q32_2d == Q32_SPLIT, 2, axis=0), 2, axis=1)
    if q16_modes_emitted.size > 0:
        q16_2d[split32_at_16] = q16_modes_emitted

    y8_2d = np.full((ny8, nx8), 255, dtype=np.uint8)
    split16_at_8 = np.repeat(np.repeat(q16_2d == Q16_SPLIT, 2, axis=0), 2, axis=1)
    if y8_modes_emitted.size > 0:
        y8_2d[split16_at_8] = y8_modes_emitted

    # Slice local MVs in deterministic order: [Q32_SHIFT, Q16_SHIFT, Y8_SHIFT*]
    q32_shift_mask = q32_2d == Q32_SHIFT
    q16_shift_mask = q16_2d == Q16_SHIFT
    y8_local_mask = (
        (y8_2d == Y8_SHIFT) | (y8_2d == Y8_SHIFT_RES_U) | (y8_2d == Y8_SHIFT_RES_S)
    )

    n_q32_s = int(np.sum(q32_shift_mask))
    n_q16_s = int(np.sum(q16_shift_mask))
    n_y8_s = int(np.sum(y8_local_mask))

    q32_mv_dx = local_mv_dx_hp[:n_q32_s]
    q32_mv_dy = local_mv_dy_hp[:n_q32_s]
    q16_mv_dx = local_mv_dx_hp[n_q32_s : n_q32_s + n_q16_s]
    q16_mv_dy = local_mv_dy_hp[n_q32_s : n_q32_s + n_q16_s]
    y8_mv_dx = local_mv_dx_hp[n_q32_s + n_q16_s : n_q32_s + n_q16_s + n_y8_s]
    y8_mv_dy = local_mv_dy_hp[n_q32_s + n_q16_s : n_q32_s + n_q16_s + n_y8_s]

    q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
    q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)

    tile_is_hold = (q32_at_8 == Q32_HOLD) | (q16_at_8 == Q16_HOLD) | (y8_2d == Y8_HOLD)
    tile_is_global = (
        (q32_at_8 == Q32_GLOBAL)
        | (q16_at_8 == Q16_GLOBAL)
        | (y8_2d == Y8_GLOBAL)
        | (y8_2d == Y8_GLOBAL_RES_U)
        | (y8_2d == Y8_GLOBAL_RES_S)
    )
    tile_is_local = (q32_at_8 == Q32_SHIFT) | (q16_at_8 == Q16_SHIFT) | y8_local_mask
    eff_has_mv_2d = tile_is_global | tile_is_local

    eff_mv_dx_2d = np.zeros((ny8, nx8), dtype=np.int8)
    eff_mv_dy_2d = np.zeros((ny8, nx8), dtype=np.int8)

    if np.any(tile_is_global):
        eff_mv_dx_2d[tile_is_global] = np.int8(gdx_hp)
        eff_mv_dy_2d[tile_is_global] = np.int8(gdy_hp)

    if n_q32_s > 0:
        q32_dx_grid = np.zeros((ny32, nx32), dtype=np.int8)
        q32_dy_grid = np.zeros((ny32, nx32), dtype=np.int8)
        q32_dx_grid[q32_shift_mask] = q32_mv_dx
        q32_dy_grid[q32_shift_mask] = q32_mv_dy
        m32_8 = q32_at_8 == Q32_SHIFT
        eff_mv_dx_2d[m32_8] = np.repeat(np.repeat(q32_dx_grid, 4, axis=0), 4, axis=1)[m32_8]
        eff_mv_dy_2d[m32_8] = np.repeat(np.repeat(q32_dy_grid, 4, axis=0), 4, axis=1)[m32_8]

    if n_q16_s > 0:
        q16_dx_grid = np.zeros((ny16, nx16), dtype=np.int8)
        q16_dy_grid = np.zeros((ny16, nx16), dtype=np.int8)
        q16_dx_grid[q16_shift_mask] = q16_mv_dx
        q16_dy_grid[q16_shift_mask] = q16_mv_dy
        m16_8 = q16_at_8 == Q16_SHIFT
        eff_mv_dx_2d[m16_8] = np.repeat(np.repeat(q16_dx_grid, 2, axis=0), 2, axis=1)[m16_8]
        eff_mv_dy_2d[m16_8] = np.repeat(np.repeat(q16_dy_grid, 2, axis=0), 2, axis=1)[m16_8]

    if n_y8_s > 0:
        eff_mv_dx_2d[y8_local_mask] = y8_mv_dx
        eff_mv_dy_2d[y8_local_mask] = y8_mv_dy

    # Reconstruct all 8x8 tiles
    rec_blocks = np.empty((n_y8, 64), dtype=np.float32)
    y8_1d = y8_2d.ravel()

    # 1. HOLD + zero-MV tiles (e.g. GLOBAL_RES when gmv == (0,0)) -> direct fast copy!
    mc_mask_1d = eff_has_mv_2d.ravel()
    eff_dx_1d = eff_mv_dx_2d.ravel()
    eff_dy_1d = eff_mv_dy_2d.ravel()
    zero_mc_1d = mc_mask_1d & (eff_dx_1d == 0) & (eff_dy_1d == 0)
    nz_mc_1d = mc_mask_1d & (~zero_mc_1d)

    copy_idx = np.flatnonzero(tile_is_hold.ravel() | zero_mc_1d)
    if copy_idx.size > 0:
        if prev_y_u8 is None:
            raise ValueError("Corrupt stream: HOLD/zero-MC mode on frame without prev_y")
        prev_blocks = plane_to_blocks(prev_y_u8)
        rec_blocks[copy_idx] = prev_blocks[copy_idx].astype(np.float32)

    # 2. Non-zero Motion-Compensated tiles (GLOBAL + LOCAL_SHIFT combined in 1 vectorized fetch!)
    mc_idx = np.flatnonzero(nz_mc_1d)
    if mc_idx.size > 0:
        if prev_y_u8 is None:
            raise ValueError("Corrupt stream: MC mode on frame without prev_y")
        mc_dx = eff_dx_1d[mc_idx]
        mc_dy = eff_dy_1d[mc_idx]
        if prev_y_hp is not None:
            hp_1d_u8, stride, plane_size = prev_y_hp
            shifted_u8 = fetch_halfpel_blocks(
                hp_1d_u8, stride, plane_size, mc_idx, nx8, mc_dx, mc_dy, MV_SEARCH_RADIUS
            )
        else:
            shifted_u8 = fetch_halfpel_blocks_direct(
                prev_y_u8, mc_idx, nx8, mc_dx, mc_dy, MV_SEARCH_RADIUS
            )
        rec_blocks[mc_idx] = shifted_u8.astype(np.float32)

    # 3. DICT base means
    dict_all_idx = np.flatnonzero(
        (y8_1d == Y8_DICT_FLAT)
        | (y8_1d == Y8_SCENE_DICT)
        | (y8_1d == Y8_SCENE_S2)
        | (y8_1d == Y8_DICT_S1)
        | (y8_1d == Y8_DICT_S2)
    )
    if dict_all_idx.size > 0:
        rec_means = np.minimum(
            means_q.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0)
        )
        rec_blocks[dict_all_idx] = rec_means[:, None]

    # Pre-map scene IDs across all 4 modes that consume scene_ids
    scene_all_idx = np.flatnonzero(
        (y8_1d == Y8_GLOBAL_RES_S)
        | (y8_1d == Y8_SHIFT_RES_S)
        | (y8_1d == Y8_SCENE_DICT)
        | (y8_1d == Y8_SCENE_S2)
    )
    scene_id_tile = np.zeros(n_y8, dtype=np.uint8)
    if scene_all_idx.size > 0:
        if scene_atoms_rec is None or scene_atoms_rec.shape[0] == 0:
            raise ValueError("Corrupt stream: scene atom mode without scene dictionary")
        scene_id_tile[scene_all_idx] = scene_ids

    # 4. Stage-1 VQ (DICT_S1/S2 and SCENE_DICT/S2)
    stage1_idx = np.flatnonzero(
        (y8_1d == Y8_DICT_S1)
        | (y8_1d == Y8_DICT_S2)
        | (y8_1d == Y8_SCENE_DICT)
        | (y8_1d == Y8_SCENE_S2)
    )
    if stage1_idx.size > 0:
        g1_tile = np.zeros(n_y8, dtype=np.float32)
        g1_tile[stage1_idx] = dequantize_gains(gains1_q, full_lut_y1)

        univ_s1_idx = np.flatnonzero((y8_1d == Y8_DICT_S1) | (y8_1d == Y8_DICT_S2))
        if univ_s1_idx.size > 0:
            rec_blocks[univ_s1_idx] += g1_tile[univ_s1_idx, None] * codebook.y_stage1[ids1]

        scene_dict_idx = np.flatnonzero((y8_1d == Y8_SCENE_DICT) | (y8_1d == Y8_SCENE_S2))
        if scene_dict_idx.size > 0:
            assert scene_atoms_rec is not None
            rec_blocks[scene_dict_idx] += (
                g1_tile[scene_dict_idx, None] * scene_atoms_rec[scene_id_tile[scene_dict_idx]]
            )

    # 5. Residual VQ Stage-2 (GLOBAL_RES_U/S, SHIFT_RES_U/S, SCENE_S2, DICT_S2)
    res_all_idx = np.flatnonzero(
        (y8_1d == Y8_GLOBAL_RES_U)
        | (y8_1d == Y8_GLOBAL_RES_S)
        | (y8_1d == Y8_SHIFT_RES_U)
        | (y8_1d == Y8_SHIFT_RES_S)
        | (y8_1d == Y8_SCENE_S2)
        | (y8_1d == Y8_DICT_S2)
    )
    if res_all_idx.size > 0:
        g2_tile = np.zeros(n_y8, dtype=np.float32)
        g2_tile[res_all_idx] = dequantize_gains(gains2_q, full_lut_y2)

        res_u_idx = np.flatnonzero(
            (y8_1d == Y8_GLOBAL_RES_U)
            | (y8_1d == Y8_SHIFT_RES_U)
            | (y8_1d == Y8_SCENE_S2)
            | (y8_1d == Y8_DICT_S2)
        )
        if res_u_idx.size > 0:
            rec_blocks[res_u_idx] += g2_tile[res_u_idx, None] * codebook.y_stage2[ids2]

        res_s_idx = np.flatnonzero((y8_1d == Y8_GLOBAL_RES_S) | (y8_1d == Y8_SHIFT_RES_S))
        if res_s_idx.size > 0:
            assert scene_atoms_rec is not None
            rec_blocks[res_s_idx] += (
                g2_tile[res_s_idx, None] * scene_atoms_rec[scene_id_tile[res_s_idx]]
            )

    rec_plane_f32 = blocks_to_plane(rec_blocks, ny8, nx8)
    rec_y_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)

    if deblock_enabled:
        rec_y_u8 = deblock_plane_u8(
            rec_y_u8, profile.deblock_thresh_y, profile.deblock_max_delta_y
        )

    return rec_y_u8, eff_has_mv_2d, eff_mv_dx_2d, eff_mv_dy_2d, q16_2d, y8_2d


def reconstruct_chroma_plane_v3(
    ncy: int,
    ncx: int,
    c_modes_1d: np.ndarray,
    cgmv_hp: Tuple[int, int],
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    c_means_q: np.ndarray,
    c_gains_q: np.ndarray,
    c_ids: np.ndarray,
    c_gains2_q: np.ndarray,
    c_ids2: np.ndarray,
    prev_c_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    profile: ProfileConfigV3,
    full_lut_c: np.ndarray,
    deblock_enabled: bool = True,
) -> np.ndarray:
    """Reconstruct a single 4:2:0 chroma plane (Cr or Cb) bit-identically in enc & dec."""
    n_ctiles = ncy * ncx
    rec_blocks = np.empty((n_ctiles, 64), dtype=np.float32)

    hold_idx = np.flatnonzero(c_modes_1d == CMODE3_HOLD)
    if hold_idx.size > 0:
        if prev_c_u8 is None:
            raise ValueError("Corrupt stream: CMODE3_HOLD without prev_c")
        prev_blocks = plane_to_blocks(prev_c_u8)
        rec_blocks[hold_idx] = prev_blocks[hold_idx].astype(np.float32)

    # Combine CMODE3_GLOBAL and CMODE3_SHIFT in a single vectorized half-pel fetch
    glob_mask = c_modes_1d == CMODE3_GLOBAL
    shift_mask = c_modes_1d == CMODE3_SHIFT
    mc_idx = np.flatnonzero(glob_mask | shift_mask)
    if mc_idx.size > 0:
        if prev_c_u8 is None:
            raise ValueError("Corrupt stream: chroma MC mode without prev_c")
        mc_dx = np.where(glob_mask[mc_idx], np.int8(cgmv_hp[0]), cdx_1d[mc_idx])
        mc_dy = np.where(glob_mask[mc_idx], np.int8(cgmv_hp[1]), cdy_1d[mc_idx])
        shifted_u8 = fetch_halfpel_blocks_direct(
            prev_c_u8, mc_idx, ncx, mc_dx, mc_dy, MV_SEARCH_RADIUS
        )
        rec_blocks[mc_idx] = shifted_u8.astype(np.float32)

    dict_all_idx = np.flatnonzero(
        (c_modes_1d == CMODE3_DICT_FLAT)
        | (c_modes_1d == CMODE3_DICT_S1)
        | (c_modes_1d == CMODE3_DICT_S2)
    )
    if dict_all_idx.size > 0:
        rec_means = np.minimum(
            c_means_q.astype(np.float32) * np.float32(profile.q_mean_c), np.float32(255.0)
        )
        rec_blocks[dict_all_idx] = rec_means[:, None]

    dict_s1_idx = np.flatnonzero((c_modes_1d == CMODE3_DICT_S1) | (c_modes_1d == CMODE3_DICT_S2))
    if dict_s1_idx.size > 0:
        gc = dequantize_gains(c_gains_q, full_lut_c)
        rec_blocks[dict_s1_idx] += gc[:, None] * codebook.c_stage1[c_ids]

    dict_s2_idx = np.flatnonzero(c_modes_1d == CMODE3_DICT_S2)
    if dict_s2_idx.size > 0:
        gc2 = dequantize_gains(c_gains2_q, full_lut_c)
        rec_blocks[dict_s2_idx] += gc2[:, None] * codebook.y_stage2[c_ids2]

    rec_plane_f32 = blocks_to_plane(rec_blocks, ncy, ncx)
    rec_c_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)

    if deblock_enabled:
        rec_c_u8 = deblock_plane_u8(
            rec_c_u8, profile.deblock_thresh_c, profile.deblock_max_delta_c
        )
    return rec_c_u8


# ---------------------------------------------------------------------------
# Innovation 2: Bottom-Up Multi-Scale Quadtree RDO Frame Encoder
# ---------------------------------------------------------------------------

def _encode_y_frame_v3(
    cur_y_f32: np.ndarray,
    prev_y_u8: Optional[np.ndarray],
    is_keyframe: bool,
    codebook: UniversalCodebook,
    scene_atoms_rec: Optional[np.ndarray],
    scene_atoms_T: Optional[torch.Tensor],
    profile: ProfileConfigV3,
    pos_lut_y1: np.ndarray,
    full_lut_y1: np.ndarray,
    pos_lut_y2: np.ndarray,
    full_lut_y2: np.ndarray,
    prev_gmv_hp: Tuple[int, int],
) -> Dict[str, Any]:
    """
    Encode one Y plane using GMC + Multi-Scale Quadtree (`32x32 -> 16x16 -> 8x8`)
    bottom-up Lagrangian RDO (`J = SSE/64 + lambda_rdo * bits`), with lossless-grade
    top-down fast-skip on ultra-clean `32x32` / `16x16` blocks for high CPU throughput.
    """
    h_pad, w_pad = cur_y_f32.shape
    ny32, nx32 = h_pad // 32, w_pad // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_q32 = ny32 * nx32
    n_q16 = ny16 * nx16
    n_y8 = ny8 * nx8

    lam = float(profile.lambda_rdo)
    has_scene = (
        scene_atoms_rec is not None
        and scene_atoms_T is not None
        and scene_atoms_rec.shape[0] > 0
    )

    cur_blocks_8 = plane_to_blocks(cur_y_f32)  # (n_y8, 64)
    prev_y_hp: Optional[Tuple[np.ndarray, int, int]] = None

    # Leaf 8x8 candidate buffers
    best_y8_mode = np.full(n_y8, Y8_DICT_FLAT, dtype=np.uint8)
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

    s2_mse_gate = np.float32(12.5 * lam)
    gmv_hp: Tuple[int, int] = (0, 0)

    # Inter-frame Quadtree + GMC path
    if not is_keyframe and prev_y_u8 is not None:
        prev_y_hp = build_halfpel_padded_planes(prev_y_u8, MV_SEARCH_RADIUS)
        hp_1d_u8, stride, plane_size = prev_y_hp
        hp_1d_f32 = hp_1d_u8.astype(np.float32)

        # 1. Estimate frame-level Global Motion Vector (half-pixel)
        gmv_hp = estimate_global_mv_hp(
            cur_y_f32, hp_1d_f32, stride, plane_size, prev_gmv_hp, MV_SEARCH_RADIUS
        )
        gdx_hp, gdy_hp = gmv_hp
        has_gmv = (gdx_hp != 0) or (gdy_hp != 0)

        # 2. Compute HOLD and GLOBAL distortions on all 8x8 tiles (and aggregate to 16x16 & 32x32)
        prev_blocks_8 = plane_to_blocks(prev_y_u8).astype(np.float32)
        diff_hold = cur_blocks_8 - prev_blocks_8
        hold_mse_8 = np.mean(diff_hold * diff_hold, axis=1)
        hold_max_8 = np.max(np.abs(diff_hold), axis=1)
        hold_mse_2d = hold_mse_8.reshape(ny8, nx8)
        hold_max_2d = hold_max_8.reshape(ny8, nx8)

        if has_gmv:
            glob_y_u8 = _fetch_full_frame_halfpel(
                hp_1d_u8, h_pad, w_pad, stride, plane_size, gdx_hp, gdy_hp, MV_SEARCH_RADIUS
            )
            glob_blocks_8 = plane_to_blocks(glob_y_u8).astype(np.float32)
            diff_glob = cur_blocks_8 - glob_blocks_8
            glob_mse_8 = np.mean(diff_glob * diff_glob, axis=1)
            glob_max_8 = np.max(np.abs(diff_glob), axis=1)
        else:
            glob_blocks_8 = prev_blocks_8
            glob_mse_8 = hold_mse_8
            glob_max_8 = hold_max_8
        glob_mse_2d = glob_mse_8.reshape(ny8, nx8)
        glob_max_2d = glob_max_8.reshape(ny8, nx8)

        # Exact additive distortions D = sum of constituent 8x8 tile MSEs (= SSE / 64)
        D16_hold_2d = hold_mse_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
        D16_glob_2d = glob_mse_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
        max16_hold_mse = hold_mse_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
        max16_hold_abs = hold_max_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
        max16_glob_mse = glob_mse_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))
        max16_glob_abs = glob_max_2d.reshape(ny16, 2, nx16, 2).max(axis=(1, 3))

        D32_hold_2d = D16_hold_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
        D32_glob_2d = D16_glob_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
        max32_hold_mse = max16_hold_mse.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
        max32_hold_abs = max16_hold_abs.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
        max32_glob_mse = max16_glob_mse.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))
        max32_glob_abs = max16_glob_abs.reshape(ny32, 2, nx32, 2).max(axis=(1, 3))

        # 3. Top-down fast-skip for ultra-clean 32x32 superblocks (huge CPU win!)
        fast_mse_thresh = 1.6 * lam
        fast_abs_guard = max(12.0, 5.5 * math.sqrt(lam))

        q32_clean_hold = (max32_hold_mse <= fast_mse_thresh) & (max32_hold_abs <= fast_abs_guard)
        if has_gmv:
            q32_clean_glob = (max32_glob_mse <= fast_mse_thresh) & (max32_glob_abs <= fast_abs_guard)
        else:
            q32_clean_glob = np.zeros((ny32, nx32), dtype=bool)
        q32_fast_skip_2d = q32_clean_hold | q32_clean_glob

        # 4. Local 32x32 motion search on non-fast-skipped superblocks
        q32_active_idx = np.flatnonzero(~q32_fast_skip_2d.ravel())
        q32_mv_dx_grid = np.zeros(n_q32, dtype=np.int8)
        q32_mv_dy_grid = np.zeros(n_q32, dtype=np.int8)
        D32_shift_grid = np.full(n_q32, np.inf, dtype=np.float32)
        bits32_shift_grid = np.full(n_q32, BITS_Q32_SHIFT, dtype=np.float32)

        if q32_active_idx.size > 0:
            cur_blocks_32 = _plane_to_blocks_sz(cur_y_f32, 32)
            s32_dx, s32_dy, s32_D, s32_bits = _search_block_motion_v3(
                cur_blocks_f32=cur_blocks_32[q32_active_idx],
                block_indices=q32_active_idx,
                ny_blk=ny32,
                nx_blk=nx32,
                block_sz=32,
                hp_1d_f32=hp_1d_f32,
                stride=stride,
                plane_size=plane_size,
                gmv_hp=gmv_hp,
                lambda_rdo=lam,
                bits_pred=BITS_Q32_SHIFT_PRED,
                bits_near=BITS_Q32_SHIFT_NEAR,
                bits_base=BITS_Q32_SHIFT,
                radius=MV_SEARCH_RADIUS,
            )
            q32_mv_dx_grid[q32_active_idx] = s32_dx
            q32_mv_dy_grid[q32_active_idx] = s32_dy
            D32_shift_grid[q32_active_idx] = s32_D
            bits32_shift_grid[q32_active_idx] = s32_bits

        # Also skip 16x16 & 8x8 inside 32x32 superblocks already ultra-clean under Q32_SHIFT!
        q32_shift_clean_2d = D32_shift_grid.reshape(ny32, nx32) <= np.float32(16.0 * 1.4 * lam)
        q32_skip_children_2d = q32_fast_skip_2d | q32_shift_clean_2d

        # 5. Local 16x16 motion search on non-skipped 16x16 blocks (seeded by parent 32x32 MV!)
        q32_skip_at_16 = np.repeat(np.repeat(q32_skip_children_2d, 2, axis=0), 2, axis=1)
        q16_clean_hold = (max16_hold_mse <= fast_mse_thresh) & (max16_hold_abs <= fast_abs_guard)
        if has_gmv:
            q16_clean_glob = (max16_glob_mse <= fast_mse_thresh) & (max16_glob_abs <= fast_abs_guard)
        else:
            q16_clean_glob = np.zeros((ny16, nx16), dtype=bool)
        q16_fast_skip_2d = q32_skip_at_16 | q16_clean_hold | q16_clean_glob

        q16_active_idx = np.flatnonzero(~q16_fast_skip_2d.ravel())
        q16_mv_dx_grid = np.zeros(n_q16, dtype=np.int8)
        q16_mv_dy_grid = np.zeros(n_q16, dtype=np.int8)
        D16_shift_grid = np.full(n_q16, np.inf, dtype=np.float32)
        bits16_shift_grid = np.full(n_q16, BITS_Q16_SHIFT, dtype=np.float32)

        if q16_active_idx.size > 0:
            cur_blocks_16 = _plane_to_blocks_sz(cur_y_f32, 16)
            p32_dx_at_16 = np.repeat(np.repeat(q32_mv_dx_grid.reshape(ny32, nx32), 2, axis=0), 2, axis=1).ravel()
            p32_dy_at_16 = np.repeat(np.repeat(q32_mv_dy_grid.reshape(ny32, nx32), 2, axis=0), 2, axis=1).ravel()
            s16_dx, s16_dy, s16_D, s16_bits = _search_block_motion_v3(
                cur_blocks_f32=cur_blocks_16[q16_active_idx],
                block_indices=q16_active_idx,
                ny_blk=ny16,
                nx_blk=nx16,
                block_sz=16,
                hp_1d_f32=hp_1d_f32,
                stride=stride,
                plane_size=plane_size,
                gmv_hp=gmv_hp,
                lambda_rdo=lam,
                bits_pred=BITS_Q16_SHIFT_PRED,
                bits_near=BITS_Q16_SHIFT_NEAR,
                bits_base=BITS_Q16_SHIFT,
                seed_dx_hp=p32_dx_at_16[q16_active_idx],
                seed_dy_hp=p32_dy_at_16[q16_active_idx],
                radius=MV_SEARCH_RADIUS,
            )
            q16_mv_dx_grid[q16_active_idx] = s16_dx
            q16_mv_dy_grid[q16_active_idx] = s16_dy
            D16_shift_grid[q16_active_idx] = s16_D
            bits16_shift_grid[q16_active_idx] = s16_bits

        # Also skip 8x8 leaf search inside 16x16 blocks already ultra-clean under Q16_SHIFT!
        q16_shift_clean_2d = (D16_shift_grid.reshape(ny16, nx16) <= np.float32(4.0 * 1.4 * lam))
        q16_skip_leaves_2d = q16_fast_skip_2d | q16_shift_clean_2d

        # 6. Leaf 8x8 RDO evaluation (ONLY inside non-skipped 16x16 blocks!)
        best_y8_mode[:] = Y8_HOLD
        best_y8_mse[:] = hold_mse_8
        best_y8_cost[:] = hold_mse_8 + np.float32(lam * BITS_Y8_HOLD)

        if has_gmv:
            g_cost_8 = glob_mse_8 + np.float32(lam * BITS_Y8_GLOBAL)
            win_g = g_cost_8 < best_y8_cost
            if np.any(win_g):
                best_y8_mode[win_g] = Y8_GLOBAL
                best_y8_mse[win_g] = glob_mse_8[win_g]
                best_y8_cost[win_g] = g_cost_8[win_g]

        leaf_skip_mask_8 = np.repeat(np.repeat(q16_skip_leaves_2d, 2, axis=0), 2, axis=1).ravel()
        # Individual 8x8 tile fast-skip if HOLD or GLOBAL already ultra-clean
        tile_clean_8 = (
            ((hold_mse_8 <= fast_mse_thresh) & (hold_max_8 <= fast_abs_guard))
            | (has_gmv & (glob_mse_8 <= fast_mse_thresh) & (glob_max_8 <= fast_abs_guard))
        )
        active_y8_idx = np.flatnonzero((~leaf_skip_mask_8) & (~tile_clean_8))

        if active_y8_idx.size > 0:
            # 6a. Y8_GLOBAL_RES_S (Scene Dict 1-byte residual on GMC! 0 MV bits!)
            if profile.enable_shift_res and has_scene:
                assert scene_atoms_rec is not None and scene_atoms_T is not None
                grs_elig = (
                    (best_y8_mse[active_y8_idx] > s2_mse_gate)
                    & (best_y8_cost[active_y8_idx] > np.float32(lam * BITS_Y8_GLOBAL_RES_S))
                    & (glob_mse_8[active_y8_idx] < best_y8_mse[active_y8_idx] * 2.5 + 120.0)
                )
                grs_pos = np.flatnonzero(grs_elig)
                if grs_pos.size > 0:
                    grs_tiles = active_y8_idx[grs_pos]
                    grs_res = cur_blocks_8[grs_tiles] - glob_blocks_8[grs_tiles]
                    grs_ids_u16, grs_g_f = vq_signed_search(grs_res, scene_atoms_T)
                    grs_ids_u8 = grs_ids_u16.astype(np.uint8)
                    grs_g_q = quantize_gains(grs_g_f, pos_lut_y2)
                    grs_g_rec = dequantize_gains(grs_g_q, full_lut_y2)
                    grs_err = grs_res - grs_g_rec[:, None] * scene_atoms_rec[grs_ids_u8]
                    grs_mse = np.mean(grs_err * grs_err, axis=1)
                    grs_cost = grs_mse + np.float32(lam * BITS_Y8_GLOBAL_RES_S)
                    grs_cost = np.where(grs_g_q != 0, grs_cost, np.float32(np.inf))

                    win_grs = grs_cost < best_y8_cost[grs_tiles]
                    if np.any(win_grs):
                        wt = grs_tiles[win_grs]
                        best_y8_mode[wt] = Y8_GLOBAL_RES_S
                        best_y8_cost[wt] = grs_cost[win_grs]
                        best_y8_mse[wt] = grs_mse[win_grs]
                        gains2_all[wt] = grs_g_q[win_grs]
                        scene_ids_all[wt] = grs_ids_u8[win_grs]

            # 6b. Y8_GLOBAL_RES_U (Universal y_stage2 residual on GMC! 0 MV bits!)
            if profile.enable_shift_res:
                gru_elig = (
                    (best_y8_mse[active_y8_idx] > s2_mse_gate)
                    & (best_y8_cost[active_y8_idx] > np.float32(lam * BITS_Y8_GLOBAL_RES_U))
                    & (glob_mse_8[active_y8_idx] < best_y8_mse[active_y8_idx] * 2.5 + 120.0)
                )
                gru_pos = np.flatnonzero(gru_elig)
                if gru_pos.size > 0:
                    gru_tiles = active_y8_idx[gru_pos]
                    gru_res = cur_blocks_8[gru_tiles] - glob_blocks_8[gru_tiles]
                    gru_ids, gru_g_f = vq_signed_search(gru_res, codebook.y_stage2_T)
                    gru_g_q = quantize_gains(gru_g_f, pos_lut_y2)
                    gru_g_rec = dequantize_gains(gru_g_q, full_lut_y2)
                    gru_err = gru_res - gru_g_rec[:, None] * codebook.y_stage2[gru_ids]
                    gru_mse = np.mean(gru_err * gru_err, axis=1)
                    gru_cost = gru_mse + np.float32(lam * BITS_Y8_GLOBAL_RES_U)
                    gru_cost = np.where(gru_g_q != 0, gru_cost, np.float32(np.inf))

                    win_gru = gru_cost < best_y8_cost[gru_tiles]
                    if np.any(win_gru):
                        wt = gru_tiles[win_gru]
                        best_y8_mode[wt] = Y8_GLOBAL_RES_U
                        best_y8_cost[wt] = gru_cost[win_gru]
                        best_y8_mse[wt] = gru_mse[win_gru]
                        gains2_all[wt] = gru_g_q[win_gru]
                        ids2_all[wt] = gru_ids[win_gru]

            # 6c. Y8_SHIFT (local 8x8 half-pixel MV, seeded by parent 16x16 MV!)
            shift_cand_idx = active_y8_idx[
                best_y8_cost[active_y8_idx] > np.float32(lam * BITS_Y8_SHIFT_PRED)
            ]
            if shift_cand_idx.size > 0:
                p16_dx_at_8 = np.repeat(
                    np.repeat(q16_mv_dx_grid.reshape(ny16, nx16), 2, axis=0), 2, axis=1
                ).ravel()
                p16_dy_at_8 = np.repeat(
                    np.repeat(q16_mv_dy_grid.reshape(ny16, nx16), 2, axis=0), 2, axis=1
                ).ravel()

                s8_dx, s8_dy, s8_mse, s8_bits = _search_block_motion_v3(
                    cur_blocks_f32=cur_blocks_8[shift_cand_idx],
                    block_indices=shift_cand_idx,
                    ny_blk=ny8,
                    nx_blk=nx8,
                    block_sz=8,
                    hp_1d_f32=hp_1d_f32,
                    stride=stride,
                    plane_size=plane_size,
                    gmv_hp=gmv_hp,
                    lambda_rdo=lam,
                    bits_pred=BITS_Y8_SHIFT_PRED,
                    bits_near=BITS_Y8_SHIFT_NEAR,
                    bits_base=BITS_Y8_SHIFT,
                    seed_dx_hp=p16_dx_at_8[shift_cand_idx],
                    seed_dy_hp=p16_dy_at_8[shift_cand_idx],
                    radius=MV_SEARCH_RADIUS,
                )
                s8_cost = s8_mse + np.float32(lam) * s8_bits
                win_s8 = s8_cost < best_y8_cost[shift_cand_idx]
                if np.any(win_s8):
                    wt = shift_cand_idx[win_s8]
                    best_y8_mode[wt] = Y8_SHIFT
                    best_y8_cost[wt] = s8_cost[win_s8]
                    best_y8_mse[wt] = s8_mse[win_s8]
                    y8_mv_dx_all[wt] = s8_dx[win_s8]
                    y8_mv_dy_all[wt] = s8_dy[win_s8]

                # 6d. Y8_SHIFT_RES_S & Y8_SHIFT_RES_U
                if profile.enable_shift_res:
                    sr_base_elig = (
                        np.isfinite(s8_mse)
                        & (best_y8_mse[shift_cand_idx] > s2_mse_gate)
                        & (s8_mse < best_y8_mse[shift_cand_idx] * 2.5 + 90.0)
                    )
                    # First try 1-byte scene residual (cheaper!)
                    if has_scene:
                        assert scene_atoms_rec is not None and scene_atoms_T is not None
                        srs_min_cost = np.float32(lam) * (
                            s8_bits + np.float32(BITS_Y8_SHIFT_RES_S_EXTRA)
                        )
                        srs_pos = np.flatnonzero(
                            sr_base_elig & (best_y8_cost[shift_cand_idx] > srs_min_cost)
                        )
                        if srs_pos.size > 0:
                            srs_tiles = shift_cand_idx[srs_pos]
                            srs_pred = fetch_halfpel_blocks(
                                hp_1d_u8, stride, plane_size, srs_tiles, nx8,
                                s8_dx[srs_pos], s8_dy[srs_pos], MV_SEARCH_RADIUS,
                            ).astype(np.float32)
                            srs_res = cur_blocks_8[srs_tiles] - srs_pred
                            srs_ids_u16, srs_g_f = vq_signed_search(srs_res, scene_atoms_T)
                            srs_ids_u8 = srs_ids_u16.astype(np.uint8)
                            srs_g_q = quantize_gains(srs_g_f, pos_lut_y2)
                            srs_g_rec = dequantize_gains(srs_g_q, full_lut_y2)
                            srs_err = srs_res - srs_g_rec[:, None] * scene_atoms_rec[srs_ids_u8]
                            srs_mse = np.mean(srs_err * srs_err, axis=1)
                            srs_cost = srs_mse + np.float32(lam) * (
                                s8_bits[srs_pos] + np.float32(BITS_Y8_SHIFT_RES_S_EXTRA)
                            )
                            srs_cost = np.where(srs_g_q != 0, srs_cost, np.float32(np.inf))

                            win_srs = srs_cost < best_y8_cost[srs_tiles]
                            if np.any(win_srs):
                                wt = srs_tiles[win_srs]
                                wpos = srs_pos[win_srs]
                                best_y8_mode[wt] = Y8_SHIFT_RES_S
                                best_y8_cost[wt] = srs_cost[win_srs]
                                best_y8_mse[wt] = srs_mse[win_srs]
                                y8_mv_dx_all[wt] = s8_dx[wpos]
                                y8_mv_dy_all[wt] = s8_dy[wpos]
                                gains2_all[wt] = srs_g_q[win_srs]
                                scene_ids_all[wt] = srs_ids_u8[win_srs]

                    # Then try Universal y_stage2 residual
                    sru_min_cost = np.float32(lam) * (
                        s8_bits + np.float32(BITS_Y8_SHIFT_RES_U_EXTRA)
                    )
                    sru_pos = np.flatnonzero(
                        sr_base_elig & (best_y8_cost[shift_cand_idx] > sru_min_cost)
                    )
                    if sru_pos.size > 0:
                        sru_tiles = shift_cand_idx[sru_pos]
                        sru_pred = fetch_halfpel_blocks(
                            hp_1d_u8, stride, plane_size, sru_tiles, nx8,
                            s8_dx[sru_pos], s8_dy[sru_pos], MV_SEARCH_RADIUS,
                        ).astype(np.float32)
                        sru_res = cur_blocks_8[sru_tiles] - sru_pred
                        sru_ids, sru_g_f = vq_signed_search(sru_res, codebook.y_stage2_T)
                        sru_g_q = quantize_gains(sru_g_f, pos_lut_y2)
                        sru_g_rec = dequantize_gains(sru_g_q, full_lut_y2)
                        sru_err = sru_res - sru_g_rec[:, None] * codebook.y_stage2[sru_ids]
                        sru_mse = np.mean(sru_err * sru_err, axis=1)
                        sru_cost = sru_mse + np.float32(lam) * (
                            s8_bits[sru_pos] + np.float32(BITS_Y8_SHIFT_RES_U_EXTRA)
                        )
                        sru_cost = np.where(sru_g_q != 0, sru_cost, np.float32(np.inf))

                        win_sru = sru_cost < best_y8_cost[sru_tiles]
                        if np.any(win_sru):
                            wt = sru_tiles[win_sru]
                            wpos = sru_pos[win_sru]
                            best_y8_mode[wt] = Y8_SHIFT_RES_U
                            best_y8_cost[wt] = sru_cost[win_sru]
                            best_y8_mse[wt] = sru_mse[win_sru]
                            y8_mv_dx_all[wt] = s8_dx[wpos]
                            y8_mv_dy_all[wt] = s8_dy[wpos]
                            gains2_all[wt] = sru_g_q[win_sru]
                            ids2_all[wt] = sru_ids[win_sru]
    else:
        # Keyframe: all 8x8 tiles are active intra leaves
        active_y8_idx = np.arange(n_y8, dtype=np.int64)

    # --- Step 7: Intra DICT modes on remaining active 8x8 leaves ---
    dict_cand_idx = active_y8_idx[best_y8_cost[active_y8_idx] > np.float32(lam * BITS_Y8_DICT_FLAT)]
    if dict_cand_idx.size > 0:
        d_blocks = cur_blocks_8[dict_cand_idx]
        max_mean_q = min(255, int(math.ceil(255.0 / profile.q_mean_y)))
        d_mean_q = np.clip(
            np.rint(np.mean(d_blocks, axis=1) / profile.q_mean_y), 0, max_mean_q
        ).astype(np.uint8)
        means_q_all[dict_cand_idx] = d_mean_q

        rec_mean = np.minimum(
            d_mean_q.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0)
        )
        centered = d_blocks - rec_mean[:, None]
        flat_mse = np.mean(centered * centered, axis=1)
        flat_cost = flat_mse + np.float32(lam * BITS_Y8_DICT_FLAT)

        win_f = flat_cost < best_y8_cost[dict_cand_idx]
        if np.any(win_f):
            wt = dict_cand_idx[win_f]
            best_y8_mode[wt] = Y8_DICT_FLAT
            best_y8_cost[wt] = flat_cost[win_f]
            best_y8_mse[wt] = flat_mse[win_f]

        # Y8_SCENE_DICT
        sc_tiles = np.empty(0, dtype=np.int64)
        sc_g_q = np.empty(0, dtype=np.int8)
        sc_ids_u8 = np.empty(0, dtype=np.uint8)
        sc_rec = np.empty((0, 64), dtype=np.float32)

        if has_scene:
            assert scene_atoms_rec is not None and scene_atoms_T is not None
            sc_cand_pos = np.flatnonzero(
                best_y8_cost[dict_cand_idx] > np.float32(lam * BITS_Y8_SCENE_DICT)
            )
            if sc_cand_pos.size > 0:
                sc_tiles = dict_cand_idx[sc_cand_pos]
                sc_ids_u16, sc_g_f = vq_signed_search(centered[sc_cand_pos], scene_atoms_T)
                sc_ids_u8 = sc_ids_u16.astype(np.uint8)
                sc_g_q = quantize_gains(sc_g_f, pos_lut_y1)
                sc_g_rec = dequantize_gains(sc_g_q, full_lut_y1)
                sc_rec = rec_mean[sc_cand_pos, None] + sc_g_rec[:, None] * scene_atoms_rec[sc_ids_u8]
                sc_err = cur_blocks_8[sc_tiles] - sc_rec
                sc_mse = np.mean(sc_err * sc_err, axis=1)
                sc_cost = sc_mse + np.float32(lam * BITS_Y8_SCENE_DICT)
                sc_cost = np.where(sc_g_q != 0, sc_cost, np.float32(np.inf))

                win_sc = sc_cost < best_y8_cost[sc_tiles]
                if np.any(win_sc):
                    wt = sc_tiles[win_sc]
                    best_y8_mode[wt] = Y8_SCENE_DICT
                    best_y8_cost[wt] = sc_cost[win_sc]
                    best_y8_mse[wt] = sc_mse[win_sc]
                    gains1_all[wt] = sc_g_q[win_sc]
                    scene_ids_all[wt] = sc_ids_u8[win_sc]

        # Y8_DICT_S1 (Universal 4096)
        u_cand_pos = np.flatnonzero(
            best_y8_cost[dict_cand_idx] > np.float32(lam * BITS_Y8_DICT_S1)
        )
        u_tiles = np.empty(0, dtype=np.int64)
        u_g_q = np.empty(0, dtype=np.int8)
        u_ids = np.empty(0, dtype=np.uint16)
        u_rec = np.empty((0, 64), dtype=np.float32)

        if u_cand_pos.size > 0:
            u_tiles = dict_cand_idx[u_cand_pos]
            u_ids, u_g_f = vq_signed_search(centered[u_cand_pos], codebook.y_stage1_T)
            u_g_q = quantize_gains(u_g_f, pos_lut_y1)
            u_g_rec = dequantize_gains(u_g_q, full_lut_y1)
            u_rec = rec_mean[u_cand_pos, None] + u_g_rec[:, None] * codebook.y_stage1[u_ids]
            u_err = cur_blocks_8[u_tiles] - u_rec
            u_mse = np.mean(u_err * u_err, axis=1)
            u_cost = u_mse + np.float32(lam * BITS_Y8_DICT_S1)
            u_cost = np.where(u_g_q != 0, u_cost, np.float32(np.inf))

            win_u = u_cost < best_y8_cost[u_tiles]
            if np.any(win_u):
                wt = u_tiles[win_u]
                best_y8_mode[wt] = Y8_DICT_S1
                best_y8_cost[wt] = u_cost[win_u]
                best_y8_mse[wt] = u_mse[win_u]
                gains1_all[wt] = u_g_q[win_u]
                ids1_all[wt] = u_ids[win_u]

        # Stage-2 RVQ: Y8_SCENE_S2 and Y8_DICT_S2
        if profile.enable_rvq2 and has_scene and sc_tiles.size > 0:
            ss2_pos = np.flatnonzero(
                (sc_g_q != 0)
                & (best_y8_mse[sc_tiles] > s2_mse_gate)
                & (best_y8_cost[sc_tiles] > np.float32(lam * BITS_Y8_SCENE_S2))
            )
            if ss2_pos.size > 0:
                ss2_tiles = sc_tiles[ss2_pos]
                ss2_res = cur_blocks_8[ss2_tiles] - sc_rec[ss2_pos]
                ss2_ids, ss2_g_f = vq_signed_search(ss2_res, codebook.y_stage2_T)
                ss2_g_q = quantize_gains(ss2_g_f, pos_lut_y2)
                ss2_g_rec = dequantize_gains(ss2_g_q, full_lut_y2)
                ss2_err = ss2_res - ss2_g_rec[:, None] * codebook.y_stage2[ss2_ids]
                ss2_mse = np.mean(ss2_err * ss2_err, axis=1)
                ss2_cost = ss2_mse + np.float32(lam * BITS_Y8_SCENE_S2)
                ss2_cost = np.where(ss2_g_q != 0, ss2_cost, np.float32(np.inf))

                win_ss2 = ss2_cost < best_y8_cost[ss2_tiles]
                if np.any(win_ss2):
                    wt = ss2_tiles[win_ss2]
                    wpos = ss2_pos[win_ss2]
                    best_y8_mode[wt] = Y8_SCENE_S2
                    best_y8_cost[wt] = ss2_cost[win_ss2]
                    best_y8_mse[wt] = ss2_mse[win_ss2]
                    gains1_all[wt] = sc_g_q[wpos]
                    scene_ids_all[wt] = sc_ids_u8[wpos]
                    gains2_all[wt] = ss2_g_q[win_ss2]
                    ids2_all[wt] = ss2_ids[win_ss2]

        if profile.enable_rvq2 and u_tiles.size > 0:
            ds2_pos = np.flatnonzero(
                (u_g_q != 0)
                & (best_y8_mse[u_tiles] > s2_mse_gate)
                & (best_y8_cost[u_tiles] > np.float32(lam * BITS_Y8_DICT_S2))
            )
            if ds2_pos.size > 0:
                ds2_tiles = u_tiles[ds2_pos]
                ds2_res = cur_blocks_8[ds2_tiles] - u_rec[ds2_pos]
                ds2_ids, ds2_g_f = vq_signed_search(ds2_res, codebook.y_stage2_T)
                ds2_g_q = quantize_gains(ds2_g_f, pos_lut_y2)
                ds2_g_rec = dequantize_gains(ds2_g_q, full_lut_y2)
                ds2_err = ds2_res - ds2_g_rec[:, None] * codebook.y_stage2[ds2_ids]
                ds2_mse = np.mean(ds2_err * ds2_err, axis=1)
                ds2_cost = ds2_mse + np.float32(lam * BITS_Y8_DICT_S2)
                ds2_cost = np.where(ds2_g_q != 0, ds2_cost, np.float32(np.inf))

                win_ds2 = ds2_cost < best_y8_cost[ds2_tiles]
                if np.any(win_ds2):
                    wt = ds2_tiles[win_ds2]
                    wpos = ds2_pos[win_ds2]
                    best_y8_mode[wt] = Y8_DICT_S2
                    best_y8_cost[wt] = ds2_cost[win_ds2]
                    best_y8_mse[wt] = ds2_mse[win_ds2]
                    gains1_all[wt] = u_g_q[wpos]
                    ids1_all[wt] = u_ids[wpos]
                    gains2_all[wt] = ds2_g_q[win_ds2]
                    ids2_all[wt] = ds2_ids[win_ds2]

    # --- Step 8: Bottom-Up Quadtree RDO Decision (8x8 -> 16x16 -> 32x32) ---
    if not is_keyframe and prev_y_u8 is not None:
        # Level 16x16: compare Q16_HOLD / Q16_GLOBAL / Q16_SHIFT vs sum(4 x J_8) + split_16
        J8_2d = best_y8_cost.reshape(ny8, nx8)
        sum4_J8 = J8_2d.reshape(ny16, 2, nx16, 2).sum(axis=(1, 3))
        J16_split = sum4_J8 + np.float32(lam * BITS_Q16_SPLIT)
        # Blocks whose leaves were skipped must NOT pick Q16_SPLIT
        J16_split = np.where(q16_skip_leaves_2d, np.float32(np.inf), J16_split)

        J16_hold = D16_hold_2d + np.float32(lam * BITS_Q16_HOLD)
        if has_gmv:
            J16_glob = D16_glob_2d + np.float32(lam * BITS_Q16_GLOBAL)
        else:
            J16_glob = np.full((ny16, nx16), np.inf, dtype=np.float32)
        J16_shift = D16_shift_grid.reshape(ny16, nx16) + np.float32(lam) * bits16_shift_grid.reshape(ny16, nx16)

        stack16 = np.stack([J16_hold, J16_glob, J16_shift, J16_split], axis=0)  # (4, ny16, nx16)
        q16_mode_2d = np.argmin(stack16, axis=0).astype(np.uint8)
        best_J16_2d = np.min(stack16, axis=0)

        # Level 32x32: compare Q32_HOLD / Q32_GLOBAL / Q32_SHIFT vs sum(4 x J_16) + split_32
        sum4_J16 = best_J16_2d.reshape(ny32, 2, nx32, 2).sum(axis=(1, 3))
        J32_split = sum4_J16 + np.float32(lam * BITS_Q32_SPLIT)
        J32_split = np.where(q32_skip_children_2d, np.float32(np.inf), J32_split)

        J32_hold = D32_hold_2d + np.float32(lam * BITS_Q32_HOLD)
        if has_gmv:
            J32_glob = D32_glob_2d + np.float32(lam * BITS_Q32_GLOBAL)
        else:
            J32_glob = np.full((ny32, nx32), np.inf, dtype=np.float32)
        J32_shift = D32_shift_grid.reshape(ny32, nx32) + np.float32(lam) * bits32_shift_grid.reshape(ny32, nx32)

        stack32 = np.stack([J32_hold, J32_glob, J32_shift, J32_split], axis=0)  # (4, ny32, nx32)
        q32_mode_2d = np.argmin(stack32, axis=0).astype(np.uint8)
    else:
        # Keyframe: all superblocks split -> all 16x16 split -> 8x8 intra leaves
        q32_mode_2d = np.full((ny32, nx32), Q32_SPLIT, dtype=np.uint8)
        q16_mode_2d = np.full((ny16, nx16), Q16_SPLIT, dtype=np.uint8)
        q32_mv_dx_grid = np.zeros(n_q32, dtype=np.int8)
        q32_mv_dy_grid = np.zeros(n_q32, dtype=np.int8)
        q16_mv_dx_grid = np.zeros(n_q16, dtype=np.int8)
        q16_mv_dy_grid = np.zeros(n_q16, dtype=np.int8)

    # --- Step 9: Pack ONLY active surviving symbols from winning Quadtree ---
    q32_modes_1d = q32_mode_2d.ravel()
    split32_at_16 = np.repeat(np.repeat(q32_mode_2d == Q32_SPLIT, 2, axis=0), 2, axis=1)
    q16_active_2d = np.where(split32_at_16, q16_mode_2d, np.uint8(255))
    q16_modes_emitted = q16_mode_2d[split32_at_16]

    split16_at_8 = np.repeat(np.repeat(q16_active_2d == Q16_SPLIT, 2, axis=0), 2, axis=1)
    y8_mode_2d_full = best_y8_mode.reshape(ny8, nx8)
    y8_active_2d = np.where(split16_at_8, y8_mode_2d_full, np.uint8(255))
    y8_modes_emitted = y8_mode_2d_full[split16_at_8]

    y8_active_1d = y8_active_2d.ravel()

    # Local MVs in deterministic order: [Q32_SHIFT, Q16_SHIFT, Y8_SHIFT*]
    q32_s_mask = q32_modes_1d == Q32_SHIFT
    q16_s_mask = q16_active_2d.ravel() == Q16_SHIFT
    y8_s_mask = (
        (y8_active_1d == Y8_SHIFT)
        | (y8_active_1d == Y8_SHIFT_RES_U)
        | (y8_active_1d == Y8_SHIFT_RES_S)
    )

    f_local_mv_dx = np.concatenate(
        [q32_mv_dx_grid[q32_s_mask], q16_mv_dx_grid[q16_s_mask], y8_mv_dx_all[y8_s_mask]]
    )
    f_local_mv_dy = np.concatenate(
        [q32_mv_dy_grid[q32_s_mask], q16_mv_dy_grid[q16_s_mask], y8_mv_dy_all[y8_s_mask]]
    )

    # Relative MVs vs Global MV for compact level-grouped sparse-transposed coding
    gdx_i, gdy_i = int(gmv_hp[0]), int(gmv_hp[1])
    q32_rmv = np.zeros((n_q32, 2), dtype=np.int8)
    if np.any(q32_s_mask):
        q32_rmv[q32_s_mask, 0] = (q32_mv_dx_grid[q32_s_mask].astype(np.int16) - gdx_i).astype(np.int8)
        q32_rmv[q32_s_mask, 1] = (q32_mv_dy_grid[q32_s_mask].astype(np.int16) - gdy_i).astype(np.int8)
    q16_rmv = np.zeros((n_q16, 2), dtype=np.int8)
    if np.any(q16_s_mask):
        q16_rmv[q16_s_mask, 0] = (q16_mv_dx_grid[q16_s_mask].astype(np.int16) - gdx_i).astype(np.int8)
        q16_rmv[q16_s_mask, 1] = (q16_mv_dy_grid[q16_s_mask].astype(np.int16) - gdy_i).astype(np.int8)
    y8_rmv = np.zeros((n_y8, 2), dtype=np.int8)
    if np.any(y8_s_mask):
        y8_rmv[y8_s_mask, 0] = (y8_mv_dx_all[y8_s_mask].astype(np.int16) - gdx_i).astype(np.int8)
        y8_rmv[y8_s_mask, 1] = (y8_mv_dy_all[y8_s_mask].astype(np.int16) - gdy_i).astype(np.int8)

    dict_all_mask = (
        (y8_active_1d == Y8_DICT_FLAT)
        | (y8_active_1d == Y8_SCENE_DICT)
        | (y8_active_1d == Y8_SCENE_S2)
        | (y8_active_1d == Y8_DICT_S1)
        | (y8_active_1d == Y8_DICT_S2)
    )
    stage1_gain_mask = (
        (y8_active_1d == Y8_DICT_S1)
        | (y8_active_1d == Y8_DICT_S2)
        | (y8_active_1d == Y8_SCENE_DICT)
        | (y8_active_1d == Y8_SCENE_S2)
    )
    univ_s1_mask = (y8_active_1d == Y8_DICT_S1) | (y8_active_1d == Y8_DICT_S2)
    scene_all_mask = (
        (y8_active_1d == Y8_GLOBAL_RES_S)
        | (y8_active_1d == Y8_SHIFT_RES_S)
        | (y8_active_1d == Y8_SCENE_DICT)
        | (y8_active_1d == Y8_SCENE_S2)
    )
    res_all_mask = (
        (y8_active_1d == Y8_GLOBAL_RES_U)
        | (y8_active_1d == Y8_GLOBAL_RES_S)
        | (y8_active_1d == Y8_SHIFT_RES_U)
        | (y8_active_1d == Y8_SHIFT_RES_S)
        | (y8_active_1d == Y8_SCENE_S2)
        | (y8_active_1d == Y8_DICT_S2)
    )
    res_u_mask = (
        (y8_active_1d == Y8_GLOBAL_RES_U)
        | (y8_active_1d == Y8_SHIFT_RES_U)
        | (y8_active_1d == Y8_SCENE_S2)
        | (y8_active_1d == Y8_DICT_S2)
    )

    f_means_y = means_q_all[dict_all_mask]
    f_gains1 = gains1_all[stage1_gain_mask]
    f_ids1 = ids1_all[univ_s1_mask]
    f_scene_ids = scene_ids_all[scene_all_mask]
    f_gains2 = gains2_all[res_all_mask]
    f_ids2 = ids2_all[res_u_mask]

    # Reconstruct via the EXACT SAME shared function the decoder calls -> 100% ZERO DRIFT!
    rec_y_u8, eff_has_mv_2d, eff_mv_dx_2d, eff_mv_dy_2d, _, _ = reconstruct_y_plane_v3(
        ny32=ny32,
        nx32=nx32,
        gmv_hp=gmv_hp,
        q32_modes_1d=q32_modes_1d,
        q16_modes_emitted=q16_modes_emitted,
        y8_modes_emitted=y8_modes_emitted,
        local_mv_dx_hp=f_local_mv_dx,
        local_mv_dy_hp=f_local_mv_dy,
        means_q=f_means_y,
        gains1_q=f_gains1,
        ids1=f_ids1,
        scene_ids=f_scene_ids,
        gains2_q=f_gains2,
        ids2=f_ids2,
        prev_y_u8=prev_y_u8,
        prev_y_hp=prev_y_hp,
        codebook=codebook,
        scene_atoms_rec=scene_atoms_rec,
        profile=profile,
        full_lut_y1=full_lut_y1,
        full_lut_y2=full_lut_y2,
        deblock_enabled=profile.deblock_enabled,
    )

    return {
        "gmv_hp": gmv_hp,
        "q32_modes_1d": q32_modes_1d,
        "q16_active_1d": q16_active_2d.ravel(),
        "y8_active_1d": y8_active_1d,
        "q32_rmv": q32_rmv,
        "q16_rmv": q16_rmv,
        "y8_rmv": y8_rmv,
        "means_y": f_means_y,
        "gains1": f_gains1,
        "ids1": f_ids1,
        "scene_ids": f_scene_ids,
        "gains2": f_gains2,
        "ids2": f_ids2,
        "rec_y_u8": rec_y_u8,
        "eff_has_mv_2d": eff_has_mv_2d,
        "eff_mv_dx_2d": eff_mv_dx_2d,
        "eff_mv_dy_2d": eff_mv_dy_2d,
    }


def _encode_chroma_plane_v3(
    cur_c_f32: np.ndarray,
    prev_c_u8: Optional[np.ndarray],
    is_keyframe: bool,
    cgmv_hp: Tuple[int, int],
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    codebook: UniversalCodebook,
    profile: ProfileConfigV3,
    pos_lut_c: np.ndarray,
    full_lut_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode 4:2:0 chroma plane using RDO across HOLD / FREE-GLOBAL / FREE-SHIFT / DICT."""
    ch, cw = cur_c_f32.shape
    ncy, ncx = ch // 8, cw // 8
    n_ctiles = ncy * ncx
    lam_c = float(profile.lambda_rdo * profile.lambda_chroma_scale)

    cur_blocks = plane_to_blocks(cur_c_f32)
    c_modes = np.full(n_ctiles, CMODE3_DICT_FLAT, dtype=np.uint8)
    best_cost = np.full(n_ctiles, np.inf, dtype=np.float32)
    best_mse = np.full(n_ctiles, np.inf, dtype=np.float32)

    cgdx, cgdy = int(cgmv_hp[0]), int(cgmv_hp[1])
    has_cgmv = (cgdx != 0) or (cgdy != 0)

    if not is_keyframe and prev_c_u8 is not None:
        prev_blocks = plane_to_blocks(prev_c_u8).astype(np.float32)
        diff_hold = cur_blocks - prev_blocks
        hold_mse = np.mean(diff_hold * diff_hold, axis=1)
        c_modes[:] = CMODE3_HOLD
        best_mse[:] = hold_mse
        best_cost[:] = hold_mse + np.float32(lam_c * CBITS3_HOLD)

        # Free Global MV for chroma
        if has_cgmv:
            cand_g_idx = np.flatnonzero(best_cost > np.float32(lam_c * CBITS3_GLOBAL))
            if cand_g_idx.size > 0:
                g_shifted = fetch_halfpel_blocks_direct(
                    prev_c_u8,
                    cand_g_idx,
                    ncx,
                    np.full(cand_g_idx.size, cgdx, dtype=np.int8),
                    np.full(cand_g_idx.size, cgdy, dtype=np.int8),
                    MV_SEARCH_RADIUS,
                )
                diff_g = cur_blocks[cand_g_idx] - g_shifted.astype(np.float32)
                g_mse = np.mean(diff_g * diff_g, axis=1)
                g_cost = g_mse + np.float32(lam_c * CBITS3_GLOBAL)
                win_g = g_cost < best_cost[cand_g_idx]
                if np.any(win_g):
                    wt = cand_g_idx[win_g]
                    c_modes[wt] = CMODE3_GLOBAL
                    best_cost[wt] = g_cost[win_g]
                    best_mse[wt] = g_mse[win_g]

        # Free inherited local MV from overlying 16x16 Y block
        cand_s_mask = ((cdx_1d != 0) | (cdy_1d != 0)) & (best_cost > np.float32(lam_c * CBITS3_SHIFT))
        if has_cgmv:
            cand_s_mask = cand_s_mask & ((cdx_1d != cgdx) | (cdy_1d != cgdy))
        cand_shift_idx = np.flatnonzero(cand_s_mask)
        if cand_shift_idx.size > 0:
            shifted_u8 = fetch_halfpel_blocks_direct(
                prev_c_u8,
                cand_shift_idx,
                ncx,
                cdx_1d[cand_shift_idx],
                cdy_1d[cand_shift_idx],
                MV_SEARCH_RADIUS,
            )
            diff_s = cur_blocks[cand_shift_idx] - shifted_u8.astype(np.float32)
            s_mse = np.mean(diff_s * diff_s, axis=1)
            s_cost = s_mse + np.float32(lam_c * CBITS3_SHIFT)
            win_s = s_cost < best_cost[cand_shift_idx]
            if np.any(win_s):
                wt = cand_shift_idx[win_s]
                c_modes[wt] = CMODE3_SHIFT
                best_cost[wt] = s_cost[win_s]
                best_mse[wt] = s_mse[win_s]

    c_means_all = np.zeros(n_ctiles, dtype=np.uint8)
    c_gains_all = np.zeros(n_ctiles, dtype=np.int8)
    c_ids_all = np.zeros(n_ctiles, dtype=np.uint16)
    c_gains2_all = np.zeros(n_ctiles, dtype=np.int8)
    c_ids2_all = np.zeros(n_ctiles, dtype=np.uint16)

    dict_idx = np.flatnonzero(best_cost > np.float32(lam_c * CBITS3_DICT_FLAT))
    if dict_idx.size > 0:
        d_blocks = cur_blocks[dict_idx]
        max_mean_q = min(255, int(math.ceil(255.0 / profile.q_mean_c)))
        d_mean_q = np.clip(
            np.rint(np.mean(d_blocks, axis=1) / profile.q_mean_c), 0, max_mean_q
        ).astype(np.uint8)
        c_means_all[dict_idx] = d_mean_q

        rec_mean = np.minimum(
            d_mean_q.astype(np.float32) * np.float32(profile.q_mean_c), np.float32(255.0)
        )
        centered = d_blocks - rec_mean[:, None]
        flat_mse = np.mean(centered * centered, axis=1)
        flat_cost = flat_mse + np.float32(lam_c * CBITS3_DICT_FLAT)

        win_f = flat_cost < best_cost[dict_idx]
        if np.any(win_f):
            wt = dict_idx[win_f]
            c_modes[wt] = CMODE3_DICT_FLAT
            best_cost[wt] = flat_cost[win_f]
            best_mse[wt] = flat_mse[win_f]

        s1_pos = np.flatnonzero(best_cost[dict_idx] > np.float32(lam_c * CBITS3_DICT_S1))
        if s1_pos.size > 0:
            s1_tiles = dict_idx[s1_pos]
            c_ids, gc_f = vq_signed_search(centered[s1_pos], codebook.c_stage1_T)
            gc_q = quantize_gains(gc_f, pos_lut_c)
            gc_rec = dequantize_gains(gc_q, full_lut_c)
            s1_rec = rec_mean[s1_pos, None] + gc_rec[:, None] * codebook.c_stage1[c_ids]
            s1_err = cur_blocks[s1_tiles] - s1_rec
            s1_mse = np.mean(s1_err * s1_err, axis=1)
            s1_cost = s1_mse + np.float32(lam_c * CBITS3_DICT_S1)
            s1_cost = np.where(gc_q != 0, s1_cost, np.float32(np.inf))

            win_s1 = s1_cost < best_cost[s1_tiles]
            if np.any(win_s1):
                wt = s1_tiles[win_s1]
                c_modes[wt] = CMODE3_DICT_S1
                best_cost[wt] = s1_cost[win_s1]
                best_mse[wt] = s1_mse[win_s1]
                c_gains_all[wt] = gc_q[win_s1]
                c_ids_all[wt] = c_ids[win_s1]

            if profile.enable_chroma_rvq2:
                s2_pos = np.flatnonzero(
                    (gc_q != 0)
                    & (best_mse[s1_tiles] > np.float32(14.0 * lam_c))
                    & (best_cost[s1_tiles] > np.float32(lam_c * CBITS3_DICT_S2))
                )
                if s2_pos.size > 0:
                    s2_tiles = s1_tiles[s2_pos]
                    s2_res = cur_blocks[s2_tiles] - s1_rec[s2_pos]
                    c_ids2, gc2_f = vq_signed_search(s2_res, codebook.y_stage2_T)
                    gc2_q = quantize_gains(gc2_f, pos_lut_c)
                    gc2_rec = dequantize_gains(gc2_q, full_lut_c)
                    s2_err = s2_res - gc2_rec[:, None] * codebook.y_stage2[c_ids2]
                    s2_mse = np.mean(s2_err * s2_err, axis=1)
                    s2_cost = s2_mse + np.float32(lam_c * CBITS3_DICT_S2)
                    s2_cost = np.where(gc2_q != 0, s2_cost, np.float32(np.inf))

                    win_s2 = s2_cost < best_cost[s2_tiles]
                    if np.any(win_s2):
                        wt = s2_tiles[win_s2]
                        wpos = s2_pos[win_s2]
                        c_modes[wt] = CMODE3_DICT_S2
                        best_cost[wt] = s2_cost[win_s2]
                        best_mse[wt] = s2_mse[win_s2]
                        c_gains_all[wt] = gc_q[wpos]
                        c_ids_all[wt] = c_ids[wpos]
                        c_gains2_all[wt] = gc2_q[win_s2]
                        c_ids2_all[wt] = c_ids2[win_s2]

    dict_all_mask = (
        (c_modes == CMODE3_DICT_FLAT)
        | (c_modes == CMODE3_DICT_S1)
        | (c_modes == CMODE3_DICT_S2)
    )
    dict_s1_mask = (c_modes == CMODE3_DICT_S1) | (c_modes == CMODE3_DICT_S2)
    dict_s2_mask = c_modes == CMODE3_DICT_S2

    f_c_means = c_means_all[dict_all_mask]
    f_c_gains = c_gains_all[dict_s1_mask]
    f_c_ids = c_ids_all[dict_s1_mask]
    f_c_gains2 = c_gains2_all[dict_s2_mask]
    f_c_ids2 = c_ids2_all[dict_s2_mask]

    rec_c_u8 = reconstruct_chroma_plane_v3(
        ncy=ncy,
        ncx=ncx,
        c_modes_1d=c_modes,
        cgmv_hp=cgmv_hp,
        cdx_1d=cdx_1d,
        cdy_1d=cdy_1d,
        c_means_q=f_c_means,
        c_gains_q=f_c_gains,
        c_ids=f_c_ids,
        c_gains2_q=f_c_gains2,
        c_ids2=f_c_ids2,
        prev_c_u8=prev_c_u8,
        codebook=codebook,
        profile=profile,
        full_lut_c=full_lut_c,
        deblock_enabled=profile.deblock_enabled,
    )
    return c_modes, f_c_means, f_c_gains, f_c_ids, f_c_gains2, f_c_ids2, rec_c_u8


# ---------------------------------------------------------------------------
# Innovation 4: Faithful Audio Extraction & Playback Export (Audio-Only FFmpeg)
# ---------------------------------------------------------------------------

def _find_ffmpeg_exe() -> str:
    """Locate FFmpeg via `_find_ffmpeg()` with safe PATH/WinGet fallback."""
    try:
        import lamosca_core  # type: ignore

        return str(_find_ffmpeg())
    except Exception:
        pass

    which_hit = shutil.which("ffmpeg")
    if which_hit and os.path.isfile(which_hit):
        return which_hit
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
            if winget_link.is_file():
                return str(winget_link)
            winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.is_dir():
                for pkg in winget_pkgs.iterdir():
                    if pkg.is_dir() and "ffmpeg" in pkg.name.lower():
                        for hit in pkg.rglob("ffmpeg.exe"):
                            if hit.is_file():
                                return str(hit)
    raise FileNotFoundError("FFmpeg not found for audio extraction/muxing.")


def _subprocess_flags() -> Dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": 0x08000000}
    return {}


def _probe_audio_stream(ffmpeg: str, video_path: Path) -> Tuple[bool, str, Optional[int]]:
    """Inspect audio track via `ffmpeg -i` stderr. Returns (has_audio, codec_lower, bitrate_kbps)."""
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **_subprocess_flags(),
    )
    for line in proc.stderr.splitlines():
        m = re.search(r"Stream\s+#\d+:\d+.*?Audio:\s*([A-Za-z0-9_]+)(.*)", line)
        if m:
            codec = m.group(1).strip().lower()
            rest = m.group(2)
            bm = re.search(r"(\d+)\s*kb/s", rest)
            kbps = int(bm.group(1)) if bm else None
            return True, codec, kbps
    return False, "", None


def extract_audio_from_video(
    video_path: Union[str, os.PathLike],
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Tuple[bytes, str]:
    """
    Extract faithful audio track from `video_path` for the requested window `[start_sec, +duration_sec]`.
      - If source is already AAC with bitrate <= 160 kbps: lossless AAC stream copy (`-c:a copy`)
        into `.m4a` -> returns `(bytes, "aac")`.
      - Otherwise: encodes audio ONLY to Opus 96 kbps (`.ogg`) -> returns `(bytes, "opus")`.
      - If the source has no audio track: returns `(b"", "")`.
    ZERO FFmpeg video processing!
    """
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio source video not found: {src}")

    ffmpeg = _find_ffmpeg_exe()
    has_audio, src_codec, src_kbps = _probe_audio_stream(ffmpeg, src)
    if not has_audio:
        return b"", ""

    use_aac_copy = (src_codec == "aac") and (src_kbps is not None and src_kbps <= 160)

    with tempfile.TemporaryDirectory(prefix="lmvq3_aud_") as tmp_dir:
        base_cmd: List[str] = [ffmpeg, "-y", "-v", "error"]
        if start_sec > 0.0:
            base_cmd.extend(["-ss", f"{start_sec:.6f}"])
        base_cmd.extend(["-i", str(src)])
        if duration_sec is not None and duration_sec > 0.0:
            base_cmd.extend(["-t", f"{duration_sec:.6f}"])
        base_cmd.extend(["-vn", "-sn", "-dn", "-map", "0:a:0"])

        if use_aac_copy:
            out_a = Path(tmp_dir) / "track.m4a"
            cmd = base_cmd + ["-c:a", "copy", "-movflags", "+faststart", str(out_a)]
            proc = subprocess.run(cmd, capture_output=True, check=False, **_subprocess_flags())
            if proc.returncode == 0 and out_a.is_file() and out_a.stat().st_size > 0:
                return out_a.read_bytes(), "aac"

        # Fallback or non-AAC/high-bitrate source -> Opus 96 kbps (.ogg)
        out_o = Path(tmp_dir) / "track.ogg"
        cmd = base_cmd + ["-c:a", "libopus", "-b:a", "96k", "-f", "ogg", str(out_o)]
        proc = subprocess.run(cmd, capture_output=True, check=False, **_subprocess_flags())
        if proc.returncode != 0 or not out_o.is_file() or out_o.stat().st_size == 0:
            err = proc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Audio extraction failed for {src}: {err}")
        return out_o.read_bytes(), "opus"


def export_decoded_mp4(
    frames_bgr: Sequence[np.ndarray],
    fps: float,
    out_mp4: Union[str, os.PathLike],
    audio_bytes: Optional[bytes] = None,
    audio_codec: Optional[str] = None,
) -> Path:
    """
    Package already-decoded BGR frames + optional intact audio stream from `.lmvq3`
    into a playable `.mp4` file (strictly post-decode playback container export).
    """
    if len(frames_bgr) == 0:
        raise ValueError("frames_bgr cannot be empty")
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames_bgr[0].shape[0]), int(frames_bgr[0].shape[1])

    has_audio = bool(audio_bytes) and bool(audio_codec) and str(audio_codec).lower() != "none"

    with tempfile.TemporaryDirectory(prefix="lmvq3_exp_") as tmp_dir:
        tmp_vid = Path(tmp_dir) / "video_only.mp4" if has_audio else out_path
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_vid), fourcc, float(fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter could not open {tmp_vid}")
        try:
            for fr in frames_bgr:
                writer.write(np.ascontiguousarray(fr, dtype=np.uint8))
        finally:
            writer.release()

        if not has_audio:
            return out_path

        ffmpeg = _find_ffmpeg_exe()
        ext = ".m4a" if str(audio_codec).lower() == "aac" else ".ogg"
        tmp_aud = Path(tmp_dir) / f"audio{ext}"
        assert audio_bytes is not None
        tmp_aud.write_bytes(audio_bytes)

        # Remux video + intact audio stream without re-encoding either stream!
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-i", str(tmp_vid),
            "-i", str(tmp_aud),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False, **_subprocess_flags())
        if proc.returncode != 0:
            # Fallback if older mp4 muxer rejects opus copy without -strict -2
            cmd_fb = [
                ffmpeg, "-y", "-v", "error",
                "-i", str(tmp_vid),
                "-i", str(tmp_aud),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart",
                str(out_path),
            ]
            proc2 = subprocess.run(cmd_fb, capture_output=True, check=False, **_subprocess_flags())
            if proc2.returncode != 0:
                err = proc2.stderr.decode("utf-8", errors="replace")
                raise RuntimeError(f"Failed to mux decoded MP4 with audio: {err}")
    return out_path


# ---------------------------------------------------------------------------
# Stream Breakdown & Diagnostics Helpers
# ---------------------------------------------------------------------------

def _aggregate_stream_breakdown_v3(
    stream_comp_sizes: Dict[int, int],
    header_footer_bytes: int,
) -> Dict[str, int]:
    """
    Partition ALL 24 streams + container headers/footer into mutually exclusive buckets
    so `sum(stream_breakdown_bytes.values()) == lmvq_bytes` holds EXACTLY.
    """
    g = lambda sid: stream_comp_sizes.get(sid, 0)
    return {
        "q32_modes": g(STREAM_Q32_MODES),
        "q16_modes": g(STREAM_Q16_MODES),
        "y8_modes": g(STREAM_Y8_MODES),
        "global_mv": g(STREAM_GLOBAL_MV),
        "local_mvs": g(STREAM_LOCAL_MVS),
        "means": g(STREAM_Y_MEANS),
        "gains": g(STREAM_Y_GAINS1) + g(STREAM_Y_GAINS2),
        "tokens_y1": g(STREAM_Y_ID1_LO) + g(STREAM_Y_ID1_HI),
        "tokens_scene": g(STREAM_Y_SCENE_ID),
        "tokens_y2": g(STREAM_Y_ID2_LO) + g(STREAM_Y_ID2_HI),
        "scene_dict": g(STREAM_SCENE_DICT),
        "chroma": (
            g(STREAM_C_MODES)
            + g(STREAM_C_MEANS)
            + g(STREAM_C_GAINS)
            + g(STREAM_C_ID_LO)
            + g(STREAM_C_ID_HI)
            + g(STREAM_C_GAINS2)
            + g(STREAM_C_ID2_LO)
            + g(STREAM_C_ID2_HI)
        ),
        "audio": g(STREAM_AUDIO),
        "header_footer": header_footer_bytes,
    }


# ---------------------------------------------------------------------------
# Public API: encode_frames_v3, encode_video_v3, decode_lmvq_v3, inspect_lmvq_v3
# ---------------------------------------------------------------------------

def encode_frames_v3(
    frames_bgr: Sequence[np.ndarray],
    out_lmvq3: Union[str, os.PathLike],
    codebook_path: Union[str, os.PathLike],
    profile: str = "balanced",
    fps: float = 24.0,
    enable_scene_dict: bool = True,
    scene_dict_size: int = 256,
    audio_bytes: Optional[bytes] = None,
    audio_codec: Optional[str] = None,
    audio_source_path: Optional[Union[str, os.PathLike]] = None,
    audio_start_sec: float = 0.0,
    audio_duration_sec: Optional[float] = None,
    return_diagnostics: bool = True,
    keep_reconstructed: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Encode a sequence of BGR uint8 frames (+ optional faithful audio) into `.lmvq3` v3.0.
    100% proprietary video compression — ZERO FFmpeg on video!
    """
    if len(frames_bgr) == 0:
        raise ValueError("frames_bgr must contain at least 1 frame")
    if profile not in PROFILES_V3:
        raise ValueError(f"Unknown profile '{profile}'. Valid: {list(PROFILES_V3.keys())}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not (0 <= scene_dict_size <= 256):
        raise ValueError(f"scene_dict_size must be in [0, 256], got {scene_dict_size}")

    t0 = time.perf_counter()
    prof = PROFILES_V3[profile]
    codebook = UniversalCodebook(codebook_path)

    first = np.asarray(frames_bgr[0])
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) BGR frames, got {first.shape} {first.dtype}")
    orig_h, orig_w = int(first.shape[0]), int(first.shape[1])
    h_pad, w_pad, _, _ = pad_dimensions_32(orig_h, orig_w)
    ny32, nx32 = h_pad // 32, w_pad // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_q32 = ny32 * nx32
    ncy, ncx = ny16, nx16
    n_ctiles = ncy * ncx
    n_frames = len(frames_bgr)

    # Optional audio extraction from source video if audio_bytes wasn't supplied directly
    if audio_bytes is None and audio_source_path is not None:
        dur = audio_duration_sec if audio_duration_sec is not None else (n_frames / fps)
        extracted_b, extracted_c = extract_audio_from_video(
            audio_source_path, start_sec=audio_start_sec, duration_sec=dur
        )
        if extracted_b and extracted_c:
            audio_bytes = extracted_b
            audio_codec = extracted_c

    audio_payload = bytes(audio_bytes) if audio_bytes else b""
    audio_codec_norm = (audio_codec or "").strip().lower() if audio_payload else ""
    if audio_codec_norm not in AUDIO_CODEC_NAME_TO_ID:
        raise ValueError(
            f"Unsupported audio_codec '{audio_codec}'. Supported: 'aac', 'opus', None"
        )
    audio_codec_id = AUDIO_CODEC_NAME_TO_ID[audio_codec_norm] if audio_payload else AUDIO_CODEC_NONE
    if audio_codec_id == AUDIO_CODEC_NONE:
        audio_payload = b""

    # Innovation 3: Dual-Purpose Adaptive Scene Dictionary (Intra + GMC Residuals)
    scene_dict_train_sec = 0.0
    scene_atoms_i8 = np.empty((0, 64), dtype=np.int8)
    scene_atoms_rec: Optional[np.ndarray] = None
    scene_atoms_T: Optional[torch.Tensor] = None
    actual_scene_k = 0
    eff_enable_scene_dict = bool(enable_scene_dict and scene_dict_size > 0)

    if eff_enable_scene_dict:
        scene_atoms_i8, atoms_rec_f32, scene_dict_train_sec = train_scene_dictionary_v3(
            frames_bgr=frames_bgr,
            codebook=codebook,
            scene_dict_size=scene_dict_size,
        )
        actual_scene_k = int(scene_atoms_i8.shape[0])
        if actual_scene_k > 0:
            scene_atoms_rec = atoms_rec_f32
            scene_atoms_T = torch.from_numpy(scene_atoms_rec).t().contiguous()
        else:
            eff_enable_scene_dict = False

    pos_lut_y1, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    pos_lut_y2, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    pos_lut_c, full_lut_c = build_gain_lut(prof.gain_step_c)

    # Stream accumulators (full sparse grids for exact temporal transposition!)
    n_q16 = ny16 * nx16
    n_y8 = ny8 * nx8
    q32_modes_frames = np.empty((n_frames, n_q32), dtype=np.uint8)
    q16_modes_frames = np.full((n_frames, n_q16), 255, dtype=np.uint8)
    y8_modes_frames = np.full((n_frames, n_y8), 255, dtype=np.uint8)
    q32_rmv_frames = np.zeros((n_frames, n_q32, 2), dtype=np.int8)
    q16_rmv_frames = np.zeros((n_frames, n_q16, 2), dtype=np.int8)
    y8_rmv_frames = np.zeros((n_frames, n_y8, 2), dtype=np.int8)
    global_mvs_frames = np.zeros((n_frames, 2), dtype=np.int8)
    modes_cr_frames = np.empty((n_frames, n_ctiles), dtype=np.uint8)
    modes_cb_frames = np.empty((n_frames, n_ctiles), dtype=np.uint8)

    means_y_list: List[np.ndarray] = []
    gains1_list: List[np.ndarray] = []
    ids1_list: List[np.ndarray] = []
    scene_ids_list: List[np.ndarray] = []
    gains2_list: List[np.ndarray] = []
    ids2_list: List[np.ndarray] = []

    means_c_list: List[np.ndarray] = []
    gains_c_list: List[np.ndarray] = []
    ids_c_list: List[np.ndarray] = []
    gains_c2_list: List[np.ndarray] = []
    ids_c2_list: List[np.ndarray] = []

    rec_frames_bgr: Optional[List[np.ndarray]] = [] if keep_reconstructed else None

    prev_y_u8: Optional[np.ndarray] = None
    prev_cr_u8: Optional[np.ndarray] = None
    prev_cb_u8: Optional[np.ndarray] = None
    prev_gmv_hp: Tuple[int, int] = (0, 0)

    for t, frame in enumerate(frames_bgr):
        if frame.shape != (orig_h, orig_w, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"Frame {t} shape/dtype mismatch: expected ({orig_h}, {orig_w}, 3) uint8, "
                f"got {frame.shape} {frame.dtype}"
            )
        is_keyframe = (t == 0) or (prof.keyint > 0 and (t % prof.keyint == 0))
        if is_keyframe:
            prev_gmv_hp = (0, 0)

        cur_y, cur_cr, cur_cb = bgr_to_ycrcb_420_v3(frame)

        y_res = _encode_y_frame_v3(
            cur_y_f32=cur_y,
            prev_y_u8=prev_y_u8,
            is_keyframe=is_keyframe,
            codebook=codebook,
            scene_atoms_rec=scene_atoms_rec,
            scene_atoms_T=scene_atoms_T,
            profile=prof,
            pos_lut_y1=pos_lut_y1,
            full_lut_y1=full_lut_y1,
            pos_lut_y2=pos_lut_y2,
            full_lut_y2=full_lut_y2,
            prev_gmv_hp=prev_gmv_hp,
        )

        gmv_hp = y_res["gmv_hp"]
        prev_gmv_hp = gmv_hp
        global_mvs_frames[t, 0] = np.int8(gmv_hp[0])
        global_mvs_frames[t, 1] = np.int8(gmv_hp[1])
        q32_modes_frames[t] = y_res["q32_modes_1d"]
        q16_modes_frames[t] = y_res["q16_active_1d"]
        y8_modes_frames[t] = y_res["y8_active_1d"]
        q32_rmv_frames[t] = y_res["q32_rmv"]
        q16_rmv_frames[t] = y_res["q16_rmv"]
        y8_rmv_frames[t] = y_res["y8_rmv"]

        if y_res["means_y"].size:
            means_y_list.append(y_res["means_y"])
        if y_res["gains1"].size:
            gains1_list.append(y_res["gains1"])
        if y_res["ids1"].size:
            ids1_list.append(y_res["ids1"])
        if y_res["scene_ids"].size:
            scene_ids_list.append(y_res["scene_ids"])
        if y_res["gains2"].size:
            gains2_list.append(y_res["gains2"])
        if y_res["ids2"].size:
            ids2_list.append(y_res["ids2"])

        # Free 4:2:0 chroma MV inheritance (Global + local 16x16 Y MV)
        cgmv_hp = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_hp[0]))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gmv_hp[1]))),
        )
        cdx_2d, cdy_2d = derive_chroma_mvs_v3(
            y_res["eff_has_mv_2d"], y_res["eff_mv_dx_2d"], y_res["eff_mv_dy_2d"]
        )
        cdx_1d = cdx_2d.ravel()
        cdy_1d = cdy_2d.ravel()

        (
            cr_modes,
            f_cr_means,
            f_cr_gains,
            f_cr_ids,
            f_cr_gains2,
            f_cr_ids2,
            rec_cr_u8,
        ) = _encode_chroma_plane_v3(
            cur_c_f32=cur_cr,
            prev_c_u8=prev_cr_u8,
            is_keyframe=is_keyframe,
            cgmv_hp=cgmv_hp,
            cdx_1d=cdx_1d,
            cdy_1d=cdy_1d,
            codebook=codebook,
            profile=prof,
            pos_lut_c=pos_lut_c,
            full_lut_c=full_lut_c,
        )
        (
            cb_modes,
            f_cb_means,
            f_cb_gains,
            f_cb_ids,
            f_cb_gains2,
            f_cb_ids2,
            rec_cb_u8,
        ) = _encode_chroma_plane_v3(
            cur_c_f32=cur_cb,
            prev_c_u8=prev_cb_u8,
            is_keyframe=is_keyframe,
            cgmv_hp=cgmv_hp,
            cdx_1d=cdx_1d,
            cdy_1d=cdy_1d,
            codebook=codebook,
            profile=prof,
            pos_lut_c=pos_lut_c,
            full_lut_c=full_lut_c,
        )

        modes_cr_frames[t] = cr_modes
        modes_cb_frames[t] = cb_modes
        for arr in (f_cr_means, f_cb_means):
            if arr.size:
                means_c_list.append(arr)
        for g_arr, id_arr in ((f_cr_gains, f_cr_ids), (f_cb_gains, f_cb_ids)):
            if g_arr.size:
                gains_c_list.append(g_arr)
                ids_c_list.append(id_arr)
        for g2_arr, id2_arr in ((f_cr_gains2, f_cr_ids2), (f_cb_gains2, f_cb_ids2)):
            if g2_arr.size:
                gains_c2_list.append(g2_arr)
                ids_c2_list.append(id2_arr)

        prev_y_u8 = y_res["rec_y_u8"]
        prev_cr_u8 = rec_cr_u8
        prev_cb_u8 = rec_cb_u8

        if rec_frames_bgr is not None:
            rec_frames_bgr.append(
                ycrcb_420_to_bgr(prev_y_u8, rec_cr_u8, rec_cb_u8, orig_h, orig_w)
            )

    cat_i8 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.int8)
    cat_u8 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.uint8)
    cat_u16 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.uint16)

    # Keyframe mask (deterministic from header `keyint` -> identical in enc & dec!)
    kf_mask = np.array(
        [(t == 0) or (prof.keyint > 0 and (t % prof.keyint == 0)) for t in range(n_frames)],
        dtype=bool,
    )
    inter_mask = ~kf_mask

    # Sparse Temporal Transposition on inter frames + Spatial Raster on keyframes!
    q32_modes_T = np.ascontiguousarray(q32_modes_frames.T)
    if np.any(inter_mask):
        q16_inter_T = q16_modes_frames[inter_mask].T
        all_q16_modes = np.ascontiguousarray(q16_inter_T[q16_inter_T != 255])
        y8_inter_T = y8_modes_frames[inter_mask].T
        y8_inter_packed = np.ascontiguousarray(y8_inter_T[y8_inter_T != 255])
    else:
        all_q16_modes = np.empty(0, dtype=np.uint8)
        y8_inter_packed = np.empty(0, dtype=np.uint8)

    y8_kf_packed = np.ascontiguousarray(y8_modes_frames[kf_mask].ravel())
    all_y8_modes = (
        np.concatenate([y8_kf_packed, y8_inter_packed])
        if y8_inter_packed.size > 0
        else y8_kf_packed
    )

    q16_T_grid = q16_modes_frames.T
    y8_T_grid = y8_modes_frames.T
    m32_s_T = q32_modes_T == Q32_SHIFT
    m16_s_T = q16_T_grid == Q16_SHIFT
    m8_s_T = (
        (y8_T_grid == Y8_SHIFT)
        | (y8_T_grid == Y8_SHIFT_RES_U)
        | (y8_T_grid == Y8_SHIFT_RES_S)
    )
    mv_parts: List[np.ndarray] = []
    if np.any(m32_s_T):
        mv_parts.append(q32_rmv_frames.transpose(1, 0, 2)[m32_s_T])
    if np.any(m16_s_T):
        mv_parts.append(q16_rmv_frames.transpose(1, 0, 2)[m16_s_T])
    if np.any(m8_s_T):
        mv_parts.append(y8_rmv_frames.transpose(1, 0, 2)[m8_s_T])
    if mv_parts:
        local_mv_pairs = np.ascontiguousarray(np.concatenate(mv_parts, axis=0).view(np.uint8))
    else:
        local_mv_pairs = np.empty(0, dtype=np.uint8)

    all_means_y = cat_u8(means_y_list)
    all_gains1 = cat_i8(gains1_list)
    all_ids1 = cat_u16(ids1_list)
    all_scene_ids = cat_u8(scene_ids_list)
    all_gains2 = cat_i8(gains2_list)
    all_ids2 = cat_u16(ids2_list)

    all_means_c = cat_u8(means_c_list)
    all_gains_c = cat_i8(gains_c_list)
    all_ids_c = cat_u16(ids_c_list)
    all_gains_c2 = cat_i8(gains_c2_list)
    all_ids_c2 = cat_u16(ids_c2_list)

    modes_cr_T = np.ascontiguousarray(modes_cr_frames.T)
    modes_cb_T = np.ascontiguousarray(modes_cb_frames.T)

    means_y_enc = delta_encode_u8(all_means_y)
    means_c_enc = delta_encode_u8(all_means_c)

    raw_streams: Dict[int, bytes] = {
        STREAM_Q32_MODES: q32_modes_T.tobytes(),
        STREAM_Q16_MODES: all_q16_modes.tobytes(),
        STREAM_Y8_MODES: all_y8_modes.tobytes(),
        STREAM_GLOBAL_MV: global_mvs_frames.view(np.uint8).tobytes(),
        STREAM_LOCAL_MVS: local_mv_pairs.tobytes(),
        STREAM_Y_MEANS: means_y_enc.tobytes(),
        STREAM_Y_GAINS1: all_gains1.view(np.uint8).tobytes(),
        STREAM_Y_ID1_LO: (all_ids1 & 0xFF).astype(np.uint8).tobytes(),
        STREAM_Y_ID1_HI: (all_ids1 >> 8).astype(np.uint8).tobytes(),
        STREAM_Y_SCENE_ID: all_scene_ids.tobytes(),
        STREAM_Y_GAINS2: all_gains2.view(np.uint8).tobytes(),
        STREAM_Y_ID2_LO: (all_ids2 & 0xFF).astype(np.uint8).tobytes(),
        STREAM_Y_ID2_HI: (all_ids2 >> 8).astype(np.uint8).tobytes(),
        STREAM_C_MODES: modes_cr_T.tobytes() + modes_cb_T.tobytes(),
        STREAM_C_MEANS: means_c_enc.tobytes(),
        STREAM_C_GAINS: all_gains_c.view(np.uint8).tobytes(),
        STREAM_C_ID_LO: (all_ids_c & 0xFF).astype(np.uint8).tobytes(),
        STREAM_C_ID_HI: (all_ids_c >> 8).astype(np.uint8).tobytes(),
        STREAM_C_GAINS2: all_gains_c2.view(np.uint8).tobytes(),
        STREAM_C_ID2_LO: (all_ids_c2 & 0xFF).astype(np.uint8).tobytes(),
        STREAM_C_ID2_HI: (all_ids_c2 >> 8).astype(np.uint8).tobytes(),
        STREAM_SCENE_DICT: scene_atoms_i8.view(np.uint8).tobytes() if actual_scene_k > 0 else b"",
        STREAM_AUDIO: audio_payload,
    }

    # Compress all 23 video streams with LZMA2; store STREAM_AUDIO raw (already compressed!)
    payload_parts: List[bytes] = []
    stream_comp_sizes: Dict[int, int] = {}
    for sid in range(NUM_STREAMS_V3):
        raw_b = raw_streams[sid]
        if sid == STREAM_AUDIO:
            comp_b = raw_b
        else:
            comp_b = compress_stream(raw_b)
        stream_comp_sizes[sid] = len(comp_b)
        payload_parts.append(STREAM_HDR_STRUCT.pack(sid, len(raw_b), len(comp_b)))
        if comp_b:
            payload_parts.append(comp_b)

    payload_bytes = b"".join(payload_parts)

    flags = FLAG_V3_HALFPEL
    if eff_enable_scene_dict and actual_scene_k > 0:
        flags |= FLAG_V3_SCENE_DICT
    if prof.deblock_enabled:
        flags |= FLAG_V3_DEBLOCK
    if prof.enable_rvq2:
        flags |= FLAG_V3_RVQ2
    if prof.enable_shift_res:
        flags |= FLAG_V3_SHIFT_RES
    if audio_codec_id != AUDIO_CODEC_NONE and len(audio_payload) > 0:
        flags |= FLAG_V3_HAS_AUDIO

    fps_den = 1000
    fps_num = max(1, int(round(fps * fps_den)))

    header_bytes = HEADER_STRUCT.pack(
        LMVQ3_MAGIC,
        LMVQ3_VERSION,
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
        NUM_STREAMS_V3,
        actual_scene_k,
    )

    body = header_bytes + payload_bytes
    total_size = len(body) + FOOTER_STRUCT.size
    blake2b_digest = hashlib.blake2b(body, digest_size=32).digest()
    crc_input = body + struct.pack("<Q32s", total_size, blake2b_digest)
    crc32_val = zlib.crc32(crc_input) & 0xFFFFFFFF
    footer_bytes = FOOTER_STRUCT.pack(total_size, blake2b_digest, crc32_val)

    out_path = Path(out_lmvq3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(body)
        f.write(footer_bytes)

    encode_sec = max(1e-9, time.perf_counter() - t0)

    if not return_diagnostics:
        return None

    raw_bytes = n_frames * orig_h * orig_w * 3
    lmvq_bytes = total_size
    audio_bytes_out = len(audio_payload)
    video_bytes_out = lmvq_bytes - audio_bytes_out
    duration_sec = n_frames / (fps_num / fps_den)

    # Compute exact Quadtree area coverage percentages (sum == 100.0%)
    total_y8_tiles = float(n_frames * ny8 * nx8)
    q32_counts = np.bincount(q32_modes_frames.ravel(), minlength=4)
    q16_counts = np.bincount(all_q16_modes, minlength=4)
    y8_counts = np.bincount(all_y8_modes, minlength=NUM_Y8_MODES_V3)

    quadtree_pct = {
        "q32_hold": 100.0 * float(q32_counts[Q32_HOLD] * 16) / total_y8_tiles,
        "q32_global": 100.0 * float(q32_counts[Q32_GLOBAL] * 16) / total_y8_tiles,
        "q32_shift": 100.0 * float(q32_counts[Q32_SHIFT] * 16) / total_y8_tiles,
        "q16_hold": 100.0 * float(q16_counts[Q16_HOLD] * 4) / total_y8_tiles,
        "q16_global": 100.0 * float(q16_counts[Q16_GLOBAL] * 4) / total_y8_tiles,
        "q16_shift": 100.0 * float(q16_counts[Q16_SHIFT] * 4) / total_y8_tiles,
        "leaf_8x8": 100.0 * float(all_y8_modes.size) / total_y8_tiles,
    }

    n_leaves = float(max(1, all_y8_modes.size))
    leaf_mode_pct = {
        "hold": 100.0 * float(y8_counts[Y8_HOLD]) / n_leaves,
        "global": 100.0 * float(y8_counts[Y8_GLOBAL]) / n_leaves,
        "global_res": 100.0 * float(y8_counts[Y8_GLOBAL_RES_U] + y8_counts[Y8_GLOBAL_RES_S]) / n_leaves,
        "shift": 100.0 * float(y8_counts[Y8_SHIFT]) / n_leaves,
        "shift_res": 100.0 * float(y8_counts[Y8_SHIFT_RES_U] + y8_counts[Y8_SHIFT_RES_S]) / n_leaves,
        "scene_dict": 100.0 * float(y8_counts[Y8_SCENE_DICT] + y8_counts[Y8_SCENE_S2]) / n_leaves,
        "univ_dict": 100.0 * float(y8_counts[Y8_DICT_FLAT] + y8_counts[Y8_DICT_S1] + y8_counts[Y8_DICT_S2]) / n_leaves,
    }

    header_footer_bytes = (
        HEADER_STRUCT.size + FOOTER_STRUCT.size + NUM_STREAMS_V3 * STREAM_HDR_STRUCT.size
    )
    breakdown = _aggregate_stream_breakdown_v3(stream_comp_sizes, header_footer_bytes)

    diag: Dict[str, Any] = {
        "out_lmvq": str(out_path),
        "profile": prof.name,
        "width": orig_w,
        "height": orig_h,
        "frame_count": n_frames,
        "fps": fps_num / fps_den,
        "codebook_hash_hex": codebook.codebook_hash.hex(),
        "raw_bytes": raw_bytes,
        "lmvq_bytes": lmvq_bytes,
        "video_bytes": video_bytes_out,
        "audio_bytes": audio_bytes_out,
        "audio_codec": AUDIO_CODEC_ID_TO_NAME[audio_codec_id],
        "compression_ratio_vs_raw": raw_bytes / lmvq_bytes,
        "video_compression_ratio_vs_raw": raw_bytes / max(1, video_bytes_out),
        "bpp": (video_bytes_out * 8.0) / (n_frames * orig_h * orig_w),
        "bitrate_kbps": (lmvq_bytes * 8.0) / duration_sec / 1000.0,
        "video_bitrate_kbps": (video_bytes_out * 8.0) / duration_sec / 1000.0,
        "encode_sec": encode_sec,
        "encode_fps": n_frames / encode_sec,
        "scene_dict_train_sec": scene_dict_train_sec,
        "scene_dict_bytes": int(stream_comp_sizes[STREAM_SCENE_DICT]) if actual_scene_k > 0 else 0,
        "enable_scene_dict": bool(eff_enable_scene_dict and actual_scene_k > 0),
        "scene_dict_size": actual_scene_k,
        "quadtree_pct": quadtree_pct,
        "leaf_mode_pct": leaf_mode_pct,
        "pct_scene_res_of_res": (
            100.0
            * float(y8_counts[Y8_GLOBAL_RES_S] + y8_counts[Y8_SHIFT_RES_S])
            / max(
                1.0,
                float(
                    y8_counts[Y8_GLOBAL_RES_U]
                    + y8_counts[Y8_GLOBAL_RES_S]
                    + y8_counts[Y8_SHIFT_RES_U]
                    + y8_counts[Y8_SHIFT_RES_S]
                ),
            )
        ),
        "unique_univ_tokens_used": int(np.unique(all_ids1).size),
        "unique_scene_tokens_used": int(np.unique(all_scene_ids).size),
        "unique_tokens_y2_used": int(np.unique(all_ids2).size),
        "unique_tokens_c_used": int(np.unique(all_ids_c).size),
        "stream_breakdown_bytes": breakdown,
        "scene_atoms_rec": scene_atoms_rec,
    }
    if keep_reconstructed and rec_frames_bgr is not None:
        diag["reconstructed_frames"] = rec_frames_bgr
    return diag


def encode_video_v3(
    video_path: Union[str, os.PathLike],
    out_lmvq3: Union[str, os.PathLike],
    codebook_path: Union[str, os.PathLike],
    profile: str = "balanced",
    max_frames: Optional[int] = None,
    start_sec: float = 0.0,
    fps: Optional[float] = None,
    enable_scene_dict: bool = True,
    scene_dict_size: int = 256,
    include_audio: bool = True,
    return_diagnostics: bool = True,
) -> Optional[Dict[str, Any]]:
    """Convenience wrapper to read frames + optional audio from a video file and encode `.lmvq3`."""
    frames, vid_fps = _read_video_frames(
        str(video_path), max_frames=max_frames, start_sec=start_sec
    )
    eff_fps = fps if fps is not None else vid_fps
    return encode_frames_v3(
        frames_bgr=frames,
        out_lmvq3=out_lmvq3,
        codebook_path=codebook_path,
        profile=profile,
        fps=eff_fps,
        enable_scene_dict=enable_scene_dict,
        scene_dict_size=scene_dict_size,
        audio_source_path=video_path if include_audio else None,
        audio_start_sec=start_sec,
        audio_duration_sec=len(frames) / eff_fps,
        return_diagnostics=return_diagnostics,
    )


def _parse_and_verify_container_v3(
    file_bytes: bytes,
) -> Tuple[Dict[str, Any], Dict[int, Tuple[int, bytes]], Dict[int, int]]:
    """
    Parse `.lmvq3` header, stream table, and footer; strictly verify total_size, CRC32,
    and BLAKE2b-256.
    """
    min_size = HEADER_STRUCT.size + FOOTER_STRUCT.size
    if len(file_bytes) < min_size:
        raise ValueError(f"File too small ({len(file_bytes)} bytes) to be a valid .lmvq3 file")

    body_end = len(file_bytes) - FOOTER_STRUCT.size
    body = file_bytes[:body_end]
    footer = file_bytes[body_end:]

    total_size, stored_blake2b, stored_crc32 = FOOTER_STRUCT.unpack(footer)
    if total_size != len(file_bytes):
        raise ValueError(
            f"LMVQ3 size mismatch: footer says {total_size} bytes, actual file is {len(file_bytes)}"
        )

    calc_crc = zlib.crc32(body + footer[:-4]) & 0xFFFFFFFF
    if calc_crc != stored_crc32:
        raise ValueError(
            f"LMVQ3 CRC32 verification FAILED: expected 0x{stored_crc32:08x}, got 0x{calc_crc:08x}"
        )

    calc_blake2b = hashlib.blake2b(body, digest_size=32).digest()
    if calc_blake2b != stored_blake2b:
        raise ValueError(
            f"LMVQ3 BLAKE2b-256 verification FAILED: "
            f"expected {stored_blake2b.hex()}, got {calc_blake2b.hex()}"
        )

    (
        magic,
        version,
        profile_id,
        flags,
        width,
        height,
        fps_num,
        fps_den,
        frame_count,
        keyint,
        block_size,
        audio_codec_id,
        codebook_hash,
        stream_count,
        scene_dict_size,
    ) = HEADER_STRUCT.unpack_from(body, 0)

    if magic != LMVQ3_MAGIC:
        raise ValueError(f"Invalid LMVQ3 magic: {magic!r}")
    if version != LMVQ3_VERSION:
        raise ValueError(f"Unsupported LMVQ3 version: {version}")
    if profile_id not in PROFILE_V3_BY_ID:
        raise ValueError(f"Unknown LMVQ3 profile_id: {profile_id}")
    if block_size != BLOCK_SIZE:
        raise ValueError(f"Unsupported block_size: {block_size}")
    if audio_codec_id not in AUDIO_CODEC_ID_TO_NAME:
        raise ValueError(f"Unknown audio_codec_id: {audio_codec_id}")
    if fps_den == 0 or frame_count == 0 or width == 0 or height == 0:
        raise ValueError("Corrupt LMVQ3 header dimensions/timing")
    if scene_dict_size > 256:
        raise ValueError(f"Invalid scene_dict_size in header: {scene_dict_size}")

    offset = HEADER_STRUCT.size
    streams: Dict[int, Tuple[int, bytes]] = {}
    stream_comp_sizes: Dict[int, int] = {}
    for _ in range(stream_count):
        if offset + STREAM_HDR_STRUCT.size > len(body):
            raise ValueError("Truncated stream table in LMVQ3 payload")
        sid, raw_len, comp_len = STREAM_HDR_STRUCT.unpack_from(body, offset)
        offset += STREAM_HDR_STRUCT.size
        if offset + comp_len > len(body):
            raise ValueError(f"Truncated data for stream {sid}")
        comp_b = body[offset : offset + comp_len]
        offset += comp_len
        streams[sid] = (raw_len, comp_b)
        stream_comp_sizes[sid] = comp_len

    if offset != len(body):
        raise ValueError(f"Unexpected trailing bytes in payload ({len(body) - offset} bytes)")

    header_dict = {
        "version": version,
        "profile_id": profile_id,
        "profile": PROFILE_V3_BY_ID[profile_id].name,
        "flags": flags,
        "enable_halfpel": bool(flags & FLAG_V3_HALFPEL),
        "enable_scene_dict": bool(flags & FLAG_V3_SCENE_DICT),
        "deblock_enabled": bool(flags & FLAG_V3_DEBLOCK),
        "has_audio": bool(flags & FLAG_V3_HAS_AUDIO),
        "audio_codec_id": audio_codec_id,
        "audio_codec": AUDIO_CODEC_ID_TO_NAME[audio_codec_id],
        "scene_dict_size": scene_dict_size,
        "width": width,
        "height": height,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": fps_num / fps_den,
        "frame_count": frame_count,
        "keyint": keyint,
        "block_size": block_size,
        "codebook_hash": codebook_hash,
        "codebook_hash_hex": codebook_hash.hex(),
        "stream_count": stream_count,
        "total_size": total_size,
        "blake2b_256_hex": stored_blake2b.hex(),
        "crc32_hex": f"{stored_crc32:08x}",
    }
    return header_dict, streams, stream_comp_sizes


def inspect_lmvq_v3(in_lmvq3: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Verify integrity (CRC32 + BLAKE2b-256) and inspect `.lmvq3` metadata without decoding."""
    path = Path(in_lmvq3)
    file_bytes = path.read_bytes()
    header, _, stream_comp_sizes = _parse_and_verify_container_v3(file_bytes)

    raw_bytes = header["frame_count"] * header["height"] * header["width"] * 3
    lmvq_bytes = header["total_size"]
    audio_bytes = stream_comp_sizes.get(STREAM_AUDIO, 0)
    video_bytes = lmvq_bytes - audio_bytes
    duration_sec = header["frame_count"] / header["fps"]
    header_footer_bytes = (
        HEADER_STRUCT.size
        + FOOTER_STRUCT.size
        + header["stream_count"] * STREAM_HDR_STRUCT.size
    )

    return {
        "file": str(path),
        "verified": True,
        "header": header,
        "raw_bytes": raw_bytes,
        "lmvq_bytes": lmvq_bytes,
        "video_bytes": video_bytes,
        "audio_bytes": audio_bytes,
        "audio_codec": header["audio_codec"],
        "compression_ratio_vs_raw": raw_bytes / lmvq_bytes,
        "bpp": (video_bytes * 8.0) / (header["frame_count"] * header["height"] * header["width"]),
        "bitrate_kbps": (lmvq_bytes * 8.0) / duration_sec / 1000.0,
        "stream_breakdown_bytes": _aggregate_stream_breakdown_v3(
            stream_comp_sizes, header_footer_bytes
        ),
    }


def decode_lmvq_v3(
    in_lmvq3: Union[str, os.PathLike],
    codebook_path: Union[str, os.PathLike],
    return_quadtree_maps: bool = False,
) -> Dict[str, Any]:
    """
    Verify CRC32 + BLAKE2b-256 + Universal Codebook hash, and decode `.lmvq3` back to BGR frames
    (+ intact `audio_bytes` & `audio_codec` if present).
    Guarantees 100% bit-exact reconstruction vs encoder!
    """
    t_total0 = time.perf_counter()

    # Phase 1: Read & cryptographic verification
    t_v0 = time.perf_counter()
    path = Path(in_lmvq3)
    file_bytes = path.read_bytes()
    header, streams, _ = _parse_and_verify_container_v3(file_bytes)

    codebook = UniversalCodebook(codebook_path)
    if codebook.codebook_hash != header["codebook_hash"]:
        raise ValueError(
            f"Universal Codebook mismatch! File expects hash {header['codebook_hash_hex']}, "
            f"but provided codebook '{codebook.path}' has hash {codebook.codebook_hash.hex()}"
        )
    verify_and_read_sec = max(1e-9, time.perf_counter() - t_v0)

    # Phase 2: LZMA2 stream decompression + scene dictionary + audio extraction
    t_d0 = time.perf_counter()
    prof = PROFILE_V3_BY_ID[header["profile_id"]]
    deblock_enabled = bool(header["deblock_enabled"])
    orig_w = header["width"]
    orig_h = header["height"]
    n_frames = header["frame_count"]
    h_pad, w_pad, _, _ = pad_dimensions_32(orig_h, orig_w)
    ny32, nx32 = h_pad // 32, w_pad // 32
    ny16, nx16 = ny32 * 2, nx32 * 2
    n_q32 = ny32 * nx32
    ncy, ncx = ny16, nx16
    n_ctiles = ncy * ncx

    def get_u8(sid: int) -> np.ndarray:
        raw_len, comp_b = streams[sid]
        raw_b = decompress_stream(comp_b, raw_len)
        return np.frombuffer(raw_b, dtype=np.uint8)

    # Raw audio stream (not LZMA compressed)
    aud_raw_len, aud_bytes_raw = streams[STREAM_AUDIO]
    if len(aud_bytes_raw) != aud_raw_len:
        raise ValueError(
            f"Corrupt audio stream length: expected {aud_raw_len}, got {len(aud_bytes_raw)}"
        )
    audio_bytes: Optional[bytes] = aud_bytes_raw if len(aud_bytes_raw) > 0 else None
    audio_codec: Optional[str] = header["audio_codec"] if audio_bytes is not None else None

    # Scene mini-dictionary
    scene_atoms_rec: Optional[np.ndarray] = None
    scene_k = int(header["scene_dict_size"])
    scene_raw = get_u8(STREAM_SCENE_DICT)
    if scene_k > 0:
        expected_scene_bytes = scene_k * 64
        if scene_raw.size != expected_scene_bytes:
            raise ValueError(
                f"Corrupt scene dictionary stream: expected {expected_scene_bytes}B, got {scene_raw.size}B"
            )
        scene_atoms_rec = dequantize_scene_dict(scene_raw.view(np.int8).reshape(scene_k, 64))

    q32_modes_T = get_u8(STREAM_Q32_MODES).reshape(n_q32, n_frames)
    q32_modes_frames = np.ascontiguousarray(q32_modes_T.T)
    all_q16_modes = get_u8(STREAM_Q16_MODES)
    all_y8_modes = get_u8(STREAM_Y8_MODES)
    global_mvs_frames = get_u8(STREAM_GLOBAL_MV).view(np.int8).reshape(n_frames, 2)

    # Reconstruct hybrid Spatial-Keyframe + Sparse-Transposed-Inter Q16 and Y8 grids
    n_q16 = ny16 * nx16
    ny8, nx8 = ny32 * 4, nx32 * 4
    n_y8 = ny8 * nx8

    keyint = int(header["keyint"])
    kf_mask = np.array(
        [(t == 0) or (keyint > 0 and (t % keyint == 0)) for t in range(n_frames)],
        dtype=bool,
    )
    inter_mask = ~kf_mask
    n_kf = int(np.sum(kf_mask))
    n_inter = int(np.sum(inter_mask))

    q16_modes_frames = np.full((n_frames, n_q16), 255, dtype=np.uint8)
    q16_modes_frames[kf_mask, :] = Q16_SPLIT
    if n_inter > 0:
        split32_inter = np.repeat(
            np.repeat(q32_modes_frames[inter_mask].reshape(n_inter, ny32, nx32) == Q32_SPLIT, 2, axis=1),
            2,
            axis=2,
        ).reshape(n_inter, n_q16)
        q16_inter_T = np.full((n_q16, n_inter), 255, dtype=np.uint8)
        q16_inter_T[split32_inter.T] = all_q16_modes
        q16_modes_frames[inter_mask] = q16_inter_T.T
    q16_T_grid = np.ascontiguousarray(q16_modes_frames.T)

    y8_modes_frames = np.full((n_frames, n_y8), 255, dtype=np.uint8)
    kf_y8_len = n_kf * n_y8
    if n_kf > 0:
        y8_modes_frames[kf_mask] = all_y8_modes[:kf_y8_len].reshape(n_kf, n_y8)
    if n_inter > 0:
        split16_inter = np.repeat(
            np.repeat(q16_modes_frames[inter_mask].reshape(n_inter, ny16, nx16) == Q16_SPLIT, 2, axis=1),
            2,
            axis=2,
        ).reshape(n_inter, n_y8)
        y8_inter_T = np.full((n_y8, n_inter), 255, dtype=np.uint8)
        y8_inter_T[split16_inter.T] = all_y8_modes[kf_y8_len:]
        y8_modes_frames[inter_mask] = y8_inter_T.T
    y8_T_grid = np.ascontiguousarray(y8_modes_frames.T)

    # Unpack level-grouped sparse-transposed local MV pairs [Q32_SHIFT, Q16_SHIFT, Y8_SHIFT*]
    local_mv_raw = get_u8(STREAM_LOCAL_MVS)
    if local_mv_raw.size % 2 != 0:
        raise ValueError(f"Corrupt local MV stream length: {local_mv_raw.size}")
    local_mv_pairs = (
        local_mv_raw.view(np.int8).reshape(-1, 2)
        if local_mv_raw.size > 0
        else np.empty((0, 2), dtype=np.int8)
    )

    m32_s_T = q32_modes_T == Q32_SHIFT
    m16_s_T = q16_T_grid == Q16_SHIFT
    m8_s_T = (
        (y8_T_grid == Y8_SHIFT)
        | (y8_T_grid == Y8_SHIFT_RES_U)
        | (y8_T_grid == Y8_SHIFT_RES_S)
    )
    c32 = int(np.sum(m32_s_T))
    c16 = int(np.sum(m16_s_T))
    c8 = int(np.sum(m8_s_T))

    q32_rmv_T = np.zeros((n_q32, n_frames, 2), dtype=np.int8)
    if c32 > 0:
        q32_rmv_T[m32_s_T] = local_mv_pairs[:c32]
    q32_rmv_frames = np.ascontiguousarray(q32_rmv_T.transpose(1, 0, 2))

    q16_rmv_T = np.zeros((n_q16, n_frames, 2), dtype=np.int8)
    if c16 > 0:
        q16_rmv_T[m16_s_T] = local_mv_pairs[c32 : c32 + c16]
    q16_rmv_frames = np.ascontiguousarray(q16_rmv_T.transpose(1, 0, 2))

    y8_rmv_T = np.zeros((n_y8, n_frames, 2), dtype=np.int8)
    if c8 > 0:
        y8_rmv_T[m8_s_T] = local_mv_pairs[c32 + c16 : c32 + c16 + c8]
    y8_rmv_frames = np.ascontiguousarray(y8_rmv_T.transpose(1, 0, 2))

    all_means_y = delta_decode_u8(get_u8(STREAM_Y_MEANS))
    all_gains1 = get_u8(STREAM_Y_GAINS1).view(np.int8)
    all_ids1 = (
        get_u8(STREAM_Y_ID1_LO).astype(np.uint16)
        | (get_u8(STREAM_Y_ID1_HI).astype(np.uint16) << 8)
    )
    all_scene_ids = get_u8(STREAM_Y_SCENE_ID)
    all_gains2 = get_u8(STREAM_Y_GAINS2).view(np.int8)
    all_ids2 = (
        get_u8(STREAM_Y_ID2_LO).astype(np.uint16)
        | (get_u8(STREAM_Y_ID2_HI).astype(np.uint16) << 8)
    )

    c_modes_raw = get_u8(STREAM_C_MODES)
    split_c = n_ctiles * n_frames
    modes_cr_frames = np.ascontiguousarray(c_modes_raw[:split_c].reshape(n_ctiles, n_frames).T)
    modes_cb_frames = np.ascontiguousarray(c_modes_raw[split_c:].reshape(n_ctiles, n_frames).T)

    all_means_c = delta_decode_u8(get_u8(STREAM_C_MEANS))
    all_gains_c = get_u8(STREAM_C_GAINS).view(np.int8)
    all_ids_c = (
        get_u8(STREAM_C_ID_LO).astype(np.uint16)
        | (get_u8(STREAM_C_ID_HI).astype(np.uint16) << 8)
    )
    all_gains_c2 = get_u8(STREAM_C_GAINS2).view(np.int8)
    all_ids_c2 = (
        get_u8(STREAM_C_ID2_LO).astype(np.uint16)
        | (get_u8(STREAM_C_ID2_HI).astype(np.uint16) << 8)
    )

    _, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    _, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    _, full_lut_c = build_gain_lut(prof.gain_step_c)
    entropy_decompress_sec = max(1e-9, time.perf_counter() - t_d0)

    # Phase 3: Frame reconstruction
    t_r0 = time.perf_counter()
    p_my = 0
    p_g1 = 0
    p_u1 = 0
    p_sc = 0
    p_g2 = 0
    p_u2 = 0
    p_mc = 0
    p_cs1 = 0
    p_cs2 = 0

    prev_y_u8: Optional[np.ndarray] = None
    prev_cr_u8: Optional[np.ndarray] = None
    prev_cb_u8: Optional[np.ndarray] = None

    frames_bgr: List[np.ndarray] = []
    quadtree_maps: Optional[List[Dict[str, Any]]] = [] if return_quadtree_maps else None

    for t in range(n_frames):
        gdx_hp = int(global_mvs_frames[t, 0])
        gdy_hp = int(global_mvs_frames[t, 1])
        gmv_hp = (gdx_hp, gdy_hp)

        q32_1d = q32_modes_frames[t]
        q16_row = q16_modes_frames[t]
        y8_row = y8_modes_frames[t]
        f_q16_em = q16_row[q16_row != 255]
        f_y8_em = y8_row[y8_row != 255]

        m32_s = q32_1d == Q32_SHIFT
        m16_s = q16_row == Q16_SHIFT
        m8_s = (y8_row == Y8_SHIFT) | (y8_row == Y8_SHIFT_RES_U) | (y8_row == Y8_SHIFT_RES_S)

        rmv_dx = np.concatenate(
            [q32_rmv_frames[t, m32_s, 0], q16_rmv_frames[t, m16_s, 0], y8_rmv_frames[t, m8_s, 0]]
        )
        rmv_dy = np.concatenate(
            [q32_rmv_frames[t, m32_s, 1], q16_rmv_frames[t, m16_s, 1], y8_rmv_frames[t, m8_s, 1]]
        )
        f_local_mv_dx = (rmv_dx.astype(np.int16) + gdx_hp).astype(np.int8)
        f_local_mv_dy = (rmv_dy.astype(np.int16) + gdy_hp).astype(np.int8)

        n_my = int(
            np.sum(
                (f_y8_em == Y8_DICT_FLAT)
                | (f_y8_em == Y8_SCENE_DICT)
                | (f_y8_em == Y8_SCENE_S2)
                | (f_y8_em == Y8_DICT_S1)
                | (f_y8_em == Y8_DICT_S2)
            )
        )
        n_u1 = int(np.sum((f_y8_em == Y8_DICT_S1) | (f_y8_em == Y8_DICT_S2)))
        n_sc_dict = int(np.sum((f_y8_em == Y8_SCENE_DICT) | (f_y8_em == Y8_SCENE_S2)))
        n_g1 = n_u1 + n_sc_dict
        n_sc_all = int(
            np.sum(
                (f_y8_em == Y8_GLOBAL_RES_S)
                | (f_y8_em == Y8_SHIFT_RES_S)
                | (f_y8_em == Y8_SCENE_DICT)
                | (f_y8_em == Y8_SCENE_S2)
            )
        )
        n_g2 = int(
            np.sum(
                (f_y8_em == Y8_GLOBAL_RES_U)
                | (f_y8_em == Y8_GLOBAL_RES_S)
                | (f_y8_em == Y8_SHIFT_RES_U)
                | (f_y8_em == Y8_SHIFT_RES_S)
                | (f_y8_em == Y8_SCENE_S2)
                | (f_y8_em == Y8_DICT_S2)
            )
        )
        n_u2 = int(
            np.sum(
                (f_y8_em == Y8_GLOBAL_RES_U)
                | (f_y8_em == Y8_SHIFT_RES_U)
                | (f_y8_em == Y8_SCENE_S2)
                | (f_y8_em == Y8_DICT_S2)
            )
        )

        f_means_y = all_means_y[p_my : p_my + n_my]
        p_my += n_my
        f_gains1 = all_gains1[p_g1 : p_g1 + n_g1]
        p_g1 += n_g1
        f_ids1 = all_ids1[p_u1 : p_u1 + n_u1]
        p_u1 += n_u1
        f_scene_ids = all_scene_ids[p_sc : p_sc + n_sc_all]
        p_sc += n_sc_all
        f_gains2 = all_gains2[p_g2 : p_g2 + n_g2]
        p_g2 += n_g2
        f_ids2 = all_ids2[p_u2 : p_u2 + n_u2]
        p_u2 += n_u2

        rec_y_u8, eff_has_mv_2d, eff_mv_dx_2d, eff_mv_dy_2d, q16_2d, y8_2d = reconstruct_y_plane_v3(
            ny32=ny32,
            nx32=nx32,
            gmv_hp=gmv_hp,
            q32_modes_1d=q32_1d,
            q16_modes_emitted=f_q16_em,
            y8_modes_emitted=f_y8_em,
            local_mv_dx_hp=f_local_mv_dx,
            local_mv_dy_hp=f_local_mv_dy,
            means_q=f_means_y,
            gains1_q=f_gains1,
            ids1=f_ids1,
            scene_ids=f_scene_ids,
            gains2_q=f_gains2,
            ids2=f_ids2,
            prev_y_u8=prev_y_u8,
            prev_y_hp=None,
            codebook=codebook,
            scene_atoms_rec=scene_atoms_rec,
            profile=prof,
            full_lut_y1=full_lut_y1,
            full_lut_y2=full_lut_y2,
            deblock_enabled=deblock_enabled,
        )

        if quadtree_maps is not None:
            quadtree_maps.append(
                {
                    "q32_modes": q32_1d.reshape(ny32, nx32).copy(),
                    "q16_modes": q16_2d.copy(),
                    "y8_modes": y8_2d.copy(),
                    "gmv_hp": gmv_hp,
                }
            )

        cgmv_hp = (
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gdx_hp))),
            max(-MV_SEARCH_RADIUS, min(MV_SEARCH_RADIUS, _round_half_away_div2(gdy_hp))),
        )
        cdx_2d, cdy_2d = derive_chroma_mvs_v3(eff_has_mv_2d, eff_mv_dx_2d, eff_mv_dy_2d)
        cdx_1d = cdx_2d.ravel()
        cdy_1d = cdy_2d.ravel()

        # Reconstruct Cr
        cr_modes = modes_cr_frames[t]
        n_crm = int(
            np.sum(
                (cr_modes == CMODE3_DICT_FLAT)
                | (cr_modes == CMODE3_DICT_S1)
                | (cr_modes == CMODE3_DICT_S2)
            )
        )
        n_crs1 = int(np.sum((cr_modes == CMODE3_DICT_S1) | (cr_modes == CMODE3_DICT_S2)))
        n_crs2 = int(np.sum(cr_modes == CMODE3_DICT_S2))
        rec_cr_u8 = reconstruct_chroma_plane_v3(
            ncy=ncy,
            ncx=ncx,
            c_modes_1d=cr_modes,
            cgmv_hp=cgmv_hp,
            cdx_1d=cdx_1d,
            cdy_1d=cdy_1d,
            c_means_q=all_means_c[p_mc : p_mc + n_crm],
            c_gains_q=all_gains_c[p_cs1 : p_cs1 + n_crs1],
            c_ids=all_ids_c[p_cs1 : p_cs1 + n_crs1],
            c_gains2_q=all_gains_c2[p_cs2 : p_cs2 + n_crs2],
            c_ids2=all_ids_c2[p_cs2 : p_cs2 + n_crs2],
            prev_c_u8=prev_cr_u8,
            codebook=codebook,
            profile=prof,
            full_lut_c=full_lut_c,
            deblock_enabled=deblock_enabled,
        )
        p_mc += n_crm
        p_cs1 += n_crs1
        p_cs2 += n_crs2

        # Reconstruct Cb
        cb_modes = modes_cb_frames[t]
        n_cbm = int(
            np.sum(
                (cb_modes == CMODE3_DICT_FLAT)
                | (cb_modes == CMODE3_DICT_S1)
                | (cb_modes == CMODE3_DICT_S2)
            )
        )
        n_cbs1 = int(np.sum((cb_modes == CMODE3_DICT_S1) | (cb_modes == CMODE3_DICT_S2)))
        n_cbs2 = int(np.sum(cb_modes == CMODE3_DICT_S2))
        rec_cb_u8 = reconstruct_chroma_plane_v3(
            ncy=ncy,
            ncx=ncx,
            c_modes_1d=cb_modes,
            cgmv_hp=cgmv_hp,
            cdx_1d=cdx_1d,
            cdy_1d=cdy_1d,
            c_means_q=all_means_c[p_mc : p_mc + n_cbm],
            c_gains_q=all_gains_c[p_cs1 : p_cs1 + n_cbs1],
            c_ids=all_ids_c[p_cs1 : p_cs1 + n_cbs1],
            c_gains2_q=all_gains_c2[p_cs2 : p_cs2 + n_cbs2],
            c_ids2=all_ids_c2[p_cs2 : p_cs2 + n_cbs2],
            prev_c_u8=prev_cb_u8,
            codebook=codebook,
            profile=prof,
            full_lut_c=full_lut_c,
            deblock_enabled=deblock_enabled,
        )
        p_mc += n_cbm
        p_cs1 += n_cbs1
        p_cs2 += n_cbs2

        prev_y_u8 = rec_y_u8
        prev_cr_u8 = rec_cr_u8
        prev_cb_u8 = rec_cb_u8

        frames_bgr.append(ycrcb_420_to_bgr(rec_y_u8, rec_cr_u8, rec_cb_u8, orig_h, orig_w))

    frame_reconstruct_sec = max(1e-9, time.perf_counter() - t_r0)
    decode_sec = max(1e-9, time.perf_counter() - t_total0)

    return {
        "frames_bgr": frames_bgr,
        "audio_bytes": audio_bytes,
        "audio_codec": audio_codec,
        "header": header,
        "verified": True,
        "decode_sec": decode_sec,
        "decode_fps": n_frames / decode_sec,
        "decode_timing_breakdown": {
            "verify_and_read_sec": verify_and_read_sec,
            "entropy_decompress_sec": entropy_decompress_sec,
            "frame_reconstruct_sec": frame_reconstruct_sec,
        },
        "quadtree_maps": quadtree_maps,
        "scene_atoms_rec": scene_atoms_rec,
    }


# ---------------------------------------------------------------------------
# Visualization Helper: Quadtree Grid (32x32 / 16x16 / 8x8) + Mode Colors
# ---------------------------------------------------------------------------

def render_quadtree_overlay_v3(
    frame_bgr: np.ndarray,
    quadtree_map: Dict[str, Any],
    alpha: float = 0.38,
    grid_alpha: float = 0.55,
    show_legend: bool = True,
) -> np.ndarray:
    """
    Render BOTH the exact Quadtree block boundaries (`32x32`, `16x16`, `8x8`) AND semi-transparent
    mode colors onto `frame_bgr`:
      - Green          = HOLD (temporal duration)
      - Cyan / Blue    = GLOBAL / SHIFT (GMC & local half-pixel motion)
      - Magenta/Purple = SCENE (Adaptive Scene Dictionary intra or motion residual)
      - Orange         = UNIV (Universal Dictionary)
    """
    h, w = frame_bgr.shape[:2]
    q32_2d: np.ndarray = quadtree_map["q32_modes"]
    q16_2d: np.ndarray = quadtree_map["q16_modes"]
    y8_2d: np.ndarray = quadtree_map["y8_modes"]
    gmv_hp: Tuple[int, int] = quadtree_map.get("gmv_hp", (0, 0))

    ny32, nx32 = q32_2d.shape
    ny16, nx16 = q16_2d.shape
    ny8, nx8 = y8_2d.shape

    # Map every 8x8 tile to a visual color category:
    # 0=HOLD, 1=GLOBAL, 2=SHIFT, 3=SCENE, 4=UNIV
    q32_at_8 = np.repeat(np.repeat(q32_2d, 4, axis=0), 4, axis=1)
    q16_at_8 = np.repeat(np.repeat(q16_2d, 2, axis=0), 2, axis=1)

    cat_8 = np.zeros((ny8, nx8), dtype=np.uint8)
    is_hold = (q32_at_8 == Q32_HOLD) | (q16_at_8 == Q16_HOLD) | (y8_2d == Y8_HOLD)
    is_glob = (
        (q32_at_8 == Q32_GLOBAL)
        | (q16_at_8 == Q16_GLOBAL)
        | (y8_2d == Y8_GLOBAL)
        | (y8_2d == Y8_GLOBAL_RES_U)
    )
    is_shift = (
        (q32_at_8 == Q32_SHIFT)
        | (q16_at_8 == Q16_SHIFT)
        | (y8_2d == Y8_SHIFT)
        | (y8_2d == Y8_SHIFT_RES_U)
    )
    is_scene = (
        (y8_2d == Y8_SCENE_DICT)
        | (y8_2d == Y8_SCENE_S2)
        | (y8_2d == Y8_GLOBAL_RES_S)
        | (y8_2d == Y8_SHIFT_RES_S)
    )
    is_univ = (y8_2d == Y8_DICT_FLAT) | (y8_2d == Y8_DICT_S1) | (y8_2d == Y8_DICT_S2)

    cat_8[is_hold] = 0
    cat_8[is_glob] = 1
    cat_8[is_shift] = 2
    cat_8[is_scene] = 3
    cat_8[is_univ] = 4

    # BGR palette
    palette = np.array(
        [
            [60, 210, 75],   # 0: HOLD   -> Green
            [245, 215, 45],  # 1: GLOBAL -> Bright Cyan
            [230, 145, 25],  # 2: SHIFT  -> Deep Sky Blue
            [220, 60, 205],  # 3: SCENE  -> Magenta
            [25, 125, 250],  # 4: UNIV   -> Orange
        ],
        dtype=np.uint8,
    )
    color_grid = palette[cat_8]
    overlay_padded = np.repeat(np.repeat(color_grid, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)
    overlay = overlay_padded[:h, :w, :]

    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, overlay, alpha, 0.0)

    # Draw exact Quadtree boundaries onto a separate layer and alpha-blend cleanly!
    grid_layer = blended.copy()
    line_col_32 = (240, 245, 250)  # Crisp bright border for 32x32 superblocks
    line_col_16 = (205, 225, 235)  # Softer border for 16x16 splits
    line_col_8 = (170, 195, 210)   # Thin internal cross for 8x8 leaves

    # 32x32 outer grid
    for sy in range(ny32):
        y0 = sy * 32
        y1 = min(h - 1, y0 + 32)
        if y0 >= h:
            break
        for sx in range(nx32):
            x0 = sx * 32
            x1 = min(w - 1, x0 + 32)
            if x0 >= w:
                break
            cv2.rectangle(grid_layer, (x0, y0), (x1, y1), line_col_32, 1)

            if q32_2d[sy, sx] == Q32_SPLIT:
                # Draw 16x16 split cross inside this 32x32 superblock
                xm = x0 + 16
                ym = y0 + 16
                if xm < w:
                    cv2.line(grid_layer, (xm, y0), (xm, y1), line_col_16, 1)
                if ym < h:
                    cv2.line(grid_layer, (x0, ym), (x1, ym), line_col_16, 1)

                # Check each of the 4 child 16x16 blocks for Q16_SPLIT -> 8x8 cross
                for dy16 in range(2):
                    by16 = sy * 2 + dy16
                    cy0 = by16 * 16
                    cy1 = min(h - 1, cy0 + 16)
                    if cy0 >= h:
                        continue
                    for dx16 in range(2):
                        bx16 = sx * 2 + dx16
                        cx0 = bx16 * 16
                        cx1 = min(w - 1, cx0 + 16)
                        if cx0 >= w:
                            continue
                        if q16_2d[by16, bx16] == Q16_SPLIT:
                            cxm = cx0 + 8
                            cym = cy0 + 8
                            if cxm < w:
                                cv2.line(grid_layer, (cxm, cy0), (cxm, cy1), line_col_8, 1)
                            if cym < h:
                                cv2.line(grid_layer, (cx0, cym), (cx1, cym), line_col_8, 1)

    out = cv2.addWeighted(blended, 1.0 - grid_alpha, grid_layer, grid_alpha, 0.0)

    if show_legend and h >= 64 and w >= 220:
        total = float(max(1, ny8 * nx8))
        n32 = int(np.sum(q32_2d != Q32_SPLIT)) * 16
        n16 = int(np.sum((q16_2d != Q16_SPLIT) & (q16_2d != 255))) * 4
        n8 = int(np.sum(y8_2d != 255))
        p32 = 100.0 * n32 / total
        p16 = 100.0 * n16 / total
        p8 = 100.0 * n8 / total

        pct_h = 100.0 * float(np.sum(is_hold)) / total
        pct_mc = 100.0 * float(np.sum(is_glob | is_shift)) / total
        pct_sc = 100.0 * float(np.sum(is_scene)) / total
        pct_u = 100.0 * float(np.sum(is_univ)) / total

        qt_str = (
            f"QT: 32x32={p32:4.1f}%  16x16={p16:4.1f}%  8x8={p8:4.1f}%  "
            f"GMC=({gmv_hp[0]/2.0:+.1f},{gmv_hp[1]/2.0:+.1f})px"
        )
        legend_items = [
            ((60, 210, 75), f"HOLD {pct_h:4.1f}%"),
            ((245, 215, 45), f"GMC/SH {pct_mc:4.1f}%"),
            ((220, 60, 205), f"SCENE {pct_sc:4.1f}%"),
            ((25, 125, 250), f"UNIV {pct_u:4.1f}%"),
        ]

        if w >= 520:
            bar_h = 46
            bar_w = min(w, 600)
            roi = out[:bar_h, :bar_w]
            out[:bar_h, :bar_w] = cv2.addWeighted(roi, 0.25, np.zeros_like(roi), 0.75, 0.0)
            xs = [8, 134, 286, 424]
            for (color, label), x0 in zip(legend_items, xs):
                if x0 + 110 > w:
                    break
                cv2.rectangle(out, (x0, 6), (x0 + 12, 18), color, -1)
                cv2.putText(
                    out, label, (x0 + 17, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41, (245, 245, 245), 1, cv2.LINE_AA,
                )
            cv2.putText(
                out, qt_str, (8, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (200, 235, 255), 1, cv2.LINE_AA,
            )
        else:
            bar_h = 62
            bar_w = min(w, 356)
            roi = out[:bar_h, :bar_w]
            out[:bar_h, :bar_w] = cv2.addWeighted(roi, 0.25, np.zeros_like(roi), 0.75, 0.0)
            positions = [(8, 6), (166, 6), (8, 24), (166, 24)]
            for (color, label), (x0, y0) in zip(legend_items, positions):
                if x0 + 100 > w:
                    continue
                cv2.rectangle(out, (x0, y0), (x0 + 11, y0 + 11), color, -1)
                cv2.putText(
                    out, label, (x0 + 16, y0 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA,
                )
            qt_short = f"32:{p32:.0f}% 16:{p16:.0f}% 8:{p8:.0f}% GMC({gmv_hp[0]/2.0:+.1f},{gmv_hp[1]/2.0:+.1f})"
            cv2.putText(
                out, qt_short, (8, 53),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (200, 235, 255), 1, cv2.LINE_AA,
            )
    return out


# ---------------------------------------------------------------------------
# CLI Interface (encode / decode / inspect)
# ---------------------------------------------------------------------------

def _read_video_frames(
    video_path: str,
    max_frames: Optional[int] = None,
    start_sec: float = 0.0,
) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.0 or math.isnan(fps):
        fps = 24.0
    if start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_sec * fps)))
    frames: List[np.ndarray] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from: {video_path}")
    return frames, fps


def _print_diagnostics_v3(diag: Dict[str, Any]) -> None:
    qt = diag["quadtree_pct"]
    lf = diag["leaf_mode_pct"]
    p32 = qt["q32_hold"] + qt["q32_global"] + qt["q32_shift"]
    p16 = qt["q16_hold"] + qt["q16_global"] + qt["q16_shift"]
    p8 = qt["leaf_8x8"]
    print("=" * 78)
    print(
        f"  LaMosca-VQ (.lmvq3 v{LMVQ3_VERSION}) Encode Summary [{diag['profile']}] "
        f"| scene_dict={diag['enable_scene_dict']}({diag['scene_dict_size']}) "
        f"| audio={diag['audio_codec'] or 'none'} ({diag['audio_bytes']:,} B)"
    )
    print("=" * 78)
    print(f"  Output          : {diag['out_lmvq']}")
    print(f"  Resolution/FPS  : {diag['width']}x{diag['height']} @ {diag['fps']:.2f} fps ({diag['frame_count']} frames)")
    print(
        f"  Size            : {diag['lmvq_bytes']:,} B total "
        f"(video {diag['video_bytes']:,} B + audio {diag['audio_bytes']:,} B) | "
        f"ratio {diag['compression_ratio_vs_raw']:.2f}x | {diag['bpp']:.3f} bpp | {diag['bitrate_kbps']:.1f} kbps"
    )
    print(
        f"  Speed           : {diag['encode_sec']:.2f}s ({diag['encode_fps']:.2f} fps) "
        f"| scene_dict train: {diag['scene_dict_train_sec']:.2f}s ({diag['scene_dict_bytes']:,} B)"
    )
    print("-" * 78)
    print(
        f"  Quadtree Area   : 32x32={p32:5.1f}% (H={qt['q32_hold']:.1f}% G={qt['q32_global']:.1f}% S={qt['q32_shift']:.1f}%) | "
        f"16x16={p16:5.1f}% (H={qt['q16_hold']:.1f}% G={qt['q16_global']:.1f}% S={qt['q16_shift']:.1f}%) | "
        f"8x8={p8:5.1f}%"
    )
    print(
        f"  8x8 Leaf Modes  : HOLD={lf['hold']:.1f}% GLOB={lf['global']:.1f}% G_RES={lf['global_res']:.1f}% "
        f"SH={lf['shift']:.1f}% S_RES={lf['shift_res']:.1f}% SCENE={lf['scene_dict']:.1f}% UNIV={lf['univ_dict']:.1f}%"
    )
    print("  Stream Breakdown:")
    sb = diag["stream_breakdown_bytes"]
    total = max(1, diag["lmvq_bytes"])
    for k, v in sb.items():
        print(f"    - {k:<14}: {v:>9,} B ({100.0 * v / total:5.1f}%)")
    print("=" * 78)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lmvq_v3.py",
        description="LaMosca-VQ v3.0 Video Codec (Quadtree + GMC + Scene VQ + Integrated Audio, ZERO FFmpeg video)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode", help="Encode a video into a .lmvq3 file")
    p_enc.add_argument("input_video")
    p_enc.add_argument("output_lmvq3")
    p_enc.add_argument(
        "--codebook",
        default=str(Path(__file__).resolve().parent / "universal_codebook.npz"),
    )
    p_enc.add_argument("--profile", choices=list(PROFILES_V3.keys()), default="balanced")
    p_enc.add_argument("--max-frames", type=int, default=None)
    p_enc.add_argument("--start-sec", type=float, default=0.0)
    p_enc.add_argument("--fps", type=float, default=None)
    p_enc.add_argument("--no-scene-dict", action="store_true")
    p_enc.add_argument("--scene-dict-size", type=int, default=256)
    p_enc.add_argument("--no-audio", action="store_true")
    p_enc.add_argument("--scene-grid-png", default=None)

    p_dec = sub.add_parser("decode", help="Decode a .lmvq3 file")
    p_dec.add_argument("input_lmvq3")
    p_dec.add_argument(
        "--codebook",
        default=str(Path(__file__).resolve().parent / "universal_codebook.npz"),
    )
    p_dec.add_argument("--out-mp4", default=None)
    p_dec.add_argument("--out-dir", default=None)
    p_dec.add_argument("--overlay-dir", default=None)
    p_dec.add_argument("--scene-grid-png", default=None)

    p_ins = sub.add_parser("inspect", help="Verify checksums and inspect .lmvq3 metadata")
    p_ins.add_argument("input_lmvq3")

    args = parser.parse_args(argv)

    if args.cmd == "encode":
        diag = encode_video_v3(
            video_path=args.input_video,
            out_lmvq3=args.output_lmvq3,
            codebook_path=args.codebook,
            profile=args.profile,
            max_frames=args.max_frames,
            start_sec=args.start_sec,
            fps=args.fps,
            enable_scene_dict=not args.no_scene_dict,
            scene_dict_size=args.scene_dict_size,
            include_audio=not args.no_audio,
            return_diagnostics=True,
        )
        assert diag is not None
        _print_diagnostics_v3(diag)
        if args.scene_grid_png and diag["scene_atoms_rec"] is not None:
            render_scene_codebook_grid(diag["scene_atoms_rec"], args.scene_grid_png)
        return 0

    if args.cmd == "decode":
        want_maps = args.overlay_dir is not None
        res = decode_lmvq_v3(args.input_lmvq3, args.codebook, return_quadtree_maps=want_maps)
        frames = res["frames_bgr"]
        hdr = res["header"]
        tb = res["decode_timing_breakdown"]
        print(
            f"[OK] Decoded {len(frames)} frames ({hdr['width']}x{hdr['height']} @ "
            f"{hdr['fps']:.2f} fps, profile={hdr['profile']}, audio={res['audio_codec'] or 'none'}) "
            f"in {res['decode_sec']:.2f}s ({res['decode_fps']:.2f} fps) | "
            f"verify={tb['verify_and_read_sec']:.3f}s, lzma={tb['entropy_decompress_sec']:.3f}s, "
            f"synth={tb['frame_reconstruct_sec']:.3f}s"
        )
        if args.out_mp4:
            export_decoded_mp4(
                frames, hdr["fps"], args.out_mp4, res["audio_bytes"], res["audio_codec"]
            )
            print(f"  Exported playable MP4 to {args.out_mp4}")
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(frames):
                cv2.imwrite(str(out_dir / f"frame_{idx:05d}.png"), fr)
        if args.overlay_dir and res["quadtree_maps"] is not None:
            ov_dir = Path(args.overlay_dir)
            ov_dir.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(frames):
                ov = render_quadtree_overlay_v3(fr, res["quadtree_maps"][idx])
                cv2.imwrite(str(ov_dir / f"overlay_{idx:05d}.png"), ov)
        if args.scene_grid_png and res["scene_atoms_rec"] is not None:
            render_scene_codebook_grid(res["scene_atoms_rec"], args.scene_grid_png)
        return 0

    if args.cmd == "inspect":
        info = inspect_lmvq_v3(args.input_lmvq3)
        hdr = info["header"]
        print("=" * 78)
        print("  LaMosca-VQ v3.0 Container Inspect — VERIFIED (CRC32 + BLAKE2b-256 OK)")
        print("=" * 78)
        print(f"  File            : {info['file']}")
        print(
            f"  Version/Profile : v{hdr['version']} / {hdr['profile']} "
            f"(scene_dict={hdr['enable_scene_dict']}({hdr['scene_dict_size']}), "
            f"audio={hdr['audio_codec'] or 'none'})"
        )
        print(f"  Resolution/FPS  : {hdr['width']}x{hdr['height']} @ {hdr['fps']:.2f} fps ({hdr['frame_count']} frames)")
        print(f"  Codebook Hash   : {hdr['codebook_hash_hex']}")
        print(f"  BLAKE2b-256     : {hdr['blake2b_256_hex']}")
        print(f"  CRC32           : 0x{hdr['crc32_hex']}")
        print(
            f"  Size            : {info['lmvq_bytes']:,} B "
            f"(video {info['video_bytes']:,} B + audio {info['audio_bytes']:,} B | "
            f"{info['bpp']:.3f} bpp | {info['bitrate_kbps']:.1f} kbps)"
        )
        print("  Stream Breakdown:")
        sb = info["stream_breakdown_bytes"]
        total = max(1, info["lmvq_bytes"])
        for k, v in sb.items():
            print(f"    - {k:<14}: {v:>9,} B ({100.0 * v / total:5.1f}%)")
        print("=" * 78)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
