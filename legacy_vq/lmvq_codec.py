#!/usr/bin/env python3
"""
LaMosca-VQ (LMVQ) v1.0 — Experimental Custom Video Codec (100% Pure Python/NumPy/PyTorch)
=========================================================================================
ZERO FFmpeg / ZERO H.264 / ZERO AV1 for compression or decompression!
OpenCV (cv2) is used strictly for raw RGB/BGR frame I/O and BGR <-> YCrCb color conversion.

Core Architecture:
  1. Universal Tile / Micro-Texture Library (`universal_codebook.npz`):
     - `y_stage1`: (4096, 64) float32, zero-mean, unit L2-norm luminance atoms
     - `y_stage2`: (1024, 64) float32, zero-mean, unit L2-norm residual atoms (RVQ Stage 2)
     - `c_stage1`: (512, 64)  float32, zero-mean, unit L2-norm chroma atoms
     - Signed Gain-Shape VQ effectively doubles dictionary coverage (e.g. 4096 -> 8192 patterns).
     - The codebook lives universally on encoder & decoder and is NEVER stored in `.lmvq` files
       (verified via 8-byte BLAKE2b hash in the `.lmvq` header).

  2. Temporal Duration (`HOLD`) + Spatial Shift (`SHIFT` / `SHIFT_RES`) + Universal VQ (`DICT`):
     - Every 8x8 Y tile chooses among:
         0: HOLD       — Unchanged from `prev_rec` (0 payload bytes; transposed along time!)
         1: SHIFT      — Vectorized hierarchical motion search in [-12, +12] on `prev_rec`
         2: DICT_FLAT  — Mean only (flat tile, no gain/atom emitted)
         3: DICT_S1    — Mean + Stage-1 Gain-Shape VQ (`y_stage1`)
         4: DICT_S2    — Mean + Stage-1 + Stage-2 Residual VQ (`y_stage1` + `y_stage2`)
         5: SHIFT_RES  — SHIFT + 1 residual atom from `y_stage2`
     - Chroma planes (`Cr`, `Cb`, 4:2:0, 8x8 tiles):
         0: C_HOLD     — Unchanged from previous reconstructed chroma plane
         1: C_SHIFT    — Free half-pixel bilinear MV reuse from 2x2 Y tiles (0 extra MV bits!)
         2: C_DICT_FLAT
         3: C_DICT_S1  — Mean + Gain-Shape VQ (`c_stage1`)
         4: C_DICT_S2  — Mean + Stage-1 (`c_stage1`) + Stage-2 RVQ (`y_stage2`) on sharp color edges

  3. Lightweight Deterministic Integer In-Loop Deblocking:
     - 4-tap integer loop filter applied strictly to the 2 boundary pixels across adjacent 8x8
       tiles when luminance jump < threshold (eliminates grid seams without blurring real edges).
     - Identical in encoder and decoder -> 100% bit-exact zero-drift reconstruction.

  4. Proprietary `.lmvq` v1.0 Container:
     - 48-byte Header (magic `LMVQ`, version, profile, flags, dims, fps, frames, keyint, codebook_hash)
     - Independently LZMA2-compressed typed streams (modes transposed `(tile_idx, frame_idx)` to
       maximize temporal HOLD runs, delta-coded MVs & means, gains, split lo/hi token IDs, chroma)
     - 44-byte Footer (`total_size` uint64 + `BLAKE2b-256` 32B + `CRC32` 4B)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import lzma
import math
import os
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants & Format Definitions
# ---------------------------------------------------------------------------

LMVQ_MAGIC = b"LMVQ"
LMVQ_VERSION = 1
BLOCK_SIZE = 8
MV_SEARCH_RADIUS = 12  # [-12, +12] pixels

# Y-plane 8x8 tile modes
MODE_HOLD = 0
MODE_SHIFT = 1
MODE_DICT_FLAT = 2
MODE_DICT_S1 = 3
MODE_DICT_S2 = 4
MODE_SHIFT_RES = 5

# Chroma (Cr/Cb 4:2:0) 8x8 tile modes
CMODE_HOLD = 0
CMODE_SHIFT = 1
CMODE_DICT_FLAT = 2
CMODE_DICT_S1 = 3
CMODE_DICT_S2 = 4

# Stream IDs inside .lmvq payload
STREAM_Y_MODES = 0
STREAM_Y_MV_DX = 1
STREAM_Y_MV_DY = 2
STREAM_Y_MEANS = 3
STREAM_Y_GAINS1 = 4
STREAM_Y_ID1_LO = 5
STREAM_Y_ID1_HI = 6
STREAM_Y_GAINS2 = 7
STREAM_Y_ID2_LO = 8
STREAM_Y_ID2_HI = 9
STREAM_C_MODES = 10
STREAM_C_MEANS = 11
STREAM_C_GAINS = 12
STREAM_C_ID_LO = 13
STREAM_C_ID_HI = 14
STREAM_C_GAINS2 = 15
STREAM_C_ID2_LO = 16
STREAM_C_ID2_HI = 17

NUM_STREAMS = 18

# Binary struct formats (little-endian)
# Header (48 bytes):
#   magic(4s), version(H), profile_id(B), flags(B),
#   width(I), height(I), fps_num(I), fps_den(I),
#   frame_count(I), keyint(H), block_size(B), reserved(B),
#   codebook_hash(8s), stream_count(I), reserved2(I)
HEADER_STRUCT = struct.Struct("<4sHBBIIIIIHBB8sII")
assert HEADER_STRUCT.size == 48

# Per-stream entry header (9 bytes): stream_id(B), raw_len(I), comp_len(I)
STREAM_HDR_STRUCT = struct.Struct("<BII")
assert STREAM_HDR_STRUCT.size == 9

# Footer (44 bytes): total_size(Q), blake2b_256(32s), crc32(I)
FOOTER_STRUCT = struct.Struct("<Q32sI")
assert FOOTER_STRUCT.size == 44

FLAG_RVQ2 = 1 << 0
FLAG_SHIFT_RES = 1 << 1
FLAG_DEBLOCK = 1 << 2

LZMA_RAW_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 6}]


# ---------------------------------------------------------------------------
# Codec Profiles
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ProfileConfig:
    profile_id: int
    name: str
    keyint: int
    # Y temporal HOLD thresholds
    hold_mse_thresh: float
    hold_max_diff: float
    # Y spatial SHIFT thresholds
    shift_mse_thresh: float
    shift_improve_ratio: float
    enable_shift_res: bool
    shift_res_thresh: float
    shift_res_accept_mse: float
    # Y DICT Gain-Shape RVQ parameters
    q_mean_y: int
    flat_thresh_y: float
    gain_step_y1: float
    enable_rvq2: bool
    rvq2_mse_thresh: float
    gain_step_y2: float
    # Chroma (Cr/Cb 4:2:0) parameters
    q_mean_c: int
    chroma_hold_mse: float
    chroma_hold_max_diff: float
    chroma_shift_mse: float
    chroma_flat_thresh: float
    gain_step_c: float
    enable_chroma_rvq2: bool
    chroma_rvq2_mse_thresh: float
    # In-loop deblocking parameters
    deblock_enabled: bool
    deblock_thresh_y: int
    deblock_max_delta_y: int
    deblock_thresh_c: int
    deblock_max_delta_c: int


PROFILES: Dict[str, ProfileConfig] = {
    "compact": ProfileConfig(
        profile_id=0,
        name="compact",
        keyint=150,
        hold_mse_thresh=18.0,
        hold_max_diff=18.0,
        shift_mse_thresh=24.0,
        shift_improve_ratio=0.80,
        enable_shift_res=False,
        shift_res_thresh=0.0,
        shift_res_accept_mse=0.0,
        q_mean_y=2,
        flat_thresh_y=18.0,
        gain_step_y1=10.0,
        enable_rvq2=False,
        rvq2_mse_thresh=1e9,
        gain_step_y2=8.0,
        q_mean_c=2,
        chroma_hold_mse=14.0,
        chroma_hold_max_diff=14.0,
        chroma_shift_mse=16.0,
        chroma_flat_thresh=16.0,
        gain_step_c=8.0,
        enable_chroma_rvq2=False,
        chroma_rvq2_mse_thresh=1e9,
        deblock_enabled=True,
        deblock_thresh_y=16,
        deblock_max_delta_y=4,
        deblock_thresh_c=12,
        deblock_max_delta_c=3,
    ),
    "balanced": ProfileConfig(
        profile_id=1,
        name="balanced",
        keyint=120,
        hold_mse_thresh=8.0,
        hold_max_diff=12.0,
        shift_mse_thresh=12.0,
        shift_improve_ratio=0.85,
        enable_shift_res=True,
        shift_res_thresh=45.0,
        shift_res_accept_mse=16.0,
        q_mean_y=1,
        flat_thresh_y=12.0,
        gain_step_y1=6.0,
        enable_rvq2=True,
        rvq2_mse_thresh=35.0,
        gain_step_y2=5.0,
        q_mean_c=2,
        chroma_hold_mse=6.0,
        chroma_hold_max_diff=10.0,
        chroma_shift_mse=10.0,
        chroma_flat_thresh=10.0,
        gain_step_c=5.0,
        enable_chroma_rvq2=True,
        chroma_rvq2_mse_thresh=18.0,
        deblock_enabled=True,
        deblock_thresh_y=12,
        deblock_max_delta_y=3,
        deblock_thresh_c=8,
        deblock_max_delta_c=2,
    ),
    "faithful": ProfileConfig(
        profile_id=2,
        name="faithful",
        keyint=90,
        hold_mse_thresh=2.5,
        hold_max_diff=7.0,
        shift_mse_thresh=4.5,
        shift_improve_ratio=0.90,
        enable_shift_res=True,
        shift_res_thresh=35.0,
        shift_res_accept_mse=6.5,
        q_mean_y=1,
        flat_thresh_y=6.0,
        gain_step_y1=3.0,
        enable_rvq2=True,
        rvq2_mse_thresh=10.0,
        gain_step_y2=2.5,
        q_mean_c=1,
        chroma_hold_mse=2.0,
        chroma_hold_max_diff=6.0,
        chroma_shift_mse=4.5,
        chroma_flat_thresh=5.0,
        gain_step_c=2.5,
        enable_chroma_rvq2=True,
        chroma_rvq2_mse_thresh=5.0,
        deblock_enabled=True,
        deblock_thresh_y=8,
        deblock_max_delta_y=2,
        deblock_thresh_c=6,
        deblock_max_delta_c=1,
    ),
}

PROFILE_BY_ID: Dict[int, ProfileConfig] = {p.profile_id: p for p in PROFILES.values()}


# ---------------------------------------------------------------------------
# Companded Signed Gain Quantizer (int8 in [-127, +127], 0 = zero gain)
# ---------------------------------------------------------------------------

def build_gain_lut(base_step: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build deterministic symmetric piecewise-linear gain LUT for signed int8 q in [-127, 127].
    Covers the full theoretical 8x8 L2-norm dynamic range [0, 1020+] with fine low-amplitude
    resolution while using only 1 byte per quantized gain.

    Returns:
        pos_lut: float32 array of shape (128,) for k = 0..127 (monotonically increasing, pos_lut[0]=0.0)
        full_lut: float32 array of shape (255,) indexed by (q + 127) for q in [-127, +127]
    """
    pos = np.zeros(128, dtype=np.float32)
    if base_step >= 8.0:
        # Uniform covers >= 1016 directly
        for k in range(1, 128):
            pos[k] = k * base_step
    elif base_step >= 5.0:
        # Fine up to k=80, then 2x step up to k=127 (covers > 1040)
        for k in range(1, 128):
            if k <= 80:
                pos[k] = k * base_step
            else:
                pos[k] = 80 * base_step + (k - 80) * (base_step * 2.2)
    else:
        # High-precision faithful mode: 3 segments covering > 1020
        for k in range(1, 128):
            if k <= 64:
                pos[k] = k * base_step
            elif k <= 100:
                pos[k] = 64 * base_step + (k - 64) * (base_step * 2.6)
            else:
                pos[k] = 64 * base_step + 36 * (base_step * 2.6) + (k - 100) * (base_step * 7.0)

    full = np.empty(255, dtype=np.float32)
    full[127:] = pos
    full[:127] = -pos[127:0:-1]
    return pos, full


def quantize_gains(vals: np.ndarray, pos_lut: np.ndarray) -> np.ndarray:
    """Quantize float32 signed gain array to int8 in [-127, +127] using nearest LUT entry."""
    if vals.size == 0:
        return np.empty(0, dtype=np.int8)
    abs_v = np.abs(vals).astype(np.float32, copy=False)
    # Midpoints between consecutive positive LUT levels
    mids = 0.5 * (pos_lut[:-1] + pos_lut[1:])
    idx = np.searchsorted(mids, abs_v, side="right").astype(np.int16)
    signed = np.where(vals < 0.0, -idx, idx)
    return np.clip(signed, -127, 127).astype(np.int8)


def dequantize_gains(q: np.ndarray, full_lut: np.ndarray) -> np.ndarray:
    """Dequantize int8 gain codes [-127, +127] back to float32 via LUT."""
    if q.size == 0:
        return np.empty(0, dtype=np.float32)
    return full_lut[q.astype(np.int16) + 127]


# ---------------------------------------------------------------------------
# Universal Codebook Loader
# ---------------------------------------------------------------------------

class UniversalCodebook:
    """Loads and validates `universal_codebook.npz` and prepares CPU PyTorch matrices."""

    def __init__(self, codebook_path: Union[str, os.PathLike]) -> None:
        self.path = Path(codebook_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Universal codebook not found: {self.path}")

        raw_bytes = self.path.read_bytes()
        self.codebook_hash: bytes = hashlib.blake2b(raw_bytes, digest_size=32).digest()[:8]

        with np.load(self.path, allow_pickle=False) as data:
            required = ("y_stage1", "y_stage2", "c_stage1", "block_size")
            missing = [k for k in required if k not in data]
            if missing:
                raise ValueError(f"Codebook {self.path} missing required keys: {missing}")

            block_size = int(np.asarray(data["block_size"]).item())
            if block_size != BLOCK_SIZE:
                raise ValueError(f"Expected block_size={BLOCK_SIZE}, got {block_size}")

            self.y_stage1: np.ndarray = np.ascontiguousarray(data["y_stage1"], dtype=np.float32)
            self.y_stage2: np.ndarray = np.ascontiguousarray(data["y_stage2"], dtype=np.float32)
            self.c_stage1: np.ndarray = np.ascontiguousarray(data["c_stage1"], dtype=np.float32)

        for name, arr in (
            ("y_stage1", self.y_stage1),
            ("y_stage2", self.y_stage2),
            ("c_stage1", self.c_stage1),
        ):
            if arr.ndim != 2 or arr.shape[1] != 64:
                raise ValueError(f"Codebook '{name}' must have shape (K, 64), got {arr.shape}")
            if not (1 <= arr.shape[0] <= 65535):
                raise ValueError(f"Codebook '{name}' size {arr.shape[0]} out of uint16 range")

        # Transposed CPU float32 tensors for fast torch.mm nearest-neighbor search
        self.y_stage1_T = torch.from_numpy(self.y_stage1).t().contiguous()
        self.y_stage2_T = torch.from_numpy(self.y_stage2).t().contiguous()
        self.c_stage1_T = torch.from_numpy(self.c_stage1).t().contiguous()

    @property
    def k_y1(self) -> int:
        return int(self.y_stage1.shape[0])

    @property
    def k_y2(self) -> int:
        return int(self.y_stage2.shape[0])

    @property
    def k_c1(self) -> int:
        return int(self.c_stage1.shape[0])


# ---------------------------------------------------------------------------
# Color Space, Padding & Block Helpers
# ---------------------------------------------------------------------------

def pad_dimensions(h: int, w: int) -> Tuple[int, int, int, int]:
    """Return (h_pad, w_pad, pad_bottom, pad_right) padded to multiples of 16."""
    pad_b = (16 - (h % 16)) % 16
    pad_r = (16 - (w % 16)) % 16
    return h + pad_b, w + pad_r, pad_b, pad_r


def bgr_to_ycrcb_420(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pad BGR frame to multiple of 16 (edge-replicated), convert to YCrCb,
    and subsample Cr, Cb to 4:2:0 (half width x half height) via exact 2x2 averaging.
    Returns (Y, Cr, Cb) as float32 arrays: Y=(H_pad, W_pad), Cr/Cb=(H_pad//2, W_pad//2).
    """
    h, w = frame_bgr.shape[:2]
    h_pad, w_pad, pad_b, pad_r = pad_dimensions(h, w)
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


def ycrcb_420_to_bgr(
    y_u8: np.ndarray,
    cr_u8: np.ndarray,
    cb_u8: np.ndarray,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """Reconstruct BGR uint8 frame of exact shape (orig_h, orig_w, 3) from 4:2:0 planes."""
    h_pad, w_pad = y_u8.shape
    cr_up = cv2.resize(cr_u8, (w_pad, h_pad), interpolation=cv2.INTER_LINEAR)
    cb_up = cv2.resize(cb_u8, (w_pad, h_pad), interpolation=cv2.INTER_LINEAR)
    ycrcb = np.empty((h_pad, w_pad, 3), dtype=np.uint8)
    ycrcb[:, :, 0] = y_u8
    ycrcb[:, :, 1] = cr_up
    ycrcb[:, :, 2] = cb_up
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    if h_pad != orig_h or w_pad != orig_w:
        return np.ascontiguousarray(bgr[:orig_h, :orig_w, :])
    return bgr


def plane_to_blocks(plane: np.ndarray) -> np.ndarray:
    """Convert 2D plane (H, W) into (ny*nx, 64) 8x8 flattened blocks."""
    h, w = plane.shape
    ny, nx = h // 8, w // 8
    return np.ascontiguousarray(
        plane.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(ny * nx, 64)
    )


def blocks_to_plane(blocks: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Convert (ny*nx, 64) blocks back to 2D plane (ny*8, nx*8)."""
    return np.ascontiguousarray(
        blocks.reshape(ny, nx, 8, 8).transpose(0, 2, 1, 3).reshape(ny * 8, nx * 8)
    )


# ---------------------------------------------------------------------------
# Lightweight Deterministic Integer In-Loop Deblocking Filter (100% NumPy)
# ---------------------------------------------------------------------------

def deblock_plane_u8(plane_u8: np.ndarray, thresh: int, max_delta: int) -> np.ndarray:
    """
    Soft 4-tap integer loop filter applied strictly to the 2 boundary pixels (p0, q0)
    on either side of every 8x8 tile boundary whenever the jump is below `thresh`
    and inner gradients are smooth (preserves linear ramps and sharp real object edges).

    Uses pure int32 arithmetic -> 100% deterministic & bit-exact between encoder and decoder.
    """
    if thresh <= 0 or max_delta <= 0:
        return plane_u8

    h, w = plane_u8.shape
    img = plane_u8.astype(np.int32, copy=True)
    inner_thresh = max(1, (thresh * 3) >> 2)

    # 1. Filter across vertical 8x8 boundaries: x = 8, 16, ..., w - 8
    if w > 8:
        xs = np.arange(8, w, 8)
        p1 = img[:, xs - 2]
        p0 = img[:, xs - 1]
        q0 = img[:, xs]
        q1 = img[:, xs + 1]

        diff = q0 - p0
        abs_diff = np.abs(diff)
        dp = np.abs(p0 - p1)
        dq = np.abs(q1 - q0)
        mask = (abs_diff > 0) & (abs_diff < thresh) & (dp < inner_thresh) & (dq < inner_thresh)

        delta = (4 * diff + (p1 - q1) + 4) >> 3
        delta = np.clip(delta, -max_delta, max_delta)
        delta = np.where(mask, delta, 0)

        img[:, xs - 1] = np.clip(p0 + delta, 0, 255)
        img[:, xs] = np.clip(q0 - delta, 0, 255)

    # 2. Filter across horizontal 8x8 boundaries: y = 8, 16, ..., h - 8
    if h > 8:
        ys = np.arange(8, h, 8)
        p1 = img[ys - 2, :]
        p0 = img[ys - 1, :]
        q0 = img[ys, :]
        q1 = img[ys + 1, :]

        diff = q0 - p0
        abs_diff = np.abs(diff)
        dp = np.abs(p0 - p1)
        dq = np.abs(q1 - q0)
        mask = (abs_diff > 0) & (abs_diff < thresh) & (dp < inner_thresh) & (dq < inner_thresh)

        delta = (4 * diff + (p1 - q1) + 4) >> 3
        delta = np.clip(delta, -max_delta, max_delta)
        delta = np.where(mask, delta, 0)

        img[ys - 1, :] = np.clip(p0 + delta, 0, 255)
        img[ys, :] = np.clip(q0 - delta, 0, 255)

    return img.astype(np.uint8)


# ---------------------------------------------------------------------------
# Fast Vectorized Motion Search & Block Fetching (NumPy)
# ---------------------------------------------------------------------------

def _build_padded_plane_index(
    prev_u8: np.ndarray,
    tile_indices: np.ndarray,
    nx: int,
    radius: int = MV_SEARCH_RADIUS,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Edge-pad `prev_u8` by `radius` and precompute 1D flat indices `(M, 64)` for `tile_indices`.
    Any shift `(dx, dy)` in `[-radius, +radius]` is fetched in a single 1D gather:
        `prev_flat[idx_64 + (dy * stride + dx)]`.
    """
    prev_pad = np.pad(prev_u8, radius, mode="edge")
    stride = int(prev_pad.shape[1])
    prev_flat = np.ascontiguousarray(prev_pad).ravel()

    by = tile_indices // nx
    bx = tile_indices % nx
    base_flat = (by * 8 + radius) * stride + (bx * 8 + radius)

    ar8 = np.arange(8, dtype=np.int32)
    tile_offsets = (ar8[:, None] * stride + ar8[None, :]).ravel()  # (64,)
    idx_64 = base_flat.astype(np.int32)[:, None] + tile_offsets[None, :]  # (M, 64)
    return prev_flat, idx_64, stride


def fetch_shifted_blocks(
    prev_u8: np.ndarray,
    tile_indices: np.ndarray,
    nx: int,
    dx: np.ndarray,
    dy: np.ndarray,
    radius: int = MV_SEARCH_RADIUS,
) -> np.ndarray:
    """Fetch shifted 8x8 blocks (M, 64) uint8 from `prev_u8` identically in encoder & decoder."""
    if tile_indices.size == 0:
        return np.empty((0, 64), dtype=np.uint8)
    prev_flat, idx_64, stride = _build_padded_plane_index(prev_u8, tile_indices, nx, radius)
    shifts = (dy.astype(np.int32) * stride + dx.astype(np.int32))[:, None]
    return prev_flat[idx_64 + shifts]


def fetch_shifted_blocks_halfpel(
    prev_u8: np.ndarray,
    tile_indices: np.ndarray,
    nx: int,
    dx_half: np.ndarray,
    dy_half: np.ndarray,
    radius: int = MV_SEARCH_RADIUS,
) -> np.ndarray:
    """
    Fetch half-pixel bilinear shifted 8x8 blocks (M, 64) uint8 from `prev_u8` using
    100% deterministic integer arithmetic (`dx_half, dy_half` in half-pixel units, i.e.,
    4:2:0 chroma displacement in full-luma-pixel units, 0 extra MV bits!).
    """
    if tile_indices.size == 0:
        return np.empty((0, 64), dtype=np.uint8)
    prev_flat, idx_64, stride = _build_padded_plane_index(prev_u8, tile_indices, nx, radius)
    dxh = dx_half.astype(np.int32)
    dyh = dy_half.astype(np.int32)
    x0 = dxh >> 1
    fx = dxh & 1
    y0 = dyh >> 1
    fy = dyh & 1

    s00 = (y0 * stride + x0)[:, None]
    s01 = (y0 * stride + (x0 + fx))[:, None]
    s10 = ((y0 + fy) * stride + x0)[:, None]
    s11 = ((y0 + fy) * stride + (x0 + fx))[:, None]

    p00 = prev_flat[idx_64 + s00].astype(np.uint16)
    p01 = prev_flat[idx_64 + s01].astype(np.uint16)
    p10 = prev_flat[idx_64 + s10].astype(np.uint16)
    p11 = prev_flat[idx_64 + s11].astype(np.uint16)
    return ((p00 + p01 + p10 + p11 + 2) >> 2).astype(np.uint8)


def vectorized_motion_search(
    cur_blocks_f32: np.ndarray,
    prev_y_u8: np.ndarray,
    tile_indices: np.ndarray,
    nx: int,
    radius: int = MV_SEARCH_RADIUS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fully vectorized 3-stage coarse-to-fine motion search in [-radius, +radius] ([-12, +12]):
      Stage 1 (Coarse, step 4): 25 grid offsets {-8,-4,0,+4,+8}^2 + 4 cardinal ±12 offsets
      Stage 2 (Medium, step 2): 8 neighbors {-2, 0, +2}^2 around each tile's coarse winner
      Stage 3 (Fine,   step 1): 8 neighbors {-1, 0, +1}^2 around each tile's medium winner

    Returns:
        best_dx: (M,) int8
        best_dy: (M,) int8
        best_mse: (M,) float32
        best_blocks_f32: (M, 64) float32
    """
    m = int(tile_indices.size)
    if m == 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float32),
            np.empty((0, 64), dtype=np.float32),
        )

    prev_flat_u8, idx_64, stride = _build_padded_plane_index(prev_y_u8, tile_indices, nx, radius)
    prev_flat = prev_flat_u8.astype(np.float32)

    best_mse = np.full(m, np.inf, dtype=np.float32)
    best_dx = np.zeros(m, dtype=np.int32)
    best_dy = np.zeros(m, dtype=np.int32)

    # Stage 1: Coarse grid (step 4) + cardinal extremes (±12)
    coarse_offsets: List[Tuple[int, int]] = [
        (dx, dy)
        for dy in (-8, -4, 0, 4, 8)
        for dx in (-8, -4, 0, 4, 8)
        if not (dx == 0 and dy == 0)
    ]
    coarse_offsets.extend([(-12, 0), (12, 0), (0, -12), (0, 12)])

    for dx, dy in coarse_offsets:
        cand = prev_flat[idx_64 + (dy * stride + dx)]
        diff = cur_blocks_f32 - cand
        mse = np.mean(diff * diff, axis=1)
        better = mse < best_mse
        if np.any(better):
            best_mse[better] = mse[better]
            best_dx[better] = dx
            best_dy[better] = dy

    # Stage 2 (step 2) and Stage 3 (step 1) around each tile's current best
    for step in (2, 1):
        cx = best_dx.copy()
        cy = best_dy.copy()
        for ddy in (-step, 0, step):
            for ddx in (-step, 0, step):
                if ddx == 0 and ddy == 0:
                    continue
                ndx = np.clip(cx + ddx, -radius, radius)
                ndy = np.clip(cy + ddy, -radius, radius)
                # Exclude (0, 0) since that's HOLD
                zero_mask = (ndx == 0) & (ndy == 0)
                shifts = (ndy * stride + ndx)[:, None]
                cand = prev_flat[idx_64 + shifts]
                diff = cur_blocks_f32 - cand
                mse = np.mean(diff * diff, axis=1)
                if np.any(zero_mask):
                    mse[zero_mask] = np.inf
                better = mse < best_mse
                if np.any(better):
                    best_mse[better] = mse[better]
                    best_dx[better] = ndx[better]
                    best_dy[better] = ndy[better]

    # Fetch winning blocks once
    final_shifts = (best_dy * stride + best_dx)[:, None]
    best_blocks = prev_flat[idx_64 + final_shifts]
    return best_dx.astype(np.int8), best_dy.astype(np.int8), best_mse, best_blocks


# ---------------------------------------------------------------------------
# Fast Batched Gain-Shape VQ Search via PyTorch CPU `torch.mm`
# ---------------------------------------------------------------------------

@torch.no_grad()
def vq_signed_search(
    residuals_f32: np.ndarray,
    atoms_T: torch.Tensor,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact L2-optimal signed Gain-Shape VQ nearest-neighbor search using batched `torch.mm`.
    Since dictionary atoms have unit L2 norm (||a||_2 = 1), for each input vector x:
        id* = argmax_k |x · a_k|,   gain* = x · a_{id*}
    Sign of gain* doubles effective pattern capacity (K -> 2K patterns).

    Returns:
        best_ids: (N,) uint16
        best_gains: (N,) float32 (signed)
    """
    n = int(residuals_f32.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32)

    best_ids = np.empty(n, dtype=np.uint16)
    best_gains = np.empty(n, dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x_t = torch.from_numpy(np.ascontiguousarray(residuals_f32[start:end], dtype=np.float32))
        dots = torch.mm(x_t, atoms_T)  # (B, K)
        abs_dots = dots.abs()
        idx = torch.argmax(abs_dots, dim=1)  # (B,)
        signed_g = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        best_ids[start:end] = idx.numpy().astype(np.uint16)
        best_gains[start:end] = signed_g.numpy()

    return best_ids, best_gains


# ---------------------------------------------------------------------------
# Shared Deterministic Reconstruction Helpers (Used Identically by Enc & Dec)
# ---------------------------------------------------------------------------

def derive_chroma_mvs(
    y_modes_2d: np.ndarray,
    y_mv_dx_2d: np.ndarray,
    y_mv_dy_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Derive 4:2:0 chroma motion vectors (ncy, ncx) in HALF-chroma-pixel units (= exact full Y
    pixel units!) for FREE (0 extra MV bits) by averaging active Y motion vectors across each
    2x2 group of Y tiles. Uses pure integer arithmetic for 100% bit-exact determinism.
    """
    ny, nx = y_modes_2d.shape
    ncy, ncx = ny // 2, nx // 2
    active = (y_modes_2d == MODE_SHIFT) | (y_modes_2d == MODE_SHIFT_RES)

    act_g = active.reshape(ncy, 2, ncx, 2).astype(np.int32)
    dx_g = np.where(active, y_mv_dx_2d.astype(np.int32), 0).reshape(ncy, 2, ncx, 2)
    dy_g = np.where(active, y_mv_dy_2d.astype(np.int32), 0).reshape(ncy, 2, ncx, 2)

    cnt = act_g.sum(axis=(1, 3))
    sum_dx = dx_g.sum(axis=(1, 3))
    sum_dy = dy_g.sum(axis=(1, 3))

    # Deterministic integer round-to-nearest of (sum / cnt) -> half-chroma-pixel units!
    denom = np.where(cnt > 0, cnt, 1)
    half_c = cnt >> 1
    cdx = np.where(
        cnt > 0,
        np.where(sum_dx >= 0, (sum_dx + half_c) // denom, -((-sum_dx + half_c) // denom)),
        0,
    )
    cdy = np.where(
        cnt > 0,
        np.where(sum_dy >= 0, (sum_dy + half_c) // denom, -((-sum_dy + half_c) // denom)),
        0,
    )
    return (
        np.clip(cdx, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
        np.clip(cdy, -MV_SEARCH_RADIUS, MV_SEARCH_RADIUS).astype(np.int8),
    )


def reconstruct_y_plane(
    ny: int,
    nx: int,
    modes_1d: np.ndarray,
    mv_dx: np.ndarray,
    mv_dy: np.ndarray,
    means_q: np.ndarray,
    gains1_q: np.ndarray,
    ids1: np.ndarray,
    gains2_q: np.ndarray,
    ids2: np.ndarray,
    prev_y_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    profile: ProfileConfig,
    full_lut_y1: np.ndarray,
    full_lut_y2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct Y plane (uint8, post-deblocking) strictly from quantized symbols.
    Called identically by both encoder and decoder -> guaranteed zero drift!

    Returns:
        rec_y_u8: (ny*8, nx*8) uint8
        mv_dx_2d: (ny, nx) int8
        mv_dy_2d: (ny, nx) int8
    """
    n_tiles = ny * nx
    rec_blocks = np.empty((n_tiles, 64), dtype=np.float32)
    mv_dx_full = np.zeros(n_tiles, dtype=np.int8)
    mv_dy_full = np.zeros(n_tiles, dtype=np.int8)

    # 1. HOLD tiles
    hold_idx = np.flatnonzero(modes_1d == MODE_HOLD)
    if hold_idx.size > 0:
        if prev_y_u8 is None:
            raise ValueError("Corrupt stream: MODE_HOLD encountered on frame with no prev_y")
        prev_blocks = plane_to_blocks(prev_y_u8)
        rec_blocks[hold_idx] = prev_blocks[hold_idx].astype(np.float32)

    # 2. SHIFT & SHIFT_RES tiles
    shift_idx = np.flatnonzero((modes_1d == MODE_SHIFT) | (modes_1d == MODE_SHIFT_RES))
    if shift_idx.size > 0:
        if prev_y_u8 is None:
            raise ValueError("Corrupt stream: MODE_SHIFT encountered on frame with no prev_y")
        mv_dx_full[shift_idx] = mv_dx
        mv_dy_full[shift_idx] = mv_dy
        shifted_u8 = fetch_shifted_blocks(prev_y_u8, shift_idx, nx, mv_dx, mv_dy)
        rec_blocks[shift_idx] = shifted_u8.astype(np.float32)

    # 3. DICT base mean (FLAT, S1, S2)
    dict_all_idx = np.flatnonzero(
        (modes_1d == MODE_DICT_FLAT)
        | (modes_1d == MODE_DICT_S1)
        | (modes_1d == MODE_DICT_S2)
    )
    if dict_all_idx.size > 0:
        rec_means = np.minimum(
            means_q.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0)
        )
        rec_blocks[dict_all_idx] = rec_means[:, None]

    # 4. DICT Stage-1 VQ (S1, S2)
    dict_s1_idx = np.flatnonzero((modes_1d == MODE_DICT_S1) | (modes_1d == MODE_DICT_S2))
    if dict_s1_idx.size > 0:
        g1 = dequantize_gains(gains1_q, full_lut_y1)
        rec_blocks[dict_s1_idx] += g1[:, None] * codebook.y_stage1[ids1]

    # 5. Stage-2 Residual VQ (DICT_S2 and SHIFT_RES)
    res_s2_idx = np.flatnonzero((modes_1d == MODE_DICT_S2) | (modes_1d == MODE_SHIFT_RES))
    if res_s2_idx.size > 0:
        g2 = dequantize_gains(gains2_q, full_lut_y2)
        rec_blocks[res_s2_idx] += g2[:, None] * codebook.y_stage2[ids2]

    rec_plane_f32 = blocks_to_plane(rec_blocks, ny, nx)
    rec_y_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)

    if profile.deblock_enabled:
        rec_y_u8 = deblock_plane_u8(
            rec_y_u8, profile.deblock_thresh_y, profile.deblock_max_delta_y
        )

    return rec_y_u8, mv_dx_full.reshape(ny, nx), mv_dy_full.reshape(ny, nx)


def reconstruct_chroma_plane(
    ncy: int,
    ncx: int,
    c_modes_1d: np.ndarray,
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    c_means_q: np.ndarray,
    c_gains_q: np.ndarray,
    c_ids: np.ndarray,
    c_gains2_q: np.ndarray,
    c_ids2: np.ndarray,
    prev_c_u8: Optional[np.ndarray],
    codebook: UniversalCodebook,
    profile: ProfileConfig,
    full_lut_c: np.ndarray,
) -> np.ndarray:
    """Reconstruct a single 4:2:0 chroma plane (Cr or Cb) bit-identically in enc & dec."""
    n_ctiles = ncy * ncx
    rec_blocks = np.empty((n_ctiles, 64), dtype=np.float32)

    hold_idx = np.flatnonzero(c_modes_1d == CMODE_HOLD)
    if hold_idx.size > 0:
        if prev_c_u8 is None:
            raise ValueError("Corrupt stream: CMODE_HOLD encountered on frame with no prev_c")
        prev_blocks = plane_to_blocks(prev_c_u8)
        rec_blocks[hold_idx] = prev_blocks[hold_idx].astype(np.float32)

    shift_idx = np.flatnonzero(c_modes_1d == CMODE_SHIFT)
    if shift_idx.size > 0:
        if prev_c_u8 is None:
            raise ValueError("Corrupt stream: CMODE_SHIFT encountered on frame with no prev_c")
        shifted_u8 = fetch_shifted_blocks_halfpel(
            prev_c_u8, shift_idx, ncx, cdx_1d[shift_idx], cdy_1d[shift_idx]
        )
        rec_blocks[shift_idx] = shifted_u8.astype(np.float32)

    dict_all_idx = np.flatnonzero(
        (c_modes_1d == CMODE_DICT_FLAT)
        | (c_modes_1d == CMODE_DICT_S1)
        | (c_modes_1d == CMODE_DICT_S2)
    )
    if dict_all_idx.size > 0:
        rec_means = np.minimum(
            c_means_q.astype(np.float32) * np.float32(profile.q_mean_c), np.float32(255.0)
        )
        rec_blocks[dict_all_idx] = rec_means[:, None]

    dict_s1_idx = np.flatnonzero(
        (c_modes_1d == CMODE_DICT_S1) | (c_modes_1d == CMODE_DICT_S2)
    )
    if dict_s1_idx.size > 0:
        gc = dequantize_gains(c_gains_q, full_lut_c)
        rec_blocks[dict_s1_idx] += gc[:, None] * codebook.c_stage1[c_ids]

    dict_s2_idx = np.flatnonzero(c_modes_1d == CMODE_DICT_S2)
    if dict_s2_idx.size > 0:
        gc2 = dequantize_gains(c_gains2_q, full_lut_c)
        rec_blocks[dict_s2_idx] += gc2[:, None] * codebook.y_stage2[c_ids2]

    rec_plane_f32 = blocks_to_plane(rec_blocks, ncy, ncx)
    rec_c_u8 = np.clip(np.rint(rec_plane_f32), 0.0, 255.0).astype(np.uint8)

    if profile.deblock_enabled:
        rec_c_u8 = deblock_plane_u8(
            rec_c_u8, profile.deblock_thresh_c, profile.deblock_max_delta_c
        )
    return rec_c_u8


# ---------------------------------------------------------------------------
# Delta Coding & LZMA2 Entropy Coding Helpers
# ---------------------------------------------------------------------------

def delta_encode_u8(arr: np.ndarray) -> np.ndarray:
    """Lossless modular uint8 spatial delta encoding."""
    a = np.asarray(arr, dtype=np.uint8).ravel()
    if a.size == 0:
        return a
    out = np.empty_like(a)
    out[0] = a[0]
    if a.size > 1:
        out[1:] = (a[1:].astype(np.int16) - a[:-1].astype(np.int16)) & 0xFF
    return out


def delta_decode_u8(arr: np.ndarray) -> np.ndarray:
    """Exact inverse of `delta_encode_u8`."""
    a = np.asarray(arr, dtype=np.uint8).ravel()
    if a.size == 0:
        return a
    return (np.cumsum(a.astype(np.uint64)) & 0xFF).astype(np.uint8)


def compress_stream(raw_bytes: bytes) -> bytes:
    """Pure general-purpose LZMA2 entropy coding (zero video codec!)."""
    if not raw_bytes:
        return b""
    return lzma.compress(raw_bytes, format=lzma.FORMAT_RAW, filters=LZMA_RAW_FILTERS)


def decompress_stream(comp_bytes: bytes, expected_raw_len: int) -> bytes:
    """Inverse of `compress_stream` with exact length verification."""
    if expected_raw_len == 0:
        if comp_bytes:
            raise ValueError("Corrupt stream: non-empty payload for raw_len=0")
        return b""
    raw = lzma.decompress(comp_bytes, format=lzma.FORMAT_RAW, filters=LZMA_RAW_FILTERS)
    if len(raw) != expected_raw_len:
        raise ValueError(
            f"Decompressed stream length mismatch: expected {expected_raw_len}, got {len(raw)}"
        )
    return raw


# ---------------------------------------------------------------------------
# Per-Frame Encoding Logic
# ---------------------------------------------------------------------------

def _encode_y_frame(
    cur_y_f32: np.ndarray,
    prev_y_u8: Optional[np.ndarray],
    is_keyframe: bool,
    codebook: UniversalCodebook,
    profile: ProfileConfig,
    pos_lut_y1: np.ndarray,
    full_lut_y1: np.ndarray,
    pos_lut_y2: np.ndarray,
    full_lut_y2: np.ndarray,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Encode a single Y plane and return quantized symbols + bit-exact reconstructed plane."""
    h_pad, w_pad = cur_y_f32.shape
    ny, nx = h_pad // 8, w_pad // 8
    n_tiles = ny * nx

    cur_blocks = plane_to_blocks(cur_y_f32)  # (N, 64) float32
    modes = np.full(n_tiles, MODE_DICT_FLAT, dtype=np.uint8)

    mv_dx_all = np.zeros(n_tiles, dtype=np.int8)
    mv_dy_all = np.zeros(n_tiles, dtype=np.int8)

    # Stage 2 residual buffers (shared by DICT_S2 and SHIFT_RES)
    gains2_all = np.zeros(n_tiles, dtype=np.int8)
    ids2_all = np.zeros(n_tiles, dtype=np.uint16)

    if not is_keyframe and prev_y_u8 is not None:
        prev_blocks = plane_to_blocks(prev_y_u8).astype(np.float32)
        diff_hold = cur_blocks - prev_blocks
        hold_mse = np.mean(diff_hold * diff_hold, axis=1)
        hold_max = np.max(np.abs(diff_hold), axis=1)

        is_hold = (hold_mse <= profile.hold_mse_thresh) & (hold_max <= profile.hold_max_diff)
        modes[is_hold] = MODE_HOLD

        non_hold_idx = np.flatnonzero(~is_hold)
        if non_hold_idx.size > 0:
            s_dx, s_dy, s_mse, s_blocks = vectorized_motion_search(
                cur_blocks[non_hold_idx], prev_y_u8, non_hold_idx, nx, MV_SEARCH_RADIUS
            )
            improved = s_mse < (hold_mse[non_hold_idx] * profile.shift_improve_ratio)

            # Pure SHIFT acceptance
            is_shift = improved & (s_mse <= profile.shift_mse_thresh)
            if np.any(is_shift):
                shift_tiles = non_hold_idx[is_shift]
                modes[shift_tiles] = MODE_SHIFT
                mv_dx_all[shift_tiles] = s_dx[is_shift]
                mv_dy_all[shift_tiles] = s_dy[is_shift]

            # Optional SHIFT_RES (SHIFT + 1 residual atom from y_stage2)
            if profile.enable_shift_res:
                cand_sr = (
                    (~is_shift)
                    & improved
                    & (s_mse <= profile.shift_res_thresh)
                )
                cand_sr_pos = np.flatnonzero(cand_sr)
                if cand_sr_pos.size > 0:
                    sr_tiles = non_hold_idx[cand_sr_pos]
                    sr_res = cur_blocks[sr_tiles] - s_blocks[cand_sr_pos]
                    sr_ids, sr_gains_f = vq_signed_search(sr_res, codebook.y_stage2_T)
                    sr_gains_q = quantize_gains(sr_gains_f, pos_lut_y2)
                    sr_gains_rec = dequantize_gains(sr_gains_q, full_lut_y2)
                    sr_rec = s_blocks[cand_sr_pos] + sr_gains_rec[:, None] * codebook.y_stage2[sr_ids]
                    sr_err = cur_blocks[sr_tiles] - sr_rec
                    sr_mse = np.mean(sr_err * sr_err, axis=1)

                    accept_sr = (
                        (sr_gains_q != 0)
                        & (sr_mse <= profile.shift_res_accept_mse)
                        & (sr_mse < s_mse[cand_sr_pos] * 0.85)
                    )
                    if np.any(accept_sr):
                        acc_tiles = sr_tiles[accept_sr]
                        acc_pos = cand_sr_pos[accept_sr]
                        modes[acc_tiles] = MODE_SHIFT_RES
                        mv_dx_all[acc_tiles] = s_dx[acc_pos]
                        mv_dy_all[acc_tiles] = s_dy[acc_pos]
                        gains2_all[acc_tiles] = sr_gains_q[accept_sr]
                        ids2_all[acc_tiles] = sr_ids[accept_sr]

    # Remaining tiles -> DICT (FLAT / S1 / S2)
    dict_idx = np.flatnonzero(
        (modes != MODE_HOLD) & (modes != MODE_SHIFT) & (modes != MODE_SHIFT_RES)
    )
    means_q_all = np.zeros(n_tiles, dtype=np.uint8)
    gains1_all = np.zeros(n_tiles, dtype=np.int8)
    ids1_all = np.zeros(n_tiles, dtype=np.uint16)

    if dict_idx.size > 0:
        d_blocks = cur_blocks[dict_idx]
        max_mean_q = min(255, int(math.ceil(255.0 / profile.q_mean_y)))
        d_mean_q = np.clip(
            np.rint(np.mean(d_blocks, axis=1) / profile.q_mean_y), 0, max_mean_q
        ).astype(np.uint8)
        means_q_all[dict_idx] = d_mean_q

        rec_mean = np.minimum(
            d_mean_q.astype(np.float32) * np.float32(profile.q_mean_y), np.float32(255.0)
        )
        centered = d_blocks - rec_mean[:, None]
        norms = np.linalg.norm(centered, axis=1)

        is_flat = norms < profile.flat_thresh_y
        modes[dict_idx[is_flat]] = MODE_DICT_FLAT

        non_flat_pos = np.flatnonzero(~is_flat)
        if non_flat_pos.size > 0:
            nf_tiles = dict_idx[non_flat_pos]
            nf_centered = centered[non_flat_pos]
            ids1, g1_f = vq_signed_search(nf_centered, codebook.y_stage1_T)
            g1_q = quantize_gains(g1_f, pos_lut_y1)

            # Tiles whose quantized gain collapses to 0 become MODE_DICT_FLAT
            zero_g = g1_q == 0
            if np.any(zero_g):
                modes[nf_tiles[zero_g]] = MODE_DICT_FLAT

            nz_pos = np.flatnonzero(~zero_g)
            if nz_pos.size > 0:
                s1_tiles = nf_tiles[nz_pos]
                s1_g_q = g1_q[nz_pos]
                s1_ids = ids1[nz_pos]
                modes[s1_tiles] = MODE_DICT_S1
                gains1_all[s1_tiles] = s1_g_q
                ids1_all[s1_tiles] = s1_ids

                # Stage 2 RVQ for high-residual tiles
                if profile.enable_rvq2:
                    s1_g_rec = dequantize_gains(s1_g_q, full_lut_y1)
                    s1_rec = (
                        rec_mean[non_flat_pos[nz_pos]][:, None]
                        + s1_g_rec[:, None] * codebook.y_stage1[s1_ids]
                    )
                    res1 = cur_blocks[s1_tiles] - s1_rec
                    mse1 = np.mean(res1 * res1, axis=1)

                    need_s2_pos = np.flatnonzero(mse1 > profile.rvq2_mse_thresh)
                    if need_s2_pos.size > 0:
                        s2_tiles = s1_tiles[need_s2_pos]
                        s2_res = res1[need_s2_pos]
                        ids2, g2_f = vq_signed_search(s2_res, codebook.y_stage2_T)
                        g2_q = quantize_gains(g2_f, pos_lut_y2)
                        g2_rec = dequantize_gains(g2_q, full_lut_y2)
                        res2 = s2_res - g2_rec[:, None] * codebook.y_stage2[ids2]
                        mse2 = np.mean(res2 * res2, axis=1)

                        accept_s2 = (g2_q != 0) & (mse2 < mse1[need_s2_pos] * 0.92)
                        if np.any(accept_s2):
                            acc_tiles = s2_tiles[accept_s2]
                            modes[acc_tiles] = MODE_DICT_S2
                            gains2_all[acc_tiles] = g2_q[accept_s2]
                            ids2_all[acc_tiles] = ids2[accept_s2]

    # Extract packed symbol streams in exact raster order
    shift_mask = (modes == MODE_SHIFT) | (modes == MODE_SHIFT_RES)
    dict_all_mask = (
        (modes == MODE_DICT_FLAT) | (modes == MODE_DICT_S1) | (modes == MODE_DICT_S2)
    )
    dict_s1_mask = (modes == MODE_DICT_S1) | (modes == MODE_DICT_S2)
    res_s2_mask = (modes == MODE_DICT_S2) | (modes == MODE_SHIFT_RES)

    f_mv_dx = mv_dx_all[shift_mask]
    f_mv_dy = mv_dy_all[shift_mask]
    f_means_q = means_q_all[dict_all_mask]
    f_gains1_q = gains1_all[dict_s1_mask]
    f_ids1 = ids1_all[dict_s1_mask]
    f_gains2_q = gains2_all[res_s2_mask]
    f_ids2 = ids2_all[res_s2_mask]

    # Reconstruct via the EXACT SAME shared function the decoder uses -> ZERO DRIFT!
    rec_y_u8, mv_dx_2d, mv_dy_2d = reconstruct_y_plane(
        ny=ny,
        nx=nx,
        modes_1d=modes,
        mv_dx=f_mv_dx,
        mv_dy=f_mv_dy,
        means_q=f_means_q,
        gains1_q=f_gains1_q,
        ids1=f_ids1,
        gains2_q=f_gains2_q,
        ids2=f_ids2,
        prev_y_u8=prev_y_u8,
        codebook=codebook,
        profile=profile,
        full_lut_y1=full_lut_y1,
        full_lut_y2=full_lut_y2,
    )

    return (
        modes,
        f_mv_dx,
        f_mv_dy,
        f_means_q,
        f_gains1_q,
        f_ids1,
        f_gains2_q,
        f_ids2,
        rec_y_u8,
        mv_dx_2d,
        mv_dy_2d,
    )


def _encode_chroma_plane(
    cur_c_f32: np.ndarray,
    prev_c_u8: Optional[np.ndarray],
    is_keyframe: bool,
    cdx_1d: np.ndarray,
    cdy_1d: np.ndarray,
    codebook: UniversalCodebook,
    profile: ProfileConfig,
    pos_lut_c: np.ndarray,
    full_lut_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a single 4:2:0 chroma plane (Cr or Cb) and return quantized symbols + rec plane."""
    ch, cw = cur_c_f32.shape
    ncy, ncx = ch // 8, cw // 8
    n_ctiles = ncy * ncx

    cur_blocks = plane_to_blocks(cur_c_f32)
    c_modes = np.full(n_ctiles, CMODE_DICT_FLAT, dtype=np.uint8)

    if not is_keyframe and prev_c_u8 is not None:
        prev_blocks = plane_to_blocks(prev_c_u8).astype(np.float32)
        diff_hold = cur_blocks - prev_blocks
        hold_mse = np.mean(diff_hold * diff_hold, axis=1)
        hold_max = np.max(np.abs(diff_hold), axis=1)

        is_hold = (hold_mse <= profile.chroma_hold_mse) & (
            hold_max <= profile.chroma_hold_max_diff
        )
        c_modes[is_hold] = CMODE_HOLD

        # Free half-pixel SHIFT using derived Y motion vectors (0 MV bits!)
        cand_shift = (~is_hold) & ((cdx_1d != 0) | (cdy_1d != 0))
        cand_shift_idx = np.flatnonzero(cand_shift)
        if cand_shift_idx.size > 0:
            shifted_u8 = fetch_shifted_blocks_halfpel(
                prev_c_u8,
                cand_shift_idx,
                ncx,
                cdx_1d[cand_shift_idx],
                cdy_1d[cand_shift_idx],
            )
            diff_s = cur_blocks[cand_shift_idx] - shifted_u8.astype(np.float32)
            s_mse = np.mean(diff_s * diff_s, axis=1)
            accept_s = (s_mse <= profile.chroma_shift_mse) & (
                s_mse < hold_mse[cand_shift_idx] * 0.90
            )
            if np.any(accept_s):
                c_modes[cand_shift_idx[accept_s]] = CMODE_SHIFT

    # Remaining chroma tiles -> DICT (FLAT / S1 / optional S2 RVQ)
    dict_idx = np.flatnonzero((c_modes != CMODE_HOLD) & (c_modes != CMODE_SHIFT))
    c_means_all = np.zeros(n_ctiles, dtype=np.uint8)
    c_gains_all = np.zeros(n_ctiles, dtype=np.int8)
    c_ids_all = np.zeros(n_ctiles, dtype=np.uint16)
    c_gains2_all = np.zeros(n_ctiles, dtype=np.int8)
    c_ids2_all = np.zeros(n_ctiles, dtype=np.uint16)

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
        norms = np.linalg.norm(centered, axis=1)

        is_flat = norms < profile.chroma_flat_thresh
        c_modes[dict_idx[is_flat]] = CMODE_DICT_FLAT

        nf_pos = np.flatnonzero(~is_flat)
        if nf_pos.size > 0:
            nf_tiles = dict_idx[nf_pos]
            c_ids, gc_f = vq_signed_search(centered[nf_pos], codebook.c_stage1_T)
            gc_q = quantize_gains(gc_f, pos_lut_c)

            zero_g = gc_q == 0
            if np.any(zero_g):
                c_modes[nf_tiles[zero_g]] = CMODE_DICT_FLAT

            nz_pos = np.flatnonzero(~zero_g)
            if nz_pos.size > 0:
                s1_tiles = nf_tiles[nz_pos]
                s1_gc_q = gc_q[nz_pos]
                s1_c_ids = c_ids[nz_pos]
                c_modes[s1_tiles] = CMODE_DICT_S1
                c_gains_all[s1_tiles] = s1_gc_q
                c_ids_all[s1_tiles] = s1_c_ids

                # Optional Stage-2 Chroma RVQ (reuses universal y_stage2 residual atoms)
                if profile.enable_chroma_rvq2:
                    s1_gc_rec = dequantize_gains(s1_gc_q, full_lut_c)
                    s1_rec = (
                        rec_mean[nf_pos[nz_pos]][:, None]
                        + s1_gc_rec[:, None] * codebook.c_stage1[s1_c_ids]
                    )
                    res1 = cur_blocks[s1_tiles] - s1_rec
                    mse1 = np.mean(res1 * res1, axis=1)

                    need_s2_pos = np.flatnonzero(mse1 > profile.chroma_rvq2_mse_thresh)
                    if need_s2_pos.size > 0:
                        s2_tiles = s1_tiles[need_s2_pos]
                        s2_res = res1[need_s2_pos]
                        c_ids2, gc2_f = vq_signed_search(s2_res, codebook.y_stage2_T)
                        gc2_q = quantize_gains(gc2_f, pos_lut_c)
                        gc2_rec = dequantize_gains(gc2_q, full_lut_c)
                        res2 = s2_res - gc2_rec[:, None] * codebook.y_stage2[c_ids2]
                        mse2 = np.mean(res2 * res2, axis=1)

                        accept_s2 = (gc2_q != 0) & (mse2 < mse1[need_s2_pos] * 0.90)
                        if np.any(accept_s2):
                            acc_tiles = s2_tiles[accept_s2]
                            c_modes[acc_tiles] = CMODE_DICT_S2
                            c_gains2_all[acc_tiles] = gc2_q[accept_s2]
                            c_ids2_all[acc_tiles] = c_ids2[accept_s2]

    dict_all_mask = (
        (c_modes == CMODE_DICT_FLAT)
        | (c_modes == CMODE_DICT_S1)
        | (c_modes == CMODE_DICT_S2)
    )
    dict_s1_mask = (c_modes == CMODE_DICT_S1) | (c_modes == CMODE_DICT_S2)
    dict_s2_mask = c_modes == CMODE_DICT_S2

    f_c_means = c_means_all[dict_all_mask]
    f_c_gains = c_gains_all[dict_s1_mask]
    f_c_ids = c_ids_all[dict_s1_mask]
    f_c_gains2 = c_gains2_all[dict_s2_mask]
    f_c_ids2 = c_ids2_all[dict_s2_mask]

    rec_c_u8 = reconstruct_chroma_plane(
        ncy=ncy,
        ncx=ncx,
        c_modes_1d=c_modes,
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
    )
    return c_modes, f_c_means, f_c_gains, f_c_ids, f_c_gains2, f_c_ids2, rec_c_u8


# ---------------------------------------------------------------------------
# Public API: Encode, Decode, Inspect, Overlay, Metrics
# ---------------------------------------------------------------------------

def _compute_avg_hold_duration(modes_transposed: np.ndarray) -> float:
    """
    Compute average contiguous temporal HOLD run length (in frames) along axis=1
    from `modes_transposed` of shape (num_tiles, frame_count).
    """
    is_hold = modes_transposed == MODE_HOLD
    total_hold = int(np.sum(is_hold))
    if total_hold == 0:
        return 0.0
    n_tiles, n_frames = is_hold.shape
    padded = np.zeros((n_tiles, n_frames + 2), dtype=np.int8)
    padded[:, 1:-1] = is_hold.astype(np.int8)
    starts = int(np.sum(np.diff(padded, axis=1) == 1))
    return float(total_hold / starts) if starts > 0 else 0.0


def _aggregate_stream_breakdown(
    stream_comp_sizes: Dict[int, int], header_footer_bytes: int
) -> Dict[str, int]:
    """Group per-stream compressed byte counts into user-friendly diagnostic buckets."""
    g = lambda sid: stream_comp_sizes.get(sid, 0)
    return {
        "modes": g(STREAM_Y_MODES),
        "mvs": g(STREAM_Y_MV_DX) + g(STREAM_Y_MV_DY),
        "means": g(STREAM_Y_MEANS),
        "gains": g(STREAM_Y_GAINS1) + g(STREAM_Y_GAINS2),
        "tokens_y1": g(STREAM_Y_ID1_LO) + g(STREAM_Y_ID1_HI),
        "tokens_y2": g(STREAM_Y_ID2_LO) + g(STREAM_Y_ID2_HI),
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
        "header_footer": header_footer_bytes,
    }


def encode_frames(
    frames_bgr: Sequence[np.ndarray],
    out_lmvq: Union[str, os.PathLike],
    codebook_path: Union[str, os.PathLike],
    profile: str = "balanced",
    fps: float = 24.0,
    return_diagnostics: bool = True,
    keep_reconstructed: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Encode a sequence of BGR uint8 frames into a proprietary `.lmvq` v1.0 file.

    Args:
        frames_bgr: Non-empty sequence of `(H, W, 3)` uint8 BGR numpy arrays.
        out_lmvq: Destination `.lmvq` file path.
        codebook_path: Path to `universal_codebook.npz`.
        profile: One of `"compact"`, `"balanced"`, `"faithful"`.
        fps: Frame rate metadata stored in header (used for bitrate calculation).
        return_diagnostics: If True, returns rich diagnostics dictionary.
        keep_reconstructed: If True (with return_diagnostics), includes `"reconstructed_frames"`
                            (the encoder's exact reconstructed BGR frames for bit-exact verification).
    """
    if len(frames_bgr) == 0:
        raise ValueError("frames_bgr must contain at least 1 frame")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Valid: {list(PROFILES.keys())}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")

    t0 = time.perf_counter()
    prof = PROFILES[profile]
    codebook = UniversalCodebook(codebook_path)

    first = np.asarray(frames_bgr[0])
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) BGR frames, got {first.shape} {first.dtype}")
    orig_h, orig_w = int(first.shape[0]), int(first.shape[1])
    h_pad, w_pad, _, _ = pad_dimensions(orig_h, orig_w)
    ny, nx = h_pad // 8, w_pad // 8
    ncy, ncx = ny // 2, nx // 2
    n_frames = len(frames_bgr)

    pos_lut_y1, full_lut_y1 = build_gain_lut(prof.gain_step_y1)
    pos_lut_y2, full_lut_y2 = build_gain_lut(prof.gain_step_y2)
    pos_lut_c, full_lut_c = build_gain_lut(prof.gain_step_c)

    # Accumulators
    modes_y_frames = np.empty((n_frames, ny * nx), dtype=np.uint8)
    modes_cr_frames = np.empty((n_frames, ncy * ncx), dtype=np.uint8)
    modes_cb_frames = np.empty((n_frames, ncy * ncx), dtype=np.uint8)

    mv_dx_list: List[np.ndarray] = []
    mv_dy_list: List[np.ndarray] = []
    means_y_list: List[np.ndarray] = []
    gains1_list: List[np.ndarray] = []
    ids1_list: List[np.ndarray] = []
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

    for t, frame in enumerate(frames_bgr):
        if frame.shape != (orig_h, orig_w, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"Frame {t} shape/dtype mismatch: expected ({orig_h}, {orig_w}, 3) uint8, "
                f"got {frame.shape} {frame.dtype}"
            )
        is_keyframe = (t == 0) or (prof.keyint > 0 and (t % prof.keyint == 0))
        cur_y, cur_cr, cur_cb = bgr_to_ycrcb_420(frame)

        (
            y_modes,
            f_mv_dx,
            f_mv_dy,
            f_means_y,
            f_gains1,
            f_ids1,
            f_gains2,
            f_ids2,
            rec_y_u8,
            mv_dx_2d,
            mv_dy_2d,
        ) = _encode_y_frame(
            cur_y_f32=cur_y,
            prev_y_u8=prev_y_u8,
            is_keyframe=is_keyframe,
            codebook=codebook,
            profile=prof,
            pos_lut_y1=pos_lut_y1,
            full_lut_y1=full_lut_y1,
            pos_lut_y2=pos_lut_y2,
            full_lut_y2=full_lut_y2,
        )

        modes_y_frames[t] = y_modes
        if f_mv_dx.size:
            mv_dx_list.append(f_mv_dx)
            mv_dy_list.append(f_mv_dy)
        if f_means_y.size:
            means_y_list.append(f_means_y)
        if f_gains1.size:
            gains1_list.append(f_gains1)
            ids1_list.append(f_ids1)
        if f_gains2.size:
            gains2_list.append(f_gains2)
            ids2_list.append(f_ids2)

        # Derive chroma motion vectors for free from Y motion vectors
        cdx_2d, cdy_2d = derive_chroma_mvs(y_modes.reshape(ny, nx), mv_dx_2d, mv_dy_2d)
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
        ) = _encode_chroma_plane(
            cur_c_f32=cur_cr,
            prev_c_u8=prev_cr_u8,
            is_keyframe=is_keyframe,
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
        ) = _encode_chroma_plane(
            cur_c_f32=cur_cb,
            prev_c_u8=prev_cb_u8,
            is_keyframe=is_keyframe,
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

        prev_y_u8 = rec_y_u8
        prev_cr_u8 = rec_cr_u8
        prev_cb_u8 = rec_cb_u8

        if rec_frames_bgr is not None:
            rec_frames_bgr.append(
                ycrcb_420_to_bgr(rec_y_u8, rec_cr_u8, rec_cb_u8, orig_h, orig_w)
            )

    # Concatenate flat symbol arrays
    cat_i8 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.int8)
    cat_u8 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.uint8)
    cat_u16 = lambda lst: np.concatenate(lst) if lst else np.empty(0, dtype=np.uint16)

    all_mv_dx = cat_i8(mv_dx_list)
    all_mv_dy = cat_i8(mv_dy_list)
    all_means_y = cat_u8(means_y_list)
    all_gains1 = cat_i8(gains1_list)
    all_ids1 = cat_u16(ids1_list)
    all_gains2 = cat_i8(gains2_list)
    all_ids2 = cat_u16(ids2_list)

    all_means_c = cat_u8(means_c_list)
    all_gains_c = cat_i8(gains_c_list)
    all_ids_c = cat_u16(ids_c_list)
    all_gains_c2 = cat_i8(gains_c2_list)
    all_ids_c2 = cat_u16(ids_c2_list)

    # CRITICAL: Transpose mode arrays to (tile_idx, frame_idx) so static tiles produce
    # long temporal runs of MODE_HOLD=0 ("Durata Temporale")!
    modes_y_T = np.ascontiguousarray(modes_y_frames.T)
    modes_cr_T = np.ascontiguousarray(modes_cr_frames.T)
    modes_cb_T = np.ascontiguousarray(modes_cb_frames.T)

    # Delta-encode spatially smooth streams (MVs shifted +128 into uint8, means already uint8)
    mv_dx_enc = delta_encode_u8((all_mv_dx.astype(np.int16) + 128).astype(np.uint8))
    mv_dy_enc = delta_encode_u8((all_mv_dy.astype(np.int16) + 128).astype(np.uint8))
    means_y_enc = delta_encode_u8(all_means_y)
    means_c_enc = delta_encode_u8(all_means_c)

    raw_streams: Dict[int, bytes] = {
        STREAM_Y_MODES: modes_y_T.tobytes(),
        STREAM_Y_MV_DX: mv_dx_enc.tobytes(),
        STREAM_Y_MV_DY: mv_dy_enc.tobytes(),
        STREAM_Y_MEANS: means_y_enc.tobytes(),
        STREAM_Y_GAINS1: all_gains1.view(np.uint8).tobytes(),
        STREAM_Y_ID1_LO: (all_ids1 & 0xFF).astype(np.uint8).tobytes(),
        STREAM_Y_ID1_HI: (all_ids1 >> 8).astype(np.uint8).tobytes(),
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
    }

    # Compress each typed stream independently with LZMA2
    payload_parts: List[bytes] = []
    stream_comp_sizes: Dict[int, int] = {}
    for sid in range(NUM_STREAMS):
        raw_b = raw_streams[sid]
        comp_b = compress_stream(raw_b)
        stream_comp_sizes[sid] = len(comp_b)
        payload_parts.append(STREAM_HDR_STRUCT.pack(sid, len(raw_b), len(comp_b)))
        if comp_b:
            payload_parts.append(comp_b)

    payload_bytes = b"".join(payload_parts)

    flags = 0
    if prof.enable_rvq2:
        flags |= FLAG_RVQ2
    if prof.enable_shift_res:
        flags |= FLAG_SHIFT_RES
    if prof.deblock_enabled:
        flags |= FLAG_DEBLOCK

    fps_den = 1000
    fps_num = max(1, int(round(fps * fps_den)))

    header_bytes = HEADER_STRUCT.pack(
        LMVQ_MAGIC,
        LMVQ_VERSION,
        prof.profile_id,
        flags,
        orig_w,
        orig_h,
        fps_num,
        fps_den,
        n_frames,
        prof.keyint,
        BLOCK_SIZE,
        0,
        codebook.codebook_hash,
        NUM_STREAMS,
        0,
    )

    body = header_bytes + payload_bytes
    total_size = len(body) + FOOTER_STRUCT.size
    blake2b_digest = hashlib.blake2b(body, digest_size=32).digest()
    crc_input = body + struct.pack("<Q32s", total_size, blake2b_digest)
    crc32_val = zlib.crc32(crc_input) & 0xFFFFFFFF
    footer_bytes = FOOTER_STRUCT.pack(total_size, blake2b_digest, crc32_val)

    out_path = Path(out_lmvq)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(body)
        f.write(footer_bytes)

    encode_sec = max(1e-9, time.perf_counter() - t0)

    if not return_diagnostics:
        return None

    raw_bytes = n_frames * orig_h * orig_w * 3
    lmvq_bytes = total_size
    duration_sec = n_frames / (fps_num / fps_den)
    total_y_tiles = float(n_frames * ny * nx)

    counts = np.bincount(modes_y_frames.ravel(), minlength=6)
    header_footer_bytes = HEADER_STRUCT.size + FOOTER_STRUCT.size + NUM_STREAMS * STREAM_HDR_STRUCT.size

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
        "compression_ratio_vs_raw": raw_bytes / lmvq_bytes,
        "bpp": (lmvq_bytes * 8.0) / (n_frames * orig_h * orig_w),
        "bitrate_kbps": (lmvq_bytes * 8.0) / duration_sec / 1000.0,
        "encode_sec": encode_sec,
        "encode_fps": n_frames / encode_sec,
        "pct_hold": 100.0 * float(counts[MODE_HOLD]) / total_y_tiles,
        "pct_shift": 100.0 * float(counts[MODE_SHIFT]) / total_y_tiles,
        "pct_shift_res": 100.0 * float(counts[MODE_SHIFT_RES]) / total_y_tiles,
        "pct_dict_flat": 100.0 * float(counts[MODE_DICT_FLAT]) / total_y_tiles,
        "pct_dict_s1": 100.0 * float(counts[MODE_DICT_S1]) / total_y_tiles,
        "pct_dict_s2": 100.0 * float(counts[MODE_DICT_S2]) / total_y_tiles,
        "avg_hold_duration_frames": _compute_avg_hold_duration(modes_y_T),
        "unique_tokens_used": int(np.unique(all_ids1).size),
        "unique_tokens_y2_used": int(np.unique(all_ids2).size),
        "unique_tokens_c_used": int(np.unique(all_ids_c).size),
        "stream_breakdown_bytes": _aggregate_stream_breakdown(
            stream_comp_sizes, header_footer_bytes
        ),
    }
    if keep_reconstructed and rec_frames_bgr is not None:
        diag["reconstructed_frames"] = rec_frames_bgr
    return diag


def _parse_and_verify_container(
    file_bytes: bytes,
) -> Tuple[Dict[str, Any], Dict[int, Tuple[int, bytes]], Dict[int, int]]:
    """
    Parse header, stream table, and footer; strictly verify total_size, CRC32, and BLAKE2b-256.
    Returns (header_dict, streams_map {sid: (raw_len, comp_bytes)}, stream_comp_sizes).
    """
    min_size = HEADER_STRUCT.size + FOOTER_STRUCT.size
    if len(file_bytes) < min_size:
        raise ValueError(f"File too small ({len(file_bytes)} bytes) to be a valid .lmvq file")

    body_end = len(file_bytes) - FOOTER_STRUCT.size
    body = file_bytes[:body_end]
    footer = file_bytes[body_end:]

    total_size, stored_blake2b, stored_crc32 = FOOTER_STRUCT.unpack(footer)
    if total_size != len(file_bytes):
        raise ValueError(
            f"LMVQ size mismatch: footer says {total_size} bytes, actual file is {len(file_bytes)}"
        )

    calc_crc = zlib.crc32(body + footer[:-4]) & 0xFFFFFFFF
    if calc_crc != stored_crc32:
        raise ValueError(
            f"LMVQ CRC32 verification FAILED: expected 0x{stored_crc32:08x}, got 0x{calc_crc:08x}"
        )

    calc_blake2b = hashlib.blake2b(body, digest_size=32).digest()
    if calc_blake2b != stored_blake2b:
        raise ValueError(
            f"LMVQ BLAKE2b-256 verification FAILED: "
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
        _reserved,
        codebook_hash,
        stream_count,
        _reserved2,
    ) = HEADER_STRUCT.unpack_from(body, 0)

    if magic != LMVQ_MAGIC:
        raise ValueError(f"Invalid LMVQ magic: {magic!r}")
    if version != LMVQ_VERSION:
        raise ValueError(f"Unsupported LMVQ version: {version}")
    if profile_id not in PROFILE_BY_ID:
        raise ValueError(f"Unknown LMVQ profile_id: {profile_id}")
    if block_size != BLOCK_SIZE:
        raise ValueError(f"Unsupported block_size: {block_size}")
    if fps_den == 0 or frame_count == 0 or width == 0 or height == 0:
        raise ValueError("Corrupt LMVQ header dimensions/timing")

    offset = HEADER_STRUCT.size
    streams: Dict[int, Tuple[int, bytes]] = {}
    stream_comp_sizes: Dict[int, int] = {}
    for _ in range(stream_count):
        if offset + STREAM_HDR_STRUCT.size > len(body):
            raise ValueError("Truncated stream table in LMVQ payload")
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
        "profile": PROFILE_BY_ID[profile_id].name,
        "flags": flags,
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


def inspect_lmvq(in_lmvq: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Verify integrity (CRC32 + BLAKE2b-256) and inspect `.lmvq` metadata without decoding."""
    path = Path(in_lmvq)
    file_bytes = path.read_bytes()
    header, _, stream_comp_sizes = _parse_and_verify_container(file_bytes)

    raw_bytes = header["frame_count"] * header["height"] * header["width"] * 3
    lmvq_bytes = header["total_size"]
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
        "compression_ratio_vs_raw": raw_bytes / lmvq_bytes,
        "bpp": (lmvq_bytes * 8.0) / (header["frame_count"] * header["height"] * header["width"]),
        "bitrate_kbps": (lmvq_bytes * 8.0) / duration_sec / 1000.0,
        "stream_breakdown_bytes": _aggregate_stream_breakdown(
            stream_comp_sizes, header_footer_bytes
        ),
    }


def decode_lmvq(
    in_lmvq: Union[str, os.PathLike],
    codebook_path: Union[str, os.PathLike],
    return_mode_maps: bool = False,
) -> Dict[str, Any]:
    """
    Verify CRC32 + BLAKE2b-256 + Universal Codebook hash, and decode `.lmvq` back to BGR frames.
    Guarantees 100% bit-exact match against the encoder's reconstructed reference frames.

    Returns dict with keys:
        - `frames_bgr`: List of `(H, W, 3)` uint8 BGR frames
        - `header`: Parsed container header metadata
        - `decode_sec`: Wall-clock decode time in seconds
        - `decode_fps`: Decode throughput in frames/sec
        - `verified`: True (raises ValueError on any checksum or codebook mismatch)
        - `mode_maps`: `(T, ny, nx)` uint8 array of Y tile modes if `return_mode_maps=True`, else None
    """
    t0 = time.perf_counter()
    path = Path(in_lmvq)
    file_bytes = path.read_bytes()
    header, streams, _ = _parse_and_verify_container(file_bytes)

    codebook = UniversalCodebook(codebook_path)
    if codebook.codebook_hash != header["codebook_hash"]:
        raise ValueError(
            f"Universal Codebook mismatch! File expects hash {header['codebook_hash_hex']}, "
            f"but provided codebook '{codebook.path}' has hash {codebook.codebook_hash.hex()}"
        )

    prof = PROFILE_BY_ID[header["profile_id"]]
    orig_w = header["width"]
    orig_h = header["height"]
    n_frames = header["frame_count"]
    h_pad, w_pad, _, _ = pad_dimensions(orig_h, orig_w)
    ny, nx = h_pad // 8, w_pad // 8
    ncy, ncx = ny // 2, nx // 2
    n_tiles = ny * nx
    n_ctiles = ncy * ncx

    # Decompress all streams
    def get_u8(sid: int) -> np.ndarray:
        raw_len, comp_b = streams[sid]
        raw_b = decompress_stream(comp_b, raw_len)
        return np.frombuffer(raw_b, dtype=np.uint8)

    modes_y_T = get_u8(STREAM_Y_MODES).reshape(n_tiles, n_frames)
    modes_y_frames = np.ascontiguousarray(modes_y_T.T)  # (T, ny*nx)

    all_mv_dx = (delta_decode_u8(get_u8(STREAM_Y_MV_DX)).astype(np.int16) - 128).astype(np.int8)
    all_mv_dy = (delta_decode_u8(get_u8(STREAM_Y_MV_DY)).astype(np.int16) - 128).astype(np.int8)
    all_means_y = delta_decode_u8(get_u8(STREAM_Y_MEANS))
    all_gains1 = get_u8(STREAM_Y_GAINS1).view(np.int8)
    all_ids1 = (
        get_u8(STREAM_Y_ID1_LO).astype(np.uint16)
        | (get_u8(STREAM_Y_ID1_HI).astype(np.uint16) << 8)
    )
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

    # Stream cursors
    p_mv = 0
    p_my = 0
    p_s1 = 0
    p_s2 = 0
    p_mc = 0
    p_cs1 = 0
    p_cs2 = 0

    prev_y_u8: Optional[np.ndarray] = None
    prev_cr_u8: Optional[np.ndarray] = None
    prev_cb_u8: Optional[np.ndarray] = None

    frames_bgr: List[np.ndarray] = []

    for t in range(n_frames):
        y_modes = modes_y_frames[t]
        n_mv = int(np.sum((y_modes == MODE_SHIFT) | (y_modes == MODE_SHIFT_RES)))
        n_my = int(
            np.sum(
                (y_modes == MODE_DICT_FLAT)
                | (y_modes == MODE_DICT_S1)
                | (y_modes == MODE_DICT_S2)
            )
        )
        n_s1 = int(np.sum((y_modes == MODE_DICT_S1) | (y_modes == MODE_DICT_S2)))
        n_s2 = int(np.sum((y_modes == MODE_DICT_S2) | (y_modes == MODE_SHIFT_RES)))

        f_mv_dx = all_mv_dx[p_mv : p_mv + n_mv]
        f_mv_dy = all_mv_dy[p_mv : p_mv + n_mv]
        p_mv += n_mv

        f_means_y = all_means_y[p_my : p_my + n_my]
        p_my += n_my

        f_gains1 = all_gains1[p_s1 : p_s1 + n_s1]
        f_ids1 = all_ids1[p_s1 : p_s1 + n_s1]
        p_s1 += n_s1

        f_gains2 = all_gains2[p_s2 : p_s2 + n_s2]
        f_ids2 = all_ids2[p_s2 : p_s2 + n_s2]
        p_s2 += n_s2

        rec_y_u8, mv_dx_2d, mv_dy_2d = reconstruct_y_plane(
            ny=ny,
            nx=nx,
            modes_1d=y_modes,
            mv_dx=f_mv_dx,
            mv_dy=f_mv_dy,
            means_q=f_means_y,
            gains1_q=f_gains1,
            ids1=f_ids1,
            gains2_q=f_gains2,
            ids2=f_ids2,
            prev_y_u8=prev_y_u8,
            codebook=codebook,
            profile=prof,
            full_lut_y1=full_lut_y1,
            full_lut_y2=full_lut_y2,
        )

        cdx_2d, cdy_2d = derive_chroma_mvs(y_modes.reshape(ny, nx), mv_dx_2d, mv_dy_2d)
        cdx_1d = cdx_2d.ravel()
        cdy_1d = cdy_2d.ravel()

        # Reconstruct Cr
        cr_modes = modes_cr_frames[t]
        n_crm = int(
            np.sum(
                (cr_modes == CMODE_DICT_FLAT)
                | (cr_modes == CMODE_DICT_S1)
                | (cr_modes == CMODE_DICT_S2)
            )
        )
        n_crs1 = int(np.sum((cr_modes == CMODE_DICT_S1) | (cr_modes == CMODE_DICT_S2)))
        n_crs2 = int(np.sum(cr_modes == CMODE_DICT_S2))
        rec_cr_u8 = reconstruct_chroma_plane(
            ncy=ncy,
            ncx=ncx,
            c_modes_1d=cr_modes,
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
        )
        p_mc += n_crm
        p_cs1 += n_crs1
        p_cs2 += n_crs2

        # Reconstruct Cb
        cb_modes = modes_cb_frames[t]
        n_cbm = int(
            np.sum(
                (cb_modes == CMODE_DICT_FLAT)
                | (cb_modes == CMODE_DICT_S1)
                | (cb_modes == CMODE_DICT_S2)
            )
        )
        n_cbs1 = int(np.sum((cb_modes == CMODE_DICT_S1) | (cb_modes == CMODE_DICT_S2)))
        n_cbs2 = int(np.sum(cb_modes == CMODE_DICT_S2))
        rec_cb_u8 = reconstruct_chroma_plane(
            ncy=ncy,
            ncx=ncx,
            c_modes_1d=cb_modes,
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
        )
        p_mc += n_cbm
        p_cs1 += n_cbs1
        p_cs2 += n_cbs2

        prev_y_u8 = rec_y_u8
        prev_cr_u8 = rec_cr_u8
        prev_cb_u8 = rec_cb_u8

        frames_bgr.append(ycrcb_420_to_bgr(rec_y_u8, rec_cr_u8, rec_cb_u8, orig_h, orig_w))

    decode_sec = max(1e-9, time.perf_counter() - t0)
    mode_maps = modes_y_frames.reshape(n_frames, ny, nx) if return_mode_maps else None

    return {
        "frames_bgr": frames_bgr,
        "header": header,
        "decode_sec": decode_sec,
        "decode_fps": n_frames / decode_sec,
        "verified": True,
        "mode_maps": mode_maps,
    }


def render_mode_overlay(
    frame_bgr: np.ndarray,
    mode_map: np.ndarray,
    alpha: float = 0.40,
    show_legend: bool = True,
) -> np.ndarray:
    """
    Render a semi-transparent tile mode visualization onto `frame_bgr`:
      - Green        = HOLD (Temporal duration, 0 bytes sent)
      - Cyan / Blue  = SHIFT / SHIFT_RES (Spatially shifted tile)
      - Orange / Red = DICT (Tile drawn from Universal Library: Flat / S1 / RVQ-S2)
    """
    h, w = frame_bgr.shape[:2]
    # BGR palette indexed by mode 0..5
    palette = np.array(
        [
            [60, 210, 75],   # 0: HOLD       -> Green
            [245, 200, 40],  # 1: SHIFT      -> Bright Cyan / Azzurro
            [40, 185, 250],  # 2: DICT_FLAT  -> Warm Yellow-Orange
            [25, 120, 250],  # 3: DICT_S1    -> Orange
            [35, 45, 235],   # 4: DICT_S2    -> Red-Orange
            [230, 145, 25],  # 5: SHIFT_RES  -> Deep Sky Blue
        ],
        dtype=np.uint8,
    )

    color_grid = palette[np.clip(mode_map, 0, 5)]  # (ny, nx, 3)
    overlay_padded = np.repeat(np.repeat(color_grid, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)
    overlay = overlay_padded[:h, :w, :]

    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, overlay, alpha, 0.0)

    if show_legend and h >= 48 and w >= 240:
        total = float(mode_map.size)
        pct_h = 100.0 * float(np.sum(mode_map == MODE_HOLD)) / total
        pct_s = 100.0 * float(
            np.sum((mode_map == MODE_SHIFT) | (mode_map == MODE_SHIFT_RES))
        ) / total
        pct_d = 100.0 - pct_h - pct_s

        bar_h = 26
        roi = blended[:bar_h, : min(w, 460)]
        dark = np.zeros_like(roi)
        blended[:bar_h, : min(w, 460)] = cv2.addWeighted(roi, 0.35, dark, 0.65, 0.0)

        items = [
            ((60, 210, 75), f"HOLD {pct_h:4.1f}%", 8),
            ((245, 200, 40), f"SHIFT {pct_s:4.1f}%", 145),
            ((25, 120, 250), f"DICT {pct_d:4.1f}%", 295),
        ]
        for color, label, x0 in items:
            if x0 + 130 > w:
                break
            cv2.rectangle(blended, (x0, 6), (x0 + 14, 20), color, -1)
            cv2.putText(
                blended,
                label,
                (x0 + 20, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
    return blended


def compute_psnr(orig_bgr: np.ndarray, rec_bgr: np.ndarray) -> float:
    """Compute PSNR (dB) between two uint8 BGR frames."""
    diff = orig_bgr.astype(np.float64) - rec_bgr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


# ---------------------------------------------------------------------------
# CLI Interface (encode / decode / inspect)
# ---------------------------------------------------------------------------

def _read_video_frames(video_path: str, max_frames: Optional[int] = None) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.0 or math.isnan(fps):
        fps = 24.0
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


def _print_diagnostics(diag: Dict[str, Any]) -> None:
    print("=" * 68)
    print(f"  LaMosca-VQ (.lmvq v{LMVQ_VERSION}) Encode Summary [{diag['profile']}]")
    print("=" * 68)
    print(f"  Output          : {diag['out_lmvq']}")
    print(f"  Resolution/FPS  : {diag['width']}x{diag['height']} @ {diag['fps']:.2f} fps ({diag['frame_count']} frames)")
    print(f"  Codebook Hash   : {diag['codebook_hash_hex']}")
    print(
        f"  Size            : {diag['lmvq_bytes']:,} B  "
        f"(raw {diag['raw_bytes']:,} B -> {diag['compression_ratio_vs_raw']:.2f}x | "
        f"{diag['bpp']:.3f} bpp | {diag['bitrate_kbps']:.1f} kbps)"
    )
    print(f"  Speed           : {diag['encode_sec']:.2f}s ({diag['encode_fps']:.2f} fps)")
    print("-" * 68)
    print(
        f"  Y Tile Modes    : HOLD={diag['pct_hold']:.1f}%  SHIFT={diag['pct_shift']:.1f}%  "
        f"SHIFT_RES={diag['pct_shift_res']:.1f}%  "
        f"DICT(flat={diag['pct_dict_flat']:.1f}%, s1={diag['pct_dict_s1']:.1f}%, s2={diag['pct_dict_s2']:.1f}%)"
    )
    print(f"  Avg HOLD Dur.   : {diag['avg_hold_duration_frames']:.2f} frames/run")
    print(
        f"  Unique Tokens   : Y-S1={diag['unique_tokens_used']}  "
        f"Y-S2={diag['unique_tokens_y2_used']}  C-S1={diag['unique_tokens_c_used']}"
    )
    print("  Stream Breakdown:")
    sb = diag["stream_breakdown_bytes"]
    total = max(1, diag["lmvq_bytes"])
    for k, v in sb.items():
        print(f"    - {k:<14}: {v:>9,} B ({100.0 * v / total:5.1f}%)")
    print("=" * 68)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lmvq_codec.py",
        description="LaMosca-VQ Experimental Video Codec (100% custom, ZERO FFmpeg compression)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # encode
    p_enc = sub.add_parser("encode", help="Encode a video into a .lmvq file")
    p_enc.add_argument("input_video", help="Input video file readable by OpenCV")
    p_enc.add_argument("output_lmvq", help="Output .lmvq file path")
    p_enc.add_argument(
        "--codebook",
        default=str(Path(__file__).resolve().parent / "universal_codebook.npz"),
        help="Path to universal_codebook.npz",
    )
    p_enc.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="balanced",
        help="Encoding quality/compression profile",
    )
    p_enc.add_argument("--max-frames", type=int, default=None, help="Limit number of frames")
    p_enc.add_argument("--fps", type=float, default=None, help="Override FPS metadata")

    # decode
    p_dec = sub.add_parser("decode", help="Decode a .lmvq file to PNG frames and/or raw/AVI preview")
    p_dec.add_argument("input_lmvq", help="Input .lmvq file path")
    p_dec.add_argument(
        "--codebook",
        default=str(Path(__file__).resolve().parent / "universal_codebook.npz"),
        help="Path to universal_codebook.npz",
    )
    p_dec.add_argument("--out-dir", default=None, help="Directory to save decoded PNG frames")
    p_dec.add_argument("--overlay-dir", default=None, help="Directory to save mode-map overlay PNGs")
    p_dec.add_argument("--out-avi", default=None, help="Optional uncompressed/preview AVI path")

    # inspect
    p_ins = sub.add_parser("inspect", help="Verify checksums and inspect .lmvq metadata")
    p_ins.add_argument("input_lmvq", help="Input .lmvq file path")

    args = parser.parse_args(argv)

    if args.cmd == "encode":
        frames, vid_fps = _read_video_frames(args.input_video, max_frames=args.max_frames)
        fps = args.fps if args.fps is not None else vid_fps
        diag = encode_frames(
            frames_bgr=frames,
            out_lmvq=args.output_lmvq,
            codebook_path=args.codebook,
            profile=args.profile,
            fps=fps,
            return_diagnostics=True,
        )
        assert diag is not None
        _print_diagnostics(diag)
        return 0

    if args.cmd == "decode":
        want_maps = args.overlay_dir is not None
        res = decode_lmvq(args.input_lmvq, args.codebook, return_mode_maps=want_maps)
        frames = res["frames_bgr"]
        hdr = res["header"]
        print(
            f"[OK] Decoded {len(frames)} frames ({hdr['width']}x{hdr['height']} @ "
            f"{hdr['fps']:.2f} fps, profile={hdr['profile']}) in {res['decode_sec']:.2f}s "
            f"({res['decode_fps']:.2f} fps) | CRC32 + BLAKE2b-256 + Codebook verified!"
        )
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(frames):
                cv2.imwrite(str(out_dir / f"frame_{idx:05d}.png"), fr)
            print(f"     Saved {len(frames)} PNG frames to {out_dir}")
        if args.overlay_dir and res["mode_maps"] is not None:
            ov_dir = Path(args.overlay_dir)
            ov_dir.mkdir(parents=True, exist_ok=True)
            for idx, fr in enumerate(frames):
                ov = render_mode_overlay(fr, res["mode_maps"][idx])
                cv2.imwrite(str(ov_dir / f"overlay_{idx:05d}.png"), ov)
            print(f"     Saved {len(frames)} mode-overlay PNGs to {ov_dir}")
        if args.out_avi:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(args.out_avi, fourcc, hdr["fps"], (hdr["width"], hdr["height"]))
            for fr in frames:
                writer.write(fr)
            writer.release()
            print(f"     Saved preview AVI to {args.out_avi}")
        return 0

    if args.cmd == "inspect":
        info = inspect_lmvq(args.input_lmvq)
        hdr = info["header"]
        print("=" * 68)
        print(f"  LaMosca-VQ Container Inspect — VERIFIED (CRC32 + BLAKE2b-256 OK)")
        print("=" * 68)
        print(f"  File            : {info['file']}")
        print(f"  Version/Profile : v{hdr['version']} / {hdr['profile']} (flags=0x{hdr['flags']:02x})")
        print(f"  Resolution/FPS  : {hdr['width']}x{hdr['height']} @ {hdr['fps']:.2f} fps ({hdr['frame_count']} frames, keyint={hdr['keyint']})")
        print(f"  Codebook Hash   : {hdr['codebook_hash_hex']}")
        print(f"  BLAKE2b-256     : {hdr['blake2b_256_hex']}")
        print(f"  CRC32           : 0x{hdr['crc32_hex']}")
        print(
            f"  Size            : {info['lmvq_bytes']:,} B "
            f"(ratio {info['compression_ratio_vs_raw']:.2f}x | {info['bpp']:.3f} bpp | "
            f"{info['bitrate_kbps']:.1f} kbps)"
        )
        print("  Stream Breakdown:")
        sb = info["stream_breakdown_bytes"]
        total = max(1, info["lmvq_bytes"])
        for k, v in sb.items():
            print(f"    - {k:<14}: {v:>9,} B ({100.0 * v / total:5.1f}%)")
        print("=" * 68)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
