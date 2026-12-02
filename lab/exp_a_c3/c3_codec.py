#!/usr/bin/env python3
"""
LaMosca-C3 (Esperimento A) — Micro-Sintetizzatore Neurale Continuo Overfittato + rANS
=====================================================================================
Ispirato a Cool-Chic (Orange) e C3 (Google DeepMind):
  - Piramide latente multi-scala (5 griglie 2D `z_0..z_4` da HxW a H/16xW/16)
  - Micro-sintetizzatore neurale continuo da 1.266 parametri (~0.7-1.1 KB compressi!):
      * MLP 1x1: Conv2d(5, 20, 1) -> GELU -> Conv2d(20, 20, 1) -> GELU -> Conv2d(20, 3, 1)
      * Spatial Residual 3x3: Conv2d(3, 12, 3, pad=1) -> GELU -> Conv2d(12, 3, 3, pad=1)
      * out = clamp(rgb_base + res, 0.0, 1.0)
  - Training Rate-Distortion reale con modello entropico Laplaciano analiticamente stabile,
    Fase 1 rumore uniforme U(-0.5, 0.5) -> Fase 2 STE integer rounding -> Fine-tuning
    post-quantizzazione pesi `int8` + scale `float16`!
  - Serializzazione binaria reale `.lmc3` (magic `LM3C`) compressa con `rans_coder.smart_entropy_compress`
    e decodifica SEMPRE al 100% dal file binario su disco (ZERO FFmpeg!).
  - Estensione video 12 frame: 1 solo sintetizzatore condiviso + delta temporale quantizzato `dz(t)`.
  - Ipotesi Scientifica #A1: Meta-Warm-Start (addestrato solo su video di training esterni) vs Random Init.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = ROOT / "lab"
VQ_DIR = ROOT / "legacy_vq"
EXP_DIR = LAB_DIR / "exp_a_c3"

for _p in (str(VQ_DIR), str(LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_bdrate  # noqa: E402
import rans_coder  # noqa: E402

MAGIC = b"LM3C"
FORMAT_VERSION = 1
FLAG_VIDEO_DELTA = 1
N_SCALES = 5
MLP_HIDDEN = 20
RES_HIDDEN = 12

# Pyramid gains & per-scale LRs (coarse levels get finer precision & faster convergence;
# gains are algebraically folded into mlp1.weight before serialization -> ZERO extra params!)
DEFAULT_PYRAMID_GAINS = (0.40, 0.25, 0.16, 0.10, 0.06)
DEFAULT_PYRAMID_LRZ = (0.05, 0.07, 0.10, 0.15, 0.20)


# ---------------------------------------------------------------------------
# 1. Utilities: Zigzag int8<->uint8, Exact STE, Numerically Stable Laplace CDF
# ---------------------------------------------------------------------------

def zigzag_encode_i8(arr_i8: np.ndarray) -> np.ndarray:
    """Bijective int8 [-128, 127] -> uint8 [0, 255]: 0->0, -1->1, 1->2, -2->3, 2->4..."""
    x = np.asarray(arr_i8, dtype=np.int16)
    u = np.where(x >= 0, 2 * x, -2 * x - 1)
    return np.ascontiguousarray(u, dtype=np.uint8)


def zigzag_decode_i8(arr_u8: np.ndarray) -> np.ndarray:
    """Exact inverse of `zigzag_encode_i8`."""
    u = np.asarray(arr_u8, dtype=np.int16)
    x = np.where((u & 1) == 0, u >> 1, -((u + 1) >> 1))
    return np.ascontiguousarray(x, dtype=np.int8)


def ste_round_clamp(x: torch.Tensor, lo: float = -128.0, hi: float = 127.0) -> torch.Tensor:
    """Straight-through estimator for integer rounding clamped to [lo, hi]."""
    q = torch.round(x).clamp(lo, hi)
    return x + (q - x).detach()


def ste_clamp01(x: torch.Tensor) -> torch.Tensor:
    """Straight-through clamp to [0, 1] avoiding dead gradients while matching exact output."""
    return x + (x.clamp(0.0, 1.0) - x).detach()


def laplace_rate_bits(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Exact, C1-smooth, underflow-free bit-rate `-log2(CDF(x+0.5; b) - CDF(x-0.5; b))`
    for a zero-mean Laplace distribution with scale `b = scale > 0`.
    """
    b = scale.clamp(min=0.04, max=80.0)
    u = torch.abs(x)
    # Branch 1 (|x| <= 0.5): p = 1 - exp(-0.5/b) * cosh(u/b)
    # Use clamped u inside branch 1 to prevent cosh overflow in unselected branch
    u_in = torch.clamp(u, max=0.5)
    p_in = 1.0 - torch.exp(-0.5 / b) * torch.cosh(u_in / b)
    log_p_in = torch.log(p_in.clamp(min=1e-9))

    # Branch 2 (|x| > 0.5): p = 0.5 * exp(-(u - 0.5)/b) * (1 - exp(-1/b))
    # log p = -ln(2) - (u - 0.5)/b + log(1 - exp(-1/b)) -> NEVER underflows!
    one_minus_exp = (-torch.expm1(-1.0 / b)).clamp(min=1e-9)
    log_p_out = -math.log(2.0) - (u - 0.5) / b + torch.log(one_minus_exp)

    log_p = torch.where(u <= 0.5, log_p_in, log_p_out)
    return -log_p.sum() / math.log(2.0)


def pyramid_shapes(h: int, w: int, n_scales: int = N_SCALES) -> List[Tuple[int, int]]:
    return [(max(1, h >> s), max(1, w >> s)) for s in range(n_scales)]


def upsample_pyramid(zs: Sequence[torch.Tensor], h: int, w: int) -> torch.Tensor:
    """Bilinearly upsample all 5 scales to (H, W) with align_corners=False -> (B, 5, H, W)."""
    ups = [zs[0]]
    for z in zs[1:]:
        ups.append(F.interpolate(z, size=(h, w), mode="bilinear", align_corners=False))
    return torch.cat(ups, dim=1)


# ---------------------------------------------------------------------------
# 2. LaMoscaC3Net — Micro-Synthesizer (< 1,500 params, ~1,208 MAC/pixel)
# ---------------------------------------------------------------------------

class LaMoscaC3Net(nn.Module):
    """
    Continuous neural micro-synthesizer (1,266 total parameters):
      - MLP 1x1: Conv2d(5, 20, 1) -> GELU -> Conv2d(20, 20, 1) -> GELU -> Conv2d(20, 3, 1)
      - Spatial Residual 3x3: Conv2d(3, 12, 3, pad=1) -> GELU -> Conv2d(12, 3, 3, pad=1)
      - out = clamp(rgb_base + res, 0.0, 1.0)
    """

    def __init__(
        self,
        n_scales: int = N_SCALES,
        mlp_h: int = MLP_HIDDEN,
        res_h: int = RES_HIDDEN,
    ) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.mlp_h = mlp_h
        self.res_h = res_h

        self.mlp1 = nn.Conv2d(n_scales, mlp_h, kernel_size=1)
        self.mlp2 = nn.Conv2d(mlp_h, mlp_h, kernel_size=1)
        self.mlp3 = nn.Conv2d(mlp_h, 3, kernel_size=1)

        self.res1 = nn.Conv2d(3, res_h, kernel_size=3, padding=1)
        self.res2 = nn.Conv2d(res_h, 3, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.mlp1, self.mlp2, self.mlp3, self.res1):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # Start RGB base around 0.5 and residual near 0 for clean early gradients
        nn.init.constant_(self.mlp3.bias, 0.5)
        nn.init.normal_(self.res2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.res2.bias)

    def ordered_params(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            ("mlp1.w", self.mlp1.weight),
            ("mlp1.b", self.mlp1.bias),
            ("mlp2.w", self.mlp2.weight),
            ("mlp2.b", self.mlp2.bias),
            ("mlp3.w", self.mlp3.weight),
            ("mlp3.b", self.mlp3.bias),
            ("res1.w", self.res1.weight),
            ("res1.b", self.res1.bias),
            ("res2.w", self.res2.weight),
            ("res2.b", self.res2.bias),
        ]

    def count_params(self) -> int:
        return sum(p.numel() for _, p in self.ordered_params())

    def macs_per_pixel(self) -> int:
        """Exact Multiply-Accumulate operations per decoded pixel (neural conv layers)."""
        m1 = self.n_scales * self.mlp_h * 1 * 1
        m2 = self.mlp_h * self.mlp_h * 1 * 1
        m3 = self.mlp_h * 3 * 1 * 1
        r1 = 3 * self.res_h * 3 * 3
        r2 = self.res_h * 3 * 3 * 3
        return int(m1 + m2 + m3 + r1 + r2)

    def forward_with_params(
        self,
        feat: torch.Tensor,
        params: Sequence[torch.Tensor],
        use_ste_clamp: bool = False,
    ) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3, rw1, rb1, rw2, rb2 = params
        x = F.gelu(F.conv2d(feat, w1, b1))
        x = F.gelu(F.conv2d(x, w2, b2))
        rgb_base = F.conv2d(x, w3, b3)
        r = F.gelu(F.conv2d(rgb_base, rw1, rb1, padding=1))
        res = F.conv2d(r, rw2, rb2, padding=1)
        raw = rgb_base + res
        return ste_clamp01(raw) if use_ste_clamp else raw.clamp(0.0, 1.0)

    def forward(self, feat: torch.Tensor, use_ste_clamp: bool = False) -> torch.Tensor:
        params = [p for _, p in self.ordered_params()]
        return self.forward_with_params(feat, params, use_ste_clamp=use_ste_clamp)


def compute_weight_scales_f16(
    net: LaMoscaC3Net,
    base_qw: float,
) -> List[float]:
    """
    Compute per-tensor quantization step (stored exactly as float16 in `.lmc3`).
    Biases get finer step `base_qw / 2` (only 58 params) so colors never shift.
    `mlp1.w` (100 params, holds folded pyramid gains) uses full int8 dynamic range.
    """
    scales: List[float] = []
    for name, p in net.ordered_params():
        max_abs = float(p.detach().abs().max().item())
        if name == "mlp1.w":
            raw_s = max(max_abs / 126.0, 1e-4)
        else:
            floor_q = base_qw * 0.5 if name.endswith(".b") else base_qw
            raw_s = max(floor_q, max_abs / 126.0, 1e-4)
        s_f16 = float(np.float16(raw_s))
        if s_f16 <= 0.0 or not np.isfinite(s_f16):
            s_f16 = float(np.float16(1.0 / 128.0))
        # Ensure max_abs fits inside [-127, 127] after float16 rounding
        while max_abs / s_f16 > 127.0:
            s_f16 = float(np.float16(s_f16 * 1.1))
        scales.append(s_f16)
    return scales


def fold_gains_into_mlp1(net: LaMoscaC3Net, gains: torch.Tensor) -> None:
    """Exact algebraic absorption: conv(feat * gains, W1, b1) == conv(feat, W1 * gains, b1)."""
    with torch.no_grad():
        g = gains.detach().to(device=net.mlp1.weight.device, dtype=net.mlp1.weight.dtype)
        net.mlp1.weight.mul_(g.view(1, net.n_scales, 1, 1))


def quantize_params_ste(
    net: LaMoscaC3Net,
    scales_f16: Sequence[float],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Return `(dequant_params_ste, q_int_ste)` using exact float16 scales."""
    deq_list: List[torch.Tensor] = []
    qint_list: List[torch.Tensor] = []
    for (_, p), s in zip(net.ordered_params(), scales_f16):
        q_int = ste_round_clamp(p / s, -128.0, 127.0)
        deq_list.append(q_int * s)
        qint_list.append(q_int)
    return deq_list, qint_list


def extract_quantized_weights_i8(
    net: LaMoscaC3Net,
    scales_f16: Sequence[float],
) -> np.ndarray:
    """Extract concatenated int8 quantized weights matching `quantize_params_ste` bit-for-bit."""
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for (_, p), s in zip(net.ordered_params(), scales_f16):
            q = torch.round(p / s).clamp(-128.0, 127.0).to(torch.int8).cpu().numpy().ravel()
            chunks.append(q)
    return np.concatenate(chunks, axis=0)


def load_quantized_weights_into_net(
    net: LaMoscaC3Net,
    scales_f16: Sequence[float],
    flat_i8: np.ndarray,
) -> None:
    """Bit-exact loader from int8 vector + float16 scales into `LaMoscaC3Net`."""
    off = 0
    with torch.no_grad():
        for (_, p), s in zip(net.ordered_params(), scales_f16):
            n = p.numel()
            q = flat_i8[off : off + n].astype(np.float32).reshape(tuple(p.shape)) * float(s)
            p.copy_(torch.from_numpy(q))
            off += n
    if off != flat_i8.size:
        raise ValueError(f"Weight count mismatch: consumed {off}, got {flat_i8.size}")


# ---------------------------------------------------------------------------
# 3. Binary `.lmc3` Serialization & 100%-From-Disk Decoding
# ---------------------------------------------------------------------------

def _pack_stream(raw_u8: np.ndarray, kind: str = "dct_band") -> Tuple[bytes, str]:
    comp, winner = rans_coder.smart_entropy_compress(raw_u8.tobytes(), kind=kind)
    return struct.pack("<I", len(comp)) + comp, winner


def _unpack_stream(buf: bytes, off: int, raw_len: int) -> Tuple[np.ndarray, int]:
    (clen,) = struct.unpack_from("<I", buf, off)
    off += 4
    comp = buf[off : off + clen]
    off += clen
    raw = rans_coder.smart_entropy_decompress(comp, raw_len)
    if len(raw) != raw_len:
        raise RuntimeError(f"Entropy decode length mismatch: expected {raw_len}, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).copy(), off


def write_lmc3_still(
    out_path: Path,
    h: int,
    w: int,
    scales_f16: Sequence[float],
    weights_i8: np.ndarray,
    latents_i8: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Write real `.lmc3` still binary file to disk and return exact byte breakdown."""
    parts: List[bytes] = []
    hdr = struct.pack(
        "<4sBBHHHBBB",
        MAGIC,
        FORMAT_VERSION,
        0,  # flags = still
        int(h),
        int(w),
        1,  # T = 1
        len(latents_i8),
        MLP_HIDDEN,
        RES_HIDDEN,
    )
    parts.append(hdr)
    header_bytes = len(hdr)

    # Synthesizer weights: 10 x float16 scales + rANS-compressed zigzag int8 weights
    scales_bytes = np.asarray(scales_f16, dtype=np.float16).tobytes()
    w_packed, w_ent = _pack_stream(zigzag_encode_i8(weights_i8), kind="dct_band")
    parts.append(scales_bytes)
    parts.append(w_packed)
    net_bytes = len(scales_bytes) + len(w_packed)

    # Multi-scale latents z_0..z_4
    latent_bytes = 0
    scale_bytes: List[int] = []
    scale_ents: List[str] = []
    for z_i8 in latents_i8:
        z_packed, z_ent = _pack_stream(zigzag_encode_i8(z_i8.ravel()), kind="dct_band")
        parts.append(z_packed)
        latent_bytes += len(z_packed)
        scale_bytes.append(len(z_packed))
        scale_ents.append(z_ent)

    blob = b"".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    disk_bytes = out_path.stat().st_size
    assert disk_bytes == len(blob) == header_bytes + net_bytes + latent_bytes

    return {
        "total_bytes": int(disk_bytes),
        "header_bytes": int(header_bytes),
        "net_bytes": int(net_bytes),
        "latent_bytes": int(latent_bytes),
        "scale_bytes": scale_bytes,
        "w_entropy": w_ent,
        "scale_entropies": scale_ents,
    }


def write_lmc3_video(
    out_path: Path,
    h: int,
    w: int,
    t_frames: int,
    scales_f16: Sequence[float],
    weights_i8: np.ndarray,
    z0_i8_list: Sequence[np.ndarray],
    dz_i8_list: Sequence[np.ndarray],  # each shape (T-1, Hs, Ws)
) -> Dict[str, Any]:
    """Write real `.lmc3` video binary file (1 shared synth + z0 + delta dz(t))."""
    parts: List[bytes] = []
    hdr = struct.pack(
        "<4sBBHHHBBB",
        MAGIC,
        FORMAT_VERSION,
        FLAG_VIDEO_DELTA,
        int(h),
        int(w),
        int(t_frames),
        len(z0_i8_list),
        MLP_HIDDEN,
        RES_HIDDEN,
    )
    parts.append(hdr)
    header_bytes = len(hdr)

    scales_bytes = np.asarray(scales_f16, dtype=np.float16).tobytes()
    w_packed, w_ent = _pack_stream(zigzag_encode_i8(weights_i8), kind="dct_band")
    parts.append(scales_bytes)
    parts.append(w_packed)
    net_bytes = len(scales_bytes) + len(w_packed)

    latent_bytes = 0
    i_bytes = 0
    p_bytes = 0

    # Keyframe z0 (t=0)
    for z_i8 in z0_i8_list:
        packed, _ = _pack_stream(zigzag_encode_i8(z_i8.ravel()), kind="dct_band")
        parts.append(packed)
        latent_bytes += len(packed)
        i_bytes += len(packed)

    # Temporal deltas dz (t=1..T-1):
    # Scale 0 per-frame (each <= 220 KB so rANS runs + static frames collapse to 6 bytes!)
    if t_frames > 1:
        dz0 = dz_i8_list[0]  # (T-1, H, W)
        for fi in range(t_frames - 1):
            packed, _ = _pack_stream(zigzag_encode_i8(dz0[fi].ravel()), kind="dct_band")
            parts.append(packed)
            latent_bytes += len(packed)
            p_bytes += len(packed)
        # Scales 1..4 pooled across T-1 frames (each <= 170 KB -> full rANS + shared freq table)
        for s in range(1, len(dz_i8_list)):
            packed, _ = _pack_stream(zigzag_encode_i8(dz_i8_list[s].ravel()), kind="dct_band")
            parts.append(packed)
            latent_bytes += len(packed)
            p_bytes += len(packed)

    blob = b"".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    disk_bytes = out_path.stat().st_size
    assert disk_bytes == len(blob) == header_bytes + net_bytes + latent_bytes

    return {
        "total_bytes": int(disk_bytes),
        "header_bytes": int(header_bytes),
        "net_bytes": int(net_bytes),
        "latent_bytes": int(latent_bytes),
        "keyframe_latent_bytes": int(i_bytes),
        "delta_latent_bytes": int(p_bytes),
        "w_entropy": w_ent,
    }


@torch.no_grad()
def decode_lmc3_file(lmc3_path: Path, decode_threads: int = 4) -> Dict[str, Any]:
    """
    100% REAL decoder reading `.lmc3` from scratch from disk:
      - Reads binary file
      - Entropy-decompresses quantized weights & multi-scale latents
      - Reconstructs RGB frames through `LaMoscaC3Net`
      - Measures true end-to-end decode time (file I/O + entropy + neural synthesis)
    """
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(decode_threads)
    try:
        t0 = time.perf_counter()
        buf = Path(lmc3_path).read_bytes()
        total_bytes = len(buf)

        magic, ver, flags, h, w, t_frames, n_scales, mlp_h, res_h = struct.unpack_from("<4sBBHHHBBB", buf, 0)
        if magic != MAGIC or ver != FORMAT_VERSION:
            raise ValueError(f"Invalid .lmc3 header: magic={magic!r}, ver={ver}")
        off = 15

        net = LaMoscaC3Net(n_scales=n_scales, mlp_h=mlp_h, res_h=res_h)
        n_params = net.count_params()
        n_tensors = len(net.ordered_params())

        scales_f16 = np.frombuffer(buf, dtype=np.float16, count=n_tensors, offset=off).astype(np.float32).tolist()
        off += 2 * n_tensors
        w_u8, off = _unpack_stream(buf, off, n_params)
        w_i8 = zigzag_decode_i8(w_u8)
        load_quantized_weights_into_net(net, scales_f16, w_i8)
        net.eval()

        shapes = pyramid_shapes(h, w, n_scales)
        t_ent0 = time.perf_counter()

        if (flags & FLAG_VIDEO_DELTA) == 0:
            zs: List[torch.Tensor] = []
            for hs, ws in shapes:
                u8, off = _unpack_stream(buf, off, hs * ws)
                z_i8 = zigzag_decode_i8(u8).reshape(1, 1, hs, ws)
                zs.append(torch.from_numpy(z_i8.astype(np.float32)))
        else:
            z0_list: List[np.ndarray] = []
            for hs, ws in shapes:
                u8, off = _unpack_stream(buf, off, hs * ws)
                z0_list.append(zigzag_decode_i8(u8).reshape(1, hs, ws).astype(np.int32))
            zs = []
            if t_frames == 1:
                for z0 in z0_list:
                    zs.append(torch.from_numpy(z0[:, None, :, :].astype(np.float32)))
            else:
                # Scale 0 per-frame deltas
                h0, w0 = shapes[0]
                dz0_frames = []
                for _ in range(t_frames - 1):
                    u8, off = _unpack_stream(buf, off, h0 * w0)
                    dz0_frames.append(zigzag_decode_i8(u8).reshape(1, h0, w0).astype(np.int32))
                dz0 = np.concatenate(dz0_frames, axis=0)
                z0_full = np.concatenate([z0_list[0], z0_list[0] + np.cumsum(dz0, axis=0)], axis=0)
                zs.append(torch.from_numpy(z0_full[:, None, :, :].astype(np.float32)))

                # Scales 1..4 pooled deltas
                for s in range(1, n_scales):
                    hs, ws = shapes[s]
                    u8, off = _unpack_stream(buf, off, (t_frames - 1) * hs * ws)
                    dzs = zigzag_decode_i8(u8).reshape(t_frames - 1, hs, ws).astype(np.int32)
                    z_full = np.concatenate([z0_list[s], z0_list[s] + np.cumsum(dzs, axis=0)], axis=0)
                    zs.append(torch.from_numpy(z_full[:, None, :, :].astype(np.float32)))

        if off != total_bytes:
            raise RuntimeError(f"Trailing bytes in .lmc3: parsed {off} / {total_bytes}")

        t_syn0 = time.perf_counter()
        feat = upsample_pyramid(zs, h, w).to(memory_format=torch.channels_last)
        net = net.to(memory_format=torch.channels_last)
        out = net(feat, use_ste_clamp=False)  # (T, 3, H, W) in [0, 1]
        out_u8 = torch.round(out * 255.0).clamp(0.0, 255.0).to(torch.uint8)
        # Convert RGB -> BGR list
        out_np = out_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        frames_bgr = [cv2.cvtColor(out_np[i], cv2.COLOR_RGB2BGR) for i in range(t_frames)]
        t_end = time.perf_counter()

        total_sec = max(1e-6, t_end - t0)
        ent_sec = max(1e-6, t_syn0 - t_ent0)
        syn_sec = max(1e-6, t_end - t_syn0)

        return {
            "frames_bgr": frames_bgr,
            "total_bytes": int(total_bytes),
            "bpp": round((total_bytes * 8.0) / float(t_frames * h * w), 6),
            "dec_sec": total_sec,
            "dec_fps": round(t_frames / total_sec, 2),
            "ent_ms": round(ent_sec * 1000.0, 2),
            "syn_ms": round(syn_sec * 1000.0, 2),
            "syn_fps": round(t_frames / syn_sec, 2),
            "n_params": n_params,
            "macs_per_pixel": net.macs_per_pixel(),
            "h": h,
            "w": w,
            "t_frames": t_frames,
        }
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 4. Still Image Encoder (R-D Training + Weight Quantization FT + `.lmc3`)
# ---------------------------------------------------------------------------

def _pick_base_qw(lambda_rd: float) -> float:
    if lambda_rd >= 3e-3:
        return 1.0 / 32.0
    if lambda_rd >= 3e-4:
        return 1.0 / 64.0
    return 1.0 / 128.0


def _frame_bgr_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()


def encode_still_c3(
    frame_bgr: np.ndarray,
    out_path: Path,
    lambda_rd: float,
    steps: int = 680,
    ft_steps: int = 40,
    init_bundle: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Overfit a `LaMoscaC3Net` + 5-scale latent pyramid on a single RGB image with real
    Rate-Distortion loss, per-scale pyramid gains (algebraically folded into `mlp1.weight`),
    and post-quantization weight STE fine-tuning -> write real `.lmc3`.
    """
    prev_threads = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        h, w = frame_bgr.shape[:2]
        n_pix = float(h * w)
        target = _frame_bgr_to_tensor(frame_bgr).to(memory_format=torch.channels_last)

        net = LaMoscaC3Net().to(memory_format=torch.channels_last)
        gains_init = torch.tensor(DEFAULT_PYRAMID_GAINS, dtype=torch.float32)
        is_warm = init_bundle is not None
        if init_bundle is not None:
            if "net" in init_bundle:
                net.load_state_dict(init_bundle["net"])
                if "gains" in init_bundle:
                    gains_init = init_bundle["gains"].detach().clone().float()
            else:
                net.load_state_dict(init_bundle)
            net = net.to(memory_format=torch.channels_last)

        shapes = pyramid_shapes(h, w, N_SCALES)
        # Initialize latent grids at 0 (zero-rate start; Adam grows detail where R-D justifies it)
        zs = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, hs, ws)) for hs, ws in shapes])
        gains = nn.Parameter(gains_init)
        # Learnable Laplace log-scales per pyramid level + 1 for network weights
        log_scales = nn.Parameter(torch.tensor([-0.8, -0.3, 0.2, 0.8, 1.3], dtype=torch.float32))
        log_w_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        lrz_scale = 1.25 if is_warm else 1.0
        lrz_list = [lr * lrz_scale for lr in DEFAULT_PYRAMID_LRZ]
        lr_w_max = 0.011 if is_warm else 0.020
        lr_s_max = 0.04
        lr_g_max = 0.010 if is_warm else 0.015

        param_groups: List[Dict[str, Any]] = [{"params": [zs[i]], "lr": lrz_list[i]} for i in range(N_SCALES)]
        param_groups.append({"params": list(net.parameters()), "lr": lr_w_max})
        param_groups.append({"params": [log_scales, log_w_scale], "lr": lr_s_max})
        param_groups.append({"params": [gains], "lr": lr_g_max})
        opt = torch.optim.Adam(param_groups)

        phase1_steps = int(round(steps * 0.72))
        base_qw = _pick_base_qw(lambda_rd)

        # --- Phase 1 (72%): Uniform noise U(-0.5, 0.5) & Phase 2 (28%): STE hard rounding ---
        best_rd = float("inf")
        best_net_state: Optional[Dict[str, torch.Tensor]] = None
        best_zs_data: Optional[List[torch.Tensor]] = None
        best_gains_data: Optional[torch.Tensor] = None

        for step in range(steps):
            prog = step / max(1, steps - 1)
            cos_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for i in range(N_SCALES):
                opt.param_groups[i]["lr"] = lrz_list[i] * cos_mult
            opt.param_groups[N_SCALES]["lr"] = lr_w_max * cos_mult
            opt.param_groups[N_SCALES + 1]["lr"] = lr_s_max * cos_mult
            opt.param_groups[N_SCALES + 2]["lr"] = lr_g_max * cos_mult

            scales = torch.exp(log_scales).clamp(0.04, 60.0)
            in_phase2 = step >= phase1_steps

            zq_scaled: List[torch.Tensor] = []
            rate_bits = torch.tensor(0.0)
            for s_idx, z in enumerate(zs):
                if not in_phase2:
                    z_q = z + (torch.rand_like(z) - 0.5)
                else:
                    z_q = ste_round_clamp(z, -128.0, 127.0)
                rate_bits = rate_bits + laplace_rate_bits(z_q, scales[s_idx])
                zq_scaled.append(z_q * gains[s_idx])

            feat = upsample_pyramid(zq_scaled, h, w).to(memory_format=torch.channels_last)
            out = net(feat, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            bpp_est = rate_bits / n_pix
            loss = mse + lambda_rd * bpp_est

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if in_phase2 and ((step + 1) % 20 == 0 or step == steps - 1):
                rd_val = float(loss.item())
                if rd_val < best_rd:
                    best_rd = rd_val
                    best_net_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    best_zs_data = [z.detach().clone() for z in zs]
                    best_gains_data = gains.detach().clone()

        if best_net_state is not None and best_zs_data is not None and best_gains_data is not None:
            net.load_state_dict(best_net_state)
            with torch.no_grad():
                for z, bz in zip(zs, best_zs_data):
                    z.copy_(bz)
                gains.copy_(best_gains_data)

        # Algebraically fold per-scale gains into mlp1.weight -> 0 extra parameters!
        fold_gains_into_mlp1(net, gains)

        # --- Phase 3: Post-quantization weight fine-tuning (int8 weights + float16 scales + STE) ---
        scales_f16 = compute_weight_scales_f16(net, base_qw=base_qw)
        opt_ft = torch.optim.Adam(
            [
                {"params": list(net.parameters()), "lr": 0.0035},
                {"params": list(zs), "lr": 0.005},
                {"params": [log_scales, log_w_scale], "lr": 0.015},
            ]
        )

        best_ft_rd = float("inf")
        best_ft_w_i8: Optional[np.ndarray] = None
        best_ft_z_i8: Optional[List[np.ndarray]] = None

        for ft in range(ft_steps):
            prog = ft / max(1, ft_steps - 1)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_ft.param_groups[0]["lr"] = 0.0035 * mult
            opt_ft.param_groups[1]["lr"] = 0.005 * mult

            deq_params, qint_params = quantize_params_ste(net, scales_f16)
            scales = torch.exp(log_scales).clamp(0.04, 60.0)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)

            zq_list = [ste_round_clamp(z, -128.0, 127.0) for z in zs]
            rate_bits = torch.tensor(0.0)
            for s_idx, z_q in enumerate(zq_list):
                rate_bits = rate_bits + laplace_rate_bits(z_q, scales[s_idx])
            w_bits = torch.tensor(0.0)
            for qp in qint_params:
                w_bits = w_bits + laplace_rate_bits(qp, w_scale)

            feat = upsample_pyramid(zq_list, h, w).to(memory_format=torch.channels_last)
            out = net.forward_with_params(feat, deq_params, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + w_bits) / n_pix)

            rd_val = float(loss.item())
            if rd_val < best_ft_rd:
                best_ft_rd = rd_val
                best_ft_w_i8 = extract_quantized_weights_i8(net, scales_f16)
                best_ft_z_i8 = [
                    torch.round(z.detach()).clamp(-128.0, 127.0).to(torch.int8).squeeze().cpu().numpy()
                    for z in zs
                ]

            opt_ft.zero_grad(set_to_none=True)
            loss.backward()
            opt_ft.step()

        assert best_ft_w_i8 is not None and best_ft_z_i8 is not None
        with torch.no_grad():
            deq_params, qint_params = quantize_params_ste(net, scales_f16)
            scales = torch.exp(log_scales).clamp(0.04, 60.0)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            zq_list = [torch.round(z).clamp(-128.0, 127.0) for z in zs]
            rate_bits = sum(laplace_rate_bits(zq, scales[i]) for i, zq in enumerate(zq_list))
            w_bits = sum(laplace_rate_bits(qp, w_scale) for qp in qint_params)
            feat = upsample_pyramid(zq_list, h, w).to(memory_format=torch.channels_last)
            out = net.forward_with_params(feat, deq_params, use_ste_clamp=False)
            final_rd = float((F.mse_loss(out, target) + lambda_rd * ((rate_bits + w_bits) / n_pix)).item())
            if final_rd < best_ft_rd:
                best_ft_w_i8 = extract_quantized_weights_i8(net, scales_f16)
                best_ft_z_i8 = [zq.to(torch.int8).squeeze().cpu().numpy() for zq in zq_list]

        write_info = write_lmc3_still(out_path, h, w, scales_f16, best_ft_w_i8, best_ft_z_i8)
        enc_sec = max(1e-6, time.perf_counter() - t0)

        return {
            **write_info,
            "bpp": round((write_info["total_bytes"] * 8.0) / n_pix, 6),
            "enc_sec": round(enc_sec, 3),
            "enc_fps": round(1.0 / enc_sec, 4),
            "lambda_rd": float(lambda_rd),
            "steps": int(steps),
            "ft_steps": int(ft_steps),
            "n_params": net.count_params(),
            "macs_per_pixel": net.macs_per_pixel(),
        }
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 5. Video 12-Frame Encoder (1 Shared Micro-Synth + Quantized Delta dz(t))
# ---------------------------------------------------------------------------

def encode_video_c3(
    frames_bgr: Sequence[np.ndarray],
    out_path: Path,
    lambda_rd: float,
    steps: int = 160,
    kf_warmup_steps: int = 140,
    ft_steps: int = 20,
    init_bundle: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Overfit ONE shared `LaMoscaC3Net` (~1 KB for all T frames!) + keyframe pyramid `z0`
    + temporal delta pyramid `dz(t) = z_q(t) - z_q(t-1)` with R-D loss `MSE + lambda * R(z0, dz)`.
    Uses a fast Keyframe-First warmup (B=1 on frame 0) so `z0` is crisp before joint B=T training,
    keeping static regions cleanly at `dz = 0`!
    """
    prev_threads = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        t_frames = len(frames_bgr)
        h, w = frames_bgr[0].shape[:2]
        frame_pix = float(h * w)
        total_pix = float(t_frames * h * w)

        tgt_list = [_frame_bgr_to_tensor(fr) for fr in frames_bgr]
        target = torch.cat(tgt_list, dim=0).to(memory_format=torch.channels_last)  # (T, 3, H, W)
        target0 = target[0:1]

        net = LaMoscaC3Net().to(memory_format=torch.channels_last)
        gains_init = torch.tensor(DEFAULT_PYRAMID_GAINS, dtype=torch.float32)
        is_warm = init_bundle is not None
        if init_bundle is not None:
            if "net" in init_bundle:
                net.load_state_dict(init_bundle["net"])
                if "gains" in init_bundle:
                    gains_init = init_bundle["gains"].detach().clone().float()
            else:
                net.load_state_dict(init_bundle)
            net = net.to(memory_format=torch.channels_last)

        shapes = pyramid_shapes(h, w, N_SCALES)
        z0_params = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, hs, ws)) for hs, ws in shapes])
        dz_params = nn.ParameterList(
            [nn.Parameter(torch.zeros(max(0, t_frames - 1), 1, hs, ws)) for hs, ws in shapes]
        )
        gains = nn.Parameter(gains_init)

        # Separate Laplace scales for keyframe z0 and temporal deltas dz
        log_scales_i = nn.Parameter(torch.tensor([-0.8, -0.3, 0.2, 0.8, 1.3], dtype=torch.float32))
        log_scales_p = nn.Parameter(torch.tensor([-2.0, -1.5, -1.0, -0.6, -0.3], dtype=torch.float32))
        log_w_scale = nn.Parameter(torch.tensor(1.8, dtype=torch.float32))

        # --- Stage 1: Fast Keyframe-First Warmup (B=1 on frame 0 -> ~6s!) ---
        # Frame 0 acts as reference anchor for all T frames, so warm it with lambda * 0.4
        if kf_warmup_steps > 0:
            kf_lrz = [lr * 1.2 for lr in DEFAULT_PYRAMID_LRZ]
            kf_lrw = 0.012 if is_warm else 0.020
            opt_kf = torch.optim.Adam(
                [{"params": [z0_params[i]], "lr": kf_lrz[i]} for i in range(N_SCALES)]
                + [
                    {"params": list(net.parameters()), "lr": kf_lrw},
                    {"params": [log_scales_i], "lr": 0.04},
                    {"params": [gains], "lr": 0.012},
                ]
            )
            lam_kf = lambda_rd * 0.4
            for ks in range(kf_warmup_steps):
                prog = ks / max(1, kf_warmup_steps - 1)
                cm = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for i in range(N_SCALES):
                    opt_kf.param_groups[i]["lr"] = kf_lrz[i] * cm
                opt_kf.param_groups[N_SCALES]["lr"] = kf_lrw * cm

                scales_i = torch.exp(log_scales_i).clamp(0.04, 60.0)
                zq0_scaled = []
                rb0 = torch.tensor(0.0)
                for s_idx, z0 in enumerate(z0_params):
                    z0_n = z0 + (torch.rand_like(z0) - 0.5)
                    rb0 = rb0 + laplace_rate_bits(z0_n, scales_i[s_idx])
                    zq0_scaled.append(z0_n * gains[s_idx])
                feat0 = upsample_pyramid(zq0_scaled, h, w).to(memory_format=torch.channels_last)
                out0 = net(feat0, use_ste_clamp=True)
                loss0 = F.mse_loss(out0, target0) + lam_kf * (rb0 / frame_pix)
                opt_kf.zero_grad(set_to_none=True)
                loss0.backward()
                opt_kf.step()

        # --- Stage 2: Joint Full-Clip Temporal Training (B=T) ---
        lrz0_list = [lr * 0.75 for lr in DEFAULT_PYRAMID_LRZ]
        lrdz_list = [lr * 1.35 for lr in DEFAULT_PYRAMID_LRZ]
        lr_w_max = 0.008
        lr_s_max = 0.04
        lr_g_max = 0.008

        param_groups: List[Dict[str, Any]] = []
        for i in range(N_SCALES):
            param_groups.append({"params": [z0_params[i]], "lr": lrz0_list[i]})
            param_groups.append({"params": [dz_params[i]], "lr": lrdz_list[i]})
        idx_net = 2 * N_SCALES
        param_groups.append({"params": list(net.parameters()), "lr": lr_w_max})
        param_groups.append({"params": [log_scales_i, log_scales_p, log_w_scale], "lr": lr_s_max})
        param_groups.append({"params": [gains], "lr": lr_g_max})
        opt = torch.optim.Adam(param_groups)

        phase1_steps = int(round(steps * 0.65))
        base_qw = 1.0 / 128.0

        best_rd = float("inf")
        best_state: Optional[
            Tuple[Dict[str, torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor]
        ] = None

        for step in range(steps):
            prog = step / max(1, steps - 1)
            cos_mult = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for i in range(N_SCALES):
                opt.param_groups[2 * i]["lr"] = lrz0_list[i] * cos_mult
                opt.param_groups[2 * i + 1]["lr"] = lrdz_list[i] * cos_mult
            opt.param_groups[idx_net]["lr"] = lr_w_max * cos_mult
            opt.param_groups[idx_net + 1]["lr"] = lr_s_max * cos_mult
            opt.param_groups[idx_net + 2]["lr"] = lr_g_max * cos_mult

            scales_i = torch.exp(log_scales_i).clamp(0.04, 60.0)
            scales_p = torch.exp(log_scales_p).clamp(0.04, 60.0)
            in_phase2 = step >= phase1_steps

            z_syn_list: List[torch.Tensor] = []
            rate_bits = torch.tensor(0.0)

            for s_idx in range(N_SCALES):
                z0 = z0_params[s_idx]
                dz = dz_params[s_idx]
                if not in_phase2:
                    if t_frames > 1:
                        z_full = torch.cat([z0, z0 + torch.cumsum(dz, dim=0)], dim=0)
                    else:
                        z_full = z0
                    z_syn = z_full + (torch.rand_like(z_full) - 0.5)
                    z0_r = z0 + (torch.rand_like(z0) - 0.5)
                    rate_bits = rate_bits + laplace_rate_bits(z0_r, scales_i[s_idx])
                    if t_frames > 1:
                        dz_r = dz + (torch.rand_like(dz) - 0.5)
                        rate_bits = rate_bits + laplace_rate_bits(dz_r, scales_p[s_idx])
                else:
                    z0_q = ste_round_clamp(z0, -128.0, 127.0)
                    rate_bits = rate_bits + laplace_rate_bits(z0_q, scales_i[s_idx])
                    if t_frames > 1:
                        dz_q = ste_round_clamp(dz, -128.0, 127.0)
                        rate_bits = rate_bits + laplace_rate_bits(dz_q, scales_p[s_idx])
                        z_syn = torch.cat([z0_q, z0_q + torch.cumsum(dz_q, dim=0)], dim=0)
                    else:
                        z_syn = z0_q
                z_syn_list.append(z_syn * gains[s_idx])

            feat = upsample_pyramid(z_syn_list, h, w).to(memory_format=torch.channels_last)
            out = net(feat, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * (rate_bits / total_pix)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if in_phase2 and ((step + 1) % 10 == 0 or step == steps - 1):
                rd_val = float(loss.item())
                if rd_val < best_rd:
                    best_rd = rd_val
                    best_state = (
                        {k: v.detach().clone() for k, v in net.state_dict().items()},
                        [p.detach().clone() for p in z0_params],
                        [p.detach().clone() for p in dz_params],
                        gains.detach().clone(),
                    )

        if best_state is not None:
            net.load_state_dict(best_state[0])
            with torch.no_grad():
                for p, bp in zip(z0_params, best_state[1]):
                    p.copy_(bp)
                for p, bp in zip(dz_params, best_state[2]):
                    p.copy_(bp)
                gains.copy_(best_state[3])

        fold_gains_into_mlp1(net, gains)

        # --- Phase 3: Post-quantization weight fine-tuning ---
        scales_f16 = compute_weight_scales_f16(net, base_qw=base_qw)
        opt_ft = torch.optim.Adam(
            [
                {"params": list(net.parameters()), "lr": 0.003},
                {"params": list(z0_params) + list(dz_params), "lr": 0.004},
                {"params": [log_scales_i, log_scales_p, log_w_scale], "lr": 0.015},
            ]
        )

        best_ft_rd = float("inf")
        best_w_i8: Optional[np.ndarray] = None
        best_z0_i8: Optional[List[np.ndarray]] = None
        best_dz_i8: Optional[List[np.ndarray]] = None

        for ft in range(ft_steps):
            prog = ft / max(1, ft_steps - 1)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_ft.param_groups[0]["lr"] = 0.003 * mult
            opt_ft.param_groups[1]["lr"] = 0.004 * mult

            deq_params, qint_params = quantize_params_ste(net, scales_f16)
            scales_i = torch.exp(log_scales_i).clamp(0.04, 60.0)
            scales_p = torch.exp(log_scales_p).clamp(0.04, 60.0)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)

            z_syn_list = []
            rate_bits = torch.tensor(0.0)
            for s_idx in range(N_SCALES):
                z0_q = ste_round_clamp(z0_params[s_idx], -128.0, 127.0)
                rate_bits = rate_bits + laplace_rate_bits(z0_q, scales_i[s_idx])
                if t_frames > 1:
                    dz_q = ste_round_clamp(dz_params[s_idx], -128.0, 127.0)
                    rate_bits = rate_bits + laplace_rate_bits(dz_q, scales_p[s_idx])
                    z_syn_list.append(torch.cat([z0_q, z0_q + torch.cumsum(dz_q, dim=0)], dim=0))
                else:
                    z_syn_list.append(z0_q)

            w_bits = sum(laplace_rate_bits(qp, w_scale) for qp in qint_params)
            feat = upsample_pyramid(z_syn_list, h, w).to(memory_format=torch.channels_last)
            out = net.forward_with_params(feat, deq_params, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + w_bits) / total_pix)

            rd_val = float(loss.item())
            if rd_val < best_ft_rd:
                best_ft_rd = rd_val
                best_w_i8 = extract_quantized_weights_i8(net, scales_f16)
                best_z0_i8 = [
                    torch.round(p.detach()).clamp(-128.0, 127.0).to(torch.int8).squeeze(0).squeeze(0).cpu().numpy()
                    for p in z0_params
                ]
                best_dz_i8 = [
                    torch.round(p.detach()).clamp(-128.0, 127.0).to(torch.int8).squeeze(1).cpu().numpy()
                    for p in dz_params
                ]

            opt_ft.zero_grad(set_to_none=True)
            loss.backward()
            opt_ft.step()

        assert best_w_i8 is not None and best_z0_i8 is not None and best_dz_i8 is not None
        write_info = write_lmc3_video(out_path, h, w, t_frames, scales_f16, best_w_i8, best_z0_i8, best_dz_i8)
        enc_sec = max(1e-6, time.perf_counter() - t0)

        return {
            **write_info,
            "bpp": round((write_info["total_bytes"] * 8.0) / total_pix, 6),
            "enc_sec": round(enc_sec, 3),
            "enc_fps": round(t_frames / enc_sec, 3),
            "lambda_rd": float(lambda_rd),
            "steps": int(steps),
            "ft_steps": int(ft_steps),
            "n_params": net.count_params(),
            "macs_per_pixel": net.macs_per_pixel(),
        }
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 6. Hypothesis #A1: Meta-Warm-Start Pretraining (STRICTLY on Training Videos!)
# ---------------------------------------------------------------------------

def train_meta_synth_init(save_path: Path, steps: int = 240, threads: int = 4) -> Dict[str, Any]:
    """
    Pre-train a shared `LaMoscaC3Net` initialization `meta_synth_init.pt` STRICTLY on
    2 frames drawn ONLY from training videos (`sample_uhd_clip` and `sample_clip_a`), NEVER test videos!
    """
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(123)
        np.random.seed(123)

        h, w = 192, 320
        vid_a = ROOT / "sample_uhd_portrait.mp4"
        vid_b = ROOT / "sample_music_a.mp4"
        fa, _ = eval_bdrate._read_video_frames(vid_a, 2.0, 1, w, h)
        fb, _ = eval_bdrate._read_video_frames(vid_b, 18.0, 1, w, h)
        assert len(fa) == 1 and len(fb) == 1, "Failed to read training frames"

        target = torch.cat([_frame_bgr_to_tensor(fa[0]), _frame_bgr_to_tensor(fb[0])], dim=0).to(
            memory_format=torch.channels_last
        )  # (2, 3, H, W)
        net = LaMoscaC3Net().to(memory_format=torch.channels_last)
        shapes = pyramid_shapes(h, w, N_SCALES)
        zs = nn.ParameterList([nn.Parameter(torch.zeros(2, 1, hs, ws)) for hs, ws in shapes])
        gains = nn.Parameter(torch.tensor(DEFAULT_PYRAMID_GAINS, dtype=torch.float32))
        log_scales = nn.Parameter(torch.tensor([-0.8, -0.3, 0.2, 0.8, 1.3], dtype=torch.float32))

        param_groups: List[Dict[str, Any]] = [
            {"params": [zs[i]], "lr": DEFAULT_PYRAMID_LRZ[i]} for i in range(N_SCALES)
        ]
        param_groups.append({"params": list(net.parameters()), "lr": 0.020})
        param_groups.append({"params": [log_scales], "lr": 0.04})
        param_groups.append({"params": [gains], "lr": 0.015})
        opt = torch.optim.Adam(param_groups)

        lam = 8e-4
        n_pix = float(2 * h * w)
        for step in range(steps):
            prog = step / max(1, steps - 1)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for i in range(N_SCALES):
                opt.param_groups[i]["lr"] = DEFAULT_PYRAMID_LRZ[i] * mult
            opt.param_groups[N_SCALES]["lr"] = 0.020 * mult
            opt.param_groups[N_SCALES + 2]["lr"] = 0.015 * mult

            scales = torch.exp(log_scales).clamp(0.04, 60.0)
            zq_scaled = []
            rate_bits = torch.tensor(0.0)
            for s_idx, z in enumerate(zs):
                z_q = z + (torch.rand_like(z) - 0.5)
                rate_bits = rate_bits + laplace_rate_bits(z_q, scales[s_idx])
                zq_scaled.append(z_q * gains[s_idx])

            feat = upsample_pyramid(zq_scaled, h, w).to(memory_format=torch.channels_last)
            out = net(feat, use_ste_clamp=True)
            loss = F.mse_loss(out, target) + lam * (rate_bits / n_pix)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            zq_hard = [torch.round(z).clamp(-128.0, 127.0) * gains[i] for i, z in enumerate(zs)]
            feat = upsample_pyramid(zq_hard, h, w).to(memory_format=torch.channels_last)
            out = net(feat, use_ste_clamp=False)
            mse_val = float(F.mse_loss(out, target).item())
            psnr_val = 10.0 * math.log10(1.0 / max(mse_val, 1e-10))

        save_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_sd = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        torch.save({"net": cpu_sd, "gains": gains.detach().cpu().contiguous()}, save_path)
        dt = time.perf_counter() - t0
        return {
            "path": str(save_path),
            "train_sec": round(dt, 2),
            "steps": steps,
            "train_psnr_db": round(psnr_val, 2),
            "learned_gains": [round(float(g), 4) for g in gains.detach().cpu().tolist()],
            "sources": [vid_a.name, vid_b.name],
        }
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 7. Parallel Worker Helpers & Visual Check Generator
# ---------------------------------------------------------------------------

def _still_worker(task: Tuple[str, np.ndarray, str, float, int, int, Optional[str], int, int]) -> Dict[str, Any]:
    sid, frame_bgr, out_path_str, lam, steps, ft_steps, init_path_str, seed, threads = task
    init_bundle = torch.load(init_path_str, map_location="cpu", weights_only=True) if init_path_str else None
    out_path = Path(out_path_str)
    enc = encode_still_c3(
        frame_bgr,
        out_path,
        lambda_rd=lam,
        steps=steps,
        ft_steps=ft_steps,
        init_bundle=init_bundle,
        seed=seed,
        threads=threads,
    )
    return {"sid": sid, "out_path": out_path_str, "enc": enc}


def _video_worker(task: Tuple[str, List[np.ndarray], str, float, int, int, Optional[str], int, int]) -> Dict[str, Any]:
    vid, frames_bgr, out_path_str, lam, steps, ft_steps, init_path_str, seed, threads = task
    init_bundle = torch.load(init_path_str, map_location="cpu", weights_only=True) if init_path_str else None
    out_path = Path(out_path_str)
    enc = encode_video_c3(
        frames_bgr,
        out_path,
        lambda_rd=lam,
        steps=steps,
        ft_steps=ft_steps,
        init_bundle=init_bundle,
        seed=seed,
        threads=threads,
    )
    return {"vid": vid, "out_path": out_path_str, "enc": enc}


def save_visual_check(
    orig_bgr: np.ndarray,
    rec_bgr: np.ndarray,
    out_png: Path,
    bpp: float,
    psnr_rgb: float,
    ssim: float,
    net_bytes: int,
    latent_bytes: int,
) -> None:
    """Save 3-panel visual comparison: Originale | LaMosca-C3 | Differenza x5."""
    h, w = orig_bgr.shape[:2]
    diff = np.abs(orig_bgr.astype(np.int16) - rec_bgr.astype(np.int16)) * 5
    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)

    # Upscale 2x with nearest-neighbor so pixels & artifacts are crystal clear on inspection
    scale = 2
    p1 = cv2.resize(orig_bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    p2 = cv2.resize(rec_bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    p3 = cv2.resize(diff_u8, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    bar_h = 34
    sep_w = 4
    total_w = p1.shape[1] * 3 + sep_w * 2
    canvas = np.full((bar_h + p1.shape[0], total_w, 3), 24, dtype=np.uint8)
    canvas[bar_h:, 0 : p1.shape[1]] = p1
    canvas[bar_h:, p1.shape[1] + sep_w : p1.shape[1] * 2 + sep_w] = p2
    canvas[bar_h:, p1.shape[1] * 2 + sep_w * 2 :] = p3

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, f"Originale ({w}x{h} RGB)", (10, 23), font, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"LaMosca-C3: {bpp:.3f} bpp | {psnr_rgb:.2f} dB | SSIM {ssim:.4f} (net {net_bytes}B + z {latent_bytes}B)",
        (p1.shape[1] + sep_w + 8, 23),
        font,
        0.48,
        (120, 255, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Differenza |Orig - C3| x5",
        (p1.shape[1] * 2 + sep_w * 2 + 10, 23),
        font,
        0.58,
        (120, 200, 255),
        1,
        cv2.LINE_AA,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


# ---------------------------------------------------------------------------
# 8. Main Experiment Runner (Pilot & Full Fair Benchmark + Ledger Recording)
# ---------------------------------------------------------------------------

def run_pilot() -> None:
    print("=== PILOT CHECK: LaMosca-C3 on still_photo ===", flush=True)
    assert eval_bdrate.ANCHORS_CACHE_PATH.exists(), "anchors_cache.json missing!"
    stills = eval_bdrate.get_still_benchmarks()
    fr = stills["still_photo"]["frames"][0]

    lambdas = [4e-3, 1.2e-3, 4e-4, 1.2e-4]
    with tempfile.TemporaryDirectory(prefix="c3_pilot_") as tmp:
        t_wall0 = time.perf_counter()
        tasks = [
            ("still_photo", fr, str(Path(tmp) / f"p_{i}.lmc3"), lam, 650, 40, None, 42 + i, 1)
            for i, lam in enumerate(lambdas)
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_still_worker, tasks))
        wall = time.perf_counter() - t_wall0

        pts = []
        for res in results:
            enc = res["enc"]
            dec = decode_lmc3_file(Path(res["out_path"]), decode_threads=4)
            q = eval_bdrate.eval_quality_bgr([fr], dec["frames_bgr"])
            pt = {
                "param": f"lam={enc['lambda_rd']:.1e}",
                "bytes": dec["total_bytes"],
                "net_bytes": enc["net_bytes"],
                "latent_bytes": enc["latent_bytes"],
                "bpp": dec["bpp"],
                "psnr_rgb": q["psnr_rgb"],
                "psnr_y": q["psnr_y"],
                "ssim": q["ssim"],
                "enc_fps": enc["enc_fps"],
                "dec_fps": dec["dec_fps"],
                "ent_ms": dec["ent_ms"],
                "syn_ms": dec["syn_ms"],
            }
            pts.append(pt)
            print(
                f"  lam={enc['lambda_rd']:.1e} | total={dec['total_bytes']:5d}B "
                f"(net={enc['net_bytes']:4d}B + z={enc['latent_bytes']:5d}B) | "
                f"bpp={dec['bpp']:.4f} | PSNR={q['psnr_rgb']:.2f}dB | SSIM={q['ssim']:.4f} | "
                f"enc={enc['enc_sec']:.1f}s | dec={dec['dec_fps']:.1f}fps (ent {dec['ent_ms']:.1f}ms, syn {dec['syn_ms']:.1f}ms)",
                flush=True,
            )

        anchors = eval_bdrate.build_or_load_anchors()["still"]["still_photo"]["anchors"]
        bd_psnr = {k: eval_bdrate.compute_bd_rate(v, pts, "psnr_rgb") for k, v in anchors.items()}
        bd_ssim = {k: eval_bdrate.compute_bd_rate(v, pts, "ssim") for k, v in anchors.items()}
        print(f"  Wall time (4 pts parallel): {wall:.1f}s", flush=True)
        print(f"  Pilot BD-Rate PSNR (%): {bd_psnr}", flush=True)
        print(f"  Pilot BD-Rate SSIM (%): {bd_ssim}", flush=True)


def run_full_experiment() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    assert eval_bdrate.ANCHORS_CACHE_PATH.exists(), "anchors_cache.json missing!"
    t_total0 = time.perf_counter()

    # Model sanity report
    probe = LaMoscaC3Net()
    n_params = probe.count_params()
    macs_px = probe.macs_per_pixel()
    print(f"=== ESPERIMENTO A: LaMosca-C3 ({n_params} params, {macs_px} MAC/pixel) ===", flush=True)

    # 1. Pre-train Hypothesis #A1 Meta-Warm-Start on external training videos ONLY
    meta_path = EXP_DIR / "meta_synth_init.pt"
    print("\n[1/4] Pre-training Meta-Warm-Start su video di training (sample_uhd_clip + sample_clip_a)...", flush=True)
    meta_info = train_meta_synth_init(meta_path, steps=240, threads=4)
    print(
        f"  meta_synth_init.pt salvato in {meta_info['train_sec']:.1f}s "
        f"(train PSNR={meta_info['train_psnr_db']:.2f} dB, fonti={meta_info['sources']})",
        flush=True,
    )

    stills = eval_bdrate.get_still_benchmarks()
    still_lambdas = [4e-3, 1.2e-3, 4e-4, 1.2e-4]
    still_steps = 660
    still_ft_steps = 40

    all_report: Dict[str, Any] = {
        "architecture": {
            "n_params": n_params,
            "macs_per_pixel": macs_px,
            "n_scales": N_SCALES,
            "mlp_hidden": MLP_HIDDEN,
            "res_hidden": RES_HIDDEN,
        },
        "meta_init": meta_info,
        "still": {},
        "hypothesis_a1_warm_start": {},
        "video": {},
    }

    # 2. Full STILL Benchmark (3 datasets x 4 lambdas = 12 encodes, 4-way parallel)
    print("\n[2/4] Benchmark STILL 4:4:4 (still_photo, still_phone, still_screen)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="c3_still_") as tmp:
        for sid in ("still_photo", "still_phone", "still_screen"):
            fr = stills[sid]["frames"][0]
            h, w = fr.shape[:2]
            t_ds0 = time.perf_counter()
            tasks = [
                (sid, fr, str(Path(tmp) / f"{sid}_{i}.lmc3"), lam, still_steps, still_ft_steps, None, 42 + i, 1)
                for i, lam in enumerate(still_lambdas)
            ]
            with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
                res_list = list(ex.map(_still_worker, tasks))

            pts: List[Dict[str, Any]] = []
            for i, res in enumerate(res_list):
                enc = res["enc"]
                dec = decode_lmc3_file(Path(res["out_path"]), decode_threads=4)
                q = eval_bdrate.eval_quality_bgr([fr], dec["frames_bgr"])
                pt = {
                    "param": f"lam={enc['lambda_rd']:.1e}",
                    "bytes": dec["total_bytes"],
                    "net_bytes": enc["net_bytes"],
                    "latent_bytes": enc["latent_bytes"],
                    "bpp": dec["bpp"],
                    "psnr_rgb": q["psnr_rgb"],
                    "psnr_y": q["psnr_y"],
                    "ssim": q["ssim"],
                    "enc_sec": enc["enc_sec"],
                    "enc_fps": enc["enc_fps"],
                    "dec_fps": dec["dec_fps"],
                    "ent_ms": dec["ent_ms"],
                    "syn_ms": dec["syn_ms"],
                    "syn_fps": dec["syn_fps"],
                }
                pts.append(pt)

                # Save visual check on still_photo at mid-high quality point (lam=4e-4, index 2)
                if sid == "still_photo" and i == 2:
                    save_visual_check(
                        fr,
                        dec["frames_bgr"][0],
                        EXP_DIR / "c3_visual_check.png",
                        bpp=dec["bpp"],
                        psnr_rgb=q["psnr_rgb"],
                        ssim=q["ssim"],
                        net_bytes=enc["net_bytes"],
                        latent_bytes=enc["latent_bytes"],
                    )

            # Determine honest verdict vs JPEG 4:4:4 and HEVC 4:4:4
            anchors = eval_bdrate.build_or_load_anchors()["still"][sid]["anchors"]
            bd_j = eval_bdrate.compute_bd_rate(anchors["jpeg_444"], pts, "psnr_rgb")
            bd_h = eval_bdrate.compute_bd_rate(anchors["hevc_444"], pts, "psnr_rgb")
            if bd_h is not None and bd_h < 0:
                verdict = "BEATS_HEVC_444"
            elif bd_j is not None and bd_j < 0:
                verdict = "BEATS_JPEG_444"
            else:
                verdict = "BELOW_JPEG_444"

            rec = eval_bdrate.record_experiment(
                exp_id="E11_C3_still",
                name="LaMosca-C3 (1.27k params + rANS)",
                track="ExpA-C3",
                domain="still",
                dataset_id=sid,
                color_space="RGB_444",
                rd_points=pts,
                notes=(
                    f"Micro-synth {n_params} params ({macs_px} MAC/px), {still_steps}+{still_ft_steps} steps, "
                    f"5-scale pyramid + rANS O0/O1/LZMA2, real .lmc3 disk decode."
                ),
                verdict=verdict,
            )
            all_report["still"][sid] = {
                "wall_sec": round(time.perf_counter() - t_ds0, 1),
                "points": pts,
                "bd_rate_psnr_pct": rec["bd_rate_psnr_pct"],
                "bd_rate_ssim_pct": rec["bd_rate_ssim_pct"],
                "verdict": verdict,
            }
            print(f"  [{sid}] ({w}x{h}) wall={all_report['still'][sid]['wall_sec']}s | verdict={verdict}", flush=True)
            for p in pts:
                print(
                    f"    {p['param']:11s} | {p['bytes']:5d}B (net {p['net_bytes']:4d}B + z {p['latent_bytes']:5d}B) "
                    f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                    f"| enc={p['enc_sec']:.1f}s | dec={p['dec_fps']:.1f}fps (syn {p['syn_fps']:.1f}fps)",
                    flush=True,
                )
            print(f"    BD-Rate PSNR (%): {rec['bd_rate_psnr_pct']}", flush=True)
            print(f"    BD-Rate SSIM (%): {rec['bd_rate_ssim_pct']}", flush=True)

        # 3. Hypothesis #A1: Meta-Warm-Start (200 steps) vs Random Init (700 steps) on still_photo
        print("\n[3/4] Ipotesi #A1: Meta-Warm-Start (200 step) vs Random Init (700 step) su still_photo...", flush=True)
        fr_photo = stills["still_photo"]["frames"][0]
        ws_tasks = [
            (
                "still_photo",
                fr_photo,
                str(Path(tmp) / f"ws_{i}.lmc3"),
                lam,
                200,
                30,
                str(meta_path),
                42 + i,
                1,
            )
            for i, lam in enumerate(still_lambdas)
        ]
        # Also run Random Init at 200 steps as an apples-to-apples control!
        ri200_tasks = [
            (
                "still_photo",
                fr_photo,
                str(Path(tmp) / f"ri200_{i}.lmc3"),
                lam,
                200,
                30,
                None,
                42 + i,
                1,
            )
            for i, lam in enumerate(still_lambdas)
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            ws_res = list(ex.map(_still_worker, ws_tasks))
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            ri200_res = list(ex.map(_still_worker, ri200_tasks))

        def _eval_pts(res_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out_pts = []
            for res in res_list:
                enc = res["enc"]
                dec = decode_lmc3_file(Path(res["out_path"]), decode_threads=4)
                q = eval_bdrate.eval_quality_bgr([fr_photo], dec["frames_bgr"])
                out_pts.append({
                    "param": f"lam={enc['lambda_rd']:.1e}",
                    "bytes": dec["total_bytes"],
                    "net_bytes": enc["net_bytes"],
                    "latent_bytes": enc["latent_bytes"],
                    "bpp": dec["bpp"],
                    "psnr_rgb": q["psnr_rgb"],
                    "ssim": q["ssim"],
                    "enc_sec": enc["enc_sec"],
                })
            return out_pts

        ws_pts = _eval_pts(ws_res)
        ri200_pts = _eval_pts(ri200_res)
        ri700_pts = all_report["still"]["still_photo"]["points"]

        bd_ws_vs_ri700 = eval_bdrate.compute_bd_rate(ri700_pts, ws_pts, "psnr_rgb")
        bd_ws_vs_ri200 = eval_bdrate.compute_bd_rate(ri200_pts, ws_pts, "psnr_rgb")
        bd_ri200_vs_ri700 = eval_bdrate.compute_bd_rate(ri700_pts, ri200_pts, "psnr_rgb")
        mean_enc_700 = float(np.mean([p["enc_sec"] for p in ri700_pts]))
        mean_enc_ws = float(np.mean([p["enc_sec"] for p in ws_pts]))

        all_report["hypothesis_a1_warm_start"] = {
            "random_init_700": ri700_pts,
            "random_init_200": ri200_pts,
            "meta_warm_start_200": ws_pts,
            "bd_rate_ws200_vs_ri700_pct": bd_ws_vs_ri700,
            "bd_rate_ws200_vs_ri200_pct": bd_ws_vs_ri200,
            "bd_rate_ri200_vs_ri700_pct": bd_ri200_vs_ri700,
            "speedup_vs_ri700": round(mean_enc_700 / max(mean_enc_ws, 1e-6), 2),
        }
        print(
            f"  Speedup (WS-200 vs RI-700): {all_report['hypothesis_a1_warm_start']['speedup_vs_ri700']:.2f}x "
            f"({mean_enc_ws:.1f}s vs {mean_enc_700:.1f}s)",
            flush=True,
        )
        print(
            f"  BD-Rate WS-200 vs RI-700: {bd_ws_vs_ri700}% | "
            f"WS-200 vs RI-200: {bd_ws_vs_ri200}% | RI-200 vs RI-700: {bd_ri200_vs_ri700}%",
            flush=True,
        )
        for p7, pr2, pw in zip(ri700_pts, ri200_pts, ws_pts):
            print(
                f"    {p7['param']:11s} | RI-700: {p7['bpp']:.3f}bpp {p7['psnr_rgb']:.2f}dB ({p7['enc_sec']:.1f}s) | "
                f"RI-200: {pr2['bpp']:.3f}bpp {pr2['psnr_rgb']:.2f}dB ({pr2['enc_sec']:.1f}s) | "
                f"WS-200: {pw['bpp']:.3f}bpp {pw['psnr_rgb']:.2f}dB ({pw['enc_sec']:.1f}s)",
                flush=True,
            )

    # 4. Mini-Test Video 12 Frames (vid_phone_mini & vid_future_mini, 3 lambdas each)
    print("\n[4/4] Mini-Test Video 12 Frame (vid_phone_mini & vid_future_mini)...", flush=True)
    vids = eval_bdrate.get_video_benchmarks()
    # Tune lambdas to overlap 27-38 dB video anchor curves cleanly (~0.06-0.45 bpp)
    vid_lambdas = [3.5e-3, 1.0e-3, 2.5e-4]
    vid_steps = 120
    vid_ft_steps = 20

    with tempfile.TemporaryDirectory(prefix="c3_vid_") as tmp:
        for vid in ("vid_phone_mini", "vid_future_mini"):
            frs = vids[vid]["frames"]
            h, w = frs[0].shape[:2]
            t_ds0 = time.perf_counter()
            # Run 3 lambdas in parallel (max_workers=3, threads=1 each)
            vtasks = [
                (vid, frs, str(Path(tmp) / f"{vid}_{i}.lmc3"), lam, vid_steps, vid_ft_steps, str(meta_path), 100 + i, 1)
                for i, lam in enumerate(vid_lambdas)
            ]
            with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
                vres_list = list(ex.map(_video_worker, vtasks))

            vpts: List[Dict[str, Any]] = []
            for res in vres_list:
                enc = res["enc"]
                dec = decode_lmc3_file(Path(res["out_path"]), decode_threads=4)
                q = eval_bdrate.eval_quality_bgr(frs, dec["frames_bgr"])
                vpts.append({
                    "param": f"lam={enc['lambda_rd']:.1e}",
                    "bytes": dec["total_bytes"],
                    "net_bytes": enc["net_bytes"],
                    "latent_bytes": enc["latent_bytes"],
                    "keyframe_latent_bytes": enc["keyframe_latent_bytes"],
                    "delta_latent_bytes": enc["delta_latent_bytes"],
                    "bpp": dec["bpp"],
                    "psnr_rgb": q["psnr_rgb"],
                    "psnr_y": q["psnr_y"],
                    "ssim": q["ssim"],
                    "enc_sec": enc["enc_sec"],
                    "enc_fps": enc["enc_fps"],
                    "dec_fps": dec["dec_fps"],
                    "ent_ms": dec["ent_ms"],
                    "syn_ms": dec["syn_ms"],
                    "syn_fps": dec["syn_fps"],
                })

            v_anchors = eval_bdrate.build_or_load_anchors()["video"][vid]["anchors"]
            bd_x264 = eval_bdrate.compute_bd_rate(v_anchors["x264_420"], vpts, "psnr_rgb")
            verdict = "BEATS_X264" if (bd_x264 is not None and bd_x264 < 0) else "DELTA_Z_BASELINE"

            rec = eval_bdrate.record_experiment(
                exp_id="E12_C3_video",
                name="LaMosca-C3 Video (1 Synth + Delta-z)",
                track="ExpA-C3",
                domain="video",
                dataset_id=vid,
                color_space="RGB_444",
                rd_points=vpts,
                notes=(
                    f"1 shared micro-synth ({n_params} params) for 12 frames + quantized delta-z(t), "
                    f"{vid_steps}+{vid_ft_steps} steps, real .lmc3 disk decode."
                ),
                verdict=verdict,
            )
            all_report["video"][vid] = {
                "wall_sec": round(time.perf_counter() - t_ds0, 1),
                "points": vpts,
                "bd_rate_psnr_pct": rec["bd_rate_psnr_pct"],
                "bd_rate_ssim_pct": rec["bd_rate_ssim_pct"],
                "verdict": verdict,
            }
            print(f"  [{vid}] ({w}x{h}, {len(frs)}f) wall={all_report['video'][vid]['wall_sec']}s", flush=True)
            for p in vpts:
                print(
                    f"    {p['param']:11s} | {p['bytes']:6d}B (net {p['net_bytes']:4d}B + I {p['keyframe_latent_bytes']:5d}B + dZ {p['delta_latent_bytes']:5d}B) "
                    f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                    f"| enc={p['enc_sec']:.1f}s ({p['enc_fps']:.2f}fps) | dec={p['dec_fps']:.1f}fps (syn {p['syn_fps']:.1f}fps)",
                    flush=True,
                )
            print(f"    BD-Rate PSNR (%): {rec['bd_rate_psnr_pct']}", flush=True)
            print(f"    BD-Rate SSIM (%): {rec['bd_rate_ssim_pct']}", flush=True)

    all_report["total_wall_sec"] = round(time.perf_counter() - t_total0, 1)
    report_path = EXP_DIR / "c3_report.json"
    report_path.write_text(json.dumps(all_report, indent=2), encoding="utf-8")
    print(f"\nCompletato in {all_report['total_wall_sec']}s! Report: {report_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LaMosca-C3 (Experiment A)")
    parser.add_argument("--pilot", action="store_true", help="Run fast pilot on still_photo only")
    args = parser.parse_args()
    if args.pilot:
        run_pilot()
    else:
        run_full_experiment()
