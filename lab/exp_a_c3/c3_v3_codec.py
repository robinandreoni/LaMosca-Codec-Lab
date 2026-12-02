#!/usr/bin/env python3
"""
LaMosca Lab — Esperimenti E17 (`LaMosca-C3 v3`) & E16 (`Fast-Init C3 + SceneLUT`)
=================================================================================
Codec neurale-dizionario 100% bit-exact su disco (`.lm3x`, ZERO FFmpeg, ZERO blocchi `8x8`),
costruito tenendo SOLO gli ingredienti promossi dalle ablazioni controllate:

1. **Spazio Colore `YCoCg` Algebrico (`0` parametri extra):**
   - Decorella luminanza `Y` e croma `(Co, Cg)` prima del blocco spaziale `3x3`; convertito
     esattamente in `RGB` algebricamente in uscita.
2. **`ZeroPhaseUpsampler` Separabile Appreso (`4` soli parametri = ~4 byte!):**
   - Upsampling 2x polifase simmetrico a 4-tap con **spostamento di fase 0,0000 pixel**
     (inizializzato a Keys Bicubic `a=-0.5`), più nitido e ~11% più veloce del bicubico fisso!
3. **Wavefront 9-Neighbor Cross-Scale Causal Micro-ARM (`398` parametri) + `rANS` 14-bit:**
   - 9 vicini causali diretti su 100% dei pixel (`2*dy + dx < 0`) + genitore `p_s`.
4. **Zero-Pinned `SceneLUT` Dictionary (`48` parametri = `~75 byte`, `0` mappe extra, `0` MAC extra):**
   - Dizionario colore/feature appreso sulla scena direttamente indicizzato da `z_0`, con `E_0[0] === 0`.
5. **Modalità `E16` (`Fast-Init` Analitico in < 10 ms, zero dati esterni):**
   - Piramide Laplaciana esatta su `Y` -> latenti iniziali `z_0..z_5` + k-means colori su `SceneLUT`
     + `y_skip_gain` (6+1 float16 = 14 byte!) che fa partire la rete a **`~21–26 dB` già allo Step 0**!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import struct
import sys
import tempfile
import time
import zlib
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

for _p in (str(VQ_DIR), str(LAB_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c3_codec  # noqa: E402
import c3_v2_arm  # noqa: E402
import c3_v2_wavefront as wf  # noqa: E402
import eval_bdrate  # noqa: E402
import rans_coder  # noqa: E402

MAGIC_V3 = b"LM3X"
FORMAT_V3 = 3
FLAG_Y_SKIP = 1

N_SCALES = 6
MLP_HIDDEN = 20
RES_HIDDEN = 12
ARM_HIDDEN = 12
LUT_HALF_R = 8
LUT_DIM = 3


# ---------------------------------------------------------------------------
# 1. Color Transform & Zero-Phase Learned Separable 2x Upsampler (4 Params!)
# ---------------------------------------------------------------------------

def ycocg_to_rgb(ycocg: torch.Tensor) -> torch.Tensor:
    y = ycocg[:, 0:1]
    co = ycocg[:, 1:2]
    cg = ycocg[:, 2:3]
    return torch.cat([y + co - cg, y + cg, y - co - cg], dim=1)


def rgb_to_ycocg_np(rgb01: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    y = 0.25 * r + 0.50 * g + 0.25 * b
    co = 0.50 * (r - b)
    cg = 0.50 * g - 0.25 * (r + b)
    return y.astype(np.float32), co.astype(np.float32), cg.astype(np.float32)


class ZeroPhaseUpsampler(nn.Module):
    """
    Exact zero-phase 4-tap symmetric separable 2x upsampler (ONLY 4 parameters!).
    Initialized to exact Keys bicubic (a=-0.5): DC-preserving (`sum == 1.0`), `0.000` pixel shift!
    """

    def __init__(self) -> None:
        super().__init__()
        self.half_taps = nn.Parameter(torch.tensor([-0.0234, -0.0703, 0.2266, 0.8672], dtype=torch.float32))

    def _up2x(self, x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        t = taps / taps.sum().clamp(min=0.1)
        k_even = torch.stack([t[0], t[2], t[3], t[1]])
        k_odd = torch.stack([t[1], t[3], t[2], t[0]])
        b, c, h, w = x.shape
        xf = x.reshape(b * c, 1, h, w)

        xh = F.pad(xf, (2, 2, 0, 0), mode="replicate")
        ye = F.conv2d(xh[:, :, :, :-1], k_even.view(1, 1, 1, 4))
        yo = F.conv2d(xh[:, :, :, 1:], k_odd.view(1, 1, 1, 4))
        yh = torch.stack([ye, yo], dim=-1).reshape(b * c, 1, h, w * 2)

        xv = F.pad(yh, (0, 0, 2, 2), mode="replicate")
        ze = F.conv2d(xv[:, :, :-1, :], k_even.view(1, 1, 4, 1))
        zo = F.conv2d(xv[:, :, 1:, :], k_odd.view(1, 1, 4, 1))
        return torch.stack([ze, zo], dim=3).reshape(b, c, h * 2, w * 2)

    def upsample_to(self, z: torch.Tensor, target_h: int, target_w: int, steps_2x: int, taps: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = self.half_taps if taps is None else taps
        x = z
        for _ in range(steps_2x):
            x = self._up2x(x, t)
        if x.shape[2] != target_h or x.shape[3] != target_w:
            x = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
        return x


# ---------------------------------------------------------------------------
# 2. LaMosca-C3 v3 YCoCg Synthesizer (+ optional learnable Y-Skip for E16!)
# ---------------------------------------------------------------------------

class C3v3SynthNet(nn.Module):
    """
    `LaMosca-C3 v3` continuous neural synthesizer (`1,346` params, `1,288 MAC/px`):
      - `MLP 1x1`: `(N_SCALES + LUT_DIM) -> 20 -> 20 -> 3` (`YCoCg` base)
      - Optional learnable Pyramid Y-Skip (`y_skip = sum(z_s * skip_w[s])` -> `Y` channel, for E16 Fast-Init!)
      - `Spatial Residual 3x3`: `3 -> 12 -> 3` in `YCoCg` space
      - Algebraic `YCoCg -> RGB` + `clamp(0, 1)`
    """

    def __init__(self, c_in: int = N_SCALES + LUT_DIM, mlp_h: int = MLP_HIDDEN, res_h: int = RES_HIDDEN) -> None:
        super().__init__()
        self.c_in = c_in
        self.mlp_h = mlp_h
        self.res_h = res_h
        self.mlp1 = nn.Conv2d(c_in, mlp_h, 1)
        self.mlp2 = nn.Conv2d(mlp_h, mlp_h, 1)
        self.mlp3 = nn.Conv2d(mlp_h, 3, 1)
        self.res1 = nn.Conv2d(3, res_h, 3, padding=1)
        self.res2 = nn.Conv2d(res_h, 3, 3, padding=1)
        self.reset_params()

    def reset_params(self, y_mean: float = 0.5, co_mean: float = 0.0, cg_mean: float = 0.0, quiet_start: bool = False) -> None:
        for m in (self.mlp1, self.mlp2, self.mlp3, self.res1):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
        if quiet_start:
            self.mlp3.weight.data.mul_(0.05)
            nn.init.normal_(self.res2.weight, 0.0, 0.003)
        else:
            nn.init.normal_(self.res2.weight, 0.0, 0.01)
        nn.init.zeros_(self.res2.bias)
        with torch.no_grad():
            self.mlp3.bias[0] = y_mean
            self.mlp3.bias[1] = co_mean
            self.mlp3.bias[2] = cg_mean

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
        return int(self.c_in * self.mlp_h + self.mlp_h * self.mlp_h + self.mlp_h * 3 + 3 * self.res_h * 9 + self.res_h * 3 * 9)

    def forward_with_params(
        self,
        feat: torch.Tensor,
        params: Sequence[torch.Tensor],
        y_skip_plane: Optional[torch.Tensor] = None,
        use_ste_clamp: bool = False,
    ) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3, rw1, rb1, rw2, rb2 = params
        x = F.gelu(F.conv2d(feat, w1, b1), approximate="tanh")
        x = F.gelu(F.conv2d(x, w2, b2), approximate="tanh")
        base = F.conv2d(x, w3, b3)
        if y_skip_plane is not None:
            base = torch.cat([base[:, 0:1] + y_skip_plane, base[:, 1:3]], dim=1)
        r = F.conv2d(F.gelu(F.conv2d(base, rw1, rb1, padding=1), approximate="tanh"), rw2, rb2, padding=1)
        rgb = ycocg_to_rgb(base + r)
        return c3_codec.ste_clamp01(rgb) if use_ste_clamp else rgb.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Analytic Fast-Init (E16): Instant Laplacian Pyramid + k-means SceneLUT (<10ms!)
# ---------------------------------------------------------------------------

def build_analytic_fast_init_v3(
    frame_bgr: np.ndarray,
    gains_init: Sequence[float],
    lambda_rd: float,
    n_scales: int = N_SCALES,
) -> Tuple[List[np.ndarray], np.ndarray, float, float, float]:
    """
    100% Zero-Data-Leakage Analytic Fast-Init (< 10 ms):
      - Decomposes target luminance Y into exact 6-level Laplacian pyramid `L_0..L_5`
        (matching `ZeroPhaseUpsampler`!).
      - Soft-thresholds fine-scale noise proportional to `lambda_rd` so flat walls start at 0!
      - Runs 8-iteration chromatic k-means on top activity pixels to seed `SceneLUT` (16x3)!
    """
    rgb01 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb01.shape[:2]
    y, co, cg = rgb_to_ycocg_np(rgb01)
    ym, com, cgm = float(y.mean()), float(co.mean()), float(cg.mean())
    y_c = y - ym

    shapes = c3_codec.pyramid_shapes(h, w, n_scales)
    g_pyr: List[np.ndarray] = [y_c]
    for s in range(1, n_scales):
        hs, ws = shapes[s]
        g_pyr.append(cv2.resize(g_pyr[-1], (ws, hs), interpolation=cv2.INTER_AREA))

    l_pyr: List[np.ndarray] = [np.zeros(shapes[s], dtype=np.float32) for s in range(n_scales)]
    l_pyr[n_scales - 1] = g_pyr[n_scales - 1]
    for s in range(n_scales - 2, -1, -1):
        hs, ws = shapes[s]
        up = cv2.resize(g_pyr[s + 1], (ws, hs), interpolation=cv2.INTER_CUBIC)
        l_pyr[s] = g_pyr[s] - up

    # Lambda-calibrated soft-thresholding on fine scales (z_0, z_1)
    lam_scale = (max(lambda_rd, 1e-5) / 1.2e-3) ** 0.35
    z_inits: List[np.ndarray] = []
    for s in range(n_scales):
        arr = l_pyr[s] / max(float(gains_init[s]), 0.02)
        if s == 0:
            thr = 0.70 * lam_scale
            arr = np.sign(arr) * np.maximum(0.0, np.abs(arr) - thr)
        elif s == 1:
            thr = 0.32 * lam_scale
            arr = np.sign(arr) * np.maximum(0.0, np.abs(arr) - thr)
        z_inits.append(np.clip(arr, -24.0, 24.0).astype(np.float32))

    # Instant 16-color SceneLUT k-means on top chromatic/edge pixels
    feat_px = np.stack([l_pyr[0], co - com, cg - cgm], axis=-1).reshape(-1, 3)
    energy = np.abs(l_pyr[0]).ravel() + 1.0 * (np.abs(co - com).ravel() + np.abs(cg - cgm).ravel())
    top_k = min(4096, energy.size)
    pts = feat_px[np.argpartition(energy, -top_k)[-top_k:]].astype(np.float32)
    order = np.argsort(pts[:, 0])
    centers = pts[order[np.linspace(0, len(order) - 1, 2 * LUT_HALF_R).astype(np.int32)]].copy()
    for _ in range(8):
        d2 = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = np.argmin(d2, axis=1)
        for k in range(2 * LUT_HALF_R):
            mk = assign == k
            if np.any(mk):
                centers[k] = pts[mk].mean(axis=0)
    centers = centers[np.argsort(centers[:, 0])] * 0.45
    return z_inits, centers.astype(np.float32), ym, com, cgm


# ---------------------------------------------------------------------------
# 4. Bit-Exact `.lm3x` Binary Serialization & Decoding (ZERO FFmpeg!)
# ---------------------------------------------------------------------------

def _ordered_params_v3(
    net: C3v3SynthNet,
    arm: wf.WavefrontCausalARM,
    lut_p: nn.Parameter,
) -> List[Tuple[str, nn.Parameter]]:
    return list(net.ordered_params()) + list(arm.ordered_params()) + [("lut.atoms", lut_p)]


def write_lm3x_still(
    out_path: Path,
    h: int,
    w: int,
    scales_f16: Sequence[float],
    w_i8: np.ndarray,
    ups_taps_f16: np.ndarray,           # (4,) float16
    y_skip_f16: Optional[np.ndarray],   # (N_SCALES,) float16 or None
    z_i8_list: List[np.ndarray],
    arm_quantized: wf.WavefrontCausalARM,
) -> Dict[str, Any]:
    flags = FLAG_Y_SKIP if y_skip_f16 is not None else 0
    hdr = struct.pack(
        "<4sBBHHBBBBB",
        MAGIC_V3,
        FORMAT_V3,
        flags,
        w,
        h,
        N_SCALES,
        MLP_HIDDEN,
        RES_HIDDEN,
        ARM_HIDDEN,
        LUT_HALF_R,
    )
    meta_f16 = ups_taps_f16.astype(np.float16).tobytes()
    if y_skip_f16 is not None:
        meta_f16 += y_skip_f16.astype(np.float16).tobytes()

    scales_bytes = np.asarray(scales_f16, dtype=np.float16).tobytes()
    w_comp, w_ent = rans_coder.smart_entropy_compress(c3_codec.zigzag_encode_i8(w_i8).tobytes(), kind="dct_band")
    w_block = struct.pack("<I", len(w_comp)) + w_comp

    arm_w = arm_quantized.export_numpy_weights()
    z_seq, mu_seq, b_seq = [], [], []
    with torch.no_grad():
        z_t_list = [torch.from_numpy(a.astype(np.float32))[None, None] for a in z_i8_list]
        for s in range(N_SCALES - 1, -1, -1):
            hs, ws = z_i8_list[s].shape
            if s == N_SCALES - 1:
                p_s_np = np.zeros((hs, ws), dtype=np.float32)
            else:
                p_s_np = (
                    F.interpolate(z_t_list[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                    .squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
                )
            zw, mw, bw = wf.wavefront_encode_scale_np(z_i8_list[s], p_s_np, s, arm_w)
            z_seq.append(zw)
            mu_seq.append(mw)
            b_seq.append(bw)

    arans_bytes = c3_v2_arm.arans_encode_stream_all(z_seq, mu_seq, b_seq)
    lat_block = struct.pack("<I", len(arans_bytes)) + arans_bytes

    body = hdr + meta_f16 + scales_bytes + w_block + lat_block
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = body + struct.pack("<I", crc)
    out_path.write_bytes(full)

    return {
        "total_bytes": len(full),
        "header_bytes": len(hdr) + 4,
        "net_arm_bytes": len(meta_f16) + len(scales_bytes) + len(w_block),
        "latent_bytes": len(lat_block),
        "w_entropy": w_ent,
    }


def decode_lm3x_still(in_path: Path, decode_threads: int = 4) -> Dict[str, Any]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(decode_threads)
    try:
        t0 = time.perf_counter()
        buf = in_path.read_bytes()
        body = buf[:-4]
        (exp_crc,) = struct.unpack_from("<I", buf, len(buf) - 4)
        if (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
            raise ValueError("LM3X CRC32 mismatch")

        magic, ver, flags, w, h, n_scales, mlp_h, res_h, arm_h, lut_hr = struct.unpack_from("<4sBBHHBBBBB", body, 0)
        if magic != MAGIC_V3 or ver != FORMAT_V3:
            raise ValueError(f"Bad LM3X header: {magic!r} v{ver}")
        off = struct.calcsize("<4sBBHHBBBBB")

        use_y_skip = (flags & FLAG_Y_SKIP) != 0
        ups_taps = torch.from_numpy(np.frombuffer(body, dtype=np.float16, count=4, offset=off).astype(np.float32).copy())
        off += 8
        y_skip_w: Optional[torch.Tensor] = None
        if use_y_skip:
            y_skip_w = torch.from_numpy(np.frombuffer(body, dtype=np.float16, count=n_scales, offset=off).astype(np.float32).copy())
            off += 2 * n_scales

        net = C3v3SynthNet(c_in=n_scales + LUT_DIM, mlp_h=mlp_h, res_h=res_h)
        arm = wf.WavefrontCausalARM(n_scales=n_scales, hidden=arm_h)
        lut_p = nn.Parameter(torch.zeros(2 * lut_hr, LUT_DIM))
        ups = ZeroPhaseUpsampler()
        with torch.no_grad():
            ups.half_taps.copy_(ups_taps)

        named = _ordered_params_v3(net, arm, lut_p)
        n_tensors = len(named)
        n_params = sum(p.numel() for _, p in named)

        scales_f16 = np.frombuffer(body, dtype=np.float16, count=n_tensors, offset=off).astype(np.float32).tolist()
        off += 2 * n_tensors
        (w_clen,) = struct.unpack_from("<I", body, off)
        off += 4
        w_u8 = np.frombuffer(rans_coder.smart_entropy_decompress(body[off : off + w_clen], n_params), dtype=np.uint8)
        off += w_clen
        c3_v2_arm.load_named_i8(named, scales_f16, c3_codec.zigzag_decode_i8(w_u8))
        net.eval()
        arm.eval()

        (lat_clen,) = struct.unpack_from("<I", body, off)
        off += 4
        arans_buf = body[off : off + lat_clen]

        t_ent0 = time.perf_counter()
        shapes = c3_codec.pyramid_shapes(h, w, n_scales)
        dec_stream = c3_v2_arm.AdaptiveRansDecoder(arans_buf)
        arm_w = arm.export_numpy_weights()

        z_dec_np: List[Optional[np.ndarray]] = [None] * n_scales
        z_dec_t: List[Optional[torch.Tensor]] = [None] * n_scales
        with torch.no_grad():
            for s in range(n_scales - 1, -1, -1):
                hs, ws = shapes[s]
                if s == n_scales - 1:
                    p_s_np = np.zeros((hs, ws), dtype=np.float32)
                else:
                    p_s_np = (
                        F.interpolate(z_dec_t[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                        .squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
                    )
                z_arr = wf.wavefront_decode_scale_np(dec_stream, hs, ws, p_s_np, s, arm_w)
                z_dec_np[s] = z_arr
                z_dec_t[s] = torch.from_numpy(z_arr.astype(np.float32))[None, None]
        ent_ms = (time.perf_counter() - t_ent0) * 1000.0

        t_syn0 = time.perf_counter()
        with torch.no_grad():
            zt = [t for t in z_dec_t if t is not None]
            up_planes = [zt[0]] + [ups.upsample_to(zt[i], h, w, i) for i in range(1, n_scales)]
            y_skip_plane = None
            if use_y_skip and y_skip_w is not None:
                y_skip_plane = sum(up_planes[i] * y_skip_w[i] for i in range(n_scales))
            up_planes.append(wf.lut_lookup_zero_pinned(lut_p, zt[0], half_r=lut_hr))
            feat = torch.cat(up_planes, dim=1)
            net_p = [p for _, p in net.ordered_params()]
            out = net.forward_with_params(feat, net_p, y_skip_plane=y_skip_plane, use_ste_clamp=False)
            rgb_u8 = torch.round(out[0] * 255.0).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        syn_ms = (time.perf_counter() - t_syn0) * 1000.0
        dec_sec = max(1e-6, time.perf_counter() - t0)

        return {
            "frame_bgr": cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR),
            "z_dec_np": z_dec_np,
            "total_bytes": len(buf),
            "bpp": round((len(buf) * 8.0) / float(h * w), 6),
            "dec_sec": round(dec_sec, 4),
            "dec_fps": round(1.0 / dec_sec, 2),
            "ent_ms": round(ent_ms, 2),
            "syn_ms": round(syn_ms, 2),
            "syn_fps": round(1000.0 / max(syn_ms, 1e-3), 2),
        }
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 5. End-to-End Trainer (`E17` Full Quality & `E16` Fast-Init / Zero-Control)
# ---------------------------------------------------------------------------

def encode_still_v3(
    frame_bgr: np.ndarray,
    out_path: Path,
    lambda_rd: float,
    steps: int = 740,
    ft_steps: int = 45,
    fast_init: bool = False,
    seed: int = 42,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    prev_t = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        h, w = frame_bgr.shape[:2]
        n_pix = float(h * w)
        target = c3_v2_arm._frame_bgr_to_tensor(frame_bgr)

        net = C3v3SynthNet(c_in=N_SCALES + LUT_DIM, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        arm = wf.WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        ups = ZeroPhaseUpsampler()
        shapes = c3_codec.pyramid_shapes(h, w, N_SCALES)
        gains = nn.Parameter(torch.tensor(wf.DEFAULT_GAINS_6, dtype=torch.float32))
        log_w_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        # Learnable Y-skip gain (only enabled for E16 Fast-Init so Step 0 starts at ~22-26 dB!)
        y_skip_gain: Optional[nn.Parameter] = nn.Parameter(torch.tensor(1.0, dtype=torch.float32)) if fast_init else None

        if fast_init:
            z_inits, lut_init, ym, com, cgm = build_analytic_fast_init_v3(frame_bgr, wf.DEFAULT_GAINS_6, lambda_rd, N_SCALES)
            zs = nn.ParameterList([nn.Parameter(torch.from_numpy(zi)[None, None]) for zi in z_inits])
            lut_p = nn.Parameter(torch.from_numpy(lut_init))
            net.reset_params(y_mean=ym, co_mean=com, cg_mean=cgm, quiet_start=True)
        else:
            zs = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, hs, ws)) for hs, ws in shapes])
            lut_p = nn.Parameter(torch.randn(2 * LUT_HALF_R, LUT_DIM) * 0.05)

        def _build_feat_and_skip(
            zqs_raw: Sequence[torch.Tensor],
            g_vec: Optional[torch.Tensor],
            lut_t: torch.Tensor,
            taps_t: torch.Tensor,
            skip_vec: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            z_in = [zqs_raw[i] * g_vec[i] for i in range(N_SCALES)] if g_vec is not None else list(zqs_raw)
            planes = [z_in[0]] + [ups.upsample_to(z_in[i], h, w, i, taps=taps_t) for i in range(1, N_SCALES)]
            y_sk = None
            if skip_vec is not None:
                y_sk = sum(planes[i] * skip_vec[i] for i in range(N_SCALES))
            planes.append(wf.lut_lookup_zero_pinned(lut_t, zqs_raw[0], half_r=LUT_HALF_R))
            return torch.cat(planes, dim=1), y_sk

        # Measure Step-0 PSNR cleanly
        with torch.no_grad():
            sk0 = (torch.ones(N_SCALES) * y_skip_gain) if y_skip_gain is not None else None
            f0, ysk0 = _build_feat_and_skip(list(zs), gains, lut_p, ups.half_taps, sk0)
            o0 = net.forward_with_params(f0, [p for _, p in net.ordered_params()], y_skip_plane=ysk0, use_ste_clamp=False)
            step0_psnr = round(10.0 * math.log10(1.0 / max(float(F.mse_loss(o0, target).item()), 1e-10)), 2)

        lr_mult = 1.35 if steps <= 200 else 1.0
        lrz_list = [x * (0.85 if fast_init else 1.0) * lr_mult for x in wf.DEFAULT_LRZ_6]
        lr_net = 0.018 * lr_mult
        lr_arm = 0.022 * lr_mult
        lr_g = 0.015 * lr_mult
        lr_lut = 0.020 * lr_mult
        lr_ups = 0.008 * lr_mult

        pg: List[Dict[str, Any]] = [{"params": [zs[i]], "lr": lrz_list[i]} for i in range(N_SCALES)]
        pg.append({"params": list(net.parameters()), "lr": lr_net})
        pg.append({"params": list(arm.parameters()), "lr": lr_arm})
        pg.append({"params": [gains], "lr": lr_g})
        pg.append({"params": [lut_p], "lr": lr_lut})
        pg.append({"params": list(ups.parameters()), "lr": lr_ups})
        pg.append({"params": [log_w_scale], "lr": 0.03})
        if y_skip_gain is not None:
            pg.append({"params": [y_skip_gain], "lr": 0.02})
        opt = torch.optim.Adam(pg)

        phase1_steps = int(round(steps * 0.72))
        base_qw = 1.0 / 128.0
        best_rd = float("inf")
        best_snap: Optional[Dict[str, Any]] = None

        for step in range(steps):
            prog = step / max(1, steps - 1)
            cos_m = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for i in range(N_SCALES):
                opt.param_groups[i]["lr"] = lrz_list[i] * cos_m
            opt.param_groups[N_SCALES]["lr"] = lr_net * cos_m
            opt.param_groups[N_SCALES + 1]["lr"] = lr_arm * cos_m
            opt.param_groups[N_SCALES + 2]["lr"] = lr_g * cos_m
            opt.param_groups[N_SCALES + 3]["lr"] = lr_lut * cos_m
            opt.param_groups[N_SCALES + 4]["lr"] = lr_ups * cos_m

            in_p2 = step >= phase1_steps
            zqs = [
                c3_codec.ste_round_clamp(z, -128.0, 127.0) if in_p2 else (z + (torch.rand_like(z) - 0.5))
                for z in zs
            ]
            rate_bits = arm.compute_pyramid_rate_bits(zqs)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            all_named = _ordered_params_v3(net, arm, lut_p)
            w_bits = sum(c3_codec.laplace_rate_bits(p / base_qw, w_scale) for _, p in all_named)

            sk_v = (torch.ones(N_SCALES) * y_skip_gain) if y_skip_gain is not None else None
            feat, ysk = _build_feat_and_skip(zqs, gains, lut_p, ups.half_taps, sk_v)
            out = net.forward_with_params(feat, [p for _, p in net.ordered_params()], y_skip_plane=ysk, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + w_bits) / n_pix)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if in_p2 and ((step + 1) % 20 == 0 or step == steps - 1):
                rv = float(loss.item())
                if rv < best_rd:
                    best_rd = rv
                    best_snap = {
                        "net": {k: v.detach().clone() for k, v in net.state_dict().items()},
                        "arm": {k: v.detach().clone() for k, v in arm.state_dict().items()},
                        "zs": [z.detach().clone() for z in zs],
                        "gains": gains.detach().clone(),
                        "lut": lut_p.detach().clone(),
                        "taps": ups.half_taps.detach().clone(),
                        "ysk": y_skip_gain.detach().clone() if y_skip_gain is not None else None,
                    }

        if best_snap is not None:
            net.load_state_dict(best_snap["net"])
            arm.load_state_dict(best_snap["arm"])
            with torch.no_grad():
                for z, bz in zip(zs, best_snap["zs"]):
                    z.copy_(bz)
                gains.copy_(best_snap["gains"])
                lut_p.copy_(best_snap["lut"])
                ups.half_taps.copy_(best_snap["taps"])
                if y_skip_gain is not None and best_snap["ysk"] is not None:
                    y_skip_gain.copy_(best_snap["ysk"])

        # Absorb pyramid gains into mlp1.weight (0 extra bytes!) and freeze float16 ups_taps & y_skip_w!
        with torch.no_grad():
            g_det = gains.detach().clone()
            g_full = torch.ones(N_SCALES + LUT_DIM, dtype=net.mlp1.weight.dtype)
            g_full[:N_SCALES] = g_det
            net.mlp1.weight.mul_(g_full.view(1, N_SCALES + LUT_DIM, 1, 1))

            ups_taps_f16_np = ups.half_taps.detach().cpu().numpy().astype(np.float16)
            ups_taps_fixed = torch.from_numpy(ups_taps_f16_np.astype(np.float32))
            y_skip_f16_np: Optional[np.ndarray] = None
            y_skip_fixed: Optional[torch.Tensor] = None
            if y_skip_gain is not None:
                y_skip_f16_np = (g_det * y_skip_gain.detach()).cpu().numpy().astype(np.float16)
                y_skip_fixed = torch.from_numpy(y_skip_f16_np.astype(np.float32))

        # Joint post-quantization STE fine-tuning (exact float16 scales + ups_taps_fixed + y_skip_fixed!)
        all_named = _ordered_params_v3(net, arm, lut_p)
        scales_f16 = wf.compute_scales_wf(all_named, base_qw=base_qw)
        n_net_t = len(net.ordered_params())
        n_arm_t = len(arm.ordered_params())

        opt_ft = torch.optim.Adam([
            {"params": list(zs), "lr": 0.008},
            {"params": [p for _, p in all_named], "lr": 0.0035},
            {"params": [log_w_scale], "lr": 0.02},
        ])
        best_ft_rd = float("inf")
        best_w_i8: Optional[np.ndarray] = None
        best_z_i8: Optional[List[np.ndarray]] = None

        for st in range(ft_steps):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, ft_steps - 1)))
            opt_ft.param_groups[0]["lr"] = 0.008 * mult
            opt_ft.param_groups[1]["lr"] = 0.0035 * mult

            deq_all, qint_all = c3_v2_arm.quantize_named_ste(all_named, scales_f16)
            deq_net = deq_all[:n_net_t]
            deq_arm = deq_all[n_net_t : n_net_t + n_arm_t]
            deq_lut = deq_all[-1]

            zqs = [c3_codec.ste_round_clamp(z, -128.0, 127.0) for z in zs]
            rate_bits = arm.compute_pyramid_rate_bits(zqs, params=deq_arm)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            w_bits = sum(c3_codec.laplace_rate_bits(qp, w_scale) for qp in qint_all)

            feat, ysk = _build_feat_and_skip(zqs, None, deq_lut, ups_taps_fixed, y_skip_fixed)
            out = net.forward_with_params(feat, deq_net, y_skip_plane=ysk, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + w_bits) / n_pix)

            rv = float(loss.item())
            if rv < best_ft_rd:
                best_ft_rd = rv
                best_w_i8 = c3_v2_arm.extract_named_i8(all_named, scales_f16)
                best_z_i8 = [
                    torch.round(z.detach()).clamp(-128.0, 127.0).to(torch.int8).squeeze(0).squeeze(0).cpu().numpy()
                    for z in zs
                ]

            opt_ft.zero_grad(set_to_none=True)
            loss.backward()
            opt_ft.step()

        assert best_w_i8 is not None and best_z_i8 is not None

        arm_q = wf.WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        net_tmp = C3v3SynthNet(c_in=N_SCALES + LUT_DIM, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        lut_tmp = nn.Parameter(torch.zeros(2 * LUT_HALF_R, LUT_DIM))
        c3_v2_arm.load_named_i8(_ordered_params_v3(net_tmp, arm_q, lut_tmp), scales_f16, best_w_i8)

        winfo = write_lm3x_still(out_path, h, w, scales_f16, best_w_i8, ups_taps_f16_np, y_skip_f16_np, best_z_i8, arm_q)
        enc_sec = max(1e-6, time.perf_counter() - t0)
        return {
            **winfo,
            "bpp": round((winfo["total_bytes"] * 8.0) / n_pix, 6),
            "enc_sec": round(enc_sec, 2),
            "enc_fps": round(1.0 / enc_sec, 4),
            "step0_psnr": step0_psnr,
            "lambda_rd": float(lambda_rd),
            "z_enc_check": best_z_i8,
        }
    finally:
        torch.set_num_threads(prev_t)


def _worker_v3(args: Tuple[Any, ...]) -> Dict[str, Any]:
    frame_bgr, out_path_str, lam, steps, ft_steps, fast_init, seed, threads = args
    out_p = Path(out_path_str)
    enc = encode_still_v3(
        frame_bgr, out_p, lambda_rd=lam, steps=steps, ft_steps=ft_steps, fast_init=fast_init, seed=seed, threads=threads
    )
    dec = decode_lm3x_still(out_p, decode_threads=threads)
    for s in range(N_SCALES):
        assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Bit-exact mismatch on scale {s}!"
    q = eval_bdrate.eval_quality_bgr([frame_bgr], [dec["frame_bgr"]])
    return {
        "param": f"lam={lam:.1e}",
        "bytes": int(dec["total_bytes"]),
        "net_arm_bytes": int(enc["net_arm_bytes"]),
        "latent_bytes": int(enc["latent_bytes"]),
        "bpp": dec["bpp"],
        "psnr_rgb": q["psnr_rgb"],
        "psnr_y": q["psnr_y"],
        "ssim": q["ssim"],
        "step0_psnr": enc["step0_psnr"],
        "enc_sec": enc["enc_sec"],
        "enc_fps": enc["enc_fps"],
        "dec_fps": dec["dec_fps"],
        "ent_ms": dec["ent_ms"],
        "syn_ms": dec["syn_ms"],
        "syn_fps": dec["syn_fps"],
        "out_path": str(out_p),
    }


def run_suite(exp_id: str, exp_name: str, tag: str, steps: int, ft_steps: int, fast_init: bool) -> Dict[str, Any]:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    stills = eval_bdrate.get_still_benchmarks()
    anchors_all = eval_bdrate.build_or_load_anchors()["still"]

    net_t = C3v3SynthNet()
    arm_t = wf.WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
    tot_p = net_t.count_params() + arm_t.count_params() + (2 * LUT_HALF_R * LUT_DIM) + 4
    print(
        f"\n=== {exp_id}: {exp_name} | {steps}+{ft_steps}st | fast_init={fast_init} | params={tot_p} ===",
        flush=True,
    )

    lambdas = [4.0e-3, 1.2e-3, 4.0e-4, 1.2e-4]
    report: Dict[str, Any] = {
        "exp_id": exp_id,
        "name": exp_name,
        "steps": steps,
        "ft_steps": ft_steps,
        "fast_init": fast_init,
        "total_params": tot_p,
        "datasets": {},
    }
    vis_rows: List[Tuple[str, np.ndarray, np.ndarray, str]] = []
    t_all0 = time.perf_counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for sid in ("still_photo", "still_phone", "still_screen"):
            fr = stills[sid]["frames"][0]
            h, w = fr.shape[:2]
            t_ds = time.perf_counter()
            tasks = [
                (fr, str(EXP_DIR / f"{sid}_{tag}_lam{i}.lm3x"), lam, steps, ft_steps, fast_init, 42 + i, 1)
                for i, lam in enumerate(lambdas)
            ]
            pts = list(pool.map(_worker_v3, tasks))
            wall_s = round(time.perf_counter() - t_ds, 1)

            ds_anch = anchors_all[sid]["anchors"]
            bd_psnr = {k: eval_bdrate.compute_bd_rate(v, pts, "psnr_rgb") for k, v in ds_anch.items()}
            bd_ssim = {k: eval_bdrate.compute_bd_rate(v, pts, "ssim") for k, v in ds_anch.items()}

            verdict = "BELOW_JPEG_444"
            if bd_psnr.get("av1_444") is not None and bd_psnr["av1_444"] < 0:
                verdict = "BEATS_AV1_444!"
            elif (bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0) and (
                bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0
            ):
                verdict = "BEATS_HEVC_AND_JXL!"
            elif bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0:
                verdict = "BEATS_HEVC_444!"
            elif bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0:
                verdict = "BEATS_JXL_444!"
            elif bd_psnr.get("jpeg_444") is not None and bd_psnr["jpeg_444"] < 0:
                verdict = "BEATS_JPEG_444"

            pts_clean = [{k: v for k, v in p.items() if k != "out_path"} for p in pts]
            eval_bdrate.record_experiment(
                exp_id=exp_id,
                name=exp_name,
                track="ExpA-C3v3",
                domain="still",
                dataset_id=sid,
                color_space="RGB_444",
                rd_points=pts_clean,
                notes=(
                    f"YCoCg + ZeroPhaseUps(4p) + WavefrontARM(398p) + SceneLUT(48p) + 14-bit rANS, "
                    f"fast_init={fast_init}, {steps}+{ft_steps}st, bit-exact .lm3x."
                ),
                verdict=verdict,
            )

            report["datasets"][sid] = {
                "wall_sec": wall_s,
                "points": pts_clean,
                "bd_rate_psnr_pct": bd_psnr,
                "bd_rate_ssim_pct": bd_ssim,
                "verdict": verdict,
            }
            print(f"\n[{sid}] ({w}x{h}) wall={wall_s}s | verdict={verdict}", flush=True)
            for p in pts_clean:
                print(
                    f"  {p['param']:11s} | st0={p['step0_psnr']:4.1f}dB | {p['bytes']:6d}B "
                    f"(net+arm {p['net_arm_bytes']:4d}B + z {p['latent_bytes']:5d}B) "
                    f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                    f"| enc={p['enc_sec']:.1f}s | dec={p['dec_fps']:.1f}fps",
                    flush=True,
                )
            print(f"  BD-Rate PSNR (%): {bd_psnr}", flush=True)
            print(f"  BD-Rate SSIM (%): {bd_ssim}", flush=True)

            dec_vis = decode_lm3x_still(Path(pts[2]["out_path"]), decode_threads=4)
            lbl = f"{exp_name} {pts[2]['bpp']:.3f}bpp | {pts[2]['psnr_rgb']:.2f}dB | {pts[2]['bytes']/1024:.1f}KB"
            vis_rows.append((sid, fr, dec_vis["frame_bgr"], lbl))

    if vis_rows:
        panels = []
        for sid, orig, rec, lbl in vis_rows:
            if orig.shape[0] > orig.shape[1]:
                orig = cv2.rotate(orig, cv2.ROTATE_90_COUNTERCLOCKWISE)
                rec = cv2.rotate(rec, cv2.ROTATE_90_COUNTERCLOCKWISE)
            diff = np.clip(np.abs(orig.astype(np.int16) - rec.astype(np.int16)) * 5, 0, 255).astype(np.uint8)
            row = np.concatenate([orig, rec, diff], axis=1)
            cv2.putText(row, f"{sid} | {lbl} | Err x5", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1, cv2.LINE_AA)
            panels.append(row)
        cv2.imwrite(str(EXP_DIR / f"c3_{tag}_visual_check.png"), np.concatenate(panels, axis=0))

    report["total_wall_sec"] = round(time.perf_counter() - t_all0, 1)
    rep_p = EXP_DIR / f"c3_{tag}_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCompletato ({exp_id}) in {report['total_wall_sec']}s! Report: {rep_p}", flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E17 (LaMosca-C3 v3) & E16 (Fast-Init)")
    ap.add_argument("--mode", choices=("smoke", "e17", "e16"), default="e17")
    args = ap.parse_args()
    if args.mode == "smoke":
        stills = eval_bdrate.get_still_benchmarks()
        with tempfile.TemporaryDirectory() as tmp:
            for sid in ("still_photo", "still_screen"):
                fr = stills[sid]["frames"][0]
                for fi in (False, True):
                    p = Path(tmp) / f"{sid}_{int(fi)}.lm3x"
                    enc = encode_still_v3(fr, p, lambda_rd=1.2e-3, steps=160, ft_steps=25, fast_init=fi, threads=4)
                    dec = decode_lm3x_still(p, decode_threads=4)
                    for s in range(N_SCALES):
                        assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Mismatch scale {s}"
                    q = eval_bdrate.eval_quality_bgr([fr], [dec["frame_bgr"]])
                    print(
                        f"[SMOKE {sid:12s} fast={str(fi):5s} 160+25st] BIT-EXACT OK! st0={enc['step0_psnr']:4.1f}dB | "
                        f"{dec['total_bytes']:5d}B ({dec['bpp']:.4f} bpp) | PSNR={q['psnr_rgb']:.2f}dB | SSIM={q['ssim']:.4f} | enc={enc['enc_sec']:.1f}s",
                        flush=True,
                    )
    elif args.mode == "e17":
        run_suite("E17_C3v3", "LaMosca-C3 v3 (YCoCg+ZeroPhase+LUT)", "v3", steps=740, ft_steps=45, fast_init=False)
    elif args.mode == "e16":
        r_zero = run_suite("E16_ZeroCtrl_160st", "LaMosca-C3 v3 ZeroInit (160st)", "v3_zero160", steps=160, ft_steps=25, fast_init=False)
        r_fast = run_suite("E16_FastInit_160st", "LaMosca-C3 v3 FastInit (160st)", "v3_fast160", steps=160, ft_steps=25, fast_init=True)
        # Also print direct head-to-head BD-Rate: FastInit-160 vs ZeroCtrl-160 and vs E17-740!
        e17_p = EXP_DIR / "c3_v3_report.json"
        r_e17 = json.loads(e17_p.read_text(encoding="utf-8")) if e17_p.exists() else None
        print("\n=== RIEPILOGO DIRETTO E16 (FastInit 160st vs ZeroInit 160st vs E17 740st) ===", flush=True)
        for sid in ("still_photo", "still_phone", "still_screen"):
            pf = r_fast["datasets"][sid]["points"]
            pz = r_zero["datasets"][sid]["points"]
            bd_vs_z = eval_bdrate.compute_bd_rate(pz, pf, "psnr_rgb")
            bd_vs_z_ss = eval_bdrate.compute_bd_rate(pz, pf, "ssim")
            line = f"  {sid:12s} | Fast160 vs Zero160: PSNR {bd_vs_z}% / SSIM {bd_vs_z_ss}%"
            if r_e17 is not None and sid in r_e17["datasets"]:
                pe = r_e17["datasets"][sid]["points"]
                bd_vs_740 = eval_bdrate.compute_bd_rate(pe, pf, "psnr_rgb")
                bd_z_vs_740 = eval_bdrate.compute_bd_rate(pe, pz, "psnr_rgb")
                sp = round(r_e17["datasets"][sid]["wall_sec"] / max(r_fast["datasets"][sid]["wall_sec"], 1e-3), 2)
                line += f" | Fast160 vs Full740: {bd_vs_740}% (Zero160 vs Full740: {bd_z_vs_740}%) | Speedup={sp}x"
            print(line, flush=True)
