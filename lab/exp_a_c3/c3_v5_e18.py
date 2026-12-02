#!/usr/bin/env python3
"""
LaMosca Lab — Esperimento E18 (La Prova del Nove su 4 Foto Reali `512x384`!)
============================================================================
Confronto A/B spietato, 100% equo e 100% bit-exact da file `.lm4w` su disco:
  - `E18a_Base_HD`:     Compressore potenziato PURO (SENZA dizionario):
      * 6 scale bicubiche + Pyramid-Gain Folding
      * Synth GELU (`20-20` 1x1 + `3->12->3` 3x3 residuo)
      * NUOVO Wavefront `d = 3*y + x` 12-Neighbor Causal ARM (`hidden=16` + skip residuo, `642` param)
      * Ricerca RD automatica dello step di quantizzazione pesi `qw in {1/32, 1/64, 1/128, 1/256}`
      * 14-bit pixel-adaptive `rANS` (128 tabelle Laplaciane analitiche, 0 byte di header)
  - `E18b_SceneLUT_HD`: IDENTICA architettura, seed, step e lambda + Zero-Pinned `SceneLUT` su `z_0`
      (`half_r=12, D=3` -> `72` param = `~95 byte`, `E_0[0] === 0`, 0 mappe extra, 0 MAC extra!)

Testato su 4 foto reali `512x384` / `384x512` (196.608 px, 3.2x più grandi dei francobolli precedenti):
  1. `hd_meadow`   (4K UHD prato alpino, lago, rocce, nuvole — texture finissime)
  2. `hd_portrait` (4K UHD ritratto umano studio — pelle + sfondo uniforme rosa)
  3. `hd_gym`      (Smartphone palestra verticale — testo nitido + muri bianchi + persone)
  4. `hd_slide`    (Slide grafica + testo nitido + grafici)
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
import c3_v2_wavefront as c3wf  # noqa: E402
import eval_bdrate  # noqa: E402
import rans_coder  # noqa: E402

MAGIC_E18 = b"LM4W"
FORMAT_E18 = 1
FLAG_SCENE_LUT = 1

N_SCALES = 6
MLP_HIDDEN = 20
RES_HIDDEN = 12
ARM_HIDDEN = 16
LUT_HALF_R = 12
LUT_DIM = 3

# 12 symmetric 2-row causal neighbors satisfying 3*dy + dx < 0 (exact wavefront d = 3*y + x!)
CAUSAL_12: Tuple[Tuple[int, int], ...] = (
    (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
    (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
    (0, -2),  (0, -1),
)
assert all(3 * dy + dx < 0 for dy, dx in CAUSAL_12)

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
DEFAULT_GAINS_6 = tuple(0.40 * (0.63 ** i) for i in range(N_SCALES))
DEFAULT_LRZ_6 = tuple(0.05 * (1.40 ** i) for i in range(N_SCALES))
QW_CANDIDATES = (1.0 / 32.0, 1.0 / 64.0, 1.0 / 128.0, 1.0 / 256.0)
HD_LAMBDAS = (2.5e-3, 7.0e-4, 2.0e-4, 6.0e-5)


# ---------------------------------------------------------------------------
# 1. Wavefront `d = 3*y + x` 12-Neighbor Residual Causal ARM (`642` params)
# ---------------------------------------------------------------------------

class Wavefront12ResARM(nn.Module):
    """
    12-neighbor symmetric 2-row causal ARM with residual skip (`642` params for 6 scales, hidden=16):
      - Masked Conv2d(1, 16, (3,5)) over the 12 causal neighbors + Conv2d(2, 16, 1) over [p_s, |p_s|] + b1 + se[s]
      - h1 = tanh-GELU(acc)
      - h2 = h1 + tanh-GELU(l2(h1))
      - raw = out(h2) -> (mu, log_b)
    Training uses fast masked Conv2d (zero 14-channel torch.cat copy); encode/decode use exact-parity
    vectorized NumPy wavefront `d = 3*y + x`.
    """

    def __init__(self, n_scales: int = N_SCALES, hidden: int = ARM_HIDDEN) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.hidden = hidden
        self.n_nbr = len(CAUSAL_12)

        self.w_nbr = nn.Parameter(torch.empty(hidden, self.n_nbr))
        self.w_par = nn.Parameter(torch.empty(hidden, 2, 1, 1))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.se = nn.Parameter(torch.zeros(n_scales, hidden))
        self.l2 = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.out = nn.Conv2d(hidden, 2, kernel_size=1)

        flat_idx = [(2 + dy) * 5 + (2 + dx) for dy, dx in CAUSAL_12]
        self.register_buffer("k_idx", torch.tensor(flat_idx, dtype=torch.long), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std1 = math.sqrt(2.0 / (self.n_nbr + 2)) * 0.35
        nn.init.normal_(self.w_nbr, 0.0, std1)
        nn.init.normal_(self.w_par, 0.0, std1)
        nn.init.zeros_(self.b1)
        nn.init.kaiming_normal_(self.l2.weight, nonlinearity="relu")
        self.l2.weight.data.mul_(0.35)
        nn.init.zeros_(self.l2.bias)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            for s in range(self.n_scales):
                self.se[s].fill_(0.04 * (s - 2))

    def ordered_params(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            ("arm.w_nbr", self.w_nbr),
            ("arm.w_par", self.w_par),
            ("arm.b1", self.b1),
            ("arm.se", self.se),
            ("arm.l2.w", self.l2.weight),
            ("arm.l2.b", self.l2.bias),
            ("arm.out.w", self.out.weight),
            ("arm.out.b", self.out.bias),
        ]

    def count_params(self) -> int:
        return sum(p.numel() for _, p in self.ordered_params())

    def macs_per_pixel(self) -> int:
        per_sym = (self.n_nbr + 2) * self.hidden + self.hidden * self.hidden + self.hidden * 2
        return int(round(per_sym * (4.0 / 3.0)))

    def _build_kernel35(self, w_nbr: torch.Tensor) -> torch.Tensor:
        k_flat = w_nbr.new_zeros((self.hidden, 15))
        k_flat.scatter_(1, self.k_idx.unsqueeze(0).expand(self.hidden, -1), w_nbr)
        return k_flat.view(self.hidden, 1, 3, 5)

    def compute_pyramid_rate_bits(
        self,
        zqs: Sequence[torch.Tensor],
        params: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if params is None:
            params = [p for _, p in self.ordered_params()]
        w_nbr, w_par, b1, se, w2, b2, ow, ob = params
        k35 = self._build_kernel35(w_nbr)
        tot = zqs[0].new_tensor(0.0)
        for s in range(self.n_scales - 1, -1, -1):
            zq = zqs[s]
            hs, ws = zq.shape[2], zq.shape[3]
            zp = F.pad(zq, (2, 2, 2, 0))
            acc = F.conv2d(zp, k35, b1 + se[s])
            if s < self.n_scales - 1:
                p_s = F.interpolate(zqs[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                acc = acc + F.conv2d(torch.cat([p_s, p_s.abs()], dim=1), w_par)
            h1 = F.gelu(acc, approximate="tanh")
            h2 = h1 + F.gelu(F.conv2d(h1, w2, b2), approximate="tanh")
            raw = F.conv2d(h2, ow, ob)
            mu = raw[:, 0:1].clamp(-127.0, 127.0)
            b = torch.exp(raw[:, 1:2].clamp(c3_v2_arm.LOG_B_MIN, c3_v2_arm.LOG_B_MAX))
            tot = tot + c3_v2_arm.laplace_rate_bits_2d(zq - mu, b)
        return tot

    def export_numpy_weights(self) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            w_nbr = self.w_nbr.detach().cpu().numpy().astype(np.float32)  # (H, 12)
            w_par = self.w_par.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)  # (H, 2)
            w1 = np.concatenate([w_nbr, w_par], axis=1)  # (H, 14)
            return {
                "w1": w1,
                "b1": self.b1.detach().cpu().numpy().astype(np.float32),
                "se": self.se.detach().cpu().numpy().astype(np.float32),
                "w2": self.l2.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32),
                "b2": self.l2.bias.detach().cpu().numpy().astype(np.float32),
                "ow": self.out.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32),
                "ob": self.out.bias.detach().cpu().numpy().astype(np.float32),
            }


def _gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + np.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))).astype(np.float32)


def _wf12_mlp_step_np(
    x_mat: np.ndarray,  # (M, 14) float32
    w1_t: np.ndarray,
    b1_s: np.ndarray,
    w2_t: np.ndarray,
    b2: np.ndarray,
    ow_t: np.ndarray,
    ob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    h1 = _gelu_tanh_np(x_mat @ w1_t + b1_s)
    h2 = h1 + _gelu_tanh_np(h1 @ w2_t + b2)
    raw = h2 @ ow_t + ob
    mu = np.clip(raw[:, 0], -127.0, 127.0)
    b = np.exp(np.clip(raw[:, 1], c3_v2_arm.LOG_B_MIN, c3_v2_arm.LOG_B_MAX))
    return mu, b


def _wavefront3_coords(hs: int, ws: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Precompute `(ys, xs)` for anti-diagonals `d = 3*y + x` (100% independent for CAUSAL_12!)."""
    max_d = 3 * (hs - 1) + (ws - 1)
    waves: List[Tuple[np.ndarray, np.ndarray]] = []
    for d in range(max_d + 1):
        y_min = max(0, (d - (ws - 1) + 2) // 3)
        y_max = min(hs - 1, d // 3)
        if y_min <= y_max:
            ys = np.arange(y_min, y_max + 1, dtype=np.int32)
            xs = (d - 3 * ys).astype(np.int32)
            waves.append((ys, xs))
    return waves


def wf12_encode_scale_np(
    z_i8: np.ndarray,
    p_s: np.ndarray,
    scale_idx: int,
    arm_w: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hs, ws = z_i8.shape
    z_pad = np.zeros((hs + 2, ws + 4), dtype=np.float32)
    z_pad[2:, 2 : 2 + ws] = z_i8.astype(np.float32)
    p_abs = np.abs(p_s)

    w1_t = np.ascontiguousarray(arm_w["w1"].T)
    b1_s = arm_w["b1"] + arm_w["se"][scale_idx]
    w2_t = np.ascontiguousarray(arm_w["w2"].T)
    b2 = arm_w["b2"]
    ow_t = np.ascontiguousarray(arm_w["ow"].T)
    ob = arm_w["ob"]

    waves = _wavefront3_coords(hs, ws)
    n_tot = hs * ws
    z_out = np.empty(n_tot, dtype=np.int8)
    mu_out = np.empty(n_tot, dtype=np.float32)
    b_out = np.empty(n_tot, dtype=np.float32)
    pos = 0

    for ys, xs in waves:
        m = int(ys.size)
        x_mat = np.empty((m, 14), dtype=np.float32)
        yp = ys + 2
        xp = xs + 2
        for ci, (dy, dx) in enumerate(CAUSAL_12):
            x_mat[:, ci] = z_pad[yp + dy, xp + dx]
        x_mat[:, 12] = p_s[ys, xs]
        x_mat[:, 13] = p_abs[ys, xs]
        mu, b = _wf12_mlp_step_np(x_mat, w1_t, b1_s, w2_t, b2, ow_t, ob)
        z_out[pos : pos + m] = z_i8[ys, xs]
        mu_out[pos : pos + m] = mu
        b_out[pos : pos + m] = b
        pos += m
    assert pos == n_tot
    return z_out, mu_out, b_out


def wf12_decode_scale_np(
    dec_stream: c3_v2_arm.AdaptiveRansDecoder,
    hs: int,
    ws: int,
    p_s: np.ndarray,
    scale_idx: int,
    arm_w: Dict[str, np.ndarray],
) -> np.ndarray:
    z_pad = np.zeros((hs + 2, ws + 4), dtype=np.float32)
    z_i8 = np.zeros((hs, ws), dtype=np.int8)
    p_abs = np.abs(p_s)

    w1_t = np.ascontiguousarray(arm_w["w1"].T)
    b1_s = arm_w["b1"] + arm_w["se"][scale_idx]
    w2_t = np.ascontiguousarray(arm_w["w2"].T)
    b2 = arm_w["b2"]
    ow_t = np.ascontiguousarray(arm_w["ow"].T)
    ob = arm_w["ob"]

    for ys, xs in _wavefront3_coords(hs, ws):
        m = int(ys.size)
        x_mat = np.empty((m, 14), dtype=np.float32)
        yp = ys + 2
        xp = xs + 2
        for ci, (dy, dx) in enumerate(CAUSAL_12):
            x_mat[:, ci] = z_pad[yp + dy, xp + dx]
        x_mat[:, 12] = p_s[ys, xs]
        x_mat[:, 13] = p_abs[ys, xs]
        mu, b = _wf12_mlp_step_np(x_mat, w1_t, b1_s, w2_t, b2, ow_t, ob)
        dec_vals = dec_stream.decode_block(mu, b)
        z_i8[ys, xs] = dec_vals
        z_pad[yp, xp] = dec_vals.astype(np.float32)

    return z_i8


# ---------------------------------------------------------------------------
# 2. Bit-Exact `.lm4w` Serializer & Decoder
# ---------------------------------------------------------------------------

def _ordered_params_e18(
    net: c3_codec.LaMoscaC3Net,
    arm: Wavefront12ResARM,
    lut_param: Optional[nn.Parameter] = None,
) -> List[Tuple[str, nn.Parameter]]:
    items = list(net.ordered_params()) + list(arm.ordered_params())
    if lut_param is not None:
        items.append(("lut.atoms", lut_param))
    return items


def compute_scales_e18(params_named: Sequence[Tuple[str, nn.Parameter]], base_qw: float) -> List[float]:
    scales: List[float] = []
    for name, p in params_named:
        max_abs = float(p.detach().abs().max().item())
        if name in ("mlp1.w", "arm.out.b", "lut.atoms"):
            raw_s = max(max_abs / 126.0, 1e-4)
        elif name.startswith("arm."):
            floor_q = base_qw if (name.endswith(".b") or name.endswith(".se") or name.endswith(".b1")) else (base_qw * 1.5)
            raw_s = max(floor_q, max_abs / 126.0, 1e-4)
        else:
            floor_q = base_qw * 0.5 if name.endswith(".b") else base_qw
            raw_s = max(floor_q, max_abs / 126.0, 1e-4)
        s_f16 = float(np.float16(raw_s))
        if s_f16 <= 0.0 or not np.isfinite(s_f16):
            s_f16 = float(np.float16(1.0 / 128.0))
        while max_abs / s_f16 > 127.0:
            s_f16 = float(np.float16(s_f16 * 1.1))
        scales.append(s_f16)
    return scales


def write_lm4w_still(
    out_path: Path,
    h: int,
    w: int,
    use_scene_lut: bool,
    scales_f16: Sequence[float],
    w_i8: np.ndarray,
    z_i8_list: List[np.ndarray],
    arm_quantized: Wavefront12ResARM,
) -> Dict[str, Any]:
    flags = FLAG_SCENE_LUT if use_scene_lut else 0
    hdr = struct.pack(
        "<4sBBHHBBBBBB",
        MAGIC_E18,
        FORMAT_E18,
        flags,
        w,
        h,
        N_SCALES,
        MLP_HIDDEN,
        RES_HIDDEN,
        ARM_HIDDEN,
        len(CAUSAL_12),
        LUT_HALF_R if use_scene_lut else 0,
    )
    scales_bytes = np.asarray(scales_f16, dtype=np.float16).tobytes()
    w_comp, w_ent = rans_coder.smart_entropy_compress(c3_codec.zigzag_encode_i8(w_i8).tobytes(), kind="dct_band")
    w_block = struct.pack("<I", len(w_comp)) + w_comp

    arm_w = arm_quantized.export_numpy_weights()
    z_seq: List[np.ndarray] = []
    mu_seq: List[np.ndarray] = []
    b_seq: List[np.ndarray] = []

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
            zw, mw, bw = wf12_encode_scale_np(z_i8_list[s], p_s_np, s, arm_w)
            z_seq.append(zw)
            mu_seq.append(mw)
            b_seq.append(bw)

    arans_bytes = c3_v2_arm.arans_encode_stream_all(z_seq, mu_seq, b_seq)
    lat_block = struct.pack("<I", len(arans_bytes)) + arans_bytes

    body = hdr + scales_bytes + w_block + lat_block
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = body + struct.pack("<I", crc)
    out_path.write_bytes(full)

    return {
        "total_bytes": len(full),
        "header_bytes": len(hdr) + 4,
        "net_arm_bytes": len(scales_bytes) + len(w_block),
        "latent_bytes": len(lat_block),
        "w_entropy": w_ent,
    }


def decode_lm4w_still(in_path: Path, decode_threads: int = 4) -> Dict[str, Any]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(decode_threads)
    try:
        t0 = time.perf_counter()
        buf = in_path.read_bytes()
        body = buf[:-4]
        (exp_crc,) = struct.unpack_from("<I", buf, len(buf) - 4)
        if (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
            raise ValueError("LM4W CRC32 mismatch")

        magic, ver, flags, w, h, n_scales, mlp_h, res_h, arm_h, arm_nbr, lut_hr = struct.unpack_from(
            "<4sBBHHBBBBBB", body, 0
        )
        if magic != MAGIC_E18 or ver != FORMAT_E18 or arm_nbr != len(CAUSAL_12):
            raise ValueError(f"Bad LM4W header: {magic!r} v{ver} nbr={arm_nbr}")
        off = struct.calcsize("<4sBBHHBBBBBB")

        use_lut = (flags & FLAG_SCENE_LUT) != 0
        extra_ch = LUT_DIM if use_lut else 0
        net = c3_codec.LaMoscaC3Net(n_scales=n_scales + extra_ch, mlp_h=mlp_h, res_h=res_h)
        arm = Wavefront12ResARM(n_scales=n_scales, hidden=arm_h)
        lut_p = nn.Parameter(torch.zeros(2 * lut_hr, LUT_DIM)) if use_lut else None

        named = _ordered_params_e18(net, arm, lut_p)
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
                z_arr = wf12_decode_scale_np(dec_stream, hs, ws, p_s_np, s, arm_w)
                z_dec_np[s] = z_arr
                z_dec_t[s] = torch.from_numpy(z_arr.astype(np.float32))[None, None]
        ent_ms = (time.perf_counter() - t_ent0) * 1000.0

        t_syn0 = time.perf_counter()
        with torch.no_grad():
            zt = [t for t in z_dec_t if t is not None]
            ups = [zt[0]] + [F.interpolate(z, size=(h, w), mode="bicubic", align_corners=False) for z in zt[1:]]
            if use_lut and lut_p is not None:
                ups.append(c3wf.lut_lookup_zero_pinned(lut_p, zt[0], half_r=lut_hr))
            out = net(torch.cat(ups, dim=1), use_ste_clamp=False)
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
# 3. End-to-End Rate-Distortion Encoder (100% Fair A/B: Base vs +SceneLUT)
# ---------------------------------------------------------------------------

def encode_still_e18(
    frame_bgr: np.ndarray,
    out_path: Path,
    lambda_rd: float,
    steps: int = 600,
    ft_steps: int = 45,
    use_scene_lut: bool = False,
    seed: int = 42,
    threads: int = 2,
) -> Dict[str, Any]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        h, w = frame_bgr.shape[:2]
        n_pix = float(h * w)
        target = c3_v2_arm._frame_bgr_to_tensor(frame_bgr)

        extra_ch = LUT_DIM if use_scene_lut else 0
        net = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + extra_ch, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        arm = Wavefront12ResARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        lut_p: Optional[nn.Parameter] = (
            nn.Parameter(torch.randn(2 * LUT_HALF_R, LUT_DIM) * 0.05) if use_scene_lut else None
        )

        shapes = c3_codec.pyramid_shapes(h, w, N_SCALES)
        zs = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, hs, ws)) for hs, ws in shapes])
        gains = nn.Parameter(torch.tensor(DEFAULT_GAINS_6, dtype=torch.float32))
        log_w_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        lrz_list = list(DEFAULT_LRZ_6)
        lr_net, lr_arm, lr_g, lr_lut = 0.018, 0.018, 0.015, 0.020
        pg: List[Dict[str, Any]] = [{"params": [zs[i]], "lr": lrz_list[i]} for i in range(N_SCALES)]
        pg.append({"params": list(net.parameters()), "lr": lr_net})
        pg.append({"params": list(arm.parameters()), "lr": lr_arm})
        pg.append({"params": [gains], "lr": lr_g})
        pg.append({"params": [log_w_scale], "lr": 0.03})
        if lut_p is not None:
            pg.append({"params": [lut_p], "lr": lr_lut})
        opt = torch.optim.Adam(pg)

        phase1_steps = int(round(steps * 0.72))
        train_qw = 1.0 / 128.0

        def _build_feat(
            zqs_raw: Sequence[torch.Tensor],
            g_vec: Optional[torch.Tensor],
            lut_t: Optional[torch.Tensor],
        ) -> torch.Tensor:
            z_in = [zqs_raw[i] * g_vec[i] for i in range(N_SCALES)] if g_vec is not None else list(zqs_raw)
            ups = [z_in[0]] + [F.interpolate(z, size=(h, w), mode="bicubic", align_corners=False) for z in z_in[1:]]
            if use_scene_lut and lut_t is not None:
                ups.append(c3wf.lut_lookup_zero_pinned(lut_t, zqs_raw[0], half_r=LUT_HALF_R))
            return torch.cat(ups, dim=1)

        best_rd = float("inf")
        best_snap: Optional[Dict[str, Any]] = None
        all_named = _ordered_params_e18(net, arm, lut_p)

        for step in range(steps):
            prog = step / max(1, steps - 1)
            cos_m = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for i in range(N_SCALES):
                opt.param_groups[i]["lr"] = lrz_list[i] * cos_m
            opt.param_groups[N_SCALES]["lr"] = lr_net * cos_m
            opt.param_groups[N_SCALES + 1]["lr"] = lr_arm * cos_m
            opt.param_groups[N_SCALES + 2]["lr"] = lr_g * cos_m
            if lut_p is not None:
                opt.param_groups[N_SCALES + 4]["lr"] = lr_lut * cos_m

            in_p2 = step >= phase1_steps
            zqs = [
                c3_codec.ste_round_clamp(z, -128.0, 127.0) if in_p2 else (z + (torch.rand_like(z) - 0.5))
                for z in zs
            ]
            rate_bits = arm.compute_pyramid_rate_bits(zqs)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            w_bits = sum(c3_codec.laplace_rate_bits(p / train_qw, w_scale) for _, p in all_named)

            feat = _build_feat(zqs, gains, lut_p)
            out = net(feat, use_ste_clamp=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + w_bits) / n_pix)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if in_p2 and ((step + 1) % 25 == 0 or step == steps - 1):
                rv = float(loss.item())
                if rv < best_rd:
                    best_rd = rv
                    best_snap = {
                        "net": {k: v.detach().clone() for k, v in net.state_dict().items()},
                        "arm": {k: v.detach().clone() for k, v in arm.state_dict().items()},
                        "zs": [z.detach().clone() for z in zs],
                        "gains": gains.detach().clone(),
                        "lut": lut_p.detach().clone() if lut_p is not None else None,
                    }

        if best_snap is not None:
            net.load_state_dict(best_snap["net"])
            arm.load_state_dict(best_snap["arm"])
            with torch.no_grad():
                for z, bz in zip(zs, best_snap["zs"]):
                    z.copy_(bz)
                gains.copy_(best_snap["gains"])
                if lut_p is not None and best_snap["lut"] is not None:
                    lut_p.copy_(best_snap["lut"])

        # Algebraically fold pyramid gains into mlp1.weight (0 extra params!)
        with torch.no_grad():
            g_full = torch.ones(N_SCALES + extra_ch, dtype=net.mlp1.weight.dtype, device=net.mlp1.weight.device)
            g_full[:N_SCALES] = gains.detach()
            net.mlp1.weight.mul_(g_full.view(1, N_SCALES + extra_ch, 1, 1))

        # Adaptive RD search for optimal weight quantization step `base_qw` before STE fine-tuning
        all_named = _ordered_params_e18(net, arm, lut_p)
        best_qw = 1.0 / 128.0
        best_qw_j = float("inf")
        with torch.no_grad():
            z_int = [torch.round(z).clamp(-128.0, 127.0) for z in zs]
            orig_w = [p.detach().clone() for _, p in all_named]
            for qw in QW_CANDIDATES:
                sc = compute_scales_e18(all_named, base_qw=qw)
                wi8 = c3_v2_arm.extract_named_i8(all_named, sc)
                c3_v2_arm.load_named_i8(all_named, sc, wi8)
                w_comp, _ = rans_coder.smart_entropy_compress(
                    c3_codec.zigzag_encode_i8(wi8).tobytes(), kind="dct_band"
                )
                w_b = (len(w_comp) + 2 * len(all_named) + 24) * 8.0
                z_b = float(arm.compute_pyramid_rate_bits(z_int).item())
                out_q = net(_build_feat(z_int, None, lut_p), use_ste_clamp=False)
                mse_q = float(F.mse_loss(out_q, target).item())
                jq = mse_q + lambda_rd * ((z_b + w_b) / n_pix)
                if jq < best_qw_j:
                    best_qw_j = jq
                    best_qw = qw
                for (_, p), ow in zip(all_named, orig_w):
                    p.copy_(ow)

        scales_f16 = compute_scales_e18(all_named, base_qw=best_qw)
        n_net_t = len(net.ordered_params())
        n_arm_t = len(arm.ordered_params())

        # Joint post-quantization STE fine-tuning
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
            deq_lut = deq_all[-1] if use_scene_lut else None

            zqs = [c3_codec.ste_round_clamp(z, -128.0, 127.0) for z in zs]
            rate_bits = arm.compute_pyramid_rate_bits(zqs, params=deq_arm)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            w_bits = sum(c3_codec.laplace_rate_bits(qp, w_scale) for qp in qint_all)

            feat = _build_feat(zqs, None, deq_lut)
            out = net.forward_with_params(feat, deq_net, use_ste_clamp=True)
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

        arm_q = Wavefront12ResARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        net_tmp = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + extra_ch, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        lut_tmp = nn.Parameter(torch.zeros(2 * LUT_HALF_R, LUT_DIM)) if use_scene_lut else None
        c3_v2_arm.load_named_i8(_ordered_params_e18(net_tmp, arm_q, lut_tmp), scales_f16, best_w_i8)

        winfo = write_lm4w_still(out_path, h, w, use_scene_lut, scales_f16, best_w_i8, best_z_i8, arm_q)
        enc_sec = max(1e-6, time.perf_counter() - t0)
        return {
            **winfo,
            "bpp": round((winfo["total_bytes"] * 8.0) / n_pix, 6),
            "enc_sec": round(enc_sec, 2),
            "enc_fps": round(1.0 / enc_sec, 4),
            "lambda_rd": float(lambda_rd),
            "chosen_qw": f"1/{int(round(1.0 / best_qw))}",
            "z_enc_check": best_z_i8,
        }
    finally:
        torch.set_num_threads(prev_t)


def _worker_e18(args: Tuple[Any, ...]) -> Dict[str, Any]:
    frame_bgr, out_path_str, lam, steps, ft_steps, use_lut, seed, threads = args
    out_p = Path(out_path_str)
    enc = encode_still_e18(
        frame_bgr, out_p, lambda_rd=lam, steps=steps, ft_steps=ft_steps,
        use_scene_lut=use_lut, seed=seed, threads=threads
    )
    dec = decode_lm4w_still(out_p, decode_threads=threads)
    for s in range(N_SCALES):
        assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Bit-exact mismatch on scale {s}!"
    q = eval_bdrate.eval_quality_bgr([frame_bgr], [dec["frame_bgr"]])
    return {
        "param": f"lam={lam:.1e}",
        "bytes": int(dec["total_bytes"]),
        "net_arm_bytes": int(enc["net_arm_bytes"]),
        "latent_bytes": int(enc["latent_bytes"]),
        "chosen_qw": enc["chosen_qw"],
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
        "out_path": str(out_p),
    }


def _verdict_from_bd(bd_psnr: Dict[str, Optional[float]]) -> str:
    if bd_psnr.get("av1_444") is not None and bd_psnr["av1_444"] < 0:
        return "BEATS_AV1_444!"
    if (bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0) and (
        bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0
    ):
        return "BEATS_HEVC_AND_JXL!"
    if bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0:
        return "BEATS_HEVC_444!"
    if bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0:
        return "BEATS_JXL_444!"
    if bd_psnr.get("jpeg_444") is not None and bd_psnr["jpeg_444"] < 0:
        return "BEATS_JPEG_444"
    return "BELOW_JPEG_444"


def run_prova_del_nove(steps: int = 600, ft_steps: int = 45, datasets: Optional[List[str]] = None) -> None:
    """
    Run the interleaved, dataset-by-dataset 100% fair Make-or-Break A/B test on REAL 512x384 photos!
    After EACH dataset finishes BOTH Base and +SceneLUT, results are immediately saved to JSON,
    recorded into `ledger.json` & `LEADERBOARD.md`, and printed with direct `SceneLUT vs Base` BD-Rate!
    """
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    hd_stills = eval_bdrate.get_hd_still_benchmarks()
    anchors_all = eval_bdrate.build_or_load_anchors()["still"]
    ds_list = datasets or ["hd_meadow", "hd_portrait", "hd_gym", "hd_slide"]

    rep_p = EXP_DIR / "c3_e18_prova_del_nove_report.json"
    if rep_p.exists():
        report = json.loads(rep_p.read_text(encoding="utf-8"))
    else:
        report = {
            "steps": steps,
            "ft_steps": ft_steps,
            "lambdas": list(HD_LAMBDAS),
            "datasets": {},
        }

    net_b = c3_codec.LaMoscaC3Net(n_scales=N_SCALES, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
    net_l = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + LUT_DIM, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
    arm_t = Wavefront12ResARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
    lut_n = 2 * LUT_HALF_R * LUT_DIM
    print(
        f"=== PROVA DEL NOVE E18 (`512x384`, {steps}+{ft_steps}st) ===\n"
        f"  Base:     {net_b.count_params() + arm_t.count_params()} params (Synth {net_b.count_params()} + ARM12 {arm_t.count_params()})\n"
        f"  SceneLUT: {net_l.count_params() + arm_t.count_params() + lut_n} params (+{net_l.count_params() - net_b.count_params() + lut_n}p = LUT {lut_n}p + mlp1 {net_l.count_params() - net_b.count_params()}p)",
        flush=True,
    )

    vis_rows: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, str]] = []
    t_all0 = time.perf_counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for sid in ds_list:
            fr = hd_stills[sid]["frames"][0]
            h, w = fr.shape[:2]
            ds_anch = anchors_all[sid]["anchors"]
            ds_res: Dict[str, Any] = {}

            for mode_key, use_lut, exp_id, exp_name in (
                ("base", False, "E18a_Base_HD", "LaMosca-C3 v5 Base (ARM12, NO LUT)"),
                ("lut", True, "E18b_SceneLUT_HD", "LaMosca-C3 v5 + SceneLUT (ARM12)"),
            ):
                t_m = time.perf_counter()
                tasks = [
                    (
                        fr,
                        str(EXP_DIR / f"{sid}_e18_{mode_key}_lam{i}.lm4w"),
                        lam,
                        steps,
                        ft_steps,
                        use_lut,
                        42 + i,
                        2,
                    )
                    for i, lam in enumerate(HD_LAMBDAS)
                ]
                pts = list(pool.map(_worker_e18, tasks))
                wall_s = round(time.perf_counter() - t_m, 1)

                bd_psnr = {k: eval_bdrate.compute_bd_rate(v, pts, "psnr_rgb") for k, v in ds_anch.items()}
                bd_ssim = {k: eval_bdrate.compute_bd_rate(v, pts, "ssim") for k, v in ds_anch.items()}
                verdict = _verdict_from_bd(bd_psnr)

                pts_clean = [{k: v for k, v in p.items() if k != "out_path"} for p in pts]
                eval_bdrate.record_experiment(
                    exp_id=exp_id,
                    name=exp_name,
                    track="ExpA-E18-HD",
                    domain="still",
                    dataset_id=sid,
                    color_space="RGB_444",
                    rd_points=pts_clean,
                    notes=(
                        f"512x384 HD Prova del Nove: 6s bicubic + 12-nbr ResARM ({arm_t.count_params()}p) + "
                        f"RD qw search{' + Zero-Pinned SceneLUT (half_r=12, 72p)' if use_lut else ' (NO LUT)'}, "
                        f"{steps}+{ft_steps}st, bit-exact .lm4w."
                    ),
                    verdict=verdict,
                )

                ds_res[mode_key] = {
                    "exp_id": exp_id,
                    "wall_sec": wall_s,
                    "points": pts_clean,
                    "bd_rate_psnr_pct": bd_psnr,
                    "bd_rate_ssim_pct": bd_ssim,
                    "verdict": verdict,
                    "vis_path": pts[2]["out_path"],
                }

                print(f"\n[{sid} | {mode_key.upper()}] ({w}x{h}) wall={wall_s}s | verdict={verdict}", flush=True)
                for p in pts_clean:
                    print(
                        f"  {p['param']:11s} | {p['bytes']:6d}B (w={p['net_arm_bytes']:4d}B [{p['chosen_qw']}], z={p['latent_bytes']:5d}B) "
                        f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                        f"| enc={p['enc_sec']:.1f}s | dec={p['dec_fps']:.2f}fps",
                        flush=True,
                    )
                print(f"  BD-Rate PSNR (%): {bd_psnr}", flush=True)
                print(f"  BD-Rate SSIM (%): {bd_ssim}", flush=True)

            # Direct head-to-head BD-Rate: SceneLUT vs Base (negative = SceneLUT WINS!)
            lut_vs_base_psnr = eval_bdrate.compute_bd_rate(
                ds_res["base"]["points"], ds_res["lut"]["points"], "psnr_rgb"
            )
            lut_vs_base_ssim = eval_bdrate.compute_bd_rate(
                ds_res["base"]["points"], ds_res["lut"]["points"], "ssim"
            )
            ds_res["lut_vs_base_bdrate_psnr_pct"] = lut_vs_base_psnr
            ds_res["lut_vs_base_bdrate_ssim_pct"] = lut_vs_base_ssim
            print(
                f"\n>>> [{sid}] TESTA A TESTA SceneLUT vs Base: "
                f"PSNR BD-Rate = {lut_vs_base_psnr}% | SSIM BD-Rate = {lut_vs_base_ssim}% <<<",
                flush=True,
            )

            # Visual comparison panel (Orig | Base | SceneLUT at lam2 = 2.0e-4)
            dec_b = decode_lm4w_still(Path(ds_res["base"]["vis_path"]), decode_threads=4)
            dec_l = decode_lm4w_still(Path(ds_res["lut"]["vis_path"]), decode_threads=4)
            pb = ds_res["base"]["points"][2]
            pl = ds_res["lut"]["points"][2]
            lbl = (
                f"{sid} | Base {pb['bpp']:.3f}bpp {pb['psnr_rgb']:.2f}dB | "
                f"LUT {pl['bpp']:.3f}bpp {pl['psnr_rgb']:.2f}dB | dBD={lut_vs_base_psnr}%"
            )
            vis_rows.append((sid, fr, dec_b["frame_bgr"], dec_l["frame_bgr"], lbl))

            # Clean internal path before JSON save
            ds_res["base"].pop("vis_path", None)
            ds_res["lut"].pop("vis_path", None)
            report["datasets"][sid] = ds_res
            report["total_wall_sec"] = round(time.perf_counter() - t_all0, 1)
            rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build final visual check sheet
    if vis_rows:
        panels = []
        for sid, orig, rec_b, rec_l, lbl in vis_rows:
            if orig.shape[0] > orig.shape[1]:
                orig = cv2.rotate(orig, cv2.ROTATE_90_COUNTERCLOCKWISE)
                rec_b = cv2.rotate(rec_b, cv2.ROTATE_90_COUNTERCLOCKWISE)
                rec_l = cv2.rotate(rec_l, cv2.ROTATE_90_COUNTERCLOCKWISE)
            row = np.concatenate([orig, rec_b, rec_l], axis=1)
            cv2.putText(row, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2, cv2.LINE_AA)
            panels.append(row)
        cv2.imwrite(str(EXP_DIR / "c3_e18_visual_check.png"), np.concatenate(panels, axis=0))

    print(f"\n=== PROVA DEL NOVE E18 COMPLETATA in {report['total_wall_sec']}s! Report: {rep_p} ===", flush=True)


def run_smoke() -> None:
    """Verify exact PyTorch-vs-NumPy ARM parity AND 100% bit-exact .lm4w round-trip for Base & SceneLUT!"""
    # 1. Exact PyTorch masked Conv2d vs NumPy wavefront parity check
    torch.manual_seed(7)
    arm = Wavefront12ResARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
    z_list = [torch.randint(-5, 6, (1, 1, 24 >> s if (24 >> s) > 0 else 1, 32 >> s if (32 >> s) > 0 else 1)).float() for s in range(N_SCALES)]
    # Check scale 0 exact mu/b parity
    arm_w = arm.export_numpy_weights()
    z0_i8 = z_list[0].squeeze().numpy().astype(np.int8)
    p0_np = F.interpolate(z_list[1], size=(24, 32), mode="bilinear", align_corners=False).squeeze().numpy().astype(np.float32)
    with torch.no_grad():
        k35 = arm._build_kernel35(arm.w_nbr)
        zp = F.pad(z_list[0], (2, 2, 2, 0))
        p0_t = F.interpolate(z_list[1], size=(24, 32), mode="bilinear", align_corners=False)
        acc = F.conv2d(zp, k35, arm.b1 + arm.se[0]) + F.conv2d(torch.cat([p0_t, p0_t.abs()], dim=1), arm.w_par)
        h1 = F.gelu(acc, approximate="tanh")
        h2 = h1 + F.gelu(arm.l2(h1), approximate="tanh")
        raw = arm.out(h2)
        mu_pt = raw[0, 0].clamp(-127.0, 127.0).numpy()
        b_pt = torch.exp(raw[0, 1].clamp(c3_v2_arm.LOG_B_MIN, c3_v2_arm.LOG_B_MAX)).numpy()

    zw, mw, bw = wf12_encode_scale_np(z0_i8, p0_np, 0, arm_w)
    waves = _wavefront3_coords(24, 32)
    mu_np = np.zeros_like(mu_pt)
    b_np = np.zeros_like(b_pt)
    pos = 0
    for ys, xs in waves:
        m = int(ys.size)
        mu_np[ys, xs] = mw[pos : pos + m]
        b_np[ys, xs] = bw[pos : pos + m]
        pos += m
    max_d_mu = float(np.max(np.abs(mu_pt - mu_np)))
    max_d_b = float(np.max(np.abs(b_pt - b_np)))
    print(f"[PARITY CHECK] max |mu_pt - mu_np| = {max_d_mu:.2e}, max |b_pt - b_np| = {max_d_b:.2e}", flush=True)
    assert max_d_mu < 1e-5 and max_d_b < 1e-5, "PyTorch vs NumPy ARM mismatch!"

    # 2. Full encode/decode bit-exact roundtrip on procedural synthetic slide crop (zero external media!)
    import slide_generator
    sl_frames, _ = slide_generator.generate_lecture_pip_clip(n_frames=2, fps=24.0)
    fr = cv2.resize(sl_frames[0], (192, 128), interpolation=cv2.INTER_AREA)
    with tempfile.TemporaryDirectory() as tmp:
        for ul in (False, True):
            p = Path(tmp) / f"sm_{int(ul)}.lm4w"
            enc = encode_still_e18(fr, p, lambda_rd=7.0e-4, steps=30, ft_steps=8, use_scene_lut=ul, threads=4)
            dec = decode_lm4w_still(p, decode_threads=4)
            for s in range(N_SCALES):
                assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Bit-exact fail scale {s}"
            q = eval_bdrate.eval_quality_bgr([fr], [dec["frame_bgr"]])
            print(
                f"[SMOKE lut={str(ul):5s}] BIT-EXACT 6/6 OK! {dec['total_bytes']}B "
                f"(w={enc['net_arm_bytes']}B [{enc['chosen_qw']}], z={enc['latent_bytes']}B) "
                f"| PSNR={q['psnr_rgb']:.2f}dB | dec={dec['dec_fps']:.2f}fps",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E18 Prova del Nove: Base vs SceneLUT on real 512x384 photos")
    ap.add_argument("--mode", choices=("smoke", "run"), default="smoke")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--ft-steps", type=int, default=45)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    if args.mode == "smoke":
        run_smoke()
    else:
        run_prova_del_nove(steps=args.steps, ft_steps=args.ft_steps, datasets=args.datasets)
