#!/usr/bin/env python3
"""
LaMosca Lab — Esperimento E15 & E15b: `LaMosca-C3 v2` (Wavefront 9-Neighbor Causal ARM + 6s Bicubic + Scene-LUT Dict)
=====================================================================================================================
Architettura risultata vincitrice dalle ablazioni controllate (ZERO FFmpeg, 100% bit-exact da file `.lm3w` su disco!):

1. **Piramide Latente a 6 Scale (`1/1 .. 1/32`) + Upsampling Bicubico + `Pyramid-Gain Folding`:**
   - Riduce drasticamente la sfocatura rispetto al bilineare (`-14%` byte e `+0.3..+0.9 dB` gratis!).
   - Guadagni per scala fusi algebricamente dentro `mlp1.weight` prima della serializzazione (`0` parametri extra!).
2. **Wavefront 9-Neighbor Cross-Scale Causal Micro-ARM (`398` parametri = `~310 byte` compressi!):**
   - 100% dei pixel (non solo 50%!) ricevono **9 vicini causali diretti** con invariante `2*dy + dx < 0`:
     `(-2,-1), (-2,0), (-2,1), (-2,2), (-1,-1), (-1,0), (-1,1), (0,-2), (0,-1)` + genitore upsamplato `[p_s, |p_s|]`.
   - **Training 100% parallelo** (`1` sola `Conv2d` per scala!) e **Decodifica Wavefront `d = 2*y + x`** vettorizzata
     in NumPy puro (`~20 ms` CPU!), con identica funzione `tanh-GELU` bit-exact tra encoder e decoder!
3. **Pixel-Adaptive 14-bit `rANS` (`PROB_SCALE = 16384`, 128 tabelle Laplaciane analitiche -> 0 byte di header tabelle!).**
4. **Modalità Ablazione Controllata `E15b` (`--scene-lut` — Zero-Pinned Scene-Adaptive Color/Feature Dictionary `D2_z0`):**
   - Aggiunge un dizionario di scena appreso `E_0[z_0] in R^3` (`z_0 in [-8..+8]`, con `E_0[0] === [0,0,0]` fissato!)
     che costa solo `~84 byte` e **ZERO mappe spaziali extra**, fornendo 16 vettori colore/feature indipendenti
     direttamente indicizzati dal simbolo intero `z_0` con lookup `O(1)` (`0` MAC extra!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import struct
import sys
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
import eval_bdrate  # noqa: E402
import rans_coder  # noqa: E402

MAGIC_WF = b"LM3W"
FORMAT_WF = 2
FLAG_SCENE_LUT = 1

N_SCALES = 6
MLP_HIDDEN = 20
RES_HIDDEN = 12
ARM_HIDDEN = 12
LUT_HALF_R = 8
LUT_DIM = 3

# 9 strictly causal neighbors satisfying 2*dy + dx < 0 (exact wavefront d = 2*y + x independence!)
CAUSAL_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-2, -1), (-2, 0), (-2, 1), (-2, 2),
    (-1, -1), (-1, 0), (-1, 1),
    (0, -2),  (0, -1),
)
assert all(2 * dy + dx < 0 for dy, dx in CAUSAL_OFFSETS)

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
DEFAULT_GAINS_6 = tuple(0.40 * (0.63 ** i) for i in range(N_SCALES))
DEFAULT_LRZ_6 = tuple(0.05 * (1.40 ** i) for i in range(N_SCALES))


# ---------------------------------------------------------------------------
# 1. Wavefront Causal ARM (PyTorch Training + Exact-Parity NumPy Wavefront)
# ---------------------------------------------------------------------------

def extract_causal_ctx_torch(z: torch.Tensor, p_s: torch.Tensor) -> torch.Tensor:
    """Extract 11-channel strictly causal context `[9 causal z neighbors, p_s, |p_s|]` in 1 vectorized op."""
    zp = F.pad(z, (2, 2, 2, 0))  # left=2, right=2, top=2, bottom=0
    hs, ws = z.shape[2], z.shape[3]
    ch = [zp[:, :, 2 + dy : 2 + dy + hs, 2 + dx : 2 + dx + ws] for dy, dx in CAUSAL_OFFSETS]
    ch.append(p_s)
    ch.append(p_s.abs())
    return torch.cat(ch, dim=1)


class WavefrontCausalARM(nn.Module):
    """
    Ultra-compact 9-neighbor + cross-scale causal ARM (`398` params for 6 scales, hidden=12):
      - `l1`:  Conv2d(11, 12, 1) + `scale_emb[s]` -> tanh-GELU
      - `l2`:  Conv2d(12, 12, 1) -> tanh-GELU
      - `out`: Conv2d(12, 2, 1) -> `(mu, log_b)`
    Total: `144 + 72 + 156 + 26 = 398` params (`~310 bytes` compressed!).
    """

    def __init__(self, n_scales: int = N_SCALES, hidden: int = ARM_HIDDEN) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.hidden = hidden
        self.l1 = nn.Conv2d(11, hidden, kernel_size=1)
        self.se = nn.Parameter(torch.zeros(n_scales, hidden))
        self.l2 = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.out = nn.Conv2d(hidden, 2, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_normal_(self.l1.weight, nonlinearity="relu")
        self.l1.weight.data.mul_(0.35)
        nn.init.zeros_(self.l1.bias)
        nn.init.kaiming_normal_(self.l2.weight, nonlinearity="relu")
        self.l2.weight.data.mul_(0.5)
        nn.init.zeros_(self.l2.bias)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            for s in range(self.n_scales):
                self.se[s].fill_(0.04 * (s - 2))

    def ordered_params(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            ("arm.l1.w", self.l1.weight),
            ("arm.l1.b", self.l1.bias),
            ("arm.se", self.se),
            ("arm.l2.w", self.l2.weight),
            ("arm.l2.b", self.l2.bias),
            ("arm.out.w", self.out.weight),
            ("arm.out.b", self.out.bias),
        ]

    def count_params(self) -> int:
        return sum(p.numel() for _, p in self.ordered_params())

    def macs_per_pixel(self) -> int:
        per_sym = 11 * self.hidden + self.hidden * self.hidden + self.hidden * 2
        return int(round(per_sym * (4.0 / 3.0)))

    def compute_pyramid_rate_bits(
        self,
        zqs: Sequence[torch.Tensor],
        params: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if params is None:
            params = [p for _, p in self.ordered_params()]
        w1, b1, se, w2, b2, ow, ob = params
        tot = zqs[0].new_tensor(0.0)
        for s in range(self.n_scales - 1, -1, -1):
            zq = zqs[s]
            hs, ws = zq.shape[2], zq.shape[3]
            if s == self.n_scales - 1:
                p_s = torch.zeros_like(zq)
            else:
                p_s = F.interpolate(zqs[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
            ctx = extract_causal_ctx_torch(zq, p_s)
            h1 = F.gelu(F.conv2d(ctx, w1, b1) + se[s].view(1, self.hidden, 1, 1), approximate="tanh")
            h2 = F.gelu(F.conv2d(h1, w2, b2), approximate="tanh")
            raw = F.conv2d(h2, ow, ob)
            mu = raw[:, 0:1].clamp(-127.0, 127.0)
            b = torch.exp(raw[:, 1:2].clamp(c3_v2_arm.LOG_B_MIN, c3_v2_arm.LOG_B_MAX))
            tot = tot + c3_v2_arm.laplace_rate_bits_2d(zq - mu, b)
        return tot

    def export_numpy_weights(self) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            return {
                "w1": self.l1.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32),   # (H, 11)
                "b1": self.l1.bias.detach().cpu().numpy().astype(np.float32),                             # (H,)
                "se": self.se.detach().cpu().numpy().astype(np.float32),                                  # (S, H)
                "w2": self.l2.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32),   # (H, H)
                "b2": self.l2.bias.detach().cpu().numpy().astype(np.float32),                             # (H,)
                "ow": self.out.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32),  # (2, H)
                "ob": self.out.bias.detach().cpu().numpy().astype(np.float32),                            # (2,)
            }


def _gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + np.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))).astype(np.float32)


def _wavefront_mlp_step_np(
    x_mat: np.ndarray,  # (M, 11) float32
    w1_t: np.ndarray,
    b1_s: np.ndarray,
    w2_t: np.ndarray,
    b2: np.ndarray,
    ow_t: np.ndarray,
    ob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identical deterministic float32 MLP forward used by BOTH encoder and decoder on wavefront `d`."""
    h1 = _gelu_tanh_np(x_mat @ w1_t + b1_s)
    h2 = _gelu_tanh_np(h1 @ w2_t + b2)
    raw = h2 @ ow_t + ob
    mu = np.clip(raw[:, 0], -127.0, 127.0)
    b = np.exp(np.clip(raw[:, 1], c3_v2_arm.LOG_B_MIN, c3_v2_arm.LOG_B_MAX))
    return mu, b


def _wavefront_coords(hs: int, ws: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Precompute `(ys, xs)` arrays for all anti-diagonal wavefronts `d = 2*y + x`."""
    max_d = 2 * (hs - 1) + (ws - 1)
    waves: List[Tuple[np.ndarray, np.ndarray]] = []
    for d in range(max_d + 1):
        y_min = max(0, (d - (ws - 1) + 1) // 2)
        y_max = min(hs - 1, d // 2)
        if y_min <= y_max:
            ys = np.arange(y_min, y_max + 1, dtype=np.int32)
            xs = (d - 2 * ys).astype(np.int32)
            waves.append((ys, xs))
    return waves


def wavefront_encode_scale_np(
    z_i8: np.ndarray,          # (Hs, Ws) int8
    p_s: np.ndarray,           # (Hs, Ws) float32
    scale_idx: int,
    arm_w: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Traverse scale `s` in exact wavefront order `d = 2*y + x` using the exact same NumPy MLP
    as the decoder -> returns flat `(z_wf, mu_wf, b_wf)` guaranteed 100% bit-exact!
    """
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

    waves = _wavefront_coords(hs, ws)
    n_tot = hs * ws
    z_out = np.empty(n_tot, dtype=np.int8)
    mu_out = np.empty(n_tot, dtype=np.float32)
    b_out = np.empty(n_tot, dtype=np.float32)
    pos = 0

    for ys, xs in waves:
        m = int(ys.size)
        x_mat = np.empty((m, 11), dtype=np.float32)
        yp = ys + 2
        xp = xs + 2
        for ci, (dy, dx) in enumerate(CAUSAL_OFFSETS):
            x_mat[:, ci] = z_pad[yp + dy, xp + dx]
        x_mat[:, 9] = p_s[ys, xs]
        x_mat[:, 10] = p_abs[ys, xs]
        mu, b = _wavefront_mlp_step_np(x_mat, w1_t, b1_s, w2_t, b2, ow_t, ob)
        z_out[pos : pos + m] = z_i8[ys, xs]
        mu_out[pos : pos + m] = mu
        b_out[pos : pos + m] = b
        pos += m

    return z_out, mu_out, b_out


def wavefront_decode_scale_np(
    dec_stream: c3_v2_arm.AdaptiveRansDecoder,
    hs: int,
    ws: int,
    p_s: np.ndarray,           # (Hs, Ws) float32
    scale_idx: int,
    arm_w: Dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly causal Wavefront `d = 2*y + x` decoder -> returns bit-exact `(Hs, Ws)` int8 grid."""
    z_pad = np.zeros((hs + 2, ws + 4), dtype=np.float32)
    z_i8 = np.zeros((hs, ws), dtype=np.int8)
    p_abs = np.abs(p_s)

    w1_t = np.ascontiguousarray(arm_w["w1"].T)
    b1_s = arm_w["b1"] + arm_w["se"][scale_idx]
    w2_t = np.ascontiguousarray(arm_w["w2"].T)
    b2 = arm_w["b2"]
    ow_t = np.ascontiguousarray(arm_w["ow"].T)
    ob = arm_w["ob"]

    for ys, xs in _wavefront_coords(hs, ws):
        m = int(ys.size)
        x_mat = np.empty((m, 11), dtype=np.float32)
        yp = ys + 2
        xp = xs + 2
        for ci, (dy, dx) in enumerate(CAUSAL_OFFSETS):
            x_mat[:, ci] = z_pad[yp + dy, xp + dx]
        x_mat[:, 9] = p_s[ys, xs]
        x_mat[:, 10] = p_abs[ys, xs]
        mu, b = _wavefront_mlp_step_np(x_mat, w1_t, b1_s, w2_t, b2, ow_t, ob)
        dec_vals = dec_stream.decode_block(mu, b)
        z_i8[ys, xs] = dec_vals
        z_pad[yp, xp] = dec_vals.astype(np.float32)

    return z_i8


# ---------------------------------------------------------------------------
# 2. Zero-Pinned Scene-Adaptive Latent Color/Feature Dictionary (`E15b`)
# ---------------------------------------------------------------------------

def lut_lookup_zero_pinned(lut_raw: torch.Tensor, z_grid: torch.Tensor, half_r: int = LUT_HALF_R) -> torch.Tensor:
    """
    Zero-pinned differentiable Scene-LUT lookup:
      - `lut_raw`: `(2*half_r, D)` learned entries for `z in {-half_r..-1, +1..+half_r}`.
      - Entry `z == 0` is FIXED to exact `[0, 0, ..., 0]` -> zero disturbance on flat backgrounds!
      - Piecewise-linear during continuous Phase 1, exact `O(1)` integer indexing on integer `z`!
    """
    z0 = lut_raw.new_zeros((1, lut_raw.shape[1]))
    lut = torch.cat([lut_raw[:half_r], z0, lut_raw[half_r:]], dim=0)  # (2*half_r + 1, D)
    idx_f = (z_grid.squeeze(0).squeeze(0) + float(half_r)).clamp(0.0, float(2 * half_r))
    i0 = torch.floor(idx_f).long().clamp(0, 2 * half_r - 1)
    w1 = (idx_f - i0.float()).unsqueeze(-1)
    out = (1.0 - w1) * lut[i0] + w1 * lut[i0 + 1]  # (H, W, D)
    return out.permute(2, 0, 1).unsqueeze(0).contiguous()


# ---------------------------------------------------------------------------
# 3. Quantization + Bit-Exact `.lm3w` Serializer / Decoder
# ---------------------------------------------------------------------------

def _ordered_params_wf(
    net: c3_codec.LaMoscaC3Net,
    arm: WavefrontCausalARM,
    lut_param: Optional[nn.Parameter] = None,
) -> List[Tuple[str, nn.Parameter]]:
    items = list(net.ordered_params()) + list(arm.ordered_params())
    if lut_param is not None:
        items.append(("lut.atoms", lut_param))
    return items


def compute_scales_wf(params_named: Sequence[Tuple[str, nn.Parameter]], base_qw: float) -> List[float]:
    scales: List[float] = []
    for name, p in params_named:
        max_abs = float(p.detach().abs().max().item())
        if name in ("mlp1.w", "arm.out.b", "lut.atoms"):
            raw_s = max(max_abs / 126.0, 1e-4)
        elif name.startswith("arm."):
            floor_q = base_qw if (name.endswith(".b") or name.endswith(".se")) else (base_qw * 1.8)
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


def write_lm3w_still(
    out_path: Path,
    h: int,
    w: int,
    use_scene_lut: bool,
    scales_f16: Sequence[float],
    w_i8: np.ndarray,
    z_i8_list: List[np.ndarray],
    arm_quantized: WavefrontCausalARM,
) -> Dict[str, Any]:
    flags = FLAG_SCENE_LUT if use_scene_lut else 0
    hdr = struct.pack(
        "<4sBBHHBBBBB",
        MAGIC_WF,
        FORMAT_WF,
        flags,
        w,
        h,
        N_SCALES,
        MLP_HIDDEN,
        RES_HIDDEN,
        ARM_HIDDEN,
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
            zw, mw, bw = wavefront_encode_scale_np(z_i8_list[s], p_s_np, s, arm_w)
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


def decode_lm3w_still(in_path: Path, decode_threads: int = 4) -> Dict[str, Any]:
    """Decode `.lm3w` strictly from disk via Wavefront `d = 2*y + x` NumPy ARM + 14-bit rANS + Bicubic Synth."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(decode_threads)
    try:
        t0 = time.perf_counter()
        buf = in_path.read_bytes()
        body = buf[:-4]
        (exp_crc,) = struct.unpack_from("<I", buf, len(buf) - 4)
        if (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
            raise ValueError("LM3W CRC32 mismatch")

        magic, ver, flags, w, h, n_scales, mlp_h, res_h, arm_h, lut_hr = struct.unpack_from("<4sBBHHBBBBB", body, 0)
        if magic != MAGIC_WF or ver != FORMAT_WF:
            raise ValueError(f"Bad LM3W header: {magic!r} v{ver}")
        off = struct.calcsize("<4sBBHHBBBBB")

        use_lut = (flags & FLAG_SCENE_LUT) != 0
        extra_ch = LUT_DIM if use_lut else 0
        net = c3_codec.LaMoscaC3Net(n_scales=n_scales + extra_ch, mlp_h=mlp_h, res_h=res_h)
        arm = WavefrontCausalARM(n_scales=n_scales, hidden=arm_h)
        lut_p = nn.Parameter(torch.zeros(2 * lut_hr, LUT_DIM)) if use_lut else None

        named = _ordered_params_wf(net, arm, lut_p)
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
                z_arr = wavefront_decode_scale_np(dec_stream, hs, ws, p_s_np, s, arm_w)
                z_dec_np[s] = z_arr
                z_dec_t[s] = torch.from_numpy(z_arr.astype(np.float32))[None, None]
        ent_ms = (time.perf_counter() - t_ent0) * 1000.0

        t_syn0 = time.perf_counter()
        with torch.no_grad():
            zt = [t for t in z_dec_t if t is not None]
            ups = [zt[0]] + [F.interpolate(z, size=(h, w), mode="bicubic", align_corners=False) for z in zt[1:]]
            if use_lut and lut_p is not None:
                ups.append(lut_lookup_zero_pinned(lut_p, zt[0], half_r=lut_hr))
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
# 4. End-to-End Rate-Distortion Trainer (Pure `E15` & Scene-LUT `E15b`)
# ---------------------------------------------------------------------------

def encode_still_wf(
    frame_bgr: np.ndarray,
    out_path: Path,
    lambda_rd: float,
    steps: int = 760,
    ft_steps: int = 45,
    use_scene_lut: bool = False,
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

        extra_ch = LUT_DIM if use_scene_lut else 0
        net = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + extra_ch, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        arm = WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        lut_p: Optional[nn.Parameter] = nn.Parameter(torch.randn(2 * LUT_HALF_R, LUT_DIM) * 0.05) if use_scene_lut else None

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
        base_qw = 1.0 / 128.0

        def _build_feat(zqs_raw: Sequence[torch.Tensor], g_vec: Optional[torch.Tensor], lut_t: Optional[torch.Tensor]) -> torch.Tensor:
            z_in = [zqs_raw[i] * g_vec[i] for i in range(N_SCALES)] if g_vec is not None else list(zqs_raw)
            ups = [z_in[0]] + [F.interpolate(z, size=(h, w), mode="bicubic", align_corners=False) for z in z_in[1:]]
            if use_scene_lut and lut_t is not None:
                ups.append(lut_lookup_zero_pinned(lut_t, zqs_raw[0], half_r=LUT_HALF_R))
            return torch.cat(ups, dim=1)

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
            if lut_p is not None:
                opt.param_groups[N_SCALES + 4]["lr"] = lr_lut * cos_m

            in_p2 = step >= phase1_steps
            zqs = [
                c3_codec.ste_round_clamp(z, -128.0, 127.0) if in_p2 else (z + (torch.rand_like(z) - 0.5))
                for z in zs
            ]
            rate_bits = arm.compute_pyramid_rate_bits(zqs)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            all_named = _ordered_params_wf(net, arm, lut_p)
            w_bits = sum(c3_codec.laplace_rate_bits(p / base_qw, w_scale) for _, p in all_named)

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

        # Algebraically absorb the N_SCALES pyramid gains into the first N_SCALES channels of mlp1.weight!
        with torch.no_grad():
            g_full = torch.ones(N_SCALES + extra_ch, dtype=net.mlp1.weight.dtype, device=net.mlp1.weight.device)
            g_full[:N_SCALES] = gains.detach()
            net.mlp1.weight.mul_(g_full.view(1, N_SCALES + extra_ch, 1, 1))

        # Joint post-quantization STE fine-tuning
        all_named = _ordered_params_wf(net, arm, lut_p)
        scales_f16 = compute_scales_wf(all_named, base_qw=base_qw)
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

        arm_q = WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        net_tmp = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + extra_ch, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
        lut_tmp = nn.Parameter(torch.zeros(2 * LUT_HALF_R, LUT_DIM)) if use_scene_lut else None
        c3_v2_arm.load_named_i8(_ordered_params_wf(net_tmp, arm_q, lut_tmp), scales_f16, best_w_i8)

        winfo = write_lm3w_still(out_path, h, w, use_scene_lut, scales_f16, best_w_i8, best_z_i8, arm_q)
        enc_sec = max(1e-6, time.perf_counter() - t0)
        return {
            **winfo,
            "bpp": round((winfo["total_bytes"] * 8.0) / n_pix, 6),
            "enc_sec": round(enc_sec, 2),
            "enc_fps": round(1.0 / enc_sec, 4),
            "lambda_rd": float(lambda_rd),
            "z_enc_check": best_z_i8,
        }
    finally:
        torch.set_num_threads(prev_t)


def _worker_wf(args: Tuple[Any, ...]) -> Dict[str, Any]:
    frame_bgr, out_path_str, lam, steps, ft_steps, use_lut, seed, threads = args
    out_p = Path(out_path_str)
    enc = encode_still_wf(
        frame_bgr, out_p, lambda_rd=lam, steps=steps, ft_steps=ft_steps,
        use_scene_lut=use_lut, seed=seed, threads=threads
    )
    dec = decode_lm3w_still(out_p, decode_threads=threads)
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
        "enc_sec": enc["enc_sec"],
        "enc_fps": enc["enc_fps"],
        "dec_fps": dec["dec_fps"],
        "ent_ms": dec["ent_ms"],
        "syn_ms": dec["syn_ms"],
        "syn_fps": dec["syn_fps"],
        "out_path": str(out_p),
    }


def run_suite(use_scene_lut: bool = False, steps: int = 760, ft_steps: int = 45) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    stills = eval_bdrate.get_still_benchmarks()
    anchors_all = eval_bdrate.build_or_load_anchors()["still"]

    extra_ch = LUT_DIM if use_scene_lut else 0
    net_t = c3_codec.LaMoscaC3Net(n_scales=N_SCALES + extra_ch, mlp_h=MLP_HIDDEN, res_h=RES_HIDDEN)
    arm_t = WavefrontCausalARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
    lut_n = (2 * LUT_HALF_R * LUT_DIM) if use_scene_lut else 0
    tot_p = net_t.count_params() + arm_t.count_params() + lut_n

    tag = "wf_lut" if use_scene_lut else "wf"
    exp_id = "E15b_C3v2_SceneLUT" if use_scene_lut else "E15_C3v2_Wavefront"
    exp_name = "LaMosca-C3 v2 + SceneLUT Dict" if use_scene_lut else "LaMosca-C3 v2 (Wavefront ARM)"
    print(
        f"=== {exp_id}: {exp_name} | params={tot_p} (Synth {net_t.count_params()} + ARM {arm_t.count_params()} + LUT {lut_n}) | "
        f"MAC/px={net_t.macs_per_pixel()}+{arm_t.macs_per_pixel()} ===",
        flush=True,
    )

    lambdas = [4.0e-3, 1.2e-3, 4.0e-4, 1.2e-4]
    report: Dict[str, Any] = {
        "exp_id": exp_id,
        "use_scene_lut": use_scene_lut,
        "total_params": tot_p,
        "synth_macs_px": net_t.macs_per_pixel(),
        "arm_macs_px": arm_t.macs_per_pixel(),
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
                (fr, str(EXP_DIR / f"{sid}_{tag}_lam{i}.lm3w"), lam, steps, ft_steps, use_scene_lut, 42 + i, 1)
                for i, lam in enumerate(lambdas)
            ]
            pts = list(pool.map(_worker_wf, tasks))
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
                track="ExpA-C3v2",
                domain="still",
                dataset_id=sid,
                color_space="RGB_444",
                rd_points=pts_clean,
                notes=(
                    f"6s bicubic + 9-nbr Wavefront ARM ({arm_t.count_params()}p) + Synth ({net_t.count_params()}p)"
                    f"{' + Zero-Pinned SceneLUT Dict (48p)' if use_scene_lut else ''} + 14-bit rANS, {steps}+{ft_steps}st, bit-exact .lm3w."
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
                    f"  {p['param']:11s} | {p['bytes']:6d}B (net+arm {p['net_arm_bytes']:4d}B + z {p['latent_bytes']:5d}B) "
                    f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                    f"| enc={p['enc_sec']:.1f}s | dec={p['dec_fps']:.1f}fps (ent {p['ent_ms']:.0f}ms, syn {p['syn_ms']:.0f}ms)",
                    flush=True,
                )
            print(f"  BD-Rate PSNR (%): {bd_psnr}", flush=True)
            print(f"  BD-Rate SSIM (%): {bd_ssim}", flush=True)

            dec_vis = decode_lm3w_still(Path(pts[2]["out_path"]), decode_threads=4)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E15/E15b LaMosca-C3 v2 Wavefront ARM + SceneLUT")
    ap.add_argument("--mode", choices=("smoke", "e15", "e15b", "both"), default="both")
    ap.add_argument("--steps", type=int, default=760)
    args = ap.parse_args()
    if args.mode == "smoke":
        import tempfile
        fr = eval_bdrate.get_still_benchmarks()["still_screen"]["frames"][0]
        with tempfile.TemporaryDirectory() as tmp:
            for ul in (False, True):
                p = Path(tmp) / f"sm_{int(ul)}.lm3w"
                enc = encode_still_wf(fr, p, lambda_rd=1.2e-3, steps=80, ft_steps=15, use_scene_lut=ul, threads=4)
                dec = decode_lm3w_still(p, decode_threads=4)
                for s in range(N_SCALES):
                    assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Mismatch scale {s}"
                q = eval_bdrate.eval_quality_bgr([fr], [dec["frame_bgr"]])
                print(
                    f"[SMOKE lut={str(ul):5s}] BIT-EXACT OK! {dec['total_bytes']}B "
                    f"(net+arm={enc['net_arm_bytes']}B z={enc['latent_bytes']}B) "
                    f"| PSNR={q['psnr_rgb']:.2f}dB | dec={dec['dec_fps']:.1f}fps (ent {dec['ent_ms']:.0f}ms syn {dec['syn_ms']:.0f}ms)",
                    flush=True,
                )
    elif args.mode == "e15":
        run_suite(use_scene_lut=False, steps=args.steps)
    elif args.mode == "e15b":
        run_suite(use_scene_lut=True, steps=args.steps)
    else:
        run_suite(use_scene_lut=False, steps=args.steps)
        run_suite(use_scene_lut=True, steps=args.steps)
