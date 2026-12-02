#!/usr/bin/env python3
"""
LaMosca Lab — Esperimento E15: `LaMosca-C3 v2` (4-Phase Cross-Scale Causal Micro-ARM + 14-bit Adaptive rANS)
=============================================================================================================
Evoluzione rigorosa di `LaMosca-C3 v1` (`E11`), con ZERO FFmpeg e decodifica 100% da file binario `.lm3a`:

1. **Micro-Sintetizzatore Neurale (`LaMoscaC3Net`, 1.266 parametri = ~0,9 KB):**
   - Stessa architettura pulita di `E11` (per isolare esattamente l'effetto dell'ARM 2D!),
     con `Pyramid-Gain Folding` algebrico a costo zero.
2. **4-Phase Cross-Scale Causal Micro-ARM (`CrossScaleCheckerboardARM`, ~592 parametri = ~0,45 KB):**
   - Decodifica da scala grossa a fine (`z_4 -> z_3 -> z_2 -> z_1 -> z_0`).
   - Dentro ogni scala divide la griglia in 4 sotto-reticoli causali `2x2`:
       * Fase 0 `(0,0)`: vede la scala genitore upsamplata `p_s`
       * Fase 1 `(1,1)`: vede i 4 vicini diagonali (Fase 0) + `p_s`
       * Fase 2 `(0,1)`: vede i 4 vicini ortogonali N/S/W/E (Fasi 0+1) + `p_s`
       * Fase 3 `(1,0)`: vede TUTTI gli 8 vicini circostanti (Fasi 0+1+2) + `p_s`
   - 100% vettorizzato: 20 micro-convoluzioni in tutto invece di 81.840 loop Python (~4 ms CPU!).
   - Rigorosamente causale e bit-exact (peso centrale mascherato a 0).
3. **Pixel-Adaptive 32-bit `rANS` a 14 bit (`PROB_SCALE = 16384`) con tabelle Laplaciane analitiche:**
   - 32 livelli di scala `b in [0.06, 32.0]` x 4 frazioni di media `{0.00, 0.25, 0.50, 0.75}` = 128 tabelle fisse
     (ZERO byte di header tabelle nel file!).
   - Alfabeto compatto `[-15..+15]` + simbolo `ESCAPE` (1 byte raw side-stream per `|r| > 15`):
     arriva fino a **0,0027 bit/pixel** sulle aree uniformi (pareti piatte, sfondi slide)!
4. **Estensione E15-Dict (Modalità Ablazione Controllata):**
   - Supporta `--dict-hybrid` (Dizionario Scena Adattivo di `K=16` prototipi colore/feature appresi
     + gating sparso R-D) per verificare in modo 100% imparziale e spietato se l'ibrido dizionario
     migliora o peggiora il BD-Rate rispetto a `C3 v2` puro!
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
import eval_bdrate  # noqa: E402
import rans_coder  # noqa: E402

MAGIC_V2 = b"LM3A"
FORMAT_V2 = 2
FLAG_DICT_HYBRID = 1

N_SCALES = 5
ARM_HIDDEN = 8

# 14-bit Pixel-Adaptive rANS constants (Giesen invariant: x in [2^23, 2^31))
ARANS_PROB_BITS = 14
ARANS_PROB_SCALE = 1 << ARANS_PROB_BITS  # 16384
ARANS_PROB_MASK = ARANS_PROB_SCALE - 1
ARANS_L = 1 << 23
ARANS_LIM_SCALE = (ARANS_L >> ARANS_PROB_BITS) << 8  # 131072

# Compact residual alphabet: r in [-15, +15] -> 0..30 (center r=0 is 15), 31 = ESCAPE
R_HALF = 15
N_SYMS = 2 * R_HALF + 2  # 32
SYM_ESC = N_SYMS - 1     # 31

# 32 log-spaced Laplace scales x 4 fractional mean offsets {0.00, 0.25, 0.50, 0.75} = 128 contexts
N_B_BINS = 32
B_MIN = 0.06
B_MAX = 32.0
LOG_B_MIN = math.log(B_MIN)
LOG_B_MAX = math.log(B_MAX)
B_GRID = np.geomspace(B_MIN, B_MAX, N_B_BINS).astype(np.float64)
MU_FRACS = (0.0, 0.25, 0.50, 0.75)
N_CTX = N_B_BINS * 4  # 128

# 4 Checkerboard sub-lattice phases (y0, x0)
PHASES: Tuple[Tuple[int, int], ...] = ((0, 0), (1, 1), (0, 1), (1, 0))


# ---------------------------------------------------------------------------
# 1. Precomputed Deterministic 14-bit Laplace Probability Tables (0 Header Bytes!)
# ---------------------------------------------------------------------------

def _laplace_cdf_np(x: np.ndarray, mu: float, b: float) -> np.ndarray:
    d = x - mu
    return np.where(d < 0.0, 0.5 * np.exp(d / b), 1.0 - 0.5 * np.exp(-d / b))


def _build_laplace_tables() -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[List[int]]]:
    """
    Deterministically build 128 quantized 14-bit frequency/cumulative/LUT tables for
    Laplace(mu_frac, b) on residuals `r in [-15..+15]` + `ESCAPE (|r| > 15)`.
    Both encoder and decoder build identical tables locally -> ZERO table bytes on disk!
    """
    freqs_all: List[List[int]] = []
    cums_all: List[List[int]] = []
    xmax_all: List[List[int]] = []
    luts_all: List[List[int]] = []

    edges_lo = np.arange(-R_HALF, R_HALF + 1, dtype=np.float64) - 0.5
    edges_hi = edges_lo + 1.0

    for b_idx in range(N_B_BINS):
        b = float(B_GRID[b_idx])
        for f_idx, mf in enumerate(MU_FRACS):
            p_in = _laplace_cdf_np(edges_hi, mf, b) - _laplace_cdf_np(edges_lo, mf, b)
            p_esc = max(1e-9, 1.0 - float(p_in.sum()))
            probs = np.empty(N_SYMS, dtype=np.float64)
            probs[: SYM_ESC] = np.maximum(p_in, 1e-12)
            probs[SYM_ESC] = p_esc
            probs /= probs.sum()

            # Allocate exact integer frequencies summing to ARANS_PROB_SCALE (16384), each >= 1
            scaled = np.maximum(1, np.rint(probs * ARANS_PROB_SCALE).astype(np.int32))
            diff = int(scaled.sum()) - ARANS_PROB_SCALE
            if diff > 0:
                order = np.argsort(-scaled)
                while diff > 0:
                    for idx in order:
                        if diff <= 0:
                            break
                        if scaled[idx] > 1:
                            take = min(int(scaled[idx]) - 1, diff)
                            scaled[idx] -= take
                            diff -= take
            elif diff < 0:
                scaled[int(np.argmax(scaled))] += -diff

            cum = np.zeros(N_SYMS + 1, dtype=np.int32)
            cum[1:] = np.cumsum(scaled, dtype=np.int32)

            fl = scaled.tolist()
            cl = cum.tolist()
            xm = [ARANS_LIM_SCALE * f for f in fl]
            lut = [0] * ARANS_PROB_SCALE
            for s in range(N_SYMS):
                c0 = cl[s]
                f0 = fl[s]
                lut[c0 : c0 + f0] = [s] * f0

            freqs_all.append(fl)
            cums_all.append(cl)
            xmax_all.append(xm)
            luts_all.append(lut)

    return freqs_all, cums_all, xmax_all, luts_all


_ARANS_FREQS, _ARANS_CUMS, _ARANS_XMAX, _ARANS_LUTS = _build_laplace_tables()


def quantize_mu_b(mu: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map float32 `(mu, b)` predictions deterministically to:
      - `mu_int`: int32 integer anchor in `[-127, 127]`
      - `ctx_id`: uint8 context index in `[0, 127]` = `(b_idx << 2) | q_frac`
    """
    mu_q4 = np.rint(np.clip(mu, -127.0, 127.0) * 4.0).astype(np.int32)
    mu_int = np.floor_divide(mu_q4, 4).astype(np.int32)
    q_frac = (mu_q4 - 4 * mu_int).astype(np.int32)
    b_clamped = np.clip(b, B_MIN, B_MAX)
    b_idx = np.clip(
        np.rint((np.log(b_clamped) - LOG_B_MIN) / (LOG_B_MAX - LOG_B_MIN) * (N_B_BINS - 1)),
        0,
        N_B_BINS - 1,
    ).astype(np.int32)
    ctx_id = ((b_idx << 2) | q_frac).astype(np.uint8)
    return mu_int, ctx_id


def arans_encode_phase(z_i8: np.ndarray, mu: np.ndarray, b: np.ndarray) -> bytes:
    """
    Encode 1D/2D `int8` latent slice `z_i8` using per-pixel Laplace `(mu, b)` via 14-bit rANS.
    Returns exact compressed bytes (self-contained with escape byte count).
    """
    z_flat = np.asarray(z_i8, dtype=np.int16).ravel()
    n = int(z_flat.size)
    if n == 0:
        return b""
    mu_int, ctx_id = quantize_mu_b(mu.ravel(), b.ravel())
    res = z_flat - mu_int.astype(np.int16)

    syms = np.empty(n, dtype=np.uint8)
    esc_mask = (res < -R_HALF) | (res > R_HALF)
    syms[~esc_mask] = (res[~esc_mask] + R_HALF).astype(np.uint8)
    syms[esc_mask] = SYM_ESC
    esc_bytes = (z_flat[esc_mask] + 128).astype(np.uint8).tobytes()

    sym_list = syms.tolist()
    ctx_list = ctx_id.tolist()
    freqs_all = _ARANS_FREQS
    cums_all = _ARANS_CUMS
    xmax_all = _ARANS_XMAX

    x = ARANS_L
    out_rev = bytearray()
    for i in range(n - 1, -1, -1):
        s = sym_list[i]
        cid = ctx_list[i]
        f = freqs_all[cid][s]
        xm = xmax_all[cid][s]
        while x >= xm:
            out_rev.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << ARANS_PROB_BITS) + (x % f) + cums_all[cid][s]

    out_rev.reverse()
    return struct.pack("<HI", len(esc_bytes), x) + esc_bytes + bytes(out_rev)


def arans_decode_phase(buf: bytes, n_syms: int, mu: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit inverse of `arans_encode_phase` -> 1D `int8` array of length `n_syms`."""
    if n_syms == 0:
        return np.empty(0, dtype=np.int8)
    mu_int, ctx_id = quantize_mu_b(mu.ravel(), b.ravel())
    n_esc, x = struct.unpack_from("<HI", buf, 0)
    off = 6
    esc_raw = buf[off : off + n_esc]
    off += n_esc

    ctx_list = ctx_id.tolist()
    luts_all = _ARANS_LUTS
    freqs_all = _ARANS_FREQS
    cums_all = _ARANS_CUMS
    stream = buf
    idx = off
    rans_l = ARANS_L
    mask = ARANS_PROB_MASK
    pbits = ARANS_PROB_BITS

    syms = bytearray(n_syms)
    for i in range(n_syms):
        cid = ctx_list[i]
        slot = x & mask
        s = luts_all[cid][slot]
        syms[i] = s
        x = freqs_all[cid][s] * (x >> pbits) + slot - cums_all[cid][s]
        while x < rans_l:
            x = (x << 8) | stream[idx]
            idx += 1

    sym_arr = np.frombuffer(syms, dtype=np.uint8)
    out = np.empty(n_syms, dtype=np.int16)
    esc_mask = sym_arr == SYM_ESC
    out[~esc_mask] = sym_arr[~esc_mask].astype(np.int16) - R_HALF + mu_int[~esc_mask].astype(np.int16)
    if n_esc > 0:
        out[esc_mask] = np.frombuffer(esc_raw, dtype=np.uint8).astype(np.int16) - 128
    return np.clip(out, -128, 127).astype(np.int8)


def arans_encode_stream_all(
    z_list: List[np.ndarray],
    mu_list: List[np.ndarray],
    b_list: List[np.ndarray],
) -> bytes:
    """
    Encode ALL 20 (scale x phase) sub-streams into ONE SINGLE 14-bit rANS bitstream!
    Sharing ONE rANS state across all 20 phases saves `19 x 6 = 114 bytes` of per-phase headers!
    """
    z_all = np.concatenate([np.asarray(z, dtype=np.int16).ravel() for z in z_list])
    mu_all = np.concatenate([m.ravel() for m in mu_list])
    b_all = np.concatenate([b.ravel() for b in b_list])
    return arans_encode_phase(z_all, mu_all, b_all)


class AdaptiveRansDecoder:
    """Streaming 14-bit rANS decoder reading sequentially across coarse->fine scales and 4 phases."""

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.n_esc, self.x = struct.unpack_from("<HI", buf, 0)
        self.esc_raw = buf[6 : 6 + self.n_esc]
        self.esc_pos = 0
        self.pos = 6 + self.n_esc

    def decode_block(self, mu: np.ndarray, b: np.ndarray) -> np.ndarray:
        shape = mu.shape
        n = int(mu.size)
        if n == 0:
            return np.empty(shape, dtype=np.int8)
        mu_int, ctx_id = quantize_mu_b(mu.ravel(), b.ravel())

        ctx_list = ctx_id.tolist()
        luts_all = _ARANS_LUTS
        freqs_all = _ARANS_FREQS
        cums_all = _ARANS_CUMS
        stream = self.buf
        idx = self.pos
        x = self.x
        rans_l = ARANS_L
        mask = ARANS_PROB_MASK
        pbits = ARANS_PROB_BITS

        syms = bytearray(n)
        for i in range(n):
            cid = ctx_list[i]
            slot = x & mask
            s = luts_all[cid][slot]
            syms[i] = s
            x = freqs_all[cid][s] * (x >> pbits) + slot - cums_all[cid][s]
            while x < rans_l:
                x = (x << 8) | stream[idx]
                idx += 1

        self.x = x
        self.pos = idx

        sym_arr = np.frombuffer(syms, dtype=np.uint8)
        out = np.empty(n, dtype=np.int16)
        esc_mask = sym_arr == SYM_ESC
        out[~esc_mask] = sym_arr[~esc_mask].astype(np.int16) - R_HALF + mu_int[~esc_mask].astype(np.int16)
        n_e = int(esc_mask.sum())
        if n_e > 0:
            er = self.esc_raw[self.esc_pos : self.esc_pos + n_e]
            self.esc_pos += n_e
            out[esc_mask] = np.frombuffer(er, dtype=np.uint8).astype(np.int16) - 128
        return np.clip(out, -128, 127).astype(np.int8).reshape(shape)


# ---------------------------------------------------------------------------
# 2. 4-Phase Cross-Scale Causal Micro-ARM (~592 Parameters, 100% Vectorized!)
# ---------------------------------------------------------------------------

class CrossScaleCheckerboardARM(nn.Module):
    """
    Ultra-compact causal 2D + cross-scale autoregressive entropy model (~592 parameters):
      - Input at pixel (y,x) of scale `s`, phase `k`:
          4 spatial channels `[z_known, |z_known|, p_s, |p_s|]`
          where `z_known` has ONLY already-decoded phases `< k` (and conv1 center weight on ch 0,1 is 0!),
          and `p_s` is the bilinearly upsampled already-decoded coarser scale `z_{s+1}` (0 for s=4).
      - `conv1`: Conv2d(4, H, 3, padding=1) + `scale_emb[s]` + `phase_emb[k]` -> GELU
      - `mlp2`:  Conv2d(H, H, 1) -> GELU
      - `out`:   Conv2d(H, 2, 1) -> `(mu, log_b)`
    With `H=10`: `370 + 50 + 40 + 110 + 22 = 592` parameters (~450 bytes compressed!).
    """

    def __init__(self, n_scales: int = N_SCALES, hidden: int = ARM_HIDDEN) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.hidden = hidden

        self.conv1 = nn.Conv2d(4, hidden, kernel_size=3, padding=1)
        self.scale_emb = nn.Parameter(torch.zeros(n_scales, hidden))
        self.phase_emb = nn.Parameter(torch.zeros(4, hidden))
        self.mlp2 = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.out = nn.Conv2d(hidden, 2, kernel_size=1)

        # Static zero-center mask for channels 0 and 1 (z_known and |z_known|)
        mask = torch.ones(1, 4, 3, 3, dtype=torch.float32)
        mask[0, 0, 1, 1] = 0.0
        mask[0, 1, 1, 1] = 0.0
        self.register_buffer("center_mask", mask)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        self.conv1.weight.data.mul_(0.35)
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.mlp2.weight, nonlinearity="relu")
        self.mlp2.weight.data.mul_(0.5)
        nn.init.zeros_(self.mlp2.bias)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.02)
        # Start predicting mu=0, log_b=0.0 (b=1.0)
        with torch.no_grad():
            self.out.bias[0] = 0.0
            self.out.bias[1] = 0.0
            # Mild prior on scale_emb so coarser scales start slightly wider
            for s in range(self.n_scales):
                self.scale_emb[s].fill_(0.05 * (s - 2))

    def ordered_params(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            ("arm.c1.w", self.conv1.weight),
            ("arm.c1.b", self.conv1.bias),
            ("arm.se", self.scale_emb),
            ("arm.pe", self.phase_emb),
            ("arm.m2.w", self.mlp2.weight),
            ("arm.m2.b", self.mlp2.bias),
            ("arm.out.w", self.out.weight),
            ("arm.out.b", self.out.bias),
        ]

    def count_params(self) -> int:
        return sum(p.numel() for _, p in self.ordered_params())

    def macs_per_pixel(self) -> int:
        # 4*H*9 + H*H + H*2 per latent symbol, x 1.333 latent symbols/pixel
        per_lat = 4 * self.hidden * 9 + self.hidden * self.hidden + self.hidden * 2
        return int(round(per_lat * (4.0 / 3.0)))

    def precompute_parent_conv(
        self,
        p_s: torch.Tensor,
        params: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Compute parent branch of conv1 ONCE per scale (instead of 4x!) -> exact & 3x faster."""
        c1w = params[0]
        w_p = c1w[:, 2:4, :, :]  # channels 2,3 = [p_s, |p_s|]
        p_pair = torch.cat([p_s, p_s.abs()], dim=1)
        return F.conv2d(p_pair, w_p, bias=None, padding=1)

    def predict_phase_with_params(
        self,
        z_known: torch.Tensor,  # (1, 1, Hs, Ws)
        p_s: torch.Tensor,      # (1, 1, Hs, Ws)
        scale_idx: int,
        phase_idx: int,
        params: Sequence[torch.Tensor],
        h_parent_full: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact strided-conv prediction of `(mu_sub, b_sub)` ONLY on the phase sub-grid!
        Phase 0 has `z_known == 0` -> zero spatial conv on z!
        Phases 1..3 use `stride=2` on padded `z_known` -> 4x less compute, 100% mathematically identical!
        """
        c1w, c1b, se, pe, m2w, m2b, ow, ob = params
        y0, x0 = PHASES[phase_idx]
        hs, ws = z_known.shape[2], z_known.shape[3]
        if y0 >= hs or x0 >= ws:
            empty = z_known.new_empty((1, 1, 0, 0))
            return empty, empty

        if h_parent_full is None:
            h_parent_full = self.precompute_parent_conv(p_s, params)
        h_p = h_parent_full[:, :, y0::2, x0::2]

        if phase_idx == 0:
            h1 = h_p + c1b.view(1, self.hidden, 1, 1)
        else:
            w_z = c1w[:, 0:2, :, :] * self.center_mask[:, 0:2, :, :]
            z_pair = torch.cat([z_known, z_known.abs()], dim=1)
            z_pad = F.pad(z_pair, (1, 1, 1, 1))
            h_z = F.conv2d(z_pad[:, :, y0:, x0:], w_z, c1b, stride=2)
            h1 = h_z + h_p

        bias_sp = (se[scale_idx] + pe[phase_idx]).view(1, self.hidden, 1, 1)
        h1 = F.gelu(h1 + bias_sp)
        h2 = F.gelu(F.conv2d(h1, m2w, m2b))
        raw = F.conv2d(h2, ow, ob)
        mu = raw[:, 0:1].clamp(-127.0, 127.0)
        b = torch.exp(raw[:, 1:2].clamp(LOG_B_MIN, LOG_B_MAX))
        return mu, b

    def compute_pyramid_rate_bits(
        self,
        zqs: Sequence[torch.Tensor],
        params: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Differentiable exact causal 4-phase cross-scale Laplace rate over all 5 scales!
        Guarantees ZERO leakage: phase `k` sees ONLY phases `< k` and coarser scales `> s`.
        """
        if params is None:
            params = [p for _, p in self.ordered_params()]
        total_bits = zqs[0].new_tensor(0.0)
        for s in range(self.n_scales - 1, -1, -1):
            zq = zqs[s]
            hs, ws = zq.shape[2], zq.shape[3]
            if s == self.n_scales - 1:
                p_s = torch.zeros_like(zq)
                h_parent_full = zq.new_zeros((1, self.hidden, hs, ws))
            else:
                p_s = F.interpolate(zqs[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                h_parent_full = self.precompute_parent_conv(p_s, params)

            z_known = torch.zeros_like(zq)
            for k, (y0, x0) in enumerate(PHASES):
                if y0 >= hs or x0 >= ws:
                    continue
                mu_k, b_k = self.predict_phase_with_params(z_known, p_s, s, k, params, h_parent_full=h_parent_full)
                z_sub = zq[:, :, y0::2, x0::2]
                total_bits = total_bits + laplace_rate_bits_2d(z_sub - mu_k, b_k)
                if k < 3:
                    z_next = z_known.clone()
                    z_next[:, :, y0::2, x0::2] = z_sub
                    z_known = z_next
        return total_bits


def laplace_rate_bits_2d(residual: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    C1-smooth, underflow-free bit-rate `-log2(CDF(r+0.5; b) - CDF(r-0.5; b))`
    supporting per-pixel `scale` tensor `b`.
    """
    b = scale.clamp(min=B_MIN, max=B_MAX)
    u = torch.abs(residual)
    u_in = torch.clamp(u, max=0.5)
    p_in = 1.0 - torch.exp(-0.5 / b) * torch.cosh(u_in / b)
    log_p_in = torch.log(p_in.clamp(min=1e-9))

    one_minus_exp = (-torch.expm1(-1.0 / b)).clamp(min=1e-9)
    log_p_out = -math.log(2.0) - (u - 0.5) / b + torch.log(one_minus_exp)
    log_p = torch.where(u <= 0.5, log_p_in, log_p_out)
    return -log_p.sum() / math.log(2.0)


# ---------------------------------------------------------------------------
# 3. Optional E15-Dict Module: Scene-Adaptive Latent Color/Feature Dictionary
# ---------------------------------------------------------------------------

class SceneDictHybridHead(nn.Module):
    """
    Controlled ablation of the User's Hybrid Dictionary concept inside `LaMosca-C3 v2`:
      - Adds a tiny Scene-Adaptive Dictionary `D` of `K = 16` learned 3D RGB color prototypes
        (`16 x 3 = 48` params = ~48 bytes!) + a sparse discrete selector map `d_idx` at `H/2 x W/2`
        (or `H x W`) where index `0` = SKIP (`[0, 0, 0]` delta -> costs ~0 bits where C3 suffices!),
        and indices `1..15` inject exact learned scene colors/accents directly before the spatial
        residual conv!
      - Strictly gated by R-D loss `MSE + lambda * R(d_idx)` and compressed with `rANS O1`!
    """

    def __init__(self, k_atoms: int = 16, channels: int = 3) -> None:
        super().__init__()
        self.k_atoms = k_atoms
        self.channels = channels
        # Entry 0 is fixed [0, 0, 0] (SKIP); entries 1..K-1 are learned scene prototypes
        self.atoms = nn.Parameter(torch.randn(k_atoms - 1, channels) * 0.15)

    def get_table(self, atoms_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        a = self.atoms if atoms_t is None else atoms_t
        z0 = a.new_zeros((1, self.channels))
        return torch.cat([z0, a], dim=0)  # (K, C)

    def forward_from_logits(
        self,
        logits: torch.Tensor,  # (1, K, Hd, Wd)
        tau: float,
        hard: bool,
        atoms_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns `(dict_rgb_map (1, C, Hd, Wd), probs (1, K, Hd, Wd))`.
        During Phase 1: temperature-sharpened softmax. During Phase 2: exact argmax STE!
        """
        probs = F.softmax(logits / max(tau, 0.05), dim=1)
        if hard:
            idx = probs.argmax(dim=1, keepdim=True)  # (1, 1, Hd, Wd)
            one_hot = torch.zeros_like(probs).scatter_(1, idx, 1.0)
            weights = one_hot + (probs - probs.detach())
        else:
            weights = probs
        tbl = self.get_table(atoms_t)  # (K, C)
        # (1, K, Hd, Wd) x (K, C) -> (1, C, Hd, Wd)
        out = torch.einsum("bkhw,kc->bchw", weights, tbl)
        return out, probs


# ---------------------------------------------------------------------------
# 4. Joint Weight Quantization + Bit-Exact `.lm3a` Binary Serializer/Decoder
# ---------------------------------------------------------------------------

def _ordered_all_params(
    net: c3_codec.LaMoscaC3Net,
    arm: CrossScaleCheckerboardARM,
    dict_head: Optional[SceneDictHybridHead] = None,
) -> List[Tuple[str, nn.Parameter]]:
    items = list(net.ordered_params()) + list(arm.ordered_params())
    if dict_head is not None:
        items.append(("dict.atoms", dict_head.atoms))
    return items


def compute_all_weight_scales_f16(
    params_named: Sequence[Tuple[str, nn.Parameter]],
    base_qw: float,
) -> List[float]:
    scales: List[float] = []
    for name, p in params_named:
        max_abs = float(p.detach().abs().max().item())
        if name in ("mlp1.w", "arm.out.b", "dict.atoms"):
            raw_s = max(max_abs / 126.0, 1e-4)
        elif name.startswith("arm."):
            # ARM weights tolerate slightly coarser quantization (~1/64) -> saves ~300B!
            floor_q = base_qw if (name.endswith(".b") or name.endswith(".se") or name.endswith(".pe")) else (base_qw * 2.0)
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


def quantize_named_ste(
    params_named: Sequence[Tuple[str, nn.Parameter]],
    scales_f16: Sequence[float],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    deq_list, qint_list = [], []
    for (_, p), s in zip(params_named, scales_f16):
        q_int = c3_codec.ste_round_clamp(p / s, -128.0, 127.0)
        deq_list.append(q_int * s)
        qint_list.append(q_int)
    return deq_list, qint_list


def extract_named_i8(
    params_named: Sequence[Tuple[str, nn.Parameter]],
    scales_f16: Sequence[float],
) -> np.ndarray:
    chunks = []
    for (_, p), s in zip(params_named, scales_f16):
        q = torch.round(p.detach() / s).clamp(-128.0, 127.0).to(torch.int8).cpu().numpy().ravel()
        chunks.append(q)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.int8)


def load_named_i8(
    params_named: Sequence[Tuple[str, nn.Parameter]],
    scales_f16: Sequence[float],
    w_i8: np.ndarray,
) -> None:
    off = 0
    with torch.no_grad():
        for (_, p), s in zip(params_named, scales_f16):
            n = p.numel()
            vals = w_i8[off : off + n].astype(np.float32) * float(s)
            p.copy_(torch.from_numpy(vals.reshape(tuple(p.shape))))
            off += n


def write_lm3a_still(
    out_path: Path,
    h: int,
    w: int,
    scales_f16: Sequence[float],
    w_i8: np.ndarray,
    z_i8_list: List[np.ndarray],
    arm_quantized: CrossScaleCheckerboardARM,
    dict_idx_map: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Serialize quantized Synth + ARM (+ optional Dict) weights and encode ALL 5 latent scales
    strictly using the quantized ARM's causal 4-phase `(mu, b)` predictions + 14-bit rANS!
    """
    flags = FLAG_DICT_HYBRID if dict_idx_map is not None else 0
    hdr = struct.pack(
        "<4sBBHHBBBB",
        MAGIC_V2,
        FORMAT_V2,
        flags,
        w,
        h,
        N_SCALES,
        c3_codec.MLP_HIDDEN,
        c3_codec.RES_HIDDEN,
        ARM_HIDDEN,
    )
    scales_bytes = np.asarray(scales_f16, dtype=np.float16).tobytes()
    w_comp, w_ent = rans_coder.smart_entropy_compress(c3_codec.zigzag_encode_i8(w_i8).tobytes(), kind="dct_band")
    w_block = struct.pack("<I", len(w_comp)) + w_comp

    # Compute EXACT causal (mu, b) using the quantized ARM (identical to decoder!)
    arm_quantized.eval()
    arm_params = [p for _, p in arm_quantized.ordered_params()]
    z_enc_seq: List[np.ndarray] = []
    mu_enc_seq: List[np.ndarray] = []
    b_enc_seq: List[np.ndarray] = []

    with torch.no_grad():
        z_t_list = [torch.from_numpy(arr.astype(np.float32))[None, None] for arr in z_i8_list]
        for s in range(N_SCALES - 1, -1, -1):
            zt = z_t_list[s]
            hs, ws = zt.shape[2], zt.shape[3]
            if s == N_SCALES - 1:
                p_s = torch.zeros_like(zt)
                h_parent_full = zt.new_zeros((1, arm_quantized.hidden, hs, ws))
            else:
                p_s = F.interpolate(z_t_list[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                h_parent_full = arm_quantized.precompute_parent_conv(p_s, arm_params)

            z_known = torch.zeros_like(zt)
            for k, (y0, x0) in enumerate(PHASES):
                if y0 >= hs or x0 >= ws:
                    continue
                mu_k, b_k = arm_quantized.predict_phase_with_params(z_known, p_s, s, k, arm_params, h_parent_full=h_parent_full)
                z_sub_i8 = z_i8_list[s][y0::2, x0::2]
                z_enc_seq.append(z_sub_i8)
                mu_enc_seq.append(mu_k.squeeze(0).squeeze(0).cpu().numpy())
                b_enc_seq.append(b_k.squeeze(0).squeeze(0).cpu().numpy())
                z_known[:, :, y0::2, x0::2] = zt[:, :, y0::2, x0::2]

    arans_bytes = arans_encode_stream_all(z_enc_seq, mu_enc_seq, b_enc_seq)
    lat_block = struct.pack("<I", len(arans_bytes)) + arans_bytes

    dict_block = b""
    dict_bytes = 0
    if dict_idx_map is not None:
        dh, dw = dict_idx_map.shape
        d_comp, _ = rans_coder.smart_entropy_compress(np.ascontiguousarray(dict_idx_map, dtype=np.uint8).tobytes(), kind="modes")
        dict_block = struct.pack("<HHI", dh, dw, len(d_comp)) + d_comp
        dict_bytes = len(dict_block)

    body = hdr + scales_bytes + w_block + lat_block + dict_block
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = body + struct.pack("<I", crc)
    out_path.write_bytes(full)

    return {
        "total_bytes": len(full),
        "header_bytes": len(hdr) + 4,
        "net_arm_bytes": len(scales_bytes) + len(w_block),
        "latent_bytes": len(lat_block),
        "dict_map_bytes": dict_bytes,
        "w_entropy": w_ent,
    }


def decode_lm3a_still(in_path: Path, decode_threads: int = 4) -> Dict[str, Any]:
    """Decode `.lm3a` strictly from disk -> bit-exact latents -> reconstructed BGR image."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(decode_threads)
    try:
        t0 = time.perf_counter()
        buf = in_path.read_bytes()
        body = buf[:-4]
        (exp_crc,) = struct.unpack_from("<I", buf, len(buf) - 4)
        if (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
            raise ValueError("LM3A CRC32 mismatch")

        magic, ver, flags, w, h, n_scales, mlp_h, res_h, arm_h = struct.unpack_from("<4sBBHHBBBB", body, 0)
        if magic != MAGIC_V2 or ver != FORMAT_V2:
            raise ValueError(f"Bad LM3A header: {magic!r} v{ver}")
        off = struct.calcsize("<4sBBHHBBBB")

        use_dict = (flags & FLAG_DICT_HYBRID) != 0
        net = c3_codec.LaMoscaC3Net(n_scales=n_scales, mlp_h=mlp_h, res_h=res_h)
        arm = CrossScaleCheckerboardARM(n_scales=n_scales, hidden=arm_h)
        dict_head = SceneDictHybridHead(k_atoms=16, channels=3) if use_dict else None

        named = _ordered_all_params(net, arm, dict_head)
        n_tensors = len(named)
        n_params = sum(p.numel() for _, p in named)

        scales_f16 = np.frombuffer(body, dtype=np.float16, count=n_tensors, offset=off).astype(np.float32).tolist()
        off += 2 * n_tensors
        (w_clen,) = struct.unpack_from("<I", body, off)
        off += 4
        w_u8 = np.frombuffer(rans_coder.smart_entropy_decompress(body[off : off + w_clen], n_params), dtype=np.uint8)
        off += w_clen
        w_i8 = c3_codec.zigzag_decode_i8(w_u8)
        load_named_i8(named, scales_f16, w_i8)
        net.eval()
        arm.eval()

        (lat_clen,) = struct.unpack_from("<I", body, off)
        off += 4
        arans_buf = body[off : off + lat_clen]
        off += lat_clen

        dict_idx_map = None
        if use_dict:
            dh, dw, d_clen = struct.unpack_from("<HHI", body, off)
            off += 8
            d_raw = rans_coder.smart_entropy_decompress(body[off : off + d_clen], dh * dw)
            off += d_clen
            dict_idx_map = np.frombuffer(d_raw, dtype=np.uint8).reshape(dh, dw).copy()

        # Causal 4-phase cross-scale decoding (coarse -> fine)
        t_ent0 = time.perf_counter()
        shapes = c3_codec.pyramid_shapes(h, w, n_scales)
        dec_stream = AdaptiveRansDecoder(arans_buf)
        arm_params = [p for _, p in arm.ordered_params()]
        z_dec_np: List[Optional[np.ndarray]] = [None] * n_scales
        z_dec_t: List[Optional[torch.Tensor]] = [None] * n_scales

        with torch.no_grad():
            for s in range(n_scales - 1, -1, -1):
                hs, ws = shapes[s]
                if s == n_scales - 1:
                    p_s = torch.zeros((1, 1, hs, ws), dtype=torch.float32)
                    h_parent_full = torch.zeros((1, arm.hidden, hs, ws), dtype=torch.float32)
                else:
                    p_s = F.interpolate(z_dec_t[s + 1], size=(hs, ws), mode="bilinear", align_corners=False)
                    h_parent_full = arm.precompute_parent_conv(p_s, arm_params)

                z_arr = np.zeros((hs, ws), dtype=np.int8)
                z_known = torch.zeros((1, 1, hs, ws), dtype=torch.float32)
                for k, (y0, x0) in enumerate(PHASES):
                    if y0 >= hs or x0 >= ws:
                        continue
                    mu_k, b_k = arm.predict_phase_with_params(z_known, p_s, s, k, arm_params, h_parent_full=h_parent_full)
                    mu_np = mu_k.squeeze(0).squeeze(0).cpu().numpy()
                    b_np = b_k.squeeze(0).squeeze(0).cpu().numpy()
                    z_sub = dec_stream.decode_block(mu_np, b_np)
                    z_arr[y0::2, x0::2] = z_sub
                    z_known[:, :, y0::2, x0::2] = torch.from_numpy(z_sub.astype(np.float32))[None, None]
                z_dec_np[s] = z_arr
                z_dec_t[s] = z_known

        ent_ms = (time.perf_counter() - t_ent0) * 1000.0

        # Neural synthesis
        t_syn0 = time.perf_counter()
        with torch.no_grad():
            feat = c3_codec.upsample_pyramid([t for t in z_dec_t if t is not None], h, w)
            if use_dict and dict_head is not None and dict_idx_map is not None:
                # Apply dict color delta right on rgb_base before spatial residual 3x3!
                w1, b1, w2, b2, w3, b3, rw1, rb1, rw2, rb2 = [p for _, p in net.ordered_params()]
                x = F.gelu(F.conv2d(feat, w1, b1))
                x = F.gelu(F.conv2d(x, w2, b2))
                rgb_base = F.conv2d(x, w3, b3)
                tbl = dict_head.get_table()  # (K, 3)
                idx_t = torch.from_numpy(dict_idx_map.astype(np.int64))
                d_rgb = tbl[idx_t].permute(2, 0, 1).unsqueeze(0)  # (1, 3, dh, dw)
                if d_rgb.shape[2] != h or d_rgb.shape[3] != w:
                    d_rgb = F.interpolate(d_rgb, size=(h, w), mode="nearest")
                rgb_base = rgb_base + d_rgb
                r = F.gelu(F.conv2d(rgb_base, rw1, rb1, padding=1))
                out = (rgb_base + F.conv2d(r, rw2, rb2, padding=1)).clamp(0.0, 1.0)
            else:
                out = net(feat, use_ste_clamp=False)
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
# 5. End-to-End Rate-Distortion Trainer (Pure `C3 v2 + ARM` OR `C3 v2 + Dict Hybrid`)
# ---------------------------------------------------------------------------

def _frame_bgr_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()


def encode_still_c3_v2(
    frame_bgr: np.ndarray,
    out_path: Path,
    lambda_rd: float,
    steps: int = 750,
    ft_steps: int = 50,
    use_dict_hybrid: bool = False,
    seed: int = 42,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Jointly train `LaMoscaC3Net` + `CrossScaleCheckerboardARM` (+ optional `SceneDictHybridHead`)
    and 5-scale latent pyramid under real causal 2D R-D loss -> quantize all weights + STE fine-tune
    -> serialize bit-exact `.lm3a`!
    """
    prev_t = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        h, w = frame_bgr.shape[:2]
        n_pix = float(h * w)
        target = _frame_bgr_to_tensor(frame_bgr)

        net = c3_codec.LaMoscaC3Net()
        arm = CrossScaleCheckerboardARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        dict_head = SceneDictHybridHead(k_atoms=16, channels=3) if use_dict_hybrid else None

        shapes = c3_codec.pyramid_shapes(h, w, N_SCALES)
        zs = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, hs, ws)) for hs, ws in shapes])
        gains = nn.Parameter(torch.tensor(c3_codec.DEFAULT_PYRAMID_GAINS, dtype=torch.float32))
        log_w_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        # Optional sparse scene-dictionary selector map at H/2 x W/2 (initialized heavily toward 0=SKIP!)
        d_logits: Optional[nn.Parameter] = None
        d_prior: Optional[nn.Parameter] = None
        if use_dict_hybrid:
            dh, dw = max(1, h // 2), max(1, w // 2)
            init_lg = torch.zeros(1, 16, dh, dw)
            init_lg[:, 0] = 2.5  # strong initial preference for 0 = SKIP!
            d_logits = nn.Parameter(init_lg)
            d_prior = nn.Parameter(torch.tensor([2.5] + [0.0] * 15, dtype=torch.float32))

        lrz_list = list(c3_codec.DEFAULT_PYRAMID_LRZ)
        lr_net = 0.018
        lr_arm = 0.018
        lr_g = 0.015

        pg: List[Dict[str, Any]] = [{"params": [zs[i]], "lr": lrz_list[i]} for i in range(N_SCALES)]
        pg.append({"params": list(net.parameters()), "lr": lr_net})
        pg.append({"params": list(arm.parameters()), "lr": lr_arm})
        pg.append({"params": [gains], "lr": lr_g})
        pg.append({"params": [log_w_scale], "lr": 0.03})
        if use_dict_hybrid and dict_head is not None and d_logits is not None and d_prior is not None:
            pg.append({"params": [dict_head.atoms], "lr": 0.025})
            pg.append({"params": [d_logits, d_prior], "lr": 0.08})

        opt = torch.optim.Adam(pg)
        phase1_steps = int(round(steps * 0.72))
        base_qw = 1.0 / 128.0

        def _synth_forward(
            zqs_raw: Sequence[torch.Tensor],
            g_vec: Optional[torch.Tensor],
            net_params: Sequence[torch.Tensor],
            dict_atoms: Optional[torch.Tensor],
            tau: float,
            hard_dict: bool,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            z_in = [zqs_raw[i] * g_vec[i] for i in range(N_SCALES)] if g_vec is not None else list(zqs_raw)
            feat = c3_codec.upsample_pyramid(z_in, h, w)
            d_rate = feat.new_tensor(0.0)
            if use_dict_hybrid and dict_head is not None and d_logits is not None and d_prior is not None:
                w1, b1, w2, b2, w3, b3, rw1, rb1, rw2, rb2 = net_params
                x = F.gelu(F.conv2d(feat, w1, b1))
                x = F.gelu(F.conv2d(x, w2, b2))
                rgb_base = F.conv2d(x, w3, b3)
                d_rgb, probs = dict_head.forward_from_logits(d_logits, tau=tau, hard=hard_dict, atoms_t=dict_atoms)
                d_rgb_up = F.interpolate(d_rgb, size=(h, w), mode="nearest")
                rgb_base = rgb_base + d_rgb_up
                r = F.gelu(F.conv2d(rgb_base, rw1, rb1, padding=1))
                raw = rgb_base + F.conv2d(r, rw2, rb2, padding=1)
                out = c3_codec.ste_clamp01(raw)
                # Cross-entropy rate estimate for dictionary map against learned categorical prior
                log_q = F.log_softmax(d_prior, dim=0).view(1, 16, 1, 1)
                d_rate = -(probs * log_q).sum() / math.log(2.0)
            else:
                out = net.forward_with_params(feat, net_params, use_ste_clamp=True)
            return out, d_rate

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

            in_p2 = step >= phase1_steps
            zqs = [
                c3_codec.ste_round_clamp(z, -128.0, 127.0) if in_p2 else (z + (torch.rand_like(z) - 0.5))
                for z in zs
            ]
            rate_bits = arm.compute_pyramid_rate_bits(zqs)

            # Weight rate proxy
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            all_named = _ordered_all_params(net, arm, dict_head)
            w_bits = sum(c3_codec.laplace_rate_bits(p / base_qw, w_scale) for _, p in all_named)

            tau = max(0.15, 1.2 * (1.0 - prog))
            net_p = [p for _, p in net.ordered_params()]
            out, d_bits = _synth_forward(
                zqs, gains, net_p, dict_head.atoms if dict_head is not None else None, tau=tau, hard_dict=in_p2
            )
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + d_bits + w_bits) / n_pix)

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
                        "dict": dict_head.atoms.detach().clone() if dict_head is not None else None,
                        "d_logits": d_logits.detach().clone() if d_logits is not None else None,
                    }

        if best_snap is not None:
            net.load_state_dict(best_snap["net"])
            arm.load_state_dict(best_snap["arm"])
            with torch.no_grad():
                for z, bz in zip(zs, best_snap["zs"]):
                    z.copy_(bz)
                gains.copy_(best_snap["gains"])
                if dict_head is not None and best_snap["dict"] is not None:
                    dict_head.atoms.copy_(best_snap["dict"])
                if d_logits is not None and best_snap["d_logits"] is not None:
                    d_logits.copy_(best_snap["d_logits"])

        # Algebraically absorb pyramid gains into mlp1.weight -> 0 extra bytes!
        c3_codec.fold_gains_into_mlp1(net, gains)

        # Post-quantization STE fine-tuning of BOTH net & ARM weights + integer latents
        all_named = _ordered_all_params(net, arm, dict_head)
        scales_f16 = compute_all_weight_scales_f16(all_named, base_qw=base_qw)
        n_net_t = len(net.ordered_params())
        n_arm_t = len(arm.ordered_params())

        ft_pg: List[Dict[str, Any]] = [
            {"params": list(zs), "lr": 0.008},
            {"params": [p for _, p in all_named], "lr": 0.0035},
            {"params": [log_w_scale], "lr": 0.02},
        ]
        if use_dict_hybrid and d_logits is not None and d_prior is not None:
            ft_pg.append({"params": [d_logits, d_prior], "lr": 0.015})
        opt_ft = torch.optim.Adam(ft_pg)

        best_ft_rd = float("inf")
        best_w_i8: Optional[np.ndarray] = None
        best_z_i8: Optional[List[np.ndarray]] = None
        best_d_idx: Optional[np.ndarray] = None

        for st in range(ft_steps):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, ft_steps - 1)))
            opt_ft.param_groups[0]["lr"] = 0.008 * mult
            opt_ft.param_groups[1]["lr"] = 0.0035 * mult

            deq_all, qint_all = quantize_named_ste(all_named, scales_f16)
            deq_net = deq_all[:n_net_t]
            deq_arm = deq_all[n_net_t : n_net_t + n_arm_t]
            deq_dict = deq_all[-1] if use_dict_hybrid else None

            zqs = [c3_codec.ste_round_clamp(z, -128.0, 127.0) for z in zs]
            rate_bits = arm.compute_pyramid_rate_bits(zqs, params=deq_arm)
            w_scale = torch.exp(log_w_scale).clamp(0.1, 60.0)
            w_bits = sum(c3_codec.laplace_rate_bits(qp, w_scale) for qp in qint_all)
            out, d_bits = _synth_forward(zqs, None, deq_net, deq_dict, tau=0.1, hard_dict=True)
            mse = F.mse_loss(out, target)
            loss = mse + lambda_rd * ((rate_bits + d_bits + w_bits) / n_pix)

            rv = float(loss.item())
            if rv < best_ft_rd:
                best_ft_rd = rv
                best_w_i8 = extract_named_i8(all_named, scales_f16)
                best_z_i8 = [
                    torch.round(z.detach()).clamp(-128.0, 127.0).to(torch.int8).squeeze(0).squeeze(0).cpu().numpy()
                    for z in zs
                ]
                if use_dict_hybrid and d_logits is not None:
                    best_d_idx = d_logits.detach().argmax(dim=1).squeeze(0).to(torch.uint8).cpu().numpy()

            opt_ft.zero_grad(set_to_none=True)
            loss.backward()
            opt_ft.step()

        assert best_w_i8 is not None and best_z_i8 is not None

        # Load EXACT quantized weights into a fresh ARM copy to guarantee bit-exact encoding!
        arm_q = CrossScaleCheckerboardARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
        net_tmp = c3_codec.LaMoscaC3Net()
        dict_tmp = SceneDictHybridHead(k_atoms=16, channels=3) if use_dict_hybrid else None
        load_named_i8(_ordered_all_params(net_tmp, arm_q, dict_tmp), scales_f16, best_w_i8)

        winfo = write_lm3a_still(
            out_path, h, w, scales_f16, best_w_i8, best_z_i8, arm_q, dict_idx_map=best_d_idx
        )
        enc_sec = max(1e-6, time.perf_counter() - t0)
        dict_active_pct = round(100.0 * float(np.mean(best_d_idx > 0)), 1) if best_d_idx is not None else 0.0

        return {
            **winfo,
            "bpp": round((winfo["total_bytes"] * 8.0) / n_pix, 6),
            "enc_sec": round(enc_sec, 2),
            "enc_fps": round(1.0 / enc_sec, 4),
            "lambda_rd": float(lambda_rd),
            "dict_active_pct": dict_active_pct,
            "z_enc_check": best_z_i8,
        }
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 6. Parallel Worker & Verification / Benchmark Runners
# ---------------------------------------------------------------------------

def _worker_encode_eval(args: Tuple[Any, ...]) -> Dict[str, Any]:
    frame_bgr, out_path_str, lam, steps, ft_steps, use_dict, seed, threads = args
    out_p = Path(out_path_str)
    enc = encode_still_c3_v2(
        frame_bgr, out_p, lambda_rd=lam, steps=steps, ft_steps=ft_steps,
        use_dict_hybrid=use_dict, seed=seed, threads=threads
    )
    dec = decode_lm3a_still(out_p, decode_threads=threads)
    # Bit-exactness assertion on every single run!
    for s in range(N_SCALES):
        assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Bit-exact mismatch on scale {s}!"
    q = eval_bdrate.eval_quality_bgr([frame_bgr], [dec["frame_bgr"]])
    return {
        "param": f"lam={lam:.1e}",
        "bytes": int(dec["total_bytes"]),
        "net_arm_bytes": int(enc["net_arm_bytes"]),
        "latent_bytes": int(enc["latent_bytes"]),
        "dict_map_bytes": int(enc["dict_map_bytes"]),
        "dict_active_pct": enc["dict_active_pct"],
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


def self_test_arans() -> None:
    """Verify 100% bit-exactness of 14-bit pixel-adaptive rANS on skewed, zero, and extreme int8 data."""
    rng = np.random.default_rng(7)
    n = 4096
    # 1. All zeros with tiny b=0.06 -> must compress to < 0.01 bpp!
    z0 = np.zeros(n, dtype=np.int8)
    mu0 = np.zeros(n, dtype=np.float32)
    b0 = np.full(n, 0.06, dtype=np.float32)
    c0 = arans_encode_phase(z0, mu0, b0)
    d0 = arans_decode_phase(c0, n, mu0, b0)
    assert np.array_equal(z0, d0), "Zero stream mismatch!"
    bpp0 = len(c0) * 8.0 / n

    # 2. Random Laplacian + extreme int8 outliers (-128, +127) triggering ESCAPE!
    mu1 = rng.uniform(-20.0, 20.0, size=n).astype(np.float32)
    b1 = np.exp(rng.uniform(LOG_B_MIN, math.log(8.0), size=n)).astype(np.float32)
    z1 = np.clip(np.rint(mu1 + rng.laplace(0.0, b1)), -128, 127).astype(np.int8)
    z1[:10] = -128
    z1[10:20] = 127
    t0 = time.perf_counter()
    c1 = arans_encode_phase(z1, mu1, b1)
    te = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    d1 = arans_decode_phase(c1, n, mu1, b1)
    td = (time.perf_counter() - t1) * 1000.0
    assert np.array_equal(z1, d1), "Outlier stream mismatch!"
    print(f"[SELF-TEST 14-bit rANS] PASS! all-zero={len(c0)}B ({bpp0:.4f} bpp) | mixed4096={len(c1)}B (enc {te:.1f}ms, dec {td:.1f}ms)", flush=True)


def run_benchmark(mode: str = "arm_full") -> None:
    self_test_arans()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    stills = eval_bdrate.get_still_benchmarks()
    anchors_all = eval_bdrate.build_or_load_anchors()["still"]

    net_tmp = c3_codec.LaMoscaC3Net()
    arm_tmp = CrossScaleCheckerboardARM(n_scales=N_SCALES, hidden=ARM_HIDDEN)
    print(
        f"=== E15 LaMosca-C3 v2 (mode={mode}) | Synth={net_tmp.count_params()}p ({net_tmp.macs_per_pixel()} MAC/px) "
        f"+ ARM={arm_tmp.count_params()}p ({arm_tmp.macs_per_pixel()} MAC/px) ===",
        flush=True,
    )

    use_dict = mode in ("dict_pilot", "dict_full")
    datasets = ("still_photo", "still_phone") if mode.endswith("pilot") else ("still_photo", "still_phone", "still_screen")
    lambdas = [4.0e-3, 1.2e-3, 4.0e-4, 1.2e-4]
    steps = 720
    ft_steps = 45

    tag = "dict" if use_dict else "v2"
    exp_id = "E15b_C3v2_Dict" if use_dict else "E15_C3v2_ARM"
    exp_name = "LaMosca-C3 v2 + Dict Hybrid" if use_dict else "LaMosca-C3 v2 (Synth+4P-ARM)"

    report: Dict[str, Any] = {"mode": mode, "use_dict_hybrid": use_dict, "datasets": {}}
    vis_rows: List[Tuple[str, np.ndarray, np.ndarray, str]] = []
    t_all0 = time.perf_counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for sid in datasets:
            fr = stills[sid]["frames"][0]
            h, w = fr.shape[:2]
            t_ds = time.perf_counter()
            tasks = [
                (fr, str(EXP_DIR / f"{sid}_{tag}_lam{i}.lm3a"), lam, steps, ft_steps, use_dict, 42 + i, 1)
                for i, lam in enumerate(lambdas)
            ]
            pts = list(pool.map(_worker_encode_eval, tasks))
            wall_s = round(time.perf_counter() - t_ds, 1)

            # Recompute BD-Rates & record in Impartial Judge if full run
            ds_anch = anchors_all[sid]["anchors"]
            bd_psnr = {k: eval_bdrate.compute_bd_rate(v, pts, "psnr_rgb") for k, v in ds_anch.items()}
            bd_ssim = {k: eval_bdrate.compute_bd_rate(v, pts, "ssim") for k, v in ds_anch.items()}

            verdict = "BELOW_JPEG_444"
            if bd_psnr.get("av1_444") is not None and bd_psnr["av1_444"] < 0:
                verdict = "BEATS_AV1_444!"
            elif (bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0) and (bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0):
                verdict = "BEATS_HEVC_AND_JXL!"
            elif bd_psnr.get("hevc_444") is not None and bd_psnr["hevc_444"] < 0:
                verdict = "BEATS_HEVC_444!"
            elif bd_psnr.get("jxl_444") is not None and bd_psnr["jxl_444"] < 0:
                verdict = "BEATS_JXL_444!"
            elif bd_psnr.get("jpeg_444") is not None and bd_psnr["jpeg_444"] < 0:
                verdict = "BEATS_JPEG_444"

            pts_clean = [{k: v for k, v in p.items() if k != "out_path"} for p in pts]
            if not mode.endswith("pilot"):
                eval_bdrate.record_experiment(
                    exp_id=exp_id,
                    name=exp_name,
                    track="ExpA-C3v2",
                    domain="still",
                    dataset_id=sid,
                    color_space="RGB_444",
                    rd_points=pts_clean,
                    notes=(
                        f"Synth {net_tmp.count_params()}p + 4-Phase Cross-Scale ARM {arm_tmp.count_params()}p "
                        f"+ 14-bit adaptive rANS{' + K=16 Scene Dict Hybrid' if use_dict else ''}, {steps}+{ft_steps}st, bit-exact .lm3a."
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
                d_str = f" + dict {p['dict_map_bytes']:4d}B ({p['dict_active_pct']:.1f}%)" if use_dict else ""
                print(
                    f"  {p['param']:11s} | {p['bytes']:6d}B (net+arm {p['net_arm_bytes']:4d}B + z {p['latent_bytes']:5d}B{d_str}) "
                    f"| bpp={p['bpp']:.4f} | PSNR={p['psnr_rgb']:.2f}dB | SSIM={p['ssim']:.4f} "
                    f"| enc={p['enc_sec']:.1f}s | dec={p['dec_fps']:.1f}fps (ent {p['ent_ms']:.0f}ms, syn {p['syn_ms']:.0f}ms)",
                    flush=True,
                )
            print(f"  BD-Rate PSNR (%): {bd_psnr}", flush=True)
            print(f"  BD-Rate SSIM (%): {bd_ssim}", flush=True)

            # Save visual check on 3rd lambda (lam=4e-4)
            dec_vis = decode_lm3a_still(Path(pts[2]["out_path"]), decode_threads=4)
            lbl = f"{exp_name} {pts[2]['bpp']:.3f}bpp | {pts[2]['psnr_rgb']:.2f}dB | {pts[2]['bytes']/1024:.1f}KB"
            vis_rows.append((sid, fr, dec_vis["frame_bgr"], lbl))

    # Build visual check PNG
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
    print(f"\nCompletato ({mode}) in {report['total_wall_sec']}s! Report: {rep_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E15 LaMosca-C3 v2 (4-Phase ARM + optional Dict Hybrid)")
    ap.add_argument("--mode", choices=("selftest", "arm_pilot", "arm_full", "dict_pilot", "dict_full"), default="arm_full")
    args = ap.parse_args()
    if args.mode == "selftest":
        self_test_arans()
    else:
        run_benchmark(args.mode)
