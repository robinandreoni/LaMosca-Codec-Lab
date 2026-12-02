#!/usr/bin/env python3
"""
Procedural synthetic presentation-slide & PiP generator (ZERO external media dependencies!).
Used by `lab/eval_bdrate.py` to generate deterministic UI/graphic/text test frames reproducibly.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_fonts() -> Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    for bold, reg, mono in (
        ("arialbd.ttf", "arial.ttf", "consola.ttf"),
        ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSansMono.ttf"),
    ):
        try:
            return (
                ImageFont.truetype(bold, 19),
                ImageFont.truetype(reg, 14),
                ImageFont.truetype(mono, 13),
            )
        except Exception:
            continue
    d = ImageFont.load_default()
    return d, d, d


def generate_lecture_pip_clip(n_frames: int = 192, fps: float = 24.0) -> Tuple[List[np.ndarray], float]:
    """Generate deterministic 640x360 synthetic 2-slide lecture clip with animated procedural PiP."""
    w, h = 640, 360
    font_h1, font_body, font_code = _load_fonts()

    def make_slide(slide_idx: int) -> np.ndarray:
        img = Image.new("RGB", (w, h), (18, 24, 38))
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, w, 46], fill=(30, 41, 59))
        dr.rectangle([0, 44, w, 46], fill=(16, 185, 129))
        if slide_idx == 0:
            dr.text((18, 12), "LaMosca Lab — Esperimento Compressione a Dizionario", fill=(248, 250, 252), font=font_h1)
            dr.text((22, 66), "1. Piramide latente multi-scala senza blocchi rigidi 8x8", fill=(226, 232, 240), font=font_body)
            dr.text((22, 92), "2. Predittore causale Wavefront + codifica entropica rANS 14-bit", fill=(226, 232, 240), font=font_body)
            dr.text((22, 118), "3. Confronto imparziale BD-Rate contro JPEG, JXL, HEVC e AV1", fill=(56, 189, 248), font=font_body)
            dr.rounded_rectangle([22, 152, 430, 336], radius=8, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
            lines = [
                "def encode_latent(z, arm, rans):",
                "    mu, b = arm.predict_causal(z)",
                "    bits = rans.encode_laplace(z, mu, b)",
                "    return bits  # 100% bit-exact!",
            ]
            for i, ln in enumerate(lines):
                dr.text((34, 174 + i * 32), ln, fill=(110, 231, 183) if "return" in ln else (203, 213, 225), font=font_code)
        else:
            dr.text((18, 12), "Risultati Sperimentali — Riduzione Peso vs Qualita'", fill=(248, 250, 252), font=font_h1)
            dr.text((22, 66), "Confronto bitrate su scena grafica (piu' basso = meglio)", fill=(148, 163, 184), font=font_body)
            bars = [
                ("Pixel+Dur", 180, (239, 68, 68)),
                ("v1.0", 95, (251, 191, 36)),
                ("v2.0", 52, (56, 189, 248)),
                ("v3.0", 34, (168, 85, 247)),
                ("v4.0", 24, (16, 185, 129)),
            ]
            for i, (lbl, val, col) in enumerate(bars):
                x0 = 42 + i * 74
                bh = int(val * 1.15)
                dr.rectangle([x0, 315 - bh, x0 + 48, 315], fill=col)
                dr.text((x0 + 4, 295 - bh), f"{val}KB", fill=col, font=font_code)
                dr.text((x0, 322), lbl, fill=(226, 232, 240), font=font_code)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    s0 = make_slide(0)
    s1 = make_slide(1)
    frames: List[np.ndarray] = []
    for t in range(n_frames):
        fr = (s0 if (t < n_frames // 2 or t >= int(n_frames * 0.85)) else s1).copy()
        # Procedural animated signal box in bottom-right corner (zero external video!)
        px0, py0, pw, ph = 468, 240, 152, 102
        fr[py0 : py0 + ph, px0 : px0 + pw] = (24, 30, 42)
        cv2.rectangle(fr, (px0, py0), (px0 + pw, py0 + ph), (16, 185, 129), 2)
        pts = []
        for x in range(8, pw - 8, 4):
            y = int(ph / 2 + 28 * math.sin(0.08 * x + 0.15 * t) * math.cos(0.03 * x - 0.07 * t))
            pts.append((px0 + x, py0 + y))
        cv2.polylines(fr, [np.array(pts, dtype=np.int32)], False, (56, 189, 248), 2, cv2.LINE_AA)
        # Moving laser pointer on slide
        lx = int(120 + 200 * (0.5 + 0.5 * math.sin(0.06 * t)))
        ly = int(160 + 90 * (0.5 + 0.5 * math.cos(0.04 * t)))
        cv2.circle(fr, (lx, ly), 6, (40, 60, 245), -1, cv2.LINE_AA)
        frames.append(fr)
    return frames, fps
