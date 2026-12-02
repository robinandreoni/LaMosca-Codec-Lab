#!/usr/bin/env python3
"""
LaMosca-Codec-Lab — Standalone Bit-Exact Neural Image Compression CLI Demo
==========================================================================
Compress and bit-exact decompress ANY PNG/JPG image using our strongest open-source neural
prototypes (`E15b` Wavefront-9 or `E18` Wavefront-12 + optional Zero-Pinned SceneLUT),
with ZERO FFmpeg dependency for encoding/decoding!

Example:
    python lab/cli_demo.py --image photo.png --out compressed.lm4w --steps 300 --lambda-rd 7e-4
    python lab/cli_demo.py --image slide.png --out slide.lm4w --scene-lut --steps 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "lab", REPO_ROOT / "lab" / "exp_a_c3", REPO_ROOT / "legacy_vq"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import c3_v5_e18  # noqa: E402
import eval_bdrate  # noqa: E402


def _pad_to_mult32(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = img.shape[:2]
    nh = ((h + 31) // 32) * 32
    nw = ((w + 31) // 32) * 32
    if nh == h and nw == w:
        return img, h, w
    padded = cv2.copyMakeBorder(img, 0, nh - h, 0, nw - w, cv2.BORDER_REPLICATE)
    return padded, h, w


def main() -> None:
    ap = argparse.ArgumentParser(description="LaMosca-C3 E18 standalone bit-exact image compressor/decoder")
    ap.add_argument("--image", required=True, help="Input PNG/JPG image path")
    ap.add_argument("--out", default="output.lm4w", help="Output compressed bitstream path (.lm4w)")
    ap.add_argument("--reconstructed", default="reconstructed.png", help="Decoded output PNG path")
    ap.add_argument("--lambda-rd", type=float, default=7.0e-4, help="Rate-distortion tradeoff (lower = higher quality)")
    ap.add_argument("--steps", type=int, default=300, help="Overfitting optimization steps (e.g. 200..600)")
    ap.add_argument("--ft-steps", type=int, default=35, help="Post-quantization STE fine-tuning steps")
    ap.add_argument("--scene-lut", action="store_true", help="Enable Zero-Pinned SceneLUT (best for UI/slides/graphics)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads")
    args = ap.parse_args()

    in_path = Path(args.image)
    orig = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if orig is None:
        raise FileNotFoundError(f"Could not read image: {in_path}")

    padded, orig_h, orig_w = _pad_to_mult32(orig)
    out_path = Path(args.out)

    print(
        f"[LaMosca-C3 E18] Encoding {in_path.name} ({orig_w}x{orig_h} -> padded {padded.shape[1]}x{padded.shape[0]}) "
        f"| steps={args.steps}+{args.ft_steps} | lam={args.lambda_rd:.1e} | SceneLUT={args.scene_lut}",
        flush=True,
    )
    enc = c3_v5_e18.encode_still_e18(
        padded,
        out_path,
        lambda_rd=args.lambda_rd,
        steps=args.steps,
        ft_steps=args.ft_steps,
        use_scene_lut=args.scene_lut,
        threads=args.threads,
    )
    dec = c3_v5_e18.decode_lm4w_still(out_path, decode_threads=args.threads)

    for s in range(c3_v5_e18.N_SCALES):
        assert np.array_equal(enc["z_enc_check"][s], dec["z_dec_np"][s]), f"Bit-exact mismatch on scale {s}!"

    rec_crop = dec["frame_bgr"][:orig_h, :orig_w].copy()
    cv2.imwrite(args.reconstructed, rec_crop)
    q = eval_bdrate.eval_quality_bgr([orig], [rec_crop])

    raw_bytes = orig_h * orig_w * 3
    comp_bytes = dec["total_bytes"]
    print(
        f"\n[BIT-EXACT 6/6 VERIFIED!]\n"
        f"  Bitstream:  {out_path} -> {comp_bytes:,} bytes ({raw_bytes / comp_bytes:.1f}x vs raw RGB, {dec['bpp']:.4f} bpp)\n"
        f"    - Weights (Synth+ARM{'+LUT' if args.scene_lut else ''}): {enc['net_arm_bytes']:,} B (qw={enc['chosen_qw']})\n"
        f"    - Latents (14-bit adaptive rANS): {enc['latent_bytes']:,} B\n"
        f"  Quality:    PSNR RGB = {q['psnr_rgb']:.2f} dB | PSNR Y = {q['psnr_y']:.2f} dB | SSIM = {q['ssim']:.4f}\n"
        f"  Timing:     Encode = {enc['enc_sec']:.1f}s | Decode = {dec['dec_sec']*1000:.0f} ms ({dec['dec_fps']:.2f} fps)\n"
        f"  Saved PNG:  {args.reconstructed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
