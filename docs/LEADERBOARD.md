# LaMosca Lab — Leaderboard Imparziale (`BD-Rate %` di Bjøntegaard)

> **Come leggere il `BD-Rate %`:** valore **NEGATIVO** (es. `-18%`) = il nostro codec usa **MENO byte** del riferimento a parità esatta di qualità (**VITTORIA**). Valore **POSITIVO** (es. `+45%`) = usa **PIÙ byte** del riferimento. `N/O` = curva qualità non sovrapposta.

## STILL Benchmarks

| Exp ID | Metodo | Dataset | Colore | Range bpp / PSNR | vs JPEG 4:4:4 | vs HEVC 4:4:4 | vs AV1 4:4:4 | vs JXL 4:4:4 | Verdetto |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `E13_GS_still` | LaMosca-GS (2D Gaussian Splatting) | `still_photo` | `RGB_444` | 0.221–0.778 bpp / 19.7–22.6 dB | N/O | N/O | N/O | N/O | SCARTATO_PURO |
| `E13_GS_still` | LaMosca-GS (2D Gaussian Splatting) | `still_phone` | `RGB_444` | 0.222–0.783 bpp / 20.3–23.4 dB | N/O | N/O | N/O | N/O | SCARTATO_PURO |
| `E13_GS_still` | LaMosca-GS (2D Gaussian Splatting) | `still_screen` | `RGB_444` | 0.220–0.758 bpp / 20.1–22.1 dB | N/O | N/O | N/O | N/O | SCARTATO_PURO |
| `E11_C3_still` | LaMosca-C3 (1.27k params + rANS) | `still_photo` | `RGB_444` | 0.655–2.441 bpp / 26.2–34.2 dB | **-11.6%** | +14.4% | +68.8% | +22.7% | BEATS_JPEG_444 |
| `E11_C3_still` | LaMosca-C3 (1.27k params + rANS) | `still_phone` | `RGB_444` | 0.630–2.217 bpp / 27.2–35.4 dB | +19.2% | +67.6% | +167.1% | +86.9% | BELOW_JPEG_444 |
| `E11_C3_still` | LaMosca-C3 (1.27k params + rANS) | `still_screen` | `RGB_444` | 0.551–1.121 bpp / 27.9–34.7 dB | **-30.4%** | +10.2% | +102.0% | +6.9% | BEATS_JPEG_444 |
| `E15_C3v2_Wavefront` | LaMosca-C3 v2 (Wavefront ARM) | `still_photo` | `RGB_444` | 0.885–1.733 bpp / 27.9–34.0 dB | **-21.4%** | +2.6% | +51.8% | +9.1% | BEATS_JPEG_444 |
| `E15_C3v2_Wavefront` | LaMosca-C3 v2 (Wavefront ARM) | `still_phone` | `RGB_444` | 0.640–1.450 bpp / 29.2–34.3 dB | **-16.2%** | +14.6% | +85.6% | +34.6% | BEATS_JPEG_444 |
| `E15_C3v2_Wavefront` | LaMosca-C3 v2 (Wavefront ARM) | `still_screen` | `RGB_444` | 0.568–0.988 bpp / 31.3–36.2 dB | **-41.6%** | **-1.1%** | +77.7% | **-8.8%** | BEATS_HEVC_AND_JXL! |
| `E15b_C3v2_SceneLUT` | LaMosca-C3 v2 + SceneLUT Dict | `still_photo` | `RGB_444` | 0.775–1.804 bpp / 28.1–34.3 dB | **-24.7%** | **-0.9%** | +45.5% | +4.4% | BEATS_HEVC_444! |
| `E15b_C3v2_SceneLUT` | LaMosca-C3 v2 + SceneLUT Dict | `still_phone` | `RGB_444` | 0.689–1.432 bpp / 29.1–34.4 dB | **-15.2%** | +16.5% | +88.9% | +33.9% | BEATS_JPEG_444 |
| `E15b_C3v2_SceneLUT` | LaMosca-C3 v2 + SceneLUT Dict | `still_screen` | `RGB_444` | 0.580–0.927 bpp / 31.6–35.3 dB | **-42.1%** | **-2.9%** | +75.1% | **-9.5%** | BEATS_HEVC_AND_JXL! |
| `E17_C3v3` | LaMosca-C3 v3 (YCoCg+ZeroPhase+LUT) | `still_photo` | `RGB_444` | 0.733–1.923 bpp / 28.0–34.0 dB | **-19.5%** | +5.2% | +55.4% | +11.8% | BEATS_JPEG_444 |
| `E17_C3v3` | LaMosca-C3 v3 (YCoCg+ZeroPhase+LUT) | `still_phone` | `RGB_444` | 1.136–1.395 bpp / 29.0–34.6 dB | +7.9% | +50.2% | +148.2% | +53.6% | BELOW_JPEG_444 |
| `E17_C3v3` | LaMosca-C3 v3 (YCoCg+ZeroPhase+LUT) | `still_screen` | `RGB_444` | 0.680–1.049 bpp / 31.1–34.5 dB | **-30.8%** | +13.3% | +105.9% | +8.7% | BEATS_JPEG_444 |
| `E16_ZeroCtrl_160st` | LaMosca-C3 v4 ZeroInit (160st) | `still_photo` | `RGB_444` | 1.039–2.011 bpp / 27.8–31.6 dB | +19.5% | +47.3% | +126.0% | +66.6% | BELOW_JPEG_444 |
| `E16_ZeroCtrl_160st` | LaMosca-C3 v4 ZeroInit (160st) | `still_phone` | `RGB_444` | 0.964–1.634 bpp / 27.6–32.2 dB | +58.2% | +103.5% | +232.2% | +117.5% | BELOW_JPEG_444 |
| `E16_ZeroCtrl_160st` | LaMosca-C3 v4 ZeroInit (160st) | `still_screen` | `RGB_444` | 0.718–1.595 bpp / 29.4–31.9 dB | **-11.7%** | +28.1% | +150.1% | +53.8% | BEATS_JPEG_444 |
| `E16_FastInit_160st` | LaMosca-C3 v4 FastInit (160st) | `still_photo` | `RGB_444` | 0.866–1.640 bpp / 27.0–31.2 dB | +3.6% | +26.1% | +93.9% | +44.2% | BELOW_JPEG_444 |
| `E16_FastInit_160st` | LaMosca-C3 v4 FastInit (160st) | `still_phone` | `RGB_444` | 0.746–1.371 bpp / 27.7–31.7 dB | +29.0% | +64.1% | +175.2% | N/O | BELOW_JPEG_444 |
| `E16_FastInit_160st` | LaMosca-C3 v4 FastInit (160st) | `still_screen` | `RGB_444` | 0.582–0.952 bpp / 29.9–33.0 dB | **-29.7%** | +10.4% | +109.5% | +18.8% | BEATS_JPEG_444 |
| `E17b_C3v4_ChromaLUT` | LaMosca-C3 v4 ChromaPyr+LUT | `still_photo` | `RGB_444` | 0.853–2.245 bpp / 28.2–35.0 dB | **-18.4%** | +8.6% | +57.9% | +12.6% | BEATS_JPEG_444 |
| `E17b_C3v4_ChromaLUT` | LaMosca-C3 v4 ChromaPyr+LUT | `still_phone` | `RGB_444` | 1.230–1.724 bpp / 29.9–36.1 dB | +0.3% | +45.2% | +129.9% | +46.9% | BELOW_JPEG_444 |
| `E17b_C3v4_ChromaLUT` | LaMosca-C3 v4 ChromaPyr+LUT | `still_screen` | `RGB_444` | 0.685–1.094 bpp / 31.7–36.7 dB | **-32.9%** | +15.2% | +105.9% | +4.1% | BEATS_JPEG_444 |
| `E18a_Base_HD` | LaMosca-C3 v5 Base (ARM12, NO LUT) | `hd_meadow` | `RGB_444` | 0.925–2.160 bpp / 28.4–34.6 dB | **-27.3%** | +19.1% | +45.5% | **-3.4%** | BEATS_JXL_444! |
| `E18b_SceneLUT_HD` | LaMosca-C3 v5 + SceneLUT (ARM12) | `hd_meadow` | `RGB_444` | 0.810–2.184 bpp / 28.4–34.4 dB | **-27.2%** | +19.2% | +45.8% | **-3.1%** | BEATS_JXL_444! |
| `E18a_Base_HD` | LaMosca-C3 v5 Base (ARM12, NO LUT) | `hd_portrait` | `RGB_444` | 0.184–0.397 bpp / 36.6–39.1 dB | **-27.0%** | +63.0% | +175.2% | N/O | BEATS_JPEG_444 |
| `E18b_SceneLUT_HD` | LaMosca-C3 v5 + SceneLUT (ARM12) | `hd_portrait` | `RGB_444` | 0.215–0.432 bpp / 35.9–40.0 dB | **-1.2%** | +114.7% | +264.0% | N/O | BEATS_JPEG_444 |
| `E18a_Base_HD` | LaMosca-C3 v5 Base (ARM12, NO LUT) | `hd_gym` | `RGB_444` | 0.483–0.984 bpp / 31.5–35.3 dB | **-17.0%** | +75.0% | +147.3% | +64.8% | BEATS_JPEG_444 |
| `E18b_SceneLUT_HD` | LaMosca-C3 v5 + SceneLUT (ARM12) | `hd_gym` | `RGB_444` | 0.711–1.119 bpp / 31.2–35.5 dB | **-6.3%** | +89.2% | +182.5% | +52.8% | BEATS_JPEG_444 |
| `E18a_Base_HD` | LaMosca-C3 v5 Base (ARM12, NO LUT) | `hd_slide` | `RGB_444` | 0.505–1.113 bpp / 33.1–36.4 dB | **-10.1%** | +128.1% | +339.4% | +68.5% | BEATS_JPEG_444 |
| `E18b_SceneLUT_HD` | LaMosca-C3 v5 + SceneLUT (ARM12) | `hd_slide` | `RGB_444` | 0.371–0.552 bpp / 31.6–35.7 dB | **-36.7%** | +50.2% | +179.7% | +11.9% | BEATS_JPEG_444 |

## VIDEO Benchmarks

| Exp ID | Metodo | Dataset | Colore | Range bpp / PSNR | vs x264 | vs x265 420 | vs x265 444 | vs AV1 420 | vs AV1 444 Scr | vs VVC | Verdetto |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `E10_v5` | LaMosca-VQ v5.0 (Baseline) | `vid_lecture_640` | `hybrid_444_bg` | 0.016–0.034 bpp / 35.2–35.9 dB | N/O | N/O | **-5.6%** | N/O | N/O | N/O | BASELINE_AUDITED |
| `E10_v5` | LaMosca-VQ v5.0 (Baseline) | `vid_phone_640` | `4:2:0` | 0.051–0.157 bpp / 31.1–34.1 dB | +183.3% | +294.4% | +385.3% | N/O | N/O | N/O | BASELINE_AUDITED |
| `E14_GS_video` | LaMosca-GS Temporal (12f) | `vid_phone_mini` | `RGB_444` | 0.062–0.206 bpp / 20.4–22.7 dB | N/O | N/O | N/O | N/O | N/O | N/O | SCARTATO_PURO |
| `E14_GS_video` | LaMosca-GS Temporal (12f) | `vid_future_mini` | `RGB_444` | 0.055–0.193 bpp / 24.3–25.8 dB | N/O | N/O | N/O | N/O | N/O | N/O | SCARTATO_PURO |
| `E12_C3_video` | LaMosca-C3 Video (1 Synth + Delta-z) | `vid_phone_mini` | `RGB_444` | 0.226–0.383 bpp / 29.1–31.1 dB | +337.4% | +311.2% | +321.4% | N/O | N/O | +585.4% | DELTA_Z_BASELINE |
| `E12_C3_video` | LaMosca-C3 Video (1 Synth + Delta-z) | `vid_future_mini` | `RGB_444` | 0.131–0.229 bpp / 31.5–33.0 dB | +313.6% | +245.5% | +237.0% | N/O | N/O | N/O | DELTA_Z_BASELINE |
