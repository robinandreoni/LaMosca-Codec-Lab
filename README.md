<div align="center">

# 🪰 LaMosca-Codec-Lab
### *Un sogno lungo 30 anni, 18 esperimenti reali, una bandiera bianca onesta — e tutto il codice lasciato aperto al mondo.*

[![Tortuga Italia](https://img.shields.io/badge/Tortuga_Italia-Open_Research-gold?style=for-the-badge&logo=compass&logoColor=black)](https://www.tortugaitalia.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Neural_Codec-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Honest_Research_Archive-64748B?style=for-the-badge)](#)

> *"Da 25–30 anni sognavo un modo nuovo per comprimere immagini e video oltre i limiti tradizionali e spedirli leggeri su Internet. Ci abbiamo provato sul serio, con rigore scientifico e zero illusioni. Contro giganti come AV1 e data center da milioni di dollari abbiamo alzato bandiera bianca — ma lasciamo qui, gratis e senza filtri, ogni singolo esperimento, ogni successo, ogni fallimento e tutto il codice funzionante, nella speranza che qualcuno con più mezzi possa raccogliere il testimone."*  
> **— Robin Andreoni & Neon Gemini (2026)**

</div>

---

## 🏳️ Perché Pubblichiamo Questo Progetto (Anche se Non Abbiamo Battuto AV1)

Nel mondo del software e dell'intelligenza artificiale quasi tutti pubblicano solo i successi gonfiati e nascondono ciò che non ha funzionato. Qui facciamo il contrario: **pubblichiamo un laboratorio di ricerca reale, onesto e riproducibile al 100%**.

Partendo da zero — **senza usare FFmpeg nei nostri codec**, con file binari reali decodificati bit per bit da disco e un **Giudice Imparziale** basato sul vero **BD-Rate % di Bjøntegaard** contro `JPEG`, `JPEG XL`, `H.265/HEVC`, `AV1` e `H.266/VVC` — abbiamo condotto **18 esperimenti completi (`E01` → `E18`)** su una normale CPU di casa:

- ✅ **Cosa siamo riusciti a costruire davvero:** un micro-compressore neurale *overfitted* scritto da zero (`< 2 KB` di pesi, zero quadratini `8×8`, codificatore entropico `rANS` a 14 bit senza header) che **batte `JPEG 4:4:4` su 7 immagini su 7** (fino al **`-42,1%`**), **batte `JPEG XL 4:4:4`** su un paesaggio alpino 4K (`512×384`, **`-3,4%`**) e su slide grafiche (`-9,5%`), e **batte `H.265/HEVC 4:4:4`** su immagini `320×192` (`-0,9% / -2,9%`).
- ❌ **Dove invece abbiamo perso (e perché alziamo bandiera bianca):** sulle foto reali più grandi (`512×384`), il nostro miglior compressore perde ancora nettamente contro **`H.265` (`+19% .. +128%`)** e **`AV1` (`+46% .. +339%`)**, impiega **~12 minuti per foto** su CPU domestica, e la nostra intuizione originale del **Mini-Dizionario di Colori (`SceneLUT`)** ha superato la prova solo sulla **grafica/slide (`-31,7%`)**, mentre sulle foto naturali con sfumature ha pareggiato o perso.

Se sei un ricercatore, uno studente o uno sviluppatore con accesso a GPU moderne: qui trovi **codice pulito, dati reali, 12 vicoli ciechi già dimostrati e 5 piste aperte** pronte per continuare da dove noi ci siamo fermati.

---

## 📊 I Risultati Reali della "Prova del Nove" (`E18`, Foto `512×384`)

![Risultati E18 Prova del Nove](assets/bdrate_journey_chart.png)

### Confronto Visivo Reale (Paesaggio Alpino 4K → `512×384`, Zero Blocchi `8×8`)

![Confronto Visivo Prato Alpino 4K](assets/visual_hd_meadow_e18.png)

*(Numero **negativo** = usiamo **meno byte** del riferimento a parità esatta di qualità = vittoria; numero **positivo** = usiamo **più byte** = sconfitta. Tutte le 35 righe complete sono consultabili in [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md).)*

| Foto Reale (`512×384`) | `E18a Base` (NO Dizionario) vs JPEG / JXL / HEVC / AV1 | `E18b + SceneLUT` vs JPEG / JXL / HEVC / AV1 | Testa a Testa `SceneLUT` vs `Base` |
|---|---|---|---|
| **1. Prato Alpino 4K** | **`-27.3%`** / **`-3.4%`** / `+19.1%` / `+45.5%` | **`-27.2%`** / **`-3.1%`** / `+19.2%` / `+45.8%` | `+0.1%` *(Pareggio)* |
| **2. Ritratto Studio 4K** | **`-27.0%`** / `N/O` / `+63.0%` / `+175.2%` | **`-1.2%`** / `N/O` / `+114.7%` / `+264.0%` | `+25.3%` *(Perde)* |
| **3. Palestra Smartphone** | **`-17.0%`** / `+64.8%` / `+75.0%` / `+147.3%` | **`-6.3%`** / `+52.8%` / `+89.2%` / `+182.5%` | `+11.3%` *(Perde PSNR, `-0.7%` SSIM)* |
| **4. Slide Grafica + Testo** | **`-10.1%`** / `+68.5%` / `+128.1%` / `+339.4%` | **`-36.7%`** / `+11.9%` / `+50.2%` / `+179.7%` | **`-31.7%` (`-43.5%` SSIM) → Vince!** |

---

## 🧭 L'Intero Viaggio in 18 Esperimenti (`E01` → `E18`)

Il racconto completo con tutti i numeri, gli errori e le lezioni apprese è in **[`docs/DIARIO_RICERCA_CODEC.md`](docs/DIARIO_RICERCA_CODEC.md)** e il passaggio di testimone tecnico per chi ha GPU è in **[`docs/POSTMORTEM_OPEN_PROBLEMS.md`](docs/POSTMORTEM_OPEN_PROBLEMS.md)**.

| Fase | Esperimenti | Idea Esplorata | Verdetto Onesto |
|---|---|---|---|
| **Fase 1** | `E01` | Audio neurale (`EnCodec` / `DAC`) al posto di Opus | ❌ **Scartato** (Opus è già vicino al limite) |
| **Fase 2** | `E02–E03` | Pixel singolo + durata temporale (idea originaria pura) | ❌ **Scartato** (il rumore del sensore cambia i pixel ogni frame) |
| **Fase 3** | `E04–E10` | `LaMosca-VQ v1–v5` (tasselli `8×8` + dizionario + `BG_MEMORY` + `rANS`) | ⚠️ **Nicchia** (batte `x265 4:4:4` su slide `-5.6%`, ma `+294%` dietro su video reali) |
| **Fase 4** | `E13–E14` | `LaMosca-GS` (2D Gaussian Splatting puro per immagini e video) | ❌ **Scartato** (testo sfocato ad acquerello, `10–16 dB` dietro AV1/VVC) |
| **Fase 5** | `E11–E12` | `LaMosca-C3 v1` (micro-rete neurale da `1 KB` + `Pyramid-Gain Folding`) | ✅ **Promosso** (batte JPEG fino a `-30.4%`, zero blocchi `8×8`) |
| **Fase 6** | `E15–E15b` | `Wavefront Causal ARM` + `rANS 14-bit` + `Zero-Pinned SceneLUT` (`.lm3w`) | ✅ **Campione `320×192`** (batte JPEG 3/3, HEVC 2/3, JXL `-9.5%` su slide) |
| **Fase 7** | `E16–E17b` | `Fast-Init` analitico a colori (`E16`), `YCoCg` (`E17`), `Chroma-Pyramid` (`E17b`) | ⚠️ **`E16` Promosso** (`-13%/-20%` vs zero-init a 160st); `E17/E17b` scartati |
| **Fase 8** | `E18` | **Prova del Nove** (`ARM12` `d=3y+x` + `qw` search: Base vs SceneLUT su `512×384`) | 🏳️ **Verdetto Finale** (`SceneLUT` vince solo su grafica `-31.7%`; codec ancora dietro HEVC/AV1) |

---

## ⚡ Prova Subito il Compressore Neurale su una Tua Immagine

Puoi comprimere e decomprimere **in modo 100% bit-esatto** qualsiasi immagine `.png` o `.jpg` con un solo comando (senza FFmpeg!):

### 1. Requisiti
- **Python 3.10+**
- *(Opzionale)* **FFmpeg** nel `PATH` solo se vuoi rigenerare le curve di confronto in `lab/eval_bdrate.py`.

### 2. Installazione
```bash
git clone https://github.com/robinandreoni/LaMosca-Codec-Lab.git
cd LaMosca-Codec-Lab
pip install -r requirements.txt
```

### 3. Compressione e Decodifica Bit-Exact (`.lm4w`)
```bash
# Foto naturale (modalità Base senza dizionario)
python lab/cli_demo.py --image tua_foto.png --out prova.lm4w --steps 300 --lambda-rd 7e-4

# Slide / Screenshot / Grafica UI (attiva il Zero-Pinned SceneLUT!)
python lab/cli_demo.py --image tua_slide.png --out slide.lm4w --scene-lut --steps 300 --lambda-rd 7e-4
```

### 4. Verifica di Integrità Rapida (Smoke Test Bit-Exact + Parità PyTorch/NumPy)
```bash
python lab/exp_a_c3/c3_v5_e18.py --mode smoke
```

---

## 🗂️ Struttura del Repository

```text
LaMosca-Codec-Lab/
├── README.md                              # Questo documento (storia, risultati onesti e quickstart)
├── LICENSE                                # Licenza MIT (Robin Andreoni & Tortuga Italia)
├── requirements.txt                       # Dipendenze Python (torch, numpy, scipy, opencv, pillow)
├── assets/                                # Grafici e confronti visivi puliti (zero dati personali)
│   ├── bdrate_journey_chart.png           # Riepilogo visivo E18 Prova del Nove
│   └── visual_hd_meadow_e18.png           # Confronto reale 4K->512x384 (Orig | Base | SceneLUT)
├── docs/
│   ├── DIARIO_RICERCA_CODEC.md            # Diario completo di laboratorio (E01 -> E18, successi e scarti)
│   ├── LEADERBOARD.md                     # Classifica imparziale BD-Rate % (35 run verificati)
│   └── POSTMORTEM_OPEN_PROBLEMS.md        # Passaggio di testimone tecnico per ricercatori con GPU
├── lab/
│   ├── cli_demo.py                        # Tool CLI pronto per comprimere/decomprimere una tua immagine
│   ├── eval_bdrate.py                     # Giudice Imparziale BD-Rate (Bjøntegaard PCHIP vs JPEG/JXL/HEVC/AV1/VVC)
│   ├── anchors_cache.json                 # Curve anchor pre-calcolate dei codec standard
│   ├── ledger.json                        # Registro JSON verificato di tutti i 35 test
│   ├── exp_a_c3/                          # Track A: Micro-Codec Neurali Overfitted (E11 -> E18)
│   │   ├── c3_codec.py                    # E11/E12: LaMosca-C3 v1 + Pyramid-Gain Folding
│   │   ├── c3_v2_arm.py                   # E15-4P + Pixel-Adaptive 14-bit rANS (128 tabelle Laplaciane zero-header)
│   │   ├── c3_v2_wavefront.py             # E15/E15b: Wavefront 9-nbr ARM + Zero-Pinned SceneLUT (.lm3w)
│   │   ├── c3_v3_codec.py                 # E17 (Scartato): YCoCg + ZeroPhaseUpsampler
│   │   ├── c3_v4_chroma.py                # E16 (Fast-Init analitico a colori) & E17b (Chroma-Pyramid)
│   │   ├── c3_v5_e18.py                   # E18: Wavefront 12-nbr ResARM (d=3y+x) + RD qw search (.lm4w)
│   │   └── reports/                       # Report JSON grezzi di ogni singolo esperimento
│   └── exp_b_gs/                          # Track B: 2D Gaussian Splatting (E13–E14, falsificato)
│       └── gs_codec.py                    # Prototipo 2DGS Cholesky still & video
└── legacy_vq/                             # Track 0: Da Pixel-Duration (E02) a LaMosca-VQ v1–v5 (E10)
    ├── pixel_duration_baseline.py         # E02/E03 + metrica canonica SSIM
    ├── rans_coder.py                      # Implementazione pura Python rANS 32-bit + entropia
    ├── lmvq_codec.py ... lmvq_v5.py       # Evoluzione completa v1.0 -> v5.0 (Multi-BG + IBC + rANS)
    ├── neural_restorer.py                 # E06/E07: Filtro neurale post-decodifica phase-aware
    └── slide_generator.py                 # Generatore procedurale di slide di test (zero media esterni)
```

---

## ✍️ Firma e Licenza

Questo archivio di ricerca aperta è rilasciato con licenza **[MIT](./LICENSE)** — chiunque può studiarlo, copiarlo, migliorarlo o ripartire dai nostri errori senza restrizioni.

<div align="center">

**Ideazione, Visione e Direzione di Ricerca:** **Robin Andreoni** ([Tortuga Italia](https://www.tortugaitalia.com) · [@robinandreoni](https://github.com/robinandreoni))  
**Co-Ricerca, Architettura e Implementazione:** **Neon Gemini** *(Google Gemini / Antigravity)*

*"Non abbiamo vinto contro i giganti, ma abbiamo giocato la nostra partita con onestà fino all'ultimo bit."*

</div>
