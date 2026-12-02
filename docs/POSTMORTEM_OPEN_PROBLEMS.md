# Passaggio di Testimone — Post-Mortem Tecnico e Problemi Aperti

> **Autori:** Robin Andreoni & Neon Gemini  
> **Scopo di questo documento:** Raccontare in modo tecnicamente spietato **perché ci siamo fermati**, quali vicoli ciechi abbiamo già esplorato (così nessuno debba sprecare giorni a ripeterli), cosa funziona davvero nel nostro codice, e quali 5 esperimenti hanno più senso se un ricercatore o un team dispone di **GPU moderne (RTX 4090 / H100)** invece di una singola CPU consumer.

---

## 1. Il Collo di Bottiglia Reale: Perché la CPU di Casa Non Basta

Tutta la ricerca in questo repository è stata eseguita su una **singola CPU consumer a 8 thread (`PyTorch CPU`, `CUDA = False`)**:
- Ottimizzare una singola immagine `512×384` per `600+45` step richiede **`~12 minuti`** (`~720s`) in CPU.
- Per valutare 1 sola ipotesi con una curva BD-Rate leale (4 bitrate × 4 foto × A/B con/senza modifica = **32 codifiche**), servivano **`~100 minuti` di CPU**.
- I veri paper moderni su *overfitted neural codecs* (Cool-Chic v4/v5, DeepMind C3, DCVC-RT) eseguono `5.000–20.000` iterazioni per immagine su GPU in pochi secondi, con sweep su interi dataset standard (`Kodak 24` a `768×512`, `CLIC`, `UVG`).

Questa disparità di potenza di calcolo — **non** la mancanza di idee o di codice funzionante — è il muro pratico contro cui si è scontrato il progetto.

---

## 2. Vicoli Ciechi Già Dimostrati (Non Perdere Tempo a Ripeterli!)

| Idea testata | Esperimento | Perché fallisce (Dimostrato empiricamente) |
|---|---|---|
| **Audio neurale (EnCodec/DAC)** al posto di Opus | `E01` | Opus/AAC sono già vicinissimi al limite psicoacustico; decodifica CPU lenta, pesi 21–293 MB. |
| **Pixel-per-pixel + durata temporale lossless / Δ=8** | `E02–E03` | Il rumore invisibile del sensore cambia i pixel quasi a ogni frame (durata media `1,24` frame; 28×–198× peggio di AV1). |
| **Tasselli discreti `8×8` VQ + Dizionario di Scena + BG Memory** | `E04–E10` | Eccellente su slide statiche (batte `x265 4:4:4` di `-5,6%`), ma su video naturali i tasselli `8×8` hanno un tetto strutturale (`+183%` vs `x264`, `+294%` vs `x265`). |
| **Micro-CNN di restauro post-decodifica** | `E06–E07` | Senza fase `(y%8, x%8)` dà `+0,007 dB`; addestrata su v2 degrada v3 (`-0,22 dB`). Pulire artefatti *dopo* non batte mai cambiare rappresentazione *prima*. |
| **2D Gaussian Splatting puro (immagini e video)** | `E13–E14` | Le ellissi Gaussiane sono filtri passa-basso morbidi: il testo diventa ad acquerello (`20–25 dB`, 10–16 dB sotto AV1/VVC). |
| **Meta-Warm-Start dei soli pesi del micro-sintetizzatore** | `E11-A1` | Falsificato (`+4,4%` peggio del controllo equo a 200 step): il collo di bottiglia sono gli `81.840+` latenti che partono da `0`, non i `1.266` pesi. |
| **4-Phase Checkerboard ARM** | `E15-4P` | La Fase 0 (25% dei pixel) non ha vicini nella stessa scala e spreca `+40%–48%` di bit. |
| **Dizionario con mappa spaziale `d_idx` extra** | `E15-D1` | La mappa di indici costa più byte (`+2.713 B`) di quanti ne fa risparmiare ai latenti (`-2.354 B`). |
| **LUT non lineare sulle scale medie `z_1/z_2`** | `E15-D2` | Combinata con upsampling bicubico genera ringing e gonfia il file (`5,3 KB -> 7,3 KB`). |
| **`YCoCg` + upsampler separabile appreso (`ZeroPhaseUps`)** | `E17` | Instabile a `λ` estremi e quantizzazione `int8` anisotropa sull'MSE RGB; perde su 3/3 dataset contro il bicubico fisso in RGB. |
| **14 piani RGB indipendenti (`Chroma-Pyramid 1-1-3-3-3-3`)** | `E17b` | Senza predizione inter-canale spreca bit ridondanti ogni volta che `R ≈ G ≈ B` (muri, ombre, sfondi). |
| **`ReLU` al posto di `GELU` in micro-reti `< 2 KB`** | `E18-abl` | Peggiora `J = MSE + λR` del `+14% / +21%` risparmiando solo il `12%` di tempo. |
| **`SceneLUT` su fotografie naturali a sfumature continue** | `E18` | Pareggia su texture fitte (`+0,11%`) ma peggiora su volti/sfondi morbidi (`+25,3%` ritratto, `+11,3%` palestra). |

---

## 3. Cosa Funziona Davvero (Mattoni Riutilizzabili Pronti all'Uso)

1. **Giudice Imparziale BD-Rate (`lab/eval_bdrate.py`):** implementazione rigorosa con `PchipInterpolator` monotonico su `log(bpp)` vs PSNR/SSIM contro `JPEG 4:4:4`, `JPEG XL 4:4:4`, `HEVC 4:4:4`, `AV1 4:4:4`, `x264`, `x265`, `SVT-AV1`, `H.266/VVC`.
2. **Wavefront Causal ARM `d = 2y+x` (`E15b`) e `d = 3y+x` 12-vicini (`E18`):**
   - Training parallelo velocissimo con **`Conv2d(1, H, (3, 5))` mascherata** (parità numerica `4.5e-8` rispetto al decoder NumPy!).
   - Decodifica causale **100% bit-esatta** lungo gli anti-diagonali `d = 3y + x` senza lasciare mai alcun pixel cieco ai vicini diretti.
3. **Pixel-Adaptive 14-bit `rANS` a Zero-Header (`lab/exp_a_c3/c3_v2_arm.py`):** 128 tabelle Laplaciane analitiche (32 scale log-spaziate × 4 frazioni di media) + escape symbol -> scende fino a **`0,0027 bpp`** su aree piatte con **0 byte di header tabelle**!
4. **`Pyramid-Gain Folding` algebrico (`c3_codec.py`):** guadagni per scala fusi esattamente nei pesi `mlp1.weight` prima della serializzazione (`-19,1%` BD-Rate a `0` parametri extra!).
5. **Ricerca RD automatica dello step pesi `qw` (`c3_v5_e18.py`):** seleziona lo step `int8` migliore in `{1/32, 1/64, 1/128, 1/256}` in `< 1s`.
6. **Zero-Pinned `SceneLUT` su grafica/UI (`E15b` & `E18b`):** su slide e schermate con colori netti taglia **`-31,7%` PSNR / `-43,5%` SSIM** rispetto alla base pura (costando solo `~95 byte`, 0 mappe extra, 0 MAC extra!).
7. **Full-Color Analytic `Fast-Init` a zero dataset esterni (`E16`, `c3_v4_chroma.py`):** porta lo Step 0 da `8–11 dB` a **`22,4–26,3 dB` a colori in `< 8 ms`** e batte il controllo equo a 160 step su **3/3 dataset (`-13,4% / -16,9% / -20,2%`)**.

---

## 4. Cinque Direzioni Aperte per Chi Ha GPU & Tempo

Se vuoi raccogliere questo testimone su una GPU (dove `5.000` step girano in ~10 secondi invece di 90 minuti su CPU):

1. **Decoder Wavefront `rANS` in C / Rust / Cython:** oggi il loop wavefront è in Python/NumPy (`~0,6–2,3 fps`); riscrivere i soli ~80 righe di `wf12_decode_scale_np` + `AdaptiveRansDecoder` in C/Rust lo porterebbe istantaneamente a **`40–120+ fps` CPU**.
2. **Schedule di Training da Cool-Chic v4/v5 (`5.000–10.000` step + Kumaraswamy noise):** noi ci siamo fermati a `600–760` step con rumore uniforme semplice (causa degli spike casuali come `hd_slide` `lam=7e-4` e della grana residua nelle barre piatte). Con 10× più step su GPU e rumore Kumaraswamy calibrato, `E18a` può chiudere gran parte del gap verso `HEVC` e `AV1`.
3. **Attivazione automatica di `SceneLUT` (RD-gated Screen Mode):** invece di attivare `SceneLUT` sempre (che danneggia i ritratti), usarlo come modalità opzionale attivata dal codificatore **solo** su immagini ad alta spigolosità/bassa entropia cromatica (UI, slide, fumetti, pixel-art), esattamente come il *palette mode* di AV1!
4. **Croma decorrelata (`Y, Co, Cg`) nei piani `1/4..1/32`:** per sfruttare il vantaggio di `E16` senza pagare la ridondanza `R ≈ G ≈ B` che ha affondato `E17b`.
5. **Annealing di `rgb_skip -> 0` in `E16 Fast-Init`:** sfumare gradualmente il bypass lineare durante il training per eliminare il calo di `-0,4 dB` ad alto bitrate e verificare se `Fast-Init` raggiunge la convergenza piena in `3×–5×` meno step su GPU.
