# STAR: Motion-Centric Action-Less Real-Time World Model

> **움직임이 곧 행동이다: 라벨 없는 게임 영상으로 배우는 실시간 월드 모델 STAR**  
> 국민대학교 소프트웨어융합대학 메타버스컴퓨팅 기말고사 대체 프로젝트 (황규태)  
> Based on [`AlmondGod/tinyworlds`](https://github.com/AlmondGod/tinyworlds)

## 🎬 Demo Video & Paper

- **[Full HD Demo Video v3 (MP4, 1920×1080)](demo/STAR_WorldModel_Demo_v3.mp4)** | **[YouTube Demo](https://youtu.be/4bbOImwTi-Y)**
- **[Final Paper PDF (20 pages)](paper/main.pdf)** — Full 5-section paper covering TinyWorlds Audit (F1–F7 + Scene Cuts), `STAR-A` Antisymmetric Local Correlation LAM, **`STAR-D v2` Metric-Hacking Audit & `STAR-D v3` (`x_1`-Prediction Rectified Flow, 0% LPIPS loss)**, and **`STAR-M` Persistent Tile Canvas Memory**.

---

## 🔥 Core Highlights (100% Action-Less Raw Video, Held-Out Test)

### 1. Before vs. After: TinyWorlds (`2.1 FPS`) vs. `STAR-D v3` (`24.7 / 12.3 FPS`, 0% LPIPS Loss)
Evaluated on the **exact same 64 held-out `test` scenes (Protocol P2, 16 steps)** as TinyWorlds: **`STAR-D v3` sweeps TinyWorlds 9/9 on EVERY metric** — PSNR **`13.67 → 20.83 dB (+7.16 dB)`**, AlexNet LPIPS **`.348 → .132 (-62%)`**, independent VGG16 **`.466 → .231 (-50%)`**, SSIM **`.408 → .664`**, while running **11.8× faster (`24.7 FPS`, 2-step)**.

![Before vs After: TinyWorlds vs STAR-D v3 across all 9 games](demo/v8_tw_vs_v3_9games.gif)

### 2. Anti-Hacking Audit & Visual Proof (`STAR-D v3`, 0% LPIPS Loss)
Training 1-step Shortcut models directly with `AlexNet LPIPS` (`STAR-D v2`) wins 9/9 on `AlexNet`, yet **loses to `EDM 6-step` on 6/9 games on independent `VGG-LPIPS16`**, leaks `z_0` Gaussian grain onto flat skies, and breaks Pong ball physics. **`STAR-D v3`** (`star/diamond_rfx.py`) combines straight Rectified Flow + exact MMSE `c_skip/c_out` `x_1`-prediction (`c_skip(0)=0`) + Logit-Normal timestep sampling with **ZERO perceptual/LPIPS loss** — sweeping `EDM 6-step` **9/9**, beating `v2` on background grain **9/9**, and **beating the Copy baseline on the 9-game macro average for the first time** (`VGG16 .223 vs .236`, 95% CI `[-.022, -.005]`).

![Anti-Hacking Audit and Speed-Fidelity Frontier](demo/v8_audit_hack.png)

![Zelda, PicoDoom, Ninja, Pong Held-Out Test Comparison](demo/v8_hack_vs_v3.gif)

### 3. `STAR-M`: Map-Logic Planning & Persistent Tile Canvas Memory (`40.4 FPS`)
Stores only 16×16 discrete tile IDs (zero pixel copy-paste; pure neural rendering) to restore starting terrain after 32-step out-and-back loops: **CoinRun `+13.9 dB`**, **Ninja `+4.5 dB`**, **Jumper `+0.8 dB`** on held-out `test`.

![STAR-M Loop Closure Held-Out Test](demo/v8_starm_loop_test.gif)

---

## 📊 Held-Out Test Benchmark (Protocol P1: 9 Games, 48 Scenes, 32-Step Rollout)

All models trained with **0% action labels**; **VGG16** and **FlatGrain** are independent metrics never used in training.

| Game | Copy (PSNR / VGG16) | EDM 6-step (8.2 FPS) | `STAR-D v2` 1-st (48.3 FPS, Alex\* / VGG / Grain) | **`STAR-D v3` 2-st (24.7 FPS)** | **`STAR-D v3` 4-st (12.3 FPS)** | DonorGap (EDM→v3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CoinRun** | 11.07 / .313 | 17.55 / .123 | 18.04 / .050\* / .137 / 5.06 | **19.46** / .101 / 4.27 | 19.11 / **.090** / **4.01** | 4.34 → **7.13** |
| **Ninja** | 15.79 / .263 | 19.99 / .169 | 20.79 / .075\* / .201 / 5.00 | **20.82** / .168 / 3.75 | 20.75 / **.159** / 3.54 | 3.96 → **5.33** |
| **Jumper** | 15.58 / .211 | 19.38 / .169 | 19.45 / .077\* / .186 / 5.83 | **19.71** / .163 / 4.28 | 19.63 / **.153** / **4.18** | 3.54 → **4.59** |
| *Climber (res8, fair)* | 16.20 / **.164** | 19.20 / .177 | **21.79** / .075\* / .198 / 3.84 | 19.23 / .194 / 3.86 | 19.00 / .179 / 3.89 | 3.27 → **3.64** |
| **Climber (res16)** | 16.20 / **.164** | 19.20 / .177 | **21.79** / .075\* / .198 / 3.84 | 20.46 / .180 / 3.16 | 20.43 / .169 / **3.10** | 3.27 → **4.37** |
| **Zelda** | 23.02 / **.361** | 17.84 / .412 | 23.58 / .173\* / .429 / 4.79 | **24.05** / .400 / **2.33** | 23.74 / .389 / 3.07 | 0.64 → **0.93** |
| **Sonic** | **16.56** / **.197** | 12.20 / .526 | 14.62 / .303\* / .423 / 5.76 | 14.60 / .471 / **3.85** | 14.20 / .468 / 4.46 | -0.13 → **0.37** |
| **PicoDoom** | 17.59 / **.374** | 14.89 / .525 | 18.50 / .235\* / .428 / 9.92 | **19.15** / .472 / **6.35** | 18.94 / .436 / 7.21 | 0.44 → **0.92** |
| **Pole Position** | 18.04 / .164 | 18.80 / .137 | 18.79 / .054\* / .149 / 8.21 | **18.88** / .134 / 7.52 | **18.88** / **.131** / 7.41 | 0.16 → **0.24** |
| **Pong** | 24.66 / .081 | 32.93 / .215 | 31.54 / .019\* / .068 / 0.78 | **36.95** / **.009** / **0.22** | 35.54 / .012 / 0.26 | 6.29 → **9.99** |
| *9-Game Avg (Climber r8 fair)* | 17.61 / .236 | 19.20 / .273 | 20.79 / .118\* / .247 / 5.47 | **21.43** / .235 / **4.05** | 21.09 / **.224** / 4.23 | 2.50 → **3.68** |
| **9-Game Avg (Climber r16)** | 17.61 / .236 | 19.20 / .273 | 20.79 / .118\* / .247 / 5.47 | **21.56** / .233 / **3.97** | 21.25 / **.223** / 4.14 | 2.50 → **3.76** |

- **vs `EDM 6-step`**: 9/9 games better on PSNR16, independent VGG16 (`-18%`, 95% CI `[-.054, -.045]`), and DonorGap (`2.50 → 3.76 dB`).
- **vs `STAR-D v2`**: 9/9 games significantly cleaner on `FlatGrain` (`-24%` to `-27%`, CI `[-1.53, -1.19]`); 7/9 significantly better on independent `VGG16`.
- **vs `Copy` baseline**: First model to beat Copy on the 9-game macro average (`VGG16 .223 vs .236`, CI `[-.022, -.005]`), winning **7/9 games on the top-50% moving subset** (including Zelda `.477 vs .486`).
- **Honest Limits**: Sonic (fast parallax/zone transitions) and BigFish (NPC fish swarm) remain unsolved for a global 9-code action space; PicoDoom beats Copy on PSNR (`19.15 vs 17.59`) but trails on VGG16 (`.436 vs .374`).

---

## 📁 Repository Structure

- [`paper/main.pdf`](paper/main.pdf): Final 20-page paper PDF (Korean, NeurIPS layout).
- [`star/diamond_rfx.py`](star/diamond_rfx.py): `STAR-D v3` (`x_1`-prediction Rectified Flow with exact MMSE `c_skip/c_out`, Logit-Normal `t`, zero LPIPS loss).
- [`star/stara.py`](star/stara.py): `STAR-A` antisymmetric local-correlation FSQ latent action model.
- [`star/diamond.py`](star/diamond.py): Baseline `STAR-D` EDM diffusion model.
- [`demo/`](demo/): Full HD MP4 demo video (`STAR_WorldModel_Demo_v3.mp4`) and animated test GIFs.
