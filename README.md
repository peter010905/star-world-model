# STAR: Motion-Centric Action-Less Real-Time World Model

> **움직임이 곧 행동이다: 라벨 없는 게임 영상으로 배우는 실시간 월드 모델 STAR**  
> 국민대학교 소프트웨어융합대학 메타버스컴퓨팅 기말고사 대체 프로젝트 (황규태)  
> Based on [`AlmondGod/tinyworlds`](https://github.com/AlmondGod/tinyworlds)

## 🎬 Demo Video & Paper

- **[Full HD Demo Video v3 (MP4, 1920×1080)](demo/STAR_WorldModel_Demo_v3.mp4)** | **[YouTube Demo v5 (6-game live play)](https://youtu.be/W-ab5NqwcD8)**
- **[Final Paper PDF (24 pages)](paper/main.pdf)** — Full 5-section paper covering TinyWorlds Audit (F1–F7 + Scene Cuts), `STAR-A` Antisymmetric Local Correlation LAM, **`STAR-D v2` Metric-Hacking Audit & `STAR-D v3` (`x_1`-Prediction Rectified Flow, 0% LPIPS loss)**, and **`STAR-M` Persistent Tile Canvas Memory**.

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

> **Climber fairness.** The P1 headline **9/9** wins and 4-step macro VGG16 of `.223` use **Climber (res16)**, with a 16×16 `STAR-A` correlation grid. P2 also uses `res16` for Climber.
>
> The following P1 comparisons use **Climber (res8)**, which matches the 8×8 grid of EDM 6-step.
>
> - Against **EDM 6-step**, 4-step v3 wins **8/9** on VGG16 (`.179` vs `.177` on Climber) and **8/9** on PSNR16 (`19.00` vs `19.20` dB). The 2-step model wins **9/9** on PSNR16 (`19.23` vs `19.20` dB on Climber).
> - Against **`STAR-D v2`**, both v3 models win **8/9** on `FlatGrain`. On Climber, v3 scores `3.86` (2-step) and `3.89` (4-step) versus v2’s `3.84` (lower is better).
> - Both models still beat **Copy** on 9-game macro VGG16, scoring `.224` (4-step) and `.235` (2-step) versus Copy’s `.236` (lower is better).

- **vs `EDM 6-step`**: 9/9 games better on PSNR16, independent VGG16 (`-18%`, 95% CI `[-.054, -.045]`), and DonorGap (`2.50 → 3.76 dB`).
- **vs `STAR-D v2`**: 9/9 games significantly cleaner on `FlatGrain` (`-24%` to `-27%`, CI `[-1.53, -1.19]`); 7/9 significantly better on independent `VGG16`.
- **vs `Copy` baseline**: First model to beat Copy on the 9-game macro average (`VGG16 .223 vs .236`, CI `[-.022, -.005]`), winning **7/9 games on the top-50% moving subset** (including Zelda `.477 vs .486`).
- **Honest Limits**: Sonic (fast parallax/zone transitions) and BigFish (NPC fish swarm) remain unsolved for a global 9-code action space; PicoDoom beats Copy on PSNR (`19.15 vs 17.59`) but trails on VGG16 (`.436 vs .374`).

---

## Protocols

- **P1** compares models on 48 test scenes per game. Each rollout uses 4 context frames and predicts 32 steps. The primary metrics cover steps 1–16.
- **P2** compares TinyWorlds and 4-step v3 on 64 test scenes per game, using identical starting frames for 16 steps. The speed comparison above uses 2-step v3.
- **P3** measures map logic over 24 steps on 128 CoinRun validation scenes.
- **P4** measures loop closure on test scenes after 16 steps right and 16 left (32 steps total). CoinRun and Climber each use 96 scenes, Ninja 85 and Jumper 65.

P1–P3 use latent actions inferred from reference frame pairs. P4 supplies a fixed sequence of commands.

## Installation & Reproduction

From the repository root, create a Python 3.11 environment and run the CPU checks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
CUDA_VISIBLE_DEVICES="" pytest
python -m star.diamond_rfx --help
python -m star.stara --help
```

The tests use synthetic inputs and temporary files. Training and paper evaluation require CUDA, the original data, checkpoints and saved comparison outputs. These assets are external.

For the TinyWorlds baselines, `--act lam` or tokenizer projection, put the root of an [AlmondGod/tinyworlds](https://github.com/AlmondGod/tinyworlds) checkout containing `models/` on `PYTHONPATH`. The interactive demo additionally uses Gradio and its client, and the CoinRun collector uses Procgen.

```bash
export PYTHONPATH="/path/to/tinyworlds${PYTHONPATH:+:$PYTHONPATH}"
```

- `STAR_ROOT` defaults to `/p` and contains `data/`, `runs/` and `eval/`. Set it before importing STAR. An HDF5 `test_start_frame` fixes the holdout after the game's initial skip. The final 10% of the fitting pool then serves as a diagnostic slice. The paper's v3 runs use `--excl_val 1` to exclude it from training. Without that attribute, the split defaults to 80/10/10.
- `STAR_PAPER_WORK` defaults to `/p/paper2/work`. The audit scripts read baseline outputs and evaluation specifications under this directory.
- `STAR_MOTION_MLP` defaults to `/r6/coinrun/motion_mlp8.pt` and selects the trained motion weights.

Use `python -m star.audit_v8 <game> <run_root> <data_root> <out_dir>` for a validation audit with the required assets. **Do not rerun the one-shot held-out test in `star/test_v8.py`.** Preserve `test_audit.json` and the original output directory. The guard checks that file in the selected directory.

## 📁 Repository Structure

- [`paper/main.pdf`](paper/main.pdf) contains the 24-page paper in Korean and links to the v4 demo.
- [`star/common.py`](star/common.py) loads frames, enforces split and episode boundaries, filters scene cuts and computes metrics.
- [`star/rf_math.py`](star/rf_math.py) defines the MMSE coefficients, velocity error and Euler time grid.
- [`star/diamond_rfx.py`](star/diamond_rfx.py) trains and evaluates `STAR-D v3` with Rectified Flow and zero LPIPS loss.
- [`star/diamond.py`](star/diamond.py) implements the baseline `STAR-D` EDM diffusion model.
- [`star/stara.py`](star/stara.py) infers discrete `STAR-A` actions with local correlation and FSQ.
- [`star/starm_canvas.py`](star/starm_canvas.py) stores tile IDs and gates recall on revisits. The external `star_m` module (`MAPS`, `CODES`, `CEN`) and `motion_mlp8.pt` are not included. Tests supply maps, codes and a player mask directly.
- [`star/test_v8.py`](star/test_v8.py) runs the one-shot held-out test.
- [`star/audit_v8.py`](star/audit_v8.py) audits the validation split.
- [`tests/`](tests/) contains CPU tests and the original README and CLI snapshots.
- [`demo/`](demo/) contains the local v3 MP4, comparison GIFs and figures.
