# STAR: Motion-Centric Action-Less Diffusion World Model

> **움직임이 곧 행동이다: 라벨 없는 게임 영상으로 배우는 확산 월드 모델 STAR**  
> 국민대학교 소프트웨어융합대학 메타버스컴퓨팅 기말고사 대체 프로젝트 (황규태)  
> Based on [`AlmondGod/tinyworlds`](https://github.com/AlmondGod/tinyworlds)

## 🎬 Demo Video & Paper

- **[YouTube Demo Video (Full HD)](https://youtu.be/4bbOImwTi-Y)** | **[Local MP4 (1m 17s)](demo/STAR_WorldModel_Demo.mp4)**
- **[Final Paper PDF (17 pages)](paper/main.pdf)** — Full 5-section paper including TinyWorlds Audit (F1–F7), 9-Game 3-Seed Benchmark, Real-Time 1-Step Shortcut (`48.2 FPS`), and `STAR-Layout` Map-Logic Planning (`40.4 FPS`).

### Visual Highlights

#### 1. Real-Time + Map-Logic (`STAR-Layout + Shortcut 1-step`, `40.4 FPS`, 24-Frame Rollout)
![24-Frame Map Consistency](demo/fig_maplogic_s0.png)
![24-Frame Map Consistency Animation](demo/v3_cmp_24f.gif)

#### 2. Procgen 4-Game Zero-Tuning Generalization (`Climber`, `CoinRun`, `Jumper`, `Ninja`)
![Procgen 4-Game Comparison](demo/grid_procgen_follow.gif)

#### 2. Zelda — Official TinyWorlds Public Checkpoint vs. STAR (`LPIPS -51%`, `98%` Direction Agreement)
![Zelda River Rollout](demo/zelda_cmp_rollout_1.gif)
![Zelda 5-Way Action Control](demo/zelda_probe_actions.gif)

#### 3. CoinRun Unseen Levels — Realistic Jump/Landing Control (`0%` Action Labels)
![CoinRun Realistic Control](demo/coinrun_probe_realistic.gif)

---

## 📊 Key Results (16-Frame Autoregressive Rollout)

### Procgen 4-Game Benchmark (3-Seed Mean ± Std, Retrained Official Baseline)

| Game | Copy PSNR | TinyWorlds (retrained) PSNR / LPIPS | **STAR (Ours) PSNR / LPIPS** | Donor Gap (dB) |
| :--- | :---: | :---: | :---: | :---: |
| **CoinRun** | 10.72 | 9.09 / .327 | **17.30±.23 / .059±.003** | 6.31±.37 |
| **Ninja** | 15.27 | 11.18 / .434 | **19.31±.05 / .091±.002** | 4.14±.09 |
| **Jumper** | 15.12 | 11.56 / .357 | **18.18±.10 / .107±.003** | 3.34±.03 |
| **Climber** | 16.06 | 10.15 / .396 | **17.99±.33 / .114±.002** | 2.57±.36 |

- **9-Game Overall Average** (Procgen 4 + TinyWorlds 5): LPIPS **0.348 → 0.167 (-52%, 9/9 wins)**, PSNR **13.64 → 18.28 dB (7/9 wins)**, SSIM **8/9 wins**. (Climber `res16` supplementary test: **19.95 dB / .100 LPIPS**, donor gap `4.51 dB`.)
- **Inference Speed (V100, batch 1, 64×64)**: Official TinyWorlds `2.1 FPS` → **STAR `7.2 FPS` (6-step) / `14.1 FPS` (3-step)** → **Shortcut 1-step `48.2 FPS` (~23× faster)** / **Layout+Shortcut 1-step `40.4 FPS`**.
- **Unsupervised Action Quality (`STAR-A`)**: Hidden GT button NMI **2×** vs. Official LAM (`.089 → .169` on CoinRun, 4/4 wins on Procgen).

### Extensions: Real-Time 1-Step & Map-Logic Planning (CoinRun val, 128 scenes, 24 frames)

| Method | PSNR 1–16 ↑ | LPIPS 1–16 ↓ | PSNR 17–24 ↑ | LPIPS 17–24 ↓ | Donor Gap ↑ | FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EDM 6-step (`STAR-D`, 30k) | 17.80 | .0546 | 14.55 | .1097 | 6.96 | 8.1 |
| Plain 25k (matched control) | 18.54 | .0486 | 14.32 | .1143 | 7.67 | 7.8 |
| Shortcut 1-step | 18.63 | .0479 | 15.52 | .0927 | 7.89 | **48.2** |
| **STAR-Layout (6-step)** | **19.48** | **.0391** | **16.17** | **.0809** | **8.46** | 7.6 |
| **Layout + Shortcut (1-step)** | **19.34** | **.0438** | **16.12** | **.0845** | **8.43** | **40.4** |
