# STAR: Motion-Centric Action-Less Diffusion World Model

> **움직임이 곧 행동이다: 라벨 없는 게임 영상으로 배우는 확산 월드 모델 STAR**  
> 국민대학교 소프트웨어융합대학 메타버스컴퓨팅 기말고사 대체 프로젝트 (황규태)  
> Based on [`AlmondGod/tinyworlds`](https://github.com/AlmondGod/tinyworlds)

## 🎬 Demo Video

- **[Full HD Demo Video (MP4, 1m 17s)](demo/STAR_WorldModel_Demo.mp4)** — Official TinyWorlds vs. STAR across Zelda, Procgen 4-Game Suite (`Climber`, `CoinRun`, `Jumper`, `Ninja`), CoinRun Realistic Control & 0%-Label Wall Collision Filter, Pole Position, and Pong.

### Visual Highlights

#### 1. Procgen 4-Game Zero-Tuning Generalization (`Climber`, `CoinRun`, `Jumper`, `Ninja`)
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

- **9-Game Overall Average** (Procgen 4 + TinyWorlds 5): LPIPS **0.350 → 0.168 (-52%, 9/9 wins)**, PSNR **13.64 → 18.28 dB (7/9 wins)**, SSIM **8/9 wins**.
- **Inference Speed (V100, 64×64)**: Official TinyWorlds `2.1 FPS` → **STAR `7.2 FPS` (6-step) / `14.1 FPS` (3-step)** (**3.4×–6.7× faster**).
- **Unsupervised Action Quality (`STAR-A`)**: Hidden GT button NMI **2×** vs. Official LAM (`.089 → .169` on CoinRun, 4/4 wins on Procgen).
