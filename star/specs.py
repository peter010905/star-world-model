"""Model spec + single-stream inference speed table (paper/auto/model_specs.md).  python -m star.specs
Official TinyWorlds (tokenizer + LAM + MaskGIT dynamics, pixel rollout, 10 steps) vs Ours (STAR-D direct, 6 / 3 Euler steps).
Both are timed in the same process, interleaved, batch 1, after warm-up; the V100 is shared with training jobs, so absolute numbers are conservative."""
import json, time, subprocess, numpy as np, torch
from star.common import ROOT, load_frames, Windows
from star.sim import load_run, WorldSim
from star.dworld import DirectSim
from star.stara import load_stara
R = f"{ROOT}/runs/coinrun"; n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
tok, lam, dyn = load_run(f"{R}/tok_causal_s0", f"{R}/lam_base_s0", f"{R}/dyn_causal_g0_s0"); off = WorldSim(tok, lam, dyn, rollout="pixel", gate=False)
ours6 = DirectSim("coinrun", "crAd", ckpt=40000, weights=f"{ROOT}/keep/crAd_ema_40000.pt", steps=6)
SA = load_stara(f"{ROOT}/runs/multi/stara_cr_s0")
enc = sum(p.numel() for k, p in SA.named_parameters() if not k.startswith(("d_", "d1", "d2", "u1", "u2"))) / 1e6; dec = sum(p.numel() for k, p in SA.named_parameters() if k.startswith(("d_", "d1", "d2", "u1", "u2"))) / 1e6
X = load_frames("coinrun"); W = Windows(X, "coinrun", 4); lo, hi = W.ranges["test"]; ctx = W.get(torch.tensor([lo + 1000], device="cuda"))
def t_off(k):
    off.reset(ctx[:, :2]); torch.cuda.synchronize(); ts = []
    for i in range(k): t0 = time.time(); off.step(i % 8); torch.cuda.synchronize(); ts.append(time.time() - t0)
    return ts
def t_ours(k, steps):
    ours6.steps = steps; ours6.reset(ctx, torch.full((1, 4), 4, device="cuda")); torch.cuda.synchronize(); ts = []
    for i in range(k): t0 = time.time(); ours6.step(i % 9); torch.cuda.synchronize(); ts.append(time.time() - t0)
    return ts
with torch.no_grad():
    t_off(5); t_ours(5, 6)                                                       # warm-up
    O, U6, U3 = [], [], []
    for r in range(5): O += t_off(20); U6 += t_ours(20, 6); U3 += t_ours(20, 3)   # interleaved rounds
med = lambda v: 1000 * float(np.median(v))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
res = dict(official=dict(tok=n(tok), lam=n(lam), dyn=n(dyn), ms=med(O)), ours=dict(stard=ours6.params() / 1e6, stara_enc=enc, stara_dec=dec, ms6=med(U6), ms3=med(U3)), gpu=gpu)
o, u = res["official"], res["ours"]
md = ["| | Official TinyWorlds (retrained on CoinRun) | Ours (STAR-A + STAR-D, 6-step) | Ours, 3-step |", "|---|---|---|---|",
      f"| Parameters used at play time | {o['tok'] + o['dyn']:.1f}M (tokenizer {o['tok']:.1f}M + dynamics {o['dyn']:.1f}M) | {u['stard']:.1f}M (STAR-D U-Net) | same |",
      f"| Parameters for action labelling (training only) | LAM {o['lam']:.1f}M | STAR-A {u['stara_enc']:.2f}M encoder (+{u['stara_dec']:.2f}M decoder, training only) | same |",
      "| Resolution | 64×64 RGB | 64×64 RGB | 64×64 RGB |",
      "| Generation per frame | tokenize context → MaskGIT 10 steps → decode | 6 Euler steps (EDM), pixels directly | 3 Euler steps |",
      f"| Latency (batch 1, median) | {o['ms']:.1f} ms/frame | {u['ms6']:.1f} ms/frame | {u['ms3']:.1f} ms/frame |",
      f"| Speed | {1000 / o['ms']:.1f} FPS | {1000 / u['ms6']:.1f} FPS | {1000 / u['ms3']:.1f} FPS |",
      "", f"Measured on a shared NVIDIA V100 (other training jobs running: {'; '.join(gpu)}); both models timed interleaved in one process, 100 frames each after warm-up, fp32."]
open(f"{ROOT}/paper/auto/model_specs.md", "w").write("\n".join(md) + "\n"); json.dump(res, open(f"{ROOT}/paper/auto/model_specs.json", "w"), indent=1); print("\n".join(md))
