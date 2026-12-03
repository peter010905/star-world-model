"""Render comparison / play videos.
python -m star.render --game sonic --mode compare --n 4 --H 32
python -m star.render --game sonic --mode play --keys "RRRRUURRRR  LLLL"   (R/L/U/D/space)"""
import argparse, json, os, glob, numpy as np, torch, cv2, imageio
from star.common import ROOT, load_frames, Windows, psnr
from star.sim import load_run, WorldSim
from star.models import Tokenizer, make_lam, GatedDynamics
p = argparse.ArgumentParser(); p.add_argument("--game", required=True); p.add_argument("--mode", default="compare")
p.add_argument("--n", type=int, default=4); p.add_argument("--H", type=int, default=32); p.add_argument("--keys", default="")
p.add_argument("--seed", type=int, default=0); p.add_argument("--fps", type=int, default=6); p.add_argument("--ctx", type=int, default=-1)
a = p.parse_args(); torch.manual_seed(a.seed)
R = f"{ROOT}/runs/{a.game}"; out = f"{ROOT}/videos/{a.game}"; os.makedirs(out, exist_ok=True)
X = load_frames(a.game); W = Windows(X, a.game, 2 + a.H)
lam_dir = f"{R}/lam_base_s0"
sims = {"Baseline (official arch, retrained)": dict(run=(f"{R}/tok_causal_s0", lam_dir, f"{R}/dyn_causal_g0_s{a.seed}"), rollout="pixel", gate=False),
        "STAR (ours)": dict(run=(f"{R}/tok_star_s0", lam_dir, f"{R}/dyn_star_g1_s{a.seed}"), rollout="latent", gate=True)}
def public_sonic():
    """load the PUBLIC sonic checkpoints into the same wrappers (identical module names)."""
    D = f"{ROOT}/ckpt_public/sonic"; ld = lambda pat: torch.load(glob.glob(f"{D}/*{pat}*.pth")[0], map_location="cuda", weights_only=False)["model"]
    tok = Tokenizer(mode="causal").cuda().eval(); tok.load_state_dict(ld("video_tokenizer"))
    lam = make_lam().cuda().eval(); lam.load_state_dict(ld("latent_actions"))
    dyn = GatedDynamics(conditioning_dim=lam.action_dim, gate=False).cuda().eval(); dyn.load_state_dict(ld("dynamics"))
    return tok, lam, dyn
def up(f, s=4):
    x = ((f[0].clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).byte().cpu().numpy(); return np.kron(x, np.ones((s, s, 1), dtype=np.uint8))
def panel(img, title, sub=""):
    h, w = img.shape[:2]; c = np.full((h + 44, w, 3), 18, np.uint8); c[44:] = img
    cv2.putText(c, title[:34], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(c, sub, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 220, 255), 1, cv2.LINE_AA); return c
def write(path, frames):
    imageio.mimwrite(path, frames, fps=a.fps, codec="libx264", quality=9, macro_block_size=1); print("wrote", path, len(frames))
lo, hi = W.ranges["test"]
if a.mode == "compare":
    names = list(sims) + (["Public checkpoint (HF)"] if a.game == "sonic" else [])
    models = {k: WorldSim(*load_run(*v["run"]), rollout=v["rollout"], gate=v["gate"], seed=a.seed) for k, v in sims.items()}
    if a.game == "sonic": models["Public checkpoint (HF)"] = WorldSim(*public_sonic(), rollout="pixel", gate=False, seed=a.seed)
    starts = torch.linspace(lo, hi - 1, a.n + 2, device="cuda").long()[1:-1] if a.ctx < 0 else torch.tensor([a.ctx], device="cuda")
    for ci, st in enumerate(starts):
        x = W.get(st[None]); lamm = models["STAR (ours)"].lam
        acts = lamm.quantizer.get_indices_from_latents(lamm.encode(x))[0, 1:1 + a.H].tolist()
        for m in models.values(): m.reset(x[:, :2])
        frames = []; order = ["Ground truth"] + [n for n in ["Public checkpoint (HF)"] + list(sims) if n in models]
        for h in range(a.H):
            gt = x[:, 2 + h]; row = [panel(up(gt), "Ground truth", f"t+{h+1}")]
            for n in order[1:]:
                m = models[n]
                if n == "Public checkpoint (HF)":   # public model has its own LAM: re-infer its oracle action from GT
                    pa = m.lam.quantizer.get_indices_from_latents(m.lam.encode(x[:, 1 + h:3 + h]))[0, -1].item(); f = m.step(pa)
                else:
                    f = m.step(acts[h])
                row.append(panel(up(f), n, f"PSNR {float(psnr(f, gt)):.1f} dB"))
            frames.append(np.concatenate(row, 1))
        write(f"{out}/compare_ctx{int(st)}_H{a.H}.mp4", [frames[0]] * 3 + frames + [frames[-1]] * 6)
else:
    atlas = [r for r in json.load(open(f"{ROOT}/eval/{a.game}/action_atlas.json")) if r.get("count", 0)]
    best = lambda key, sign: max([r for r in atlas if r[key] * sign > 0] or atlas, key=lambda r: r[key] * sign)["action"]
    stay = min(atlas, key=lambda r: abs(r["mean_dx"]) + abs(r["mean_dy"]))["action"]
    KEY = {"R": best("mean_dx", -1), "L": best("mean_dx", 1), "U": best("mean_dy", 1), "D": best("mean_dy", -1), " ": stay}
    SYM = {"R": "RIGHT ->", "L": "<- LEFT", "U": "UP ^", "D": "DOWN v", " ": "(none)"}
    models = {k: WorldSim(*load_run(*v["run"]), rollout=v["rollout"], gate=v["gate"], seed=a.seed) for k, v in sims.items()}
    st = torch.tensor([a.ctx if a.ctx >= 0 else (lo + hi) // 2], device="cuda"); x = W.get(st[None][0][None])
    for m in models.values(): m.reset(x[:, :2])
    frames = []
    for i, k in enumerate(a.keys):
        row = []
        for n, m in models.items():
            f = m.step(KEY[k]); row.append(panel(up(f), n, f"key: {SYM[k]}  (latent a{KEY[k]})"))
        frames.append(np.concatenate(row, 1))
    write(f"{out}/play_{a.keys.replace(' ', '_')[:20]}_ctx{int(st)}.mp4", frames)
