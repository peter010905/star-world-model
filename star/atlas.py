"""Action Atlas: what does each unsupervised latent action do? (global shift by phase correlation + change mass)
python -m star.atlas --game sonic"""
import argparse, json, os, numpy as np, torch
from star.common import ROOT, load_frames, Windows
from star.models import make_lam
p = argparse.ArgumentParser(); p.add_argument("--game", required=True); p.add_argument("--lam", default=None); a = p.parse_args()
lam_dir = a.lam or f"{ROOT}/runs/{a.game}/lam_base_s0"
lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{lam_dir}/best.pt"))
X = load_frames(a.game); W = Windows(X, a.game, 2)
starts = W.starts("val", spacing=1)[:20000:2]
def shift(f0, f1):
    g0, g1 = f0.mean(1), f1.mean(1)                                   # grayscale [B,64,64]
    F0, F1 = torch.fft.fft2(g0 - g0.mean((1, 2), keepdim=True)), torch.fft.fft2(g1 - g1.mean((1, 2), keepdim=True))
    R = F0 * F1.conj(); R = R / R.abs().clamp_min(1e-6); r = torch.fft.ifft2(R).real
    k = r.flatten(1).argmax(1); dy, dx = k // 64, k % 64
    dy = torch.where(dy > 32, dy - 64, dy); dx = torch.where(dx > 32, dx - 64, dx)
    return -dx.float(), -dy.float()                                    # content motion (positive dx = content moves right)
ids, dxs, dys, mags, ex = [], [], [], [], {}
with torch.no_grad():
    for k in range(0, len(starts), 128):
        s = starts[k:k+128]; x = W.get(s)
        i = lam.quantizer.get_indices_from_latents(lam.encode(x))[:, 0]
        dx, dy = shift(x[:, 0], x[:, 1]); m = (x[:, 1] - x[:, 0]).abs().mean((1, 2, 3))
        ids.append(i); dxs.append(dx); dys.append(dy); mags.append(m)
        for j in range(len(s)):
            ex.setdefault(int(i[j]), [])
            if len(ex[int(i[j])]) < 4: ex[int(i[j])].append(int(s[j]))
ids, dxs, dys, mags = [torch.cat(v).cpu().numpy() for v in (ids, dxs, dys, mags)]
atlas = []
for aid in range(16):
    m = ids == aid
    if m.sum() == 0: atlas.append(dict(action=aid, count=0)); continue
    dx, dy = float(np.median(dxs[m])), float(np.median(dys[m]))
    atlas.append(dict(action=aid, count=int(m.sum()), frac=float(m.mean()), median_dx=dx, median_dy=dy,
                      mean_dx=float(dxs[m].mean()), mean_dy=float(dys[m].mean()), change=float(mags[m].mean()), examples=ex.get(aid, [])))
# name actions: camera moves opposite to the player in side-scrollers, so we report content motion and let the demo label it
for r in atlas:
    if not r["count"]: continue
    dx, dy = r["mean_dx"], r["mean_dy"]
    if abs(dx) < 0.5 and abs(dy) < 0.5: r["label"] = "stay" if r["change"] < np.median(mags) else "animate"
    elif abs(dx) >= abs(dy): r["label"] = "scroll-left (move right)" if dx < 0 else "scroll-right (move left)"
    else: r["label"] = "scroll-up (move down)" if dy < 0 else "scroll-down (move up/jump)"
os.makedirs(f"{ROOT}/eval/{a.game}", exist_ok=True); json.dump(atlas, open(f"{ROOT}/eval/{a.game}/action_atlas.json", "w"), indent=1)
for r in atlas:
    if r["count"]: print(r["action"], r["count"], round(r["frac"], 3), r["label"], round(r["mean_dx"], 2), round(r["mean_dy"], 2), round(r["change"], 4))
