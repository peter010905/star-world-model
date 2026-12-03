"""Precompute per-patch motion-vector labels (H.264-style block matching) for every transition i -> i+stride.
class 0 = regenerate, class k>=1 = copy the 4x4 patch from the previous frame displaced by VECS[k-1].
Ties prefer short vectors (searched in order of |v|, a candidate must beat the incumbent by 10%).
python -m star.mvlabels --game sonic --psnr 35"""
import argparse, os, numpy as np, torch
from star.common import ROOT, load_frames, GAMES, warp
R = 12
VECS = sorted([(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)], key=lambda v: (abs(v[0]) + abs(v[1]), abs(v[0]), v))
K = len(VECS)                                                        # 625; VECS[0] == (0, 0)

def patch_mse(a, b):
    B = a.shape[0]; return (((a - b) / 2) ** 2).mean(1).reshape(B, 16, 4, 16, 4).mean((2, 4)).flatten(1)

@torch.no_grad()
def labels_for(x0, x1, thr):
    B = x0.shape[0]; best = torch.full((B, 256), 9.0, device=x0.device); cls = torch.zeros(B, 256, dtype=torch.long, device=x0.device)
    for k, (dy, dx) in enumerate(VECS):
        xs, v = warp(x0, torch.full((B,), dy, device=x0.device), torch.full((B,), dx, device=x0.device))
        e = patch_mse(xs, x1); pv = v.reshape(B, 16, 4, 16, 4).all(4).all(2).flatten(1)
        e = torch.where(pv, e, torch.full_like(e, 9.0))
        upd = e < 0.9 * best; best = torch.where(upd, e, best); cls = torch.where(upd, torch.full_like(cls, k + 1), cls)
    cls = torch.where(best < thr, cls, torch.zeros_like(cls))           # not reusable within tolerance -> regenerate
    return cls, best

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--game", required=True); p.add_argument("--psnr", type=float, default=35.0); p.add_argument("--bs", type=int, default=256)
    a = p.parse_args(); thr = 10 ** (-a.psnr / 10)
    X = load_frames(a.game); s = GAMES[a.game]["stride"]; N = len(X) - s
    out = np.zeros((N, 256), np.int16)
    for i in range(0, N, a.bs):
        j = min(N, i + a.bs); idx = torch.arange(i, j, device=X.device)
        x0 = X[idx].permute(0, 3, 1, 2).float() / 127.5 - 1; x1 = X[idx + s].permute(0, 3, 1, 2).float() / 127.5 - 1
        out[i:j] = labels_for(x0, x1, thr)[0].cpu().numpy()
        if i % (a.bs * 40) == 0: print(i, N, flush=True)
    path = f"{ROOT}/data/mv_{a.game}_psnr{int(a.psnr)}.npy"; np.save(path, out)
    c = out.astype(np.int64)
    print("saved", path, "| regenerate", round(float((c == 0).mean()), 3), "| copy (0,0)", round(float((c == 1).mean()), 3), "| moved copy", round(float((c > 1).mean()), 3))
