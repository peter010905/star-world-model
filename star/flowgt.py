"""Optical-flow pseudo ground-truth actions (no ROM / controller logs available).
For every transition i -> i+stride: Farneback dense flow on grayscale 64x64, global motion = median (dx, dy) over pixels,
9-way direction code = 3*(sy+1) + (sx+1) with sx,sy in {-1,0,+1} (|d| > thr px), code 4 = static.
python -m star.flowgt --game sonic                 # writes data/flowgt_<game>.npz
python -m star.flowgt --game sonic --probe LAMDIR  # NMI / probe accuracy of a latent-action model vs the pseudo-GT (test split)"""
import argparse, os, json, numpy as np, torch
from multiprocessing import Pool
from star.common import ROOT, load_frames, GAMES, Windows
p = argparse.ArgumentParser(); p.add_argument("--game", default="sonic"); p.add_argument("--thr", type=float, default=0.5)
p.add_argument("--probe", default=None); p.add_argument("--kind", default="lam", choices=["lam", "stara"])
a = p.parse_args()
OUT = f"{ROOT}/data/flowgt_{a.game}.npz"


_X = None
def flow_chunk(args):
    import cv2
    idx, S = args; X = _X
    res = np.zeros((len(idx), 2), np.float32)
    for k, i in enumerate(idx):
        g0 = cv2.cvtColor(X[i], cv2.COLOR_RGB2GRAY); g1 = cv2.cvtColor(X[i + S], cv2.COLOR_RGB2GRAY)
        f = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 9, 3, 5, 1.1, 0)
        res[k] = np.median(f[..., 0]), np.median(f[..., 1])
    return res


def codes_from(d, thr):
    sx = np.where(d[:, 0] > thr, 1, np.where(d[:, 0] < -thr, -1, 0)); sy = np.where(d[:, 1] > thr, 1, np.where(d[:, 1] < -thr, -1, 0))
    return (3 * (sy + 1) + (sx + 1)).astype(np.int64)


def nmi(x, y):
    from collections import Counter
    n = len(x); cx, cy, cxy = Counter(x.tolist()), Counter(y.tolist()), Counter(zip(x.tolist(), y.tolist()))
    H = lambda c: -sum(v / n * np.log(v / n) for v in c.values())
    I = sum(v / n * np.log((v / n) / (cx[i] / n * cy[j] / n)) for (i, j), v in cxy.items())
    return float(2 * I / max(H(cx) + H(cy), 1e-9))


if a.probe is None:
    X = load_frames(a.game, "cpu").numpy(); S = GAMES[a.game]["stride"]; N = len(X) - S
    _X = X                                                     # shared with forked workers (no per-chunk pickling)
    chunks = [(np.arange(i, min(N, i + 2000)), S) for i in range(0, N, 2000)]
    with Pool(32) as pool: d = np.concatenate(pool.map(flow_chunk, chunks))
    c = codes_from(d, a.thr); np.savez_compressed(OUT, d=d.astype(np.float16), code=c, thr=a.thr)
    h = np.bincount(c, minlength=9) / len(c)
    print("saved", OUT, "| code hist (3x3, rows=dy -,0,+ ; cols=dx -,0,+):\n", np.round(h.reshape(3, 3), 3))
else:
    z = np.load(OUT); code = z["code"]; X = load_frames(a.game); S = GAMES[a.game]["stride"]
    W = Windows(X, a.game, 2); lo, hi = W.ranges["test"]; st = torch.arange(lo, hi, device="cuda")
    if a.kind == "lam":
        from star.models import make_lam
        m = make_lam().cuda().eval(); m.load_state_dict(torch.load(f"{a.probe}/best.pt"))
        enc = lambda x: m.quantizer.get_indices_from_latents(m.encode(x))[:, 0]
    else:
        from star.stara import load_stara
        m = load_stara(a.probe); enc = lambda x: m.codes(x[:, 0], x[:, 1])
    ids = []
    with torch.no_grad():
        for k in range(0, len(st), 512): ids.append(enc(W.get(st[k:k + 512])).cpu())
    ids = torch.cat(ids).numpy(); g = code[lo:hi][:len(ids)]
    # probe: map each latent code to its majority pseudo-GT direction (fit on first half, test on second half)
    half = len(ids) // 2; mp = {}
    for c in np.unique(ids[:half]): mp[c] = np.bincount(g[:half][ids[:half] == c], minlength=9).argmax()
    pred = np.array([mp.get(c, np.bincount(g[:half]).argmax()) for c in ids[half:]])
    maj = float((g[half:] == np.bincount(g[:half]).argmax()).mean())
    moving = g[half:] != 4
    res = dict(nmi=nmi(ids, g), probe_acc=float((pred == g[half:]).mean()), majority_baseline=maj,
               probe_acc_moving=float((pred[moving] == g[half:][moving]).mean()), n=int(len(ids)), codes_used=int(len(np.unique(ids))))
    ga = f"{ROOT}/data/{a.game}_actions.npy"
    if os.path.exists(ga):   # ground-truth buttons (procgen): action at frame i produces frame i+1
        GA = np.load(ga)[GAMES[a.game]["skip"]:][lo:hi][:len(ids)].astype(np.int64)
        mg = {c: np.bincount(GA[:half][ids[:half] == c], minlength=6).argmax() for c in np.unique(ids[:half])}
        pg = np.array([mg.get(c, np.bincount(GA[:half]).argmax()) for c in ids[half:]])
        res.update(gt_nmi=nmi(ids, GA), gt_probe_acc=float((pg == GA[half:]).mean()), gt_majority=float((GA[half:] == np.bincount(GA[:half]).argmax()).mean()),
                   gt_code_x_action={int(c): np.bincount(GA[ids == c], minlength=6).tolist() for c in np.unique(ids)})
    print(a.probe, res); json.dump(res, open(f"{a.probe}/flowprobe_{a.game}.json", "w"), indent=1)
