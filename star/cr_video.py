"""Side-by-side rollout videos from aligned eval dirs (star.evaluate / star.diamond eval share test starts).
python -m star.cr_video compare --game coinrun --out /p/videos/coinrun/compare.mp4 \
    --col "Official TinyWorlds=eval/coinrun/causal_g0_s0:pixel" --col "Ours=eval/coinrun/diam_crAr_s0_st3_cfg1:diamond"
python -m star.cr_video probe --clips /p/eval/coinrun/clips_crAr.npz --labels "noop,left,..." --out probe.mp4"""
import argparse, os, numpy as np, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["compare", "probe"]); p.add_argument("--game", default="coinrun")
p.add_argument("--col", action="append", default=[]); p.add_argument("--out", required=True); p.add_argument("--fps", type=int, default=5)
p.add_argument("--scale", type=int, default=4); p.add_argument("--clips", default=None); p.add_argument("--labels", default=None)
p.add_argument("--cfg", default="1"); p.add_argument("--title", default="")
a = p.parse_args(); a.title = a.title.replace("_", " "); ROOT = os.environ.get("STAR_ROOT", "/p"); S = a.scale
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
except OSError: FONT = ImageFont.load_default()
u8 = lambda f: (np.clip((np.transpose(f, (1, 2, 0)) + 1) * 127.5, 0, 255)).astype(np.uint8)
def tile(f, label=None, border=None):
    im = Image.fromarray(u8(f)).resize((64 * S, 64 * S), Image.NEAREST); c = Image.new("RGB", (64 * S + 8, 64 * S + 30), (20, 20, 20))
    c.paste(im, (4, 26)); d = ImageDraw.Draw(c)
    if border: d.rectangle([2, 24, 64 * S + 5, 64 * S + 27], outline=border, width=3)
    if label: d.text((6, 4), label, fill=(240, 240, 240), font=FONT)
    return np.asarray(c)
def bar(text, w):
    c = Image.new("RGB", (w, 26), (0, 0, 0)); ImageDraw.Draw(c).text((8, 5), text, fill=(255, 220, 90), font=FONT); return np.asarray(c)
def write(frames, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); h, w = frames[0].shape[:2]; h2, w2 = h + h % 2, w + w % 2
    frames = [np.pad(f, ((0, h2 - h), (0, w2 - w), (0, 0))) for f in frames]
    imageio.mimwrite(path, frames, fps=a.fps, codec="libx264", quality=8, macro_block_size=1); print("wrote", path, len(frames), "frames")
if a.cmd == "compare":
    cols = []
    for c in a.col:
        lab, rest = c.split("=", 1); lab = lab.replace("_", " "); d, key = rest.rsplit(":", 1); z = np.load(os.path.join(ROOT, d, "videos.npz")); cols.append((lab, z[key], z["gt"]))
    gt = cols[0][2]
    for _, _, g in cols[1:]: assert np.allclose(g[:, 2:], gt[:, 2:], atol=1e-2), "eval dirs are not aligned"
    n, T = gt.shape[0], gt.shape[1] - 2; allf = []
    for i in range(n):
        for t in range(-1, T):   # t=-1: last context frame shown in every column
            row = [tile(gt[i, 2 + t] if t >= 0 else gt[i, 1], "Ground truth", (90, 200, 90))]
            for lab, v, _ in cols: row.append(tile(v[i, t] if t >= 0 else gt[i, 1], lab, (90, 150, 255) if "Ours" in lab else (200, 90, 90)))
            r = np.concatenate(row, 1); tt = "context (real)" if t < 0 else f"t+{t + 1}  (model only sees the context + actions)"
            allf.append(np.concatenate([bar(f"{a.title}  clip {i + 1}/{n}   {tt}", r.shape[1]), r], 0))
        allf += [allf[-1]] * a.fps   # hold last frame 1 s
    write(allf, a.out)
else:
    z = np.load(a.clips); labs = [l.replace("_", " ") for l in (open(a.labels[1:]).read().strip() if a.labels.startswith("@") else a.labels).split(",")]; keys = sorted({k.split("_")[1] for k in z.files if k.startswith("probe_") and k.endswith(f"_cfg{a.cfg}")}, key=int)
    allf = []
    for k in keys:
        v = z[f"probe_{k}_cfg{a.cfg}"].astype(np.float32)   # [n_codes, 1+H, 3,64,64]
        for t in range(v.shape[1]):
            r = np.concatenate([tile(v[j, t], labs[j], (90, 150, 255)) for j in range(len(v))], 1)
            tt = "start (real)" if t == 0 else f"t+{t}: same action held"
            allf.append(np.concatenate([bar(f"{a.title}  start {int(k) + 1}/{len(keys)}   {tt}", r.shape[1]), r], 0))
        allf += [allf[-1]] * a.fps
    write(allf, a.out)
