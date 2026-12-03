"""Old vs v2 STAR-D (direct) on the two targeted failure modes only:  python -m star.v2cmp --game coinrun --old NAME=W --new NAME=W
 (a) entering-edge quality: test contexts whose real future scrolls so that new content enters at the LEFT (STAR-A h=+1 codes 6/7/8)
     or at the RIGHT (h=-1 codes 0/1/2, control); MAE on the 16-px entering strip vs ground truth, per horizon block.
 (b) long-horizon stability: full-frame LPIPS / pooled PSNR at t+1-8 / 9-16 / 17-24 with the real (STAR-A-inferred) action stream,
     and drift under a held 'static' command (mean |x_t - x_0| after 24 steps).
Both models get identical contexts, actions and sampling noise (6 Euler steps, cfg 1)."""
import argparse, json, os, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
from star.common import ROOT, load_frames, Windows, lpips, psnr
from star.dworld import DirectSim
from star.stara import load_stara
p = argparse.ArgumentParser(); p.add_argument("--game", default="coinrun"); p.add_argument("--old", required=True); p.add_argument("--new", required=True)
p.add_argument("--H", type=int, default=24); p.add_argument("--n", type=int, default=48); p.add_argument("--strip", type=int, default=16); p.add_argument("--tag", default="")
a = p.parse_args(); H = a.H; torch.manual_seed(0)
SA_RUN = {"coinrun": f"{ROOT}/runs/multi/stara_cr_s0", "zelda": f"{ROOT}/runs/multi/stara_zelda_v2e_s0"}[a.game]
mk = lambda s: DirectSim(a.game, s.split("=")[0], weights=s.split("=")[1], steps=6, cfg=1.0)
M = {"old": mk(a.old), "new": mk(a.new)}; L = M["old"].L; SA = load_stara(SA_RUN)
X = load_frames(a.game); W = Windows(X, a.game, L + H); lo, hi = W.ranges["test"]
st = W.starts("test", spacing=max(1, (hi - lo) // 600))
with torch.no_grad():
    A = []
    for k in range(0, len(st), 64):
        x = W.get(st[k:k + 64]); B = x.shape[0]
        A.append(SA.codes(x[:, :-1].reshape(-1, 3, 64, 64), x[:, 1:].reshape(-1, 3, 64, 64)).reshape(B, -1))
    A = torch.cat(A)                                                     # [N, L+H-1]; A[:, j] drives frame j+1
fut = A[:, L - 1:]; h = fut // 3 - 1                                     # horizontal component of the future actions
cats = {"left_enter": torch.nonzero((h == 1).float().mean(1) >= 0.5).flatten()[:a.n], "right_enter": torch.nonzero((h == -1).float().mean(1) >= 0.5).flatten()[:a.n],
        "all": torch.arange(len(st), device="cuda")[torch.linspace(0, len(st) - 1, a.n).long()]}
def roll(sim, x, acts, seed):
    fr = [x[:, j] for j in range(L)]; g = torch.Generator(device="cuda").manual_seed(seed); out = []
    for t in range(H):
        nf = sim.sample(torch.stack(fr[-L:], 1), acts[:, t:t + L], gen=g); fr.append(nf); out.append(nf)
    return torch.stack(out, 1)
blocks = [(0, 8), (8, 16), (16, 24)]; res = dict(game=a.game, old=a.old, new=a.new, H=H, n={k: int(len(v)) for k, v in cats.items()}); vids = {}
with torch.no_grad():
    for cat, ids in cats.items():
        if len(ids) == 0: continue
        r = {m: {"lp": [], "ps": [], "edge": []} for m in M}
        for k in range(0, len(ids), 16):
            j = ids[k:k + 16]; x = W.get(st[j]); acts = A[j]; gt = x[:, L:]
            for m, sim in M.items():
                pr = roll(sim, x, acts, 100 + k); r[m]["lp"].append(lpips(pr, gt)); r[m]["ps"].append(psnr(pr, gt))
                s = a.strip; sl = slice(0, s) if cat == "left_enter" else slice(64 - s, 64)
                r[m]["edge"].append((pr[..., sl] - gt[..., sl]).abs().mean((2, 3, 4)))
                if k == 0 and cat != "right_enter": vids[f"{cat}_{m}"] = pr[:4].cpu().numpy(); vids[f"{cat}_gt"] = x[:4, L - 1:].cpu().numpy()
        out = {}
        for m in M:
            lp, ps, ed = (torch.cat(r[m][q]).cpu().numpy() for q in ("lp", "ps", "edge"))
            pool = lambda v: float(-10 * np.log10(np.mean(10 ** (-v / 10))))
            out[m] = {f"t{b0 + 1}-{b1}": dict(lpips=float(lp[:, b0:b1].mean()), pooled_psnr=pool(ps[:, b0:b1]), edge_mae=float(ed[:, b0:b1].mean())) for b0, b1 in blocks}
        res[cat] = out; print(cat, json.dumps(out), flush=True)
    # (b2) drift under a held static command
    ids = cats["all"]; dr = {m: [] for m in M}
    for k in range(0, len(ids), 16):
        j = ids[k:k + 16]; x = W.get(st[j]); acts = A[j].clone(); acts[:, L - 1:] = 4
        for m, sim in M.items():
            pr = roll(sim, x, acts, 300 + k); dr[m].append((pr - x[:, L - 1:L]).abs().mean((2, 3, 4)))
            if k == 0: vids[f"static_{m}"] = pr[:4].cpu().numpy(); vids["static_gt"] = x[:4, L - 1:].cpu().numpy()
    res["static_drift"] = {m: {f"t{b0 + 1}-{b1}": float(torch.cat(dr[m])[:, b0:b1].mean()) for b0, b1 in blocks} for m in M}; print("static_drift", res["static_drift"])
    # (c) visual: hold the LEFT-entering code (h=+1, v=0) for 24 steps from left-entering contexts
    ids = cats["left_enter"][:4]
    if len(ids):
        x = W.get(st[ids]); acts = A[ids].clone(); acts[:, L - 1:] = 7
        for m, sim in M.items(): vids[f"hold7_{m}"] = roll(sim, x, acts, 500).cpu().numpy()
        vids["hold7_ctx"] = x[:, L - 1:L].cpu().numpy()
OUT = f"{ROOT}/eval/{a.game}/v2cmp{a.tag}"; os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1); np.savez_compressed(f"{OUT}/clips.npz", **vids)
# ---------- figures / videos
FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"
if not os.path.exists(FONT): FONT = f"{ROOT}/eval/zelda/video_campaign/NanumGothicBold.ttf"
f = lambda s: ImageFont.truetype(FONT, s); rgb = lambda v: (np.clip((np.transpose(v, (1, 2, 0)) + 1) * 127.5, 0, 255)).astype(np.uint8)
on, nn_ = a.old.split("=")[0], a.new.split("=")[0]; V = f"{ROOT}/videos/v2cmp"; os.makedirs(V, exist_ok=True)
def grid(rows, labels, path, ts=(0, 4, 8, 12, 16, 20, 24)):
    g = Image.new("RGB", (150 + len(ts) * 130, 22 + len(rows) * 130), "#101720"); d = ImageDraw.Draw(g)
    for c, t in enumerate(ts): d.text((150 + c * 130 + 64, 4), f"t={t}", font=f(12), fill="#f0f4fa", anchor="mt")
    for r, (seq, lab) in enumerate(zip(rows, labels)):
        d.text((6, 22 + r * 130 + 58), lab, font=f(12), fill="#82e3dc" if "v2" in lab else ("#d7dee8" if "GT" in lab else "#f3bf79"))
        for c, t in enumerate(ts):
            if t < len(seq): g.paste(Image.fromarray(rgb(seq[t])).resize((128, 128), Image.Resampling.NEAREST), (150 + c * 130, 22 + r * 130))
    g.save(path); print("wrote", path)
def withctx(ctx, pr): return np.concatenate([ctx, pr], 0)
for key, title in (("hold7", "hold_left_entering"), ("static", "hold_static"), ("left_enter", "real_actions_left_entering")):
    if f"{key}_old" not in vids: continue
    rows, labs = [], []
    for i in range(min(3, len(vids[f"{key}_old"]))):
        c0 = vids["hold7_ctx"][i] if key == "hold7" else vids[f"{key}_gt"][i][:1]
        if key != "hold7": rows.append(vids[f"{key}_gt"][i]); labs.append(f"#{i + 1} GT")
        rows.append(withctx(c0, vids[f"{key}_old"][i])); labs.append(f"#{i + 1} {on}")
        rows.append(withctx(c0, vids[f"{key}_new"][i])); labs.append(f"#{i + 1} {nn_} (v2)")
    grid(rows, labs, f"{V}/{a.game}_{title}{a.tag}.png")
# side-by-side MP4/GIF: GT | old | v2 on the left-entering real-action contexts (first two)
if "left_enter_old" in vids:
    for i in range(min(2, len(vids["left_enter_old"]))):
        ims = []; T = 256
        for t in range(H + 1):
            im = Image.new("RGB", (3 * T, 312), "#101720"); d = ImageDraw.Draw(im)
            d.text((3 * T // 2, 8), f"{a.game} · 미학습 테스트 · 왼쪽에서 새 장면이 들어오는 구간 · t={t:02d}/{H}", font=f(15), fill="#f0f4fa", anchor="mt")
            for c, (lab, seq) in enumerate((("Ground Truth", vids["left_enter_gt"][i]), (f"기존 {on}", withctx(vids["left_enter_gt"][i][:1], vids["left_enter_old"][i])), (f"v2 {nn_}", withctx(vids["left_enter_gt"][i][:1], vids["left_enter_new"][i])))):
                d.text((c * T + T // 2, 32), lab, font=f(15), fill=("#d7dee8", "#f3bf79", "#82e3dc")[c], anchor="mt")
                im.paste(Image.fromarray(rgb(seq[t])).resize((T, T), Image.Resampling.NEAREST), (c * T, 56))
            ims.append(im)
        name = f"{V}/{a.game}_v2cmp_left_{i}{a.tag}"
        with imageio.get_writer(name + ".mp4", fps=6, codec="libx264", macro_block_size=1, quality=None, output_params=["-crf", "14", "-movflags", "+faststart"]) as w:
            for im in ims: w.append_data(np.asarray(im))
        fr = [im.quantize(colors=256, dither=Image.Dither.NONE) for im in ims]; fr[0].save(name + ".gif", save_all=True, append_images=fr[1:], duration=167, loop=0, disposal=2)
        print("wrote", name)
