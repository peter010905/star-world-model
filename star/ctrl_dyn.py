"""Controllability of token world models (official recipe / STAR+MV): same start, different action sequences.
python -m star.ctrl_dyn --tok DIR --lam DIR --dyn DIR --mode pixel|latent+gate --name NAME
Action sequences: (a) 4 most frequent latent actions held constant, (b) 4 real action sequences taken from other test contexts.
Reports spread (mean |x_a - x_b| between futures of different actions) and motion (mean |x_t - x_start|), and saves figures."""
import argparse, json, os, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from star.common import ROOT, load_frames, Windows, seed_all
from star.models import Tokenizer, make_lam, GatedDynamics, maskgit, mv_canvas
p = argparse.ArgumentParser()
p.add_argument("--game", default="sonic"); p.add_argument("--tok", required=True); p.add_argument("--lam", required=True); p.add_argument("--dyn", required=True)
p.add_argument("--mode", default="pixel"); p.add_argument("--name", required=True); p.add_argument("--H", type=int, default=16); p.add_argument("--n", type=int, default=128)
p.add_argument("--tau", type=float, default=0.5)
a = p.parse_args(); seed_all(0); Hc = 2
X = load_frames(a.game); T = Hc + a.H; W = Windows(X, a.game, T); lo, hi = W.ranges["test"]; spacing = max(W.s * T, (hi - lo) // a.n)
starts = W.starts("test", n=a.n, spacing=spacing)
tc = json.load(open(f"{a.tok}/config.json")); tok = Tokenizer(mode=tc["mode"]).cuda().eval(); tok.load_state_dict(torch.load(f"{a.tok}/best.pt"))
lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{a.lam}/best.pt"))
dc = json.load(open(f"{a.dyn}/config.json")); dyn = GatedDynamics(conditioning_dim=lam.action_dim, gate=int(dc["gate"])).cuda().eval(); dyn.load_state_dict(torch.load(f"{a.dyn}/best.pt"))
i2l = tok.i2l; alat = lambda i: lam.quantizer.get_latents_from_indices(i); gate = "gate" in a.mode; latent = a.mode.startswith("latent")

@torch.no_grad()
def rollout(x, A):
    """x [b,T,3,64,64]; A [b,T-1] action ids (A[:, t-1] drives frame t)."""
    if a.mode == "copy": return x[:, Hc - 1:Hc].expand(-1, a.H, -1, -1, -1)
    if a.mode == "gt": return x[:, Hc:]
    b = x.shape[0]; frames = [x[:, i] for i in range(Hc)]; lat = list(i2l(tok.tokenize(x[:, :Hc])).unbind(1))
    for h in range(a.H):
        t = Hc + h
        ctx = torch.stack(lat[-Hc:], 1) if latent else i2l(tok.tokenize(torch.stack(frames[-Hc:], 1)))
        cond = torch.stack([alat(A[:, t - 2]), alat(A[:, t - 1])], 1)
        known = None; kidx = tok.quantizer.get_indices_from_latents(ctx[:, -1]); canvas = frames[-1]
        if gate:
            _, ch = dyn.heads(torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(b, 1, *ctx.shape[2:])], 1), cond)
            if dyn.gate == 3:
                pr = ch[:, -1].float().softmax(-1); known = pr[..., 0] < a.tau; vec = pr[..., 1:].argmax(-1)
                canvas, known = mv_canvas(frames[-1], vec, known); kidx = tok.tokenize(canvas[:, None])[:, 0]
            else: known = torch.sigmoid(ch[:, -1]) < a.tau
        idx, nl, _, _ = maskgit(dyn, ctx, cond, i2l, steps=10, temp=0.5, known_idx=kidx, known_mask=known)
        if latent: nf = tok.decode(torch.stack(lat[-(Hc - 1):] + [nl], 1))[:, -1] if tok.mode == "causal" else tok.decode(nl[:, None])[:, 0]
        else: nf = tok.decode(torch.cat([ctx, nl[:, None]], 1))[:, -1]
        if gate:
            km = known.reshape(b, 1, 16, 1, 16, 1).expand(b, 1, 16, 4, 16, 4).reshape(b, 1, 64, 64).float(); nf = km * canvas + (1 - km) * nf
        frames.append(nf.clamp(-1, 1)); lat.append(nl)
    return torch.stack(frames[Hc:], 1)

with torch.no_grad():
    ids = torch.cat([lam.quantizer.get_indices_from_latents(lam.encode(W.get(starts[k:k+32]))) for k in range(0, len(starts), 32)])
freq = torch.bincount(ids.flatten(), minlength=16); top = freq.argsort(descending=True)[:4].tolist()
out = f"{ROOT}/eval/{a.game}/ctrldyn_{a.name}"; os.makedirs(out, exist_ok=True)
img = lambda x: ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
res = {"top_actions": top}
for kind in ("const", "real"):
    spread, motion, gt_motion, acc = [], [], [], []
    for ci in range(8):
        x = W.get(starts[ci:ci + 1]).expand(4, -1, -1, -1, -1).contiguous()
        if kind == "const": A = torch.tensor(top, device="cuda")[:, None].expand(-1, T - 1).clone()
        else: A = ids[[(ci + 7 * (j + 1)) % len(ids) for j in range(4)]].clone()
        A[:, :Hc - 1] = ids[ci, :Hc - 1]
        R = rollout(x, A)
        with torch.no_grad():   # action recoverability: does the LAM read the commanded action back from the generated video?
            inf = lam.quantizer.get_indices_from_latents(lam.encode(torch.cat([x[:, :Hc], R], 1)))
        acc.append(float((inf[:, Hc - 1:] == A[:, Hc - 1:]).float().mean()))
        spread.append(float((R[:, None] - R[None]).abs().mean((2, 3, 4, 5)).sum() / 12))
        motion.append(float((R - x[:, 1:2]).abs().mean())); gt_motion.append(float((x[0, Hc:] - x[0, 1:2]).abs().mean()))
        if ci < 2:
            Hs = [1, 4, 8, 16]; fig, ax = plt.subplots(4, len(Hs) + 1, figsize=(1.6 * (len(Hs) + 1), 6.6))
            for j in range(4):
                ax[j, 0].imshow(img(x[0, 1]), interpolation="nearest"); ax[j, 0].set_ylabel(f"{kind} seq {j}" + (f"\naction {top[j]}" if kind == "const" else ""), fontsize=7)
                for k, h in enumerate(Hs): ax[j, k + 1].imshow(img(R[j, h - 1]), interpolation="nearest")
            for aa in ax.flat: aa.set_xticks([]); aa.set_yticks([])
            for k, h in enumerate(["start"] + [f"t+{h}" for h in Hs]): ax[0, k].set_title(h, fontsize=8)
            fig.suptitle(f"{a.name} ({a.mode}) - {kind} actions", fontsize=9); plt.tight_layout(); plt.savefig(f"{out}/{kind}_ctx{ci}.png", dpi=140); plt.close()
    res[kind] = dict(spread=float(np.mean(spread)), motion=float(np.mean(motion)), gt_motion=float(np.mean(gt_motion)), action_acc=float(np.mean(acc)))
json.dump(res, open(f"{out}/summary.json", "w"), indent=1); print(a.name, res)
