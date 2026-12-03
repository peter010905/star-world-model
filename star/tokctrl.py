"""Token world model (STAR + MV gate) evaluation with LAM or STAR-A actions and action-CFG on BOTH heads.
python -m star.tokctrl --dyn DIR --tok DIR --name NAME [--act stara --stara DIR] [--cfg 2.5]
Outputs (eval/sonic/tokctrl_<name>_cfg<w>/): oracle-action rollouts on the 57 test contexts (pooled PSNR / LPIPS per horizon),
9-code action-probing grid (3 starts x 9 codes x 8 steps), realised-motion direction accuracy and 8-frame displacement (px)."""
import argparse, json, os, numpy as np, torch, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from star.common import ROOT, load_frames, Windows, GAMES, psnr, lpips, seed_all
from star.models import Tokenizer, make_lam, GatedDynamics, maskgit, mv_canvas
p = argparse.ArgumentParser()
p.add_argument("--game", default="sonic"); p.add_argument("--tok", required=True); p.add_argument("--lam", default=f"{ROOT}/runs/sonic/lam_main"); p.add_argument("--dyn", required=True)
p.add_argument("--name", required=True); p.add_argument("--act", default="lam", choices=["lam", "stara"]); p.add_argument("--stara", default=None)
p.add_argument("--shift_run", default=None, help="STAR-D run dir whose action-conditioned global-shift head provides the copy canvas (fhead_best.pt)")
p.add_argument("--cfg", type=float, default=1.0); p.add_argument("--tau", type=float, default=0.5); p.add_argument("--H", type=int, default=16); p.add_argument("--n", type=int, default=128)
a = p.parse_args(); seed_all(0); Hc = 2
X = load_frames(a.game); S = GAMES[a.game]["stride"]; T = Hc + a.H; W = Windows(X, a.game, T); lo, hi = W.ranges["test"]; spacing = max(S * T, (hi - lo) // a.n)
starts = W.starts("test", n=a.n, spacing=spacing)
tok = Tokenizer(mode=json.load(open(f"{a.tok}/config.json"))["mode"]).cuda().eval(); tok.load_state_dict(torch.load(f"{a.tok}/best.pt")); i2l = tok.i2l
dc = json.load(open(f"{a.dyn}/config.json"))
if a.act == "stara":
    from star.stara import load_stara
    SA = load_stara(a.stara); NA = 9
    ids_of = lambda x: SA.codes(x[:, :-1].reshape(-1, 3, 64, 64), x[:, 1:].reshape(-1, 3, 64, 64)).reshape(x.shape[0], x.shape[1] - 1)
    vec = lambda c: torch.stack([(c // 3 - 1).float(), (c % 3 - 1).float(), torch.ones_like(c, dtype=torch.float)], -1)
    null = lambda c: torch.zeros(*c.shape, 3, device=c.device); cdim = 3
else:
    lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{a.lam}/best.pt")); NA = 16
    ids_of = lambda x: lam.quantizer.get_indices_from_latents(lam.encode(x))
    vec = lambda c: lam.quantizer.get_latents_from_indices(c); null = lambda c: torch.zeros_like(vec(c)); cdim = lam.action_dim
dyn = GatedDynamics(conditioning_dim=cdim, gate=int(dc["gate"])).cuda().eval(); dyn.load_state_dict(torch.load(f"{a.dyn}/best.pt"))
SH = None
if a.shift_run:   # reuse the STAR-D FlowHead (global integer shift, static letterbox/HUD kept) as the motion prior
    import torch.nn as nn, torch.nn.functional as F
    class FH(nn.Module):
        def __init__(self, ch=48, na=NA):
            super().__init__(); self.emb = nn.Embedding(na + 1, 64)
            self.e0 = nn.Conv2d(6, ch, 3, 1, 1); self.e1 = nn.Conv2d(ch, 2 * ch, 4, 2, 1); self.e2 = nn.Conv2d(2 * ch, 4 * ch, 4, 2, 1)
            self.film = nn.Linear(64, 2 * 4 * ch); self.m = nn.Conv2d(4 * ch, 4 * ch, 3, 1, 1)
            self.u2 = nn.ConvTranspose2d(4 * ch, 2 * ch, 4, 2, 1); self.u1 = nn.ConvTranspose2d(4 * ch, ch, 4, 2, 1); self.o = nn.Conv2d(2 * ch, 2, 3, 1, 1)
            self.gl = nn.Linear(4 * ch, 2)
        def forward(self, f2, f1, act):
            h0 = F.gelu(self.e0(torch.cat([f2, f1], 1))); h1 = F.gelu(self.e1(h0)); h2 = F.gelu(self.e2(h1))
            s_, b_ = self.film(self.emb(act))[:, :, None, None].chunk(2, 1); h2 = F.gelu(self.m(h2) * (1 + s_) + b_)
            return 4 * torch.tanh(self.gl(h2.mean((2, 3))))
    SH = FH().cuda().eval(); SH.load_state_dict(torch.load(f"{a.shift_run}/fhead_best.pt"))
    Ntr = int(0.8 * len(X)); idx_ = torch.arange(0, Ntr - S, 7, device=X.device); acc_ = torch.zeros(64, 64, device=X.device)
    for k in range(0, len(idx_), 512):
        j = idx_[k:k + 512]; acc_ += ((X[j + S].short() - X[j].short()).abs().amax(-1) < 8).float().sum(0)
    SM = (acc_ / len(idx_) > 0.97).float()[None, None]
    cm = (SM[0, 0].mean(0) < 0.99).nonzero().flatten(); rm = (SM[0, 0].mean(1) < 0.99).nonzero().flatten(); C0, C1, R0, R1 = int(cm.min()), int(cm.max()) + 1, int(rm.min()), int(rm.max()) + 1
    def shift_int(x, d):   # integer translation of the content area (border replicate), static pixels untouched
        B = x.shape[0]; out = x.clone(); sub = x[..., R0:R1, C0:C1]; H_, W_ = sub.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(H_, device=x.device), torch.arange(W_, device=x.device), indexing="ij")
        gx = (xx[None] - d[:, 0, None, None]) / (W_ - 1) * 2 - 1; gy = (yy[None] - d[:, 1, None, None]) / (H_ - 1) * 2 - 1
        out[..., R0:R1, C0:C1] = F.grid_sample(sub, torch.stack([gx, gy], -1), mode="nearest", padding_mode="border", align_corners=True)
        return SM * x + (1 - SM) * out


from star.mvlabels import VECS
VIDX = torch.zeros(625, dtype=torch.long, device="cuda")
for i_, (vy, vx) in enumerate(VECS): VIDX[(vy + 12) * 25 + (vx + 12)] = i_
moved_frac = []


class CFG:
    """wraps the dynamics so that heads() returns guided logits for both the token head and the change/MV head."""
    def __init__(self, m, w): self.m, self.w, self.mask_token = m, w, m.mask_token; self.nullc = None
    def heads(self, inp, cond):
        lc, cc = self.m.heads(inp, cond)
        if self.w == 1.0: return lc, cc
        lu, cu = self.m.heads(inp, self.nullc)
        return lu + self.w * (lc - lu), (cu + self.w * (cc - cu)) if cc is not None else None
G = CFG(dyn, a.cfg)


@torch.no_grad()
def rollout(x, A, H):
    """x [b,T,3,64,64] (first Hc used); A [b,T-1] action ids. latent+gate rollout (frame tokenizer)."""
    b = x.shape[0]; frames = [x[:, i] for i in range(Hc)]; lat = list(i2l(tok.tokenize(x[:, :Hc])).unbind(1)); acc = torch.zeros(b, 2, device=x.device)
    for h in range(H):
        t = Hc + h; ctx = torch.stack(lat[-Hc:], 1); cond = torch.stack([vec(A[:, t - 2]), vec(A[:, t - 1])], 1); G.nullc = torch.zeros_like(cond)
        inp = torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(b, 1, *ctx.shape[2:])], 1)
        _, ch = G.heads(inp, cond); kidx = tok.quantizer.get_indices_from_latents(ctx[:, -1]); canvas = frames[-1]
        if SH is not None:   # motion prior: copy canvas = action-shifted previous frame; MV head only decides copy vs regenerate
            acc = acc + SH(frames[-2], frames[-1], A[:, t - 1]); ish = acc.round(); acc = acc - ish
            canvas = shift_int(frames[-1], ish)
            pr = ch[:, -1].float().softmax(-1); known = pr[..., 0] < a.tau; kidx = tok.tokenize(canvas[:, None])[:, 0]
        elif dyn.gate == 4:   # factorised gate: mode (regen/static/moved) + dy/dx; moved patches copy the displaced patch
            c4 = ch[:, -1].float(); pm = c4[..., :3].softmax(-1); mode = pm.argmax(-1)
            known = pm[..., 0] < a.tau
            dy = c4[..., 3:16].argmax(-1) - 6; dx = c4[..., 16:29].argmax(-1) - 6
            dy = torch.where(mode == 2, dy, torch.zeros_like(dy)); dx = torch.where(mode == 2, dx, torch.zeros_like(dx))
            v = VIDX[(dy + 12) * 25 + (dx + 12)]
            canvas, known = mv_canvas(frames[-1], v, known); kidx = tok.tokenize(canvas[:, None])[:, 0]
            moved_frac.append(float(((mode == 2) & known).float().mean()))
        elif dyn.gate == 3:
            pr = ch[:, -1].float().softmax(-1); known = pr[..., 0] < a.tau; v = pr[..., 1:].argmax(-1)
            canvas, known = mv_canvas(frames[-1], v, known); kidx = tok.tokenize(canvas[:, None])[:, 0]
        else: known = torch.sigmoid(ch[:, -1]) < a.tau
        idx, nl, _, _ = maskgit(G, ctx, cond, i2l, steps=10, temp=0.5, known_idx=kidx, known_mask=known)
        nf = tok.decode(nl[:, None])[:, 0]
        km = known.reshape(b, 1, 16, 1, 16, 1).expand(b, 1, 16, 4, 16, 4).reshape(b, 1, 64, 64).float(); nf = (km * canvas + (1 - km) * nf).clamp(-1, 1)
        frames.append(nf); lat.append(nl)
    return torch.stack(frames[Hc:], 1)


out = f"{ROOT}/eval/{a.game}/tokctrl_{a.name}_cfg{a.cfg:g}" + ("_shift" if a.shift_run else ""); os.makedirs(out, exist_ok=True); res = {}
# ---- oracle-action rollouts: pooled PSNR / LPIPS per horizon ----
with torch.no_grad():
    oracle = torch.cat([ids_of(W.get(starts[k:k + 32])) for k in range(0, len(starts), 32)])
P, L, C, CL = [], [], [], []
for k in range(0, len(starts), 16):
    x = W.get(starts[k:k + 16]); pr = rollout(x, oracle[k:k + 16], a.H); gt = x[:, Hc:]
    P.append(psnr(pr, gt)); L.append(lpips(pr, gt)); C.append(psnr(x[:, Hc - 1:Hc].expand_as(gt), gt)); CL.append(lpips(x[:, Hc - 1:Hc].expand_as(gt), gt))
    if k == 0: np.savez_compressed(f"{out}/videos.npz", gt=x[:6].cpu().numpy(), pred=pr[:6].cpu().numpy())
pool = lambda v: (-10 * torch.log10((10 ** (-torch.cat(v) / 10)).mean(0))).cpu().numpy()
pp, pc = pool(P), pool(C); ll, lc = torch.cat(L).mean(0).cpu().numpy(), torch.cat(CL).mean(0).cpu().numpy()
res["rollout"] = dict(pooled_psnr=float(pp.mean()), copy_psnr=float(pc.mean()), lpips=float(ll.mean()), copy_lpips=float(lc.mean()),
                      psnr_h=[round(float(pp[h]), 2) for h in (0, 3, 7, 15)], lpips_h=[round(float(ll[h]), 3) for h in (0, 3, 7, 15)], copy_lpips_h=[round(float(lc[h]), 3) for h in (0, 3, 7, 15)])
res["rollout"]["gate_moved_frac"] = float(np.mean(moved_frac)) if moved_frac else None
print("rollout", res["rollout"], flush=True)
# ---- probing: 9 codes held for 8 steps; realised motion via Farneback ----
FG = np.load(f"{ROOT}/data/flowgt_{a.game}.npz"); FD = torch.from_numpy(FG["d"].astype(np.float32)).cuda(); thr = 0.5
tr_c = oracle[:, Hc - 1:].flatten(); tr_d = FD[(starts[:, None] + S * torch.arange(Hc - 1, T - 1, device="cuda")[None]).flatten()]
def dir_of(c, t=0.25):
    if not (tr_c == c).any(): return 4
    mx, my = tr_d[tr_c == c].mean(0).tolist(); sx = 1 if mx > t else -1 if mx < -t else 0; sy = 1 if my > t else -1 if my < -t else 0
    return 3 * (sy + 1) + (sx + 1)
probe = list(range(9)) if a.act == "stara" else torch.bincount(oracle.flatten(), minlength=NA).argsort(descending=True)[:9].tolist()
DIR = {c: dir_of(c) for c in probe}
names = {0: "up-left", 1: "up", 2: "up-right", 3: "left", 4: "static", 5: "right", 6: "down-left", 7: "down", 8: "down-right"}
img = lambda z: ((z.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
def realised(fr):
    g = [cv2.cvtColor((img(f) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for f in fr]; d = []
    for u, v in zip(g[:-1], g[1:]):
        fl = cv2.calcOpticalFlowFarneback(u, v, None, 0.5, 3, 9, 3, 5, 1.1, 0); d.append((np.median(fl[..., 0]), np.median(fl[..., 1])))
    d = np.array(d); sx = np.where(d[:, 0] > thr, 1, np.where(d[:, 0] < -thr, -1, 0)); sy = np.where(d[:, 1] > thr, 1, np.where(d[:, 1] < -thr, -1, 0))
    return 3 * (sy + 1) + (sx + 1), d.sum(0)
Hp = 8; hits, along, grids = {c: [] for c in probe}, {c: [] for c in probe}, []
ctxs = list(range(0, len(starts), max(1, len(starts) // 12)))[:12]
for n_, ci in enumerate(ctxs):
    x = W.get(starts[ci:ci + 1]).expand(len(probe), -1, -1, -1, -1).contiguous()
    A = torch.tensor(probe, device="cuda")[:, None].expand(-1, T - 1).clone(); A[:, :Hc - 1] = oracle[ci, :Hc - 1]
    R = rollout(x, A, Hp)
    for j, c in enumerate(probe):
        rc, disp = realised(torch.cat([x[j, Hc - 1:Hc], R[j]])); dd = DIR[c]; u = np.array([dd % 3 - 1, dd // 3 - 1], np.float32); nu = np.linalg.norm(u)
        hits[c].append(float((rc == dd).mean())); along[c].append(float(disp @ u / nu) if nu > 0 else float(-np.linalg.norm(disp)))
    if n_ < 3: grids.append((x[0, Hc - 1], R))
fig, ax = plt.subplots(3 * len(probe), Hp + 1, figsize=(1.25 * (Hp + 1), 1.3 * 3 * len(probe)))
for g_, (x0, R) in enumerate(grids):
    for j, c in enumerate(probe):
        r = g_ * len(probe) + j; ax[r, 0].imshow(img(x0), interpolation="nearest"); ax[r, 0].set_ylabel(f"start {g_}\n{names[DIR[c]]} (a={c})", fontsize=6)
        for k in range(Hp): ax[r, k + 1].imshow(img(R[j, k]), interpolation="nearest")
for aa in ax.flat: aa.set_xticks([]); aa.set_yticks([])
fig.suptitle(f"token STAR+MV gate, {a.act} actions, cfg={a.cfg:g}", fontsize=9); plt.tight_layout(); plt.savefig(f"{out}/probe_grid.png", dpi=130); plt.close()
gt8 = float(torch.stack([FD[starts + S * (Hc - 1 + j)] for j in range(8)], 0).sum(0).norm(dim=1).mean())
res["probe"] = dict(dir_acc={names[DIR[c]] + f"({c})": round(float(np.mean(v)), 2) for c, v in hits.items()},
                    dir_acc_moving=float(np.mean([np.mean(v) for c, v in hits.items() if DIR[c] != 4])),
                    disp8_along_px={names[DIR[c]] + f"({c})": round(float(np.mean(v)), 2) for c, v in along.items()},
                    disp8_along_moving_px=float(np.mean([np.mean(v) for c, v in along.items() if DIR[c] != 4])), gt_disp8_px=gt8)
print("probe", res["probe"], flush=True); json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
