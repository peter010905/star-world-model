"""STAR-R: motion-compensated pixel refiner on top of the STAR token proposal.

x_t = m * warp(x_{t-1}, f) + (1 - m) * (p_t + r)
  p_t : STAR dynamics proposal (one-pass argmax tokens -> frame decoder), conditioned on the latent action
  f   : dense flow (px), m: occlusion/reuse mask, r: residual   -- predicted by an action-FiLM U-Net
Inspired by SDC-Net (Reda+ ECCV'18), DMVFN (Hu+ CVPR'23), Delta-IRIS (Micheli+ ICML'24), DIAMOND (Alonso+ NeurIPS'24).
The head is initialised so that x_t == x_{t-1} (copy) at step 0.

train: python -m star.refine train --name r_full --seed 0 [--noprop 1 --noflow 1 --noact 1 --K 4 --lp 0.1]
eval : python -m star.refine eval  --name r_full --seed 0
"""
import argparse, json, os, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from star.common import ROOT, load_frames, Windows, psnr, ssim, lpips, seed_all, JsonLog
from star.models import Tokenizer, make_lam, GatedDynamics, maskgit, mv_canvas

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "eval", "ctrl", "pmrf_train", "pmrf_eval"]); p.add_argument("--name", required=True); p.add_argument("--seed", type=int, default=0)
p.add_argument("--game", default="sonic"); p.add_argument("--tok", default=f"{ROOT}/runs/sonic/tok_star_s0")
p.add_argument("--lam", default=f"{ROOT}/runs/sonic/lam_main"); p.add_argument("--dyn", default=None)
p.add_argument("--noprop", type=int, default=0); p.add_argument("--noflow", type=int, default=0); p.add_argument("--noact", type=int, default=0)
p.add_argument("--K", type=int, default=4); p.add_argument("--lp", type=float, default=0.1); p.add_argument("--steps", type=int, default=20000)
p.add_argument("--bs", type=int, default=32); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--ch", type=int, default=64)
p.add_argument("--H", type=int, default=16); p.add_argument("--n", type=int, default=128)
p.add_argument("--ema", type=float, default=0.0, help="EMA decay of refiner weights (0 = off); val/checkpoints use EMA weights")
p.add_argument("--val_every", type=int, default=2000)
p.add_argument("--gan", type=float, default=0.0, help="weight of conditional PatchGAN hinge loss (0 = off)"); p.add_argument("--gan_start", type=int, default=1000)
p.add_argument("--hard", type=int, default=0, help="1: nearest warp + hard mask (straight-through in training)")
p.add_argument("--post", default="none", choices=["none", "palette", "tokproj", "tokproj+palette"], help="eval-time output projection")
p.add_argument("--post_loop", type=int, default=0, help="1: feed the projected frame back into the rollout")
p.add_argument("--pal_k", type=int, default=256)
p.add_argument("--pm_tag", default="pmrf"); p.add_argument("--pm_sigma", type=float, default=0.05, help="PMRF source noise (on [-1,1] scale)")
p.add_argument("--pm_steps", default="1,2,4,8"); p.add_argument("--pm_K", type=int, default=4); p.add_argument("--pm_iters", type=int, default=4000)
p.add_argument("--pm_base", default=None, help="eval: base STAR-R run name whose means are refined (default: --name)")
p.add_argument("--prop", default="argmax", choices=["argmax", "maskgit", "mvgate"]); p.add_argument("--prop_steps", type=int, default=4); p.add_argument("--tau", type=float, default=0.5); p.add_argument("--save_videos", type=int, default=6)
a = p.parse_args(); seed_all(a.seed)
RUN = f"{ROOT}/runs/{a.game}/ref_{a.name}_s{a.seed}"
if a.cmd in ("eval", "ctrl", "pmrf_train", "pmrf_eval"):
    cfg = json.load(open(f"{RUN}/config.json"))
    hard_eval = a.hard; prop_cli = a.prop
    for k in ("noprop", "noflow", "noact", "ch", "dyn", "tok", "lam"): setattr(a, k, cfg[k])
    a.prop_train = cfg.get("prop", "argmax"); a.prop = a.prop_train if prop_cli == "argmax" else prop_cli
    a.prop_steps = cfg.get("prop_steps", a.prop_steps)
    a.hard = max(hard_eval, cfg.get("hard", 0))
a.dyn = a.dyn or f"{ROOT}/runs/{a.game}/dyn_star_g3_s{a.seed}"
Hc = 2

# ---------------- frozen STAR components ----------------
tc = json.load(open(f"{a.tok}/config.json")); tok = Tokenizer(mode=tc["mode"]).cuda().eval(); tok.load_state_dict(torch.load(f"{a.tok}/best.pt"))
lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{a.lam}/best.pt"))
dc = json.load(open(f"{a.dyn}/config.json")); dyn = GatedDynamics(conditioning_dim=lam.action_dim, gate=int(dc["gate"])).cuda().eval()
dyn.load_state_dict(torch.load(f"{a.dyn}/best.pt"))
for m in (tok, lam, dyn):
    for q in m.parameters(): q.requires_grad_(False)
alat = lambda i: lam.quantizer.get_latents_from_indices(i)
assert tok.mode == "frame", "refiner expects the frame-wise STAR tokenizer"


@torch.no_grad()
def proposal(f2, f1, a_prev, a_cur, gen=None):
    """STAR token proposal for the next frame. f2,f1: frames t-2, t-1 [b,3,64,64]; a_*: action ids [b]."""
    ctx = tok.i2l(tok.tokenize(torch.stack([f2, f1], 1)))
    cond = torch.stack([alat(a_prev), alat(a_cur)], 1)
    if a.prop == "argmax":
        inp = torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(ctx.shape[0], 1, *ctx.shape[2:])], 1)
        idx = dyn.heads(inp, cond)[0][:, -1].float().argmax(-1)
    elif a.prop == "mvgate":   # full STAR+MV-gate frame: displaced-copy canvas for reusable patches + greedy MaskGIT for the rest
        b = ctx.shape[0]
        inp = torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(b, 1, *ctx.shape[2:])], 1)
        pr = dyn.heads(inp, cond)[1][:, -1].float().softmax(-1)
        known = pr[..., 0] < a.tau; vec = pr[..., 1:].argmax(-1)
        canvas, known = mv_canvas(f1, vec, known)
        kidx = tok.tokenize(canvas[:, None])[:, 0]
        idx = maskgit(dyn, ctx, cond, tok.i2l, steps=a.prop_steps, temp=0.0, known_idx=kidx, known_mask=known)[0]
        fr = tok.decode(tok.i2l(idx)[:, None])[:, 0].clamp(-1, 1)
        km = known.reshape(b, 1, 16, 1, 16, 1).expand(b, 1, 16, 4, 16, 4).reshape(b, 1, 64, 64).float()
        return km * canvas + (1 - km) * fr
    else:
        idx = maskgit(dyn, ctx, cond, tok.i2l, steps=10, temp=0.5, gen=gen)[0]
    return tok.decode(tok.i2l(idx)[:, None])[:, 0].clamp(-1, 1)


# ---------------- refiner ----------------
class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, adim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1); self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout); self.n2 = nn.GroupNorm(8, cout); self.film = nn.Linear(adim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, e):
        h = F.silu(self.n1(self.c1(x)))
        g, b = self.film(e)[:, :, None, None].chunk(2, 1)
        h = F.silu(self.n2(self.c2(h)) * (1 + g) + b)
        return h + self.skip(x)


class Refiner(nn.Module):
    def __init__(self, ch=64, adim=64, n_act=16):
        super().__init__()
        self.emb = nn.Embedding(n_act, adim)
        c = [ch, ch * 2, ch * 4]
        self.inp = nn.Conv2d(12, c[0], 3, padding=1)
        self.d0 = FiLMBlock(c[0], c[0], adim); self.d1 = FiLMBlock(c[0], c[1], adim); self.d2 = FiLMBlock(c[1], c[2], adim)
        self.mid = FiLMBlock(c[2], c[2], adim)
        self.u1 = FiLMBlock(c[2] + c[1], c[1], adim); self.u0 = FiLMBlock(c[1] + c[0], c[0], adim)
        self.out = nn.Conv2d(c[0], 6, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        with torch.no_grad(): self.out.bias[2] = 4.0          # mask ~ 1  ->  output == copy of x_{t-1} at init
    def forward(self, f1, f2, prop, act, noflow=False):
        e = self.emb(act)
        x = self.inp(torch.cat([f1, f2, prop, prop - f1], 1))
        h0 = self.d0(x, e); h1 = self.d1(F.avg_pool2d(h0, 2), e); h2 = self.d2(F.avg_pool2d(h1, 2), e)
        h2 = self.mid(h2, e)
        u1 = self.u1(torch.cat([F.interpolate(h2, scale_factor=2), h1], 1), e)
        u0 = self.u0(torch.cat([F.interpolate(u1, scale_factor=2), h0], 1), e)
        o = self.out(u0)
        flow, m, r = o[:, :2] * 8.0, torch.sigmoid(o[:, 2:3]), o[:, 3:]
        if noflow: flow = flow * 0
        B, _, H, W = f1.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=f1.device), torch.arange(W, device=f1.device), indexing="ij")
        gx = (xx[None] - flow[:, 0]) / (W - 1) * 2 - 1; gy = (yy[None] - flow[:, 1]) / (H - 1) * 2 - 1
        grid = torch.stack([gx, gy], -1)
        warped = F.grid_sample(f1, grid, mode="bilinear", padding_mode="border", align_corners=True)
        if a.hard:   # pixel art: integer displacement + hard selection; straight-through gradients in training
            wn = F.grid_sample(f1, grid, mode="nearest", padding_mode="border", align_corners=True)
            warped = warped + (wn - warped).detach(); m = m + ((m > 0.5).float() - m).detach()
        return m * warped + (1 - m) * (prop + r), dict(m=m.mean().detach(), flow=flow.abs().mean().detach())


class PatchD(nn.Module):
    """conditional PatchGAN (pix2pix/SAVP-style): input = [x_{t-1}, x_t] -> 8x8 real/fake logits. spectral norm."""
    def __init__(self, ch=64):
        super().__init__(); sn = nn.utils.spectral_norm
        self.f = nn.Sequential(sn(nn.Conv2d(6, ch, 4, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
                               sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(ch * 4, 1, 3, 1, 1)))
    def forward(self, prev, x): return self.f(torch.cat([prev, x], 1))


net = Refiner(ch=a.ch).cuda()
X = load_frames(a.game)


_PAL = None
def palette():
    """the K most frequent RGB colours of the training split (pixel-art palette), in [-1,1]."""
    global _PAL
    if _PAL is None:
        N = len(X); tr = X[: int(0.8 * N)]
        sub = tr[torch.randperm(len(tr), device=tr.device)[:2000]].reshape(-1, 3).long()
        key = sub[:, 0] * 65536 + sub[:, 1] * 256 + sub[:, 2]
        u, c = key.unique(return_counts=True); u = u[c.argsort(descending=True)[: a.pal_k]]
        _PAL = torch.stack([u // 65536, (u // 256) % 256, u % 256], 1).float().cuda() / 127.5 - 1
        print("palette", len(_PAL), "colours; coverage", float(c.sort(descending=True).values[: a.pal_k].sum() / c.sum()), flush=True)
    return _PAL

@torch.no_grad()
def project(x):
    """x [b,3,64,64] -> projected frame (tokenizer manifold and/or palette snap)."""
    if "tokproj" in a.post: x = tok.decode(tok.i2l(tok.tokenize(x[:, None])))[:, 0].clamp(-1, 1)
    if "palette" in a.post:
        P = palette(); b = x.shape[0]; v = x.permute(0, 2, 3, 1).reshape(-1, 3)
        x = P[torch.cdist(v, P).argmin(1)].reshape(b, 64, 64, 3).permute(0, 3, 1, 2)
    return x

def step_frame(f2, f1, a_prev, a_cur, gen=None):
    prop = f1 if a.noprop else proposal(f2, f1, a_prev, a_cur, gen)
    act = torch.zeros_like(a_cur) if a.noact else a_cur
    return net(f1, f2, prop, act, noflow=bool(a.noflow))


if a.cmd == "train":
    os.makedirs(RUN, exist_ok=True); json.dump(vars(a), open(f"{RUN}/config.json", "w"), indent=1)
    log = JsonLog(f"{RUN}/log.jsonl"); T = Hc + a.K; W = Windows(X, a.game, T)
    import lpips as L
    lp_net = L.LPIPS(net="vgg", verbose=False).cuda().eval()
    for q in lp_net.parameters(): q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    vW = Windows(X, a.game, Hc + 8); vst = vW.starts("val", spacing=97)[:128]
    best = -1; t0 = time.time()
    if a.gan > 0:
        D = PatchD().cuda(); opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    ema_sd = {k: v.detach().clone() for k, v in net.state_dict().items()} if a.ema > 0 else None

    def val():
        net.eval(); ps = []; cp = []
        with torch.no_grad():
            for k in range(0, len(vst), 32):
                x = vW.get(vst[k:k+32]); ids = lam.quantizer.get_indices_from_latents(lam.encode(x))
                fr = [x[:, 0], x[:, 1]]
                for h in range(8):
                    t = Hc + h; nx, _ = step_frame(fr[-2], fr[-1], ids[:, t - 2], ids[:, t - 1]); fr.append(nx.clamp(-1, 1))
                ps.append(psnr(torch.stack(fr[Hc:], 1), x[:, Hc:])); cp.append(psnr(x[:, Hc - 1:Hc].expand_as(x[:, Hc:]), x[:, Hc:]))
        # dataset-pooled PSNR (MSE averaged over contexts, then per horizon): immune to identical-frame outliers (inf dB)
        pool = lambda v: float((-10 * torch.log10((10 ** (-torch.cat(v) / 10)).mean(0))).mean())
        net.train(); return pool(ps), pool(cp)

    for it in range(1, a.steps + 1):
        x = W.get(W.sample("train", a.bs, gen))
        with torch.no_grad(): ids = lam.quantizer.get_indices_from_latents(lam.encode(x))
        fr = [x[:, 0], x[:, 1]]; l1 = lpl = 0.0; use_gan = a.gan > 0 and it >= a.gan_start; adv = 0.0
        with torch.autocast("cuda", dtype=torch.float16):
            for h in range(a.K):
                t = Hc + h; nx, st = step_frame(fr[-2], fr[-1], ids[:, t - 2], ids[:, t - 1]); nx = nx.float()
                l1 = l1 + F.l1_loss(nx, x[:, t])
                if a.lp > 0: lpl = lpl + lp_net(nx.clamp(-1, 1), x[:, t]).float().mean()
                fr.append(nx)
            loss = (l1 + a.lp * lpl) / a.K
        if use_gan:   # generator hinge loss on every unrolled frame, conditioned on the frame it was predicted from
            gp = torch.cat(fr[Hc - 1:-1]).float(); gx = torch.cat(fr[Hc:]).float().clamp(-1, 1)
            adv = -D(gp, gx).mean(); loss = loss + a.gan * adv
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        if use_gan:   # discriminator step: real (x_{t-1}, x_t) vs fake (x̂_{t-1}, x̂_t)
            rp = x[:, Hc - 1:Hc - 1 + a.K].flatten(0, 1); rx = x[:, Hc:Hc + a.K].flatten(0, 1)
            ld = F.relu(1 - D(rp, rx)).mean() + F.relu(1 + D(gp.detach(), gx.detach())).mean()
            opt_d.zero_grad(set_to_none=True); ld.backward(); opt_d.step()
        if ema_sd is not None:
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.dtype.is_floating_point: ema_sd[k].lerp_(v, 1 - a.ema)
                    else: ema_sd[k].copy_(v)
        if it % 200 == 0:
            log(step=it, loss=float(loss), l1=float(l1) / a.K, lp=float(lpl) / a.K if a.lp > 0 else 0.0, m=float(st["m"]), flow=float(st["flow"]),
                gn=float(gn), adv=float(adv), sec=round(time.time() - t0))
        if it % a.val_every == 0 or it == a.steps:
            if ema_sd is not None: cur = {k: v.clone() for k, v in net.state_dict().items()}; net.load_state_dict(ema_sd)
            v, c = val(); log(step=it, val_psnr8=v, val_copy8=c)
            torch.save(net.state_dict(), f"{RUN}/last.pt")
            if v > best or a.gan > 0: best = v; torch.save(net.state_dict(), f"{RUN}/best.pt")   # GAN runs: keep the final (EMA) weights
            if ema_sd is not None: net.load_state_dict(cur)
    open(f"{RUN}/DONE", "w").write(str(best))

elif a.cmd in ("pmrf_train", "pmrf_eval"):
    # ---- Posterior-Mean Rectified Flow (Ohayon, Michaeli, Elad, ICLR 2025) on top of the STAR-R posterior-mean rollout ----
    net.load_state_dict(torch.load(f"{RUN}/best.pt")); net.eval()
    for q in net.parameters(): q.requires_grad_(False)

    class FlowNet(nn.Module):
        """v_theta(z_t, t | x_hat, x_{t-1}): action-free U-Net, time enters through FiLM."""
        def __init__(self, ch=64, tdim=64):
            super().__init__()
            self.tm = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim)); self.tdim = tdim
            c = [ch, ch * 2, ch * 4]; self.inp = nn.Conv2d(9, c[0], 3, padding=1)
            self.d0 = FiLMBlock(c[0], c[0], tdim); self.d1 = FiLMBlock(c[0], c[1], tdim); self.d2 = FiLMBlock(c[1], c[2], tdim)
            self.mid = FiLMBlock(c[2], c[2], tdim)
            self.u1 = FiLMBlock(c[2] + c[1], c[1], tdim); self.u0 = FiLMBlock(c[1] + c[0], c[0], tdim)
            self.out = nn.Conv2d(c[0], 3, 3, padding=1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        def forward(self, z, t, xm, f1):
            fr = torch.exp(torch.arange(self.tdim // 2, device=z.device) * (-math.log(1000.0) / (self.tdim // 2)))
            e = self.tm(torch.cat([torch.sin(t[:, None] * 1000 * fr), torch.cos(t[:, None] * 1000 * fr)], 1))
            x = self.inp(torch.cat([z, xm, f1], 1))
            h0 = self.d0(x, e); h1 = self.d1(F.avg_pool2d(h0, 2), e); h2 = self.mid(self.d2(F.avg_pool2d(h1, 2), e), e)
            u1 = self.u1(torch.cat([F.interpolate(h2, scale_factor=2), h1], 1), e)
            return self.out(self.u0(torch.cat([F.interpolate(u1, scale_factor=2), h0], 1), e))

    flow = FlowNet().cuda(); PD = f"{RUN}/{a.pm_tag}"; os.makedirs(PD, exist_ok=True)

    @torch.no_grad()
    def sample(xm, f1, n, gen=None):
        z = xm + a.pm_sigma * torch.randn(xm.shape, device=xm.device, generator=gen)
        for i in range(n):
            t = torch.full((xm.shape[0],), i / n, device=xm.device); z = z + flow(z, t, xm, f1) / n
        return z.clamp(-1, 1)

    if a.cmd == "pmrf_train":
        json.dump(vars(a), open(f"{PD}/config.json", "w"), indent=1); log = JsonLog(f"{PD}/log.jsonl")
        W = Windows(X, a.game, Hc + a.pm_K); gen = torch.Generator(device="cuda").manual_seed(a.seed)
        opt = torch.optim.AdamW(flow.parameters(), lr=2e-4, weight_decay=1e-4)
        ema = {k: v.detach().clone() for k, v in flow.state_dict().items()}; t0 = time.time()
        for it in range(1, a.pm_iters + 1):
            x = W.get(W.sample("train", a.bs, gen))
            with torch.no_grad():   # posterior-mean rollout of the frozen STAR-R (its own context, as at test time)
                ids = lam.quantizer.get_indices_from_latents(lam.encode(x)); fr = [x[:, 0], x[:, 1]]; XM, F1, GT = [], [], []
                for h in range(a.pm_K):
                    t = Hc + h; nx, _ = step_frame(fr[-2], fr[-1], ids[:, t - 2], ids[:, t - 1]); nx = nx.clamp(-1, 1)
                    XM.append(nx); F1.append(fr[-1]); GT.append(x[:, t]); fr.append(nx)
                xm, f1, gt = torch.cat(XM), torch.cat(F1), torch.cat(GT)
            z0 = xm + a.pm_sigma * torch.randn_like(xm); tt = torch.rand(xm.shape[0], device=xm.device)
            zt = (1 - tt[:, None, None, None]) * z0 + tt[:, None, None, None] * gt
            with torch.autocast("cuda", dtype=torch.float16):
                v = flow(zt, tt, xm, f1).float()
            loss = F.mse_loss(v, gt - z0)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for k, w in flow.state_dict().items(): ema[k].lerp_(w, 1e-3) if w.dtype.is_floating_point else ema[k].copy_(w)
            if it % 200 == 0: log(step=it, loss=float(loss), sec=round(time.time() - t0))
        torch.save(ema, f"{PD}/flow.pt"); open(f"{PD}/DONE", "w").write("ok")
    else:
        flow.load_state_dict(torch.load(f"{PD}/flow.pt")); flow.eval()
        if a.pm_base and a.pm_base != a.name:     # refine the means of another STAR-R run with this flow
            bR = f"{ROOT}/runs/{a.game}/ref_{a.pm_base}_s{a.seed}"; bc = json.load(open(f"{bR}/config.json"))
            for k in ("noprop", "noflow", "noact"): setattr(a, k, bc[k])
            a.prop = bc.get("prop", "argmax"); a.prop_steps = bc.get("prop_steps", a.prop_steps); net.load_state_dict(torch.load(f"{bR}/best.pt"))
        T = Hc + a.H; W = Windows(X, a.game, T); lo, hi = W.ranges["test"]; spacing = max(W.s * T, (hi - lo) // a.n)
        starts = W.starts("test", n=a.n, spacing=spacing); B = 32; NS = [int(n) for n in a.pm_steps.split(",")]
        out = f"{ROOT}/eval/{a.game}/pmrf_{a.pm_base or a.name}_s{a.seed}_{a.pm_tag}"; os.makedirs(out, exist_ok=True)
        mb = lambda pr, gt: dict(psnr=psnr(pr, gt), ssim=ssim(pr, gt), lpips=lpips(pr, gt))
        rows = {k: [] for k in ["copy", "mean"] + [f"pmrf{n}" for n in NS]}; vids = {}
        gen = torch.Generator(device="cuda").manual_seed(a.seed)
        with torch.no_grad():
            for k in range(0, len(starts), B):
                x = W.get(starts[k:k+B]); ids = lam.quantizer.get_indices_from_latents(lam.encode(x)); fr = [x[:, 0], x[:, 1]]
                O = {n: [] for n in NS}
                for h in range(a.H):
                    t = Hc + h; nx, _ = step_frame(fr[-2], fr[-1], ids[:, t - 2], ids[:, t - 1]); nx = nx.clamp(-1, 1)
                    for n in NS: O[n].append(sample(nx, fr[-1], n, gen))
                    fr.append(nx)
                gt = x[:, Hc:]; rows["copy"].append(mb(x[:, Hc - 1:Hc].expand_as(gt), gt)); rows["mean"].append(mb(torch.stack(fr[Hc:], 1), gt))
                for n in NS: rows[f"pmrf{n}"].append(mb(torch.stack(O[n], 1), gt))
                if k == 0: vids = {"mean": torch.stack(fr[Hc:], 1)[:a.save_videos].cpu().numpy(), **{f"pmrf{n}": torch.stack(O[n], 1)[:a.save_videos].cpu().numpy() for n in NS}}
        per = {r: {m: torch.cat([d[m] for d in v]).cpu().numpy() for m in ("psnr", "ssim", "lpips")} for r, v in rows.items()}
        pool = lambda p: float((-10 * np.log10((10 ** (-p / 10)).mean(0))).mean())
        res = {r: dict(pooled_psnr=pool(v["psnr"]), lpips=float(v["lpips"].mean()), ssim=float(v["ssim"].mean())) for r, v in per.items()}
        for r, v in res.items(): print(f"{r:8s} pooled PSNR {v['pooled_psnr']:.2f}  LPIPS {v['lpips']:.3f}  SSIM {v['ssim']:.3f}", flush=True)
        np.savez_compressed(f"{out}/per_context.npz", **{f"{r}|oracle|{m}" if r not in ("copy",) else f"{r}|{m}": x_ for r, d in per.items() for m, x_ in d.items()})
        np.savez_compressed(f"{out}/videos.npz", gt=W.get(starts[:a.save_videos]).cpu().numpy(), **vids)
        json.dump(res, open(f"{out}/summary.json", "w"), indent=1); print("saved", out)

elif a.cmd == "ctrl":   # ------------- controllability: same start, different constant latent actions -------------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    net.load_state_dict(torch.load(f"{RUN}/best.pt")); net.eval()
    T = Hc + a.H; W = Windows(X, a.game, T); lo, hi = W.ranges["test"]; spacing = max(W.s * T, (hi - lo) // a.n)
    starts = W.starts("test", n=a.n, spacing=spacing)
    with torch.no_grad():
        ids_all = lam.quantizer.get_indices_from_latents(lam.encode(W.get(starts[:32])))
    freq = torch.bincount(ids_all.flatten(), minlength=16); acts = freq.argsort(descending=True)[:4].tolist()
    out = f"{ROOT}/eval/{a.game}/ctrl_{a.name}_s{a.seed}"; os.makedirs(out, exist_ok=True)
    img = lambda x: ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
    res = {"acts": acts}; spread = {"refine": [], "proposal": []}; accs = {}
    for ci in range(min(8, len(starts))):
        x = W.get(starts[ci:ci + 1]).expand(len(acts), -1, -1, -1, -1).contiguous()
        A = torch.tensor(acts, device="cuda")[:, None].expand(-1, T - 1).clone(); A[:, :Hc - 1] = ids_all[ci, :Hc - 1]
        R = {}
        with torch.no_grad():
            for kind in ("refine", "proposal"):
                fr = [x[:, 0], x[:, 1]]
                for h in range(a.H):
                    t = Hc + h
                    if kind == "refine": nx, _ = step_frame(fr[-2], fr[-1], A[:, t - 2], A[:, t - 1])
                    else: nx = proposal(fr[-2], fr[-1], A[:, t - 2], A[:, t - 1])
                    fr.append(nx.clamp(-1, 1))
                R[kind] = torch.stack(fr[Hc:], 1)                                  # [nA,H,3,64,64]
                inf = lam.quantizer.get_indices_from_latents(lam.encode(torch.cat([x[:, :Hc], R[kind]], 1)))
                accs.setdefault(kind, []).append(float((inf[:, Hc - 1:] == A[:, Hc - 1:]).float().mean()))
                d = (R[kind][:, None] - R[kind][None]).abs().mean((2, 3, 4, 5))       # pairwise mean |diff| between action futures
                spread[kind].append(float(d.sum() / (len(acts) * (len(acts) - 1))))
        if ci < 3:
            Hs = [1, 4, 8, 16]
            fig, ax = plt.subplots(2 * len(acts), len(Hs) + 1, figsize=(1.6 * (len(Hs) + 1), 1.6 * 2 * len(acts)))
            for r, kind in enumerate(("proposal", "refine")):
                for j, ac in enumerate(acts):
                    row = r * len(acts) + j
                    ax[row, 0].imshow(img(x[0, 1]), interpolation="nearest"); ax[row, 0].set_ylabel(f"{('STAR+MV' if a.prop == 'mvgate' else 'STAR tok') if kind == 'proposal' else 'STAR-R'}\naction {ac}", fontsize=7)
                    for k, h in enumerate(Hs): ax[row, k + 1].imshow(img(R[kind][j, h - 1]), interpolation="nearest")
            for aa in ax.flat: aa.set_xticks([]); aa.set_yticks([])
            for k, h in enumerate(["start"] + [f"t+{h}" for h in Hs]): ax[0, k].set_title(h, fontsize=8)
            plt.tight_layout(); plt.savefig(f"{out}/ctrl_ctx{ci}.png", dpi=150); plt.close()
    res["spread_mean_abs_diff"] = {k: float(np.mean(v)) for k, v in spread.items()}
    res["action_acc"] = {k: float(np.mean(v)) for k, v in accs.items()}
    json.dump(res, open(f"{out}/summary.json", "w"), indent=1); print(res)

else:   # ------------- test evaluation, same 57 contexts / metrics as star.evaluate -------------
    net.load_state_dict(torch.load(f"{RUN}/best.pt")); net.eval()
    T = Hc + a.H; W = Windows(X, a.game, T); lo, hi = W.ranges["test"]; spacing = max(W.s * T, (hi - lo) // a.n)
    starts = W.starts("test", n=a.n, spacing=spacing); B = 32
    out = f"{ROOT}/eval/{a.game}/ref_{a.name}_s{a.seed}" + ("" if a.prop == a.prop_train else f"_{a.prop}") + ("_hard" if a.hard else "") + ("" if a.post == "none" else f"_post-{a.post.replace('+', '-')}" + ("L" if a.post_loop else "")); os.makedirs(out, exist_ok=True)
    oracle = []
    with torch.no_grad():
        for k in range(0, len(starts), B):
            oracle.append(lam.quantizer.get_indices_from_latents(lam.encode(W.get(starts[k:k+B]))))
    oracle = torch.cat(oracle)                                   # [N,T-1]: action into frame t is oracle[:, t-1]
    donor = oracle.roll(len(oracle) // 2, 0)
    g = torch.Generator(device="cuda").manual_seed(a.seed + 7); uni = torch.randint(0, 16, oracle.shape, device="cuda", generator=g)
    uni[:, :Hc - 1] = oracle[:, :Hc - 1]; donor[:, :Hc - 1] = oracle[:, :Hc - 1]     # context action stays the observed one
    per = {}; res = dict(name=a.name, seed=a.seed, n_contexts=len(starts), H=a.H, spacing=int(spacing), config=vars(a)); vids = {}
    mb = lambda pr, gt: dict(psnr=psnr(pr, gt), ssim=ssim(pr, gt), lpips=lpips(pr, gt))
    with torch.no_grad():
        rows = []
        for k in range(0, len(starts), B):
            x = W.get(starts[k:k+B]); rows.append(mb(x[:, Hc - 1:Hc].expand_as(x[:, Hc:]), x[:, Hc:]))
        per["copy"] = {m: torch.cat([d[m] for d in rows]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
        for an, A in (("oracle", oracle), ("donor", donor), ("uniform", uni)):
            gen = torch.Generator(device="cuda").manual_seed(a.seed); rows = []; ms = []; t0 = time.time()
            for k in range(0, len(starts), B):
                x = W.get(starts[k:k+B]); ids = A[k:k+B]; fr = [x[:, 0], x[:, 1]]; outs = []
                for h in range(a.H):
                    t = Hc + h; nx, st = step_frame(fr[-2], fr[-1], ids[:, t - 2], ids[:, t - 1], gen); nx = nx.clamp(-1, 1); ms.append(float(st["m"]))
                    px = project(nx) if a.post != "none" else nx
                    fr.append(px if a.post_loop else nx); outs.append(px)
                pr = torch.stack(outs, 1); rows.append(mb(pr, x[:, Hc:]))
                if an == "oracle" and k == 0: vids["refine"] = pr[:a.save_videos].cpu().numpy()
            torch.cuda.synchronize(); el = time.time() - t0
            key = f"refine|{an}"; per[key] = {m: torch.cat([d[m] for d in rows]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
            res[key + "|warp_frac"] = float(np.mean(ms)); res[key + "|batched_ms_per_frame_per_ctx"] = 1000 * el / (len(starts) * a.H)
            m = per[key]; print(key, "PSNR h1/h4/h8/h16", [round(float(m["psnr"][:, h].mean()), 2) for h in (0, 3, 7, 15)],
                                "avg", round(float(m["psnr"].mean()), 2), "LPIPS avg", round(float(m["lpips"].mean()), 3),
                                "| copy avg", round(float(per["copy"]["psnr"].mean()), 2), flush=True)
    np.savez_compressed(f"{out}/per_context.npz", **{f"{k}|{m}": v for k, d in per.items() for m, v in d.items()})
    np.savez_compressed(f"{out}/videos.npz", gt=W.get(starts[:a.save_videos]).cpu().numpy(), **vids)
    json.dump(res, open(f"{out}/summary.json", "w"), indent=1, default=str); print("saved", out)
