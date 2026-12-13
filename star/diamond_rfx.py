"""STAR-D: action-conditioned pixel-space EDM diffusion world model (DIAMOND-style) on TinyWorlds latent actions.

x_{t+1} ~ D_theta( . | x_{t-L+1..t}, a_{t-L+1..t+1})   at 64x64, 3-step Euler sampling.
  * EDM preconditioning (Karras+ 2022), sigma ~ logN(-0.4, 1.2) as in DIAMOND (Alonso+ NeurIPS 2024)
  * AdaGN (scale/shift) injection of [action embeddings (L), noise level, context-noise level] into every ResBlock
  * context-noise augmentation (GameNGen, Valevski+ 2024): past frames corrupted with sigma_ctx ~ U(0, ctx_max)
  * action classifier-free guidance: actions dropped to a null token with p_drop; w at inference
  * motion-weighted loss: per-pixel weight 1 + alpha |x_{t+1} - x_t|  (blocks the copy shortcut)
Actions are the TinyWorlds entropy-regularised latent actions (16 FSQ codes), inferred by the frozen LAM.

train: python -m star.diamond train --name d_full --seed 0
eval : python -m star.diamond eval  --name d_full --seed 0 [--steps 3 --cfg 1.5]
ctrl : python -m star.diamond ctrl  --name d_full --seed 0
"""
import argparse, json, os, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from star.common import cutfree_windows, ROOT, load_frames, Windows, GAMES, psnr, ssim, lpips, seed_all, JsonLog, split_boundaries, episode_ids
from star.models import make_lam

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "eval", "ctrl", "clips"]); p.add_argument("--name", required=True); p.add_argument("--seed", type=int, default=0)
p.add_argument("--game", default="sonic"); p.add_argument("--lam", default=None)
p.add_argument("--L", type=int, default=4, help="context frames"); p.add_argument("--ch", type=int, default=64)
p.add_argument("--iters", type=int, default=60000); p.add_argument("--bs", type=int, default=32); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--ctx_max", type=float, default=0.7, help="max context-noise sigma (0 = off)")
p.add_argument("--p_drop", type=float, default=0.15, help="action dropout for CFG (0 = off)")
p.add_argument("--alpha", type=float, default=5.0, help="motion-weighted loss strength (0 = off)")
p.add_argument("--fg_w", type=float, default=0.0, help="0%-label scroll-compensated foreground object saliency weight")
p.add_argument("--act", default="lam", choices=["lam", "flow", "stara", "gt"], help="action source"); p.add_argument("--stara", default=None)
p.add_argument("--probe_codes", default=None, help="ctrl: comma list of action codes held constant")
p.add_argument("--consist", type=float, default=0.0, help="closed-loop action consistency through frozen STAR-A (low-noise samples)")
p.add_argument("--cf", type=float, default=0.0, help="counterfactual action margin loss"); p.add_argument("--edge", type=float, default=0.0, help="Sobel edge L1 on low-noise x_hat")
p.add_argument("--sig_c", type=float, default=0.5, help="sigma threshold for 'low-noise' samples (consistency / edge)")
p.add_argument("--resid", type=int, default=0, help="diffuse the frame difference x_{t+1}-x_t instead of x_{t+1}")
p.add_argument("--sd", type=float, default=None, help="sigma_data (default 0.5, residual 0.2)"); p.add_argument("--pmean", type=float, default=None)
p.add_argument("--warp", type=int, default=0, help="action-conditioned flow head warps x_t; diffusion models the residual to the warped frame (needs --resid 1)")
p.add_argument("--warp_w", type=float, default=1.0)
p.add_argument("--static_mask", type=int, default=0, help="never shift pixels that are static in >97%% of training transitions (letterbox bars, HUD)")
p.add_argument("--proj", default="none", choices=["none", "ctx", "both"], help="eval: snap generated frames onto the STAR tokenizer manifold (ctx: only the frame fed back; both: also the output)")
p.add_argument("--proj_tok", default=None)
p.add_argument("--warp_cond", type=int, default=0, help="feed shift(x_t) as an extra input channel (condition) and predict clean x_{t+1} (no residual)")
p.add_argument("--skip", type=int, default=1, help="frame skip in units of the game stride (bigger motion per step)")
p.add_argument("--rebalance", type=float, default=0.0, help="cap the share of static target transitions in training batches (e.g. 0.15); 0 = off")
p.add_argument("--selfforce", type=float, default=0.0, help="prob. of replacing the last context frame by the model's own sample (learns to clean its own artefacts)")
p.add_argument("--sf_steps", type=int, default=2)
p.add_argument("--sf_depth", type=int, default=1, help="self-forcing: replace the last 1..sf_depth context frames by the model rollout (depth drawn per sample)")
p.add_argument("--hflip", type=float, default=0.0, help="action-equivariant horizontal flip prob.: flip (ctx, tgt) and mirror the action horizontal component")
p.add_argument("--smin", type=float, default=2e-3, help="sampler sigma_min")
p.add_argument("--fh_act_only", type=int, default=0, help="FlowHead sees ONLY the action (no f2/f1): no inertia shortcut")
p.add_argument("--oob_cond", type=int, default=0, help="condition the denoiser on the newly exposed warp boundary")
p.add_argument("--oob_weight", type=float, default=1.0, help="multiply denoising loss weights on the exposed boundary")
p.add_argument("--ckpt_step", type=int, default=0, help="load a specific EMA and matching flow checkpoint")
p.add_argument("--resume_every", type=int, default=0, help="save recoverable training state every N steps")
p.add_argument("--clip_spec", help="JSON describing rollout starts, probe codes, and CFGs for clips")
p.add_argument("--clip_out", help="path for clips NPZ")
p.add_argument("--excl_val", type=int, default=0); p.add_argument("--cutfree", type=int, default=0); p.add_argument("--noact", type=int, default=0); p.add_argument("--val_every", type=int, default=5000)
p.add_argument("--steps", type=int, default=3, help="sampling steps"); p.add_argument("--cfg", type=float, default=1.0, help="action guidance weight")
p.add_argument("--ctx_noise_inf", type=float, default=0.0); p.add_argument("--H", type=int, default=16); p.add_argument("--n", type=int, default=128)
p.add_argument("--starts", default=None, help="eval: comma list of LAST OBSERVED frame indices (overrides the test grid)")
p.add_argument("--split", default="test", choices=["val", "test"]); p.add_argument("--save_videos", type=int, default=6); p.add_argument("--tag", default="")
a = p.parse_args(); seed_all(a.seed)
RUN = f"{ROOT}/runs/{a.game}/diam_{a.name}_s{a.seed}"
if a.cmd != "train":
    cfg = json.load(open(f"{RUN}/config.json"))
    for k in ("L", "ch", "noact", "lam", "game"): setattr(a, k, cfg[k])
    a.act = cfg.get("act", "lam"); a.stara = cfg.get("stara"); a.resid = cfg.get("resid", 0); a.warp = cfg.get("warp", 0); a.static_mask = cfg.get("static_mask", 0); a.warp_cond = cfg.get("warp_cond", 0); a.skip = cfg.get("skip", 1); a.fh_act_only = cfg.get("fh_act_only", 0); a.sd = cfg.get("sd"); a.pmean = cfg.get("pmean")
    a.oob_cond = cfg.get("oob_cond", 0)
    a.oob_weight = cfg.get("oob_weight", 1.0)
if (a.oob_cond or a.oob_weight != 1.0) and not a.warp:
    p.error("boundary conditioning and weighting require a warp")
a.lam = a.lam or f"{ROOT}/runs/{a.game}/lam_main"
NA = {"lam": 16, "gt": 6}.get(a.act, 9); NULL = NA
SD = a.sd or (0.2 if a.resid else 0.5)                                      # sigma_data
PMEAN = a.pmean if a.pmean is not None else (-0.4 + math.log(SD / 0.5)); SMAX = 5.0 * SD / 0.5
if a.act == "lam":
    lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{a.lam}/best.pt"))
    for q in lam.parameters(): q.requires_grad_(False)
elif a.act == "flow":
    FLOW = torch.from_numpy(np.load(f"{ROOT}/data/flowgt_{a.game}.npz")["code"]).cuda()
elif a.act == "gt":
    GTA = torch.from_numpy(np.load(f"{ROOT}/data/{a.game}_actions.npy").astype(np.int64)).cuda()
else:
    from star.stara import load_stara
    STARA = load_stara(a.stara)
    for q_ in STARA.parameters(): q_.requires_grad_(False)


def get_actions(x, ix):
    """x [B,T,3,64,64] frames, ix [B,T] absolute frame indices -> [B,T-1] action ids (A[:, j] drives frame j+1)."""
    if a.act == "lam": return lam.quantizer.get_indices_from_latents(lam.encode(x))
    if a.act == "flow": return FLOW[ix[:, :-1].clamp(max=len(FLOW) - 1)]
    if a.act == "gt":   # with frame skip, the action at the first frame of each skipped transition
        return GTA[ix[:, :-1].clamp(max=len(GTA) - 1)]
    B, T = x.shape[:2]
    if getattr(STARA, "hist", 0):   # innovation codes need the previous frame (first transition: assume no prior motion)
        xp = torch.cat([x[:, :1], x[:, :-2]], 1)
        return STARA.codes_hist(xp.reshape(-1, 3, 64, 64), x[:, :-1].reshape(-1, 3, 64, 64), x[:, 1:].reshape(-1, 3, 64, 64)).reshape(B, T - 1)
    return STARA.codes(x[:, :-1].reshape(-1, 3, 64, 64), x[:, 1:].reshape(-1, 3, 64, 64)).reshape(B, T - 1)


# ---------------------------------------------------------------- network
class AdaGNBlock(nn.Module):
    def __init__(self, cin, cout, cdim):
        super().__init__()
        self.n1 = nn.GroupNorm(32 if cin % 32 == 0 else 8, cin); self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(32 if cout % 32 == 0 else 8, cout); self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.mod = nn.Linear(cdim, 2 * cout); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.mod(c)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + s) + b))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__(); self.n = nn.GroupNorm(32, ch); self.qkv = nn.Conv2d(ch, 3 * ch, 1); self.o = nn.Conv2d(ch, ch, 1); self.h = heads
    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.o(y.transpose(-1, -2).reshape(B, C, H, W))


def fourier(x, dim):
    f = torch.exp(torch.arange(dim // 2, device=x.device) * (-math.log(10000.0) / (dim // 2)))
    return torch.cat([torch.sin(x[:, None] * f), torch.cos(x[:, None] * f)], 1)


class UNet(nn.Module):
    """64->32->16->8, channels [ch, 2ch, 4ch, 4ch], 2 AdaGN blocks per level, self-attention at 16x16 and 8x8."""
    def __init__(self, L=4, ch=64, cdim=256, extra=0):
        super().__init__()
        self.L = L; self.cdim = cdim; self.extra = extra
        self.aemb = nn.Embedding(NA + 1, 64)
        self.cond = nn.Sequential(nn.Linear(64 * L + 128 + 64, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        C = [ch, 2 * ch, 4 * ch, 4 * ch]
        self.inp = nn.Conv2d(3 * (L + 1) + extra, C[0], 3, padding=1)
        self.down = nn.ModuleList(); self.dattn = nn.ModuleList(); cin = C[0]; self.skips = []
        for i, c in enumerate(C):
            self.down.append(nn.ModuleList([AdaGNBlock(cin, c, cdim), AdaGNBlock(c, c, cdim)])); cin = c
            self.dattn.append(Attn(c) if i >= 2 else nn.Identity())
        self.mid1 = AdaGNBlock(cin, cin, cdim); self.mattn = Attn(cin); self.mid2 = AdaGNBlock(cin, cin, cdim)
        self.up = nn.ModuleList(); self.uattn = nn.ModuleList()
        for i, c in reversed(list(enumerate(C))):
            self.up.append(nn.ModuleList([AdaGNBlock(cin + c, c, cdim), AdaGNBlock(c + c, c, cdim)])); cin = c
            self.uattn.append(Attn(c) if i >= 2 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(32, C[0]), nn.SiLU(), nn.Conv2d(C[0], 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_in, ctx, acts, c_noise, ctx_sigma, cond_img=None):
        """x_in [B,3,64,64] (preconditioned noisy target), ctx [B,L,3,64,64], acts [B,L] ids (NULL = dropped)."""
        B = x_in.shape[0]
        c = self.cond(torch.cat([self.aemb(acts).reshape(B, -1), fourier(c_noise, 128), fourier(ctx_sigma * 10, 64)], 1))
        ins = [x_in, ctx.reshape(B, -1, 64, 64)] + ([cond_img] if self.extra else [])
        h = self.inp(torch.cat(ins, 1)); hs = []
        for i, (blocks, at) in enumerate(zip(self.down, self.dattn)):
            for blk in blocks: h = blk(h, c); h = at(h); hs.append(h)
            if i < len(self.down) - 1: h = F.avg_pool2d(h, 2)
        h = self.mid2(self.mattn(self.mid1(h, c)), c)
        for i, (blocks, at) in enumerate(zip(self.up, self.uattn)):
            for blk in blocks: h = blk(torch.cat([h, hs.pop()], 1), c); h = at(h)
            if i < len(self.up) - 1: h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.out(h)


class FlowHead(nn.Module):
    """action-conditioned dense flow from the last two context frames (FiLM), output in pixels (|f| <= 8)."""
    def __init__(self, ch=48):
        super().__init__(); self.emb = nn.Embedding(NA + 1, 64)
        self.e0 = nn.Conv2d(6, ch, 3, 1, 1); self.e1 = nn.Conv2d(ch, 2 * ch, 4, 2, 1); self.e2 = nn.Conv2d(2 * ch, 4 * ch, 4, 2, 1)
        self.film = nn.Linear(64, 2 * 4 * ch); self.m = nn.Conv2d(4 * ch, 4 * ch, 3, 1, 1)
        self.u2 = nn.ConvTranspose2d(4 * ch, 2 * ch, 4, 2, 1); self.u1 = nn.ConvTranspose2d(4 * ch, ch, 4, 2, 1); self.o = nn.Conv2d(2 * ch, 2, 3, 1, 1)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.gl = nn.Linear(4 * ch, 2); nn.init.zeros_(self.gl.weight); nn.init.zeros_(self.gl.bias)
        self.ao = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 2))
    def forward(self, act, context=None):
        if a.fh_act_only:   # action-only global shift: (dx, dy) = MLP(emb(a)), no access to past frames
            g = (4 * a.skip) * torch.tanh(self.ao(self.emb(act)))
            return g[:, :, None, None].expand(-1, -1, 64, 64)
        h0 = F.gelu(self.e0(torch.cat(context, 1))); h1 = F.gelu(self.e1(h0)); h2 = F.gelu(self.e2(h1))
        s_, b_ = self.film(self.emb(act))[:, :, None, None].chunk(2, 1); h2 = F.gelu(self.m(h2) * (1 + s_) + b_)
        if a.warp in (2, 3):   # rigid global translation (camera scroll): one (dx, dy) per frame
            g = (4 * a.skip if a.warp == 3 else 8) * torch.tanh(self.gl(h2.mean((2, 3))))
            return g[:, :, None, None].expand(-1, -1, 64, 64)
        u = F.gelu(self.u2(h2)); u = F.gelu(self.u1(torch.cat([u, h1], 1)))
        return 8 * torch.tanh(self.o(torch.cat([u, h0], 1)))

if a.warp == 3:
    FLOWD = torch.from_numpy(np.load(f"{ROOT}/data/flowgt_{a.game}.npz")["d"].astype(np.float32)).cuda()


SMASK = None
CONTENT_BOUNDS = None
def static_mask():
    """[1,1,64,64] float: 1 where the pixel is unchanged (max channel diff < 8/255) in >97% of training transitions."""
    global SMASK
    if SMASK is None:
        Ntr = int(0.8 * len(X)); idx = torch.arange(0, Ntr - S, 7, device=X.device)
        acc = torch.zeros(64, 64, device=X.device)
        for k in range(0, len(idx), 512):
            j = idx[k:k + 512]; acc += ((X[j + S].short() - X[j].short()).abs().amax(-1) < 8).float().sum(0)
        SMASK = (acc / len(idx) > 0.97).float()[None, None]
        print("static mask fraction %.3f" % float(SMASK.mean()), flush=True)
    return SMASK


def warp_img(x, fl, nearest=False, return_oob=False):
    if a.static_mask:   # static pixels are never moved, and moving content never reads from them (replicate inside the content area)
        global CONTENT_BOUNDS
        M = static_mask()
        if CONTENT_BOUNDS is None:
            cm = (M[0, 0].mean(0) < 0.99).nonzero().flatten()
            rm = (M[0, 0].mean(1) < 0.99).nonzero().flatten()
            CONTENT_BOUNDS = (
                (int(cm.min()), int(cm.max()) + 1, int(rm.min()), int(rm.max()) + 1)
                if len(cm) > 1 and len(rm) > 1 else ()
            )
        if not CONTENT_BOUNDS:
            return (x, torch.zeros_like(x[:, :1])) if return_oob else x
        c0, c1, r0, r1 = CONTENT_BOUNDS
        region = (..., slice(r0, r1), slice(c0, c1))
        warped = _warp(x[region].contiguous(), fl[region].contiguous(), nearest, return_oob)
        out = x.clone()
        if return_oob:
            patch, oob_patch = warped
            out[region] = patch
            mask = torch.zeros_like(x[:, :1])
            mask[region] = oob_patch
            return M * x + (1 - M) * out, (1 - M) * mask
        out[region] = warped
        return M * x + (1 - M) * out
    return _warp(x, fl, nearest, return_oob)


def _warp(x, fl, nearest=False, return_oob=False):
    B, _, H, W_ = x.shape
    if nearest: fl = fl.round()
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W_, device=x.device), indexing="ij")
    src_x = xx[None] - fl[:, 0]
    src_y = yy[None] - fl[:, 1]
    gx = src_x / (W_ - 1) * 2 - 1
    gy = src_y / (H - 1) * 2 - 1
    warped = F.grid_sample(x, torch.stack([gx, gy], -1), mode="nearest" if nearest else "bilinear", padding_mode="border", align_corners=True)
    if return_oob:
        mask = (src_x < 0) | (src_x > W_ - 1) | (src_y < 0) | (src_y > H - 1)
        return warped, mask[:, None].to(x.dtype)
    return warped


net = UNet(L=a.L, ch=a.ch, extra=3 * bool(a.warp_cond) + bool(a.oob_cond)).cuda()
fhead = FlowHead().cuda() if a.warp else None
print("params %.1fM" % (sum(q.numel() for q in net.parameters()) / 1e6), flush=True)


@torch.no_grad()
def fg_weight(x0, x1, fg_w=8.0, r=4):
    """0%-label global-scroll-compensated foreground saliency weight.
    Cancels global camera translation so background walls/grass -> 0 and ONLY foreground sprites (player, enemies, projectiles) get boosted."""
    B, C, H, W = x0.shape
    y0 = F.avg_pool2d(x0, 2); y1 = F.avg_pool2d(x1, 2); r2 = r // 2
    y1_in = y1[:, :, r2:32 - r2, r2:32 - r2]
    best_err = torch.full((B,), 1e9, device=x0.device)
    best_dy = torch.zeros(B, dtype=torch.long, device=x0.device)
    best_dx = torch.zeros(B, dtype=torch.long, device=x0.device)
    for dy in range(-r2, r2 + 1):
        for dx in range(-r2, r2 + 1):
            err = (y1_in - y0[:, :, r2 - dy:32 - r2 - dy, r2 - dx:32 - r2 - dx]).abs().mean((1, 2, 3))
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_dy = torch.where(upd, torch.full_like(best_dy, dy * 2), best_dy)
            best_dx = torch.where(upd, torch.full_like(best_dx, dx * 2), best_dx)
    x1_in = x1[:, :, r:H - r, r:W - r]
    best_err = torch.full((B,), 1e9, device=x0.device)
    best_res = torch.zeros(B, 1, H - 2 * r, W - 2 * r, device=x0.device)
    yy, xx = torch.meshgrid(torch.arange(r, H - r, device=x0.device), torch.arange(r, W - r, device=x0.device), indexing="ij")
    bi = torch.arange(B, device=x0.device)[:, None, None].expand(B, H - 2 * r, W - 2 * r)
    x0_hwc = x0.permute(0, 2, 3, 1)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            sy = (yy[None] - (best_dy + oy)[:, None, None]).clamp(0, H - 1)
            sx = (xx[None] - (best_dx + ox)[:, None, None]).clamp(0, W - 1)
            x0_s = x0_hwc[bi, sy, sx].permute(0, 3, 1, 2)
            diff = (x1_in - x0_s).abs().mean(1, keepdim=True)
            err = diff.mean((1, 2, 3))
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_res = torch.where(upd[:, None, None, None], diff, best_res)
    sm = F.avg_pool2d(best_res, 3, stride=1, padding=1)
    q85 = torch.quantile(sm.flatten(1), 0.85, dim=1).view(B, 1, 1, 1)
    thr = torch.maximum(q85 + 0.04, torch.full_like(q85, 0.08))
    fg_in = ((sm - thr) / 0.18).clamp(0.0, 1.0)
    fg_in = F.max_pool2d(fg_in, 5, stride=1, padding=2)   # wrap full sprite head-to-toe (~1.5-3% of pixels)
    fg = F.pad(fg_in, (r, r, r, r))
    return 1.0 + fg_w * fg

def rf_coeffs(t):
    """Exact MMSE EDM-style preconditioning for Rectified Flow x_t = (1-t) z + t x_1.
    Guarantees c_skip(0)=0 (zero z0 grain leak!), c_skip(1)=1, c_out(1)=0 (exact clean identity), unit target variance."""
    t4 = t[:, None, None, None]
    omt = 1.0 - t4
    denom = omt ** 2 + (t4 * SD) ** 2
    denom_sq = denom.sqrt()
    c_skip = (t4 * (SD ** 2)) / denom
    c_out  = (omt * SD) / denom_sq
    c_in   = 1.0 / denom_sq
    return c_skip, c_out, c_in, denom, denom_sq

def denoise(model, x, t, ctx, acts, ctx_sigma, cond_img=None):
    """Rectified Flow x1-prediction with exact preconditioning (t in [0, 1])."""
    c_skip, c_out, c_in, _, _ = rf_coeffs(t)
    F_pred = model(c_in * x, ctx, acts, t * 1000.0, ctx_sigma, cond_img)
    return c_skip * x + c_out * F_pred, F_pred


def predict_flow(act, previous, last):
    return fhead(act) if a.fh_act_only else fhead(act, (previous, last))


def warp_base(x, fl):
    boundary = bool(a.oob_cond) or a.oob_weight != 1.0
    warped = warp_img(x, fl, nearest=(a.warp >= 2), return_oob=boundary)
    return warped if boundary else (warped, None)


@torch.no_grad()
def sample(model, ctx, acts, steps=4, cfg=1.0, ctx_sigma=0.0, gen=None, smin=None, smax=None, rho=7.0, base=None, shared_noise=False):
    """Rectified Flow x1-prediction Euler sampler. Straight trajectory (zero brightness drift) + zero z0 leak on final step."""
    assert not a.resid and not a.warp and not a.warp_cond and not a.oob_cond
    B = ctx.shape[0]; dev = ctx.device
    def noise(shape):
        sample_shape = (1, *shape[1:]) if shared_noise else shape
        return torch.randn(sample_shape, device=dev, generator=gen).expand(shape)
    if ctx_sigma > 0: ctx = ctx + ctx_sigma * noise(ctx.shape)
    cs = torch.full((B,), ctx_sigma, device=dev)
    # Slightly denser near clean end (t -> 1) via power schedule 1 - (1 - u)^1.3 for crisp high-freq pixel art
    u = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    ts = 1.0 - (1.0 - u) ** 1.3
    ts[0] = 0.0; ts[-1] = 1.0
    x = noise((B, 3, 64, 64)).clone()
    for k in range(steps):
        tk = ts[k].expand(B)
        x_hat, _ = denoise(model, x, tk, ctx, acts, cs, None)
        if cfg != 1.0:
            x_u, _ = denoise(model, x, tk, ctx, torch.full_like(acts, NULL), cs, None)
            x_hat = x_u + cfg * (x_hat - x_u)
        x_hat = x_hat.clamp(-1.0, 1.0)
        if k == steps - 1:
            x = x_hat   # Exact clean x1 prediction at final step (zero division by 1-t, zero z0 grain!)
        else:
            t_cur, t_nxt = ts[k], ts[k + 1]
            alpha = (t_nxt - t_cur) / (1.0 - t_cur)
            x = (1.0 - alpha) * x + alpha * x_hat
    return x.clamp(-1.0, 1.0)

X = load_frames(a.game); S = GAMES[a.game]["stride"]; N = len(X); SK = S * a.skip
_FG = f"{ROOT}/data/flowgt_{a.game}.npz"
if os.path.exists(_FG):   # optical-flow motion of a (skip-strided) transition i -> i+SK = sum of the stride-level flows
    _d = torch.from_numpy(np.load(_FG)["d"].astype(np.float32)).cuda(); DK = _d.clone()
    for m_ in range(1, a.skip): DK[:len(_d) - S * m_] += _d[S * m_:]
    _thr = 0.5
    _sx = (DK[:, 0] > _thr).long() - (DK[:, 0] < -_thr).long(); _sy = (DK[:, 1] > _thr).long() - (DK[:, 1] < -_thr).long()
    if a.act == "flow": FLOW = 3 * (_sy + 1) + (_sx + 1)
    if a.warp == 3: FLOWD = DK


def context_window(starts, H):
    """test/val windows aligned with star.evaluate: target frames are starts + S*(2..H+1); L context frames end at starts + S."""
    off = torch.arange(-(a.L - 2), H + 2, device=starts.device) * SK
    return starts[:, None] + off[None]                                        # [B, L+H] absolute frame indices


def frames_at(ix, lo):
    return X[ix.clamp_min(lo)].permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0    # clamp: earliest context repeats inside the split


def rollout(model, x, A, steps, cfg, gen=None, shared_noise=False):
    """x [B,L+H,3,64,64] (only first L used); A [B,L+H-1] ids, A[:, j] drives frame j+1. returns [B,H,3,64,64]."""
    fr = [x[:, j] for j in range(a.L)]; acc = torch.zeros(x.shape[0], 2, device=x.device); outs = []
    for h in range(a.H):
        t = a.L + h                                                            # index of the frame to generate
        acts = A[:, t - a.L:t] if not a.noact else torch.full_like(A[:, :a.L], NULL)
        base = None
        if a.warp == 3:   # sub-pixel accumulator: shift by whole pixels, carry the remainder (no rounding drift, crisp pixels)
            with torch.no_grad(): acc = acc + predict_flow(acts[:, -1], fr[-2], fr[-1])[:, :, 0, 0]
            ish = acc.round(); acc = acc - ish
            base = warp_base(fr[-1], ish[:, :, None, None].expand(-1, -1, 64, 64))
        nf = sample(model, torch.stack(fr[-a.L:], 1), acts, steps, cfg, a.ctx_noise_inf, gen, base=base,
                    shared_noise=shared_noise)
        if a.proj != "none":
            with torch.no_grad(): pj = PTOK.decode(PTOK.i2l(PTOK.tokenize(nf[:, None])))[:, 0].clamp(-1, 1)
            fr.append(pj); outs.append(pj if a.proj == "both" else nf)
        else:
            fr.append(nf); outs.append(nf)
    return torch.stack(outs, 1)


pool = lambda v: float((-10 * torch.log10((10 ** (-v / 10)).mean(0))).mean())
if a.proj != "none":
    from star.models import Tokenizer
    _tp = a.proj_tok or f"{ROOT}/runs/{a.game}/tok_star_s0"; PTOK = Tokenizer(mode="frame").cuda().eval(); PTOK.load_state_dict(torch.load(f"{_tp}/best.pt"))

# ---------------------------------------------------------------- train
if a.cmd == "train":
    os.makedirs(RUN, exist_ok=True); json.dump(vars(a), open(f"{RUN}/config.json", "w"), indent=1); log = JsonLog(f"{RUN}/log.jsonl")
    XF = a.sf_depth if a.selfforce > 0 else 0                                 # extra leading frames for self-forcing
    # horizontal mirror of an action id: STAR-A codes 3*(h+1)+(v+1), flow codes 3*(sy+1)+(sx+1); procgen buttons swap left<->right
    if a.act == "stara": HFLIP = torch.tensor([6, 7, 8, 3, 4, 5, 0, 1, 2], device="cuda")
    elif a.act == "flow": HFLIP = torch.tensor([2, 1, 0, 5, 4, 3, 8, 7, 6], device="cuda")
    elif a.act == "gt": HFLIP = torch.tensor([0, 2, 1, 3, 5, 4], device="cuda")
    else: HFLIP = None
    if a.hflip > 0: assert HFLIP is not None, "--hflip needs an action space with a known mirror map"
    if HFLIP is not None and NA > len(HFLIP): HFLIP = torch.cat([HFLIP, torch.arange(len(HFLIP), NA, device="cuda")])   # NULL (CFG) maps to itself
    W = Windows(X, a.game, (a.L + XF) * a.skip + 1); gen = torch.Generator(device="cuda").manual_seed(a.seed)
    if a.cutfree:
        _r, _n = cutfree_windows(W); print("cutfree: cut rate %.4f, windows kept (n, range)" % _r, _n, flush=True)
    if a.excl_val:   # hold out the val split from training (clean validation for games whose val slice lies inside the fitting pool)
        _sp = W.s * (W.T - 1); W.ranges["train"] = (0, W.ranges["val"][0] - _sp)
        if W.valid is not None: _l, _h = W.ranges["train"]; W.vidx["train"] = torch.nonzero(W.valid[_l:_h]).flatten() + _l
    tlo, thi = W.ranges["train"]; tst = torch.arange(tlo, thi, device="cuda"); tw = None
    if a.rebalance > 0:   # down-weight static target transitions so they make up at most `rebalance` of each batch
        mot = DK[(tst + SK * (a.L - 1 + XF)).clamp(max=len(DK) - 1)].norm(dim=1); stat = mot < 0.5 * a.skip
        ns, nm = int(stat.sum()), int((~stat).sum()); tw = torch.ones(len(tst), device="cuda")
        if ns / len(tst) > a.rebalance: tw[stat] = a.rebalance / (1 - a.rebalance) * nm / ns
        print(f"rebalance: static share {ns / len(tst):.2f} -> {a.rebalance:.2f}", flush=True)
    opt = torch.optim.AdamW(list(net.parameters()) + (list(fhead.parameters()) if a.warp else []), lr=a.lr, weight_decay=1e-2, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 1000))
    scaler = torch.cuda.amp.GradScaler()
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    validation = Windows(X, a.game, (a.L + 8 - 1) * a.skip + 1)
    vlo, vhi = validation.ranges["val"]
    vst = validation.starts("val", n=64, spacing=max(1, (vhi - vlo) // 64)) + (a.L - 2) * SK
    best = 1e9; t0 = time.time()
    resume_path = f"{RUN}/resume.pt"
    first_step = 1
    if a.resume_every and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location="cpu")
        if state["config"] != vars(a):
            raise ValueError("resume arguments differ from the saved training arguments")
        net.load_state_dict(state["net"])
        if a.warp:
            fhead.load_state_dict(state["fhead"])
        ema = {k: v.to(X.device) for k, v in state["ema"].items()}
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        gen.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        first_step = state["step"] + 1
        best = state["best"]
        t0 -= state["elapsed"]
        del state
        print(f"resuming from step {first_step}", flush=True)

    def validate():
        cur = {k: v.clone() for k, v in net.state_dict().items()}; net.load_state_dict(ema); net.eval()
        H0 = a.H; a.H = 8; P, Lp, C = [], [], []
        with torch.no_grad():
            g = torch.Generator(device="cuda").manual_seed(0)
            for k in range(0, len(vst), 32):
                ix = context_window(vst[k:k+32], 8); x = frames_at(ix, vlo); A = get_actions(x, ix.clamp_min(vlo))
                pr = rollout(net, x, A, a.steps, 1.0, g); gt = x[:, a.L:]
                P.append(psnr(pr, gt)); Lp.append(lpips(pr, gt)); C.append(psnr(x[:, a.L - 1:a.L].expand_as(gt), gt))
        a.H = H0; net.load_state_dict(cur); net.train()
        return pool(torch.cat(P)), float(torch.cat(Lp).mean()), pool(torch.cat(C))

    for it in range(first_step, a.iters + 1):
        st_ = tst[torch.multinomial(tw, a.bs, replacement=True, generator=gen)] if tw is not None else W.sample("train", a.bs, gen)
        x = W.get(st_)[:, ::a.skip]                                           # [B,L+1(+1),3,64,64] at stride SK
        with torch.no_grad(): A = get_actions(x, st_[:, None] + SK * torch.arange(a.L + 1 + XF, device=st_.device)[None])
        if a.hflip > 0:   # action-equivariant mirror: flipped frames + mirrored action ids
            fm = torch.rand(x.shape[0], device=x.device) < a.hflip
            if fm.any(): x = x.clone(); A = A.clone(); x[fm] = x[fm].flip(-1); A[fm] = HFLIP[A[fm]]
        if XF:   # self-forcing: the last d context frames (d ~ U{1..XF}, prob. p) are the model rollout from the GT frames before them
            with torch.no_grad():
                sel = torch.rand(x.shape[0], device=x.device) < a.selfforce
                dep = torch.randint(1, XF + 1, (x.shape[0],), device=x.device)
                if sel.any():
                    x = x.clone()
                    for j in range(XF):   # frame L+j is generated for samples whose rollout depth reaches it
                        m_ = sel & (dep >= XF - j)
                        if m_.any(): x[m_, a.L + j] = sample(net, x[m_, j:j + a.L], A[m_, j:j + a.L], steps=a.sf_steps)
            x, A, st_ = x[:, XF:], A[:, XF:], st_ + XF * SK                          # [B,L]  (A[:, j] drives frame j+1; last = target transition)
        if a.noact: A = torch.full_like(A, NULL)
        elif a.p_drop > 0: A = torch.where(torch.rand(A.shape[0], 1, device=A.device) < a.p_drop, torch.full_like(A, NULL), A)
        ctx, tgt = x[:, :a.L], x[:, a.L]
        frame_tgt = tgt; base = x[:, a.L - 1]; l_warp = None; oob_mask = None
        if a.warp:                                                            # learned, action-conditioned motion prior
            fl = predict_flow(A[:, -1], x[:, a.L - 2], base)
            if a.warp == 3:   # direct supervision of the global shift by the measured (median optical-flow) camera motion
                dgt = FLOWD[(st_ + SK * (a.L - 1)).clamp(max=len(FLOWD) - 1)].clamp(-4 * a.skip, 4 * a.skip)
                l_warp = F.smooth_l1_loss(fl[:, :, 0, 0], dgt)
            else:
                wb = warp_img(base, fl)
                wm = 1 + 10 * (frame_tgt - base).abs().mean(1, keepdim=True)
                l_warp = (wm * (wb - frame_tgt).abs()).mean() / wm.mean()
            flow = fl.detach()
            if a.warp == 3 and a.oob_cond:
                # Match whole-pixel shifts seen with the subpixel carry at rollout time.
                phase = torch.rand((len(flow), 2, 1, 1), device=flow.device)
                flow = (flow + phase).floor()
            base, oob_mask = warp_base(base, flow)
        if a.resid: tgt = tgt - base                                          # residual target
        cimg = None
        cs = torch.rand(x.shape[0], device=x.device) * a.ctx_max if a.ctx_max > 0 else torch.zeros(x.shape[0], device=x.device)
        ctx = ctx + cs[:, None, None, None, None] * torch.randn_like(ctx)
        if a.warp_cond: cimg = base + cs[:, None, None, None] * torch.randn_like(base)      # context-noise augmentation on shift(x_t) too
        if a.oob_cond:
            cimg = oob_mask if cimg is None else torch.cat((cimg, oob_mask), 1)
        # ---- Rectified Flow x1-prediction with exact EDM preconditioning & Logit-Normal t (ZERO LPIPS loss!) ----
        Bn = x.shape[0]; z0 = torch.randn_like(tgt)
        # Logit-Normal(0, 1.0) concentrates capacity on mid-to-clean detail; 10% uniform ensures exact t=0 coverage
        t_ln = torch.sigmoid(torch.randn(Bn, device=x.device))
        t_u  = torch.rand(Bn, device=x.device)
        tt = torch.where(torch.rand(Bn, device=x.device) < 0.1, t_u, t_ln).clamp(0.0, 0.995)
        t4 = tt[:, None, None, None]
        xt = (1.0 - t4) * z0 + t4 * tgt
        c_skip, c_out, c_in, denom, denom_sq = rf_coeffs(tt)
        with torch.autocast('cuda', dtype=torch.float16):
            d, F_pred = denoise(net, xt, tt, ctx, A, cs, cimg)
            d = d.float(); F_pred = F_pred.float()
        # Exact analytical singularity-free velocity error: (x_hat - x_1)/(1 - t) = (SD/denom_sq)*F_pred + (t*SD^2*z0 - (1-t)*tgt)/denom
        v_err = (SD / denom_sq) * F_pred + (t4 * (SD ** 2) * z0 - (1.0 - t4) * tgt) / denom
        # Exact L2 Rectified Flow velocity loss (mathematically exact continuity-equation ODE, zero LPIPS hacking!)
        if a.fg_w > 0:
            fw = fg_weight(x[:, a.L - 1], frame_tgt, fg_w=a.fg_w)
            per = (fw * (v_err ** 2)).mean((1, 2, 3)) / fw.mean((1, 2, 3))
        else:
            per = (v_err ** 2).mean((1, 2, 3))
        loss = per.mean(); extra = {'l_rf': float(loss)}
        sigma = 1.0 - tt   # low-noise threshold (t > 0.5 => sigma < 0.5) for STAR-A consistency
        w = torch.ones(Bn, device=x.device); mw = torch.ones_like(tgt[:, :1])
        if oob_mask is not None and it % 200 == 0:
            extra["boundary_frac"] = float(oob_mask.mean())
        if l_warp is not None: loss = loss + a.warp_w * l_warp; extra["warp"] = float(l_warp)
        low = sigma < a.sig_c
        if a.consist > 0 and a.act == "stara" and low.any():      # x_hat must carry the commanded action (frozen STAR-A, grad into x_hat)
            xh = (d[low] + (base[low] if a.resid else 0)).clamp(-1, 1); x0c = x[low, a.L - 1]
            zp = STARA.encode_hist(x[low, a.L - 2], x0c, xh) if getattr(STARA, "hist", 0) else STARA.encode(x0c, xh); valid = A[low] != NULL
            zq = torch.stack([A[low, -1] // 3 - 1, A[low, -1] % 3 - 1], 1).float()
            m_ = valid[:, -1]
            if m_.any(): lc = F.mse_loss(zp[m_], zq[m_]); loss = loss + a.consist * lc; extra["consist"] = float(lc)
        if a.edge > 0 and low.any():
            kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=d.device)
            sob = lambda im: torch.cat([F.conv2d(im.mean(1, keepdim=True), kx[None, None], padding=1), F.conv2d(im.mean(1, keepdim=True), kx.T[None, None], padding=1)], 1)
            le = (sob((d[low] + (base[low] if a.resid else 0)).clamp(-1, 1)) - sob(frame_tgt[low])).abs().mean(); loss = loss + a.edge * le; extra["edge"] = float(le)
        if a.cf > 0 and not a.noact:                                # counterfactual margin: the true action must explain x_{t+1} better
            perm = torch.randperm(A.shape[0], device=A.device); An = A.clone(); An[:, -1] = A[perm, -1]
            neq = (An[:, -1] != A[:, -1]) & (A[:, -1] != NULL)
            if neq.any():
                with torch.autocast("cuda", dtype=torch.float16):
                    dn = denoise(net, xt, tt, ctx, An, cs, cimg)[0].float()
                pern = (w[:, None, None, None] * mw * (dn - tgt) ** 2).mean((1, 2, 3))
                lcf = F.relu(0.05 + per[neq] / w[neq] - pern[neq] / w[neq]).mean(); loss = loss + a.cf * lcf; extra["cf"] = float(lcf)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(list(net.parameters()) + (list(fhead.parameters()) if a.warp else []), 1.0); scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - 0.999) if v.dtype.is_floating_point else ema[k].copy_(v)
        if it % 200 == 0: log(step=it, loss=float(loss), gn=float(gn), sec=round(time.time() - t0), **extra)
        if it % a.val_every == 0 or it == a.iters:
            vp, vl, vc = validate(); log(step=it, val_psnr8=vp, val_lpips8=vl, val_copy8=vc)
            if a.warp: torch.save(fhead.state_dict(), f"{RUN}/fhead_{it}.pt")
            torch.save(ema, f"{RUN}/ema_{it}.pt"); torch.save(ema, f"{RUN}/last.pt")
            if vl < best:
                best = vl; torch.save(ema, f"{RUN}/best.pt")
                if a.warp: torch.save(fhead.state_dict(), f"{RUN}/fhead_best.pt")               # select on perceptual quality
        if a.resume_every and (it % a.resume_every == 0 or it == a.iters):
            torch.save(dict(
                step=it, config=vars(a), net=net.state_dict(), ema=ema,
                fhead=fhead.state_dict() if a.warp else None, opt=opt.state_dict(),
                scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                generator=gen.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(), best=best, elapsed=time.time() - t0,
            ), resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
    open(f"{RUN}/DONE", "w").write(str(best))

# ---------------------------------------------------------------- eval (same 57 test contexts / targets as star.evaluate)
else:
    weights = f"ema_{a.ckpt_step}.pt" if a.ckpt_step else "best.pt"
    net.load_state_dict(torch.load(f"{RUN}/{weights}")); net.eval()
    if a.warp:
        flow_weights = f"fhead_{a.ckpt_step}.pt" if a.ckpt_step else "fhead_best.pt"
        flow_state = torch.load(f"{RUN}/{flow_weights}")
        state = fhead.load_state_dict(flow_state, strict=False)
        optional = {"ao.0.weight", "ao.0.bias", "ao.2.weight", "ao.2.bias"}
        missing = set(state.missing_keys)
        if state.unexpected_keys or (missing and (a.fh_act_only or missing != optional)):
            raise ValueError(f"incompatible FlowHead: {state}")
        fhead.eval()
    if a.cmd == "clips":
        with open(a.clip_spec) as f:
            spec = json.load(f)
        outputs = {}

        @torch.no_grad()
        def generate(section, kind):
            a.H = H = section["horizon"]
            val_start, test_start, _ = split_boundaries(a.game, N)
            lo, hi = (val_start, test_start) if section["split"] == "val" else (test_start, N)
            starts = section["starts"]
            episodes = episode_ids(a.game, N)
            for idx in starts:
                first, last = idx - (a.L - 1) * SK, idx + H * SK
                if first < lo or last >= hi or (episodes is not None and episodes[first] != episodes[last]):
                    raise ValueError(f"invalid rollout start {idx} for {kind}")
            probe = kind == "probe"
            batch_size = 1 if probe else 4
            for i in range(0, len(starts), batch_size):
                # A frame indexed t0 is the last observed frame (shown as t=0).
                start = torch.tensor(starts[i:i + batch_size], device=X.device) - SK
                ix = context_window(start, H)
                x = frames_at(ix, lo)
                A = get_actions(x, ix.clamp_min(lo))
                if probe and "probe_seqs" in spec:   # per-step action sequences [n, H] (e.g. jump -> land -> run)
                    seqs = torch.as_tensor(spec["probe_seqs"], device=X.device)[:, :H]
                    x = x.expand(len(seqs), -1, -1, -1, -1)
                    A = A.expand(len(seqs), -1).clone()
                    A[:, a.L - 1:] = seqs
                elif probe:
                    codes = torch.as_tensor(spec["probe_codes"], device=X.device)
                    x = x.expand(len(codes), -1, -1, -1, -1)
                    A = A.expand(len(codes), -1).clone()
                    A[:, a.L - 1:] = codes[:, None]
                elif kind == "donor":
                    donors = torch.tensor(section["donor_starts"][i:i + batch_size], device=X.device)
                    if episodes is not None and any(episodes[s] == episodes[d]
                                                    for s, d in zip(starts[i:i + batch_size], donors.cpu().tolist())):
                        raise ValueError("a donor must come from a different episode")
                    donor_ix = context_window(donors - SK, H)
                    donor_actions = get_actions(frames_at(donor_ix, lo), donor_ix)
                    A[:, a.L - 1:] = donor_actions[:, a.L - 1:]
                actions = A.cpu().numpy()
                for j, ids in enumerate([actions] if probe else actions):
                    outputs[f"{kind}_{i + j}_actions"] = ids
                for cfg in section["cfgs"]:
                    gen = torch.Generator(device=X.device).manual_seed(1729 + i)
                    # Identical sampling noise isolates the commanded code for the probes.
                    pred = rollout(net, x, A, a.steps, cfg, gen, shared_noise=probe)
                    clip = torch.cat((x[:, a.L - 1:a.L], pred), 1).half().cpu().numpy()
                    for j, video in enumerate([clip] if probe else clip):
                        outputs[f"{kind}_{i + j}_cfg{cfg:g}"] = video if probe else video[None]
                print(f"generated {kind} {min(i + batch_size, len(starts))}/{len(starts)}", flush=True)

        for kind in ("rollout", "donor", "probe"):
            if kind in spec:
                generate(spec[kind], kind)
        np.savez_compressed(a.clip_out, **outputs)
        raise SystemExit(0)
    T = 2 + a.H; Wt = Windows(X, a.game, T); lo, hi = Wt.ranges[a.split]; spacing = max(S * T, (hi - lo) // a.n)
    starts = Wt.starts(a.split, n=a.n, spacing=spacing); starts = starts[starts + SK * (a.H + 1) < N]; B = 16
    if a.starts: starts = torch.tensor([int(v) - SK for v in a.starts.split(",")], device=X.device)
    ix_all = context_window(starts, a.H)
    with torch.no_grad():
        oracle = torch.cat([get_actions(frames_at(ix_all[k:k+B], lo), ix_all[k:k+B].clamp_min(lo)) for k in range(0, len(starts), B)])   # [N, L+H-1]
    if a.cmd == "eval":
        donor = oracle.roll(len(oracle) // 2, 0).clone(); donor[:, :a.L - 1] = oracle[:, :a.L - 1]
        g = torch.Generator(device="cuda").manual_seed(a.seed + 7); uni = torch.randint(0, NA, oracle.shape, device="cuda", generator=g); uni[:, :a.L - 1] = oracle[:, :a.L - 1]
        tag = a.tag or f"st{a.steps}_cfg{a.cfg:g}" + (f"_smin{a.smin:g}" if a.smin != 2e-3 else "") + (f"_cn{a.ctx_noise_inf:g}" if a.ctx_noise_inf else "") + ("" if a.proj == "none" else f"_proj{a.proj}")
        out = f"{ROOT}/eval/{a.game}/diam_{a.name}_s{a.seed}_{tag}"; os.makedirs(out, exist_ok=True)
        mb = lambda pr, gt: dict(psnr=psnr(pr, gt), ssim=ssim(pr, gt), lpips=lpips(pr, gt))
        per = {}; res = dict(name=a.name, seed=a.seed, n_contexts=len(starts), steps=a.steps, cfg=a.cfg); vids = {}
        with torch.no_grad():
            rows = [mb(frames_at(ix_all[k:k+B], lo)[:, a.L - 1:a.L].expand(-1, a.H, -1, -1, -1), frames_at(ix_all[k:k+B], lo)[:, a.L:]) for k in range(0, len(starts), B)]
            per["copy"] = {m: torch.cat([d[m] for d in rows]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
            for an, Aall in (("oracle", oracle), ("donor", donor), ("uniform", uni)):
                gen = torch.Generator(device="cuda").manual_seed(a.seed); rows = []; t0 = time.time()
                for k in range(0, len(starts), B):
                    x = frames_at(ix_all[k:k+B], lo); pr = rollout(net, x, Aall[k:k+B], a.steps, a.cfg, gen); rows.append(mb(pr, x[:, a.L:]))
                    if an == "oracle" and k == 0: vids["diamond"] = pr[:a.save_videos].cpu().numpy()
                key = f"diamond|{an}"; per[key] = {m: torch.cat([d[m] for d in rows]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
                res[key + "|sec_per_frame"] = (time.time() - t0) / (len(starts) * a.H)
                m = per[key]; print(key, "pooled PSNR %.2f (copy %.2f) LPIPS %.3f SSIM %.3f" % (pool(torch.tensor(m["psnr"])), pool(torch.tensor(per["copy"]["psnr"])), m["lpips"].mean(), m["ssim"].mean()), flush=True)
        np.savez_compressed(f"{out}/per_context.npz", **{f"{k}|{m}": v for k, d in per.items() for m, v in d.items()})
        np.savez_compressed(f"{out}/videos.npz", gt=frames_at(ix_all[:a.save_videos], lo)[:, a.L - 2:].cpu().numpy(), **vids)
        # single-stream speed (batch 1, 16 frames, after warm-up; includes the whole autoregressive loop)
        with torch.no_grad():
            x1 = frames_at(ix_all[:1], lo); g1 = torch.Generator(device="cuda").manual_seed(0); H0 = a.H; a.H = 16
            rollout(net, x1, oracle[:1], a.steps, a.cfg, g1); torch.cuda.synchronize(); t1 = time.time()
            for _ in range(3): rollout(net, x1, oracle[:1], a.steps, a.cfg, g1)
            torch.cuda.synchronize(); res["fps_b1"] = 3 * 16 / (time.time() - t1); a.H = H0
        json.dump(res, open(f"{out}/summary.json", "w"), indent=1); print("saved", out, "fps_b1", res["fps_b1"])
    else:   # ctrl: action-probing grid + realised-motion direction accuracy (source-agnostic, optical-flow based)
        import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        out = f"{ROOT}/eval/{a.game}/ctrldiam_{a.name}_s{a.seed}_cfg{a.cfg:g}" + (f"_st{a.steps}" if a.steps != 3 else "") + (f"_smin{a.smin:g}" if a.smin != 2e-3 else ""); os.makedirs(out, exist_ok=True)
        img = lambda x: ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
        FG = np.load(f"{ROOT}/data/flowgt_{a.game}.npz"); fcode = torch.from_numpy(FG["code"]).cuda(); thr = float(FG["thr"])
        # direction meaning of every action code: majority optical-flow direction over the test transitions
        tr_codes = oracle[:, a.L - 1:].flatten()
        # code meaning = sign of the code's mean optical-flow vector over the test transitions (as in STAR-A Gate 4)
        tr_d = DK[ix_all[:, a.L - 1:-1].clamp_min(lo).flatten()]
        gt8 = float(torch.stack([DK[ix_all[:, a.L - 1 + j].clamp_min(lo)] for j in range(8)], 0).sum(0).norm(dim=1).mean())   # GT 8-step displacement
        def _dir(c, t=0.25):
            if not (tr_codes == c).any(): return 4
            mx, my = tr_d[tr_codes == c].mean(0).tolist(); sx = 1 if mx > t else -1 if mx < -t else 0; sy = 1 if my > t else -1 if my < -t else 0
            return 3 * (sy + 1) + (sx + 1)
        dir_of = {c: _dir(c) for c in range(NA)}
        if a.act == "flow": dir_of = {c: c for c in range(9)}
        if a.probe_codes: probe = [int(c) for c in a.probe_codes.split(",")]
        else:   # one code per direction of interest: static, left-scroll, right-scroll, up (jump), down
            want = [4, 3, 5, 1, 7]; probe = []
            for d in want:
                cs = [c for c in range(NA) if dir_of[c] == d]
                if cs: probe.append(max(cs, key=lambda c: int((tr_codes == c).sum())))
        BTN = ["noop", "left", "right", "jump", "right+jump", "left+jump"]
        names = {0: "up-left", 1: "up", 2: "up-right", 3: "left", 4: "static", 5: "right", 6: "down-left", 7: "down", 8: "down-right"}
        def realised(fr):   # fr [T,3,64,64] -> per-transition flow direction codes and summed displacement (px)
            g = [cv2.cvtColor((img(f) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for f in fr]; d = []
            for u, v in zip(g[:-1], g[1:]):
                fl = cv2.calcOpticalFlowFarneback(u, v, None, 0.5, 3, 9, 3, 5, 1.1, 0); d.append((np.median(fl[..., 0]), np.median(fl[..., 1])))
            d = np.array(d); sx = np.where(d[:, 0] > thr, 1, np.where(d[:, 0] < -thr, -1, 0)); sy = np.where(d[:, 1] > thr, 1, np.where(d[:, 1] < -thr, -1, 0))
            return 3 * (sy + 1) + (sx + 1), d.sum(0)
        Hp = 8; H0 = a.H; a.H = Hp; hits = {c: [] for c in probe}; spread = []; grids = []; along = {}; mag = {}
        ctxs = list(range(0, len(starts), max(1, len(starts) // 12)))[:12]
        for n_ctx, ci in enumerate(ctxs):
            x = frames_at(ix_all[ci:ci + 1], lo).expand(len(probe), -1, -1, -1, -1).contiguous()
            A = torch.tensor(probe, device="cuda")[:, None].expand(-1, oracle.shape[1]).clone(); A[:, :a.L - 1] = oracle[ci, :a.L - 1]
            with torch.no_grad(): R = rollout(net, x, A, a.steps, a.cfg, torch.Generator(device="cuda").manual_seed(ci))
            spread.append(float((R[:, None] - R[None]).abs().mean((2, 3, 4, 5)).sum() / max(1, len(probe) * (len(probe) - 1))))
            for j, c in enumerate(probe):
                rc, disp = realised(torch.cat([x[j, a.L - 1:a.L], R[j]]))
                hits[c].append(float((rc == dir_of[c]).mean()))
                dd = dir_of[c]; u = np.array([dd % 3 - 1, dd // 3 - 1], np.float32); nu = np.linalg.norm(u)
                along.setdefault(c, []).append(float(disp @ u / nu) if nu > 0 else float(-np.linalg.norm(disp)))   # static: -|drift|
                mag.setdefault(c, []).append(float(np.linalg.norm(disp)))
            if n_ctx < 3: grids.append((x[0, a.L - 1], R))
        a.H = H0
        fig, ax = plt.subplots(3 * len(probe), Hp + 1, figsize=(1.25 * (Hp + 1), 1.3 * 3 * len(probe)))
        for g_, (x0, R) in enumerate(grids):
            for j, c in enumerate(probe):
                r = g_ * len(probe) + j; ax[r, 0].imshow(img(x0), interpolation="nearest"); ax[r, 0].set_ylabel(f"start {g_}\n" + (f"{BTN[c]} (scroll {names[dir_of[c]]})" if a.act == "gt" else f"{names[dir_of[c]]} (a={c})"), fontsize=6)
                for k in range(Hp): ax[r, k + 1].imshow(img(R[j, k]), interpolation="nearest")
        for aa in ax.flat: aa.set_xticks([]); aa.set_yticks([])
        for k, h in enumerate(["start"] + [f"t+{h}" for h in range(1, Hp + 1)]): ax[0, k].set_title(h, fontsize=7)
        fig.suptitle(f"STAR-D action probing ({a.act} actions, cfg={a.cfg:g})", fontsize=9); plt.tight_layout(); plt.savefig(f"{out}/probe_grid.png", dpi=130); plt.close()
        res = dict(act=a.act, probe={str(c): (BTN[c] + "/" if a.act == "gt" else "") + names[dir_of[c]] for c in probe}, dir_acc={names[dir_of[c]]: float(np.mean(v)) for c, v in hits.items()},
                   dir_acc_moving=float(np.mean([np.mean(v) for c, v in hits.items() if dir_of[c] != 4])) if any(dir_of[c] != 4 for c in probe) else None,
                   spread=float(np.mean(spread)), copy_dir_acc_moving=0.0,
                   disp8_along_px={names[dir_of[c]]: round(float(np.mean(v)), 2) for c, v in along.items()},
                   disp8_mag_px={names[dir_of[c]]: round(float(np.mean(v)), 2) for c, v in mag.items()},
                   disp8_along_moving_px=float(np.mean([np.mean(v) for c, v in along.items() if dir_of[c] != 4])) if any(dir_of[c] != 4 for c in probe) else None,
                   gt_disp8_px=gt8)
        json.dump(res, open(f"{out}/summary.json", "w"), indent=1); print(res)
