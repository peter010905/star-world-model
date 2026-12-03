"""Importable inference for direct STAR-D world models (resid=0, warp=0), for demos and speed/spec tables.
Network and sampler are copied verbatim from star/diamond.py (a training/eval script that runs on import);
star.dworld check verifies bit-level agreement with clips produced by diamond.py."""
import json, math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from star.common import ROOT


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
    def __init__(self, NA, L=4, ch=64, cdim=256, extra=0):
        super().__init__()
        self.L = L; self.cdim = cdim; self.extra = extra
        self.aemb = nn.Embedding(NA + 1, 64)
        self.cond = nn.Sequential(nn.Linear(64 * L + 128 + 64, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        C = [ch, 2 * ch, 4 * ch, 4 * ch]
        self.inp = nn.Conv2d(3 * (L + 1) + extra, C[0], 3, padding=1)
        self.down = nn.ModuleList(); self.dattn = nn.ModuleList(); cin = C[0]
        for i, c in enumerate(C):
            self.down.append(nn.ModuleList([AdaGNBlock(cin, c, cdim), AdaGNBlock(c, c, cdim)])); cin = c
            self.dattn.append(Attn(c) if i >= 2 else nn.Identity())
        self.mid1 = AdaGNBlock(cin, cin, cdim); self.mattn = Attn(cin); self.mid2 = AdaGNBlock(cin, cin, cdim)
        self.up = nn.ModuleList(); self.uattn = nn.ModuleList()
        for i, c in reversed(list(enumerate(C))):
            self.up.append(nn.ModuleList([AdaGNBlock(cin + c, c, cdim), AdaGNBlock(c + c, c, cdim)])); cin = c
            self.uattn.append(Attn(c) if i >= 2 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(32, C[0]), nn.SiLU(), nn.Conv2d(C[0], 3, 3, padding=1))

    def forward(self, x_in, ctx, acts, c_noise, ctx_sigma, cond_img=None):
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


class DirectSim:
    """Load runs/<game>/diam_<name>_s<seed> (direct model) and roll it out one frame per action."""
    def __init__(self, game, name, seed=0, ckpt=None, weights=None, steps=6, cfg=1.0, smin=2e-3):
        self.run = f"{ROOT}/runs/{game}/diam_{name}_s{seed}"; c = json.load(open(f"{self.run}/config.json"))
        assert not c.get("resid", 0) and not c.get("warp", 0), "DirectSim supports direct models only (resid=0, warp=0)"
        self.L = c["L"]; self.act = c.get("act", "lam"); self.NA = {"lam": 16, "gt": 6}.get(self.act, 9); self.NULL = self.NA
        self.SD = c.get("sd") or 0.5; self.SMAX = 5.0 * self.SD / 0.5; self.smin = smin; self.steps = steps; self.cfg = cfg
        self.net = UNet(self.NA, L=self.L, ch=c["ch"], extra=3 * bool(c.get("warp_cond", 0))).cuda().eval()
        w = weights or f"{self.run}/" + (f"ema_{ckpt}.pt" if ckpt else "best.pt")
        self.net.load_state_dict(torch.load(w, map_location="cuda")); self.weights = w; self.ctx = None; self.hist = None

    def params(self): return sum(p.numel() for p in self.net.parameters())

    def denoise(self, x, sigma, ctx, acts, ctx_sigma):
        s = sigma[:, None, None, None]; SD = self.SD
        c_skip = SD ** 2 / (s ** 2 + SD ** 2); c_out = s * SD / (s ** 2 + SD ** 2).sqrt(); c_in = 1 / (s ** 2 + SD ** 2).sqrt()
        return c_skip * x + c_out * self.net(c_in * x, ctx, acts, sigma.log() / 4, ctx_sigma)

    @torch.no_grad()
    def sample(self, ctx, acts, steps=None, cfg=None, gen=None, shared_noise=False, rho=7.0):
        steps = steps or self.steps; cfg = self.cfg if cfg is None else cfg; B = ctx.shape[0]; dev = ctx.device
        smax, smin = self.SMAX, self.smin
        def noise(shape):
            return torch.randn((1, *shape[1:]) if shared_noise else shape, device=dev, generator=gen).expand(shape)
        cs = torch.full((B,), 0.0, device=dev)
        i = torch.arange(steps, device=dev); sig = (smax ** (1 / rho) + i / max(steps - 1, 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        sig = torch.cat([sig, sig.new_zeros(1)]); x = noise((B, 3, 64, 64)) * sig[0]
        for k in range(steps):
            s = sig[k].expand(B); d = self.denoise(x, s, ctx, acts, cs)
            if cfg != 1.0: du = self.denoise(x, s, ctx, torch.full_like(acts, self.NULL), cs); d = du + cfg * (d - du)
            x = x + (x - d) / sig[k] * (sig[k + 1] - sig[k])
        return x.clamp(-1, 1)

    def reset(self, frames, acts):
        """frames [B,L,3,64,64] in [-1,1]; acts [B,L] ids where acts[:, j] drove frames[:, j] -> frames[:, j+1] (last one = most recent)."""
        self.ctx = frames.clone(); self.hist = acts.clone(); return self.ctx[:, -1]

    def step(self, aid, gen=None):
        B = self.ctx.shape[0]; a_ = torch.full((B, 1), int(aid), device=self.ctx.device, dtype=torch.long) if not torch.is_tensor(aid) else aid.view(B, 1)
        self.hist = torch.cat([self.hist[:, 1:], a_], 1)
        nf = self.sample(self.ctx, self.hist, gen=gen); self.ctx = torch.cat([self.ctx[:, 1:], nf[:, None]], 1); return nf


if __name__ == "__main__":   # equivalence check against diamond.py clips (same weights, seeds and action programs)
    import sys
    from star.common import load_frames, GAMES
    game, name, ckpt, clips, spec, steps, cfg = sys.argv[1:8]
    sim = DirectSim(game, name, ckpt=int(ckpt), steps=int(steps)); sp = json.load(open(spec)); z = np.load(clips)
    X = load_frames(game); N = len(X); S = GAMES[game]["stride"]; lo = int(0.9 * N); L = sim.L; H = sp["probe"]["horizon"]
    from star.stara import load_stara
    SA = load_stara(json.load(open(f"{sim.run}/config.json"))["stara"])
    for i, t0 in enumerate(sp["probe"]["starts"][:2]):
        ix = torch.arange(t0 - (L - 1) * S, t0 + 1, S, device="cuda").clamp_min(lo)                  # L context frames ending at t0
        x = X[ix].permute(0, 3, 1, 2).float()[None] / 127.5 - 1.0
        hist = SA.codes(x[0, :-1], x[0, 1:])[None]                                                  # [1, L-1] inferred from GT
        seqs = torch.as_tensor(sp["probe_seqs"], device="cuda")[:, :H]; n = len(seqs)
        A = torch.cat([hist.expand(n, -1), seqs], 1)                                                # A[:, j] drives frame j+1
        fr = [x[:, j].expand(n, -1, -1, -1) for j in range(L)]; gen = torch.Generator(device="cuda").manual_seed(1729 + i); outs = []
        for h in range(H):
            t = L + h; nf = sim.sample(torch.stack(fr[-L:], 1), A[:, t - L:t], cfg=float(cfg), gen=gen, shared_noise=True); fr.append(nf); outs.append(nf)
        mine = torch.stack(outs, 1).half().cpu().numpy(); ref = z[f"probe_{i}_cfg{cfg}"][:, 1:]
        print(f"start {i}: max |dworld - diamond| = {np.abs(mine.astype(np.float32) - ref.astype(np.float32)).max():.4f}, mean = {np.abs(mine.astype(np.float32) - ref.astype(np.float32)).mean():.5f}")
