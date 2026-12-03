"""STAR-A: appearance-invariant, motion-centric latent action model.

z = E(x_t, x_{t+1}) in [-1,1]^2  ->  FSQ {-1,0,+1}^2  (9 codes, code 4 = origin = 'static')
  * motion-centric encoder: shared conv trunk f(.) on both frames -> local correlation volume corr(f(x_t), f(x_{t+1})) (+-4 cells @16x16)
    plus the frame difference; no raw-appearance path into the action
  * shared colour jitter (channel permutation, gain/bias) + random grayscale (p=0.5) on both frames
  * static anchor: 15% of pairs are (x_t, x_t) and must map to the origin  (||z||^2)
  * flip equivariance: z(flip x_t, flip x_{t+1}) = (-z_0, z_1)  -> axis 0 is the horizontal-motion axis
  * motion-weighted decoder: D(x_t, q) predicts x_{t+1}, L1 weighted by 1 + 10 |x_{t+1} - x_t|
train: python -m star.stara train --name a_sonic [--games sonic]          (multi-game: --games sonic,zelda,picodoom,pong,pole)
gates: python -m star.stara gates --name a_sonic
"""
import argparse, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from star.common import ROOT, load_frames, Windows, GAMES, seed_all, JsonLog


class Trunk(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, ch, 3, 1, 1), nn.GELU(), nn.Conv2d(ch, ch, 4, 2, 1), nn.GELU(),
                               nn.Conv2d(ch, ch, 3, 1, 1), nn.GELU(), nn.Conv2d(ch, ch, 4, 2, 1))          # 64 -> 16
    def forward(self, x): return F.normalize(self.f(x), dim=1)


def corr_volume(f0, f1, r=4):
    """local correlation between f0 and shifted f1: [B, (2r+1)^2, H, W]."""
    B, C, H, W = f0.shape; f1p = F.pad(f1, (r, r, r, r)); out = []
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out.append((f0 * f1p[:, :, dy:dy + H, dx:dx + W]).sum(1, keepdim=True))
    return torch.cat(out, 1)


class STARA(nn.Module):
    def __init__(self, ch=64, r=4, antisym=0):
        super().__init__(); self.r = r; self.antisym = antisym
        self.trunk = Trunk(ch)
        cin = (2 * r + 1) ** 2 + 3
        self.head = nn.Sequential(nn.Conv2d(cin, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 128, 4, 2, 1), nn.GELU(),
                                  nn.Conv2d(128, 128, 4, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2))
        self._build_decoder(ch)

    def _build_decoder(self, ch):
        """decoder: predicts x_{t+1} from x_t and the quantised action (FiLM)"""
        self.d_in = nn.Conv2d(3, ch, 3, 1, 1); self.d_film = nn.Linear(2, 4 * ch)
        self.d1 = nn.Sequential(nn.Conv2d(ch, ch, 4, 2, 1), nn.GELU()); self.d2 = nn.Sequential(nn.Conv2d(ch, ch, 4, 2, 1), nn.GELU())
        self.u2 = nn.Sequential(nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.GELU()); self.u1 = nn.Sequential(nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.GELU())
        self.d_out = nn.Conv2d(2 * ch, 3, 3, 1, 1)

    def raw(self, f0, f1, x0, x1):
        return self.head(torch.cat([corr_volume(f0, f1, self.r), F.avg_pool2d(x1 - x0, 4)], 1))

    def encode(self, x0, x1):
        f0, f1 = self.trunk(x0), self.trunk(x1)
        if self.antisym:   # z(x0,x1) = -z(x1,x0): static pairs map exactly to the origin, time reversal flips the action
            return torch.tanh(0.5 * (self.raw(f0, f1, x0, x1) - self.raw(f1, f0, x1, x0)))
        return torch.tanh(self.raw(f0, f1, x0, x1))                                                # [B,2] pre-quant in (-1,1)

    @staticmethod
    def soft_assign(z, temp=0.1):
        grid = torch.stack(torch.meshgrid(torch.tensor([-1., 0., 1.]), torch.tensor([-1., 0., 1.]), indexing="ij"), -1).reshape(9, 2).to(z.device)
        return torch.softmax(-((z[:, None] - grid[None]) ** 2).sum(-1) / temp, -1)              # [B,9] in index order

    @staticmethod
    def quantize(z): return z + (torch.round(z) - z).detach()                                       # FSQ, 3 levels / dim

    @staticmethod
    def index(q): return ((q[:, 0].round() + 1) * 3 + (q[:, 1].round() + 1)).long()                # 0..8, 4 = static

    def decode(self, x0, q):
        g = self.d_film(q); s0, b0, s1, b1 = g[:, :, None, None].chunk(4, 1)
        h0 = self.d_in(x0); h0 = h0 * (1 + s0) + b0
        h1 = self.d1(h0); h2 = self.d2(h1) * (1 + s1) + b1
        u = self.u2(h2); u = self.u1(torch.cat([u, h1], 1))
        return (x0 + self.d_out(torch.cat([u, h0], 1))).clamp(-1, 1)

    @torch.no_grad()
    def codes(self, x0, x1): return self.index(self.quantize(self.encode(x0, x1)))


class STARA2(STARA):
    """v2: 5x5 cost volume (r=2) + feature difference; global (camera) and local (character) motion pooling; antisymmetric g."""
    def __init__(self, ch=64, res=16, antisym=1, no_corr=0):
        nn.Module.__init__(self); self.r = 2; self.antisym = antisym; self.res = res; self.no_corr = no_corr
        self.trunk = Trunk(ch)
        d = ch if no_corr else 25 + ch   # ablation: feature difference only (no 5x5 local correlation)
        self.mlp = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2))
        STARA._build_decoder(self, ch)

    def g(self, f1, f2):
        m = (f2 - f1) if self.no_corr else torch.cat([corr_volume(f1, f2, 2), f2 - f1], 1)
        mg = m.mean((2, 3)); ml = (m - mg[:, :, None, None]).amax((2, 3))
        return self.mlp(torch.cat([mg, ml], 1))

    def encode_raw(self, x0, x1):
        f1, f2 = self.trunk(x0), self.trunk(x1)
        if self.res == 8: f1, f2 = F.normalize(F.avg_pool2d(f1, 2), dim=1), F.normalize(F.avg_pool2d(f2, 2), dim=1)
        return 0.5 * (self.g(f1, f2) - self.g(f2, f1)) if self.antisym else self.g(f1, f2)

    def encode(self, x0, x1): return torch.tanh(self.encode_raw(x0, x1))


def load_stara(d):
    cfg = json.load(open(f"{d}/config.json"))
    m = (STARA2(ch=cfg.get("ch", 64), res=cfg.get("res", 16), antisym=cfg.get("antisym", 1), no_corr=cfg.get("no_corr", 0)) if cfg.get("arch") == "v2" else STARA(ch=cfg.get("ch", 64), antisym=cfg.get("antisym", 0))).cuda().eval(); m.load_state_dict(torch.load(f"{d}/best.pt")); return m


def jitter(x0, x1, gen=None):
    """identical strong colour jitter + 50% grayscale on both frames of each pair. x in [-1,1], [B,3,H,W]."""
    B = x0.shape[0]; dev = x0.device
    perm = torch.stack([torch.randperm(3, device=dev) for _ in range(B)])
    gi = perm[:, :, None, None].expand(-1, -1, 64, 64)
    x0, x1 = x0.gather(1, gi), x1.gather(1, gi)
    gain = torch.empty(B, 3, 1, 1, device=dev).uniform_(0.6, 1.4); bias = torch.empty(B, 3, 1, 1, device=dev).uniform_(-0.3, 0.3)
    x0, x1 = (x0 * gain + bias).clamp(-1, 1), (x1 * gain + bias).clamp(-1, 1)
    gray = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float()
    g0, g1 = x0.mean(1, keepdim=True).expand_as(x0), x1.mean(1, keepdim=True).expand_as(x1)
    return gray * g0 + (1 - gray) * x0, gray * g1 + (1 - gray) * x1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "gates"]); p.add_argument("--name", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--games", default="sonic"); p.add_argument("--iters", type=int, default=20000); p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--ch", type=int, default=64)
    p.add_argument("--p_static", type=float, default=0.15); p.add_argument("--w_static", type=float, default=0.1); p.add_argument("--w_flip", type=float, default=0.1)
    p.add_argument("--arch", default="v1", choices=["v1", "v2"]); p.add_argument("--res", type=int, default=16)
    p.add_argument("--vicreg", type=float, default=0.0, help="1 = add 0.5*L_var + 0.1*L_cov on moving z_raw (scaled)"); p.add_argument("--flip_axis0", type=int, default=0)
    p.add_argument("--grl", type=float, default=0.0, help="gradient-reversal game classifier on z_raw (multi-game)")
    p.add_argument("--no_corr", type=int, default=0, help="ablation: drop the 5x5 local correlation volume (feature difference only)")
    p.add_argument("--jitter", type=int, default=1, help="0 = ablation: no colour jitter / grayscale")
    p.add_argument("--antisym", type=int, default=1); p.add_argument("--w_ent", type=float, default=0.1, help="batch code-usage entropy maximisation on moving pairs")
    p.add_argument("--mw", type=float, default=10.0); p.add_argument("--skip", type=int, default=1, help="frame skip in units of the game stride")
    a = p.parse_args(); seed_all(a.seed)
    RUN = f"{ROOT}/runs/multi/stara_{a.name}_s{a.seed}"; games = a.games.split(",")
    if a.cmd == "train":
        os.makedirs(RUN, exist_ok=True); json.dump(vars(a), open(f"{RUN}/config.json", "w"), indent=1); log = JsonLog(f"{RUN}/log.jsonl")
        WS = {g: Windows(load_frames(g), g, 1 + a.skip) for g in games}
        m = (STARA2(ch=a.ch, res=a.res, antisym=a.antisym, no_corr=a.no_corr) if a.arch == "v2" else STARA(ch=a.ch, antisym=a.antisym)).cuda()
        params = list(m.parameters())
        if a.grl > 0 and len(games) > 1:
            gcls = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, len(games))).cuda(); params += list(gcls.parameters())
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05)
        gen = torch.Generator(device="cuda").manual_seed(a.seed); t0 = time.time()
        for it in range(1, a.iters + 1):
            parts = []; gid = []
            for gi_, g in enumerate(games):
                x = WS[g].get(WS[g].sample("train", a.bs // len(games), gen)); parts.append(x[:, [0, -1]]); gid.append(torch.full((x.shape[0],), gi_, device=x.device))
            x = torch.cat(parts); gid = torch.cat(gid); x0, x1 = jitter(x[:, 0], x[:, 1]) if a.jitter else (x[:, 0], x[:, 1])
            st = torch.rand(x0.shape[0], device=x0.device) < a.p_static
            x1 = torch.where(st[:, None, None, None], x0, x1)                                    # static anchors
            zr = m.encode_raw(x0, x1) if a.arch == "v2" else None
            z = torch.tanh(zr) if zr is not None else m.encode(x0, x1); q = m.quantize(z); pred = m.decode(x0, q)
            w = 1 + a.mw * (x1 - x0).abs().mean(1, keepdim=True)
            l_rec = (w * (pred - x1).abs()).mean() / w.mean()
            l_static = (z[st] ** 2).sum(1).mean() if st.any() else z.sum() * 0
            if a.arch == "v2":
                zfr = m.encode_raw(x0.flip(-1), x1.flip(-1))
                l_flip = ((zfr[:, 0] + zr[:, 0]) ** 2).mean() if a.flip_axis0 else ((zfr[:, 0] + zr[:, 0]) ** 2 + (zfr[:, 1] - zr[:, 1]) ** 2).mean()
            else:
                zf = m.encode(x0.flip(-1), x1.flip(-1))
                l_flip = ((zf[:, 0] + z[:, 0]) ** 2 + (zf[:, 1] - z[:, 1]) ** 2).mean()
            mov = (~st) & ((x1 - x0).abs().mean((1, 2, 3)) > 0.01)
            l_vic = z.sum() * 0
            if a.vicreg > 0 and mov.sum() > 8:
                zm = (zr if zr is not None else z)[mov]; zc = zm - zm.mean(0)
                l_var = F.relu(0.8 - (zm.var(0) + 1e-4).sqrt()).mean(); cov = zc.T @ zc / (len(zm) - 1)
                l_cov = (cov - torch.diag(torch.diag(cov))).pow(2).sum() / zm.shape[1]
                l_vic = a.vicreg * (0.5 * l_var + 0.1 * l_cov)
            l_grl = z.sum() * 0
            if a.grl > 0 and len(games) > 1:
                zz = (zr if zr is not None else z)
                l_grl = F.cross_entropy(gcls(zz.detach() - a.grl * (zz - zz.detach())), gid)   # forward = z, gradient into the encoder = -grl
            pm = m.soft_assign(z[~st]).mean(0); l_ent = (pm * (pm + 1e-8).log()).sum()             # = -H(mean code usage)
            loss = l_rec + a.w_static * l_static + a.w_flip * l_flip + a.w_ent * l_ent + l_vic + l_grl
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            if it % 200 == 0:
                idx = m.index(q.detach()); h = torch.bincount(idx[~st], minlength=9).float(); h = h / h.sum()
                log(step=it, loss=float(loss), rec=float(l_rec), static=float(l_static), flip=float(l_flip), ent=float(-l_ent), vic=float(l_vic), grl=float(l_grl),
                    code_entropy=float(-(h[h > 0] * h[h > 0].log2()).sum()), static_code_rate_on_anchors=float((idx[st] == 4).float().mean()) if st.any() else None, sec=round(time.time() - t0))
        torch.save(m.state_dict(), f"{RUN}/best.pt"); open(f"{RUN}/DONE", "w").write("ok")
    else:   # ---- gates on each game's test split ----
        m = load_stara(RUN); res = {}
        def nmi(x, y):
            from collections import Counter
            n = len(x); cx, cy, cxy = Counter(x.tolist()), Counter(y.tolist()), Counter(zip(x.tolist(), y.tolist()))
            H = lambda c: -sum(v / n * np.log(v / n) for v in c.values())
            I = sum(v / n * np.log((v / n) / (cx[i] / n * cy[j] / n)) for (i, j), v in cxy.items())
            return float(2 * I / max(H(cx) + H(cy), 1e-9))
        for g in games:
            sk = json.load(open(f"{RUN}/config.json")).get("skip", 1)
            X = load_frames(g); S = GAMES[g]["stride"]; W = Windows(X, g, 1 + sk); lo, hi = W.ranges["test"]; st = torch.arange(lo, hi, device="cuda")
            ids, sid = [], []
            with torch.no_grad():
                for k in range(0, len(st), 128):
                    x = W.get(st[k:k + 128])[:, [0, -1]]; ids.append(m.codes(x[:, 0], x[:, 1]).cpu()); sid.append(m.codes(x[:, 0], x[:, 0]).cpu())
            ids = torch.cat(ids).numpy(); sid = torch.cat(sid).numpy()
            r = dict(gate1_static_to_origin=float((sid == 4).mean()), code_hist=np.bincount(ids, minlength=9).tolist())
            fg = f"{ROOT}/data/flowgt_{g}.npz"
            if os.path.exists(fg):
                dfull = np.load(fg)["d"].astype(np.float32); dk = dfull.copy()
                for m_ in range(1, sk): dk[:len(dfull) - S * m_] += dfull[S * m_:]
                sxx = (dk[:, 0] > 0.5).astype(int) - (dk[:, 0] < -0.5).astype(int); syy = (dk[:, 1] > 0.5).astype(int) - (dk[:, 1] < -0.5).astype(int)
                code = (3 * (syy + 1) + (sxx + 1))[lo:hi][:len(ids)]
                half = len(ids) // 2; mp = {c: np.bincount(code[:half][ids[:half] == c], minlength=9).argmax() for c in np.unique(ids[:half])}
                pred = np.array([mp.get(c, 4) for c in ids[half:]]); mov = code[half:] != 4
                d = dk[lo:hi][:len(ids)]
                r.update(gate3_nmi=nmi(ids, code), probe_acc=float((pred == code[half:]).mean()), probe_acc_moving=float((pred[mov] == code[half:][mov]).mean()),
                         static_recall=float((ids[code == 4] == 4).mean()), moving_nonstatic=float((ids[code != 4] != 4).mean()),
                         gate2_active_codes=int((np.bincount(ids, minlength=9) / len(ids) > 0.01).sum()),
                         gate4_mean_dxdy={int(c): [round(float(d[ids == c, 0].mean()), 2), round(float(d[ids == c, 1].mean()), 2), int((ids == c).sum())] for c in np.unique(ids)},
                         gate5_gt_acc=1.0, gate5_copy_acc=float((ids == 4).mean()))
            ga = f"{ROOT}/data/{g}_actions.npy"
            if os.path.exists(ga) and sk == 1:   # ground-truth buttons (CoinRun): action taken at frame i produces frame i+1
                GA = np.load(ga)[GAMES[g]["skip"]:][lo:hi][:len(ids)].astype(np.int64)
                half = len(ids) // 2; mpg = {c: np.bincount(GA[:half][ids[:half] == c], minlength=6).argmax() for c in np.unique(ids[:half])}
                predg = np.array([mpg.get(c, np.bincount(GA[:half]).argmax()) for c in ids[half:]])
                r.update(gt_nmi=nmi(ids, GA), gt_probe_acc=float((predg == GA[half:]).mean()), gt_majority=float((GA[half:] == np.bincount(GA[:half]).argmax()).mean()),
                         gt_code_x_action={int(c): np.bincount(GA[ids == c], minlength=6).tolist() for c in np.unique(ids)})
            res[g] = r; print(g, r, flush=True)
        json.dump(res, open(f"{RUN}/gates.json", "w"), indent=1)
