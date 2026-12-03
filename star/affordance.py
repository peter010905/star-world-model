"""Action Affordance Filter P(a_t | x_t): which STAR-A codes are *possible* from the current frame alone (0% labels).
Targets are STAR-A codes of real transitions (x_t, x_{t+1}); no STAR-A / STAR-D retraining.
  python -m star.affordance train --game coinrun        # ~5 min, writes runs/<game>/afford_s0/{best.pt, meta.json}
  python -m star.affordance calib --game coinrun        # tau choice: false-block rate (unlabelled) + wall-block rate (hidden buttons, CoinRun)
Gate at inference: score = P(a|x_t) / P_prior(a); if a != 4 and score < tau -> a := 4 (static)."""
import argparse, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from star.common import ROOT, load_frames, Windows, GAMES

STARA_RUN = {"coinrun": f"{ROOT}/runs/multi/stara_cr_s0", "zelda": f"{ROOT}/runs/multi/stara_zelda_v2e_s0"}
HFLIP = [6, 7, 8, 3, 4, 5, 0, 1, 2]   # STAR-A code mirror (horizontal axis q0 negated)


class AffNet(nn.Module):
    """4 conv layers -> 4x4 spatial pool (keeps where walls are relative to the centred player) -> 9 logits."""
    def __init__(self, ch=32):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, ch, 3, 2, 1), nn.GELU(), nn.Conv2d(ch, 2 * ch, 3, 2, 1), nn.GELU(),
                               nn.Conv2d(2 * ch, 4 * ch, 3, 2, 1), nn.GELU(), nn.Conv2d(4 * ch, 4 * ch, 3, 1, 1), nn.GELU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(0.2), nn.Linear(16 * 4 * ch, 9))
    def forward(self, x): return self.head(self.f(x))


class Affordance:
    def __init__(self, game, tau=None, group=False):
        d = f"{ROOT}/runs/{game}/afford_s0"; self.meta = json.load(open(f"{d}/meta.json"))
        self.net = AffNet().cuda().eval(); self.net.load_state_dict(torch.load(f"{d}/best.pt", map_location="cuda"))
        self.prior = torch.tensor(self.meta["prior"], device="cuda"); self.tau = tau if tau is not None else self.meta.get("tau", 0.2); self.group = group
        # group mode: "can I move this way at all?" - pure horizontal codes pool the codes with the same horizontal component, pure vertical the same vertical one
        G = torch.eye(9, device="cuda")
        for c in range(9):
            h, v = c // 3 - 1, c % 3 - 1
            if v == 0 and h != 0: G[c] = torch.tensor([float(k // 3 - 1 == h) for k in range(9)], device="cuda")
            elif h == 0 and v != 0: G[c] = torch.tensor([float(k % 3 - 1 == v) for k in range(9)], device="cuda")
        self.G = G
    @torch.no_grad()
    def scores(self, x):   # x [B,3,64,64] in [-1,1] -> [B,9] normalised affordance P(a|x)/P_prior(a)
        p = self.net(x).softmax(-1)
        return (p @ self.G.T) / (self.G @ self.prior) if self.group else p / self.prior
    @torch.no_grad()
    def filter(self, x, a):  # a: int or [B] long -> (gated action, score)
        a = torch.as_tensor(a, device=x.device).long().expand(x.shape[0]); s = self.scores(x).gather(1, a[:, None])[:, 0]
        return torch.where((a != 4) & (s < self.tau), torch.full_like(a, 4), a), s


def codes_for(game, split, W, X):
    """STAR-A code of every valid (x_t, x_{t+s}) pair of a split, cached."""
    cache = f"{ROOT}/data/affcodes_{game}_{split}.npz"
    if os.path.exists(cache): z = np.load(cache); return torch.from_numpy(z["idx"]).cuda(), torch.from_numpy(z["code"]).cuda()
    from star.stara import load_stara
    m = load_stara(STARA_RUN[game]); idx = W.starts(split); out = []
    with torch.no_grad():
        for k in range(0, len(idx), 1024):
            x = W.get(idx[k:k + 1024]); out.append(m.codes(x[:, 0], x[:, 1]))
    code = torch.cat(out); np.savez_compressed(cache, idx=idx.cpu().numpy(), code=code.cpu().numpy()); return idx, code


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["train", "calib"]); p.add_argument("--game", default="coinrun")
    p.add_argument("--iters", type=int, default=4000); p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--taus", default="0.15,0.2,0.3"); a = p.parse_args(); torch.manual_seed(0)
    D = f"{ROOT}/runs/{a.game}/afford_s0"; os.makedirs(D, exist_ok=True)
    X = load_frames(a.game); W = Windows(X, a.game, 2); frame = lambda i: X[i].permute(0, 3, 1, 2).float() / 127.5 - 1.0
    tri, trc = codes_for(a.game, "train", W, X); vai, vac = codes_for(a.game, "val", W, X)
    if a.cmd == "train":
        prior = torch.bincount(trc, minlength=9).float(); prior = (prior + 1) / (prior + 1).sum()
        net = AffNet().cuda(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05); HF = torch.tensor(HFLIP, device="cuda")
        def evaluate():
            net.eval(); nll = acc = 0.0
            with torch.no_grad():
                for k in range(0, len(vai), 2048):
                    lg = net(frame(vai[k:k + 2048])); y = vac[k:k + 2048]
                    nll += float(F.cross_entropy(lg, y, reduction="sum")); acc += float((lg.argmax(-1) == y).sum())
            net.train(); return nll / len(vai), acc / len(vai)
        best = 1e9; t0 = time.time(); prior_nll = float(-(prior[vac]).log().mean())
        for it in range(1, a.iters + 1):
            j = torch.randint(0, len(tri), (a.bs,), device="cuda"); x = frame(tri[j]); y = trc[j]
            fl = torch.rand(a.bs, device="cuda") < 0.5; x = torch.where(fl[:, None, None, None], x.flip(-1), x); y = torch.where(fl, HF[y], y)   # equivariant mirror
            loss = F.cross_entropy(net(x), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            if it % 500 == 0 or it == a.iters:
                nll, acc = evaluate(); print(dict(it=it, loss=round(float(loss), 4), val_nll=round(nll, 4), val_acc=round(acc, 4), prior_nll=round(prior_nll, 4), sec=round(time.time() - t0)), flush=True)
                if nll < best: best = nll; torch.save(net.state_dict(), f"{D}/best.pt")
        json.dump(dict(game=a.game, prior=prior.tolist(), val_nll=best, prior_nll=prior_nll, stara=STARA_RUN[a.game], params=sum(q.numel() for q in net.parameters()), tau=0.2), open(f"{D}/meta.json", "w"), indent=1)
        open(f"{D}/DONE", "w").write(str(best))
    else:
        aff = Affordance(a.game); S = []
        with torch.no_grad():
            for k in range(0, len(vai), 2048): S.append(aff.scores(frame(vai[k:k + 2048])))
        S = torch.cat(S); res = dict(game=a.game, taus={})
        moving = vac != 4
        GA = None
        ga = f"{ROOT}/data/{a.game}_actions.npy"
        if os.path.exists(ga): GA = torch.from_numpy(np.load(ga)[GAMES[a.game]["skip"]:]).cuda()[vai].long()
        for tau in [float(t) for t in a.taus.split(",")]:
            r = {}
            # (i) unlabelled false-block rate: the code that actually happened must not be blocked
            r["false_block_on_real_moves"] = float((S[moving].gather(1, vac[moving][:, None])[:, 0] < tau).float().mean())
            if GA is not None:   # (ii) hidden buttons (evaluation only): pressing into a wall vs moving freely
                for nm, btn, code, moved in (("right", 2, 1, (0, 1, 2)), ("left", 1, 7, (6, 7, 8))):
                    blocked = (GA == btn) & (vac == 4); free = (GA == btn) & torch.isin(vac, torch.tensor(moved, device="cuda"))
                    r[f"{nm}_wall_block_rate"] = float((S[blocked, code] < tau).float().mean()); r[f"{nm}_open_pass_rate"] = float((S[free, code] >= tau).float().mean())
                    r[f"{nm}_n_wall"], r[f"{nm}_n_open"] = int(blocked.sum()), int(free.sum())
                r["balanced"] = float(np.mean([r["right_wall_block_rate"], r["right_open_pass_rate"], r["left_wall_block_rate"], r["left_open_pass_rate"]]))
            else:
                r["balanced"] = 1 - r["false_block_on_real_moves"]
            res["taus"][str(tau)] = r; print(tau, r, flush=True)
        if GA is not None:
            # AUC of the right-move score for wall vs open (threshold-free)
            for nm, btn, code, moved in (("right", 2, 1, (0, 1, 2)), ("left", 1, 7, (6, 7, 8))):
                sb = S[(GA == btn) & (vac == 4), code].cpu().numpy(); so = S[(GA == btn) & torch.isin(vac, torch.tensor(moved, device="cuda")), code].cpu().numpy()
                res[f"{nm}_auc_open_vs_wall"] = float((so[:, None] > sb[None]).mean())
        best = max(res["taus"], key=lambda t: res["taus"][t]["balanced"]); res["tau"] = float(best)
        meta = json.load(open(f"{D}/meta.json")); meta["tau"] = float(best); meta["calib"] = res; json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
        json.dump(res, open(f"{D}/calib.json", "w"), indent=1); print("chosen tau", best, {k: v for k, v in res.items() if "auc" in k})
