"""python -m star.train --stage tok|lam|dyn --game sonic --variant ... --seed 0"""
import argparse, json, os, math, time, torch, torch.nn.functional as F
from star.common import ROOT, load_frames, Windows, psnr, patch_change, JsonLog, seed_all
from star.models import Tokenizer, make_lam, GatedDynamics, lam_entropy_loss

p = argparse.ArgumentParser()
p.add_argument("--stage", required=True); p.add_argument("--game", required=True)
p.add_argument("--variant", default="base"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=20000); p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=None); p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--tok", default=None, help="tokenizer run dir (dyn stage)"); p.add_argument("--lam", default=None)
p.add_argument("--rt", type=float, default=0.0, help="round-trip weight (tok)"); p.add_argument("--mode", default="causal")
p.add_argument("--act", default="lam", choices=["lam", "stara"]); p.add_argument("--stara", default=None); p.add_argument("--p_drop", type=float, default=0.0); p.add_argument("--rebalance", type=float, default=0.0)
p.add_argument("--gate", type=int, default=0); p.add_argument("--mv_labels", default=None); p.add_argument("--gate_w", type=float, default=1.0)
p.add_argument("--ent", type=float, default=0.0); p.add_argument("--accum", type=int, default=1); p.add_argument("--amp", type=int, default=1); p.add_argument("--out", default=None)
p.add_argument("--mask", default="official", choices=["official","matched"])
a = p.parse_args()
seed_all(a.seed)
out = a.out or f"{ROOT}/runs/{a.game}/{a.stage}_{a.variant}_s{a.seed}"
os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f"{out}/config.json", "w"), indent=1)
if os.path.exists(f"{out}/DONE"): print("already done", out); raise SystemExit
log = JsonLog(f"{out}/log.jsonl")
X = load_frames(a.game); W = Windows(X, a.game, 4)
gen = torch.Generator(device="cuda").manual_seed(a.seed)
val_starts = W.starts("val", spacing=max(1, (W.ranges["val"][1] - W.ranges["val"][0]) // 512))[:512]
scaler = torch.cuda.amp.GradScaler(enabled=bool(a.amp))
amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=bool(a.amp))

def load_tok(d):
    c = json.load(open(f"{d}/config.json")); t = Tokenizer(mode=c["mode"]).cuda().eval()
    t.load_state_dict(torch.load(f"{d}/best.pt", map_location="cuda")); [q.requires_grad_(False) for q in t.parameters()]; return t
def load_lam(d):
    m = make_lam().cuda().eval(); m.load_state_dict(torch.load(f"{d}/best.pt", map_location="cuda")); [q.requires_grad_(False) for q in m.parameters()]; return m

if a.stage == "tok":
    model = Tokenizer(mode=a.mode).cuda(); lr = a.lr or 4e-4
    def step(x):
        o, _ = model.losses(x, a.rt); return o
    @torch.no_grad()
    def evaluate():
        model.eval(); ps, rl, rt, pos = [], [], [], []
        for k in range(0, len(val_starts), 64):
            x = W.get(val_starts[k:k+64]); o, xh = model.losses(x, 1.0)
            ps.append(psnr(xh, x).mean()); rl.append(o["recon"]); rt.append(o["rt"])
            i1 = model.tokenize(x); i2 = model.tokenize(model.decode(model.i2l(i1)))
            pos.append((model.tokenize(x[:, 1:3])[:, 0] == model.tokenize(x[:, 0:2])[:, 1]).float().mean())
            rl[-1] = o["recon"]; rt[-1] = (i1 == i2).float().mean()
        model.train()
        return dict(val_recon=float(torch.stack(rl).mean()), val_psnr=float(torch.stack(ps).mean()),
                    roundtrip_consistency=float(torch.stack(rt).mean()), position_consistency=float(torch.stack(pos).mean())), float(torch.stack(rl).mean())
    def batch(): return (W.get(W.sample("train", a.bs // a.accum, gen)),)
elif a.stage == "lam":
    model = make_lam().cuda(); lr = a.lr or 3e-4
    def step(x):
        if a.ent > 0:
            loss, d = lam_entropy_loss(model, x, a.ent); return {"loss": loss, **d}
        loss, _ = model(x); return {"loss": loss}
    @torch.no_grad()
    def evaluate():
        model.eval(); ls, ids = [], []
        for k in range(0, len(val_starts), 64):
            x = W.get(val_starts[k:k+64]); l, _ = model(x); ls.append(l)
            ids.append(model.quantizer.get_indices_from_latents(model.encode(x)).flatten())
        model.train(); ids = torch.cat(ids); h = torch.bincount(ids, minlength=16).float(); pr = h / h.sum()
        ent = float(-(pr[pr > 0] * pr[pr > 0].log()).sum())
        return dict(val_loss=float(torch.stack(ls).mean()), action_perplexity=math.exp(ent), used_actions=int((h > 0).sum())), float(torch.stack(ls).mean())
    def batch(): return (W.get(W.sample("train", a.bs // a.accum, gen)),)
elif a.stage == "dyn":
    tok = load_tok(a.tok); lam = load_lam(a.lam)
    if a.act == "stara":   # STAR-A codes -> (q0, q1, valid) conditioning; valid=0 is the CFG null action
        from star.stara import load_stara
        SA = load_stara(a.stara); [q.requires_grad_(False) for q in SA.parameters()]
        def act_cond(x):
            B, T = x.shape[:2]; c = SA.codes(x[:, :-1].reshape(-1, 3, 64, 64), x[:, 1:].reshape(-1, 3, 64, 64)).reshape(B, T - 1)
            v = torch.stack([(c // 3 - 1).float(), (c % 3 - 1).float(), torch.ones_like(c, dtype=torch.float)], -1)
            if model.training and a.p_drop > 0: v = v * (torch.rand(B, 1, 1, device=x.device) >= a.p_drop).float()
            return v
        cdim = 3
    else:
        act_cond = lambda x: lam.encode(x); cdim = lam.action_dim
    model = GatedDynamics(conditioning_dim=cdim, gate=a.gate).cuda(); lr = a.lr or 5e-4
    model.mask_mode = a.mask
    if a.gate in (3, 4):
        import numpy as np
        MV = torch.from_numpy(np.load(a.mv_labels).astype(np.int64)).cuda()      # [N-stride, P]
    def prep(x, st=None):
        with torch.no_grad():
            ind = tok.tokenize(x); lat = tok.i2l(ind); cond = act_cond(x)
            if a.gate == 1: ch = patch_change(x[:, :-1], x[:, 1:])
            elif a.gate in (3, 4): ch = MV[st[:, None] + W.s * torch.arange(x.shape[1] - 1, device=st.device)[None]]   # [B,T-1,P]
            else: ch = None
        return lat, ind, cond, ch
    def step(x, st=None):
        lat, ind, cond, ch = prep(x, st); return model.train_step(lat, ind, cond, ch, a.gate_w)
    TW = None
    if a.rebalance > 0:   # cap the share of static windows (optical-flow motion of the window's transitions)
        import numpy as np
        D = torch.from_numpy(np.load(f"{ROOT}/data/flowgt_{a.game}.npz")["d"].astype(np.float32)).cuda()
        tlo, thi = W.ranges["train"]; TST = torch.arange(tlo, thi, device="cuda")
        mot = torch.stack([D[(TST + W.s * j).clamp(max=len(D) - 1)].norm(dim=1) for j in range(W.T - 1)], 1).mean(1); stat = mot < 0.5
        TW = torch.ones(len(TST), device="cuda"); ns, nm = int(stat.sum()), int((~stat).sum())
        if ns / len(TST) > a.rebalance: TW[stat] = a.rebalance / (1 - a.rebalance) * nm / ns
        print(f"rebalance: static window share {ns / len(TST):.2f} -> {a.rebalance}", flush=True)
    def batch_dyn():
        st = TST[torch.multinomial(TW, a.bs // a.accum, replacement=True, generator=gen)] if TW is not None else W.sample("train", a.bs // a.accum, gen)
        return (W.get(st), st)
    @torch.no_grad()
    def evaluate():
        """teacher-forced next-frame NLL/acc/ECE with the official inference regime (2 visible ctx frames, target fully masked)."""
        model.eval(); nll = acc = n = 0.0; confs, cors, gl, gy = [], [], [], []
        for k in range(0, len(val_starts), 64):
            vs = val_starts[k:k+64]; x = W.get(vs)[:, :3]; lat, ind, cond, ch = prep(x, vs)
            inp = lat.clone(); inp[:, -1] = model.mask_token.to(inp.dtype)
            lg, chl = model.heads(inp, cond); lg = lg[:, -1].float(); lp = lg.log_softmax(-1); tg = ind[:, -1]
            nll += float(-lp.gather(-1, tg[..., None]).sum()); c = lp.max(-1).values.exp(); cor = lg.argmax(-1) == tg
            acc += float(cor.sum()); n += tg.numel(); confs.append(c.flatten()); cors.append(cor.flatten().float())
            if a.gate == 1: gl.append(torch.sigmoid(chl[:, -1]).flatten()); gy.append(ch[:, -1].flatten())
            if a.gate == 3: gl.append(chl[:, -1].argmax(-1).flatten()); gy.append(ch[:, -1].flatten())
            if a.gate == 4: gl.append(chl[:, -1, :, :3].argmax(-1).flatten()); gy.append(torch.where(ch[:, -1] == 0, 0, torch.where(ch[:, -1] == 1, 1, 2)).flatten())
        confs, cors = torch.cat(confs), torch.cat(cors); ece = 0.0
        for lo in [i / 10 for i in range(10)]:
            m = (confs > lo) & (confs <= lo + 0.1)
            if m.any(): ece += float(m.float().mean() * (confs[m].mean() - cors[m].mean()).abs())
        r = dict(val_nll=nll / n, val_acc=acc / n, val_conf=float(confs.mean()), val_ece=ece)
        if a.gate == 3:
            gl, gy = torch.cat(gl), torch.cat(gy); copy_t, copy_p = gy > 0, gl > 0
            r.update(mv_acc=float((gl == gy).float().mean()), mv_copy_rate_true=float(copy_t.float().mean()), mv_copy_rate_pred=float(copy_p.float().mean()),
                     mv_vector_acc_when_both_copy=float((gl == gy)[copy_t & copy_p].float().mean()) if (copy_t & copy_p).any() else None,
                     mv_moved_true=float((gy > 1).float().mean()), mv_moved_pred=float((gl > 1).float().mean()))
        elif a.gate == 4:
            gl, gy = torch.cat(gl), torch.cat(gy)
            r.update(mode_acc=float((gl == gy).float().mean()), moved_true=float((gy == 2).float().mean()), moved_pred=float((gl == 2).float().mean()),
                     moved_recall=float((gl == 2)[gy == 2].float().mean()) if (gy == 2).any() else None, static_true=float((gy == 1).float().mean()), static_pred=float((gl == 1).float().mean()))
        elif a.gate:
            gl, gy = torch.cat(gl), torch.cat(gy); pred = gl > 0.5
            r.update(gate_acc=float((pred == (gy > 0.5)).float().mean()), gate_pos_rate=float(gy.mean()),
                     gate_recall_changed=float(pred[gy > 0.5].float().mean()) if (gy > 0.5).any() else None,
                     gate_static_kept=float((~pred)[gy < 0.5].float().mean()) if (gy < 0.5).any() else None)
        model.train(); return r, r["val_nll"]
    def batch(): return (W.get(W.sample("train", a.bs // a.accum, gen)),)

opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
warm = min(1000, a.steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
best = float("inf"); t0 = time.time(); model.train()
r, crit = evaluate(); log(step=0, **r)
for s in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        with amp():
            o = step(*(batch_dyn() if a.stage == "dyn" else batch()))
        scaler.scale(o["loss"] / a.accum).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    if not torch.isfinite(o["loss"]): log(step=s, error="nonfinite loss"); break
    if s % a.eval_every == 0 or s == a.steps:
        r, crit = evaluate()
        log(step=s, sec=round(time.time() - t0), lr=sched.get_last_lr()[0], grad_norm=float(gn), **{k: float(v) for k, v in o.items()}, **r)
        torch.save(model.state_dict(), f"{out}/last.pt")
        if crit < best: best = crit; torch.save(model.state_dict(), f"{out}/best.pt"); log(step=s, new_best=best)
open(f"{out}/DONE", "w").write(str(best))
