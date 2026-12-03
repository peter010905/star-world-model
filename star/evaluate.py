"""Test-split evaluation: tokenizer, teacher-forced dynamics, and 16-step autoregressive rollouts.
python -m star.evaluate --game sonic --tok DIR --lam DIR --dyn DIR --name NAME [--configs ...]"""
import argparse, json, os, math, time, numpy as np, torch
from star.common import ROOT, load_frames, Windows, psnr, ssim, lpips, patch_change, seed_all
from star.models import Tokenizer, make_lam, GatedDynamics, maskgit, mv_canvas

p = argparse.ArgumentParser()
p.add_argument("--game", required=True); p.add_argument("--tok", required=True); p.add_argument("--lam", required=True)
p.add_argument("--dyn", required=True); p.add_argument("--name", required=True)
p.add_argument("--H", type=int, default=16); p.add_argument("--n", type=int, default=128); p.add_argument("--seed", type=int, default=0)
p.add_argument("--configs", default="pixel,latent,pixel+gate,latent+gate")
p.add_argument("--tau", type=float, default=0.5); p.add_argument("--steps", type=int, default=10); p.add_argument("--temp", type=float, default=0.5)
p.add_argument("--save_videos", type=int, default=6)
p.add_argument("--starts", default=None, help="comma list of LAST OBSERVED frame indices (overrides the test grid)")
p.add_argument("--probe_codes", default=None, help="hold each LAM code for H steps from every start; writes --probe_out npz and exits")
p.add_argument("--probe_out", default=None); p.add_argument("--probe_seqs", default=None, help="semicolon-separated per-step LAM code sequences (length >= H)")
a = p.parse_args(); seed_all(a.seed)
out = f"{ROOT}/eval/{a.game}/{a.name}"; os.makedirs(out, exist_ok=True)
X = load_frames(a.game); Hc = 2; T = Hc + a.H; W = Windows(X, a.game, T)
lo, hi = W.ranges["test"]; spacing = max(W.s * T, (hi - lo) // a.n)
starts = W.starts("test", n=a.n, spacing=spacing)
if a.starts: starts = torch.tensor([int(v) - (Hc - 1) * W.s for v in a.starts.split(",")], device="cuda")
tc = json.load(open(f"{a.tok}/config.json")); tok = Tokenizer(mode=tc["mode"]).cuda().eval(); tok.load_state_dict(torch.load(f"{a.tok}/best.pt"))
lam = make_lam().cuda().eval(); lam.load_state_dict(torch.load(f"{a.lam}/best.pt"))
dc = json.load(open(f"{a.dyn}/config.json")); dyn = GatedDynamics(conditioning_dim=lam.action_dim, gate=int(dc["gate"])).cuda().eval()
dyn.load_state_dict(torch.load(f"{a.dyn}/best.pt"))
i2l = tok.i2l; res = {"game": a.game, "name": a.name, "n_contexts": len(starts), "H": a.H, "spacing": spacing,
                      "tok": a.tok, "lam": a.lam, "dyn": a.dyn, "tok_mode": tc["mode"], "tok_rt": tc.get("rt", 0), "gate": dc["gate"]}
B = 32

@torch.no_grad()
def tok_metrics():
    P, S, L, RT, POS, USE = [], [], [], [], [], []
    for k in range(0, len(starts), B):
        x = W.get(starts[k:k+B], 4); ind = tok.tokenize(x); xh = tok.decode(i2l(ind))
        P.append(psnr(xh, x).flatten()); S.append(ssim(xh, x).flatten()); L.append(lpips(xh, x).flatten())
        RT.append((tok.tokenize(xh) == ind).float().mean((1, 2, 3)) if ind.dim() == 4 else (tok.tokenize(xh) == ind).float().mean((1, 2)))
        POS.append((tok.tokenize(x[:, 1:3])[:, 0] == tok.tokenize(x[:, 0:2])[:, 1]).float().mean(1)); USE.append(ind.flatten())
    u = torch.bincount(torch.cat(USE), minlength=4096).float(); pr = u / u.sum()
    return dict(rec_psnr=float(torch.cat(P).mean()), rec_ssim=float(torch.cat(S).mean()), rec_lpips=float(torch.cat(L).mean()),
                roundtrip=float(torch.cat(RT).mean()), position=float(torch.cat(POS).mean()),
                code_perplexity=float(torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum())), codes_used=int((u > 0).sum()))

@torch.no_grad()
def tf_metrics():
    nll = acc = n = 0.0; confs, cors = [], []
    for k in range(0, len(starts), B):
        x = W.get(starts[k:k+B], 3); ind = tok.tokenize(x); lat = i2l(ind); cond = lam.encode(x)
        inp = lat.clone(); inp[:, -1] = dyn.mask_token.to(inp.dtype)
        lg = dyn.heads(inp, cond)[0][:, -1].float(); lp = lg.log_softmax(-1); tg = ind[:, -1]
        nll += float(-lp.gather(-1, tg[..., None]).sum()); c = lp.max(-1).values.exp(); cor = lg.argmax(-1) == tg
        acc += float(cor.sum()); n += tg.numel(); confs.append(c.flatten()); cors.append(cor.flatten().float())
    confs, cors = torch.cat(confs), torch.cat(cors); ece = 0.0
    for l in [i / 10 for i in range(10)]:
        m = (confs > l) & (confs <= l + 0.1)
        if m.any(): ece += float(m.float().mean() * (confs[m].mean() - cors[m].mean()).abs())
    return dict(tf_nll=nll / n, tf_acc=acc / n, tf_conf=float(confs.mean()), tf_ece=ece)

@torch.no_grad()
def rollout(x, acts, rollout_mode, gate, gen):
    """x [b,T,3,64,64] GT (only first Hc frames are used as input); acts [b,H] action ids. returns frames [b,H,3,64,64], stats"""
    b = x.shape[0]; frames = [x[:, i] for i in range(Hc)]
    lat_hist = list(i2l(tok.tokenize(x[:, :Hc])).unbind(1))
    a0 = lam.encode(x[:, :Hc])                                       # action into frame 1 (inferred from GT context)
    alat = lambda i: lam.quantizer.get_latents_from_indices(i)
    prev_act = a0[:, -1]; nf_tot = 0; kept = []; moved = []
    for h in range(a.H):
        if rollout_mode == "pixel":
            ctx = i2l(tok.tokenize(torch.stack(frames[-Hc:], 1)))
        else:
            ctx = torch.stack(lat_hist[-Hc:], 1)
        cond = torch.stack([prev_act, alat(acts[:, h])], 1)          # [b,2,A] -> prepended zero inside FiLM for frame 0
        prev_idx = tok.quantizer.get_indices_from_latents(ctx[:, -1])
        known = None; canvas = None
        if gate:
            inp = torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(b, 1, *ctx.shape[2:])], 1)
            _, ch = dyn.heads(inp, cond); nf_tot += 1
            if dyn.gate == 3:                                            # motion-vector gate
                pr = ch[:, -1].float().softmax(-1)                       # [b,P,1+K]
                known = pr[..., 0] < a.tau; vec = pr[..., 1:].argmax(-1)
                canvas, known = mv_canvas(frames[-1], vec, known)
                prev_idx = tok.tokenize(canvas[:, None])[:, 0]           # tokens of the copied pixels (frame tokenizer)
                moved.append((known & (vec > 0)).float().mean())
            else:
                known = torch.sigmoid(ch[:, -1]) < a.tau                 # predicted static patches
                canvas = frames[-1]
            kept.append(known.float().mean())
        idx, nl, _, nf = maskgit(dyn, ctx, cond, i2l, steps=a.steps, temp=a.temp, known_idx=prev_idx, known_mask=known, gen=gen)
        nf_tot += nf
        if rollout_mode == "pixel":
            nfrm = tok.decode(torch.cat([ctx, nl[:, None]], 1))[:, -1]
        else:
            nfrm = tok.decode(torch.stack(lat_hist[-(Hc - 1):] + [nl], 1))[:, -1] if tok.mode == "causal" else tok.decode(nl[:, None])[:, 0]
        if gate:   # static-patch pixel passthrough: reuse the previous frame's pixels where the gate says "unchanged"
            km = known.reshape(b, 1, 16, 1, 16, 1).expand(b, 1, 16, 4, 16, 4).reshape(b, 1, 64, 64).float()
            nfrm = km * canvas + (1 - km) * nfrm
        frames.append(nfrm); lat_hist.append(nl); prev_act = alat(acts[:, h])
    st = dict(nf_per_frame=nf_tot / a.H, keep_frac=float(torch.stack(kept).mean()) if kept else 0.0, moved_frac=float(torch.stack(moved).mean()) if moved else 0.0)
    return torch.stack(frames[Hc:], 1), st

if a.probe_codes or a.probe_seqs:
    if a.probe_seqs and a.probe_seqs.startswith("@"): a.probe_seqs = open(a.probe_seqs[1:]).read().strip()
    if a.probe_seqs: seqs = torch.tensor([[int(c) for c in q.split(",")][:a.H] for q in a.probe_seqs.split(";")], device="cuda"); codes = seqs[:, 0]
    else: codes = torch.tensor([int(c) for c in a.probe_codes.split(",")], device="cuda"); seqs = codes[:, None].expand(-1, a.H)
    outp = {}
    for i in range(len(starts)):
        x = W.get(starts[i:i + 1]).expand(len(codes), -1, -1, -1, -1).contiguous()
        gen = torch.Generator(device="cuda").manual_seed(1729 + i)
        pr, _ = rollout(x, seqs, "pixel", False, gen)
        outp[f"probe_{i}"] = torch.cat([x[:, Hc - 1:Hc], pr], 1).half().cpu().numpy()
    np.savez_compressed(a.probe_out, codes=codes.cpu().numpy(), **outp); print("saved", a.probe_out); raise SystemExit(0)
res.update(tok_metrics()); res.update(tf_metrics()); print({k: v for k, v in res.items() if isinstance(v, float)}, flush=True)
# actions: oracle (LAM on GT pairs), donor (oracle sequence of another context: marginal-matched control), uniform
oracle_all, gt_all = [], []
with torch.no_grad():
    for k in range(0, len(starts), B):
        x = W.get(starts[k:k+B]); ids = lam.quantizer.get_indices_from_latents(lam.encode(x))     # [b,T-1]
        oracle_all.append(ids[:, Hc - 1:Hc - 1 + a.H])
oracle_all = torch.cat(oracle_all); donor_all = oracle_all.roll(len(oracle_all) // 2, 0)
g = torch.Generator(device="cuda").manual_seed(a.seed + 7); uniform_all = torch.randint(0, 16, oracle_all.shape, device="cuda", generator=g)
res["oracle_action_hist"] = torch.bincount(oracle_all.flatten(), minlength=16).tolist()

def metric_block(pred, gt):
    return dict(psnr=psnr(pred, gt), ssim=ssim(pred, gt), lpips=lpips(pred, gt))

per = {}; vids = {}
# reference rows: copy-last-frame and tokenizer ceiling
with torch.no_grad():
    rows = {"copy": [], "ceiling": []}
    for k in range(0, len(starts), B):
        x = W.get(starts[k:k+B]); gt = x[:, Hc:]
        rows["copy"].append(metric_block(x[:, Hc - 1:Hc].expand_as(gt), gt))
        if tok.mode == "frame":
            ceil = tok.decode(i2l(tok.tokenize(gt)))
        else:   # causal tokenizer: same 2-frame window it sees at inference time
            ceil = torch.stack([tok.decode(i2l(tok.tokenize(x[:, Hc + h - 1:Hc + h + 1])))[:, -1] for h in range(a.H)], 1)
        rows["ceiling"].append(metric_block(ceil, gt))
    for r, v in rows.items():
        per[r] = {m: torch.cat([d[m] for d in v]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
for cfg in a.configs.split(","):
    mode = "latent" if cfg.startswith("latent") else "pixel"; gate = "gate" in cfg
    if gate and not dc["gate"]: continue
    for act_name, acts_all in (("oracle", oracle_all), ("donor", donor_all), ("uniform", uniform_all)):
        gen = torch.Generator(device="cuda").manual_seed(a.seed)
        blocks, stats = [], []
        torch.cuda.synchronize(); t0 = time.time()
        for k in range(0, len(starts), B):
            x = W.get(starts[k:k+B]); pred, st = rollout(x, acts_all[k:k+B], mode, gate, gen)
            blocks.append(metric_block(pred, x[:, Hc:])); stats.append(st)
            if act_name == "oracle" and k == 0: vids[cfg] = pred[:a.save_videos].cpu().numpy()
        torch.cuda.synchronize(); el = time.time() - t0
        key = f"{cfg}|{act_name}"
        per[key] = {m: torch.cat([d[m] for d in blocks]).cpu().numpy() for m in ("psnr", "ssim", "lpips")}
        res[key + "|nf_per_frame"] = float(np.mean([s["nf_per_frame"] for s in stats]))
        res[key + "|keep_frac"] = float(np.mean([s["keep_frac"] for s in stats])); res[key + "|moved_frac"] = float(np.mean([s["moved_frac"] for s in stats]))
        res[key + "|batched_ms_per_frame_per_ctx"] = 1000 * el / (len(starts) * a.H)
        m = per[key]; print(key, "PSNR h1/h4/h8/h16", [round(float(m["psnr"][:, h].mean()), 2) for h in (0, 3, 7, 15)], "LPIPS h4", round(float(m["lpips"][:, 3].mean()), 3), flush=True)
# single-stream latency (B=1) for each config, 8 contexts
for cfg in a.configs.split(","):
    mode = "latent" if cfg.startswith("latent") else "pixel"; gate = "gate" in cfg
    if gate and not dc["gate"]: continue
    gen = torch.Generator(device="cuda").manual_seed(0); ts = []
    for k in range(min(8, len(starts))):
        x = W.get(starts[k:k+1]); torch.cuda.synchronize(); t0 = time.time(); rollout(x, oracle_all[k:k+1], mode, gate, gen); torch.cuda.synchronize(); ts.append(time.time() - t0)
    res[f"{cfg}|single_stream_fps"] = a.H / float(np.median(ts[1:] if len(ts) > 1 else ts))
np.savez_compressed(f"{out}/per_context.npz", **{f"{k}|{m}": v for k, d in per.items() for m, v in d.items()})
with torch.no_grad():
    gtv = W.get(starts[:a.save_videos]).cpu().numpy()
np.savez_compressed(f"{out}/videos.npz", gt=gtv, **vids)
json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
print("saved", out)
