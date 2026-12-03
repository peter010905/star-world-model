"""Dataset-pooled PSNR tables (F6).  python -m star.pooled
Per-frame PSNR is unbounded on identical frames (copy of a paused screen -> 100 dB under the 1e-10 clamp), so the
mean of per-context PSNR is dominated by a few static contexts. Pooled PSNR = -10 log10(mean MSE over contexts),
computed per horizon, then averaged over horizons. CIs: paired bootstrap over contexts (seed-mean MSE)."""
import os, json, numpy as np
from star.common import ROOT
G = "sonic"; OUT = f"{ROOT}/paper/auto"; os.makedirs(OUT, exist_ok=True)
# (label, eval-dir pattern, key prefix)
ROWS = [("Copy last frame", "star_g3_s{}", "copy"),
        ("Tokenizer ceiling (STAR)", "star_g3_s{}", "ceiling"),
        ("Official recipe", "causal_g0_s{}", "pixel|oracle"),
        ("+ matched masking", "causal_g0m_s{}", "pixel|oracle"),
        ("+ latent rollout", "causal_g0m_s{}", "latent|oracle"),
        ("+ change gate", "causal_g1m_s{}", "latent+gate|oracle"),
        ("Frame tok. + latent", "frame_g0_s{}", "latent|oracle"),
        ("STAR (binary gate)", "star_g1_s{}", "latent+gate|oracle"),
        ("STAR + MV gate", "star_g3_s{}", "latent+gate|oracle"),
        ("STAR-R v1 (L1+LPIPS)", "ref_full_s{}", "refine|oracle"),
        ("STAR-R + EMA", "ref_ema_s{}", "refine|oracle"),
        ("STAR-R v2 (MV prop + GAN)", "ref_mvpgan_s{}", "refine|oracle"),
        ("STAR-R v2 w/o GAN", "ref_mvp_s{}", "refine|oracle"),
        ("  w/o STAR proposal", "ref_noprop_s{}", "refine|oracle"),
        ("  w/o flow warp", "ref_noflow_s{}", "refine|oracle"),
        ("  w/o action", "ref_noact_s{}", "refine|oracle"),
        ("  w/o multi-step (K=1)", "ref_K1_s{}", "refine|oracle"),
        ("  w/o LPIPS loss", "ref_lp0_s{}", "refine|oracle"),
        ("  LPIPS weight 0.3", "ref_lp03_s{}", "refine|oracle"),
        ("  hard (integer) warp", "ref_hard_s{}_hard", "refine|oracle"),
        ("  K=8 unroll", "ref_K8_s{}", "refine|oracle"),
        ("STAR-R+EMA, donor actions", "ref_ema_s{}", "refine|donor"),
        ("STAR-R+EMA, uniform actions", "ref_ema_s{}", "refine|uniform")]
COPY = 0

def mse_of(pat, key, metric="psnr"):
    """returns per-seed list of per-context [N,H] arrays (MSE for psnr, raw for lpips)."""
    out = []
    for s in range(3):
        f = f"{ROOT}/eval/{G}/{pat.format(s)}/per_context.npz"
        if not os.path.exists(f): continue
        z = np.load(f); k = f"{key}|{metric}"
        if k not in z.files: continue
        v = z[k][:, :16]; out.append(10 ** (-v / 10) if metric == "psnr" else v)
    return out

pool = lambda m: -10 * np.log10(m.mean(0))          # [N,H] mse -> [H] pooled psnr

res = {}; data = {}
for lab, pat, key in ROWS:
    M = mse_of(pat, key)
    if not M: continue
    per_seed = np.array([pool(m) for m in M])        # [S,H]
    L = mse_of(pat, key, "lpips")
    data[lab] = np.mean(M, 0)                         # seed-mean per-context mse [N,H]
    res[lab] = dict(n=len(M), h1=per_seed[:, 0], h4=per_seed[:, 3], h16=per_seed[:, 15], avg=per_seed.mean(1),
                    lpips=np.array([l.mean() for l in L]) if L else None)

def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed); N = len(a); d = []
    for _ in range(n):
        i = rng.integers(0, N, N); d.append((pool(b[i]) - pool(a[i])).mean())
    return float(np.mean(pool(b) - pool(a))), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

f = lambda v: "--" if v is None else (f"{v.mean():.2f}" + (f"±{v.std():.2f}" if len(v) > 1 else ""))
md = ["| Method | seeds | pooled PSNR h1 | h4 | h16 | avg | Δ vs copy (95% CI) | LPIPS avg |", "|---|---|---|---|---|---|---|---|"]
tex = ["\\begin{tabular}{lccccccc}\\toprule", "Method & $h{=}1$ & $h{=}4$ & $h{=}16$ & avg & $\\Delta$ vs.\\ copy [95\\% CI] & LPIPS$\\downarrow$\\\\\\midrule"]
copy_lab = ROWS[COPY][0]
for lab, *_ in ROWS:
    if lab not in res: continue
    r = res[lab]
    if lab != copy_lab and copy_lab in data:
        d, lo, hi = boot(data[copy_lab], data[lab]); ci = f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"; r["delta"] = (d, lo, hi)
    else: ci = "--"
    lp = "--" if r["lpips"] is None else f"{r['lpips'].mean():.3f}"
    md.append(f"| {lab} | {r['n']} | {f(r['h1'])} | {f(r['h4'])} | {f(r['h16'])} | {f(r['avg'])} | {ci} | {lp} |")
    tex.append(" & ".join([lab.replace("  ", "\\quad "), f(r['h1']), f(r['h4']), f(r['h16']), f(r['avg']), ci, lp]).replace("±", "$\\pm$") + "\\\\")
tex.append("\\bottomrule\\end{tabular}")
open(f"{OUT}/table_pooled.md", "w").write("\n".join(md)); open(f"{OUT}/table_pooled.tex", "w").write("\n".join(tex))
# outlier statistics for the F6 paragraph
c = mse_of("star_g3_s{}", "copy")[0]; p = -10 * np.log10(c)
stats = dict(n_ctx=int(len(p)), n_identical_h1=int((p[:, 0] >= 60).sum()), frac_frames_ge60=float((p >= 60).mean()),
             copy_h1_mean=float(p[:, 0].mean()), copy_h1_median=float(np.median(p[:, 0])))
json.dump({k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in res.items()} | {"_f6": stats},
          open(f"{OUT}/pooled.json", "w"), indent=1)
print("\n".join(md)); print(stats)
