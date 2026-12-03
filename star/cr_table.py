"""CoinRun main comparison (test levels 180-199, 128 contexts, t=1..16). python -m star.cr_table"""
import json, numpy as np
from star.common import ROOT
E = f"{ROOT}/eval/coinrun"
ROWS = [("Copy last frame", "causal_g0_s0", "copy"), ("Official TinyWorlds (retrained on CoinRun)", "causal_g0_s0", "pixel|oracle"),
        ("Official TinyWorlds, donor actions", "causal_g0_s0", "pixel|donor"),
        ("Ours residual (crAr 15k)", "diam_crAr_s0_15k", "diamond|oracle"), ("Ours direct (crAd 40k, 6-step)", "diam_crAd_s0_40k_st6", "diamond|oracle"),
        ("Ours direct, donor actions", "diam_crAd_s0_40k_st6", "diamond|donor"), ("Ours direct, random actions", "diam_crAd_s0_40k_st6", "diamond|uniform"),
        ("Upper bound: residual + true buttons (crGTr 10k)", "diam_crGTr_s0_10k", "diamond|oracle")]
pool = lambda p: float(np.mean(-10 * np.log10(np.mean(10 ** (-p / 10), 0))))
def boot(p, n=2000, seed=0):
    r = np.random.default_rng(seed); m = 10 ** (-p / 10); v = [np.mean(-10 * np.log10(m[r.integers(0, len(m), len(m))].mean(0))) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])
lines = ["| Model | pooled PSNR ↑ [95% CI] | LPIPS ↓ | SSIM ↑ | PSNR t+1 / t+4 / t+8 / t+16 |", "|---|---|---|---|---|"]; out = {}
for lab, d, k in ROWS:
    try: z = np.load(f"{E}/{d}/per_context.npz")
    except FileNotFoundError: continue
    p, l, s = z[f"{k}|psnr"][:, :16], z[f"{k}|lpips"][:, :16], z[f"{k}|ssim"][:, :16]; lo, hi = boot(p)
    ph = [-10 * np.log10(np.mean(10 ** (-p[:, h] / 10))) for h in (0, 3, 7, 15)]
    out[lab] = dict(psnr=pool(p), ci=[lo, hi], lpips=float(l.mean()), ssim=float(s.mean()), n=len(p))
    lines.append(f"| {lab} | {pool(p):.2f} [{lo:.2f}, {hi:.2f}] | {l.mean():.3f} | {s.mean():.3f} | " + " / ".join(f"{v:.1f}" for v in ph) + " |")
L = json.load(open(f"{ROOT}/runs/coinrun/lam_base_s0/flowprobe_coinrun.json")); A = json.load(open(f"{ROOT}/runs/multi/stara_cr_s0/flowprobe_coinrun.json"))
lines += ["", "Hidden ground-truth buttons (never used for training), test levels, code->button majority map fit on 1st half / scored on 2nd half:", "",
          "| Action representation | codes used | button NMI ↑ | 6-way button acc ↑ (majority 32.2%) | flow-direction NMI ↑ | moving-direction acc ↑ |", "|---|---|---|---|---|---|"]
for lab, r in (("Official TinyWorlds LAM", L), ("STAR-A (ours)", A)):
    cu, gn, ga, fn, fm = r["codes_used"], r["gt_nmi"], 100 * r["gt_probe_acc"], r["nmi"], 100 * r["probe_acc_moving"]
    lines.append(f"| {lab} | {cu} | {gn:.3f} | {ga:.1f}% | {fn:.3f} | {fm:.1f}% |")
open(f"{ROOT}/paper/auto/coinrun_main.md", "w").write("\n".join(lines) + "\n"); json.dump(out, open(f"{ROOT}/paper/auto/coinrun_main.json", "w"), indent=1); print("\n".join(lines))
