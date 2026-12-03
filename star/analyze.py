"""Aggregate every Sonic evaluation into paper tables (LaTeX + Markdown) and figures.  python -m star.analyze
Eval dirs are eval/sonic/<variant>_s<seed>[_<suffix>]; every method row names (variant, rollout config)."""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from star.common import ROOT
G = "sonic"; OUT = f"{ROOT}/paper/auto"; os.makedirs(OUT, exist_ok=True)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
# cumulative method ladder: (label, dyn variant, rollout config)
METHODS = [("Official recipe", "causal_g0", "pixel"),
           ("+ matched masking", "causal_g0m", "pixel"),
           ("+ latent rollout", "causal_g0m", "latent"),
           ("+ change gate", "causal_g1m", "latent+gate"),
           ("Frame tok. + latent", "frame_g0", "latent"),
           ("Frame+RT tok. + latent", "star_g0", "latent"),
           ("STAR (binary gate)", "star_g1", "latent+gate"),
           ("STAR + MV gate", "star_g3", "latent+gate")]
REF = [("Copy last frame", "causal_g0", "copy"), ("Tokenizer ceiling (causal)", "causal_g0", "ceiling"), ("Tokenizer ceiling (STAR)", "star_g1", "ceiling")]
BASE, FULL = METHODS[0], METHODS[-1]
HS = [1, 4, 8, 16]

def load(variant, seed, suffix=""):
    d = f"{ROOT}/eval/{G}/{variant}_s{seed}{suffix}"
    if not os.path.exists(f"{d}/summary.json"): return None
    return json.load(open(f"{d}/summary.json")), dict(np.load(f"{d}/per_context.npz"))

def cell(variant, cfg, metric, h, act="oracle", seeds=(0, 1, 2), suffix=""):
    """mean over contexts per seed -> (mean, std over seeds, per-seed list, per-context mean over seeds)"""
    vals, pcs = [], []
    for s in seeds:
        r = load(variant, s, suffix)
        if r is None: continue
        key = f"{cfg}|{metric}" if cfg in ("copy", "ceiling") else f"{cfg}|{act}|{metric}"
        if key not in r[1] or r[1][key].shape[1] < h: continue
        v = r[1][key][:, h - 1]; vals.append(float(v.mean())); pcs.append(v)
    if not vals: return None
    return float(np.mean(vals)), float(np.std(vals)), vals, np.mean(pcs, 0)

def mean_over_h(variant, cfg, metric, act="oracle", seeds=(0, 1, 2), suffix="", H=16):
    cs = [cell(variant, cfg, metric, h, act, seeds, suffix) for h in range(1, H + 1)]
    if any(c is None for c in cs): return None
    per_seed = np.mean([c[2] for c in cs], 0) if len({len(c[2]) for c in cs}) == 1 else [np.mean([c[0] for c in cs])]
    return float(np.mean(per_seed)), float(np.std(per_seed)), list(per_seed), np.mean([c[3] for c in cs], 0)

def boot_ci(diff, n=4000, seed=0):
    rng = np.random.default_rng(seed); m = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def fmt(c, digits=2, best=False):
    if c is None: return "--"
    s = f"{c[0]:.{digits}f}" + (f"$\\pm${c[1]:.{digits}f}" if len(c[2]) > 1 else "")
    return f"\\textbf{{{s}}}" if best else s

def nseeds(variant, suffix=""): return sum(load(variant, s, suffix) is not None for s in (0, 1, 2))

summary = {}
# ---------- Table: main ladder (PSNR/SSIM/LPIPS at h=1,4,16 and mean over 16) ----------
cols = [("psnr", 1), ("psnr", 4), ("psnr", 16), ("psnr", "avg"), ("ssim", "avg"), ("lpips", 4), ("lpips", 16), ("lpips", "avg")]
higher = {"psnr": True, "ssim": True, "lpips": False}
def get(v, cfg, m, h): return mean_over_h(v, cfg, m) if h == "avg" else cell(v, cfg, m, h)
rows = REF + METHODS
C = {(r[0], m, h): get(r[1], r[2], m, h) for r in rows for m, h in cols}
tex = ["\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule",
       " & \\multicolumn{4}{c}{PSNR$\\uparrow$} & SSIM$\\uparrow$ & \\multicolumn{3}{c}{LPIPS$\\downarrow$}\\\\",
       "Method & $h{=}1$ & $h{=}4$ & $h{=}16$ & avg & avg & $h{=}4$ & $h{=}16$ & avg\\\\\\midrule"]
md = ["| Method | seeds | " + " | ".join(f"{m} h{h}" for m, h in cols) + " |", "|---|---" + "|---" * len(cols) + "|"]
for i, (lab, v, cfg) in enumerate(rows):
    line, mline = [lab], [lab, str(nseeds(v))]
    for m, h in cols:
        c = C[(lab, m, h)]; cand = [C[(x[0], m, h)] for x in METHODS if C[(x[0], m, h)] is not None]
        best = c is not None and i >= len(REF) and cand and c[0] == (max if higher[m] else min)(x[0] for x in cand)
        d = 3 if m != "psnr" else 2
        line.append(fmt(c, d, best)); mline.append("--" if c is None else f"{c[0]:.{d}f}±{c[1]:.{d}f}")
        summary[f"{m}|{lab}|h{h}"] = None if c is None else c[:3]
    tex.append(" & ".join(line) + "\\\\" + ("\\midrule" if i == len(REF) - 1 else "")); md.append("| " + " | ".join(mline) + " |")
tex.append("\\bottomrule\\end{tabular}")
open(f"{OUT}/table_main.tex", "w").write("\n".join(tex)); open(f"{OUT}/table_main.md", "w").write("\n".join(md))

# ---------- paired improvement vs Official recipe and vs copy ----------
imp, impj = ["| comparison | metric | h | A | B | Δ (B−A) | 95% CI | contexts improved |", "|---|---|---|---|---|---|---|---|"], {}
PAIRS = [("Official→" + lab, BASE, (lab, v, cfg)) for lab, v, cfg in METHODS[1:]] + [("Copy→" + FULL[0], REF[0], FULL), ("Copy→STAR (binary gate)", REF[0], METHODS[-2])]
for name, A, B in PAIRS:
    for metric in ("psnr", "lpips"):
        for h in HS + ["avg"]:
            a, b = get(A[1], A[2], metric, h), get(B[1], B[2], metric, h)
            if a is None or b is None or len(a[3]) != len(b[3]): continue
            d = b[3] - a[3]; lo, hi = boot_ci(d); win = float(((d > 0) if metric == "psnr" else (d < 0)).mean())
            imp.append(f"| {name} | {metric} | {h} | {a[0]:.3f} | {b[0]:.3f} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {100*win:.0f}% |")
            impj[f"{name}|{metric}|{h}"] = dict(a=a[0], b=b[0], delta=float(d.mean()), ci=[lo, hi], win=win)
open(f"{OUT}/improvement.md", "w").write("\n".join(imp)); json.dump(impj, open(f"{OUT}/improvement.json", "w"), indent=1)

# ---------- tokenizer + teacher-forced dynamics tables ----------
tt = ["| tokenizer (dyn run) | rec PSNR | rec LPIPS | round-trip | position | code ppl |", "|---|---|---|---|---|---|"]
ttex = ["\\begin{tabular}{lccccc}\\toprule Tokenizer & PSNR$\\uparrow$ & LPIPS$\\downarrow$ & Round-trip$\\uparrow$ & Position$\\uparrow$ & Perplexity\\\\\\midrule"]
for lab, v in (("Causal (official arch.)", "causal_g0"), ("Frame-wise", "frame_g0"), ("Frame-wise + RT ($\\lambda$=0.03)", "rt003_g1"),
               ("Frame-wise + RT ($\\lambda$=0.1, STAR)", "star_g1"), ("Frame-wise + RT ($\\lambda$=0.3)", "rt03_g1")):
    r = next((load(v, s)[0] for s in (0, 1, 2) if load(v, s) is not None), None)
    if r is None: continue
    tt.append(f"| {lab} | {r['rec_psnr']:.2f} | {r['rec_lpips']:.3f} | {r['roundtrip']:.3f} | {r['position']:.3f} | {r['code_perplexity']:.0f} |")
    ttex.append(f"{lab} & {r['rec_psnr']:.2f} & {r['rec_lpips']:.3f} & {r['roundtrip']:.3f} & {r['position']:.3f} & {r['code_perplexity']:.0f}\\\\")
ttex.append("\\bottomrule\\end{tabular}")
open(f"{OUT}/table_tokenizer.md", "w").write("\n".join(tt)); open(f"{OUT}/table_tokenizer.tex", "w").write("\n".join(ttex))
dt = ["| dyn variant | masking | seeds | NLL | acc | ECE |", "|---|---|---|---|---|---|"]
for v in ("causal_g0", "causal_g0m", "causal_g1m", "frame_g0", "star_g0", "star_g1", "star_g3", "causal_g0_lambase", "star_g1_lambase"):
    rs = [load(v, s) for s in (0, 1, 2)]; rs = [r[0] for r in rs if r is not None]
    if rs: dt.append(f"| {v} | {'official' if v in ('causal_g0', 'causal_g1') else 'matched'} | {len(rs)} | {np.mean([r['tf_nll'] for r in rs]):.3f}±{np.std([r['tf_nll'] for r in rs]):.3f} | {np.mean([r['tf_acc'] for r in rs]):.3f} | {np.mean([r['tf_ece'] for r in rs]):.3f} |")
open(f"{OUT}/table_dynamics.md", "w").write("\n".join(dt))

# ---------- ablations: LAM, RT strength, tokenizer seed ----------
ab = ["| ablation | setting | rollout | PSNR avg | LPIPS avg | ΔPSNR oracle−donor h4 |", "|---|---|---|---|---|---|"]
ABL = [("LAM", "base LAM (official)", "causal_g0_lambase", "latent"), ("LAM", "entropy LAM", "causal_g0m", "latent"),
       ("LAM", "base LAM + STAR", "star_g1_lambase", "latent+gate"), ("LAM", "entropy LAM + STAR", "star_g1", "latent+gate"),
       ("RT λ", "0.03", "rt003_g1", "latent+gate"), ("RT λ", "0.1", "star_g1", "latent+gate"), ("RT λ", "0.3", "rt03_g1", "latent+gate"),
       ("tok seed", "causal tok s1", "causal_g0_tok1", "latent"), ("tok seed", "causal tok s2", "causal_g0_tok2", "latent"),
       ("tok seed", "STAR tok s1", "star_g1_tok1", "latent+gate"), ("tok seed", "STAR tok s2", "star_g1_tok2", "latent+gate")]
ablj = {}
for grp, lab, v, cfg in ABL:
    p, l = mean_over_h(v, cfg, "psnr"), mean_over_h(v, cfg, "lpips"); o, dn = cell(v, cfg, "psnr", 4), cell(v, cfg, "psnr", 4, "donor")
    if p is None: continue
    ctl = o[0] - dn[0] if o and dn else float("nan")
    ab.append(f"| {grp} | {lab} | {cfg} | {p[0]:.2f}±{p[1]:.2f} | {l[0]:.3f} | {ctl:+.3f} |"); ablj[f"{grp}|{lab}"] = dict(psnr=p[0], psnr_std=p[1], lpips=l[0], ctrl=ctl)
open(f"{OUT}/table_ablation.md", "w").write("\n".join(ab)); json.dump(ablj, open(f"{OUT}/ablation.json", "w"), indent=1)

# ---------- controllability ----------
ct, ctrl = ["| method | ΔPSNR h4 (oracle−donor) | ΔPSNR h16 | ΔPSNR h4 (oracle−uniform) | ΔLPIPS h4 (donor−oracle) |", "|---|---|---|---|---|"], {}
for lab, v, cfg in METHODS:
    o4, d4, u4 = (cell(v, cfg, "psnr", 4, a) for a in ("oracle", "donor", "uniform"))
    o16, d16 = cell(v, cfg, "psnr", 16), cell(v, cfg, "psnr", 16, "donor"); lo4, ld4 = cell(v, cfg, "lpips", 4), cell(v, cfg, "lpips", 4, "donor")
    if None in (o4, d4, u4, o16, d16, lo4, ld4): continue
    dd = o4[3] - d4[3]; ci = boot_ci(dd); ctrl[lab] = (o4[0] - d4[0], ci)
    ct.append(f"| {lab} | {o4[0]-d4[0]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | {o16[0]-d16[0]:+.3f} | {o4[0]-u4[0]:+.3f} | {ld4[0]-lo4[0]:+.4f} |")
open(f"{OUT}/table_control.md", "w").write("\n".join(ct))

# ---------- speed ----------
sp = ["| method | forwards/frame | single-stream FPS | batched ms/frame/ctx | patches reused | moved (MV) |", "|---|---|---|---|---|---|"]
for lab, v, cfg in METHODS:
    r = load(v, 0)
    if r is None or f"{cfg}|oracle|nf_per_frame" not in r[0]: continue
    s = r[0]; sp.append(f"| {lab} | {s[f'{cfg}|oracle|nf_per_frame']:.2f} | {s.get(f'{cfg}|single_stream_fps', float('nan')):.2f} | {s[f'{cfg}|oracle|batched_ms_per_frame_per_ctx']:.2f} | {100*s[f'{cfg}|oracle|keep_frac']:.0f}% | {100*s.get(f'{cfg}|oracle|moved_frac', 0):.0f}% |")
open(f"{OUT}/table_speed.md", "w").write("\n".join(sp))

# ---------- sweeps: gate threshold tau, MaskGIT steps (Pareto: quality vs forwards) ----------
sw = ["| sweep | variant | value | PSNR avg | LPIPS avg | forwards/frame | reused |", "|---|---|---|---|---|---|---|"]; pareto = {}
for v, cfg in (("star_g1", "latent+gate"), ("star_g3", "latent+gate"), ("causal_g0m", "latent"), ("causal_g0", "pixel")):
    for suf, val, kind in [("", "default", "base")] + [(f"_tau{t}", t, "tau") for t in ("0.3", "0.7", "0.9")] + [(f"_steps{k}", k, "steps") for k in ("2", "4", "6")] + [(f"_temp{t}", t, "temp") for t in ("0.0", "1.0")]:
        rs = [load(v, s, suf) for s in (0, 1, 2)]; rs = [r for r in rs if r is not None]
        if not rs: continue
        c = rs[0][1].keys(); cf = cfg if f"{cfg}|oracle|psnr" in c else next(k.split("|")[0] for k in c if k.endswith("|oracle|psnr"))
        ps = np.mean([r[1][f"{cf}|oracle|psnr"].mean() for r in rs]); lp = np.mean([r[1][f"{cf}|oracle|lpips"].mean() for r in rs])
        nf = np.mean([r[0][f"{cf}|oracle|nf_per_frame"] for r in rs]); kf = np.mean([r[0][f"{cf}|oracle|keep_frac"] for r in rs])
        sw.append(f"| {kind} | {v} | {val} | {ps:.2f} | {lp:.3f} | {nf:.2f} | {100*kf:.0f}% |"); (kind != "temp") and pareto.setdefault(v, []).append((nf, ps, f"{kind}={val}"))
open(f"{OUT}/table_sweeps.md", "w").write("\n".join(sw))
if pareto:
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for k, (v, pts) in enumerate(pareto.items()):
        pts = sorted(pts); ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MK[k], color=PAL[k], label={"star_g1": "STAR", "star_g3": "STAR + MV", "causal_g0m": "matched masking", "causal_g0": "Official recipe"}.get(v, v), lw=1.6)
        for p in pts: ax.annotate(p[2], (p[0], p[1]), textcoords="offset points", xytext=(4, 4), fontsize=6.5, color="#666666")
    ax.set_xlabel("dynamics forwards per frame"); ax.set_ylabel("PSNR avg over 16 steps (dB)"); ax.legend(fontsize=8)
    fig.savefig(f"{OUT}/fig_pareto.pdf"); fig.savefig(f"{OUT}/fig_pareto.png"); plt.close(fig)

# ---------- figure: horizon curves (PSNR | LPIPS), H=16 and H=64 ----------
show = [REF[0]] + [METHODS[i] for i in (0, 1, 3, 6, 7)]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.0))
for ax, (metric, ylab) in zip(axs, (("psnr", "PSNR (dB) ↑"), ("lpips", "LPIPS ↓"))):
    for k, (lab, v, cfg) in enumerate(show):
        ys = [cell(v, cfg, metric, h) for h in range(1, 17)]
        if any(y is None for y in ys): continue
        m = np.array([y[0] for y in ys]); s = np.array([y[1] for y in ys]); x = np.arange(1, 17); cp = lab.startswith("Copy")
        ax.plot(x, m, "--" if cp else "-", color="#999999" if cp else PAL[k], marker=MK[k], markersize=3.5, markevery=3, label=lab, lw=1.6 if cp else 2)
        if s.max() > 0: ax.fill_between(x, m - s, m + s, color=PAL[k], alpha=0.12, lw=0)
    ax.set_xlabel("rollout step h"); ax.set_ylabel(ylab)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), fontsize=8)
fig.savefig(f"{OUT}/fig_horizon.pdf"); fig.savefig(f"{OUT}/fig_horizon.png"); plt.close(fig)
long = [(lab, v, cfg) for lab, v, cfg in ((REF[0][0], "star_g1", "copy"), ("Official recipe", "causal_g0", "pixel"), ("STAR (binary gate)", "star_g1", "latent+gate"), ("STAR + MV gate", "star_g3", "latent+gate"))]
fig, ax = plt.subplots(figsize=(5, 3.0)); drawn = 0
for k, (lab, v, cfg) in enumerate(long):
    ys = [cell(v, cfg, "psnr", h, suffix="_H64") for h in range(1, 65)]
    if any(y is None for y in ys): continue
    m = np.array([y[0] for y in ys]); drawn += 1
    ax.plot(np.arange(1, 65), m, "--" if k == 0 else "-", color="#999999" if k == 0 else PAL[k], label=lab, lw=1.6 if k == 0 else 2)
if drawn:
    ax.set_xlabel("rollout step h"); ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=8); fig.savefig(f"{OUT}/fig_horizon64.pdf"); fig.savefig(f"{OUT}/fig_horizon64.png")
plt.close(fig)

# ---------- figure: ladder bars (PSNR avg) ----------
labs, vals, errs = [], [], []
for lab, v, cfg in METHODS:
    c = mean_over_h(v, cfg, "psnr")
    if c is not None: labs.append(lab); vals.append(c[0]); errs.append(c[1])
cp = mean_over_h(REF[0][1], "copy", "psnr")
if vals:
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(vals) + 0.9)); y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, xerr=errs, color=[PAL[1] if l.startswith("STAR") else PAL[0] for l in labs], height=0.62, error_kw=dict(ecolor="#666666", lw=1))
    if cp: ax.axvline(cp[0], ls="--", color="#999999", lw=1); ax.text(cp[0], len(vals) - 0.4, " copy", fontsize=7, color="#666666")
    lo = min(vals + ([cp[0]] if cp else [])) - 1.0; ax.set_xlim(lo, max(vals + ([cp[0]] if cp else [])) + 0.8)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8)
    for yi, v in zip(y, vals): ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=7, color="#191919")
    ax.set_xlabel("PSNR avg over 16 steps (dB)"); ax.grid(axis="y", visible=False)
    fig.savefig(f"{OUT}/fig_ablation.pdf"); fig.savefig(f"{OUT}/fig_ablation.png"); plt.close(fig)

# ---------- figure: controllability ----------
if ctrl:
    labs = list(ctrl); fig, ax = plt.subplots(figsize=(5.2, 2.6)); v = [ctrl[l][0] for l in labs]
    e = np.array([[ctrl[l][0] - ctrl[l][1][0], ctrl[l][1][1] - ctrl[l][0]] for l in labs]).T
    ax.bar(np.arange(len(labs)), v, yerr=e, color=[PAL[1] if l.startswith("STAR") else PAL[0] for l in labs], width=0.6, error_kw=dict(ecolor="#666666", lw=1))
    ax.axhline(0, color="#666666", lw=0.8); ax.set_xticks(np.arange(len(labs))); ax.set_xticklabels(labs, rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("ΔPSNR h=4 (dB)\noracle − donor"); ax.grid(axis="x", visible=False)
    fig.savefig(f"{OUT}/fig_control.pdf"); fig.savefig(f"{OUT}/fig_control.png"); plt.close(fig)

# ---------- figure: public audit (accuracy vs copy-token accuracy) ----------
af = f"{ROOT}/eval/audit/public_audit.json"
if os.path.exists(af):
    A = json.load(open(af)); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    # absolute label positions (data coords); the two Zelda checkpoints sit on the same point and share one label
    TXT = {"sonic": (0.22, 0.22, "Sonic (97.5k)"), "zelda34": (0.50, 0.14, "Zelda (34k, 128k)"), "zelda128": None, "picodoom": (0.02, 0.30, "PicoDoom (180k)"),
           "picodoom_mini": (0.16, 0.12, "PicoDoom-mini (52.5k)"), "pole_position": (0.50, 0.52, "Pole Pos. (115k)"), "pong": (0.62, 0.92, "Pong (10k)")}
    for k, r in enumerate(A):
        key = r["game"] + (str(r["dyn_steps_saved"] // 1000) if r["game"] == "zelda" else "")
        ax.scatter(r["copy_token_acc"], r["tf_acc"], s=42, color=PAL[k % 8], marker=MK[k % 8], zorder=3, edgecolor="white", linewidth=1.5)
        t = TXT.get(key, (r["copy_token_acc"] + 0.03, r["tf_acc"] + 0.03, key))
        if t is None: continue
        ax.annotate(t[2], (r["copy_token_acc"], r["tf_acc"]), xytext=(t[0], t[1]), fontsize=7, color="#191919",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=1, shrinkB=4))
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1); ax.text(0.80, 0.74, "model = copy", rotation=37, fontsize=7, color="#666666")
    ax.fill_between([0, 1], [0, 0], [0, 1], color="#ec4647", alpha=0.05, lw=0); ax.text(0.85, 0.30, "worse than\ncopy", fontsize=7, color="#666666", ha="center")
    ax.set_xlabel("copy-previous-token accuracy"); ax.set_ylabel("public dynamics token accuracy"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    fig.savefig(f"{OUT}/fig_audit.pdf"); fig.savefig(f"{OUT}/fig_audit.png"); plt.close(fig)

# ---------- figure: masking regime (val acc vs step, official vs matched) ----------
fig, ax = plt.subplots(figsize=(4.6, 2.8)); drawn = 0
for k, (v, lab) in enumerate((("causal_g0", "official masking"), ("causal_g0m", "matched masking"))):
    for s in (0, 1, 2):
        f = f"{ROOT}/runs/{G}/dyn_{v}_s{s}/log.jsonl"
        if not os.path.exists(f): continue
        R = [json.loads(l) for l in open(f)]; R = [r for r in R if "val_acc" in r]
        ax.plot([r["step"] for r in R], [r["val_acc"] for r in R], color=PAL[k], alpha=0.85, lw=1.5, label=lab if s == 0 else None); drawn += 1
cp = next((load("causal_g0", s) for s in (0, 1, 2) if load("causal_g0", s)), None)
ax.set_xlabel("training step"); ax.set_ylabel("val next-frame token acc."); ax.legend(fontsize=8)
if drawn: fig.savefig(f"{OUT}/fig_masking.pdf"); fig.savefig(f"{OUT}/fig_masking.png")
plt.close(fig)

# ---------- figure: official recipe reproduction (divergence log) ----------
for f in glob.glob(f"{ROOT}/runs/official_repro_fp32/*/dynamics/divergence_log.jsonl"):
    R = [json.loads(l) for l in open(f)]
    if len(R) < 5: continue
    s = [r["step"] for r in R]; fig, axs = plt.subplots(1, 3, figsize=(10, 2.5))
    axs[0].plot(s, [r["loss"] for r in R], color=PAL[0]); axs[0].set_ylabel("train masked CE"); axs[0].axhline(47.08, ls="--", color=PAL[7], lw=1); axs[0].text(s[-1], 47.08, " public ckpt", fontsize=7, va="bottom", ha="right", color="#191919")
    axs[1].plot(s, [r["logit_absmax"] for r in R], color=PAL[1]); axs[1].set_ylabel("max |logit|")
    axs[2].plot(s, [r["maxprob_mean"] for r in R], color=PAL[2]); axs[2].set_ylabel("mean max-prob")
    for ax in axs: ax.set_xlabel("step")
    fig.savefig(f"{OUT}/fig_official_repro.pdf"); fig.savefig(f"{OUT}/fig_official_repro.png"); plt.close(fig)

json.dump(summary, open(f"{OUT}/summary_cells.json", "w"), indent=1)
print("analysis written to", OUT, "| eval runs found:", len(glob.glob(f"{ROOT}/eval/{G}/*/summary.json")))
print(open(f"{OUT}/table_main.md").read())
