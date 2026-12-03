"""STAR-A component ablation on CoinRun test levels 180-199 (3 seeds each).  python -m star.abl_table"""
import json, os, numpy as np
from star.common import ROOT
ROWS = [("(1) Full STAR-A", "cr"), ("(2) w/o antisymmetric encoder", "cr_noanti"), ("(3) w/o 5x5 local correlation (feature diff only)", "cr_nocorr"),
        ("(4) w/o colour jitter & grayscale", "cr_nojit")]
COLS = [("static->static", "gate1_static_to_origin", 100, "%"), ("active codes", "gate2_active_codes", 1, ""), ("flow NMI", "gate3_nmi", 1, ""),
        ("hidden-button NMI", "gt_nmi", 1, ""), ("6-way button acc", "gt_probe_acc", 100, "%"), ("moving-direction acc", "probe_acc_moving", 100, "%")]
out = ["| Variant | " + " | ".join(c[0] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]; raw = {}
for lab, n in ROWS:
    vals = {k: [] for _, k, _, _ in COLS}; seeds = []
    for s in (0, 1, 2):
        d = f"{ROOT}/runs/multi/stara_{n}_s{s}"
        if not (os.path.exists(f"{d}/gates.json") and os.path.exists(f"{d}/flowprobe_coinrun.json")): continue
        g = json.load(open(f"{d}/gates.json"))["coinrun"]; f = json.load(open(f"{d}/flowprobe_coinrun.json")); g["probe_acc_moving"] = f["probe_acc_moving"]
        for _, k, _, _ in COLS: vals[k].append(float(g[k]))
        seeds.append(s)
    raw[n] = dict(seeds=seeds, **vals)
    if not seeds: out.append(f"| {lab} | " + " | ".join("–" for _ in COLS) + " |"); continue
    cell = lambda v, sc, u: (f"{sc * np.mean(v):.1f}{u} ± {sc * np.std(v):.1f}" if sc == 100 else (f"{np.mean(v):.1f} ± {np.std(v):.1f}" if u == "" and max(v) > 1.5 else f"{np.mean(v):.3f} ± {np.std(v):.3f}"))
    out.append(f"| {lab} (n={len(seeds)}) | " + " | ".join(cell(vals[k], sc, u) for _, k, sc, u in COLS) + " |")
out += ["", "Mean ± std over seeds 0/1/2. Test levels 180-199 never seen in training; buttons are hidden ground truth (never used for training).",
        "Button/direction accuracy: each latent code is mapped to its majority label on the first half of the test transitions and scored on the second half (6-way button chance = majority 32.2%).",
        "static->static = identical frame pairs mapped to the static code; moving-direction acc = 9-way optical-flow direction on moving transitions."]
open(f"{ROOT}/paper/auto/stara_ablation_coinrun.md", "w").write("\n".join(out) + "\n"); json.dump(raw, open(f"{ROOT}/paper/auto/stara_ablation_coinrun.json", "w"), indent=1); print("\n".join(out))
