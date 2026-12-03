"""Morning report: STAR-A gate table (all versions) + per-code mean flow table + STAR-D rollout grids.
python -m star.report_a     -> paper/auto/stara_gates.md, paper/auto/stara_codes.md, paper/auto/fig_stard_rollout_<name>.png"""
import os, glob, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from star.common import ROOT
OUT = f"{ROOT}/paper/auto"; os.makedirs(OUT, exist_ok=True)
names = {0: "up-left", 1: "up", 2: "up-right", 3: "left", 4: "static", 5: "right", 6: "down-left", 7: "down", 8: "down-right"}
rows = ["| model | G1 static→origin | G2 active codes | G3 NMI | probe acc (moving) | moving→non-static | static recall | G5 copy acc (GT=1) | code hist |", "|---|---|---|---|---|---|---|---|---|"]
for lam in ("lam_ent_s0", "lam_base_s0"):
    f = f"{ROOT}/runs/sonic/{lam}/flowprobe_sonic.json"
    if os.path.exists(f):
        r = json.load(open(f)); rows.append(f"| TinyWorlds LAM ({lam}) | n/a | {r['codes_used']} used | {r['nmi']:.3f} | {r['probe_acc_moving']:.3f} | – | – | – | – |")
code_tab = []
for d in sorted(glob.glob(f"{ROOT}/runs/multi/stara_*_s0")):
    g = f"{d}/gates.json"
    if not os.path.exists(g): continue
    cfg = json.load(open(f"{d}/config.json")); G = json.load(open(g)); n = os.path.basename(d)[6:-3]
    for game, r in G.items():
        desc = f"{n} [{cfg.get('arch', 'v1')}, games={cfg['games']}] @{game}"
        rows.append(f"| STAR-A {desc} | {r['gate1_static_to_origin']:.3f} | {r.get('gate2_active_codes', '–')} | {r.get('gate3_nmi', float('nan')):.3f} | {r.get('probe_acc_moving', float('nan')):.3f} | "
                    f"{r.get('moving_nonstatic', float('nan')):.3f} | {r.get('static_recall', float('nan')):.3f} | {r.get('gate5_copy_acc', float('nan')):.3f} | {r['code_hist']} |")
        if "gate4_mean_dxdy" in r:
            code_tab.append(f"\n**{desc}** — per-code mean optical flow (dx, dy) px, count")
            code_tab.append("| code | (q0,q1) | mean dx | mean dy | n | nearest direction |"); code_tab.append("|---|---|---|---|---|---|")
            for c, (dx, dy, cnt) in sorted(r["gate4_mean_dxdy"].items(), key=lambda t: int(t[0])):
                c = int(c); sx = 1 if dx > 0.5 else -1 if dx < -0.5 else 0; sy = 1 if dy > 0.5 else -1 if dy < -0.5 else 0
                code_tab.append(f"| {c} | ({c // 3 - 1},{c % 3 - 1}) | {dx:+.2f} | {dy:+.2f} | {cnt} | {names[3 * (sy + 1) + (sx + 1)]} |")
open(f"{OUT}/stara_gates.md", "w").write("\n".join(rows)); open(f"{OUT}/stara_codes.md", "w").write("\n".join(code_tab))
print("\n".join(rows)); print("\n".join(code_tab[:60]))
# STAR-D rollout grids (t+1..t+16) from saved videos
img = lambda x: ((np.clip(x, -1, 1) + 1) / 2).transpose(1, 2, 0)
for ev in sorted(glob.glob(f"{ROOT}/eval/sonic/diam_*")):
    v = f"{ev}/videos.npz"
    if not os.path.exists(v): continue
    z = np.load(v); gt, pr = z["gt"], z["diamond"]; n = os.path.basename(ev)
    H = [1, 2, 4, 8, 12, 16]; fig, ax = plt.subplots(6, len(H), figsize=(1.7 * len(H), 1.75 * 6))
    for c in range(3):
        for k, h in enumerate(H):
            ax[2 * c, k].imshow(img(gt[c, 1 + h]), interpolation="nearest"); ax[2 * c + 1, k].imshow(img(pr[c, h - 1]), interpolation="nearest")
            if c == 0: ax[0, k].set_title(f"t+{h}", fontsize=8)
        ax[2 * c, 0].set_ylabel(f"ctx{c} GT", fontsize=7); ax[2 * c + 1, 0].set_ylabel(f"ctx{c} STAR-D", fontsize=7)
    for aa in ax.flat: aa.set_xticks([]); aa.set_yticks([])
    fig.suptitle(n, fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/fig_stard_rollout_{n}.png", dpi=130); plt.close()
    print("grid", n)
