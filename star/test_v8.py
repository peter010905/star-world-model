"""One-shot held-out TEST evaluation for STAR-D v3 (x-pred Rectified Flow, ZERO LPIPS).
Refuses to re-run if test_audit.json already exists.
Usage: python -m star.test_v8 <game> <run_root> <data_root> <out_dir>
"""
import sys

if len(sys.argv) < 5:
    print("Usage: python -m star.test_v8 <game> <run_root> <data_root> <out_dir>", file=sys.stderr)
    sys.exit(2)

import json, os, subprocess, numpy as np, torch, torch.nn.functional as F, lpips
from PIL import Image
from star.common import GAMES, load_frames

PAPER_WORK = os.environ.get("STAR_PAPER_WORK", "/p/paper2/work")
game, run_root, data_root, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
audit_path = f'{out_dir}/test_audit.json'
if os.path.exists(audit_path):
    print('ONE-SHOT GUARD: already evaluated ->', audit_path)
    sys.exit(0)

import star.common as sc
os.environ['STAR_ROOT'] = data_root; sc.ROOT = data_root
X = load_frames(game, device='cpu').numpy()
cf = json.load(open(f'{run_root}/runs/{game}/diam_rfx_s0/config.json'))
S = GAMES[game]['stride'] * int(cf.get('skip', 1))

v7_edm = f'{PAPER_WORK}/v7/res_test/{game}/edm6'
v7_v2  = f'{PAPER_WORK}/v7/res_test/{game}/sclp_s1'
spec = json.load(open(f'{v7_edm}/spec.json'))
starts = spec['rollout']['starts']; H = spec['rollout']['horizon']
pst = spec['probe']['starts']
N_sc = len(starts)

gt = np.stack([np.moveaxis(X[s:s + H * S + 1:S].astype(np.float32) / 127.5 - 1, -1, 1) for s in starts])
gtp = np.stack([np.moveaxis(X[s:s + 16 * S + 1:S].astype(np.float32) / 127.5 - 1, -1, 1) for s in pst])
copy_arr = np.repeat(gt[:, :1], H + 1, axis=1)

# Top-50% moving subset (exact extra_eval.py definition on t=1..16)
motion = ((gt[:, 1:17] - gt[:, :1]) ** 2).mean((1, 2, 3, 4))
mov_mask = motion >= np.median(motion)

alex = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
vgg  = lpips.LPIPS(net='vgg',  verbose=False).cuda().eval()
kx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]], device='cuda').view(1,1,3,3) / 4.0
ky = kx.transpose(-1, -2)
def sobel(x):
    g = x.mean(1, keepdim=True)
    return (F.conv2d(g, kx, padding=1).square() + F.conv2d(g, ky, padding=1).square() + 1e-12).sqrt()

def score_arr(ours, pr_p=None):
    G16 = torch.from_numpy(gt[:, 1:17]).cuda().clamp(-1,1)    # [N,16,3,64,64]
    P16 = torch.from_numpy(ours[:, 1:17]).cuda().clamp(-1,1)
    G32 = torch.from_numpy(gt[:, 1:33]).cuda().clamp(-1,1)
    P32 = torch.from_numpy(ours[:, 1:33]).cuda().clamp(-1,1)
    with torch.no_grad():
        mse16_sc = ((P16 - G16) / 2).square().mean((1, 2, 3, 4)).cpu().numpy()   # [N]
        mse32_sc = ((P32 - G32) / 2).square().mean((1, 2, 3, 4)).cpu().numpy()   # [N]
        G16f, P16f = G16.flatten(0, 1), P16.flatten(0, 1)
        G32f, P32f = G32.flatten(0, 1), P32.flatten(0, 1)
        al16_sc = torch.cat([alex(p, g).flatten() for p, g in zip(P16f.split(256), G16f.split(256))]).reshape(N_sc, 16).mean(1).cpu().numpy()
        al32_sc = torch.cat([alex(p, g).flatten() for p, g in zip(P32f.split(256), G32f.split(256))]).reshape(N_sc, 32).mean(1).cpu().numpy()
        vg16_sc = torch.cat([vgg(p, g).flatten()  for p, g in zip(P16f.split(256), G16f.split(256))]).reshape(N_sc, 16).mean(1).cpu().numpy()
        vg32_sc = torch.cat([vgg(p, g).flatten()  for p, g in zip(P32f.split(256), G32f.split(256))]).reshape(N_sc, 32).mean(1).cpu().numpy()

        sg = sobel(G16f).reshape(N_sc, 16, 64, 64)
        sp = sobel(P16f).reshape(N_sc, 16, 64, 64)
        em = sg > 0.08; fm = sg < 0.005
        shp16 = float((sp[em].mean() / sg[em].mean()).item()) if em.any() else float('nan')
        grain = float((sp[fm].mean() * 127.5).item()) if fm.any() else float('nan')
        grain_sc = np.array([float((sp[i][fm[i]].mean() * 127.5).item()) if fm[i].any() else np.nan for i in range(N_sc)])

        stat = np.abs(gt - gt[:, :1]).max(2) < .02
        dr16 = float(np.mean([(ours[:, 16, c] - gt[:, 16, c])[stat[:, 16]].mean() for c in range(3)]) * 127.5) if stat[:, 16].any() else float('nan')
        dr32 = float(np.mean([(ours[:, 32, c] - gt[:, 32, c])[stat[:, 32]].mean() for c in range(3)]) * 127.5) if stat[:, 32].any() else float('nan')
        unch_gt = float((np.abs(gtp[:, -1] - gtp[:, 0]).max(1) < .1).mean())
        unch = float((np.abs(pr_p[:, -1] - pr_p[:, 0]).max(1) < .1).mean()) if pr_p is not None else 1.0

    def agg(mask):
        return dict(
            psnr16=round(float(-10 * np.log10(max(float(mse16_sc[mask].mean()), 1e-10))), 2),
            psnr32=round(float(-10 * np.log10(max(float(mse32_sc[mask].mean()), 1e-10))), 2),
            alex16=round(float(al16_sc[mask].mean()), 4),
            alex32=round(float(al32_sc[mask].mean()), 4),
            vgg16=round(float(vg16_sc[mask].mean()), 4),
            vgg32=round(float(vg32_sc[mask].mean()), 4),
        )

    out = agg(np.ones(N_sc, dtype=bool))
    out.update(dict(
        shp16=round(shp16, 3), grain=round(grain, 2),
        drift16=round(dr16, 2), drift32=round(dr32, 2),
        static=round(unch, 3), static_gt=round(unch_gt, 3),
        moving=agg(mov_mask),
    ))
    sc_dict = dict(mse16=mse16_sc, mse32=mse32_sc, alex16=al16_sc, alex32=al32_sc, vgg16=vg16_sc, vgg32=vg32_sc, grain=grain_sc)
    return out, sc_dict

def load_npz(npz_path):
    P = np.load(npz_path)
    ours = np.stack([P[f'rollout_{i}_cfg1'][0].astype(np.float32) for i in range(N_sc)])
    pr_p = np.stack([P[f'probe_{i}_cfg1'][0].astype(np.float32) for i in range(len(pst))])
    return ours, pr_p

def boot_diff(a_sc, b_sc, mask=None, pooled_psnr=False, n_boot=2000):
    rng = np.random.default_rng(0)
    a = a_sc if mask is None else a_sc[mask]
    b = b_sc if mask is None else b_sc[mask]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2: return [float('nan'), float('nan'), float('nan')]
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    if pooled_psnr:
        pa = -10.0 * np.log10(np.maximum(a[idx].mean(1), 1e-10))
        pb = -10.0 * np.log10(np.maximum(b[idx].mean(1), 1e-10))
        diffs = pa - pb
        pt = float(-10.0 * np.log10(max(a.mean(), 1e-10)) - (-10.0 * np.log10(max(b.mean(), 1e-10))))
    else:
        diffs = a[idx].mean(1) - b[idx].mean(1)
        pt = float(a.mean() - b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(pt, 4), round(float(lo), 4), round(float(hi), 4)]

res = {'game': game, 'n_scenes': N_sc, 'n_moving': int(mov_mask.sum()), 'skip': int(cf.get('skip', 1))}
per_sc = {}

# 1) Score Copy, EDM6, v2_1step
res['copy'], per_sc['copy'] = score_arr(copy_arr, None)
o_edm, p_edm = load_npz(f'{v7_edm}/ours.npz')
res['edm6'], per_sc['edm6'] = score_arr(o_edm, p_edm)
edm_r = json.load(open(f'{v7_edm}/r.json'))
res['edm6']['donor_gap'] = round(float(edm_r['donor_gap']), 2)
res['edm6']['fps_b1'] = round(float(edm_r['fps_b1']), 1)

o_v2, p_v2 = load_npz(f'{v7_v2}/ours.npz')
res['v2_1step'], per_sc['v2_1step'] = score_arr(o_v2, p_v2)
v2_r = json.load(open(f'{v7_v2}/r.json'))
res['v2_1step']['donor_gap'] = round(float(v2_r['donor_gap']), 2)
res['v2_1step']['fps_b1'] = round(float(v2_r['fps_b1']), 1)

# 2) Run STAR-D v3 (2-step & 4-step) on held-out TEST split ONCE
env = dict(os.environ, STAR_ROOT=run_root)
o_rfx = {}
for st in (2, 4):
    out_npz = f'{out_dir}/rfx_s{st}.npz'
    if not os.path.exists(out_npz):
        subprocess.run([sys.executable, '-m', 'star.diamond_rfx', 'clips', '--game', game, '--name', 'rfx', '--ckpt_step', '30000',
                        '--steps', str(st), '--clip_spec', f'{v7_edm}/spec.json', '--clip_out', out_npz], env=env, check=True, stdout=subprocess.DEVNULL)
    o_r, p_r = load_npz(out_npz)
    o_rfx[st] = o_r
    r, sc_d = score_arr(o_r, p_r)
    etag = f'v8test_s{st}'; ev = f'{run_root}/eval/{game}/diam_rfx_s0_{etag}'
    if not os.path.exists(f'{ev}/summary.json'):
        subprocess.run([sys.executable, '-m', 'star.diamond_rfx', 'eval', '--game', game, '--name', 'rfx', '--ckpt_step', '30000',
                        '--steps', str(st), '--split', 'test', '--n', '64', '--H', '16', '--tag', etag], env=env, check=True, stdout=subprocess.DEVNULL)
    z = np.load(f'{ev}/per_context.npz'); sm = json.load(open(f'{ev}/summary.json'))
    poolp = lambda v: float(-10 * np.log10(np.mean(10 ** (-np.asarray(v, float) / 10))))
    r['donor_gap'] = round(poolp(z['diamond|oracle|psnr']) - poolp(z['diamond|donor|psnr']), 2)
    r['fps_b1'] = round(float(sm.get('fps_b1', 0.0)), 1)
    res[f'rfx_{st}step'] = r
    per_sc[f'rfx_{st}step'] = sc_d

# 3) Paired 95% bootstrap CIs (2000 resamples)
cis = {}
for m in ('rfx_2step', 'rfx_4step'):
    for b in ('edm6', 'v2_1step', 'copy'):
        k = f'{m}_minus_{b}'
        cis[k] = {
            'psnr16': boot_diff(per_sc[m]['mse16'], per_sc[b]['mse16'], pooled_psnr=True),
            'alex16': boot_diff(per_sc[m]['alex16'], per_sc[b]['alex16']),
            'vgg16':  boot_diff(per_sc[m]['vgg16'],  per_sc[b]['vgg16']),
            'vgg32':  boot_diff(per_sc[m]['vgg32'],  per_sc[b]['vgg32']),
            'grain':  boot_diff(per_sc[m]['grain'],  per_sc[b]['grain']),
            'mov_psnr16': boot_diff(per_sc[m]['mse16'], per_sc[b]['mse16'], mask=mov_mask, pooled_psnr=True),
            'mov_alex16': boot_diff(per_sc[m]['alex16'], per_sc[b]['alex16'], mask=mov_mask),
            'mov_vgg16':  boot_diff(per_sc[m]['vgg16'],  per_sc[b]['vgg16'],  mask=mov_mask),
        }
res['ci95'] = cis

# Save raw per-scene arrays for cross-game macro-average bootstrap later
np.savez_compressed(f'{out_dir}/per_scene.npz',
    mov_mask=mov_mask,
    **{f'{m}_{k}': v for m, d in per_sc.items() for k, v in d.items()})

# 4) Exact Non-Oracle rollout stability (matching Appendix Table 12!) for 2-step & 4-step
no_spec = f'{PAPER_WORK}/extra/nonoracle_{game}.json.spec.json'
sp_no = json.load(open(no_spec))
no_starts = sp_no['probe']['starts']; no_H = sp_no['probe']['horizon']
G_no = np.stack([np.moveaxis(X[s:s + no_H * S + 1:S].astype(np.float32) / 127.5 - 1, -1, 1) for s in no_starts])
kinds = ['static'] + ['fixed_random'] * 4 + ['perstep_random'] * 3
def no_stats(v, ref0):
    x0 = ref0[:, None]; d = np.abs(v[:, 1:] - x0)
    still = float(np.mean([-10 * np.log10(max(m, 1e-10)) for m in ((d / 2) ** 2).mean((0, 2, 3, 4))]))
    keep = float((d[:, -1] < 0.1).mean())
    std = lambda a: a.std(axis=(-1, -2, -3))
    ratio = std(v[:, -1]) / np.maximum(std(v[:, 0]), 1e-6)
    drift = float(np.abs(v[:, -1].mean((-1, -2)) - v[:, 0].mean((-1, -2))).mean() * 127.5)
    return dict(still_psnr=round(still, 2), unchanged_px_t16=round(keep, 3),
                contrast_ratio_t16=round(float(np.median(ratio)), 3),
                collapse_rate=round(float(np.mean((ratio < 0.5) | (ratio > 2.0))), 3),
                color_drift_t16=round(drift, 2))

nonoracle = {'gt_reference': no_stats(G_no, G_no[:, 0])}
for st in (2, 4):
    no_npz = f'{out_dir}/nonoracle_s{st}.npz'
    if not os.path.exists(no_npz):
        subprocess.run([sys.executable, '-m', 'star.diamond_rfx', 'clips', '--game', game, '--name', 'rfx', '--ckpt_step', '30000',
                        '--steps', str(st), '--clip_spec', no_spec, '--clip_out', no_npz], env=env, check=True, stdout=subprocess.DEVNULL)
    Pn = np.load(no_npz)
    V = np.stack([Pn[f'probe_{i}_cfg1'] for i in range(len(no_starts))]).astype(np.float32)
    cur = {}
    for k in ('static', 'fixed_random', 'perstep_random'):
        idx = [i for i, kk in enumerate(kinds) if kk == k]
        cur[k] = no_stats(V[:, idx].reshape(-1, *V.shape[2:]), V[:, idx, 0].reshape(-1, *V.shape[3:]))
    nonoracle[f'rfx_{st}step'] = cur
res['nonoracle'] = nonoracle

# 5) Publication-quality test comparison strips: s0, s12, and top-2 moving scenes
mov_order = [int(i) for i in np.argsort(-motion)]
pick = [('s0', 0), ('s12', 12), ('mov0', mov_order[0]), ('mov1', mov_order[1])]
ts = [0, 4, 8, 16, 24, 32]
u8 = lambda x: ((np.clip(x, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)
for label, si in pick:
    rows = [gt[si], o_edm[si], o_v2[si], o_rfx[2][si], o_rfx[4][si]]
    W, Gp = 128, 4
    canvas = np.full((len(rows)*(W+Gp)-Gp, len(ts)*(W+Gp)-Gp, 3), 255, np.uint8)
    for r_i, arr in enumerate(rows):
        for c_i, t in enumerate(ts):
            im = np.asarray(Image.fromarray(u8(arr[t])).resize((W, W), Image.NEAREST))
            canvas[r_i*(W+Gp):r_i*(W+Gp)+W, c_i*(W+Gp):c_i*(W+Gp)+W] = im
    Image.fromarray(canvas).save(f'{out_dir}/test_{game}_{label}_idx{si}.png')

json.dump(res, open(audit_path, 'w'), indent=1)
print('DONE TEST:', game, out_dir, 'rfx4 vgg16=', res['rfx_4step']['vgg16'], 'psnr16=', res['rfx_4step']['psnr16'])
