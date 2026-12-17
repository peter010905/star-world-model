"""Audit STAR-D v3 against EDM and v2 on the validation (val) split.

Usage: python -m star.audit_v8 <game> <run_root> <data_root> <out_dir>
"""
import sys

if len(sys.argv) < 5:
    print("Usage: python -m star.audit_v8 <game> <run_root> <data_root> <out_dir>", file=sys.stderr)
    sys.exit(2)

import json, os, subprocess, time, numpy as np, torch, torch.nn.functional as F, lpips
from PIL import Image
from star.common import GAMES, load_frames, split_boundaries, episode_ids

PAPER_WORK = os.environ.get("STAR_PAPER_WORK", "/p/paper2/work")
game, run_root, data_root, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
import star.common as sc
os.environ['STAR_ROOT'] = data_root; sc.ROOT = data_root
X = load_frames(game, device='cpu').numpy(); _cf = json.load(open(f'{run_root}/runs/{game}/diam_rfx_s0/config.json')); S = GAMES[game]['stride'] * int(_cf.get('skip', 1))
v7_edm = f'{PAPER_WORK}/v7/res/{game}/edm6'
v7_v2  = f'{PAPER_WORK}/v7/res/{game}/sclp_s1' if os.path.exists(f'{PAPER_WORK}/v7/res/{game}/sclp_s1/ours.npz') else f'{PAPER_WORK}/v4/f1/res/{game}/sclp_s1'
spec = json.load(open(f'{v7_edm}/spec.json'))
starts = spec['rollout']['starts']; H = spec['rollout']['horizon']
pst = spec['probe']['starts']
gt = np.stack([np.moveaxis(X[s:s + H * S + 1:S].astype(np.float32) / 127.5 - 1, -1, 1) for s in starts])
gtp = np.stack([np.moveaxis(X[s:s + 16 * S + 1:S].astype(np.float32) / 127.5 - 1, -1, 1) for s in pst])

alex = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
vgg  = lpips.LPIPS(net='vgg',  verbose=False).cuda().eval()
kx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]], device='cuda').view(1,1,3,3) / 4.0
ky = kx.transpose(-1, -2)
def sobel(x):
    g = x.mean(1, keepdim=True)
    return (F.conv2d(g, kx, padding=1).square() + F.conv2d(g, ky, padding=1).square() + 1e-12).sqrt()

def score_npz(npz_path):
    P = np.load(npz_path)
    ours = np.stack([P[f'rollout_{i}_cfg1'][0].astype(np.float32) for i in range(len(starts))])
    pr_p = np.stack([P[f'probe_{i}_cfg1'][0].astype(np.float32) for i in range(len(pst))])
    G16 = torch.from_numpy(gt[:, 1:17]).cuda().flatten(0,1).clamp(-1,1)
    P16 = torch.from_numpy(ours[:, 1:17]).cuda().flatten(0,1).clamp(-1,1)
    G32 = torch.from_numpy(gt[:, 1:33]).cuda().flatten(0,1).clamp(-1,1)
    P32 = torch.from_numpy(ours[:, 1:33]).cuda().flatten(0,1).clamp(-1,1)
    with torch.no_grad():
        ps16 = float(-10*np.log10(((P16-G16)/2).square().mean().item()))
        ps32 = float(-10*np.log10(((P32-G32)/2).square().mean().item()))
        al16 = torch.cat([alex(p, g).flatten() for p, g in zip(P16.split(256), G16.split(256))]).mean().item()
        al32 = torch.cat([alex(p, g).flatten() for p, g in zip(P32.split(256), G32.split(256))]).mean().item()
        vg16 = torch.cat([vgg(p, g).flatten()  for p, g in zip(P16.split(256), G16.split(256))]).mean().item()
        vg32 = torch.cat([vgg(p, g).flatten()  for p, g in zip(P32.split(256), G32.split(256))]).mean().item()
        sg, sp = sobel(G16), sobel(P16)
        em = sg > 0.08; fm = sg < 0.005
        shp16 = (sp[em].mean()/sg[em].mean()).item() if em.any() else float('nan')
        grain = (sp[fm].mean()*127.5).item() if fm.any() else float('nan')
        stat = np.abs(gt - gt[:, :1]).max(2) < .02
        dr16 = float(np.mean([(ours[:, 16, c] - gt[:, 16, c])[stat[:, 16]].mean() for c in range(3)]) * 127.5) if stat[:, 16].any() else float('nan')
        dr32 = float(np.mean([(ours[:, 32, c] - gt[:, 32, c])[stat[:, 32]].mean() for c in range(3)]) * 127.5) if stat[:, 32].any() else float('nan')
        unch = float((np.abs(pr_p[:, -1] - pr_p[:, 0]).max(1) < .1).mean())
        unch_gt = float((np.abs(gtp[:, -1] - gtp[:, 0]).max(1) < .1).mean())
    return dict(psnr16=round(ps16,2), psnr32=round(ps32,2), alex16=round(al16,4), alex32=round(al32,4),
                vgg16=round(vg16,4), vgg32=round(vg32,4), shp16=round(shp16,3), grain=round(grain,2),
                drift16=round(dr16,2), drift32=round(dr32,2), static=round(unch,3), static_gt=round(unch_gt,3)), ours

res = {'game': game}
res['edm6'], o_edm = score_npz(f'{v7_edm}/ours.npz')
res['v2_1step'], o_v2 = score_npz(f'{v7_v2}/ours.npz')
for st in (2, 4, 6):
    out_npz = f'{out_dir}/rfx_s{st}.npz'
    env = dict(os.environ, STAR_ROOT=run_root)
    if not os.path.exists(out_npz):
        subprocess.run([sys.executable, '-m', 'star.diamond_rfx', 'clips', '--game', game, '--name', 'rfx', '--ckpt_step', '30000',
                        '--steps', str(st), '--clip_spec', f'{v7_edm}/spec.json', '--clip_out', out_npz], env=env, check=True, stdout=subprocess.DEVNULL)
    r, o_rfx = score_npz(out_npz)
    # donor gap + FPS on val (64 contexts, H=16) for 4-step and 2-step
    if st in (2, 4):
        etag = f'v8val_s{st}'; ev = f'{run_root}/eval/{game}/diam_rfx_s0_{etag}'
        if not os.path.exists(f'{ev}/summary.json'):
            subprocess.run([sys.executable, '-m', 'star.diamond_rfx', 'eval', '--game', game, '--name', 'rfx', '--ckpt_step', '30000',
                            '--steps', str(st), '--split', 'val', '--n', '64', '--H', '16', '--tag', etag], env=env, check=True, stdout=subprocess.DEVNULL)
        z = np.load(f'{ev}/per_context.npz'); sm = json.load(open(f'{ev}/summary.json'))
        poolp = lambda v: float(-10*np.log10(np.mean(10**(-np.asarray(v, float)/10))))
        r['donor_gap'] = round(poolp(z['diamond|oracle|psnr']) - poolp(z['diamond|donor|psnr']), 2)
        r['fps_b1'] = round(float(sm.get('fps_b1', 0.0)), 1)
    res[f'rfx_{st}step'] = r
    if st == 4: o_rfx4 = o_rfx
    if st == 2: o_rfx2 = o_rfx

# Save visual comparison strips (scenes 0 and 12: GT | EDM6 | v2 1-step | RFX 2-step | RFX 4-step, t=0,4,8,16,24,32)
ts = [0, 4, 8, 16, 24, 32]
u8 = lambda x: ((np.clip(x, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)
for si in (0, 12):
    rows = [gt[si], o_edm[si], o_v2[si], o_rfx2[si], o_rfx4[si]]
    W, Gp = 128, 4
    canvas = np.full((len(rows)*(W+Gp)-Gp, len(ts)*(W+Gp)-Gp, 3), 255, np.uint8)
    for r_i, arr in enumerate(rows):
        for c_i, t in enumerate(ts):
            im = np.asarray(Image.fromarray(u8(arr[t])).resize((W, W), Image.NEAREST))
            canvas[r_i*(W+Gp):r_i*(W+Gp)+W, c_i*(W+Gp):c_i*(W+Gp)+W] = im
    Image.fromarray(canvas).save(f'{out_dir}/strip_{game}_s{si}.png')

json.dump(res, open(f'{out_dir}/audit.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
