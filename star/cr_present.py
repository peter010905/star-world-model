"""CoinRun presentation videos in the Zelda campaign format (256px nearest tiles, MP4 crf14 + GIF, verified).
python -m star.cr_present --cfg 1"""
import argparse, os, numpy as np, imageio.v2 as imageio
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from star.common import ROOT
p = argparse.ArgumentParser(); p.add_argument("--cfg", default="1"); p.add_argument("--fps", type=int, default=6)
p.add_argument("--out", default=f"{ROOT}/videos/coinrun/final"); p.add_argument("--clips", default="0,1,2"); p.add_argument("--probe_starts", default="0,1,2,3,4,5")
a = p.parse_args(); FPS, TILE = a.fps, 256; OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); E = Path(ROOT) / "eval/coinrun"
FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"
if not os.path.exists(FONT): FONT = str(Path(ROOT) / "eval/zelda/video_campaign/NanumGothicBold.ttf")
font = lambda n: ImageFont.truetype(FONT, n)
rgb = lambda v: (np.clip((np.transpose(np.asarray(v, np.float32), (0, 2, 3, 1)) + 1) * 127.5, 0, 255)).astype(np.uint8)
def put(im, tile, x, y): im.paste(Image.fromarray(tile).resize((TILE, TILE), Image.Resampling.NEAREST), (x, y))
def ctext(d, xy, t, f, fill): d.text(xy, t, font=f, fill=fill, anchor="mt")
def save(name, images):
    mp4, gif = OUT / f"{name}.mp4", OUT / f"{name}.gif"
    if mp4.exists(): mp4.unlink()
    with imageio.get_writer(mp4, fps=FPS, codec="libx264", macro_block_size=1, quality=None, output_params=["-crf", "14", "-movflags", "+faststart"]) as w:
        for im in images: w.append_data(np.asarray(im))
    fr = [im.quantize(colors=256, dither=Image.Dither.NONE) for im in images]
    fr[0].save(gif, save_all=True, append_images=fr[1:], duration=round(1000 / FPS), loop=0, disposal=2, optimize=False)
    with Image.open(gif) as c: assert c.n_frames == len(images)
    with imageio.get_reader(mp4) as c: assert c.count_frames() == len(images) and round(c.get_meta_data()["fps"]) == FPS
    print(f"verified {name}.mp4/.gif ({len(images)} frames at {FPS} fps)", flush=True)
# 1) rollouts: GT | Official | Ours on the same unseen-level contexts and the same (inferred) action stream
off = np.load(E / "causal_g0_s0_div/videos.npz"); ours = np.load(E / "diam_crAd_s0_div40k_st6/videos.npz")
assert np.allclose(off["gt"][:, 1:], ours["gt"][:, 1:], atol=1e-2), "contexts not aligned"
labels = ["Ground Truth", "Official TinyWorlds", "Ours (STAR-A + STAR-D)"]
details = ["실제 플레이 (미학습 레벨 180~199)", "공식 레시피를 CoinRun에 재학습 · MaskGIT 10-step", "직접 생성 crAd 40k · 6 denoise steps"]
colors = ["#d7dee8", "#f3bf79", "#82e3dc"]
for n, i in enumerate(int(c) for c in a.clips.split(",")):
    g, o, s = rgb(off["gt"][i]), rgb(off["pixel"][i]), rgb(ours["diamond"][i]); ims = []
    for t in range(17):
        im = Image.new("RGB", (3 * TILE, 336), "#101720"); d = ImageDraw.Draw(im)
        ctext(d, (3 * TILE // 2, 8), f"t={t:02d} / 16" + ("  (마지막 실제 프레임)" if t == 0 else ""), font(17), "#f0f4fa")
        for col, (lab, det, colr) in enumerate(zip(labels, details, colors)):
            x = col * TILE; d.rectangle((x + 8, 32, x + TILE - 9, 33), fill=colr)
            ctext(d, (x + TILE // 2, 42), lab, font(17), colr); ctext(d, (x + TILE // 2, 63), det, font(11), "#aebdd0")
            tile = g[1] if t == 0 else (g[1 + t] if col == 0 else (o if col == 1 else s)[t - 1])
            put(im, tile, x, 80)
        ims.append(im)
    save(f"coinrun_cmp_rollout_{n}", ims)
# 2) realistic control: rows Official / Ours, columns = button programs
NAMES = ["정지", "왼쪽", "오른쪽", "점프 → 착지 → 달리기", "우+점프 → 착지 → 달리기"]
def phase(col, t):   # input shown under each tile at step t (1-based)
    if col < 3: return NAMES[col]
    return ("점프" if col == 3 else "우+점프") if t <= 5 else ("착지" if t <= 12 else "오른쪽 달리기")
O = np.load(E / "official_real.npz"); S = np.load(E / "clips_real_crAd_40k_st6.npz")
for k in (int(c) for c in a.probe_starts.split(",")):
    oo, ss = rgb_all = None, None
    oo = np.stack([rgb(v) for v in O[f"probe_{k}"]]); ss = np.stack([rgb(v) for v in S[f"probe_{k}_cfg{a.cfg}"].astype(np.float32)]); ims = []
    T = ss.shape[1]
    for t in range(T):
        im = Image.new("RGB", (5 * TILE, 650), "#101720"); d = ImageDraw.Draw(im)
        d.text((16, 7), f"t={t:02d} / {T - 1}" + ("  (실제 시작 프레임, 미학습 레벨)" if t == 0 else ""), font=font(17), fill="#f0f4fa")
        for col in range(5): ctext(d, (col * TILE + TILE // 2, 32), NAMES[col], font(16), "#f0f4fa")
        d.text((12, 56), "Official TinyWorlds (CoinRun)  |  잠재 행동 코드: 정지 0 · 왼쪽 8 · 오른쪽 2 · 점프 계열 4 (점프 종류를 구분하는 코드 없음)", font=font(12), fill="#f3bf79")
        d.text((12, 352), f"Ours (STAR-A + STAR-D, crAd 40k)  |  STAR-A 코드 · CFG {a.cfg} · 6 denoise steps", font=font(12), fill="#82e3dc")
        for col in range(5):
            put(im, oo[col, t], col * TILE, 74); put(im, ss[col, t], col * TILE, 370)
            if t > 0: ctext(d, (col * TILE + TILE // 2, 630), "입력: " + phase(col, t), font(13), "#ffd36b")
        ims.append(im)
    save(f"coinrun_probe_realistic_s{k}_cfg{a.cfg}", ims)
