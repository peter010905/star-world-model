"""Before/after wall-collision rollouts for the affordance filter.  python -m star.aff_demo cands|render
cands : pick wall-adjacent test-level scenes (CoinRun: hidden button 'right/left' pressed but no motion for 6 steps; Zelda: lowest
        affordance for a direction) and roll each with the wall-ward code held 12 steps, without / with the filter -> npz + contact sheet."""
import sys, os, json, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from star.common import ROOT, load_frames, Windows, GAMES
from star.affordance import Affordance, codes_for
from star.dworld import DirectSim
from star.stara import load_stara
CFG = {"coinrun": dict(name="crAd", w=f"{ROOT}/keep/crAd_ema_40000.pt", stara=f"{ROOT}/runs/multi/stara_cr_s0"),
       "zelda": dict(name="zelda_direct", w=f"{ROOT}/keep/zelda_direct_ema_15000.pt", stara=f"{ROOT}/runs/multi/stara_zelda_v2e_s0")}
DIRN = {1: "오른쪽", 7: "왼쪽", 5: "위", 3: "아래"}
H = 12; mode = sys.argv[1]
def scenes(game, n):
    X = load_frames(game); W = Windows(X, game, 2); aff = Affordance(game); idx, code = codes_for(game, "test", W, X)
    fr = lambda i: X[i].permute(0, 3, 1, 2).float() / 127.5 - 1.0; S = torch.cat([aff.scores(fr(idx[k:k + 2048])) for k in range(0, len(idx), 2048)])
    out = []
    if game == "coinrun":
        GA = torch.from_numpy(np.load(f"{ROOT}/data/coinrun_actions.npy")).cuda()[idx].long()
        for btn, c in ((2, 1), (1, 7)):
            cond = ((GA == btn) & (code == 4)) if os.environ.get("AFF_KIND", "wall") == "wall" else ((GA == btn) & ((code // 3) == (c // 3)))
            ok = cond.clone()
            for d in range(1, 7): ok &= torch.roll(cond, -d)      # wall: pressed into a wall for 7 steps; open: moving freely that way for 7 steps
            cand = torch.nonzero(ok).flatten(); cand = cand[torch.argsort(S[cand, c])]
            picked = []
            for j in cand.tolist():
                if all(abs(int(idx[j]) - p) > 400 for p, _ in picked): picked.append((int(idx[j]), c))
                if len(picked) >= n: break
            out += picked
    else:
        for c in (1, 7, 5, 3):
            cand = torch.argsort(S[:, c]); picked = []
            for j in cand.tolist():
                if all(abs(int(idx[j]) - p) > 400 for p, _ in picked): picked.append((int(idx[j]), c))
                if len(picked) >= n: break
            out += picked
    return out
if mode in ("cands", "eval"):
    plan = tuple((g.split(":")[0], int(g.split(":")[1])) for g in os.environ["AFF_PLAN"].split(",")) if "AFF_PLAN" in os.environ else (("coinrun", 3), ("zelda", 2)) if mode == "cands" else (("coinrun", int(sys.argv[2]) if len(sys.argv) > 2 else 20),)
    for game, n in plan:
        c = dict(CFG[game]); c["w"] = os.environ.get(f"AFF_W_{game}", c["w"]); sim = DirectSim(game, c["name"], weights=c["w"], steps=6); aff = Affordance(game, tau=float(os.environ["AFF_TAU"]) if "AFF_TAU" in os.environ else None, group=os.environ.get("AFF_GROUP", "0") == "1"); SA = load_stara(c["stara"])
        X = load_frames(game); S_ = GAMES[game]["stride"]; L = sim.L; res = {}
        for k, (t0, code) in enumerate(scenes(game, n)):
            ix = torch.arange(t0 - (L - 1) * S_, t0 + 1, S_, device="cuda"); x = X[ix].permute(0, 3, 1, 2).float()[None] / 127.5 - 1.0
            hist = torch.cat([torch.full((1, 1), 4, device="cuda"), SA.codes(x[0, :-1], x[0, 1:])[None]], 1)
            for filt in (0, 1):
                sim.reset(x, hist); gen = torch.Generator(device="cuda").manual_seed(7 + k); frames = [x[0, -1]]; sent = []; sc = []
                for h in range(H):
                    a_ = torch.tensor([code], device="cuda")
                    g_, s_ = aff.filter(sim.ctx[:, -1], a_)
                    if filt: a_ = g_
                    sent.append(int(a_)); sc.append(float(s_)); frames.append(sim.step(a_, gen=gen)[0])
                res[f"{k}_{filt}"] = torch.stack(frames).half().cpu().numpy(); res[f"{k}_{filt}_sent"] = np.array(sent); res[f"{k}_{filt}_score"] = np.array(sc)
            for filt in (0, 1):   # penetration: STAR-A reads motion along the commanded horizontal direction in the generated video
                v = torch.from_numpy(res[f"{k}_{filt}"].astype(np.float32)).cuda(); gc = SA.codes(v[:-1], v[1:]).cpu().numpy()
                res[f"{k}_{filt}_moved"] = np.array(int(((gc // 3) == (code // 3)).sum() if code % 3 == 1 else ((gc % 3) == (code % 3)).sum()))   # horizontal codes: dx axis; vertical codes (3,5): dy axis
            res[f"{k}_meta"] = np.array([t0, code]); print(game, k, t0, DIRN[code], "scores(before):", np.round(res[f"{k}_0_score"], 2), "sent(after):", res[f"{k}_1_sent"], flush=True)
        tag = ("" if mode == "cands" else ("_eval" if os.environ.get("AFF_KIND", "wall") == "wall" else "_open")) + os.environ.get("AFF_TAG", "")
        np.savez_compressed(f"{ROOT}/eval/{game}/affordance_beforeafter{tag}.npz", **res)
        K = [int(k.split("_")[0]) for k in res if k.endswith("_meta")]
        mv = {f: np.array([int(res[f"{k}_{f}_moved"]) for k in K]) for f in (0, 1)}
        summ = dict(game=game, n_scenes=len(K), horizon=H, tau=float(aff.tau), criterion="penetrated = STAR-A reads commanded horizontal motion in >=3 of 12 generated steps",
                    penetration_rate_no_filter=float((mv[0] >= 3).mean()), penetration_rate_filter=float((mv[1] >= 3).mean()),
                    mean_moved_steps_no_filter=float(mv[0].mean()), mean_moved_steps_filter=float(mv[1].mean()),
                    blocked_input_frac_filter=float(np.mean([np.mean(res[f"{k}_1_sent"] == 4) for k in K])))
        json.dump(summ, open(f"{ROOT}/eval/{game}/affordance_penetration{tag}.json", "w"), indent=1); print(summ, flush=True)
else:
    FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if os.path.exists("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf") else f"{ROOT}/eval/zelda/video_campaign/NanumGothicBold.ttf"; f = lambda s: ImageFont.truetype(FONT, s); T = 256
    import imageio.v2 as imageio, os
    out = f"{ROOT}/videos/affordance"; os.makedirs(out, exist_ok=True)
    rgb = lambda v: (np.clip((np.transpose(v.astype(np.float32), (1, 2, 0)) + 1) * 127.5, 0, 255)).astype(np.uint8)
    pick = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"coinrun": [0, 1, 2, 3, 4, 5], "zelda": [0, 1, 2, 3, 4, 5, 6, 7]}
    for game, ks in pick.items():
        src = os.environ.get("AFF_SRC", ""); z = np.load(f"{ROOT}/eval/{game}/affordance_beforeafter{src}.npz"); tau = Affordance(game).tau
        for k in ks:
            if f"{k}_meta" not in z: continue
            t0, code = z[f"{k}_meta"]; ims = []
            for t in range(H + 1):
                im = Image.new("RGB", (2 * T, 372), "#101720"); d = ImageDraw.Draw(im)
                d.text((T, 8), f"{game} · 미학습 레벨 · 입력: {DIRN[int(code)]} {H}스텝 고정 · t={t:02d}/{H}", font=f(15), fill="#f0f4fa", anchor="mt")
                for col, (lab, colr) in enumerate((("Before: 필터 없음", "#f3bf79"), (f"After: Affordance filter (τ={tau:g})", "#82e3dc"))):
                    d.text((col * T + T // 2, 34), lab, font=f(15), fill=colr, anchor="mt")
                    im.paste(Image.fromarray(rgb(z[f"{k}_{col}"][t])).resize((T, T), Image.Resampling.NEAREST), (col * T, 60))
                    if t > 0:
                        s = int(z[f"{k}_{col}_sent"][t - 1]); sc = float(z[f"{k}_0_score"][t - 1] if col == 0 else z[f"{k}_1_score"][t - 1])
                        txt = f"STAR-D 입력: {DIRN[int(code)]}" if s != 4 else "STAR-D 입력: 정지 (차단)"
                        d.text((col * T + T // 2, 324), txt, font=f(14), fill="#ffd36b" if s != 4 else "#ff8a8a", anchor="mt")
                        d.text((col * T + T // 2, 346), f"affordance score {sc:.2f}", font=f(12), fill="#aebdd0", anchor="mt")
                ims.append(im)
            name = os.environ.get("AFF_PREFIX", "affordance") + f"_{game}_{k}"
            with imageio.get_writer(f"{out}/{name}.mp4", fps=4, codec="libx264", macro_block_size=1, quality=None, output_params=["-crf", "14", "-movflags", "+faststart"]) as w:
                for im in ims: w.append_data(np.asarray(im))
            fr = [im.quantize(colors=256, dither=Image.Dither.NONE) for im in ims]; fr[0].save(f"{out}/{name}.gif", save_all=True, append_images=fr[1:], duration=250, loop=0, disposal=2)
            # still: rows before/after, columns t=0,2,4,...,12
            ts = list(range(0, H + 1, 2)); g = Image.new("RGB", (130 + len(ts) * 130, 2 * 130 + 22), "#101720"); dd = ImageDraw.Draw(g)
            for j, t in enumerate(ts): dd.text((130 + j * 130 + 64, 4), f"t={t}", font=f(12), fill="#f0f4fa", anchor="mt")
            for r, lab in enumerate(("필터 없음", "Affordance")):
                dd.text((6, 22 + r * 130 + 58), lab, font=f(13), fill="#f3bf79" if r == 0 else "#82e3dc")
                for j, t in enumerate(ts): g.paste(Image.fromarray(rgb(z[f"{k}_{r}"][t])).resize((128, 128), Image.Resampling.NEAREST), (130 + j * 130, 22 + r * 130))
            g.save(f"{out}/{name}.png"); print("wrote", name)
