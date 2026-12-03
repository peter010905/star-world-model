"""Audit of the PUBLIC TinyWorlds checkpoints (all games), using each checkpoint's own saved config."""
import glob, json, inspect, os, math, numpy as np, torch, h5py
from models.video_tokenizer import VideoTokenizer
from models.latent_actions import LatentActionModel
from models.dynamics import DynamicsModel
from star.common import ROOT, GAMES, psnr, ssim
torch.manual_seed(0)
H5 = {"sonic": "sonic_frames.h5", "zelda": "zelda_frames.h5", "picodoom": "picodoom_frames.h5", "pong": "pong_frames.h5",
      "pole_position": "pole_position_frames.h5", "picodoom_mini": "picodoom_frames.h5"}
STRIDE = {"sonic": 4, "zelda": 4, "picodoom": 2, "picodoom_mini": 2, "pong": 4, "pole_position": 4}
def build(cls, f, **extra):
    c = torch.load(f, map_location="cpu", weights_only=False); cfg = c["config"]; sig = inspect.signature(cls.__init__).parameters
    kw = {k: cfg[k] for k in sig if k in cfg and cfg[k] is not None}; kw["frame_size"] = (cfg["frame_size"],) * 2; kw.update(extra)
    m = cls(**{k: v for k, v in kw.items() if k in sig}); r = m.load_state_dict(c["model"], strict=True)
    return m.cuda().eval(), cfg
rows = []
for game in ["sonic", "zelda", "picodoom", "pong", "pole_position", "picodoom_mini"]:
    D = f"{ROOT}/ckpt_public/{game}"
    tf = glob.glob(f"{D}/*video_tokenizer*.pth")[0]; lf = glob.glob(f"{D}/*latent_actions*.pth"); dfs = sorted(glob.glob(f"{D}/*dynamics*.pth"), key=lambda s: int(s.split("step_")[1].split("_")[0]))
    vt, tcfg = build(VideoTokenizer, tf)
    for df in dfs:
        dcfg = torch.load(df, map_location="cpu", weights_only=False)["config"]
        sd = torch.load(df, map_location="cpu", weights_only=False)["model"]
        cond_dim = next((v.shape[1] for k, v in sd.items() if k.endswith("to_gamma_beta.1.weight")), None)
        dyn, _ = build(DynamicsModel, df, conditioning_dim=cond_dim)
        lam = None
        if lf and cond_dim is not None:
            lam, lcfg = build(LatentActionModel, lf[0])
            if lam.action_dim != cond_dim: lam = None
        fs = tcfg["frame_size"]
        with h5py.File(f"{ROOT}/data/{H5[game]}", "r") as f:
            X = f["frames"]; N = len(X); s = STRIDE[game]
            idx = np.linspace(int(0.05 * N), N - 4 * s - 1, 96).astype(int)
            fr = np.stack([X[i:i + 3 * s:s] for i in idx])
        x = torch.from_numpy(fr).cuda().permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        if x.shape[-1] != fs: x = torch.nn.functional.interpolate(x.flatten(0, 1), size=(fs, fs), mode="area").reshape(x.shape[0], 3, 3, fs, fs)
        r = {"game": game, "dynamics_ckpt": os.path.basename(df), "frame_size": fs, "codebook": vt.codebook_size,
             "dyn_use_actions": dcfg.get("use_actions"), "dyn_preload_ratio": dcfg.get("preload_ratio"),
             "dyn_lr": dcfg.get("learning_rate"), "dyn_steps_saved": int(df.split("step_")[1].split("_")[0]), "dyn_n_updates_cfg": dcfg.get("n_updates"),
             "tok_matches_published": os.path.basename(str(dcfg.get("video_tokenizer_path"))).replace(".pth", "") == os.path.basename(tf).replace(".pth", "").replace(game + "_", "") or os.path.basename(str(dcfg.get("video_tokenizer_path"))).replace(".pth", "") in os.path.basename(tf),
             "lam_matches_published": bool(lf) and os.path.basename(str(dcfg.get("latent_actions_path"))).replace(".pth", "") in os.path.basename(lf[0]),
             "dyn_tok_path": dcfg.get("video_tokenizer_path"), "dyn_lam_path": dcfg.get("latent_actions_path")}
        with torch.no_grad():
            ind = vt.tokenize(x[:, :2]); rec = vt.detokenize(vt.quantizer.get_latents_from_indices(ind))
            r["rec_psnr"] = float(psnr(rec, x[:, :2]).mean()); r["copy_psnr"] = float(psnr(x[:, 1], x[:, 2]).clamp_max(60).mean())
            i1 = vt.tokenize(x[:, :1]); r["roundtrip"] = float((vt.tokenize(vt.detokenize(vt.quantizer.get_latents_from_indices(i1))) == i1).float().mean())
            r["position"] = float((vt.tokenize(x[:, 1:3])[:, 0] == vt.tokenize(x[:, 0:2])[:, 1]).float().mean())
            ind3 = vt.tokenize(x); lat = vt.quantizer.get_latents_from_indices(ind3)
            if lam is not None:
                lfs = lcfg["frame_size"]; xl = x if lfs == fs else torch.nn.functional.interpolate(x.flatten(0, 1), size=(lfs, lfs), mode="area").reshape(x.shape[0], 3, 3, lfs, lfs)
                cond = lam.encode(xl); r["lam_frame_size"] = lfs
            else:
                cond = None
            inp = lat.clone(); inp[:, -1] = dyn.mask_token
            lg = dyn(inp, training=False, conditioning=cond)[0][:, -1].float(); lp = lg.log_softmax(-1); tg = ind3[:, -1]
            r["tf_nll"] = float(-lp.gather(-1, tg[..., None]).mean()); r["uniform_nll"] = math.log(lg.shape[-1])
            r["tf_acc"] = float((lg.argmax(-1) == tg).float().mean()); r["tf_conf"] = float(lp.max(-1).values.exp().mean())
            r["copy_token_acc"] = float((ind3[:, 1] == ind3[:, 2]).float().mean())
            r["logit_absmax"] = float(lg.abs().max())
            dyn.train(); torch.manual_seed(1); _, _, tl = dyn(lat, training=True, conditioning=cond, targets=ind3); dyn.eval()
            r["official_train_loss"] = float(tl); r["lam_used"] = lam is not None
        print(json.dumps(r), flush=True); rows.append(r)
os.makedirs(f"{ROOT}/eval/audit", exist_ok=True); json.dump(rows, open(f"{ROOT}/eval/audit/public_audit.json", "w"), indent=1)
