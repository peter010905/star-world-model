"""Evaluate the Zelda checkpoints and export aligned rollout and control videos."""

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from models.dynamics import DynamicsModel
from models.video_tokenizer import VideoTokenizer
from star.common import GAMES, ROOT, lpips, ssim
from star.stara import load_stara


ROOT = Path(ROOT)
GAME = GAMES["zelda"]
STRIDE = GAME["stride"]
STAR_A = ROOT / "runs/multi/stara_zelda_v2e_s0"
MODELS = ("zelda_direct", "zelda_staraG8r")
CFG = (2.0, 2.25, 2.5)
SAMPLER_STEPS = (3, 6)
FPS = 4
TILE = 256
ACTION_NAMES = ("정지", "왼쪽", "오른쪽", "위", "아래")
# Zelda follows the centered character, so the background pans in the opposite direction.
TERRAIN_DIRECTIONS = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
OFFICIAL_DIR = ROOT / "ckpt_public/zelda"
OFFICIAL_TOK = OFFICIAL_DIR / "video_tokenizer_step_24000_2025_09_22_07_29_51.pth"
OFFICIAL_DYN = tuple(sorted(OFFICIAL_DIR.glob("dynamics_step_*.pth")))


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def clip_key(kind, i, cfg):
    return f"{kind}_{i}_cfg{cfg:g}"


def frames_to_tensor(rgb):
    return torch.from_numpy(rgb).movedim(-1, -3).cuda().float() / 127.5 - 1


def native_clip(h5_frames, t0, left, right):
    offsets = GAME["skip"] + t0 + STRIDE * np.arange(-left, right + 1)
    return h5_frames[offsets]


def choose_scenes(cache, flow, lo, hi, count):
    """Use evenly spaced windows with moderate/strong terrain motion, independent of predictions."""
    starts = np.arange(lo + 3 * STRIDE, hi - 16 * STRIDE, 12)
    motion = np.linalg.norm(flow[starts[:, None] + STRIDE * np.arange(16)], axis=-1)
    typical = np.median(motion, axis=1)
    valid = (np.quantile(motion, 0.9, axis=1) < 7.5) & (typical > 0.5)
    # Menus have a large mostly-white panel. Also avoid clips that cut abruptly.
    sample = cache[starts[:, None] + STRIDE * np.arange(0, 17, 4)].astype(np.int16)
    valid &= ((sample.min(axis=-1) > 220).mean(axis=(2, 3)).max(axis=1) < 0.25)
    valid &= np.abs(np.diff(sample.mean(axis=(2, 3)), axis=1)).max(axis=(1, 2)) < 38
    if not valid.any():
        raise ValueError("no continuous Zelda scenes with measurable motion")
    target = np.quantile(typical[valid], 0.70)
    chosen = []
    for block in np.array_split(np.arange(len(starts)), count):
        candidates = block[valid[block]]
        if not len(candidates):
            candidates = block
        # Prefer the middle of each temporal bin when several candidates have similar motion.
        cost = np.abs(typical[candidates] - target) + 0.5 * (
            np.abs(candidates - block.mean()) / len(block)
        )
        chosen.append(int(starts[candidates[np.argmin(cost)]]))
    return chosen


def sets(cache, flow):
    val, test = int(0.8 * len(cache)), int(0.9 * len(cache))
    val_starts = choose_scenes(cache, flow, val, test, 12)
    test_starts = choose_scenes(cache, flow, test, len(cache), 12)
    demos = [test_starts[i] for i in (1, 5, 9)]
    return val_starts, test_starts, demos


@torch.inference_mode()
def calibrate(cache, flow):
    """Assign the 9 latent codes to the 3x3 grid from validation terrain motion."""
    stara = load_stara(str(STAR_A))
    starts = np.arange(int(0.8 * len(cache)), int(0.9 * len(cache)) - STRIDE, STRIDE)
    codes = []
    for indices in np.array_split(starts, max(1, (len(starts) + 127) // 128)):
        prev = frames_to_tensor(cache[indices])
        nxt = frames_to_tensor(cache[indices + STRIDE])
        codes.append(stara.codes(prev, nxt).cpu().numpy())
    codes = np.concatenate(codes)
    displacement = flow[starts]
    signs = (displacement > 0.5).astype(int) - (displacement < -0.5).astype(int)
    observed = 3 * (signs[:, 1] + 1) + signs[:, 0] + 1
    hist = np.zeros((9, 9), dtype=int)
    np.add.at(hist, (codes, observed), 1)
    moving = np.array([i for i in range(9) if i != 4])
    counts = hist.sum(axis=1)
    rates = hist / np.maximum(1, counts[:, None])
    rows, cols = linear_sum_assignment(-rates[np.ix_(moving, moving)])
    grid = {str(moving[col]): int(moving[row]) for row, col in zip(rows, cols)}
    grid["4"] = 4
    probe_codes = [grid[str(int(3 * (dy + 1) + dx + 1))] for dx, dy in TERRAIN_DIRECTIONS]
    return {
        "probe_codes": probe_codes,
        "validation_counts": counts.tolist(),
        "validation_motion_histogram": hist.tolist(),
        "terrain_grid_code": grid,
        "mean_terrain_dxdy": {
            str(c): displacement[codes == c].mean(axis=0).tolist()
            for c in range(9) if counts[c]
        },
        "assigned_bin_fraction": {d: float(rates[c, int(d)]) for d, c in grid.items()},
    }


def load_official(cls, path):
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    config, weights = checkpoint["config"], checkpoint["model"]
    params = inspect.signature(cls.__init__).parameters
    args = {key: value for key, value in config.items() if key in params and value is not None}
    size = config["frame_size"]
    args["frame_size"] = (size, size)
    if cls is DynamicsModel:
        assert config.get("use_actions") is False, "expected unconditional public Zelda weights"
        args["conditioning_dim"] = next(
            (w.shape[1] for k, w in weights.items() if k.endswith("to_gamma_beta.1.weight")), None
        )
    model = cls(**args).cuda().eval()
    model.load_state_dict(weights, strict=True)
    return model


@torch.inference_mode()
def official_rollout(tok, dyn, context, horizon, seed):
    torch.manual_seed(seed)
    out = [context[:, -1]]
    for _ in range(horizon):
        ctx = tok.quantizer.get_latents_from_indices(tok.tokenize(context))
        lat = dyn.forward_inference(
            context_latents=ctx, prediction_horizon=1, num_steps=10,
            index_to_latents_fn=tok.quantizer.get_latents_from_indices,
            conditioning=None, temperature=0.5,
        )
        frame = tok.detokenize(lat)[:, -1:]
        context = torch.cat((context[:, 1:], frame), 1)
        out.append(frame[:, 0].clamp(-1, 1))
    return torch.stack(out, 1)[0].cpu().numpy()


def resize64(x):
    tensor = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    if tensor.shape[-1] != 64:
        return F.interpolate(tensor, (64, 64), mode="area")
    return tensor


def quality(rollouts, targets):
    def canonical(sequences):
        return torch.cat([resize64(sequence[1:]) for sequence in sequences]).clamp(-1, 1)

    pred, gt = canonical(rollouts), canonical(targets)
    mse = ((pred - gt) / 2).square().mean((1, 2, 3)).reshape(len(targets), -1)
    perceptual = [lpips(p, g) for p, g in zip(pred.split(64), gt.split(64))]
    perceptual = torch.cat(perceptual).reshape_as(mse)
    structural = [ssim(p, g) for p, g in zip(pred.split(64), gt.split(64))]

    def detail(z):
        # Absolute high-pass energy. Excess flags dot noise and streaks.
        return (z - F.avg_pool2d(z, 3, stride=1, padding=1, count_include_pad=False)).abs().mean()

    return {
        "lpips": float(perceptual.mean()),
        "pooled_psnr_db": float(-10 * mse.mean().clamp_min(1e-10).log10()),
        "ssim": float(torch.cat(structural).mean()),
        "excess_high_frequency": float((detail(pred) / detail(gt).clamp_min(1e-6) - 1).clamp_min(0)),
        "by_horizon": {
            t: {
                "lpips": float(perceptual[:, t - 1].mean()),
                "pooled_psnr_db": float(-10 * mse[:, t - 1].mean().clamp_min(1e-10).log10()),
            }
            for t in (1, 4, 8, 16)
        },
    }


def to_rgb(x):
    return np.moveaxis(np.rint(np.clip((x.astype(np.float32) + 1) * 127.5, 0, 255)).astype(np.uint8), -3, -1)


def control(clips):
    def terrain_motion(clip):
        gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in to_rgb(clip)]
        shifts = []
        for prev, nxt in zip(gray, gray[1:]):
            field = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 9, 3, 5, 1.1, 0)
            shifts.append(np.median(field[4:-4, 4:-4], axis=(0, 1)))
        return np.stack(shifts)

    shifts = np.stack([[terrain_motion(clip) for clip in probe] for probe in clips])
    moving = shifts[:, 1:]
    relative = moving - shifts[:, :1]
    direction = TERRAIN_DIRECTIONS[None, 1:, None, :]
    forward = (moving * direction).sum(axis=-1)
    relative_forward = (relative * direction).sum(axis=-1)
    cross = np.linalg.norm(moving - forward[..., None] * direction, axis=-1)
    correct = (forward > 0.5) & (relative_forward > 0.5) & (forward >= cross)
    return {
        "direction_accuracy": float(correct.mean()),
        "direction_accuracy_by_action": correct.mean(axis=(0, 2)).tolist(),
        "stay_drift_px_per_step": float(np.linalg.norm(shifts[:, 0], axis=-1).mean()),
        "mean_terrain_dxdy_by_action": shifts.mean(axis=(0, 2)).tolist(),
    }


def selection_score(appearance, actions):
    return (
        appearance["lpips"]
        + 0.12 * (1 - actions["direction_accuracy"])
        + 0.03 * min(actions["stay_drift_px_per_step"], 2)
        + 0.07 * min(appearance["excess_high_frequency"], 1)
    )


def star_clips(work, model, spec, step, label, steps=3):
    spec_path = work / f"{label}_{model}_spec.json"
    output = work / f"{label}_{model}.npz"
    write_json(spec_path, spec)
    subprocess.run([
        sys.executable, "-m", "star.diamond", "clips", "--game", "zelda", "--name", model,
        "--ckpt_step", str(step), "--steps", str(steps),
        "--clip_spec", str(spec_path), "--clip_out", str(output),
    ], check=True)
    return output


def official_candidates(work, h5_frames, val_starts, test_starts):
    """The public Zelda repo ships two dynamics snapshots. Pick on validation LPIPS."""
    if len(OFFICIAL_DYN) != 2:
        raise RuntimeError("expected the two public Zelda dynamics checkpoints")
    tok = load_official(VideoTokenizer, OFFICIAL_TOK)
    val_gt = [frames_to_tensor(native_clip(h5_frames, t, 0, 16)).cpu().numpy() for t in val_starts]
    baseline_metrics = {}
    for path in OFFICIAL_DYN:
        dyn = load_official(DynamicsModel, path)
        clips = [
            official_rollout(tok, dyn, frames_to_tensor(native_clip(h5_frames, t, 1, 0))[None], 16, 142 + j)
            for j, t in enumerate(val_starts)
        ]
        baseline_metrics[path.name] = quality(clips, val_gt)
        print(path.name, baseline_metrics[path.name], flush=True)
    chosen = min(OFFICIAL_DYN, key=lambda p: baseline_metrics[p.name]["lpips"])
    dyn = load_official(DynamicsModel, chosen)
    clips = {
        f"test_{i}": official_rollout(tok, dyn, frames_to_tensor(native_clip(h5_frames, t, 1, 0))[None], 16, 271 + i)
        for i, t in enumerate(test_starts)
    }
    write_json(work / "official.json", {
        "chosen": chosen.name,
        "video_tokenizer": OFFICIAL_TOK.name,
        "checkpoint_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (OFFICIAL_TOK, *OFFICIAL_DYN)},
        "conditioning": "none",
        "maskgit_steps": 10,
        "temperature": 0.5,
        "validation": baseline_metrics,
    })
    temp = work / "official.tmp.npz"
    np.savez_compressed(temp, **clips)
    temp.replace(work / "official.npz")


def font(work, size):
    return ImageFont.truetype(str(work / "NanumGothicBold.ttf"), size)


def centered(draw, point, text, face, fill):
    draw.text(point, text, font=face, fill=fill, anchor="mt")


def put_tile(surface, tile, column, y):
    pixels = Image.fromarray(tile)
    surface.paste(pixels.resize((TILE, TILE), Image.Resampling.NEAREST), (column * TILE, y))


def render_rollout(work, clips, cfg_by_model, steps_by_model):
    labels = ["Ground Truth", "Official TinyWorlds (Zelda)", "Ours (zelda_direct)", "Ours (zelda_staraG8r)"]
    details = ["Recorded frames", "Public checkpoint",
               *[f"CFG {cfg_by_model[m]:g} · {steps_by_model[m]} denoise steps" for m in MODELS]]
    colors = ["#d7dee8", "#f3bf79", "#82e3dc", "#82e3dc"]
    data = [to_rgb(clip) for clip in clips]
    face, small = font(work, 17), font(work, 13)
    for t in range(17):
        im = Image.new("RGB", (4 * TILE, 336), "#101720")
        draw = ImageDraw.Draw(im)
        centered(draw, (2 * TILE, 8), f"t={t:02d} / 16", face, "#f0f4fa")
        for col, (label, detail, color, clip) in enumerate(zip(labels, details, colors, data)):
            x = col * TILE
            draw.rectangle((x + 8, 32, x + TILE - 9, 33), fill=color)
            centered(draw, (x + TILE // 2, 42), label, face, color)
            centered(draw, (x + TILE // 2, 63), detail, small, "#aebdd0")
            put_tile(im, data[0][0] if t == 0 else clip[t], col, 80)
        yield im


def render_probe(work, official, ours, model, cfg, steps):
    off, ours = to_rgb(official), to_rgb(ours)
    face, small = font(work, 17), font(work, 14)
    for t in range(13):
        im = Image.new("RGB", (5 * TILE, 608), "#101720")
        draw = ImageDraw.Draw(im)
        draw.text((16, 7), f"t={t:02d} / 12", font=face, fill="#f0f4fa")
        for col, label in enumerate(ACTION_NAMES):
            centered(draw, (col * TILE + TILE // 2, 32), label, face, "#f0f4fa")
        draw.text((12, 56), "Official TinyWorlds (Zelda)  |  공개 모델에는 행동 입력 없음", font=small, fill="#f3bf79")
        draw.text((12, 334), f"Ours ({model})  |  CFG {cfg:g} · {steps} denoise steps", font=small, fill="#82e3dc")
        for col in range(5):
            put_tile(im, off[t], col, 74)
            put_tile(im, off[0] if t == 0 else ours[col, t], col, 352)
        yield im


def save_video(directory, name, images):
    images = list(images)
    mp4, gif = directory / f"{name}.mp4", directory / f"{name}.gif"
    if mp4.exists():
        mp4.unlink()
    with imageio.get_writer(mp4, fps=FPS, codec="libx264", macro_block_size=1,
                            quality=None, output_params=["-crf", "14", "-movflags", "+faststart"]) as writer:
        for im in images:
            writer.append_data(np.asarray(im))
    frames = [im.quantize(colors=256, dither=Image.Dither.NONE) for im in images]
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=1000 // FPS, loop=0, disposal=2, optimize=False)
    with Image.open(gif) as check:
        assert check.n_frames == len(images) and check.info["duration"] == 250
    with imageio.get_reader(mp4) as check:
        assert check.count_frames() == len(images) and check.get_meta_data()["fps"] == FPS
    print(f"verified {name}.mp4/.gif ({len(images)} frames at {FPS} fps)", flush=True)


def run(args):
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    cache = np.load(ROOT / "data/cache_zelda_64.npy", mmap_mode="r")
    with np.load(ROOT / "data/flowgt_zelda.npz") as data:
        flow = data["d"].astype(np.float32)
    val_starts, test_starts, demos = sets(cache, flow)
    probe_val = val_starts[2::3]
    # Preselect this open grass scene from GT alone, with room in all four directions.
    probe_test = 68553
    if probe_test not in test_starts:
        raise ValueError("the preselected Zelda probe frame is absent from the test split")
    with h5py.File(ROOT / "data" / GAME["h5"], "r") as f:
        gt = f["frames"]
        if args.mode == "official" or not (work / "official.npz").exists():
            official_candidates(work, gt, val_starts, test_starts)
        if args.mode == "official":
            return
        if args.mode == "all":
            actions = calibrate(cache, flow)
        else:
            actions = {"probe_codes": [4, 7, 1, 5, 3]}
            val_starts, probe_val, test_starts, demos = val_starts[:2], probe_val[:1], demos, demos
        probe_horizon = 12
        val_spec = {
            "rollout": dict(split="val", starts=val_starts, horizon=16, cfgs=CFG),
            "probe": dict(split="val", starts=probe_val, horizon=probe_horizon, cfgs=CFG),
            "probe_codes": actions["probe_codes"],
        }
        val_gt = [frames_to_tensor(native_clip(gt, t, 0, 16)).cpu().numpy() for t in val_starts]
        names = MODELS if args.mode == "all" else ("zelda_smoke_boundary",)
        sampler_steps = SAMPLER_STEPS if args.mode == "all" else (3,)
        scores = {}
        for model in names:
            scores[model] = []
            for steps in sampler_steps:
                with np.load(star_clips(work, model, val_spec, args.step, f"val_st{steps}", steps)) as pred:
                    for cfg in CFG:
                        rollouts = [pred[clip_key("rollout", i, cfg)][0] for i in range(len(val_starts))]
                        probes = [pred[clip_key("probe", i, cfg)] for i in range(len(probe_val))]
                        appearance, response = quality(rollouts, val_gt), control(probes)
                        result = dict(cfg=cfg, denoise_steps=steps, appearance=appearance,
                                      control=response, score=selection_score(appearance, response))
                        scores[model].append(result)
                        print(model, result, flush=True)
        if args.mode == "smoke":
            return
        selected = {m: min(scores[m], key=lambda candidate: candidate["score"]) for m in MODELS}
        cfg_by_model = {m: selected[m]["cfg"] for m in MODELS}
        steps_by_model = {m: selected[m]["denoise_steps"] for m in MODELS}
        chosen = min(MODELS, key=lambda m: selected[m]["score"])
        test_metrics, test_clips = {}, {}
        test_gt = [frames_to_tensor(native_clip(gt, t, 0, 16)).cpu().numpy() for t in test_starts]
        with np.load(work / "official.npz") as off:
            official = [off[f"test_{i}"] for i in range(len(test_starts))]
        test_metrics["official"] = quality(official, test_gt)
        for model, cfg in cfg_by_model.items():
            test_spec = {"rollout": dict(split="test", starts=test_starts, horizon=16, cfgs=[cfg]),
                         "probe_codes": actions["probe_codes"]}
            if model == chosen:
                test_spec["probe"] = dict(split="test", starts=[probe_test], horizon=probe_horizon, cfgs=[cfg])
            with np.load(star_clips(work, model, test_spec, args.step, "test", steps_by_model[model])) as pred:
                test_clips[model] = [pred[clip_key("rollout", i, cfg)][0] for i in range(len(test_starts))]
                test_metrics[model] = quality(test_clips[model], test_gt)
                if model == chosen:
                    best_probe = pred[clip_key("probe", 0, cfg)]
                    probe_metrics = control([best_probe])

        stage = work / "delivery_staging"
        stage.mkdir(exist_ok=True)
        for j, t in enumerate(demos):
            i = test_starts.index(t)
            rows = [test_gt[i], official[i], *[test_clips[model][i] for model in MODELS]]
            save_video(stage, f"zelda_cmp_rollout_{j}", render_rollout(work, rows, cfg_by_model, steps_by_model))
        off_probe = official[test_starts.index(probe_test)][:13]
        save_video(stage, "zelda_probe_actions",
                   render_probe(work, off_probe, best_probe, chosen, cfg_by_model[chosen], steps_by_model[chosen]))
        write_json(stage / "zelda_results.json", {
            "selected_model": chosen,
            "cfg_by_model": cfg_by_model,
            "denoise_steps_by_model": steps_by_model,
            "checkpoint_step": args.step,
            "official": read_json(work / "official.json"),
            "star_a_test_gates": read_json(STAR_A / "gates.json"),
            "models": {m: read_json(ROOT / f"runs/zelda/diam_{m}_s0/config.json") for m in MODELS},
            "action_calibration": actions,
            "action_labels": ACTION_NAMES,
            "validation_scores": scores,
            "selection_score": "LPIPS + .12*(1-dir_accuracy) + .03*min(stay_drift,2) + .07*min(excess_high_frequency,1)",
            "test_metrics": test_metrics,
            "test_probe": probe_metrics,
            "val_starts_cache": val_starts,
            "test_starts_cache": test_starts,
            "comparison_starts_h5": [t + GAME["skip"] for t in demos],
            "probe_start_h5": probe_test + GAME["skip"],
            "source_frame_stride": STRIDE,
            "frame_context": {"official": 2, "ours": 4},
            "fps": FPS,
            "tile_size": TILE,
            "native_sizes": {"ground_truth": 128, "official": 128, "ours": 64},
        })
        stage.rename(work / "delivery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("official", "all", "smoke"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--step", type=int, default=15000)
    run(parser.parse_args())
