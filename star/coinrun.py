"""Procgen CoinRun data with ground-truth buttons (no ROM needed).
python -m star.coinrun --frames 200000
Writes data/coinrun_frames.h5 (frames [N,64,64,3] uint8), data/coinrun_actions.npy (action that produced frame i+1, semantic 0..5),
data/coinrun_epid.npy (episode id per frame; windows must not cross episodes).
Layout: frames from train levels 0-179 first (train 80% + val 10% of the file), test levels 180-199 last (10%)."""
import argparse, os, numpy as np, h5py
from procgen import ProcgenGym3Env
p = argparse.ArgumentParser(); p.add_argument("--frames", type=int, default=200000); p.add_argument("--num", type=int, default=64); p.add_argument("--seed", type=int, default=0); p.add_argument("--env", default="coinrun")
a = p.parse_args(); rng = np.random.default_rng(a.seed)
ROOT = os.environ.get("STAR_ROOT", "/p")
# semantic actions -> procgen combo index: noop, left, right, jump, right+jump, left+jump
if a.env == "coinrun" or a.env in ("jumper", "ninja"):   # platformers: noop, left, right, jump, right+jump, left+jump
    SEM = {0: 4, 1: 1, 2: 7, 3: 5, 4: 8, 5: 2}; NAMES = ["noop", "left", "right", "jump", "right+jump", "left+jump"]
    PROB = np.array([0.15, 0.13, 0.32, 0.10, 0.22, 0.08])
else:   # top-down / shooters: noop, left, right, up, down, fire(D)
    SEM = {0: 4, 1: 1, 2: 7, 3: 5, 4: 3, 5: 9}; NAMES = ["noop", "left", "right", "up", "down", "fire"]
    PROB = np.array([0.12, 0.2, 0.24, 0.2, 0.18, 0.06])


def collect(start_level, num_levels, n_frames):
    env = ProcgenGym3Env(num=a.num, env_name=a.env, num_levels=num_levels, start_level=start_level, distribution_mode="easy", rand_seed=int(rng.integers(1 << 30)))
    T = n_frames // a.num + 1
    F = np.zeros((a.num, T, 64, 64, 3), np.uint8); A = np.zeros((a.num, T), np.int8); E = np.zeros((a.num, T), np.int64)
    cur = rng.choice(6, a.num, p=PROB); left = rng.integers(4, 11, a.num); ep = np.arange(a.num) * 10 ** 6
    for t in range(T):
        _, obs, first = env.observe()
        ep = ep + first.astype(np.int64)
        F[:, t] = obs["rgb"]; E[:, t] = ep
        left -= 1; new = left <= 0
        cur = np.where(new, rng.choice(6, a.num, p=PROB), cur); left = np.where(new, rng.integers(4, 11, a.num), left)   # sticky actions: hold each button 4-10 frames
        A[:, t] = cur; env.act(np.array([SEM[int(c)] for c in cur]))
    # one contiguous stream per env; episode ids unique per env
    return F.reshape(-1, 64, 64, 3)[:n_frames], A.reshape(-1)[:n_frames], E.reshape(-1)[:n_frames]


n_test = a.frames // 10; n_train = a.frames - n_test
Ftr, Atr, Etr = collect(0, 180, n_train)
Fte, Ate, Ete = collect(180, 20, n_test)
F = np.concatenate([Ftr, Fte]); A = np.concatenate([Atr, Ate]); E = np.concatenate([Etr, Ete + 10 ** 9])
# A[i] = action taken at frame i (produces frame i+1); invalid across episode boundaries
with h5py.File(f"{ROOT}/data/{a.env}_frames.h5", "w") as f: f.create_dataset("frames", data=F, compression="lzf")
np.save(f"{ROOT}/data/{a.env}_actions.npy", A); np.save(f"{ROOT}/data/{a.env}_epid.npy", E)
ep_len = np.bincount(np.unique(E, return_inverse=True)[1])
print("frames", F.shape, "| action hist", dict(zip(NAMES, np.bincount(A, minlength=6).tolist())), "| episodes", len(ep_len), "mean len", ep_len.mean().round(1))
