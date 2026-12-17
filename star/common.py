"""Shared data, split and metric utilities for the STAR world-model study."""
import os, json, math, time
import numpy as np, torch, torch.nn.functional as F

ROOT = os.environ.get("STAR_ROOT", "/p")
# stride follows the official loaders (60 // fps): pong/sonic/pole/zelda fps=15 -> 4, picodoom fps=30 -> 2
GAMES = {
    "sonic":    dict(h5="sonic_frames.h5", stride=4, skip=100),
    "zelda":    dict(h5="zelda_frames.h5", stride=4, skip=1000),
    "picodoom": dict(h5="picodoom_frames.h5", stride=2, skip=300),
    "pong":     dict(h5="pong_frames.h5", stride=4, skip=0),
    "pole":     dict(h5="pole_position_frames.h5", stride=4, skip=0),
    "coinrun":  dict(h5="coinrun_frames.h5", stride=1, skip=0),
    "jumper":   dict(h5="jumper_frames.h5", stride=1, skip=0),
    "ninja":    dict(h5="ninja_frames.h5", stride=1, skip=0),
    "starpilot": dict(h5="starpilot_frames.h5", stride=1, skip=0),
    "bigfish":  dict(h5="bigfish_frames.h5", stride=1, skip=0),
    "maze":     dict(h5="maze_frames.h5", stride=1, skip=0),
}
SPLIT = (0.8, 0.1, 0.1)
for _game in "bossfight caveflyer chaser climber dodgeball fruitbot heist leaper miner plunder".split():
    GAMES[_game] = dict(h5=f"{_game}_frames.h5", stride=1, skip=0)


def load_frames(game, device="cuda"):
    """uint8 [N,64,64,3] on device; zelda (128px) is area-resized to 64 once and cached."""
    cache = f"{ROOT}/data/cache_{game}_64.npy"
    if os.path.exists(cache):
        arr = np.load(cache, mmap_mode="r")
    else:
        import h5py
        with h5py.File(f"{ROOT}/data/{GAMES[game]['h5']}", "r") as f:
            arr = f["frames"][GAMES[game]["skip"]:]
        if arr.shape[1] != 64:
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).float()
            out = []
            for i in range(0, len(t), 4096):
                out.append(F.interpolate(t[i:i+4096], size=(64, 64), mode="area").round().clamp(0, 255).byte())
            arr = torch.cat(out).permute(0, 2, 3, 1).numpy()
        np.save(cache + ".tmp.npy", np.ascontiguousarray(arr)); os.replace(cache + ".tmp.npy", cache)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


def split_boundaries(game, length):
    """The fitting pool and its diagnostic slice both precede the explicit holdout."""
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    if length <= 0:
        raise ValueError(f"length must be positive: {length}")
    h5_path = f"{ROOT}/data/{GAMES[game]['h5']}"
    boundary = None
    if os.path.exists(h5_path):
        import h5py
        with h5py.File(h5_path, "r") as h5:
            boundary = h5.attrs.get("test_start_frame")
    if boundary is None:
        return int(.8 * length), int(.9 * length), int(.8 * length)
    boundary = int(boundary) - GAMES[game]["skip"]
    if not 0 < boundary < length:
        raise ValueError(f"invalid test boundary: {game} {boundary}/{length}")
    return int(.9 * boundary), boundary, boundary


def episode_ids(game, length):
    """Use saved terminal flags as the authoritative boundary record when present."""
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    base = f"{ROOT}/data/{game}"
    skip = GAMES[game]["skip"]
    if os.path.exists(base + "_dones.npy"):
        done = np.load(base + "_dones.npy")[skip:skip + length]
        if len(done) != length:
            raise ValueError(f"{game}: incorrect dones length")
        return np.concatenate(([0], np.cumsum(done[:-1], dtype=np.int64)))
    if os.path.exists(base + "_epid.npy"):
        epid = np.load(base + "_epid.npy")[skip:skip + length]
        if len(epid) != length:
            raise ValueError(f"{game}: incorrect epid length")
        return epid
    return None


def cutfree_windows(W, thr_mean=25, thr_abs=60):
    """Drop windows that straddle a scene cut (games without episode ids). A cut is a consecutive pair at raw stride s whose
    mean-brightness change >= thr_mean or mean |diff| >= thr_abs (uint8)."""
    X, s, T = W.X, W.s, W.T; N = len(X); cut = torch.zeros(N, dtype=torch.bool, device=X.device)
    for i in range(0, N - s, 4096):
        j = min(i + 4096, N - s); a = X[i:j].float(); b = X[i + s:j + s].float()
        cut[i:j] = ((a.mean((1, 2, 3)) - b.mean((1, 2, 3))).abs() >= thr_mean) | ((a - b).abs().mean((1, 2, 3)) >= thr_abs)
    span = s * (T - 1); c = torch.cumsum(torch.cat([torch.zeros(1, device=X.device), cut.float()]), 0)
    v = torch.zeros(N, dtype=torch.bool, device=X.device); idx = torch.arange(0, N - span, device=X.device)
    v[idx] = (c[idx + span] - c[idx]) == 0
    if W.valid is not None: v &= W.valid
    W.valid = v; W.vidx = {k: torch.nonzero(v[lo:hi]).flatten() + lo for k, (lo, hi) in W.ranges.items()}
    return float(cut[:N - s].float().mean()), {k: (len(W.vidx[k]), hi - lo) for k, (lo, hi) in W.ranges.items()}


class Windows:
    """Windows stay inside each range. Explicit holdouts use a diagnostic slice of the fitting pool."""
    def __init__(self, X, game, T):
        N = len(X)
        a, b, train_end = split_boundaries(game, N)
        self.X, self.T, self.s = X, T, GAMES[game]["stride"]
        span = self.s * (T - 1)
        self.ranges = {"train": (0, train_end - span), "val": (a, b - span), "test": (b, N - span)}
        self.valid = None
        ep = episode_ids(game, N)
        if ep is not None:   # a window must not cross an episode boundary
            E = torch.from_numpy(ep).to(X.device)
            v = torch.zeros(N, dtype=torch.bool, device=X.device); v[:N - span] = E[:N - span] == E[span:]
            self.valid = v; self.vidx = {k: torch.nonzero(v[lo:hi]).flatten() + lo for k, (lo, hi) in self.ranges.items()}

    def starts(self, split, n=None, spacing=None, device="cuda"):
        lo, hi = self.ranges[split]
        if spacing is None:
            idx = torch.arange(lo, hi, device=device)
        else:
            idx = torch.arange(lo, hi, spacing, device=device)
        if self.valid is not None:   # snap to valid (episode-internal) windows
            v = self.vidx[split].to(device); j = torch.searchsorted(v, idx).clamp(max=len(v) - 1); idx = torch.unique(v[j])
        return idx if n is None else idx[:n]

    def sample(self, split, B, gen=None):
        lo, hi = self.ranges[split]
        if self.valid is not None:
            v = self.vidx[split]; return v[torch.randint(0, len(v), (B,), device=self.X.device, generator=gen)]
        return torch.randint(lo, hi, (B,), device=self.X.device, generator=gen)

    def get(self, starts, T=None):
        T = T or self.T
        ix = starts[:, None] + self.s * torch.arange(T, device=starts.device)[None]
        return self.X[ix].permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0   # [B,T,3,64,64] in [-1,1]


def to01(x):
    return ((x.clamp(-1, 1) + 1) / 2)


def psnr(a, b):
    """per-image PSNR on uint8-rounded frames; a,b [...,3,H,W] in [-1,1]."""
    a = (to01(a) * 255).round() / 255; b = (to01(b) * 255).round() / 255
    mse = (a - b).pow(2).flatten(-3).mean(-1).clamp_min(1e-10)
    return -10 * torch.log10(mse)


_g = None
def ssim(a, b):
    global _g
    a, b = to01(a), to01(b); sh = a.shape; a = a.reshape(-1, *sh[-3:]); b = b.reshape(-1, *sh[-3:])
    if _g is None or _g.device != a.device:
        x = torch.arange(11, device=a.device) - 5; g = torch.exp(-x.float() ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
        _g = (g[:, None] * g[None]).expand(3, 1, 11, 11).contiguous()
    f = lambda z: F.conv2d(z, _g, groups=3)
    mx, my = f(a), f(b); vx = f(a * a) - mx ** 2; vy = f(b * b) - my ** 2; vxy = f(a * b) - mx * my
    s = ((2 * mx * my + 1e-4) * (2 * vxy + 9e-4)) / ((mx ** 2 + my ** 2 + 1e-4) * (vx + vy + 9e-4))
    return s.flatten(1).mean(1).reshape(sh[:-3])


_lp = None
def lpips(a, b):
    global _lp
    if _lp is None:
        import lpips as L
        _lp = L.LPIPS(net="alex", verbose=False).to(a.device).eval()
        for p in _lp.parameters(): p.requires_grad_(False)
    sh = a.shape
    with torch.no_grad():
        return _lp(a.reshape(-1, *sh[-3:]).clamp(-1, 1), b.reshape(-1, *sh[-3:]).clamp(-1, 1)).flatten().reshape(sh[:-3])


def patch_change(x_prev, x_next, patch=4, thr=2 / 127.5):
    """1 if any pixel in the patch changes by more than thr. x: [...,3,64,64] -> [..., P]."""
    d = (x_next - x_prev).abs().amax(-3)                       # [...,64,64]
    sh = d.shape[:-2]; H = d.shape[-1] // patch
    d = d.reshape(*sh, H, patch, H, patch).amax((-3, -1))      # [...,H,H]
    return (d > thr).flatten(-2).float()


class JsonLog:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.f = open(path, "a")
    def __call__(self, **kw):
        kw["time"] = round(time.time(), 1); self.f.write(json.dumps(kw) + "\n"); self.f.flush(); print(kw, flush=True)


def seed_all(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


MAXS = 12   # max global shift (pixels at 64x64) predicted by the motion head -> 25 classes per axis


def global_shift(x0, x1, maxs=MAXS):
    """integer (dy, dx) such that warp(x0, dy, dx) ~= x1 (phase correlation on grayscale). x: [B,3,H,W]."""
    g0 = x0.float().mean(1); g1 = x1.float().mean(1)
    F0 = torch.fft.fft2(g0 - g0.mean((1, 2), keepdim=True)); F1 = torch.fft.fft2(g1 - g1.mean((1, 2), keepdim=True))
    R = F1 * F0.conj(); R = R / R.abs().clamp_min(1e-6); r = torch.fft.ifft2(R).real
    H, W = r.shape[-2:]; k = r.flatten(1).argmax(1); dy, dx = k // W, k % W
    dy = torch.where(dy > H // 2, dy - H, dy); dx = torch.where(dx > W // 2, dx - W, dx)
    return dy.clamp(-maxs, maxs), dx.clamp(-maxs, maxs)


def warp(x, dy, dx):
    """per-sample integer translation with invalid border: out[i,j] = x[i-dy, j-dx]. returns (out, valid[B,H,W])."""
    B, C, H, W = x.shape
    ii = torch.arange(H, device=x.device)[None, :, None] - dy[:, None, None]
    jj = torch.arange(W, device=x.device)[None, None, :] - dx[:, None, None]
    valid = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    ii, jj = ii.clamp(0, H - 1).expand(B, H, W), jj.clamp(0, W - 1).expand(B, H, W)
    idx = (ii * W + jj).reshape(B, 1, H * W).expand(B, C, H * W)
    out = x.reshape(B, C, H * W).gather(2, idx).reshape(B, C, H, W)
    return out, valid


def patch_valid(valid, patch=4):
    B, H, W = valid.shape
    return valid.reshape(B, H // patch, patch, W // patch, patch).all(4).all(2).flatten(1)   # [B,P] fully valid patches
