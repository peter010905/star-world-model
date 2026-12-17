"""STAR-M world state: explicit tile canvas + dead-reckoned pose (cumsum of the per-code mean motion D[code], D from TRAIN odometry).
Pose never depends on the generated frames, so it cannot drift with rendering errors and cannot deadlock (v4): the window always moves with the actions.
Cells already in the canvas are recalled exactly; unknown cells take the planner's prediction and are written (first write wins). Player cells: planner."""
import os

import torch
import torch.nn as nn


def __getattr__(name):
    """Resolve the optional STAR-M data only when a caller needs it."""
    if name not in {"MAPS", "CODES", "CEN"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        import star_m
        return getattr(star_m, name)
    except (ImportError, AttributeError, OSError) as exc:
        raise ImportError(
            f"Provide star_m.{name} on PYTHONPATH or pass {name.lower()}= explicitly "
            "to the canvas. The external star_m module is not bundled."
        ) from exc


_MOT = None
_MOT_KEY = None


def motion(codes8):
    """learned dead-reckoning (TRAIN odometry): camera motion of the current transition from the last 8 STAR-A codes, codes8[:, 0] = current."""
    global _MOT, _MOT_KEY
    dev = codes8.device
    path = os.environ.get("STAR_MOTION_MLP", "/r6/coinrun/motion_mlp8.pt")
    if _MOT is None or _MOT_KEY != (path, dev):
        model = nn.Sequential(nn.Embedding(10, 16), nn.Flatten(), nn.Linear(16 * 8, 128), nn.GELU(), nn.Linear(128, 2)).to(dev).eval()
        model.load_state_dict(torch.load(path, map_location=dev))
        _MOT, _MOT_KEY = model, (path, dev)
    with torch.no_grad(): return _MOT(codes8.long())


CH, CW = 160, 224; OY, OX = (CH - 16) // 2, (CW - 16) // 2


class Canvas:
    def __init__(s, B, device=None, cen=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if cen is None:
            cen = __getattr__("CEN")
        s.dev = torch.device(device)
        s.cen = torch.as_tensor(cen, dtype=torch.bool, device=s.dev)
        s.B = B
        s.M = torch.full((B, CH, CW), -1, dtype=torch.long, device=s.dev)
        s.cam = torch.zeros(B, 2, device=s.dev)
        s.ar = torch.arange(B, device=s.dev)[:, None, None]
        s.r16 = torch.arange(16, device=s.dev)
        s.T = torch.full((B, CH, CW), -10 ** 6, dtype=torch.long, device=s.dev)

    def idx(s, cam):
        """Clamp the 16x16 view to the canvas. Distinct out-of-bounds poses can overlap at an edge."""
        ty = (OY + torch.round(cam[:, 1] / 4)).long().clamp(0, CH - 16); tx = (OX + torch.round(cam[:, 0] / 4)).long().clamp(0, CW - 16)
        return s.ar.expand(-1, 16, 16), (ty[:, None] + s.r16)[:, :, None].expand(-1, -1, 16), (tx[:, None] + s.r16)[:, None, :].expand(-1, 16, -1)
    def write(s, cam, m):
        b, r, c = s.idx(cam); m = m.view(s.B, 16, 16); new = (s.M[b, r, c] < 0) & ~s.cen[None]; s.M[b[new], r[new], c[new]] = m[new]
    def read(s, cam, m_pred):
        b, r, c = s.idx(cam); w = s.M[b, r, c]; known = (w >= 0) & ~s.cen[None]; return torch.where(known, w, m_pred.view(s.B, 16, 16)).view(s.B, 256), known
    def read_reg(s, camq, m_pred, R=2, minknown=64, pen=0.02):
        """tile-space loop closure: the dead-reckoned pose camq is refined by registering the planner's prediction against the canvas
        (search +-R cells; score = agreement on known non-player cells, small penalty per cell of shift). The canvas then follows the planner's own
        scrolling (forward ~ no-memory) while recalled content stays rigid (revisits ~ exact). Returns (map, known, refined pose)."""
        best = torch.full((s.B,), -1e9, device=s.dev); bcam = camq.clone(); mp = m_pred.view(s.B, 16, 16)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                c = camq + torch.tensor([4.0 * dx, 4.0 * dy], device=s.dev); b, r, cc = s.idx(c); w = s.M[b, r, cc]; kn = (w >= 0) & ~s.cen[None]
                nk = kn.flatten(1).sum(1).float(); sc = ((w == mp) & kn).flatten(1).sum(1).float() / nk.clamp(min=1) - pen * (abs(dx) + abs(dy))
                sc = torch.where(nk >= minknown, sc, torch.full_like(sc, -1e8 if (dx or dy) else -1e7))
                upd = sc > best; best = torch.where(upd, sc, best); bcam = torch.where(upd[:, None], c, bcam)
        m, kn = s.read(bcam, m_pred); return m, kn, bcam
    def read_pv(s, cam, logits, tau):
        """memory proposes, planner verifies: a known canvas cell is recalled only if the planner gives that tile probability >= tau."""
        b, r, c = s.idx(cam); w = s.M[b, r, c].view(s.B, 256); kn = (w >= 0) & ~s.cen.view(1, 256); p = logits.float().softmax(-1)
        pw = torch.gather(p, 2, w.clamp(min=0)[..., None])[..., 0]; acc = kn & (pw >= tau)
        return torch.where(acc, w, logits.argmax(-1)), acc
    def lc_init(s):
        """per-cell write pose WP and max camera excursion EX since the write (pose-path loop-closure detector)."""
        s.WP = torch.zeros(s.B, CH, CW, 2, device=s.dev); s.EX = torch.zeros(s.B, CH, CW, device=s.dev); s.WP[:] = s._wp0[:, None, None] if hasattr(s, "_wp0") else 0
    def lc_step(s, cam):
        kn = s.M >= 0; d = (cam[:, None, None] - s.WP).norm(dim=-1); s.EX = torch.where(kn, torch.maximum(s.EX, d), s.EX)
    def read_lc(s, cam, m_pred, tau):
        """recall a known cell only after the camera went >= tau px farther from where the cell was written than it is now (it left and came back).
        Monotonic motion (no revisit) never recalls -> exactly the planner."""
        b, r, c = s.idx(cam); w = s.M[b, r, c]; d = (cam[:, None, None] - s.WP[b, r, c]).norm(dim=-1); back = (s.EX[b, r, c] - d) >= tau
        rec = (w >= 0) & back & ~s.cen[None]; return torch.where(rec, w, m_pred.view(s.B, 16, 16)).view(s.B, 256), rec
    def write_lc(s, cam, m):
        b, r, c = s.idx(cam); m = m.view(s.B, 16, 16); new = (s.M[b, r, c] < 0) & ~s.cen[None]
        s.M[b[new], r[new], c[new]] = m[new]; s.WP[b[new], r[new], c[new]] = cam[:, None, None].expand(-1, 16, 16, -1)[new]; s.EX[b[new], r[new], c[new]] = 0
    def read_rv(s, cam, m_pred, h, trev=8):
        """revisit recall: a cell is taken from the canvas only if it is known AND was last in view >= trev steps ago (re-entering region);
        cells seen recently (and new cells) keep the planner -> without revisits this is exactly the no-memory model."""
        b, r, c = s.idx(cam); w = s.M[b, r, c]; stale = (w >= 0) & ((h - s.T[b, r, c]) >= trev) & ~s.cen[None]
        return torch.where(stale, w, m_pred.view(s.B, 16, 16)).view(s.B, 256), stale
    def write_all(s, cam, m, h):
        """latest-seen content + timestamp for every non-player cell in view."""
        b, r, c = s.idx(cam); m = m.view(s.B, 16, 16); k = ~s.cen[None].expand(s.B, -1, -1); s.M[b[k], r[k], c[k]] = m[k]; s.T[b[k], r[k], c[k]] = h
    @staticmethod
    def init_observed(s0, D, P0, maps=None, codes=None, cen=None):
        """Place context maps oldest first at dead-reckoned offsets so newer observations win."""
        if maps is None:
            maps = __getattr__("MAPS")
        if codes is None:
            codes = __getattr__("CODES")
        B = len(s0)
        cv = Canvas(B, device=D.device, cen=cen)
        back = torch.zeros(B, 2, device=cv.dev)
        poses = [back.clone()]
        for o in range(1, P0 + 1):
            back = back - D[codes[s0 - o].clamp(max=8)]; poses.append(back.clone())
        cv.lc_init()
        for o in range(P0, -1, -1):   # oldest first so newer observations overwrite; timestamps -o (observed before the rollout)
            cv.write_all(poses[o], maps[s0 - o].long(), -o)
            b, r, c = cv.idx(poses[o]); k = ~cv.cen[None].expand(B, -1, -1); cv.WP[b[k], r[k], c[k]] = poses[o][:, None, None].expand(-1, 16, 16, -1)[k]
        return cv
