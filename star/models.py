"""Model variants built on the official TinyWorlds modules (imported unchanged from /tw)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from einops import repeat
from models.video_tokenizer import VideoTokenizer
from models.latent_actions import LatentActionModel
from models.dynamics import DynamicsModel

ARCH = dict(frame_size=(64, 64), patch_size=4, embed_dim=128, num_heads=8, hidden_dim=256, num_blocks=4)
TOK = dict(latent_dim=6, num_bins=4)          # K = 4096 codes per 4x4 patch (official Sonic setting)


class Tokenizer(VideoTokenizer):
    """mode='causal': official spatio-temporal tokenizer (a frame's code depends on earlier frames in the window).
    mode='frame'  : identical weights/architecture, but every frame is encoded/decoded on its own (T folded into B),
                    so a frame's code no longer depends on its window position or history."""
    def __init__(self, mode="causal", **kw):
        super().__init__(**{**ARCH, **TOK, **kw}); self.mode = mode
    def _fold(self, fn, x):
        if self.mode == "causal": return fn(x)
        B, T = x.shape[:2]
        y = fn(x.reshape(B * T, 1, *x.shape[2:]))
        return y.reshape(B, T, *y.shape[2:])
    def encode(self, x):  return self._fold(self.encoder, x)                         # pre-quant [B,T,P,L]
    def decode(self, q):  return self._fold(self.decoder, q)
    def tokenize(self, x): return self.quantizer.get_indices_from_latents(self.quantizer(self.encode(x)))
    def detokenize(self, q): return self.decode(q)
    def i2l(self, i): return self.quantizer.get_latents_from_indices(i)
    def losses(self, x, rt_weight=0.0):
        z = self.encode(x); q = self.quantizer(z); xh = self.decode(q)
        out = {"recon": F.smooth_l1_loss(xh, x)}
        if rt_weight > 0:   # round-trip (idempotence) consistency: E(D(q)) should land on the same code q
            z2 = self.encode(xh)
            soft = self.quantizer.unscale_and_unshift(self.quantizer.scale_and_shift(torch.tanh(z2)))  # bounded, pre-rounding
            out["rt"] = F.mse_loss(soft, q.detach())
        out["loss"] = out["recon"] + rt_weight * out.get("rt", 0.0)
        return out, xh


def make_lam(n_actions=16):
    return LatentActionModel(n_actions=n_actions, **ARCH)


class GatedDynamics(DynamicsModel):
    """Official MaskGIT dynamics + optional per-patch change head (STAR change gate)."""
    def __init__(self, conditioning_dim, gate=False, **kw):
        super().__init__(conditioning_dim=conditioning_dim, **{**ARCH, **TOK, **kw})
        self.gate = gate
        if gate == 1:      # binary change gate
            self.change_head = nn.Sequential(nn.LayerNorm(ARCH["embed_dim"]), nn.Linear(ARCH["embed_dim"], 1))
        elif gate == 3:    # motion-vector gate: class 0 = regenerate, k>=1 = copy prev patch displaced by VECS[k-1]
            from star.mvlabels import K
            self.change_head = nn.Sequential(nn.LayerNorm(ARCH["embed_dim"]), nn.Linear(ARCH["embed_dim"], 1 + K))
        elif gate == 4:    # factorised MV gate: mode (regenerate / static / moved) + dy (13) + dx (13), |d| <= 6
            self.change_head = nn.Sequential(nn.LayerNorm(ARCH["embed_dim"]), nn.Linear(ARCH["embed_dim"], 3 + 13 + 13))

    def features(self, latents, conditioning):
        e = self.latent_embed(latents.float()) + self.pos_spatial_dec.to(latents.device)
        return self.transformer(e, conditioning=conditioning)

    def heads(self, latents, conditioning):
        h = self.features(latents, conditioning)
        logits = self.output_mlp(h)
        ch = None
        if self.gate == 1: ch = self.change_head(h).squeeze(-1)
        elif self.gate in (3, 4): ch = self.change_head(h)
        return logits, ch

    def train_step(self, latents, targets, conditioning, change_labels=None, gate_weight=1.0):
        """official masking regime (per-batch ratio U[0.5,1), one temporal anchor per patch) + optional gate BCE."""
        B, T, P, L = latents.shape
        dev = latents.device
        if getattr(self, "mask_mode", "official") == "matched":
            # inference-matched: clean past, target frame c masked at ratio U(0,1], future fully masked (no loss)
            c = torch.randint(1, T, (B,), device=dev)[:, None, None]
            tt = torch.arange(T, device=dev)[None, :, None]
            r = torch.rand(B, device=dev).clamp_min(1e-3)[:, None, None]
            m = (tt > c) | ((tt == c) & (torch.rand(B, T, P, device=dev) < r))
            lm = m & (tt == c)
        else:
            r = 0.5 + torch.rand((), device=dev) * 0.5
            m = torch.rand(B, T, P, device=dev) < r
            a = torch.randint(0, T, (B, P), device=dev)
            m[torch.arange(B)[:, None], a, torch.arange(P)[None]] = False
            lm = m
        x = torch.where(m[..., None], self.mask_token.expand(B, T, P, L).to(latents.dtype), latents)
        logits, ch = self.heads(x, conditioning)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(B, T, P)
        loss_ce = (ce * lm).sum() / lm.sum().clamp_min(1)
        out = {"ce": loss_ce, "loss": loss_ce}
        if self.gate == 1 and change_labels is not None:
            # change label for frame t (t>=1) = pixels of patch changed between t-1 and t; frame 0 has no label
            bce = F.binary_cross_entropy_with_logits(ch[:, 1:], change_labels, reduction="mean")
            out["gate"] = bce; out["loss"] = loss_ce + gate_weight * bce
        elif self.gate == 4 and change_labels is not None:
            from star.mvlabels import VECS
            V = torch.tensor([(0, 0)] + VECS, device=dev)                          # index = MV label (0 = regenerate)
            lab = change_labels; v = V[lab]                                         # [B,T-1,P,2]
            mode = torch.where(lab == 0, 0, torch.where(lab == 1, 1, 2))
            big = (v.abs() > 6).any(-1) & (mode == 2); mode = torch.where(big, torch.zeros_like(mode), mode)   # |d|>6 -> regenerate
            c = ch[:, 1:]; mw = torch.tensor([1.0, 1.0, getattr(self, "move_w", 3.0)], device=dev)
            l_mode = F.cross_entropy(c[..., :3].reshape(-1, 3), mode.reshape(-1), weight=mw)
            mv = mode == 2
            if mv.any():
                l_vec = F.cross_entropy(c[..., 3:16][mv], (v[..., 0][mv] + 6)) + F.cross_entropy(c[..., 16:29][mv], (v[..., 1][mv] + 6))
            else: l_vec = c.sum() * 0
            out["gate"] = l_mode + l_vec; out["gate_mode"] = l_mode; out["gate_vec"] = l_vec; out["loss"] = loss_ce + gate_weight * (l_mode + l_vec)
        elif self.gate == 3 and change_labels is not None:
            mv = F.cross_entropy(ch[:, 1:].reshape(-1, ch.shape[-1]), change_labels.reshape(-1))
            out["gate"] = mv; out["loss"] = loss_ce + gate_weight * mv
        return out


@torch.no_grad()
def maskgit(dyn, ctx_lat, cond, i2l, steps=10, temp=0.5, known_idx=None, known_mask=None, k=5.0, gen=None):
    """Vectorised MaskGIT decode of ONE next frame.
    ctx_lat [B,Tc,P,L]; known_idx/known_mask [B,P]: tokens fixed in advance (e.g. gated static patches).
    Returns (idx [B,P], latents [B,P,L], change_prob [B,P] or None, n_forward)."""
    B, Tc, P, L = ctx_lat.shape
    mask_tok = dyn.mask_token.to(ctx_lat.dtype).expand(B, 1, P, L)
    cur = mask_tok[:, 0].clone(); masked = torch.ones(B, P, dtype=torch.bool, device=ctx_lat.device)
    idx = torch.zeros(B, P, dtype=torch.long, device=ctx_lat.device)
    if known_mask is not None and known_mask.any():
        idx = torch.where(known_mask, known_idx, idx); cur = torch.where(known_mask[..., None], i2l(known_idx), cur); masked = ~known_mask
    n_init = masked.sum(1)                                           # per-sample number of tokens to generate
    change_prob = None; nf = 0
    for s in range(steps):
        if not masked.any(): break
        logits, ch = dyn.heads(torch.cat([ctx_lat, cur[:, None]], 1), cond); nf += 1
        if s == 0 and ch is not None and ch.dim() == 3: change_prob = torch.sigmoid(ch[:, -1])
        lg = logits[:, -1].float()
        probs = (lg / temp).softmax(-1) if temp > 0 else lg.softmax(-1)
        samp = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=gen).reshape(B, P) if temp > 0 else probs.argmax(-1)
        conf = probs.max(-1).values
        frac = 1.0 if s == steps - 1 else math.expm1(k * (s + 1) / steps) / math.expm1(k)
        target_done = torch.ceil(n_init.float() * frac).long()               # cumulative tokens done after this step
        done_now = n_init - masked.sum(1)
        n_new = (target_done - done_now).clamp_min(1)
        n_new = torch.minimum(n_new, masked.sum(1))
        score = torch.where(masked, conf, torch.full_like(conf, -1.0))
        order = score.argsort(1, descending=True)
        rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(P, device=order.device).expand(B, P))
        sel = (rank < n_new[:, None]) & masked
        idx = torch.where(sel, samp, idx); cur = torch.where(sel[..., None], i2l(samp), cur); masked = masked & ~sel
    return idx, cur, change_prob, nf


def lam_entropy_loss(lam, frames, ent_w=0.1, temp=0.1):
    """official LAM loss + MAGVIT-v2-style code-usage entropy term: E[H(p(code|z))] - H(E[p(code|z)]).
    p is a soft assignment of the bounded pre-quantisation action latent to the 16 FSQ grid points."""
    total, pred = lam(frames)
    z = lam.encoder(frames)                                                    # [B,T-1,A] pre-quant
    zb = lam.quantizer.unscale_and_unshift(lam.quantizer.scale_and_shift(torch.tanh(z)))   # bounded in [-1,1]
    codes = lam.quantizer.get_latents_from_indices(torch.arange(lam.quantizer.codebook_size, device=z.device))  # [K,A]
    d = ((zb.reshape(-1, zb.shape[-1])[:, None] - codes[None]) ** 2).sum(-1)    # [N,K]
    p = torch.softmax(-d / temp, -1)
    per = -(p * torch.log(p + 1e-8)).sum(-1).mean(); avg = p.mean(0); glob = -(avg * torch.log(avg + 1e-8)).sum()
    ent = per - glob
    return total + ent_w * ent, dict(lam_base=total.detach(), ent_per=per.detach(), ent_batch=glob.detach())



def mv_canvas(prev, vec_idx, copy_mask):
    """Build the copy canvas for the motion-vector gate.
    prev [b,3,64,64]; vec_idx [b,P] index into VECS (0-based); copy_mask [b,P] bool.
    returns canvas [b,3,64,64] (copied pixels where copy_mask, else prev) and a validity-corrected copy_mask."""
    from star.mvlabels import VECS
    V = torch.tensor(VECS, device=prev.device)                         # [K,2]
    b = prev.shape[0]; v = V[vec_idx]                                    # [b,P,2]
    dy = v[..., 0].reshape(b, 16, 1, 16, 1).expand(b, 16, 4, 16, 4).reshape(b, 64, 64)
    dx = v[..., 1].reshape(b, 16, 1, 16, 1).expand(b, 16, 4, 16, 4).reshape(b, 64, 64)
    ii = torch.arange(64, device=prev.device)[None, :, None] - dy; jj = torch.arange(64, device=prev.device)[None, None, :] - dx
    ok = ((ii >= 0) & (ii < 64) & (jj >= 0) & (jj < 64)).reshape(b, 16, 4, 16, 4).all(4).all(2).flatten(1)
    idx = (ii.clamp(0, 63) * 64 + jj.clamp(0, 63)).reshape(b, 1, 4096).expand(b, 3, 4096)
    canvas = prev.reshape(b, 3, 4096).gather(2, idx).reshape(b, 3, 64, 64)
    return canvas, copy_mask & ok
