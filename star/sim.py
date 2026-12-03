"""Interactive world simulator shared by the demo and the video renderer."""
import json, torch
from star.models import Tokenizer, make_lam, GatedDynamics, maskgit, mv_canvas


def load_run(run_tok, run_lam, run_dyn, device="cuda"):
    tc = json.load(open(f"{run_tok}/config.json")); tok = Tokenizer(mode=tc["mode"]).to(device).eval(); tok.load_state_dict(torch.load(f"{run_tok}/best.pt", map_location=device))
    lam = make_lam().to(device).eval(); lam.load_state_dict(torch.load(f"{run_lam}/best.pt", map_location=device))
    dc = json.load(open(f"{run_dyn}/config.json")); dyn = GatedDynamics(conditioning_dim=lam.action_dim, gate=int(dc["gate"])).to(device).eval()
    dyn.load_state_dict(torch.load(f"{run_dyn}/best.pt", map_location=device))
    return tok, lam, dyn


class WorldSim:
    """state = last Hc frames (pixels) + their latents + last action latent. step(action_id) -> new frame."""
    def __init__(self, tok, lam, dyn, rollout="latent", gate=True, tau=0.5, steps=10, temp=0.5, seed=0, Hc=2):
        self.tok, self.lam, self.dyn = tok, lam, dyn; self.rollout, self.gate = rollout, gate and dyn.gate
        self.tau, self.steps, self.temp, self.Hc = tau, steps, temp, Hc
        self.gen = torch.Generator(device="cuda").manual_seed(seed)
    @torch.no_grad()
    def reset(self, ctx):                       # ctx [1,Hc,3,64,64] in [-1,1]
        self.frames = list(ctx.unbind(1)); self.lat = list(self.tok.i2l(self.tok.tokenize(ctx)).unbind(1))
        self.prev_act = self.lam.encode(ctx)[:, -1]; self.last_keep = None
        return self.frames[-1]
    @torch.no_grad()
    def step(self, action_id):
        tok, dyn, Hc = self.tok, self.dyn, self.Hc
        ctx = tok.i2l(tok.tokenize(torch.stack(self.frames[-Hc:], 1))) if self.rollout == "pixel" else torch.stack(self.lat[-Hc:], 1)
        a = self.lam.quantizer.get_latents_from_indices(torch.tensor([action_id], device="cuda"))
        cond = torch.stack([self.prev_act, a], 1)
        prev_idx = tok.quantizer.get_indices_from_latents(ctx[:, -1]); known = None; canvas = self.frames[-1]
        if self.gate:
            inp = torch.cat([ctx, dyn.mask_token.to(ctx.dtype).expand(1, 1, *ctx.shape[2:])], 1)
            ch = dyn.heads(inp, cond)[1][:, -1]
            if dyn.gate == 3:
                pr = ch.float().softmax(-1); known = pr[..., 0] < self.tau
                canvas, known = mv_canvas(self.frames[-1], pr[..., 1:].argmax(-1), known)
                prev_idx = tok.tokenize(canvas[:, None])[:, 0]
            else:
                known = torch.sigmoid(ch) < self.tau
        idx, nl, _, _ = maskgit(dyn, ctx, cond, tok.i2l, steps=self.steps, temp=self.temp, known_idx=prev_idx, known_mask=known, gen=self.gen)
        if self.rollout == "pixel" or tok.mode == "causal":
            src = torch.cat([ctx, nl[:, None]], 1) if self.rollout == "pixel" else torch.stack(self.lat[-(Hc - 1):] + [nl], 1)
            f = tok.decode(src)[:, -1]
        else:
            f = tok.decode(nl[:, None])[:, 0]
        if self.gate:
            km = known.reshape(1, 1, 16, 1, 16, 1).expand(1, 1, 16, 4, 16, 4).reshape(1, 1, 64, 64).float()
            f = km * canvas + (1 - km) * f; self.last_keep = known
        self.frames.append(f); self.lat.append(nl); self.prev_act = a
        return f
