s=open("models.py").read()
old='''        B, T, P, L = latents.shape
        r = 0.5 + torch.rand((), device=latents.device) * 0.5
        m = torch.rand(B, T, P, device=latents.device) < r
        a = torch.randint(0, T, (B, P), device=latents.device)
        m[torch.arange(B)[:, None], a, torch.arange(P)[None]] = False
        x = torch.where(m[..., None], self.mask_token.expand(B, T, P, L).to(latents.dtype), latents)
        logits, ch = self.heads(x, conditioning)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(B, T, P)
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1)'''
new='''        B, T, P, L = latents.shape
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
        loss_ce = (ce * lm).sum() / lm.sum().clamp_min(1)'''
assert s.count(old)==1; open("models.py","w").write(s.replace(old,new))
t=open("train.py").read()
o1='    model = GatedDynamics(conditioning_dim=lam.action_dim, gate=a.gate).cuda(); lr = a.lr or 5e-4'
assert t.count(o1)==1
t=t.replace(o1, o1+'\n    model.mask_mode = a.mask')
import re
lines=t.split("\n")
j=[k for k,l in enumerate(lines) if '"--accum"' in l][0]
indent=re.match(r"\s*",lines[j]).group(0)
lines.insert(j+1, indent+'p.add_argument("--mask", default="official", choices=["official","matched"])')
open("train.py","w").write("\n".join(lines))
print(lines[j]); print(lines[j+1])
