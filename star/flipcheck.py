import torch, numpy as np
from star.common import load_frames, Windows
from star.stara import load_stara
HF = torch.tensor([6, 7, 8, 3, 4, 5, 0, 1, 2], device="cuda")
for g, run in (("coinrun", "/p/runs/multi/stara_cr_s0"), ("zelda", "/p/runs/multi/stara_zelda_v2e_s0")):
    m = load_stara(run); X = load_frames(g); W = Windows(X, g, 2); lo, hi = W.ranges["test"]
    st = torch.arange(lo, hi, 7, device="cuda"); c, cf = [], []
    with torch.no_grad():
        for k in range(0, len(st), 256):
            x = W.get(st[k:k+256]); c.append(m.codes(x[:, 0], x[:, 1])); cf.append(m.codes(x[:, 0].flip(-1), x[:, 1].flip(-1)))
    c, cf = torch.cat(c), torch.cat(cf); mov = c != 4
    print(g, "n", len(c), "codes(flip x) == HFLIP[codes(x)]: all %.3f moving %.3f" % ((cf == HF[c]).float().mean(), (cf[mov] == HF[c[mov]]).float().mean()),
          "| identity would give %.3f" % (cf == c).float().mean())
