import torch, json, sys
from star.common import load_frames, Windows
from star.models import Tokenizer, GatedDynamics, make_lam
dev = "cuda"
X = load_frames("sonic"); W = Windows(X, "sonic", 4)
def tok(d):
    c = json.load(open(f"{d}/config.json")); t = Tokenizer(mode=c["mode"]).to(dev).eval()
    t.load_state_dict(torch.load(f"{d}/best.pt", map_location=dev)); return t
g = torch.Generator(device="cpu").manual_seed(0)
for name in ["tok_causal_s0", "tok_frame_s0"]:
    t = tok("/p/runs/sonic/" + name)
    for split in ["train", "val"]:
        st = W.starts(split, 512, 4, dev) if hasattr(W, "starts") else None
        st = st[:512]
        same = n = 0; samepix = 0
        with torch.no_grad():
            for k in range(0, len(st), 64):
                x = W.get(st[k:k+64])[:, :3]; idx = t.tokenize(x)
                same += float((idx[:, 2] == idx[:, 1]).sum()); n += idx[:, 2].numel()
        print(name, split, "copy_acc", round(same / n, 3), "nwin", len(st), flush=True)
