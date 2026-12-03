import torch, json, sys
from star.common import load_frames, Windows
from star.models import Tokenizer, GatedDynamics, make_lam
dev="cuda"; X=load_frames("sonic"); W=Windows(X,"sonic",4)
run=sys.argv[1]; c=json.load(open(run+"/config.json"))
tc=json.load(open(c["tok"]+"/config.json")); tok=Tokenizer(mode=tc["mode"]).to(dev).eval(); tok.load_state_dict(torch.load(c["tok"]+"/best.pt",map_location=dev))
lam=make_lam().to(dev).eval(); lam.load_state_dict(torch.load(c["lam"]+"/best.pt",map_location=dev))
m=GatedDynamics(conditioning_dim=lam.action_dim,gate=c["gate"]).to(dev).eval(); m.load_state_dict(torch.load(run+"/best.pt",map_location=dev))
with torch.no_grad():
  for split in ["train","val"]:
    st=W.starts(split,512,4,dev); acc=cp=n=0; accc=accm=nc=0
    for k in range(0,len(st),64):
        x=W.get(st[k:k+64])[:,:3]; ind=tok.tokenize(x); lat=tok.i2l(ind); cond=lam.encode(x)
        inp=lat.clone(); inp[:,-1]=m.mask_token.to(inp.dtype); lg,_=m.heads(inp,cond); p=lg[:,-1].argmax(-1); tg=ind[:,-1]
        same=ind[:,-1]==ind[:,-2]
        acc+=float((p==tg).sum()); cp+=float(same.sum()); n+=tg.numel()
        accc+=float((p==tg)[same].sum()); nc+=float(same.sum()); accm+=float((p==ind[:,-2]).sum())
    print(split,"model_acc",round(acc/n,3),"copy_acc",round(cp/n,3),"acc_on_copyable",round(accc/nc,3),"pred==prev",round(accm/n,3),flush=True)
