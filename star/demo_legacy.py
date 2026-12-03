"""Interactive side-by-side demo:  python -m star.demo --port 7860   (open via ssh -L 7860:localhost:7860)"""
import argparse, json, os, time, numpy as np, torch, gradio as gr
from star.common import ROOT, GAMES, load_frames, Windows
from star.sim import load_run, WorldSim
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, default=7860); p.add_argument("--games", default="sonic,zelda,picodoom,pong,pole")
p.add_argument("--seed", default="0"); a = p.parse_args()
S = {}
def setup(game):
    if game in S: return S[game]
    R = f"{ROOT}/runs/{game}"; lam = f"{R}/lam_base_s0"
    base = WorldSim(*load_run(f"{R}/tok_causal_s0", lam, f"{R}/dyn_causal_g0_s{a.seed}"), rollout="pixel", gate=False)
    star = WorldSim(*load_run(f"{R}/tok_star_s0", lam, f"{R}/dyn_star_g1_s{a.seed}"), rollout="latent", gate=True)
    X = load_frames(game); W = Windows(X, game, 2); atlas = json.load(open(f"{ROOT}/eval/{game}/action_atlas.json"))
    used = [r for r in atlas if r.get("count", 0) > 0]
    def best(key, sign):
        c = [r for r in used if (r[key] * sign) > 0.5]
        return max(c, key=lambda r: abs(r[key]))["action"] if c else None
    stay = min(used, key=lambda r: abs(r["mean_dx"]) + abs(r["mean_dy"]))["action"]
    keys = {"ArrowRight": best("mean_dx", -1), "ArrowLeft": best("mean_dx", +1), "ArrowUp": best("mean_dy", +1), "ArrowDown": best("mean_dy", -1), " ": stay}
    keys = {k: (v if v is not None else stay) for k, v in keys.items()}
    S[game] = dict(base=base, star=star, W=W, atlas=used, keys=keys, t=0); return S[game]
def img(f, keep=None, overlay=False):
    x = ((f[0].clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).byte().cpu().numpy()
    if overlay and keep is not None:
        m = (~keep[0]).reshape(16, 16).cpu().numpy().repeat(4, 0).repeat(4, 1)
        x = x.copy(); x[m] = (0.6 * x[m] + 0.4 * np.array([255, 40, 40])).astype(np.uint8)
    return np.kron(x, np.ones((5, 5, 1), dtype=np.uint8))
def reset(game, overlay):
    s = setup(game); lo, hi = s["W"].ranges["test"]; st = torch.randint(lo, hi, (1,), device="cuda")
    ctx = s["W"].get(st, 2); s["base"].reset(ctx); f = s["star"].reset(ctx); s["t"] = 0
    return img(f), img(f), f"{game}: test-split context @ frame {int(st)} | keys: {s['keys']}"
def act(game, aid, overlay):
    s = setup(game); t0 = time.time(); fb = s["base"].step(int(aid)); t1 = time.time(); fs = s["star"].step(int(aid)); t2 = time.time(); s["t"] += 1
    kf = float(s["star"].last_keep.float().mean()) if s["star"].last_keep is not None else 0
    return img(fb), img(fs, s["star"].last_keep, overlay), f"step {s['t']} | action {aid} | baseline {1000*(t1-t0):.0f} ms | STAR {1000*(t2-t1):.0f} ms | static patches reused {100*kf:.0f}%"
def key(game, k, overlay):
    s = setup(game); return act(game, s["keys"].get(k, s["keys"][" "]), overlay)
JS = """() => { document.addEventListener('keydown', (e) => {
  const k = e.key; if (!['ArrowRight','ArrowLeft','ArrowUp','ArrowDown',' '].includes(k)) return; e.preventDefault();
  const box = document.querySelector('#keybox textarea'); box.value = k + '|' + Date.now(); box.dispatchEvent(new Event('input', {bubbles:true}));
  document.querySelector('#keybtn').click(); }); }"""
with gr.Blocks(title="STAR world model demo", js=JS) as app:
    gr.Markdown("## STAR: Stable-Token Autoregressive Rollout — interactive demo\n방향키/스페이스로 조작. 왼쪽: 재학습한 공식 구조(causal tokenizer + pixel re-tokenization). 오른쪽: STAR (frame tokenizer + round-trip + latent rollout + change gate).")
    with gr.Row():
        game = gr.Dropdown(a.games.split(","), value=a.games.split(",")[0], label="game"); overlay = gr.Checkbox(label="show gate (red = regenerated patches)", value=True)
        rb = gr.Button("new context")
    with gr.Row():
        ib = gr.Image(label="Baseline", height=320, width=320); is_ = gr.Image(label="STAR (ours)", height=320, width=320)
    info = gr.Markdown(); kb = gr.Textbox(elem_id="keybox", visible=False); kbtn = gr.Button("k", elem_id="keybtn", visible=False)
    with gr.Row():
        btns = [gr.Button(f"a{i}") for i in range(16)]
    rb.click(reset, [game, overlay], [ib, is_, info])
    kbtn.click(lambda g, k, o: key(g, k.split("|")[0], o), [game, kb, overlay], [ib, is_, info])
    for i, b in enumerate(btns): b.click(lambda g, o, i=i: act(g, i, o), [game, overlay], [ib, is_, info])
app.launch(server_name="0.0.0.0", server_port=a.port)
