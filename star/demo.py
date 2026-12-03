"""Interactive keyboard demo of the final STAR-A + STAR-D world models (for the YouTube recording).
python -m star.demo --port 7860      (server: docker --network host; laptop: ssh -L 7860:localhost:7860 milab-v100)
Keys - CoinRun: <- left, -> right, space/up jump, Q left+jump, E right+jump, down wait.   Zelda: arrows move, space wait.
Every key press generates one frame; the "x4" buttons repeat an action for 4 frames. Optional: Official TinyWorlds side by side (CoinRun)."""
import argparse, time, numpy as np, torch, gradio as gr
import gradio_client.utils as _gcu   # gradio 4.44 + pydantic>=2.11: boolean JSON schemas crash the API-info builder
_orig_js2py = _gcu._json_schema_to_python_type
_gcu._json_schema_to_python_type = lambda schema, defs=None: "Any" if isinstance(schema, bool) else _orig_js2py(schema, defs)
_orig_get_type = _gcu.get_type
_gcu.get_type = lambda schema: "Any" if isinstance(schema, bool) else _orig_get_type(schema)
from star.common import ROOT, load_frames, Windows
from star.dworld import DirectSim
from star.stara import load_stara
from star.affordance import Affordance
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, default=7860); p.add_argument("--steps", type=int, default=6); p.add_argument("--cfg", type=float, default=1.0)
a = p.parse_args()
# STAR-A codes (FSQ 3x3, index 3*(h+1)+(v+1)); the camera follows the player, so the scene scrolls opposite to the button
GAMES = {
    "CoinRun": dict(game="coinrun", name="crAd", weights=f"{ROOT}/keep/crAd_ema_40000.pt", stara=f"{ROOT}/runs/multi/stara_cr_s0",
                    acts={"정지": 4, "왼쪽": 7, "오른쪽": 1, "점프": 5, "왼쪽+점프": 8, "오른쪽+점프": 2},
                    keys={"ArrowLeft": "왼쪽", "ArrowRight": "오른쪽", " ": "점프", "ArrowUp": "점프", "ArrowDown": "정지", "q": "왼쪽+점프", "e": "오른쪽+점프"},
                    official={"정지": 0, "왼쪽": 8, "오른쪽": 2, "점프": 4, "왼쪽+점프": 4, "오른쪽+점프": 4}),
    "Zelda": dict(game="zelda", name="zelda_direct", weights=f"{ROOT}/keep/zelda_direct_ema_15000.pt", stara=f"{ROOT}/runs/multi/stara_zelda_v2e_s0",
                  acts={"정지": 4, "왼쪽": 7, "오른쪽": 1, "위": 5, "아래": 3},
                  keys={"ArrowLeft": "왼쪽", "ArrowRight": "오른쪽", "ArrowUp": "위", "ArrowDown": "아래", " ": "정지"}, official=None)}
S = {}
def setup(g):
    if g in S: return S[g]
    c = GAMES[g]; sim = DirectSim(c["game"], c["name"], weights=c["weights"], steps=a.steps, cfg=a.cfg)
    X = load_frames(c["game"]); W = Windows(X, c["game"], sim.L); off = None
    if c["official"]:
        from star.sim import load_run, WorldSim
        R = f"{ROOT}/runs/{c['game']}"; off = WorldSim(*load_run(f"{R}/tok_causal_s0", f"{R}/lam_base_s0", f"{R}/dyn_causal_g0_s0"), rollout="pixel", gate=False)
    S[g] = dict(sim=sim, W=W, SA=load_stara(c["stara"]), aff=Affordance(c["game"]), off=off, t=0, frame=None, ofr=None); return S[g]
def img(f, scale=6):
    if f is None: return None
    x = ((f[0].clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).byte().cpu().numpy(); return np.kron(x, np.ones((scale, scale, 1), dtype=np.uint8))
def reset(g, show_off):
    s = setup(g); st = s["W"].sample("test", 1, torch.Generator(device="cuda").manual_seed(int(time.time() * 1000) % 2 ** 31))
    ctx = s["W"].get(st)                                                                         # [1,L,3,64,64], unseen test levels
    with torch.no_grad(): hist = s["SA"].codes(ctx[0, :-1], ctx[0, 1:])[None]                   # actions that produced the context
    f = s["sim"].reset(ctx, torch.cat([torch.full((1, 1), 4, device="cuda"), hist], 1)); s["t"] = 0; s["frame"] = f
    s["ofr"] = s["off"].reset(ctx[:, -2:]) if (s["off"] is not None and show_off) else None
    return img(f), img(s["ofr"]), f"**{g}** · 미학습 테스트 레벨 프레임 {int(st)}에서 시작 · 키: " + ", ".join(f"`{k.replace(' ', 'Space')}`={v}" for k, v in GAMES[g]["keys"].items())
def act(g, name, n, show_off, use_aff=True):
    s = setup(g)
    if s["frame"] is None: yield reset(g, show_off); return
    for _ in range(int(n)):
        code = GAMES[g]["acts"][name]; gate = ""
        g_, sc = s["aff"].filter(s["sim"].ctx[:, -1], code)            # affordance P(a|x_t)/P_prior(a) on the CURRENT frame
        if use_aff and int(g_) != code: code = int(g_); gate = f" → **차단(정지)** · affordance {float(sc):.2f} < τ {s['aff'].tau:g}"
        elif code != 4: gate = f" · affordance {float(sc):.2f}"
        t0 = time.time(); f = s["sim"].step(code); torch.cuda.synchronize(); dt = time.time() - t0; s["t"] += 1; s["frame"] = f; odt = None
        if s["ofr"] is not None and show_off:
            t1 = time.time(); s["ofr"] = s["off"].step(GAMES[g]["official"][name]); torch.cuda.synchronize(); odt = time.time() - t1
        msg = f"step {s['t']} · 입력 **{name}**{gate} · Ours {1000 * dt:.0f} ms ({a.steps} denoise steps)" + (f" · Official {1000 * odt:.0f} ms" if odt else "")
        yield img(f), img(s["ofr"]), msg
def key(g, k, show_off, use_aff):
    k = k.split("|")[0]; k = k.lower() if len(k) == 1 and k != " " else k; name = GAMES[g]["keys"].get(k)
    if name is None: yield gr.update(), gr.update(), gr.update(); return
    yield from act(g, name, 1, show_off, use_aff)
JS = """() => { document.addEventListener('keydown', (e) => {
  const ok = ['ArrowRight','ArrowLeft','ArrowUp','ArrowDown',' ','q','e','Q','E']; if (!ok.includes(e.key)) return;
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') && e.target.closest('#keybox') === null) return; e.preventDefault();
  const box = document.querySelector('#keybox textarea'); box.value = e.key + '|' + Date.now(); box.dispatchEvent(new Event('input', {bubbles:true}));
  document.querySelector('#keybtn').click(); }); }"""
with gr.Blocks(title="STAR-A + STAR-D world model", js=JS) as app:
    gr.Markdown("## STAR-A + STAR-D: 라벨 없이 영상만으로 배운 조작 가능한 월드 모델\n키 한 번 = 한 프레임 생성. 시작 장면은 학습에 쓰지 않은 레벨에서 고릅니다.")
    with gr.Row():
        game = gr.Dropdown(list(GAMES), value="CoinRun", label="게임"); show_off = gr.Checkbox(label="Official TinyWorlds 나란히 보기 (CoinRun)", value=True)
        use_aff = gr.Checkbox(label="Affordance collision filter (벽 방향 입력 → 정지)", value=True)
        rb = gr.Button("새 시작 장면", variant="primary")
    with gr.Row():
        ours = gr.Image(label="Ours (STAR-A + STAR-D)", height=400, width=400); offi = gr.Image(label="Official TinyWorlds (CoinRun 재학습)", height=400, width=400)
    info = gr.Markdown(); kb = gr.Textbox(elem_id="keybox", visible=False); kbtn = gr.Button("k", elem_id="keybtn", visible=False)
    gr.Markdown("**버튼** (×4 = 같은 입력 4프레임)")
    names = sorted({n for c in GAMES.values() for n in c["acts"]}, key=["정지", "왼쪽", "오른쪽", "위", "아래", "점프", "왼쪽+점프", "오른쪽+점프"].index)
    with gr.Row():
        for nm in names:
            with gr.Column(min_width=90):
                b1 = gr.Button(nm); b4 = gr.Button(f"{nm} ×4", size="sm")
            def mk(nm, n):
                def f(g, so, ua):
                    if nm not in GAMES[g]["acts"]: yield gr.update(), gr.update(), f"{g}에는 '{nm}' 입력이 없습니다"; return
                    yield from act(g, nm, n, so, ua)
                return f
            b1.click(mk(nm, 1), [game, show_off, use_aff], [ours, offi, info], trigger_mode="multiple"); b4.click(mk(nm, 4), [game, show_off, use_aff], [ours, offi, info], trigger_mode="multiple")
    rb.click(reset, [game, show_off], [ours, offi, info]); game.change(reset, [game, show_off], [ours, offi, info])
    kbtn.click(key, [game, kb, show_off, use_aff], [ours, offi, info], trigger_mode="multiple")   # queue every key press (one frame each)
    app.load(reset, [game, show_off], [ours, offi, info])
app.queue().launch(server_name="0.0.0.0", server_port=a.port, show_api=False)
