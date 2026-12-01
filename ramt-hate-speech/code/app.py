"""Live demo for a trained RAMT run.  Put this file and index.html inside RAMT's  code/  folder, then:

    pip install flask            # torch + transformers + the ramt package deps you already have
    python app.py --run /path/to/runs/main/M1_RAMT/seed42 --splits /path/to/tox-splits-v1
    python app.py --demo         # preview the UI with fake numbers, no model needed

--run    a run folder holding best.pt, config.json, thresholds.json  (only runs with save_ckpt=True have best.pt)
--splits optional; supplies max_words_W and max_subwords_L exactly as in training
"""
import argparse, json, os, numpy as np
from flask import Flask, request, jsonify, send_file

ap = argparse.ArgumentParser()
ap.add_argument("--run"); ap.add_argument("--splits"); ap.add_argument("--demo", action="store_true")
ap.add_argument("--port", type=int, default=5000)
args = ap.parse_args()

EXPL = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
HX = ["hatespeech", "offensive", "normal"]

if not args.demo:
    import torch
    from ramt.model import RAMT
    from ramt.data.datasets import load_tokenizer, _encode, collate
    from ramt.evaluate import predict, to_probs
    cfg = json.load(open(os.path.join(args.run, "config.json")))
    THR = json.load(open(os.path.join(args.run, "thresholds.json")))
    W, L = 0, 256
    if args.splits:
        W = int(json.load(open(os.path.join(args.splits, "data_stats.json")))["max_words_W"])
        p = os.path.join(args.splits, "subword_limit.json")
        if os.path.exists(p): L = int(json.load(open(p))["max_subwords_L"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(cfg["encoder"])
    model = RAMT(cfg["encoder"], cfg["tasks"], cfg.get("pooling", "task"), cfg.get("dropout", 0.1))
    sd = torch.load(os.path.join(args.run, "best.pt"), map_location="cpu")   # fp16 on disk -> back to fp32
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    model.to(device).eval()
    print("loaded", cfg["encoder"], "heads:", cfg["tasks"], "on", device)

def run_model(words):
    if args.demo:
        rng = np.random.RandomState(len(words)); a = rng.dirichlet(np.ones(len(words)) * .5)
        hot = any(w.lower().strip(".,!") in {"muslims", "hate", "kill", "idiot"} for w in words)
        pr = {"explicit": np.clip(rng.rand(6) * (.9 if hot else .2), 0, 1), "implicit": np.array([.8 if hot else .1]),
              "hx": np.array([.5, .3, .2]) if hot else np.array([.05, .1, .85])}
        return pr, {h: a for h in pr}, {"explicit": [.5] * 6, "implicit": .5, "hx_binary": .5}
    words = words[:W] if W else words
    (ids, wid), = _encode(tok, [words], L)
    items = [{"ids": ids, "wid": wid, "y": np.zeros(1, np.float32), "words": words}]
    out = predict(model, items, cfg["tasks"], device, tok.pad_token_id, 1, device == "cuda", want_attention=True)
    # Same scoring as evaluation: plain sigmoid / softmax, compared with the thresholds from thresholds.json
    pr = {h: to_probs(h, out[h]["logits"])[0] for h in cfg["tasks"]}
    att = {h: out[h]["attn_words"][0] for h in cfg["tasks"] if out[h]["attn_words"][0] is not None}
    thr = {"explicit": [THR["explicit"][l] for l in EXPL] if "explicit" in THR else None,
           "implicit": THR.get("implicit"), "hx_binary": THR.get("hx_binary")}
    return pr, att, thr, words

app = Flask(__name__)

@app.get("/")
def index(): return send_file("index.html")

@app.post("/analyze")
def analyze():
    text = (request.json.get("text") or "").strip()
    if not text: return jsonify(error="Type a sentence first."), 400
    words = text.split()                       # training used str.split(), so do the same
    res = run_model(words); pr, att, thr = res[:3]; words = res[3] if len(res) > 3 else words
    bars = []
    if "explicit" in pr:
        bars += [dict(key=l, name=l, head="explicit", score=float(pr["explicit"][i]), thr=float(thr["explicit"][i])) for i, l in enumerate(EXPL)]
    if "implicit" in pr:
        bars.append(dict(key="implicit_hate", name="implicit_hate", head="implicit", score=float(pr["implicit"][0]), thr=float(thr["implicit"])))
    hx = None
    if "hx" in pr:
        hx = dict(classes=HX, probs=[float(x) for x in pr["hx"]], harm=float(1 - pr["hx"][2]), thr=float(thr["hx_binary"]))
    return jsonify(words=words, bars=bars, hx=hx, attention={h: [float(x) for x in a] for h, a in att.items()})

if __name__ == "__main__": app.run(port=args.port)
