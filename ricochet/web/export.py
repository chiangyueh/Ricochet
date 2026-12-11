import base64
import json
import os

import torch

WEB = os.path.dirname(__file__)


def export_html(cfg, out):
    ckpt = torch.load(cfg["weights"])
    model = {"config": ckpt["config"], "tensors": {
        name: {"shape": list(t.shape), "b64": base64.b64encode(t.numpy().astype("<f4").tobytes()).decode()}
        for name, t in ckpt["state_dict"].items()}}
    keys = ("walls", "robots", "target", "target_robot", "depth", "min_robots", "solution")
    hard = [{k: p[k] for k in keys} for p in json.load(open(f"{cfg['data']['dir']}/test_hard_puzzles.json"))]
    wasm = {n: base64.b64encode(open(f"{WEB}/vendor/{n}", "rb").read()).decode()
            for n in ("tfjs-backend-wasm.wasm", "tfjs-backend-wasm-simd.wasm")}
    read = lambda name: open(f"{WEB}/{name}", encoding="utf-8").read()

    html = read("template.html")
    for mark, text in {
        "__MODEL__": "const MODEL = " + json.dumps(model, separators=(",", ":")) + ";",
        "__PUZZLES__": "const HARD = " + json.dumps(hard, separators=(",", ":")) + ";",
        "__TF_JS__": read("vendor/tf.min.js"),
        "__TF_WASM_JS__": read("vendor/tf-backend-wasm.min.js"),
        "__WASM_B64__": "const WASM_B64 = " + json.dumps(wasm) + ";",
        "__GAME_JS__": read("game.js"),
        "__MODEL_JS__": read("model.js"),
    }.items():
        html = html.replace(mark, text)
    open(out, "w", encoding="utf-8").write(html)
