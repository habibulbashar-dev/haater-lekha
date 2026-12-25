"""Fold batch normalisation into the convolutions, store weights as single bytes, write docs/data/<script>.js."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from model import network

HERE = Path(__file__).parent


def layers(state):
    net = network(len(list(state.values())[-1])); net.load_state_dict(state); mods, out = list(net), []
    for i, m in enumerate(mods):
        if isinstance(m, torch.nn.Conv2d):
            b = mods[i + 1]; g = b.weight / torch.sqrt(b.running_var + b.eps)
            out.append(("conv", (m.weight * g[:, None, None, None]).detach().numpy(), (b.bias - b.running_mean * g).detach().numpy()))
        if isinstance(m, torch.nn.Linear):
            out.append(("dense", m.weight.detach().numpy(), m.bias.detach().numpy()))
    return out


def pack(name, state, classes, results, X, y, credit):
    """One file for the page: the network, its test results and a few pictures of real writing."""
    W, F, shape = [], [], []
    for kind, w, b in layers(state):
        s = np.abs(w).reshape(len(w), -1).max(1) / 127
        W.append(np.round(w.reshape(len(w), -1) / s[:, None]).astype(np.int8).ravel()); F += [s, b]; shape.append([kind, w.shape[1], w.shape[0]])
    enc = lambda a: base64.b64encode(a).decode()
    q = np.round(X.reshape(len(X), -1) / 17).astype(np.uint8); q = q[:, ::2] << 4 | q[:, 1::2]
    m = {"model": {"classes": list(map(str, classes)), "layers": shape, "weights": enc(np.concatenate(W).tobytes()), "floats": enc(np.concatenate(F).astype("<f4").tobytes())},
         "results": results, "samples": {"labels": np.asarray(y).tolist(), "data": enc(q.tobytes())}}
    out = HERE.parent / "docs" / "data" / f"{name}.js"; out.parent.mkdir(exist_ok=True)
    text = f"/* Writing samples: {credit} */\n(globalThis.PACKS=globalThis.PACKS||{{}})[{json.dumps(name)}]=" + json.dumps(m, ensure_ascii=False, separators=(",", ":")) + ";\nif(typeof module!=='undefined')module.exports=globalThis.PACKS;\n"
    out.write_text(text); print(name, shape, f"{len(text) / 1024:.0f} KB")
