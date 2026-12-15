"""A NumPy copy of what gpt2.cu computes, step by step, from the same weight file: an embedding, n_layer decode steps
of spec/layer.py's block with a KV cache, the final LayerNorm, logits against the tied embedding, and argmax. The test
checks it against Hugging Face on a small random GPT-2, which checks the weight file's layout without a GPU."""

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
from layer import gelu  # noqa: E402

EPS = 1e-5


def load(path: Path) -> dict:
    raw = Path(path).read_bytes()
    assert raw[:4] == b"GPT2", f"{path}: not a gpt2_hf.py export"
    L, d, H, F, V, Vp, C = struct.unpack("<7i", raw[4:32])
    off = 32

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        a = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(shape)
        off += 4 * n
        return a

    shapes = [(d,), (d,), (d, 3 * d), (3 * d,), (d, d), (d,), (d,), (d,), (d, F), (F,), (F, d), (d,)]
    layers = [[take(*s) for s in shapes] for _ in range(L)]
    m = dict(L=L, d=d, H=H, F=F, V=V, Vpad=Vp, C=C, layers=layers)
    m["wte"], m["wpe"], m["lnf_g"], m["lnf_b"] = take(V, d), take(C, d), take(d), take(d)
    assert off == len(raw), "trailing bytes"
    return m


def ln(x, g, b):
    mu = x.mean()
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean() + EPS) * g + b


def step(m: dict, cache: list, token: int, pos: int) -> np.ndarray:
    """One token through the model; appends to the KV cache; returns the logits."""
    d, H = m["d"], m["H"]
    dh = d // H
    x = m["wte"][token] + m["wpe"][pos]
    for (g1, b1, Wqkv, bqkv, Wo, bo, g2, b2, W1, bf1, W2, bf2), kv in zip(m["layers"], cache, strict=True):
        qkv = ln(x, g1, b1) @ Wqkv + bqkv
        q, k, v = qkv[:d], qkv[d : 2 * d], qkv[2 * d :]
        kv[0].append(k)
        kv[1].append(v)
        K, Vv = np.array(kv[0]), np.array(kv[1])  # [pos + 1, d]
        att = np.empty(d)
        for h in range(H):
            s = slice(h * dh, (h + 1) * dh)
            sc = K[:, s] @ q[s] / np.sqrt(dh)
            p = np.exp(sc - sc.max())
            att[s] = p @ Vv[:, s] / p.sum()
        h_ = x + att @ Wo + bo
        x = h_ + gelu(ln(h_, g2, b2) @ W1 + bf1) @ W2 + bf2
    return m["wte"] @ ln(x, m["lnf_g"], m["lnf_b"])


def generate(m: dict, prompt: list[int], n_new: int) -> tuple[list[int], np.ndarray]:
    """Greedy, one token per step as gpt2.cu does it (the prompt too). Returns new tokens and the logits at the
    last prompt position."""
    cache = [([], []) for _ in range(m["L"])]
    toks, first = list(prompt), None
    for pos in range(len(prompt) + n_new - 1):
        logits = step(m, cache, toks[pos], pos)
        if pos == len(prompt) - 1:
            first = logits
        if pos + 1 >= len(prompt):
            toks.append(int(np.argmax(logits)))
    return toks[len(prompt) :], first
