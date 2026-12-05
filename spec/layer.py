"""The one transformer layer that every rung of the ladder optimizes.

A GPT-2-small decoder block, pre-LayerNorm, causal attention, tanh-GELU MLP:

    h   = x + Wo · Attn(LN1(x) · Wqkv + bqkv) + bo
    out = h + W2 · GELU(LN2(h) · W1 + b1) + b2

Everything downstream (C, CUDA, Triton, the multi-GPU version) is checked against the golden file this
script writes, and is put on a roofline using the FLOP and byte counts from `op_inventory`.

    python spec/layer.py                 # print the op inventory for the default shape
    python spec/layer.py --golden        # write data/golden_T1024.bin
    python spec/layer.py --golden --T 128   # a small file for quick tests
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"LDR1"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Order of arrays in the golden file. The C/CUDA loaders read them in exactly this order.
WEIGHT_ORDER = ["ln1_g", "ln1_b", "w_qkv", "b_qkv", "w_o", "b_o", "ln2_g", "ln2_b", "w_1", "b_1", "w_2", "b_2"]


@dataclass(frozen=True)
class LayerConfig:
    T: int = 1024   # sequence length (batch 1; batch is folded into T for the linear layers)
    d: int = 768    # model width
    H: int = 12     # heads
    F: int = 3072   # MLP hidden width (4d)
    eps: float = 1e-5

    @property
    def dh(self) -> int:
        return self.d // self.H

    def shapes(self) -> dict[str, tuple[int, ...]]:
        d, F = self.d, self.F
        return {
            "ln1_g": (d,), "ln1_b": (d,),
            "w_qkv": (d, 3 * d), "b_qkv": (3 * d,),
            "w_o": (d, d), "b_o": (d,),
            "ln2_g": (d,), "ln2_b": (d,),
            "w_1": (d, F), "b_1": (F,),
            "w_2": (F, d), "b_2": (d,),
        }


def make_params(cfg: LayerConfig, seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    w = {}
    for name, shape in cfg.shapes().items():
        if name.endswith("_g"):
            w[name] = 1.0 + 0.1 * rng.standard_normal(shape)
        elif name.startswith("w_"):
            w[name] = 0.02 * rng.standard_normal(shape)
        else:
            w[name] = 0.02 * rng.standard_normal(shape)
    x = rng.standard_normal((cfg.T, cfg.d))
    return x.astype(np.float32), {k: v.astype(np.float32) for k, v in w.items()}


def layernorm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def forward(cfg: LayerConfig, x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Reference forward pass in float64."""
    x = x.astype(np.float64)
    w = {k: v.astype(np.float64) for k, v in w.items()}
    T, d, H, dh = cfg.T, cfg.d, cfg.H, cfg.dh

    a = layernorm(x, w["ln1_g"], w["ln1_b"], cfg.eps)
    qkv = a @ w["w_qkv"] + w["b_qkv"]                                  # [T, 3d]
    q, k, v = (qkv[:, i * d:(i + 1) * d].reshape(T, H, dh).transpose(1, 0, 2) for i in range(3))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(dh)                         # [H, T, T]
    s = np.where(np.tril(np.ones((T, T), dtype=bool)), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = (p @ v).transpose(1, 0, 2).reshape(T, d)
    h = x + o @ w["w_o"] + w["b_o"]

    m = layernorm(h, w["ln2_g"], w["ln2_b"], cfg.eps)
    m = gelu(m @ w["w_1"] + w["b_1"])
    return h + m @ w["w_2"] + w["b_2"]


def op_inventory(cfg: LayerConfig, bytes_per_el: int = 4) -> list[dict]:
    """FLOPs and compulsory DRAM bytes for each op, assuming each op reads its inputs and writes its
    outputs exactly once (perfect caching inside the op, nothing kept between ops).

    Attention is counted as a fused (flash-style) kernel with the causal mask exploited: only the
    T*(T+1)/2 lower-triangle scores are computed, and the [H, T, T] score matrix never touches DRAM.
    Elementwise op costs are rough (a LayerNorm is ~8 flops/element); they are tiny next to the matmuls
    and only matter on the bandwidth side of the roofline.
    """
    T, d, H, F, b = cfg.T, cfg.d, cfg.H, cfg.F, bytes_per_el
    tri = T * (T + 1) // 2

    def mm(name: str, M: int, K: int, N: int, epilogue_flops: int = 0) -> dict:
        return {"op": name, "flops": 2 * M * K * N + epilogue_flops, "bytes": b * (M * K + K * N + M * N + N)}

    ops = [
        {"op": "ln1", "flops": 8 * T * d, "bytes": b * (2 * T * d + 2 * d)},
        mm("qkv", T, d, 3 * d, T * 3 * d),
        {"op": "attention", "flops": H * (2 * tri * cfg.dh * 2 + 5 * tri), "bytes": b * (3 * T * d + T * d)},
        mm("attn_out+res", T, d, d, 2 * T * d) | {"bytes": b * (T * d + d * d + 2 * T * d + d)},
        {"op": "ln2", "flops": 8 * T * d, "bytes": b * (2 * T * d + 2 * d)},
        mm("fc1+gelu", T, d, F, T * F * 10),
        mm("fc2+res", T, F, d, 2 * T * d) | {"bytes": b * (T * F + F * d + 2 * T * d + d)},
    ]
    for o in ops:
        o["intensity"] = o["flops"] / o["bytes"]
    return ops


def write_golden(cfg: LayerConfig, path: Path, seed: int = 0) -> Path:
    x, w = make_params(cfg, seed)
    y = forward(cfg, x, w).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4i", cfg.T, cfg.d, cfg.H, cfg.F))
        f.write(x.tobytes())
        for name in WEIGHT_ORDER:
            f.write(np.ascontiguousarray(w[name]).tobytes())
        f.write(y.tobytes())
    return path


def read_golden(path: Path) -> tuple[LayerConfig, np.ndarray, dict[str, np.ndarray], np.ndarray]:
    raw = Path(path).read_bytes()
    assert raw[:4] == MAGIC, "not a ladder golden file"
    T, d, H, F = struct.unpack("<4i", raw[4:20])
    cfg = LayerConfig(T=T, d=d, H=H, F=F)
    off = 20

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(np.prod(shape))
        a = np.frombuffer(raw, np.float32, n, off).reshape(shape)
        off += 4 * n
        return a

    x = take((T, d))
    w = {name: take(cfg.shapes()[name]) for name in WEIGHT_ORDER}
    y = take((T, d))
    return cfg, x, w, y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--golden", action="store_true", help="write the golden input/weights/output file")
    ap.add_argument("--bytes", type=int, default=4, help="bytes per element for the inventory (2 for fp16)")
    args = ap.parse_args()
    cfg = LayerConfig(T=args.T)

    total_f = total_b = 0
    print(f"{'op':<14}{'GFLOP':>10}{'MB':>10}{'FLOP/byte':>12}")
    for o in op_inventory(cfg, args.bytes):
        total_f += o["flops"]
        total_b += o["bytes"]
        print(f"{o['op']:<14}{o['flops'] / 1e9:>10.3f}{o['bytes'] / 1e6:>10.2f}{o['intensity']:>12.1f}")
    print(f"{'total':<14}{total_f / 1e9:>10.3f}{total_b / 1e6:>10.2f}{total_f / total_b:>12.1f}")

    if args.golden:
        p = write_golden(cfg, DATA_DIR / f"golden_T{cfg.T}.bin")
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
