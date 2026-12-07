"""The same layer in PyTorch, on the same golden input: the baseline for L2_gpu/layer.cu.

    python L2_gpu/bench_torch.py data/golden_T1024.bin results/T4_layer_torch.json

Variants: eager FP32, eager FP16, and torch.compile of each. Attention is
F.scaled_dot_product_attention(is_causal=True), which picks a fused kernel (on a T4, the memory-efficient one;
FlashAttention-2 needs sm_80). Every variant is checked against the float64 reference output with the same limits as
the C/CUDA versions (FP32 1e-3, FP16 5e-2, max abs).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
import layer  # noqa: E402


def forward(x, w, H: int):
    T, d = x.shape
    a = F.layer_norm(x, (d,), w["ln1_g"], w["ln1_b"], eps=1e-5)
    qkv = a @ w["w_qkv"] + w["b_qkv"]
    q, k, v = (t.reshape(T, H, d // H).transpose(0, 1) for t in qkv.split(d, dim=1))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(T, d)
    h = x + o @ w["w_o"] + w["b_o"]
    m = F.gelu(F.layer_norm(h, (d,), w["ln2_g"], w["ln2_b"], eps=1e-5) @ w["w_1"] + w["b_1"], approximate="tanh")
    return h + m @ w["w_2"] + w["b_2"]


def time_median(fn, device: str, reps: int = 50, warm: int = 10) -> float:
    for _ in range(warm):
        fn()
    if device != "cuda":
        import time

        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e-3)
    return float(np.median(ts))


def main() -> None:
    golden = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/golden_T1024.bin")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg, x_np, w_np, y_ref = layer.read_golden(golden)
    print(f"torch {torch.__version__} on {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}, T={cfg.T}")
    results = []
    for dtype, tol in ((torch.float32, 1e-3), (torch.float16, 5e-2)):
        if device == "cpu" and dtype == torch.float16:
            continue
        x = torch.tensor(np.array(x_np), device=device, dtype=dtype)
        w = {k: torch.tensor(np.array(v), device=device, dtype=dtype) for k, v in w_np.items()}
        prec = "fp32" if dtype == torch.float32 else "fp16"
        for mode in ("eager", "compile"):
            name = f"torch_{mode}_{prec}"
            try:
                fn = forward if mode == "eager" else torch.compile(forward)
                with torch.no_grad():
                    y = fn(x, w, cfg.H).float().cpu().numpy()
                    t = time_median(lambda fn=fn, x=x, w=w: fn(x, w, cfg.H), device)
            except Exception as e:  # torch.compile needs a working compiler toolchain; report, don't crash
                print(f"{name:22s} failed: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
                results.append({"version": name, "precision": prec, "error": f"{type(e).__name__}"})
                continue
            err = float(np.abs(y.astype(np.float64) - y_ref).max())
            ok = err < tol
            print(f"{name:22s} {t * 1e3:8.3f} ms  max_err {err:.1e} {'OK' if ok else 'WRONG'}")
            results.append({"version": name, "precision": prec, "seconds": t, "max_abs_err": err, "correct": ok})
    if out:
        out.write_text(json.dumps({"device": device, "torch": torch.__version__, "T": cfg.T, "versions": results},
                                  indent=1) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
