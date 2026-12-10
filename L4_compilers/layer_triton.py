"""The transformer layer in Triton, checked against the golden file and timed against our CUDA and PyTorch.

    python L4_compilers/layer_triton.py data/golden_T128.bin                       # per-op check
    python L4_compilers/layer_triton.py data/golden_T1024.bin results/T4_triton.json
    TRITON_INTERPRET=1 python L4_compilers/layer_triton.py data/golden_T128.bin    # same check on a CPU, no GPU

Same precision plan as the CUDA g2/g3: FP16 activations and weights, FP32 accumulation, the residual stream h and the
output in FP32.

Versions:
  t1_triton        LayerNorm kernel; one matmul kernel with the bias / GELU / residual fused into its epilogue;
                   causal FlashAttention (heaviest query blocks first, mask only on the diagonal block).
  t2_ln_fused      t1, but the LayerNorms disappear as kernels: a tiny kernel computes each row's mean and 1/std, and
                   the next matmul normalises its A tiles as it loads them (x stays FP32 and is never written
                   normalised).

Also measured: every matmul shape, our Triton kernel against torch.matmul (cuBLAS), to see how close a compiler gets.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
import layer  # noqa: E402

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEV = "cpu" if INTERPRET else "cuda"


# ------------------------------------------------------------------------------------------------ LayerNorm
@triton.jit
def layernorm_kernel(x_ptr, g_ptr, b_ptr, y_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
    mu = tl.sum(x, 0) / N
    xc = tl.where(m, x - mu, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(xc * xc, 0) / N + eps)
    g = tl.load(g_ptr + cols, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * N + cols, (xc * rstd * g + b).to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def ln_stats_kernel(x_ptr, stats_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
    mu = tl.sum(x, 0) / N
    xc = tl.where(m, x - mu, 0.0)
    tl.store(stats_ptr + row * 2, mu)
    tl.store(stats_ptr + row * 2 + 1, 1.0 / tl.sqrt(tl.sum(xc * xc, 0) / N + eps))


# ------------------------------------------------------------------------------------------------ matmul
MM_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=1),
    triton.Config({"BM": 128, "BN": 256, "BK": 32}, num_warps=8, num_stages=1),
]
if INTERPRET:  # the interpreter runs every config; one is enough for a correctness check
    MM_CONFIGS = MM_CONFIGS[3:4]


@triton.autotune(configs=MM_CONFIGS, key=["M", "N", "K", "LN_A", "GELU", "RES"])
@triton.jit
def matmul_kernel(a_ptr, w_ptr, bias_ptr, res_ptr, c_ptr, stats_ptr, g_ptr, beta_ptr, M, N, K,
                  LN_A: tl.constexpr, GELU: tl.constexpr, RES: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C = epilogue(A @ W + bias). A is M x K (FP16, or FP32 when LN_A: then A is normalised on load with the per-row
    mean / rstd in stats and the LayerNorm gain g and shift beta). W is K x N FP16, row-major (y = x @ W)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    if LN_A:
        mu = tl.load(stats_ptr + rm * 2, mask=mm, other=0.0)
        rstd = tl.load(stats_ptr + rm * 2 + 1, mask=mm, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        mk = kk < K
        a = tl.load(a_ptr + rm[:, None] * K + kk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        if LN_A:
            g = tl.load(g_ptr + kk, mask=mk, other=0.0)
            be = tl.load(beta_ptr + kk, mask=mk, other=0.0)
            a = ((a - mu[:, None]) * rstd[:, None] * g[None, :] + be[None, :]).to(tl.float16)
        w = tl.load(w_ptr + kk[:, None] * N + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
    acc += tl.load(bias_ptr + rn, mask=mn, other=0.0).to(tl.float32)[None, :]
    if GELU:  # tanh GELU; tanh(u) = 2 sigmoid(2u) - 1
        u = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        acc = 0.5 * acc * (1.0 + (2.0 * tl.sigmoid(2.0 * u) - 1.0))
    cmask = mm[:, None] & mn[None, :]
    if RES:
        acc += tl.load(res_ptr + rm[:, None] * N + rn[None, :], mask=cmask, other=0.0).to(tl.float32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(c_ptr.dtype.element_ty), mask=cmask)


def matmul(a, w, bias, out_dtype, res=None, gelu=False, ln=None):
    """ln = (stats, g, beta) to normalise A on load."""
    M, K = a.shape
    N = w.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    stats, g, beta = ln if ln is not None else (bias, bias, bias)  # unused placeholders

    def grid(meta):
        return (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))

    matmul_kernel[grid](a, w, bias, res if res is not None else c, c, stats, g, beta, M, N, K,
                        LN_A=ln is not None, GELU=gelu, RES=res is not None)
    return c


# ------------------------------------------------------------------------------------------------ attention
@triton.jit
def flash_attn_kernel(qkv_ptr, o_ptr, T, d, sm_scale, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """Causal attention for one head and BM query rows. q, k, v are column blocks of qkv (T x 3d). Query blocks run
    heaviest first; only key blocks on the diagonal need the mask."""
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    h = tl.program_id(1)
    ld = 3 * d
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, DH)
    rn = tl.arange(0, BN)
    q = tl.load(qkv_ptr + rm[:, None] * ld + h * DH + rd[None, :], mask=rm[:, None] < T, other=0.0)
    qk_scale = sm_scale * 1.4426950408889634  # exp(x) = exp2(x log2 e)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DH), tl.float32)
    lo = pid_m * BM
    for n0 in range(0, lo + BM, BN):  # off-diagonal blocks need no mask; the comparison is cheap, so one loop
        kn = n0 + rn
        k = tl.load(qkv_ptr + kn[None, :] * ld + d + h * DH + rd[:, None], mask=kn[None, :] < T, other=0.0)
        s = tl.dot(q, k) * qk_scale
        s = tl.where(rm[:, None] >= kn[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(qkv_ptr + kn[:, None] * ld + 2 * d + h * DH + rd[None, :], mask=kn[:, None] < T, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * d + h * DH + rd[None, :], acc.to(tl.float16), mask=rm[:, None] < T)


def attention(qkv, T, d, H, BM=64, BN=64):
    o = torch.empty((T, d), device=qkv.device, dtype=torch.float16)
    flash_attn_kernel[(triton.cdiv(T, BM), H)](qkv, o, T, d, 1.0 / (d // H) ** 0.5, DH=d // H, BM=BM, BN=BN,
                                               num_warps=4, num_stages=1)
    return o


# ------------------------------------------------------------------------------------------------ the layer
OPS = ["ln1", "qkv", "attention", "attn_out+res", "ln2", "fc1+gelu", "fc2+res"]


def make_ops(version, x, w, cfg):
    """List of (op name, callable) whose results land in the dict `s`."""
    T, d = x.shape
    blk = triton.next_power_of_2(d)
    s = {}

    def ln(src, gk, bk, key):
        def f():
            s[key] = torch.empty((T, d), device=x.device, dtype=torch.float16)
            layernorm_kernel[(T,)](s[src], w[gk], w[bk], s[key], d, cfg.eps, BLOCK=blk)
        return f

    def stats(src, key):
        def f():
            s[key] = torch.empty((T, 2), device=x.device, dtype=torch.float32)
            ln_stats_kernel[(T,)](s[src], s[key], d, cfg.eps, BLOCK=blk)
        return f

    s["x"] = x
    if version == "t1_triton":
        ops = [("ln1", ln("x", "ln1_g", "ln1_b", "a")),
               ("qkv", lambda: s.__setitem__("qkv", matmul(s["a"], w["w_qkv"], w["b_qkv"], torch.float16)))]
    else:
        ops = [("ln1", stats("x", "st1")),
               ("qkv", lambda: s.__setitem__("qkv", matmul(s["x"], w["w_qkv"], w["b_qkv"], torch.float16,
                                                           ln=(s["st1"], w["ln1_g"], w["ln1_b"]))))]
    ops += [("attention", lambda: s.__setitem__("o", attention(s["qkv"], T, d, cfg.H))),
            ("attn_out+res", lambda: s.__setitem__("h", matmul(s["o"], w["w_o"], w["b_o"], torch.float32, res=s["x"])))]
    if version == "t1_triton":
        ops += [("ln2", ln("h", "ln2_g", "ln2_b", "m")),
                ("fc1+gelu", lambda: s.__setitem__("f", matmul(s["m"], w["w_1"], w["b_1"], torch.float16, gelu=True)))]
    else:
        ops += [("ln2", stats("h", "st2")),
                ("fc1+gelu", lambda: s.__setitem__("f", matmul(s["h"], w["w_1"], w["b_1"], torch.float16, gelu=True,
                                                               ln=(s["st2"], w["ln2_g"], w["ln2_b"]))))]
    ops += [("fc2+res", lambda: s.__setitem__("y", matmul(s["f"], w["w_2"], w["b_2"], torch.float32, res=s["h"])))]
    return ops, s


STAGE_KEY = {"ln1": "a", "qkv": "qkv", "attention": "o", "attn_out+res": "h", "ln2": "m", "fc1+gelu": "f",
             "fc2+res": "y"}


def reference_stages(cfg, x, w):
    """Float64 stage outputs of the layer, from spec/layer.py's formulas."""
    x = x.astype(np.float64)
    w = {k: v.astype(np.float64) for k, v in w.items()}
    T, d, H, dh = cfg.T, cfg.d, cfg.H, cfg.dh
    r = {"a": layer.layernorm(x, w["ln1_g"], w["ln1_b"], cfg.eps)}
    r["qkv"] = r["a"] @ w["w_qkv"] + w["b_qkv"]
    q, k, v = (r["qkv"][:, i * d:(i + 1) * d].reshape(T, H, dh).transpose(1, 0, 2) for i in range(3))
    sc = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    sc = np.where(np.tril(np.ones((T, T), bool)), sc, -np.inf)
    p = np.exp(sc - sc.max(-1, keepdims=True))
    r["o"] = ((p / p.sum(-1, keepdims=True)) @ v).transpose(1, 0, 2).reshape(T, d)
    r["h"] = x + r["o"] @ w["w_o"] + w["b_o"]
    r["m"] = layer.layernorm(r["h"], w["ln2_g"], w["ln2_b"], cfg.eps)
    r["f"] = layer.gelu(r["m"] @ w["w_1"] + w["b_1"])
    r["y"] = r["h"] + r["f"] @ w["w_2"] + w["b_2"]
    return r


def cuda_time(fn, reps=30, warm=5):
    if DEV != "cuda":
        return float("nan")
    for _ in range(warm):
        fn()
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
    cfg, x_np, w_np, y_ref = layer.read_golden(golden)
    name = "CPU (Triton interpreter)" if INTERPRET else torch.cuda.get_device_name()
    print(f"triton {triton.__version__}, torch {torch.__version__} on {name}, T={cfg.T}")
    x = torch.tensor(np.array(x_np), device=DEV, dtype=torch.float32)
    w = {k: torch.tensor(np.array(v), device=DEV, dtype=torch.float32 if k.startswith("ln") else torch.float16)
         for k, v in w_np.items()}
    for k in ("b_qkv", "b_o", "b_1", "b_2"):
        w[k] = w[k].float()
    inv = layer.op_inventory(cfg, bytes_per_el=2)
    flops = sum(o["flops"] for o in inv)
    check = cfg.T <= 256
    ref = reference_stages(cfg, np.array(x_np), {k: np.array(v) for k, v in w_np.items()}) if check else None
    results, ok_all = [], True
    for version in ("t1_triton", "t2_ln_fused"):
        ops, s = make_ops(version, x, w, cfg)
        for _, f in ops:
            f()
        y = s["y"].float().cpu().numpy()
        err = float(np.max(np.abs(y - y_ref)))
        ok = bool(err < 5e-2)
        ok_all &= ok
        if check:
            print(f"{version}, every op vs the float64 reference (max |triton - ref| / max |ref|):")
            for op in OPS:
                key = STAGE_KEY[op]
                if key not in s:  # t2 has no normalised activations: they only exist inside the matmul
                    print(f"    {op:12s}   (fused into the next matmul)")
                    continue
                got, want = s[key].float().cpu().numpy(), ref[key]
                rel = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
                bad = rel > 1e-2
                ok_all &= not bad
                print(f"    {op:12s}   {rel:.1e} {'<-- WRONG' if bad else ''}")
        op_t = {op: cuda_time(f) for op, f in ops}
        total = cuda_time(lambda ops=ops: [f() for _, f in ops])
        print(f"{version:16s} {total * 1e3:8.3f} ms  {flops / total / 1e9 if total == total else 0:7.0f} GFLOP/s"
              f"  max_err {err:.1e} {'OK' if ok else 'WRONG'}")
        for op in OPS:
            print(f"    {op:12s} {op_t[op] * 1e3:8.3f} ms")
        results.append({"version": version, "precision": "fp16", "seconds": total, "max_abs_err": err,
                        "correct": ok, "ops": op_t})

    # Our Triton matmul against cuBLAS, per shape (plain matmul + bias, FP16 out).
    shapes = []
    if not INTERPRET:
        a16 = torch.randn((cfg.T, cfg.F), device=DEV, dtype=torch.float16)
        print("matmul alone, Triton vs torch.matmul (cuBLAS), FP16:")
        for nm, (K, N) in (("qkv", (cfg.d, 3 * cfg.d)), ("attn_out", (cfg.d, cfg.d)), ("fc1", (cfg.d, cfg.F)),
                           ("fc2", (cfg.F, cfg.d))):
            A, W = a16[:, :K].contiguous(), (torch.randn((K, N), device=DEV) * 0.02).half()
            bias = torch.zeros(N, device=DEV)
            tt = cuda_time(lambda A=A, W=W, b=bias: matmul(A, W, b, torch.float16))
            tc = cuda_time(lambda A=A, W=W: A @ W)
            fl = 2 * cfg.T * K * N
            cfgk = matmul_kernel.best_config
            print(f"    {nm:9s} triton {fl / tt / 1e12:5.1f} TFLOP/s   cublas {fl / tc / 1e12:5.1f} TFLOP/s"
                  f"   (best tile {cfgk.kwargs['BM']}x{cfgk.kwargs['BN']}x{cfgk.kwargs['BK']}, {cfgk.num_warps} warps,"
                  f" {cfgk.num_stages} stages)")
            shapes.append({"shape": nm, "M": cfg.T, "K": K, "N": N, "triton_s": tt, "cublas_s": tc,
                           "best_config": str(cfgk)})
    print("ALL OK" if ok_all else "SOMETHING IS WRONG (see above)")
    if out:
        out.write_text(json.dumps({"device": name, "triton": triton.__version__, "torch": torch.__version__,
                                   "T": cfg.T, "flops": flops, "versions": results, "matmul_vs_cublas": shapes,
                                   "op_inventory": inv}, indent=1))
        print(f"wrote {out}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
