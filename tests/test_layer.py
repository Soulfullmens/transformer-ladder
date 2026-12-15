"""The reference layer and its C implementations."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
import layer  # noqa: E402


def _loop_forward(cfg, x, w):
    """The same layer written with explicit loops over heads and rows: an independent check of layer.forward."""
    x = x.astype(np.float64)
    w = {k: v.astype(np.float64) for k, v in w.items()}

    def ln(v, g, b):
        out = np.empty_like(v)
        for i in range(v.shape[0]):
            mu = v[i].mean()
            var = ((v[i] - mu) ** 2).mean()
            out[i] = (v[i] - mu) / np.sqrt(var + cfg.eps) * g + b
        return out

    T, d, dh = cfg.T, cfg.d, cfg.dh
    qkv = ln(x, w["ln1_g"], w["ln1_b"]) @ w["w_qkv"] + w["b_qkv"]
    o = np.zeros((T, d))
    for h in range(cfg.H):
        q, k, v = (qkv[:, j * d + h * dh: j * d + (h + 1) * dh] for j in range(3))
        for i in range(T):
            s = k[: i + 1] @ q[i] / np.sqrt(dh)
            p = np.exp(s - s.max())
            o[i, h * dh:(h + 1) * dh] = (p / p.sum()) @ v[: i + 1]
    hid = x + o @ w["w_o"] + w["b_o"]
    m = ln(hid, w["ln2_g"], w["ln2_b"]) @ w["w_1"] + w["b_1"]
    m = 0.5 * m * (1 + np.tanh(np.sqrt(2 / np.pi) * (m + 0.044715 * m**3)))
    return hid + m @ w["w_2"] + w["b_2"]


def test_reference_matches_loop_implementation():
    cfg = layer.LayerConfig(T=9, d=16, H=2, F=24)
    x, w = layer.make_params(cfg, seed=3)
    np.testing.assert_allclose(layer.forward(cfg, x, w), _loop_forward(cfg, x, w), rtol=1e-10, atol=1e-12)


def test_golden_round_trip(tmp_path):
    cfg = layer.LayerConfig(T=8, d=64, H=1, F=32)
    p = layer.write_golden(cfg, tmp_path / "g.bin", seed=1)
    cfg2, x, w, y = layer.read_golden(p)
    assert cfg2 == cfg
    np.testing.assert_allclose(y, layer.forward(cfg, x, w).astype(np.float32), rtol=0, atol=0)


def test_inventory_counts_every_weight_once():
    cfg = layer.LayerConfig()
    inv = {o["op"]: o for o in layer.op_inventory(cfg)}
    n_weights = cfg.d * 3 * cfg.d + cfg.d * cfg.d + 2 * cfg.d * cfg.F
    epilogues = cfg.T * 3 * cfg.d + 2 * cfg.T * cfg.d + 10 * cfg.T * cfg.F + 2 * cfg.T * cfg.d
    mm = sum(inv[k]["flops"] for k in ["qkv", "attn_out+res", "fc1+gelu", "fc2+res"])
    assert mm == 2 * cfg.T * n_weights + epilogues


def _cpu_has(flag):
    try:
        return flag in Path("/proc/cpuinfo").read_text().split()
    except OSError:
        return False


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("version", ["v0_naive", "v1_loop_order", "v2_blocked", "v3_microkernel", "v4_flash_attn",
                                     "v5_fused", "v6_openmp", "v7_amx", "v8_amx_attention"])
def test_c_versions_match_golden(version, tmp_path_factory):
    if version >= "v3" and not _cpu_has("avx512f"):
        pytest.skip("v3+ use AVX-512 intrinsics")
    if version >= "v7" and not _cpu_has("amx_bf16"):
        pytest.skip("v7+ need Intel AMX")
    d = tmp_path_factory.getbasetemp()
    golden = d / "golden_T64.bin"
    if not golden.exists():  # T = 64: small; 64 rows is not a multiple of v3's 12-row microkernel (edge tiles)
        layer.write_golden(layer.LayerConfig(T=64), golden)
    src = ROOT / "L2_perf"
    exe = tmp_path_factory.mktemp(version) / version
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", str(src / f"{version}.c"), str(src / "bench.c"),
                    "-o", str(exe), "-lm"], check=True)
    r = subprocess.run([str(exe), str(golden), "", "0"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert " OK " in r.stdout


def test_backward_matches_finite_differences():
    cfg = layer.LayerConfig(T=6, d=16, H=2, F=24)
    x, w = layer.make_params(cfg, seed=5)
    x = x.astype(np.float64)
    w = {k: v.astype(np.float64) for k, v in w.items()}
    rng = np.random.default_rng(1)
    dy = rng.standard_normal((cfg.T, cfg.d))
    dx, g = layer.backward(cfg, x, w, dy)
    eps = 1e-6
    for name in [*layer.WEIGHT_ORDER, "x"]:
        arr, grad = (x, dx) if name == "x" else (w[name], g[name])
        for _ in range(4):
            idx = tuple(rng.integers(0, n) for n in arr.shape)
            a0 = arr[idx]
            arr[idx] = a0 + eps
            lp = (layer.forward(cfg, x, w) * dy).sum()
            arr[idx] = a0 - eps
            lm = (layer.forward(cfg, x, w) * dy).sum()
            arr[idx] = a0
            assert abs((lp - lm) / (2 * eps) - grad[idx]) <= 1e-5 * max(1.0, abs(grad[idx])), name


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_c_backward_matches_reference(tmp_path):
    golden = layer.write_golden_grad(layer.LayerConfig(T=40, d=128, H=2, F=256), tmp_path / "g.bin")
    exe = tmp_path / "gradcheck"
    subprocess.run(["gcc", "-O2", "-march=native", str(ROOT / "L3b_data_parallel/gradcheck.c"), "-o", str(exe), "-lm"],
                   check=True)
    r = subprocess.run([str(exe), str(golden)], capture_output=True, text=True)
    assert r.returncode == 0 and "GRADIENTS OK" in r.stdout, r.stdout + r.stderr


@pytest.mark.skipif(shutil.which("mpicc") is None or shutil.which("mpirun") is None, reason="needs MPI")
def test_data_parallel_matches_single_process(tmp_path):
    import json
    import os

    exe = tmp_path / "dp_train"
    subprocess.run(["mpicc", "-O2", "-march=native", "-pthread", str(ROOT / "L3b_data_parallel/dp_train.c"), "-o",
                    str(exe), "-lm"], check=True)
    flags = os.environ.get("MPIFLAGS", "").split()
    loss = {}
    for P, ov, z in [(1, 0, 0), (2, 1, 0), (2, 1, 1)]:
        out = tmp_path / f"P{P}_{ov}{z}.json"
        cmd = ["mpirun", *flags, "--oversubscribe", "-np", str(P), str(exe), "--T", "16", "--batch", "2",
               "--steps", "4", "--warmup", "1", "--overlap", str(ov), "--zero", str(z), "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads(out.read_text())
        assert res["weights_identical"]
        loss[(P, ov, z)] = res["loss"]
    for k, v in loss.items():
        np.testing.assert_allclose(v, loss[(1, 0, 0)], rtol=1e-5, err_msg=str(k))


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_gpu_reference_matches_golden(tmp_path):
    """The CPU reference that L2_gpu/layer.cu checks every op against must itself match NumPy."""
    golden = layer.write_golden(layer.LayerConfig(T=64), tmp_path / "g.bin")
    src = tmp_path / "t.cpp"
    src.write_text('#include "ref.h"\nint main(int, char **argv) {\n  Golden g = load_golden(argv[1]);\n'
                   '  double e = rel_err(ref_forward(g).s[S_Y], g.y);\n  printf("%g\\n", e);\n'
                   '  return e < 1e-5 ? 0 : 1;\n}\n')
    exe = tmp_path / "t"
    subprocess.run(["g++", "-O2", "-I", str(ROOT / "L2_gpu"), str(src), "-o", str(exe)], check=True)
    r = subprocess.run([str(exe), str(golden)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(importlib.util.find_spec("triton") is None or importlib.util.find_spec("torch") is None,
                    reason="needs torch and triton")
def test_triton_layer_in_interpreter(tmp_path):
    """Layer 4's Triton kernels, run by Triton's CPU interpreter, match the float64 reference op by op."""
    golden = layer.write_golden(layer.LayerConfig(T=64), tmp_path / "g.bin")
    env = dict(os.environ, TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, str(ROOT / "L4_compilers/layer_triton.py"), str(golden)], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0 and "ALL OK" in r.stdout, r.stdout + r.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None,
    reason="needs torch and transformers",
)
def test_gpt2_export_matches_hugging_face(tmp_path):
    """gpt2_hf.py's weight file, run by gpt2_ref.py (a NumPy copy of gpt2.cu's computation), gives Hugging Face's
    logits and greedy tokens, on a small random GPT-2 (no download)."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    sys.path.insert(0, str(ROOT / "L2_gpu"))
    import gpt2_hf
    import gpt2_ref

    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_embd=128, n_head=2, n_positions=64, vocab_size=300, activation_function="gelu_new")
    model = GPT2LMHeadModel(cfg).eval()
    path = tmp_path / "tiny.bin"
    gpt2_hf.export(model, path)
    m = gpt2_ref.load(path)
    prompt = [5, 77, 200, 3, 41]
    new, first = gpt2_ref.generate(m, prompt, 12)
    with torch.no_grad():
        logits = model(torch.tensor([prompt])).logits[0, -1].numpy()
        ref = model.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False, pad_token_id=0)
    assert np.abs(first - logits).max() < 1e-4 * np.abs(logits).max()
    assert new == ref[0, len(prompt) :].tolist()
