"""What does torch.compile actually generate for the layer? Compiles the PyTorch layer (L2_gpu/bench_torch.py) in
FP16, saves Inductor's generated code, and lists its kernels: which ops each one fused, and which ops it left to
cuBLAS / the attention library ("extern" calls).

    python L4_compilers/inductor_dump.py data/golden_T1024.bin results/T4_inductor
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch._inductor.utils import run_and_get_code

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
sys.path.insert(0, str(ROOT / "L2_gpu"))
import layer  # noqa: E402
from bench_torch import forward  # noqa: E402


def main() -> None:
    golden = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/golden_T1024.bin")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/T4_inductor"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    cfg, x_np, w_np, _ = layer.read_golden(golden)
    x = torch.tensor(np.array(x_np), device=dev, dtype=dt)
    w = {k: torch.tensor(np.array(v), device=dev, dtype=dt) for k, v in w_np.items()}
    torch._dynamo.reset()
    with torch.no_grad():
        _, codes = run_and_get_code(torch.compile(forward), x, w, cfg.H)
    code = "\n\n# ---- next graph ----\n\n".join(codes)
    out.with_suffix(".py").write_text(code)
    # generated kernels: Triton on a GPU, C++ on a CPU; each is bound by "name = async_compile.<kind>(...)"
    kernels = sorted(set(re.findall(r"^(\w+) = async_compile\.(?:triton|cpp)", code, re.M)))
    externs = re.findall(r"(extern_kernels\.\w+|aten\.\w+(?:\.\w+)?|torch\.ops\.\w+\.\w+(?:\.\w+)?)\(", code)
    calls = [k for k in re.findall(r"^\s+(\w+)(?:\.run)?\(", code, re.M) if k in kernels]
    print(f"torch {torch.__version__} on {dev}: {len(kernels)} generated kernels, {len(calls)} launches per forward")
    for k in kernels:
        print(f"    {k}")
    print("left to libraries:")
    for e in sorted(set(externs)):
        print(f"    {e}  x{externs.count(e)}")
    res = {"device": dev, "torch": torch.__version__, "generated_kernels": kernels,
           "launches": calls, "extern_calls": externs}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out.with_suffix('.py')} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
