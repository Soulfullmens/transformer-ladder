"""What does Triton generate for our kernels on a given GPU generation? Compiles them ahead of time (no GPU needed)
for sm_75 (T4) and sm_80 (A100 class) and counts tensor-core instructions (mma.sync) against plain FMAs in the PTX,
then asks ptxas for registers and spills.

    python L4_compilers/codegen_check.py > results/triton_codegen_check.txt

Written after the first T4 run: Triton's matmul ran at 1.3 TFLOP/s against cuBLAS's 24-32, and attention at 18.9 ms.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_triton as L  # noqa: E402

PTXAS = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
MM_SIG = {"a_ptr": "*fp16", "w_ptr": "*fp16", "bias_ptr": "*fp32", "res_ptr": "*fp16", "c_ptr": "*fp16",
          "stats_ptr": "*fp32", "g_ptr": "*fp32", "beta_ptr": "*fp32", "M": "i32", "N": "i32", "K": "i32",
          "LN_A": "constexpr", "GELU": "constexpr", "RES": "constexpr", "BM": "constexpr", "BN": "constexpr",
          "BK": "constexpr"}
FA_SIG = {"qkv_ptr": "*fp16", "o_ptr": "*fp16", "T": "i32", "d": "i32", "sm_scale": "fp32", "DH": "constexpr",
          "BM": "constexpr", "BN": "constexpr"}
KERNELS = [
    ("matmul 64x64x32", L.matmul_kernel.fn, MM_SIG,
     {"LN_A": False, "GELU": False, "RES": False, "BM": 64, "BN": 64, "BK": 32}, 2),
    ("flash attention 64x64", L.flash_attn_kernel, FA_SIG, {"DH": 64, "BM": 64, "BN": 64}, 1),
]


def main() -> None:
    print(f"triton {triton.__version__}; counts are PTX instructions in the kernel's code (one k-step of the loop)")
    for cc in (75, 80):
        for name, fn, sig, consts, stages in KERNELS:
            k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts),
                               target=GPUTarget("cuda", cc, 32), options={"num_warps": 4, "num_stages": stages})
            ptx = k.asm["ptx"]
            mma = len(re.findall(r"\bmma\.sync", ptx))
            fma = len(re.findall(r"\bfma\.rn", ptx))
            with tempfile.NamedTemporaryFile("w", suffix=".ptx") as f:
                f.write(ptx)
                f.flush()
                r = subprocess.run([str(PTXAS), f"-arch=sm_{cc}", "-v", f.name, "-o", "/dev/null"],
                                   capture_output=True, text=True)
            regs = re.search(r"Used (\d+) registers", r.stderr)
            spill = re.search(r"(\d+) bytes spill stores", r.stderr)
            nreg = regs[1] if regs else "?"
            print(f"sm_{cc}  {name:22s} tensor-core mma {mma:4d}   fma {fma:5d}   registers {nreg:>3}"
                  f"   spill stores {spill[1] if spill else '?'} B")


if __name__ == "__main__":
    main()
