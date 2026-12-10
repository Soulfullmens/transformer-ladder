"""Plots for the GPU layer: total time per version (ours, PyTorch, and the best CPU version), and every op of the best
FP32 and FP16 versions on the T4 roofline.

    python L2_gpu/plot.py                 # reads results/T4_layer.json, T4_layer_torch.json, T4_peak.json,
                                          # and T4_triton.json if present
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
sys.path.insert(0, str(ROOT / "L1_roofline"))
import roofline  # noqa: E402
from layer import LayerConfig, op_inventory  # noqa: E402

BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#2a9d6f", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def main() -> None:
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    ours = json.loads((res / "T4_layer.json").read_text())
    tp = res / "T4_layer_torch.json"
    torch = json.loads(tp.read_text()) if tp.exists() else {"versions": []}
    rows = [(v["version"], v["seconds"], v["precision"]) for v in ours["versions"] if v["correct"]]
    rows += [(v["version"], v["seconds"], v["precision"]) for v in torch["versions"] if v.get("correct")]
    tr = res / "T4_triton.json"
    if tr.exists():
        rows += [(v["version"], v["seconds"], "triton") for v in json.loads(tr.read_text())["versions"] if v["correct"]]
    cpu = res / "L2_v8_amx_attention.json"
    if cpu.exists():
        c = json.loads(cpu.read_text())
        rows.append(("CPU best (v8, 4 cores, AMX)", c["seconds"], "cpu"))
    rows.sort(key=lambda r: -r[1])

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.4), dpi=150)
    color = {"fp32": BLUE, "fp16": ORANGE, "triton": GREEN, "cpu": GRAY}
    for i, (_name, t, prec) in enumerate(rows):
        ax.barh(i, t * 1e3, color=color[prec], height=0.66)
        ax.text(t * 1e3 * 1.04, i, f"{t * 1e3:.2f} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(right=max(r[1] for r in rows) * 1e3 * 3)
    ax.set_xlabel(f"time per forward pass, T = {ours['T']} (ms, log scale; shorter is better)", color=INK2)
    kinds = (("fp32", "FP32"), ("fp16", "FP16 tensor cores"), ("triton", "FP16, Triton (L4)"), ("cpu", "CPU reference"))
    handles = [Patch(color=color[p], label=lab) for p, lab in kinds if any(r[2] == p for r in rows)]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    ax.set_title("The whole layer on a Tesla T4: ours vs PyTorch", loc="left", fontsize=11, color=INK)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    out = res / "T4_layer.png"
    fig.savefig(out)
    print(f"wrote {out}")

    # Every op of our fastest FP32 and FP16 versions on the roofline, FLOPs and compulsory bytes from op_inventory.
    hw = json.loads((res / "T4_peak.json").read_text())
    cfg = LayerConfig(T=ours["T"], d=ours["d"], H=ours["H"], F=ours["F"])
    pts = []
    for prec, b in (("fp32", 4), ("fp16", 2)):
        cand = [v for v in ours["versions"] if v["correct"] and v["precision"] == prec]
        if not cand:
            continue
        best = min(cand, key=lambda v: v["seconds"])
        for o in op_inventory(cfg, b):
            pts.append({"label": o["op"], "shape": best["version"].split("_")[0], "flops": o["flops"],
                        "bytes": o["bytes"], "seconds": best["ops"][o["op"]], "dtype": prec})
    roofline.plot_points(hw, pts, res / "T4_layer_roofline.png", "Every op of the layer on a Tesla T4")


if __name__ == "__main__":
    main()
