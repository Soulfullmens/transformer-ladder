"""Plots for inference decode (L2_gpu/decode.cu): tokens per second and memory bandwidth against batch size.

    python L2_gpu/plot_decode.py    # reads results/T4_decode.json and T4_peak.json, writes results/T4_decode.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "d0_simple": "#9c9c9c",
    "d1_split": "#f47230",
    "d2_fused": "#3a7bd5",
    "d3_graph": "#2a9d5c",
    "d4_adaptive": "#8e44ad",
}
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def main() -> None:
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    data = json.loads((res / "T4_decode.json").read_text())
    peak = res / "T4_peak.json"
    roof = json.loads(peak.read_text())["dram_bw"] if peak.exists() else 232e9
    pts = [p for p in data["points"] if p["correct"]]
    ctx = max(p["context"] for p in pts)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for v, col in COLORS.items():
        rows = sorted((p for p in pts if p["version"] == v and p["context"] == ctx), key=lambda p: p["batch"])
        if not rows:
            continue
        b = [p["batch"] for p in rows]
        a1.plot(b, [p["batch"] / p["seconds"] for p in rows], "o-", color=col, label=v)
        a2.plot(b, [p["bytes"] / p["seconds"] / 1e9 for p in rows], "o-", color=col, label=v)
    a2.axhline(roof / 1e9, color=INK, lw=1, ls="--")
    a2.text(1, roof / 1e9 * 1.02, f"measured DRAM roof {roof / 1e9:.0f} GB/s", color=INK, fontsize=8, va="bottom")
    a1.set_ylabel("tokens per second, one layer", color=INK2)
    a2.set_ylabel("bytes read per step / time (GB/s)", color=INK2)
    a1.set_title(f"Decode throughput, context {ctx}", loc="left", fontsize=10, color=INK)
    a2.set_title("How close to the memory roof", loc="left", fontsize=10, color=INK)
    a1.set_yscale("log")
    a2.set_ylim(0, roof / 1e9 * 1.15)
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        batches = sorted({p["batch"] for p in pts})
        ax.set_xticks(batches, [str(b) for b in batches])
        ax.set_xlabel("batch (sequences decoded together)", color=INK2)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc="upper left" if ax is a1 else "lower left")
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = res / "T4_decode.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
