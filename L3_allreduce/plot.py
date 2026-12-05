"""Bus bandwidth vs message size for every all-reduce algorithm in a results file.

    python L3_allreduce/plot.py results/L3_mpi_4ranks.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Reference palette (dataviz skill, light mode), fixed order: series keep their colour across files.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def main(path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(Path(path).read_text())
    algos: dict[str, list[tuple[float, float]]] = {}
    for p in data["points"]:
        if p.get("correct", True):
            algos.setdefault(p["algorithm"], []).append((p["bytes"], p["busbw"] / 1e9))

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    for i, (name, pts) in enumerate(algos.items()):
        x, y = zip(*sorted(pts), strict=True)
        ax.plot(x, y, "-o", lw=2, ms=4, color=SERIES[i % len(SERIES)], label=name)
        ax.annotate(f"{name}  {y[-1]:.2f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("message size per rank (bytes)", color=INK2)
    ax.set_ylabel("bus bandwidth (GB/s)", color=INK2)
    where = "virtual ranks on one GPU" if data.get("virtual") else f"{data['ranks']} ranks"
    ax.set_title(f"All-reduce, {where} ({Path(path).stem})", color=INK, loc="left", fontsize=11)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xlim(right=max(p["bytes"] for p in data["points"]) * 16)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out = Path(path).with_suffix(".png")
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/L3_mpi_4ranks.json")
