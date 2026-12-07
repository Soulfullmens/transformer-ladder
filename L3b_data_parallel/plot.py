"""Plot the data-parallel training results: results/L3b_training.png.

    python L3b_data_parallel/plot.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
# Categorical slots 1-5 of the reference palette (validated for colour-blind separation); fixed order, never cycled.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODES = ["allreduce", "allreduce+overlap", "zero1+overlap"]
MARK = ["o", "s", "D"]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (a) loss curves: the same global batch on 1, 2, 4 ranks
    ax = axes[0, 0]
    eq = {P: json.loads((RES / f"L3b_equiv_P{P}.json").read_text()) for P in (1, 2, 4)}
    base = eq[1]["loss"]
    worst = max(abs(a - b) / b for P in (2, 4) for a, b in zip(eq[P]["loss"], base, strict=True))
    for i, (P, ls, mk) in enumerate([(1, "-", "o"), (2, "--", "s"), (4, ":", "D")]):
        loss = eq[P]["loss"]
        ax.plot(range(len(loss)), loss, ls, color=C[i], lw=2, marker=mk, ms=8 - 2 * i, markevery=7,
                label=f"{P} rank{'s' if P > 1 else ''} x {4 // P} sample{'s' if P < 4 else ''}")
    ax.set_xlabel("step", color=INK2)
    ax.set_ylabel("loss  (0.5 mean squared error to the teacher)", color=INK2)
    ax.legend(frameon=False)
    ax.text(0.98, 0.62, f"same global batch of 4\ncurves coincide: max relative\ndifference {worst:.1e}",
            transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=9)
    style(ax, "Correctness: splitting the batch over ranks changes nothing")

    runs = json.loads((RES / "L3b_scaling.json").read_text())["runs"]

    def get(T, P, mode):
        return next(r for r in runs if r["T"] == T and r["ranks"] == P and r["mode"] == mode)

    # (b), (c) weak scaling, 1 sample per rank
    for ax, T in ((axes[0, 1], 256), (axes[1, 0], 64)):
        Ps = [1, 2, 4]
        one = get(T, 1, "allreduce")["tokens_per_s"]
        ax.plot(Ps, [one * p for p in Ps], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(4, one * 4, " ideal", color=INK2, va="center", fontsize=9)
        for i, mode in enumerate(MODES):
            y = [get(T, p, mode)["tokens_per_s"] for p in Ps]
            ax.plot(Ps, y, color=C[i], lw=2, marker=MARK[i], ms=8, label=mode)
            ax.annotate(f"{y[-1]:.0f}  ({y[-1] / (4 * one):.0%})", (4, y[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_xticks(Ps)
        ax.set_xlim(0.8, 5.2)
        ax.set_xlabel("ranks (processes), 1 sample of T tokens each", color=INK2)
        ax.set_ylabel("training tokens / s", color=INK2)
        ax.set_ylim(0, one * 4.4)
        ax.legend(frameon=False, loc="upper left")
        heavy = "compute-heavy" if T == 256 else "communication-heavy"
        style(ax, f"Weak scaling, T = {T} ({heavy}); label: tokens/s at 4 ranks (efficiency)")

    # (d) where a step's time goes, T = 64
    ax = axes[1, 1]
    parts = [("forward", "forward"), ("backward", "backward"), ("comm_exposed", "comm (not hidden)"),
             ("optimizer", "AdamW"), ("weight_gather", "weight all-gather")]
    labels, x = [], 0
    for P in (2, 4):
        for mode in MODES:
            med = get(64, P, mode)["median_seconds"]
            bottom = 0
            for j, (k, name) in enumerate(parts):
                v = med[k] * 1e3
                ax.bar(x, v, bottom=bottom, color=C[j], width=0.7, edgecolor="white", linewidth=2,
                       label=name if x == 0 else None)
                bottom += v
            ax.text(x, bottom + 2, f"{med['step'] * 1e3:.0f} ms", ha="center", color=INK, fontsize=9)
            wrapped = mode.replace("+", "+\n")
            labels.append(f"P={P}\n{wrapped}")
            x += 1
        x += 0.5
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], labels, fontsize=8)
    ax.set_ylabel("median ms per step (label: whole step)", color=INK2)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    style(ax, "Where a step goes, T = 64")

    fig.tight_layout()
    out = RES / "L3b_training.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
