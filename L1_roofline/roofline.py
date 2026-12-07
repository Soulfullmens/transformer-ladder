"""Roofline plots for the transformer layer.

Attainable FLOP/s = min(peak FLOP/s, arithmetic intensity x memory bandwidth). A kernel's point sits under the roof;
its distance below the roof is the performance left on the table, and which side of the ridge it is on says whether
more bandwidth or more compute would help.

    python L1_roofline/roofline.py                          # CPU: results/cpu_peak.json + L2_*.json
    python L1_roofline/roofline.py --hw hw/t4.json --results 'results/T4_*.json' --bytes 2

Results files (written by L2_perf/bench.c, and by the CUDA/Triton benches in the same format):
    {"version": "...", "seconds": s, "flops": f, "T": ..., "ops": {"qkv": s, "attention": s, ...}}
FLOP and byte counts per op come from spec/layer.py:op_inventory, so every implementation is measured
against the same compulsory traffic, whatever it actually moved.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spec"))
from layer import LayerConfig, op_inventory  # noqa: E402

# Reference palette (dataviz skill, light mode): two categorical slots + text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def load_results(pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(pattern)):
        r = json.loads(Path(p).read_text())
        if r.get("correct", True):
            out.append(r)
    return out


def roof(hw: dict, r: dict | None = None) -> float:
    """Compute ceiling for a result: BF16 versions run on the matrix engine (AMX) when the machine has one."""
    if r is not None and r.get("precision") == "bf16" and "peak_flops_amx_bf16" in hw:
        return hw["peak_flops_amx_bf16"]
    return hw["peak_flops"]


def el_bytes(r: dict, default: int) -> int:
    return 2 if r.get("precision") == "bf16" else default


def attainable(hw: dict, intensity: float, r: dict | None = None) -> float:
    return min(roof(hw, r), intensity * hw["dram_bw"])


def summarize(hw: dict, results: list[dict], bytes_per_el: int) -> str:
    lines = [f"roofs: FP32 {hw['peak_flops'] / 1e9:.0f} GFLOP/s"
             + (f", AMX BF16 {hw['peak_flops_amx_bf16'] / 1e9:.0f} GFLOP/s" if "peak_flops_amx_bf16" in hw else "")
             + f", DRAM {hw['dram_bw'] / 1e9:.1f} GB/s", ""]
    lines.append(f"{'version':<18}{'prec':>5}{'ms':>10}{'GFLOP/s':>10}{'% of roof':>11}")
    for r in results:
        cfg = LayerConfig(T=r["T"], d=r["d"], H=r["H"], F=r["F"])
        inv = op_inventory(cfg, el_bytes(r, bytes_per_el))
        fl = sum(o["flops"] for o in inv)
        by = sum(o["bytes"] for o in inv)
        perf = fl / r["seconds"]
        lines.append(f"{r['version']:<18}{r.get('precision', 'fp32'):>5}{r['seconds'] * 1e3:>10.2f}{perf / 1e9:>10.1f}"
                     f"{100 * perf / attainable(hw, fl / by, r):>10.1f}%")
    best = min(results, key=lambda r: r["seconds"])
    lines += ["", f"per-op, {best['version']}:", f"{'op':<14}{'FLOP/B':>8}{'GFLOP/s':>10}{'% of roof':>11}{'bound':>9}"]
    cfg = LayerConfig(T=best["T"], d=best["d"], H=best["H"], F=best["F"])
    for o in op_inventory(cfg, el_bytes(best, bytes_per_el)):
        t = best["ops"].get(o["op"])
        if not t:
            continue
        perf = o["flops"] / t
        bound = "memory" if o["intensity"] < roof(hw, best) / hw["dram_bw"] else "compute"
        lines.append(f"{o['op']:<14}{o['intensity']:>8.1f}{perf / 1e9:>10.1f}"
                     f"{100 * perf / attainable(hw, o['intensity'], best):>10.1f}%{bound:>9}")
    return "\n".join(lines)


def _label_column(ax, pts: list[tuple[float, float, str]], x_text: float, min_ratio: float = 1.22) -> None:
    """Direct labels in a column at x_text, spaced at least min_ratio apart in y (log axis), with leader lines."""
    pts = sorted(pts, key=lambda p: p[1])
    ys: list[float] = []
    for _, y, _ in pts:
        ys.append(max(y, ys[-1] * min_ratio) if ys else y)
    shift = (pts[-1][1] / ys[-1]) ** 0.5 if ys[-1] > pts[-1][1] else 1.0  # recentre the column on the points
    for (x, y, text), yl in zip(pts, ys, strict=True):
        ax.annotate(text, (x, y), xytext=(x_text, yl * shift), textcoords="data", va="center", fontsize=8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6, "shrinkA": 2, "shrinkB": 5})


def _axes(ax, hw: dict, title: str) -> None:
    import numpy as np

    x = np.logspace(-1, 3.5, 200)
    ax.loglog(x, [attainable(hw, i) / 1e9 for i in x], color=INK, lw=2)
    ridge = hw["peak_flops"] / hw["dram_bw"]
    if "peak_flops_amx_bf16" in hw:  # label just right of the ridge, clear of the points further right
        ax.annotate(f"FP32 {hw['peak_flops'] / 1e9:.0f}", (ridge, hw["peak_flops"] / 1e9), ha="left",
                    va="bottom", color=INK2, fontsize=9, xytext=(6, 3), textcoords="offset points")
    else:
        ax.annotate(f"peak {hw['peak_flops'] / 1e9:.0f} GFLOP/s", (x[-1], hw["peak_flops"] / 1e9), ha="right",
                    va="bottom", color=INK2, fontsize=9, xytext=(0, 4), textcoords="offset points")
    ax.annotate(f"DRAM {hw['dram_bw'] / 1e9:.0f} GB/s", (0.3, 0.3 * hw["dram_bw"] / 1e9), color=INK2, fontsize=9,
                xytext=(6, -12), textcoords="offset points")
    ax.axvline(ridge, color=GRID, lw=1, zorder=0)
    if "peak_flops_amx_bf16" in hw:
        amx = hw["peak_flops_amx_bf16"]
        ax.loglog(x, [min(amx, i * hw["dram_bw"]) / 1e9 for i in x], color=INK, lw=1.2, ls="--")
        ax.annotate(f"AMX BF16 {amx / 1e12:.1f} TFLOP/s", (x[-1], amx / 1e9), ha="right", va="bottom", color=INK2,
                    fontsize=9, xytext=(0, 4), textcoords="offset points")
    ax.set_xlabel("arithmetic intensity (FLOP / byte of compulsory DRAM traffic)", color=INK2)
    ax.set_ylabel("GFLOP/s", color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def plot(hw: dict, results: list[dict], bytes_per_el: int, out: Path, label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    # Left: every version of the whole layer. Same intensity (same work), so the ladder is a vertical climb.
    _axes(a1, hw, f"Whole layer, every version ({label})")
    pts = []
    for r in results:
        cfg = LayerConfig(T=r["T"], d=r["d"], H=r["H"], F=r["F"])
        inv = op_inventory(cfg, el_bytes(r, bytes_per_el))
        ai = sum(o["flops"] for o in inv) / sum(o["bytes"] for o in inv)
        perf = sum(o["flops"] for o in inv) / r["seconds"] / 1e9
        a1.plot(ai, perf, "o", ms=8, color=ORANGE if r.get("precision") == "bf16" else BLUE, mec="white", mew=2,
                zorder=3)
        pts.append((ai, perf, f"{r['version']}  {perf:,.0f}"))
    _label_column(a1, pts, max(p[0] for p in pts) * 2.2, min_ratio=1.45)
    a1.plot([], [], "o", color=BLUE, label="FP32 (vector FMA)")
    if any(r.get("precision") == "bf16" for r in results):
        a1.plot([], [], "o", color=ORANGE, label="BF16 (AMX)")
    a1.legend(loc="upper left", frameon=False, fontsize=8)
    # Right: each op of the fastest version, at its own intensity.
    best = min(results, key=lambda r: r["seconds"])
    _axes(a2, hw, f"Per op, {best['version']} ({label})")
    cfg = LayerConfig(T=best["T"], d=best["d"], H=best["H"], F=best["F"])
    hi, lo = [], []
    for o in op_inventory(cfg, el_bytes(best, bytes_per_el)):
        t = best["ops"].get(o["op"])
        if not t:
            continue
        perf = o["flops"] / t / 1e9
        color = ORANGE if best.get("precision") == "bf16" else BLUE
        a2.plot(o["intensity"], perf, "o", ms=8, color=color, mec="white", mew=2, zorder=3)
        (hi if o["intensity"] > 10 else lo).append((o["intensity"], perf, f"{o['op']}  {perf:.0f}"))
    if hi:
        _label_column(a2, hi, max(p[0] for p in hi) * 2.5, min_ratio=1.25)
        a2.set_ylim(top=roof(hw, best) / 1e9 * 1.6)
    if lo:
        _label_column(a2, lo, 3.0, min_ratio=1.4)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


def plot_speedup(results: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = results[0]["seconds"]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(results) + 1.2), dpi=150)
    names = [r["version"] for r in results][::-1]
    ms = [r["seconds"] * 1e3 for r in results][::-1]
    colors = [ORANGE if r.get("precision") == "bf16" else BLUE for r in results][::-1]
    ax.barh(names, ms, color=colors, height=0.6)
    if ORANGE in colors:
        ax.barh([], [], color=BLUE, label="FP32")
        ax.barh([], [], color=ORANGE, label="BF16 (AMX)")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_xscale("log")
    for n, v in zip(names, ms, strict=True):
        ax.annotate(f"{v:,.1f} ms   {base * 1e3 / v:,.0f}x", (v, n), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xlim(right=max(ms) * 8)
    ax.set_xlabel("time for one forward pass of the layer (ms, log scale)", color=INK2)
    ax.set_title("Layer 2: one transformer layer in C, version by version", color=INK, loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


def plot_points(hw: dict, pts: list[dict], out: Path, title: str) -> None:
    """Kernel points (from a {"points": [...]} file, e.g. the CUDA GEMM ladder) on a roofline with one compute
    ceiling per precision: the FP32 kernels are judged against the FP32 roof, tensor-core kernels against theirs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    _axes(ax, hw, title)
    x = np.logspace(-1, 3.5, 200)
    if "peak_flops_fp32" in hw and hw["peak_flops_fp32"] < hw["peak_flops"]:
        ax.loglog(x, [min(hw["peak_flops_fp32"], i * hw["dram_bw"]) / 1e9 for i in x], color=INK2, lw=1.2, ls="--")
        # Label at the FP32 ridge, left of the kernel points, so it never sits on their label column.
        ridge32 = hw["peak_flops_fp32"] / hw["dram_bw"]
        ax.annotate(f"FP32 {hw['peak_flops_fp32'] / 1e12:.1f} TFLOP/s", (ridge32, hw["peak_flops_fp32"] / 1e9),
                    ha="right", va="bottom", color=INK2, fontsize=9, xytext=(-4, 4), textcoords="offset points")
    color = {"fp32": BLUE, "fp16": ORANGE}
    labels = []
    for p in pts:
        ai, perf = p["flops"] / p["bytes"], p["flops"] / p["seconds"] / 1e9
        ax.plot(ai, perf, "o", ms=7, color=color.get(p.get("dtype"), BLUE), mec="white", mew=1.5, zorder=3)
        labels.append((ai, perf, f"{p['label']} ({p.get('shape', '')})  {perf:,.0f}"))
    _label_column(ax, labels, max(lab[0] for lab in labels) * 2.5, min_ratio=1.2)
    for dt, c in color.items():
        ax.plot([], [], "o", color=c, label=dt)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hw", default=str(ROOT / "results/cpu_peak.json"))
    ap.add_argument("--results", default=str(ROOT / "results/L2_v*.json"))
    ap.add_argument("--bytes", type=int, default=4, help="bytes per element (4 = fp32, 2 = fp16)")
    ap.add_argument("--out", default=str(ROOT / "results/roofline_cpu.png"))
    ap.add_argument("--speedup-out", default=str(ROOT / "results/speedup_cpu.png"))
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--points", help="a {\"points\": [...]} kernel results file (e.g. results/T4_gemm.json)")
    args = ap.parse_args()

    hw = json.loads(Path(args.hw).read_text())
    if args.points:
        pts = [p for p in json.loads(Path(args.points).read_text())["points"] if p.get("correct", True)]
        ridge = hw["peak_flops"] / hw["dram_bw"]
        for p in pts:
            ai, perf = p["flops"] / p["bytes"], p["flops"] / p["seconds"]
            roof = hw.get("peak_flops_fp32", hw["peak_flops"]) if p.get("dtype") == "fp32" else hw["peak_flops"]
            att = min(roof, ai * hw["dram_bw"])
            print(f"{p['label']:<16}{p.get('shape', ''):<6}{ai:>8.1f} FLOP/B{perf / 1e9:>10.0f} GFLOP/s"
                  f"{100 * perf / att:>7.1f}% of roof  (ridge {ridge:.0f})")
        if not args.no_plot:
            out = Path(args.out if args.out != str(ROOT / "results/roofline_cpu.png")
                       else str(Path(args.points).with_suffix(".png")))
            plot_points(hw, pts, out, f"{Path(args.points).stem} on {hw.get('name', 'hw')}")
        return
    results = load_results(args.results)
    if not results:
        sys.exit(f"no correct results match {args.results}")
    print(summarize(hw, results, args.bytes))
    if not args.no_plot:
        plot(hw, results, args.bytes, Path(args.out), hw.get("name", "hw"))
        if args.speedup_out:
            plot_speedup(results, Path(args.speedup_out))


if __name__ == "__main__":
    main()
