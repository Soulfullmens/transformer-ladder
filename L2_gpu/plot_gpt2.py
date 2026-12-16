"""The headline chart: GPT-2 small, batch-1 generation speed on a Tesla T4, ours against Hugging Face.

python L2_gpu/plot_gpt2.py     # reads results/T4_gpt2.json, writes results/T4_gpt2.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
THEIRS, OURS = "#b4b4b4", "#257de0"  # recessive gray for the baselines, one accent for this repo's engine
ROWS = [  # key, label, ours?
    ("hf_fp32", "Hugging Face, FP32", False),
    ("hf_fp16", "Hugging Face, FP16", False),
    ("hf_fp16_compiled", "Hugging Face, FP16, torch.compile + CUDA graphs", False),
    ("ours_fp16", "This repo, CUDA, FP16 weights", True),
    ("ours_int8", "This repo, CUDA, INT8 weights", True),
]


def main() -> None:
    data = json.loads((ROOT / "results/T4_gpt2.json").read_text())["versions"]
    rows = [(lab, data[k], ours) for k, lab, ours in ROWS if k in data][
        ::-1
    ]  # ours at the bottom, next to the axis labels
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    for y, (_lab, v, ours) in enumerate(rows):
        tps = v["tokens_per_s"]
        ax.barh(y, tps, height=0.62, color=OURS if ours else THEIRS, edgecolor="white", linewidth=2)
        note = ""
        if "teacher_perplexity" in v:
            rise = v["teacher_perplexity"] / data["ours_fp16"]["teacher_perplexity"] - 1
            same = v.get("same_tokens_as_hf_fp32", 0) == 200
            note = "  same 200 tokens as HF FP32" if same else f"  perplexity +{100 * rise:.1f}%"
        ax.text(tps + 12, y, f"{tps:,.0f}{note}", va="center", fontsize=9, color=INK,
                fontweight="bold" if ours else "normal")  # fmt: skip
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_xlabel("tokens per second, one sequence (batch 1), after the prompt", color=INK2, fontsize=9)
    ax.set_xlim(0, max(r[1]["tokens_per_s"] for r in rows) * 1.45)
    ax.set_title("GPT-2 small (124M) writing text on one Tesla T4", loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    out = ROOT / "results/T4_gpt2.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
