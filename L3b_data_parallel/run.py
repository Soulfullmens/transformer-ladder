"""Run the data-parallel training experiments and write results/L3b_*.json. Run from the repo root via `make dp`.

1. Correctness: the same global batch of 4 split over P = 1, 2, 4 ranks must give the same loss curve.
2. Weak scaling: 1 sample per rank, P = 1, 2, 4, for three ways of handling the gradients:
     allreduce          backward, then all-reduce everything, then AdamW on every rank     (plain DDP)
     allreduce+overlap  all-reduce buckets on a comm thread during the backward pass        (DDP with buckets)
     zero1+overlap      reduce-scatter buckets during backward, AdamW on 1/P, all-gather    (ZeRO stage 1)
   at T = 256 (compute-heavy) and T = 64 (communication-heavy). Each point is run 3 times (separate processes) and
   the run with the median throughput is kept, because this shared VM is noisy.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXE = ROOT / "bin" / "dp_train"
MODES = {"allreduce": (0, 0), "allreduce+overlap": (1, 0), "zero1+overlap": (1, 1)}


def build() -> None:
    EXE.parent.mkdir(exist_ok=True)
    subprocess.run(["mpicc", "-O3", "-march=native", "-Wall", "-pthread", str(ROOT / "L3b_data_parallel/dp_train.c"),
                    "-o", str(EXE), "-lm"], check=True)


def run(P: int, out: Path, **opts) -> dict:
    flags = os.environ.get("MPIFLAGS", "").split()
    cmd = ["mpirun", *flags, "--oversubscribe", "--bind-to", "none", "-np", str(P), str(EXE), "--out", str(out)]
    for k, v in opts.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    print(r.stdout.strip().splitlines()[-2])
    return json.loads(out.read_text())


def main() -> None:
    build()
    tmp = Path(tempfile.mkdtemp())

    print("== correctness: global batch 4 on 1, 2, 4 ranks ==")
    base = None
    for P in (1, 2, 4):
        ov, z = (0, 0) if P == 1 else (1, 1)
        res = run(P, RES / f"L3b_equiv_P{P}.json", T=256, batch=4, steps=50, overlap=ov, zero=z)
        if base is None:
            base = res
        diff = max(abs(a - b) / b for a, b in zip(res["loss"], base["loss"], strict=True))
        print(f"   P={P}: max relative loss difference vs P=1: {diff:.2e}")

    runs = []
    for T, steps in ((256, 25), (64, 40)):
        for P in (1, 2, 4):
            for mode, (ov, z) in MODES.items():
                print(f"== T={T} P={P} {mode} ==")
                reps = [run(P, tmp / "r.json", T=T, batch=P, steps=steps, warmup=5, overlap=ov, zero=z)
                        for _ in range(3)]
                tps = [r["tokens_per_s"] for r in reps]
                keep = reps[tps.index(statistics.median(tps))]
                keep.pop("loss")
                runs.append({"mode": mode, "process_runs_tokens_per_s": tps, **keep})
    out = RES / "L3b_scaling.json"
    out.write_text(json.dumps({"runs": runs}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
