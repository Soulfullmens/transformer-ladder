"""Summarise the nvidia-smi samples `make gpu` records while the peak benchmark runs (results/T4_clocks.csv).

A T4 is capped at 70 W. Under a full FMA or tensor-core load it can lower its SM clock below the 1590 MHz boost clock,
and every FLOP/s roof it reaches falls in proportion. This prints the clock and power while the GPU was busy, so the
measured roofs can be read against the clock they ran at.

    python L1_roofline/clocks.py results/T4_clocks.csv
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path


def num(s: str) -> float:
    return float(s.strip().split()[0])


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/T4_clocks.csv")
    rows = list(csv.reader(path.open()))
    # Columns in the order the Makefile's --query-gpu asks for them (nvidia-smi renames some headers, e.g.
    # clocks.sm -> clocks.current.sm, so position is the reliable key).
    col = {k: i for i, k in enumerate(["timestamp", "utilization.gpu", "clocks.sm", "clocks.max.sm", "power.draw",
                                       "power.limit", "temperature.gpu"])}
    busy = []
    for r in rows[1:]:
        try:
            if num(r[col["utilization.gpu"]]) >= 90:
                busy.append({k: num(r[col[k]]) for k in ("clocks.sm", "clocks.max.sm", "power.draw", "power.limit",
                                                         "temperature.gpu")})
        except (ValueError, IndexError, KeyError):
            continue  # "[N/A]" fields or a line cut off when the sampler was stopped
    if not busy:
        print(f"{path}: no samples with the GPU busy")
        return
    clk = [b["clocks.sm"] for b in busy]
    pw = [b["power.draw"] for b in busy]
    summary = {
        "busy_samples": len(busy),
        "sm_clock_mhz_median": statistics.median(clk),
        "sm_clock_mhz_min": min(clk),
        "sm_clock_mhz_max_allowed": busy[0]["clocks.max.sm"],
        "power_w_median": statistics.median(pw),
        "power_limit_w": busy[0]["power.limit"],
        "temperature_c_max": max(b["temperature.gpu"] for b in busy),
    }
    print(f"while busy ({len(busy)} samples): SM clock median {summary['sm_clock_mhz_median']:.0f} MHz "
          f"(min {summary['sm_clock_mhz_min']:.0f}, max allowed {summary['sm_clock_mhz_max_allowed']:.0f}), "
          f"power median {summary['power_w_median']:.1f} W of {summary['power_limit_w']:.0f} W, "
          f"up to {summary['temperature_c_max']:.0f} C")
    out = path.with_suffix(".json")
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
