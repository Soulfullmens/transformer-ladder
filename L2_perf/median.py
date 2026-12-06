"""Keep the median of several process runs of one version: median.py OUT run1.json run2.json ...

Each run is already the best of many in-process repetitions (bench.c). Across separate processes this shared VM still
varies by 15-40%, so the median run is what gets reported, and every run's time is recorded next to it.
"""

import json
import sys
from pathlib import Path

out, *runs = sys.argv[1:]
results = sorted((json.loads(Path(p).read_text()) for p in runs), key=lambda r: r["seconds"])
med = dict(results[len(results) // 2])
med["process_runs_seconds"] = [r["seconds"] for r in results]
med["correct"] = all(r["correct"] for r in results)
Path(out).write_text(json.dumps(med, indent=2) + "\n")
print(f"  -> {med['version']}: median {med['seconds'] * 1e3:.2f} ms of "
      + ", ".join(f"{r['seconds'] * 1e3:.2f}" for r in results))
