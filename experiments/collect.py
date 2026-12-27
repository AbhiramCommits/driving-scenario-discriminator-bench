"""Join sweep cells that ran separately and draw the sweep figures.

``python -m experiments.collect CELLS_DIR OUT_DIR`` reads every
``results.parquet`` and ``cells.json`` below CELLS_DIR and writes
``results.csv``, ``cells.json``, ``summary.md`` and the figures to OUT_DIR.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from experiments.run_benchmark import make_figures
from experiments.summarize import summary


def main(cells_dir: str, out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    cells: dict[str, Any] = {}
    for path in sorted(Path(cells_dir).rglob("results.parquet")):
        rows += pq.read_table(path).to_pylist()
        cells |= json.loads((path.parent / "cells.json").read_text())
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "cells.json").write_text(json.dumps(cells, indent=2, sort_keys=True) + "\n")
    (out / "summary.md").write_text(summary(rows))
    make_figures(out, rows, {}, figures_dir=out)
    print(f"{len(cells)} cells, {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
