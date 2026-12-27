"""Markdown tables from sweep result rows (see ``experiments.run_benchmark``)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

MODELS = ("gbt", "cnn", "transformer")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def cell_table(rows: list[dict[str, Any]]) -> str:
    """AUC with its 95% interval for every cell and model."""
    by_cell: dict[tuple[Any, ...], dict[str, str]] = defaultdict(dict)
    for r in rows:
        if r["scope"] == "overall":
            key = (r["simulator"], r["knob_noise"], r["knob_latency"], r["knob_bias"])
            by_cell[key][r["model"]] = f"{r['auc']:.3f} ({r['ci_low']:.3f}-{r['ci_high']:.3f})"
    body = [
        [str(k) for k in key] + [found.get(m, "") for m in MODELS]
        for key, found in sorted(by_cell.items())
    ]
    return _table(["simulator", "noise", "latency", "bias", *MODELS], body)


def knob_table(rows: list[dict[str, Any]]) -> str:
    """Mean AUC per knob level and model over the fitted-simulator cells."""
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["scope"] == "overall" and r["simulator"] == "fitted":
            for knob in ("noise", "latency", "bias"):
                grouped[(knob, str(r[f"knob_{knob}"]))][r["model"]].append(r["auc"])
    body = [
        [*key, *(f"{_mean(found[m]):.3f}" for m in MODELS)]
        for key, found in sorted(grouped.items())
    ]
    return _table(["knob", "level", *MODELS], body)


def slice_table(rows: list[dict[str, Any]]) -> str:
    """Mean AUC per maneuver and model over the fitted-simulator cells."""
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    sizes: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["scope"] == "slice" and r["simulator"] == "fitted":
            grouped[r["slice_name"]][r["model"]].append(r["auc"])
            sizes[r["slice_name"]].append(r["n"])
    body = [
        [name.split(":", 1)[1], f"{_mean(sizes[name]):.0f}"]
        + [f"{_mean(found[m]):.3f}" for m in MODELS]
        for name, found in sorted(grouped.items())
    ]
    return _table(["maneuver", "mean segments", *MODELS], body)


def calibration_table(rows: list[dict[str, Any]]) -> str:
    """Mean calibration error before and after isotonic recalibration."""
    body = []
    for model in MODELS:
        found = [
            r
            for r in rows
            if r["scope"] == "overall" and r["simulator"] == "fitted" and r["model"] == model
        ]
        after = [r["ece_after_isotonic"] for r in found if r["ece_after_isotonic"] is not None]
        body.append([model, f"{_mean([r['ece'] for r in found]):.3f}", f"{_mean(after):.3f}"])
    return _table(["model", "ECE", "ECE after isotonic"], body)


def summary(rows: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        [
            "# Sweep summary",
            "AUC on held-out scenes with 95% scene-level bootstrap intervals. Lower is more"
            " realistic; 0.5 means the model cannot tell simulated from real.",
            "## Every cell",
            cell_table(rows),
            "## Mean AUC per error level",
            knob_table(rows),
            "## Mean AUC per maneuver",
            slice_table(rows),
            "## Calibration, mean over cells",
            calibration_table(rows),
            "",
        ]
    )
