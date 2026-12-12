"""Compare the large-frame benchmark's two JSON files against the gates of docs/PRIORITIES.md.

Usage: ``python benchmarks/compare.py HGAM.json MGCV.json``

Checks the key results (structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%, whichever is
larger; se 1% relative) and the run-time and memory gates of "Run time and memory on large data" (hgam's
median time at most 2.5 times mgcv's on the synthetic frame and no slower on the whole-year frame or private
data; within 2.5 times on the production frame; hgam's peak resident memory 8 GB or less, gated at 30 million
rows and above (9 million on the production frame), reported below; time
and memory are reported, not gated, for ``[fast]`` or an override). Prints a Markdown table
(``bench.yml`` writes it to the job summary) and exits 1 on any miss. Per-term edf is gated term by term,
which docs/PRIORITIES.md allows only for a full-rank fit, so the rank of both fits is checked first (full
under ``select=TRUE``, as the exit fit is in section 14). The smoothing parameters are recorded, not gated
(not a key result).
"""

import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

MEMORY_GATE_MB = 8 * 1024.0
MEMORY_GATE_N = 30_000_000
MEMORY_GATE_N_BY_FRAME = {"production": 9_000_000}
"""Where the memory gate starts, by frame: 3e7 rows (0.2), except the production frame, gated at its own
size, 9e6 rows (docs/PRIORITIES.md, "The production specification")."""


@dataclass(frozen=True)
class Row:
    quantity: str
    value: str
    gate: str
    ok: bool


def key_result_rows(h: dict[str, Any], m: dict[str, Any]) -> list[Row]:
    """The key-result gates of docs/PRIORITIES.md, hgam's file ``h`` against mgcv's ``m``."""
    rows = [
        Row("n", f"{h['n']} / {m['n']}", "equal", h["n"] == m["n"]),
        Row(
            "frame",
            f"{h.get('frame', 'synthetic')} / {m.get('frame', 'synthetic')}",
            "equal",
            h.get("frame", "synthetic") == m.get("frame", "synthetic") or "frame" not in m,
        ),
        Row("sampled rows", f"{len(h['rows'])}", "equal", h["rows"] == m["rows"]),
        Row(
            "converged",
            f"{h['converged']} / {m['converged']}",
            "both",
            bool(h["converged"] and m["converged"]),
        ),
        Row("term labels", f"{len(h['labels'])}", "exact", h["labels"] == m["labels"]),
        Row("coefficients", f"{h['n_coef']} / {m['n_coef']}", "exact", h["n_coef"] == m["n_coef"]),
        Row("smoothing parameters", f"{h['n_sp']} / {m['n_sp']}", "exact", h["n_sp"] == m["n_sp"]),
        Row(
            "rank",
            f"{h['rank']} / {m['rank']}",
            "full on both (per-term edf identified)",
            h["rank"] == h["n_coef"] and m["rank"] == m["n_coef"],
        ),
    ]
    if h["rows"] != m["rows"] or len(h["eta"]) != len(m["eta"]):
        return rows
    eta = float(np.max(np.abs(np.asarray(h["eta"]) - np.asarray(m["eta"]))))
    rows.append(Row("eta, max abs", f"{eta:.2e}", "1e-3 abs", eta <= 1e-3))
    se = float(np.max(np.abs(np.asarray(h["se"]) / np.asarray(m["se"]) - 1.0)))
    rows.append(Row("se, max rel", f"{se:.2e}", "1% rel", se <= 1e-2))
    same_terms = set(h["edf"]) == set(m["edf"])
    rows.append(Row("edf terms", f"{len(h['edf'])} / {len(m['edf'])}", "same labels", same_terms))
    if same_terms:
        worst, label = 0.0, ""
        ok = True
        for term, ref in m["edf"].items():
            diff = abs(float(h["edf"][term]) - float(ref))
            width = max(0.05, 0.01 * abs(float(ref)))
            ok = ok and diff <= width
            if diff / width >= worst:
                worst, label = diff / width, f"{term}: {diff:.2e}"
        rows.append(Row("per-term edf, worst share of gate", f"{worst:.2e} ({label})", "<= 1", ok))
    return rows


TIME_RATIO = {"synthetic": 2.5, "whole_years": 1.0, "private": 1.0, "production": 2.5}
"""The largest hgam / mgcv time ratio each frame may show (docs/PRIORITIES.md, revised 2026-12-11 on PR #105):
within 2.5x on the synthetic frame, no slower on whole years. Private data (``compare_private.py``) is
held to "no slower" too, as whole-year experience data are. A record without ``frame`` is the synthetic
frame, as every record was before the field. The production frame (``production_frame.py``, PLAN 0.3) is held
to 2.5x (docs/PRIORITIES.md, "The production specification")."""
DEFAULT_DISTINCT_SHARE = 0.9


def default_configuration(h: dict[str, Any]) -> bool:
    """Whether hgam's record is the default install and configuration, which the time and memory gates cover:
    no compiled kernel (``[fast]``), no ``kernel_all_rows``, no ``distinct_share`` override."""
    return (
        not h.get("kernel", False)
        and not h.get("kernel_all_rows", False)
        and h.get("distinct_share", DEFAULT_DISTINCT_SHARE) == DEFAULT_DISTINCT_SHARE
    )


def run_time_rows(h: dict[str, Any], m: dict[str, Any]) -> list[Row]:
    """The run-time and memory gates of docs/PRIORITIES.md ("Run time and memory on large data")."""
    frame = h.get("frame", "synthetic")
    limit = TIME_RATIO[frame]
    default = default_configuration(h)
    ratio = h["time_s"] / m["time_s"]
    rows = [
        Row(
            "time_s, median (hgam / mgcv)",
            f"{h['time_s']:.2f} / {m['time_s']:.2f} = {ratio:.2f}",
            (f"at most {limit:g}x ({frame} frame)" if limit != 1.0 else f"hgam no slower ({frame} frame)")
            if default
            else "reported ([fast] or an override: not gated)",
            ratio <= limit or not default,
        )
    ]
    gate_n = MEMORY_GATE_N_BY_FRAME.get(frame, MEMORY_GATE_N)
    gated = h["n"] >= gate_n and default
    rows.append(
        Row(
            "peak_rss_mb (hgam / mgcv)",
            f"{h['peak_rss_mb']:.0f} / {m['peak_rss_mb']:.0f}",
            "hgam <= 8192 MB"
            if gated
            else (
                f"reported (gated at {gate_n:.0e} rows)"
                if default
                else "reported ([fast] or an override: not gated)"
            ),
            h["peak_rss_mb"] <= MEMORY_GATE_MB or not gated,
        )
    )
    return rows


def table(rows: list[Row]) -> str:
    lines = ["| Quantity | hgam vs mgcv | Gate | Result |", "|---|---|---|---|"]
    lines += [f"| {r.quantity} | {r.value} | {r.gate} | {'pass' if r.ok else '**miss**'} |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(args[0]) as fh:
        h = json.load(fh)
    with open(args[1]) as fh:
        m = json.load(fh)
    rows = key_result_rows(h, m) + run_time_rows(h, m)
    print(f"## Large-frame benchmark, n = {h['n']}, {h.get('frame', 'synthetic')} frame\n")
    print(f"hgam {h.get('version', '?')} against mgcv {m.get('version', '?')}.\n")
    if "kernel" in h:
        print(
            f"hgam's X'WX: compiled kernel {'on' if h['kernel'] else 'off'} (extra 'fast'), "
            f"DISTINCT_SHARE {h['distinct_share']}, kernel_all_rows {h.get('kernel_all_rows', False)}.\n"
        )
    print(table(rows))
    missed = [r.quantity for r in rows if not r.ok]
    print("\nAll gates met." if not missed else f"\nMissed: {', '.join(missed)}.")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
