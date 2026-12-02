"""Compare hgam's and mgcv's large-frame benchmark JSON against the gates of docs/PRIORITIES.md.

Reads the files ``benchmarks/large_frame.py`` and ``benchmarks/large_frame.R`` write and checks, on the same
frame (``frame_check`` and ``rows`` must agree exactly, or nothing else is compared):

- the key-result gates: structure (term labels, coefficient count, number of smoothing parameters) exact; the
  linear predictor at the sampled rows, 1e-3 absolute; per-term edf, 0.05 absolute or 1% of mgcv's, whichever
  is larger; standard errors of the linear predictor at the sampled rows, 1% relative; both fits converged;
- the run-time gate: hgam's median wall time no slower than mgcv's;
- the memory gate: hgam's peak resident memory at most 8 GB (8e9 bytes), checked from 30 million rows, where
  PRIORITIES sets it, and reported below that.

Prints a Markdown table and exits 1 on any miss, 2 when the two files are not for the same frame.

Usage: uv run python benchmarks/compare.py HGAM.json MGCV.json
"""

import json
import sys
from pathlib import Path

import numpy as np

MEMORY_GATE_MB = 8e9 / 2**20  # 8 GB, in the MiB both scripts report
MEMORY_GATE_FROM_N = 30_000_000


def compare(hgam: dict, mgcv: dict) -> tuple[list[tuple[str, str, str, bool | None]], bool]:
    """Rows of (quantity, measured, gate, passed); passed is None for a reported, ungated row."""
    rows: list[tuple[str, str, str, bool | None]] = []

    def add(quantity: str, measured: str, gate: str, passed: bool | None) -> None:
        rows.append((quantity, measured, gate, passed))

    add("n", f"{hgam['n']:,} / {mgcv['n']:,}", "equal", hgam["n"] == mgcv["n"])
    add(
        "converged",
        f"{hgam['converged']} / {mgcv['converged']}",
        "both",
        hgam["converged"] and mgcv["converged"],
    )
    add(
        "term labels",
        "equal" if hgam["labels"] == mgcv["labels"] else f"{hgam['labels']} / {mgcv['labels']}",
        "exact",
        hgam["labels"] == mgcv["labels"],
    )
    add("coefficients", f"{hgam['n_coef']} / {mgcv['n_coef']}", "exact", hgam["n_coef"] == mgcv["n_coef"])
    add("smoothing parameters", f"{hgam['n_sp']} / {mgcv['n_sp']}", "exact", hgam["n_sp"] == mgcv["n_sp"])

    eta = np.max(np.abs(np.asarray(hgam["eta"]) - np.asarray(mgcv["eta"])))
    add("eta, max abs difference", f"{eta:.2e}", "1e-3", bool(eta < 1e-3))
    se = np.max(np.abs(np.asarray(hgam["se"]) / np.asarray(mgcv["se"]) - 1))
    add("se of eta, max rel difference", f"{se:.2e}", "1e-2", bool(se < 1e-2))

    if set(hgam["edf"]) != set(mgcv["edf"]):
        add("edf terms", f"{sorted(hgam['edf'])} / {sorted(mgcv['edf'])}", "same terms", False)
    else:
        worst, worst_label, ok = 0.0, "", True
        for label, ref in mgcv["edf"].items():
            diff = abs(hgam["edf"][label] - ref)
            gate = max(0.05, 0.01 * ref)
            ok = ok and diff <= gate
            if diff / gate >= worst:
                worst, worst_label = diff / gate, label
        diff = abs(hgam["edf"][worst_label] - mgcv["edf"][worst_label])
        add("per-term edf, worst share of gate", f"{worst:.2e} ({worst_label}, {diff:.2e})", "0.05 or 1%", ok)

    ratio = hgam["time_s"] / mgcv["time_s"]
    add(
        "wall time, median (s)",
        f"{hgam['time_s']:.2f} / {mgcv['time_s']:.2f} (x{ratio:.2f})",
        "hgam <= mgcv",
        bool(ratio <= 1),
    )
    gated = hgam["n"] >= MEMORY_GATE_FROM_N
    add(
        "peak RSS (MB)",
        f"{hgam['peak_rss_mb']:.0f} / {mgcv['peak_rss_mb']:.0f}",
        f"hgam <= {MEMORY_GATE_MB:.0f}" + ("" if gated else " (from 3e7 rows)"),
        bool(hgam["peak_rss_mb"] <= MEMORY_GATE_MB) if gated else None,
    )
    return rows, all(passed is not False for *_, passed in rows)


def markdown(rows: list[tuple[str, str, str, bool | None]], header: str) -> str:
    mark = {True: "pass", False: "**MISS**", None: "reported"}
    lines = [header, "", "| Quantity | hgam / mgcv | Gate | Result |", "|---|---|---|---|"]
    lines += [f"| {q} | {m} | {g} | {mark[p]} |" for q, m, g, p in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    hgam, mgcv = (json.loads(Path(p).read_text()) for p in argv)
    if hgam["frame_check"] != mgcv["frame_check"] or hgam["rows"] != mgcv["rows"]:
        print("Not the same frame: frame_check or rows differ.", file=sys.stderr)
        print(f"hgam {hgam['frame_check']}\nmgcv {mgcv['frame_check']}", file=sys.stderr)
        return 2
    rows, ok = compare(hgam, mgcv)
    header = (
        f"### Large-frame benchmark, n = {hgam['n']:,}: hgam {hgam['version']}, mgcv {mgcv['version']}"
        f" ({'all gates met' if ok else 'a gate is missed'})"
    )
    print(markdown(rows, header))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
