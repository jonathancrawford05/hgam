"""Compare the large-frame benchmark's two JSON files against the gates of docs/PRIORITIES.md.

Usage: ``python benchmarks/compare.py HGAM.json MGCV.json``

Checks the key results (structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%, whichever is
larger; se 1% relative) and the run-time and memory gates of "Run time and memory on large data" (hgam's
median time at most 2.5 times mgcv's on the synthetic frame and no slower on the whole-year frame or private
data; hgam's peak resident memory 8 GB or less, gated at 30 million rows and above, reported below; time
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
"""The production frame's memory gate applies at 9 x 10^6 rows (docs/PRIORITIES.md, 0.3); the others' at
3 x 10^7."""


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


def deviance_rows(h: dict[str, Any], m: dict[str, Any]) -> list[Row]:
    """``summary``'s deviance figures, when both records carry them: the residual and null deviance, deviance
    explained and ``r.sq``, each as hgam / mgcv. Reported, not gated: none is a key result
    (docs/PRIORITIES.md). The null deviance follows each path as mgcv sets it (a discrete ``bam`` ignores the
    offset; finding 0006), so with the residual deviance equal, deviance explained agrees too."""
    if "null_deviance" not in h or "null_deviance" not in m:
        return []
    rows = []
    for key, name in (("deviance", "deviance"), ("null_deviance", "null deviance")):
        rel = abs(float(h[key]) / float(m[key]) - 1.0)
        rows.append(
            Row(f"{name}, rel", f"{float(h[key]):.6g} / {float(m[key]):.6g} ({rel:.2e})", "reported", True)
        )
    for key, name in (("dev_expl", "deviance explained"), ("r_sq", "r.sq (adj)")):
        diff = abs(float(h[key]) - float(m[key]))
        rows.append(
            Row(f"{name}, abs", f"{float(h[key]):.4f} / {float(m[key]):.4f} ({diff:.2e})", "reported", True)
        )
    return rows


def summary_rows(h: dict[str, Any], m: dict[str, Any]) -> list[Row]:
    """The smooth-term rows of ``summary`` (docs/PRIORITIES.md: Ref.df exact, Chi.sq 1% relative, p-value
    1e-3 absolute or 1% relative), when both records carry them (``production_frame``'s). The random-effect
    rows (``reTest`` on bam's ``b$R``) are gated only when mgcv's R zeroes the rows ``chol(pivot = TRUE)``
    leaves unfactored (``chol_zeroes_trailing``, as the pinned R 4.6.1 does). From an R that keeps them
    (R 4.3.3) mgcv's own ``re`` rows follow ``dpstrf``'s tie-breaking, so they are reported, not gated, and so
    are the p-values, as ``tests/test_production_fit.py`` does at 10^5 (make_fixtures.R sections 58b, 72)."""
    if "s_table" not in h or "s_table" not in m:
        return []
    same = h["s_names"] == m["s_names"]
    rows = [Row("smooth-term rows", f"{len(h['s_names'])} / {len(m['s_names'])}", "same labels", same)]
    if not same:
        return rows
    every_row = bool(m.get("chol_zeroes_trailing", False))
    random = m.get("random", [False] * len(m["s_names"]))
    held = {"ref_df": True, "chi": 0.0, "p": 0.0}
    reported = {"chi": 0.0, "p": 0.0}
    for (_, h_df, h_chi, h_p), (_, m_df, m_chi, m_p), rnd in zip(
        h["s_table"], m["s_table"], random, strict=True
    ):
        d_chi = abs(float(h_chi) / float(m_chi) - 1.0)
        d_p = abs(float(h_p) - float(m_p)) / max(1e-3, 0.01 * abs(float(m_p)))
        if every_row or not rnd:
            held["ref_df"] = held["ref_df"] and h_df == m_df
            held["chi"] = max(held["chi"], d_chi)
        else:
            reported["chi"] = max(reported["chi"], d_chi)
        bucket = held if every_row else reported
        bucket["p"] = max(bucket["p"], d_p)
    which = "every row" if every_row else "non-re rows (mgcv's R keeps chol's trailing rows)"
    rows.append(
        Row(f"Ref.df, {which}", "equal" if held["ref_df"] else "differ", "exact", bool(held["ref_df"]))
    )
    rows.append(Row(f"Chi.sq, max rel, {which}", f"{held['chi']:.2e}", "1% rel", held["chi"] <= 1e-2))
    if every_row:
        rows.append(Row("p-value, share of gate, every row", f"{held['p']:.2e}", "<= 1", held["p"] <= 1.0))
    else:
        rows.append(Row("Chi.sq, max rel, re rows", f"{reported['chi']:.2e}", "reported", True))
        rows.append(Row("p-value, share of gate, every row", f"{reported['p']:.2e}", "reported", True))
    return rows


TIME_RATIO = {"synthetic": 2.5, "whole_years": 1.0, "private": 1.0, "production": 2.5}
"""The largest hgam / mgcv time ratio each frame may show (docs/PRIORITIES.md, revised 2026-12-11 on PR #105):
within 2.5x on the synthetic frame, no slower on whole years. Private data (``compare_private.py``) is
held to "no slower" too, as whole-year experience data are. A record without ``frame`` is the synthetic
frame, as every record was before the field. The production frame (``production_frame.py``, docs/PRIORITIES.md
"The production specification", 0.3) is held within 2.5x."""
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
    rows = key_result_rows(h, m) + summary_rows(h, m) + deviance_rows(h, m) + run_time_rows(h, m)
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
