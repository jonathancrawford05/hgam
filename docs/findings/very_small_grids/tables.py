"""Finding 0007's numbers, from the files the other scripts write.

python tables.py DIR

DIR holds NAME.json (designs.py), h_NAME.json (fit_hgam.py with the release under test), minima.json
(other_minima.py), h060_polaris_general.json (fit_hgam.py with 0.6.0) and m_polaris_general.json (fit_mgcv.R).
"""

import json
import sys
from pathlib import Path

import numpy as np

LINE = 1.25
EDGES = (-1, 0.01, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 1e9)
here = Path(sys.argv[1])


def read(name):
    return json.loads((here / name).read_text())


def joined(name):
    """Every design of a set with hgam's fit of it under "fit"."""
    fits = {f["id"]: f for f in read(f"h_{name}.json")["fits"]}
    return [d | {"fit": fits[d["id"]], "n": len(d["truth"])} for d in read(f"{name}.json")]


def quiet(fit):
    return "eta" in fit and not fit["warnings"]


def free_scale(d):
    return d["family"] not in ("poisson", "binomial")


def cover(d):
    """Share of rows whose true value is within two standard errors of the fit."""
    eta, se, truth = (np.array(v) for v in (d["fit"]["eta"], d["fit"]["se"], d["truth"]))
    return float(np.mean(np.abs(eta - truth) <= 2 * se))


main = joined("polaris_general")
mgcv = {f["id"]: f for f in read("m_polaris_general.json")["fits"]}
shown = [d for d in main if quiet(d["fit"])]
gap = [d for d in shown if free_scale(d) and d["fit"]["left"] < LINE]
print("fits without a warning:", len(shown), "of", len(main))
print("under the line:", len(gap), "rows", min(d["n"] for d in gap), "to", max(d["n"] for d in gap))
silent = [d for d in gap if "eta" in mgcv[d["id"]] and not mgcv[d["id"]]["warnings"]]
print(
    "  mgcv silent on",
    len(silent),
    "; fewer coefficients than rows:",
    sum(d["fit"]["p"] < d["n"] for d in gap),
)
print("other rules: under 40 rows", sum(d["n"] < 40 for d in shown), end="; ")
print("p >= n", sum(d["fit"]["p"] >= d["n"] for d in shown))

for name in ("narrow", "wide"):
    fits = [d for d in joined(name) if quiet(d["fit"])]
    print(
        f"\n{name}: residual df, fits, rows within 2 se of the truth, fits with under half their rows there"
    )
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
        share = np.array([cover(d) for d in fits if lo <= d["fit"]["left"] < hi])
        if share.size:
            print(
                f"  {lo:5.2f} to {hi:<5.3g} {share.size:5d}  {share.mean():.2f}  {np.mean(share < 0.5):.2f}"
            )

print("\nstopped with an error:", sum("error" in d["fit"] for d in main), end="; ")
both = [d for d in main if "error" in d["fit"] and "eta" in mgcv[d["id"]] and not mgcv[d["id"]]["warnings"]]
print("mgcv quiet on", len(both))

apart = {"P": [0, 0], "G": [0, 0]}
for d in shown:
    m = mgcv[d["id"]]
    if "eta" not in m or m["warnings"]:
        continue
    eta, other, se, truth = (np.array(v) for v in (d["fit"]["eta"], m["eta"], m["se"], d["truth"]))
    far = bool(
        np.max(np.abs(eta - other)) >= 1e-3 and np.max(np.abs(eta - other) / np.maximum(se, 1e-300)) >= 0.1
    )
    apart[d["id"][0]][0] += far
    apart[d["id"][0]][1] += 1
print("quiet on both sides but over 0.1 se apart (P: Polaris-like, G: general):", apart)

old = {f["id"]: f for f in read("h060_polaris_general.json")["fits"]}
same = small = 0
more, gained, lost = [], 0, []
for d in main:
    a, b = old[d["id"]], d["fit"]
    if "eta" in a and "eta" in b:
        move = float(np.max(np.abs(np.array(a["eta"]) - np.array(b["eta"]))))
        same += move == 0
        small += 0 < move <= 6.3e-4
        if move > 6.3e-4:
            in_se = np.max(np.abs(np.array(a["eta"]) - np.array(b["eta"])) / np.maximum(a["se"], 1e-300))
            more.append((round(move, 3), round(float(in_se), 1), d["n"], bool(a["warnings"])))
    elif "eta" in b:
        gained += 1
    elif "eta" in a:
        lost.append((d["id"], d["n"], "mgcv converges" if d in both else "mgcv does not"))
print(f"\n0.6.0 to this: same {same}, up to 6.3e-4 {small}, more {len(more)}", end="; ")
print(f"newly fit {gained}, lost {len(lost)}")
print("  more (eta, in se, rows, 0.6.0 warned):", sorted(more, reverse=True))
print("  lost:", lost)

minima = read("minima.json")
lower = []
for f in minima:
    better = [s for s in f["starts"].values() if s["reml_change"] < -1e-3 and s["moved_in_se"] > 0.1]
    if better:
        lower.append((f, min(better, key=lambda s: s["reml_change"])))
print("\na lower score from another start:", len(lower), "of", len(minima), end="; ")
print("the fit given is closer to the truth on", sum(f["rmse"] <= s["rmse"] for f, s in lower))
by_id = {d["id"]: d for d in main}
elsewhere = {f["id"] for f, _ in lower}
rest = [d for d in shown if d["id"][0] == "G" and d not in gap and d["id"] not in elsewhere]
print(
    "  rows within 2 se of the truth: those",
    round(np.mean([cover(by_id[i]) for i in elsewhere]), 2),
    end="; ",
)
print("others with p >= n", round(np.mean([cover(d) for d in rest if d["fit"]["p"] >= d["n"]]), 2), end=", ")
print("p < n", round(np.mean([cover(d) for d in rest if d["fit"]["p"] < d["n"]]), 2))
