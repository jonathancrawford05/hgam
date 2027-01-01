"""The made-up designs of finding 0007, with the true curve of each. NumPy only.

python designs.py OUT

writes OUT/polaris_general.json (1548 designs), OUT/wide.json (2390) and OUT/narrow.json (5338).
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

FAMILIES = ("poisson", "quasipoisson", "Gamma(link='log')", "gaussian", "binomial")
FREE_SCALE = ("quasipoisson", "Gamma(link='log')", "gaussian")


def cells(years, phi, seed, scale):
    """Deaths by attained age (40 to 90) and calendar year, in the shape of an experience study."""
    rng = np.random.default_rng(seed)
    ages, years = list(range(40, 91)), list(years)
    age = np.repeat(np.array(ages, float), len(years))
    year = np.tile(np.array(years), len(ages))
    q = 0.0005 * np.exp(0.085 * (age - 40))
    shock = dict(zip(years, rng.normal(0, 0.01, len(years)), strict=True))
    lam = np.exp(-0.015 * (year - year.min()) + np.array([shock[v] for v in year.tolist()]))
    exposure = rng.uniform(0.5, 1.5, age.size)
    exposure *= scale * len(years) / float((exposure * q * lam).sum())
    mu = exposure * q * lam
    deaths = rng.negative_binomial(mu / (phi - 1), 1 / phi) if phi > 1 else rng.poisson(mu)
    deaths = deaths.astype(float)
    return {
        "age": age,
        "year": year.astype(float),
        "deaths": deaths,
        "amount": deaths * (1e5 * rng.uniform(0.7, 1.3, age.size)),
        "expected": exposure * q,
        "expected_amount": exposure * 1e5 * q,
        "truth": np.log(q * exposure * lam),
        "truth_amount": np.log(q * exposure * lam * 1e5),
    }


def smooth(name, x, k):
    distinct = len(np.unique(x))
    if distinct < 2:
        return None
    return f"s({name}, bs='cr', k={min(k, distinct)})" if min(k, distinct) >= 3 else name


def polaris():
    """Polaris-re's improvement model on cells thinned to 5 to 30%."""
    grid = itertools.product((6, 8, 12), (1e2, 3e2, 3e3), (1.0, 3.0), (0.05, 0.08, 0.15, 0.3), (1, 2, 3))
    for i, (ny, scale, phi, keep, _) in enumerate(grid):
        c = cells(range(2020 - ny, 2020), phi, 7000 + i, scale)
        kept = np.random.default_rng(i).random(c["age"].size) < keep
        c = {name: v[kept] for name, v in c.items()}
        ny = len(np.unique(c["year"]))
        if c["age"].size < 4 or ny < 2 or c["deaths"].sum() == 0:
            continue
        k = (min(12, len(np.unique(c["age"]))), min(7, ny))
        base = [smooth("age", c["age"], 20), smooth("year", c["year"], 7)]
        if min(k) >= 3:
            base.append(f"ti(age, year, bs='cr', k=c({k[0]}, {k[1]}))")
        if ny >= 3:
            base.append("s(yf, bs='re')")
        for y, e, truth, tag, family in (
            ("deaths", "expected", "truth", "d", "poisson"),
            ("deaths", "expected", "truth", "d", "quasipoisson"),
            ("amount", "expected_amount", "truth_amount", "amt", "quasipoisson"),
        ):
            terms, y = list(base), c[y]
            data = {"age": c["age"], "year": c["year"], "y": y, "lo": np.log(c[e])}
            if ny >= 3 and min(k) >= 3:
                data["slope"] = (c["age"] - (c["age"] * y).sum() / y.sum()) / 10
                terms.append("s(yf, bs='re', by=slope)")
            yield {
                "id": f"P{i}/{tag}/{family}",
                "formula": "y ~ " + " + ".join(t for t in terms if t) + " + offset(lo)",
                "family": family,
                "data": {name: v.tolist() for name, v in data.items()},
                "factors": {"yf": [str(int(v)) for v in c["year"]]} if ny >= 3 else {},
                "truth": c[truth].tolist(),
            }


def general(ids, rows, kx_range, kz_range, families):
    """One or two cr smooths, with ti, as a te, by a factor, or beside a random effect."""
    for i in ids:
        rng = np.random.default_rng(50000 + i)
        family, kind = families[i % len(families)], (i // len(families)) % 6
        n = int(rng.integers(*rows))
        on_grid = rng.random() < 0.5
        x = rng.integers(0, 20, n) / 1.0 if on_grid else rng.uniform(0, 20, n)
        z = rng.integers(0, 8, n) / 1.0 if on_grid else rng.uniform(0, 8, n)
        g, f2 = rng.choice(list("abcd"), n), rng.choice(list("uv"), n)
        b, s = rng.uniform(-1, 4), rng.uniform(0, 1.5)
        eta = b + s * np.sin(x / 4) + s * 0.5 * np.cos(z / 2) + 0.3 * s * (f2 == "u")
        truth = eta
        if family == "poisson":
            y = rng.poisson(np.exp(eta))
        elif family == "quasipoisson":
            y = rng.negative_binomial(np.exp(eta) / 2, 1 / 3)
            unit = rng.choice([1.0, 1e4])
            y, truth = y * unit, eta + np.log(unit)
        elif family.startswith("Gamma"):
            y = rng.gamma(3, np.exp(eta) / 3)
        elif family == "gaussian":
            y = eta + rng.normal(size=n) * 10 ** rng.uniform(-2, 0.3)
        else:
            truth = (eta - b) * 2
            y = rng.binomial(1, 1 / (1 + np.exp(-truth)))
        y = y.astype(float)
        if family != "gaussian" and (y.sum() == 0 or (family == "binomial" and y.min() == y.max())):
            continue
        kx = min(len(np.unique(x)), int(rng.integers(*kx_range)))
        kz = min(len(np.unique(z)), int(rng.integers(*kz_range)))
        if kx < 3 or kz < 3:
            continue
        sx, sz, k = f"s(x, bs='cr', k={kx})", f"s(z, bs='cr', k={kz})", f"k=c({min(kx, 6)}, {min(kz, 5)})"
        factors = {}
        if kind == 4:
            if min(len(np.unique(x[f2 == level])) for level in "uv") < 2:
                continue
            factors = {"f": f2.tolist()}
        elif kind == 5:
            if len(set(g)) < 2:
                continue
            factors = {"g": g.tolist()}
        rhs = (
            sx,
            f"{sx} + {sz}",
            f"{sx} + {sz} + ti(x, z, bs='cr', {k})",
            f"te(x, z, bs='cr', {k})",
            f"f + s(x, by=f, bs='cr', k={kx})",
            f"{sx} + s(g, bs='re')",
        )[kind]
        yield {
            "id": f"G{i}",
            "formula": "y ~ " + rhs,
            "family": family,
            "data": {"x": x.tolist(), "z": z.tolist(), "y": y.tolist()},
            "factors": factors,
            "truth": truth.tolist(),
        }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    sets = {
        "polaris_general": [*polaris(), *general(range(900), (8, 61), (5, 13), (3, 7), FAMILIES)],
        "wide": list(general(range(20000, 22400), (6, 31), (4, 16), (3, 8), FREE_SCALE)),
        "narrow": list(general(range(30000, 35400), (6, 15), (4, 16), (3, 8), FREE_SCALE)),
    }
    for name, designs in sets.items():
        (out / f"{name}.json").write_text(json.dumps(designs))
        print(name, len(designs))
