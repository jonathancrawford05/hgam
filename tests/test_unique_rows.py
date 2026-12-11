"""``hgam.frontend.discrete._unique_rows`` (``uniquecombs(x, ordered = TRUE)``, smooth.r) against the per-row
text implementation it replaced (PLAN 0.2 slice 5, Jonathan's request on PR #105).

The replacement ranks each column's text once per distinct value instead of building one string per row.
Its unique rows and index must equal the reference's exactly on random frames. The frames cover factor and
numeric columns, doubles that agree to 15 significant digits (one text, so one row), more than two columns,
and a mixed-radix key too wide for int64, where the ``axis=0`` fallback runs. The fixture tests of
``compress_covariates`` and ``discrete.mf`` (sections 17 and up of ``oracle/make_fixtures.R``) hold the
same function to mgcv.
"""

import numpy as np
import pytest

from hgam.frontend.discrete import _unique_rows, r_double_string


def _reference(columns: list[np.ndarray], factors: tuple[bool, ...] | None = None):
    """The implementation before slice 5, verbatim apart from its name."""
    stacked = np.column_stack(columns).astype(np.float64)
    if stacked.shape[1] == 1:
        uniq, inverse = np.unique(stacked, axis=0, return_inverse=True)
        return uniq, inverse.reshape(-1).astype(np.int64)
    flags = factors if factors is not None else (False,) * stacked.shape[1]
    text_columns = []
    for j, is_factor in enumerate(flags):
        col = stacked[:, j]
        values, inv = np.unique(col, return_inverse=True)
        if is_factor:
            strings = [str(int(v) + 1) for v in values]
        else:
            strings = [r_double_string(float(v)) for v in values]
        text_columns.append(np.asarray(strings, dtype=object)[inv.reshape(-1)])
    keys = ["*".join(parts) for parts in zip(*text_columns, strict=True)]
    first: dict[str, int] = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    ordered = sorted(first)
    position = {key: j for j, key in enumerate(ordered)}
    uniq = stacked[[first[key] for key in ordered]]
    inverse = np.fromiter((position[key] for key in keys), dtype=np.int64, count=len(keys))
    return uniq, inverse


def _check(columns, factors=None):
    want_u, want_i = _reference(columns, factors)
    got_u, got_i = _unique_rows(columns, factors)
    assert got_u.shape == want_u.shape
    np.testing.assert_array_equal(got_u, want_u)
    np.testing.assert_array_equal(got_i, want_i)
    assert got_i.dtype == np.int64


def _numeric(rng: np.random.Generator, n: int) -> np.ndarray:
    """Values of mixed magnitude and sign, rounded so that rows repeat, plus 15-digit collisions."""
    base = rng.choice(np.array([-3.0, -0.25, 0.0, 0.1, 0.3, 1.0, 2.5, 17.0, 1e-7, 123456.789, 1e20]), size=n)
    out = base * rng.integers(1, 4, size=n)
    # 0.1 + 0.2 and 0.3 differ as doubles but print as "0.3" to 15 digits: one row in uniquecombs.
    swap = rng.random(n) < 0.2
    out[swap] = np.where(rng.random(swap.sum()) < 0.5, 0.1 + 0.2, 0.3)
    return out


@pytest.mark.parametrize("seed", range(12))
def test_random_frames_match_the_reference(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    d = int(rng.integers(2, 5))
    flags = tuple(bool(rng.random() < 0.4) for _ in range(d))
    columns = [
        rng.integers(0, int(rng.integers(1, 12)), size=n).astype(np.float64) if f else _numeric(rng, n)
        for f in flags
    ]
    _check(columns, flags)
    _check(columns)  # no factor flags: every column as numbers


def test_one_column_matches_the_reference():
    rng = np.random.default_rng(99)
    x = np.concatenate([_numeric(rng, 500), [-0.0, 0.0, -0.0]])
    _check([x])
    _check([np.array([5.0])])


def test_wide_key_takes_the_axis0_fallback():
    # Five columns with 35,000 distinct values each, every row repeated once: the ranks' product (about
    # 5e22) is over 2^62, so the rows are compared column by column.
    rng = np.random.default_rng(7)
    half = 35_000
    columns = []
    for _ in range(5):
        c = rng.permutation(half).astype(np.float64) / 7.0
        columns.append(np.concatenate([c, c]))
    sizes = [np.unique(c).size for c in columns]
    assert float(np.prod(np.asarray(sizes, dtype=np.float64))) >= 2.0**62
    _check(columns)


def test_text_order_is_not_numeric_order():
    # "10" sorts before "9" as text, and "1" before "1.5" ("*" below "."): the joined-text order.
    x = np.array([9.0, 10.0, 1.5, 1.0, 9.0, 1.0])
    f = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    _check([x, f], (False, True))
    _check([f, x], (True, False))
