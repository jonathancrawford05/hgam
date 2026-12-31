"""``bam(discrete=TRUE)``'s covariate compression: mgcv's ``compress.df``.

Moved from polaris-re's ``gam/bam_binning_conformance.py``; the comparison harness and its
claim objects stayed behind. Ported from the mgcv 1.9-1 source; polaris-re checked the pinned
1.9-4 by behaviour only. :func:`discretise_frame` is the subset of ``discrete.mf`` the
supported terms reach; ``fit_engine_bam`` fits on the frame it returns.

What the source says: for one covariate ``m = 1000``; two jointly ``m = 100``; more, ``25``.
If the covariate(s) have no more than ``m ** n_numeric * prod(n_factor_levels)`` unique rows,
nothing is binned and the cells are the unique rows. Only above that are numeric columns snapped
to ``m`` evenly spaced points over their range.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.r_rng import RRandom

__all__ = [
    "CompressedTerm",
    "compress_covariates",
    "default_m",
    "r_double_string",
    "DiscreteIndex",
    "discrete_index",
    "discrete_model_frame",
    "discretise_frame",
    "parametric_terms",
]

_DISCRETE_SEED = 8547  # discrete.mf's temp.seed(8547), bam.r

_M_ONE_D = 1000
_M_TWO_D = 100
_M_MORE_D = 25


def default_m(n_columns: int, m: int | None = None) -> int:
    """mgcv counterpart: the ``m`` default in ``compress.df`` (bam.r), read from mgcv 1.9-1.

    ``compress.df``'s per-dimension grid size.

    ``m = NULL``: 1000 / 100 / 25 for one / two / more columns. ``m`` supplied and more than
    one column: ``round(m ** (1 / d)) + 1`` (R's round is half-to-even, as ``np.rint``)."""
    if m is None:
        return _M_ONE_D if n_columns == 1 else _M_TWO_D if n_columns == 2 else _M_MORE_D
    if n_columns > 1:
        return int(np.rint(m ** (1.0 / n_columns))) + 1
    return m


@dataclass(frozen=True)
class CompressedTerm:
    """One ``compress.df`` call's result: the unique covariate rows and each data row's cell.

    ``values[name][index]`` is the discretised covariate for every data row. Factor columns
    are carried as integer codes (sorted-unique order); they are never binned. ``index`` is
    0-based. ``binned`` records whether the grid rule fired."""

    names: tuple[str, ...]
    values: dict[str, np.ndarray]
    index: np.ndarray
    binned: bool

    @property
    def nr(self) -> int:
        return int(next(iter(self.values.values())).shape[0])

    def row_values(self, name: str) -> np.ndarray:
        return self.values[name][self.index]


def r_double_string(x: float) -> str:
    """R counterpart: ``as.character`` on a double (``formatReal``, R >= 4.3.0), as ``paste0`` calls it.

    R gives the shortest of up to 15 significant digits that equals ``x`` rounded to 15 significant
    digits, then writes it fixed or scientific, whichever is narrower (fixed on a tie; ``scipen = 0``):
    ``1e+05`` but ``123456``, ``1e-04`` but ``0.001``. The exponent has at least two digits. Read from
    R 4.3.3 by behaviour (``sprintf("%.17g")`` beside ``as.character`` on 46 values, including the
    width ties); the oracle image runs R 4.6.1, after the same 4.3.0 change.

    Raises:
        HgamValidationError: a non-finite value (R writes ``NaN``, ``Inf``; not reached here).
        HgamNotImplementedError: ``|x| >= 1e15`` written in fixed notation (R prints more digits).
    """
    if not np.isfinite(x):
        raise HgamValidationError(f"r_double_string: {x!r} is not finite.")
    if x == 0.0:
        return "0"
    sign = "-" if x < 0 else ""
    mantissa, exp_text = f"{abs(x):.14e}".split("e")
    digits = mantissa.replace(".", "").rstrip("0")
    e = int(exp_text)
    nsig = len(digits)
    sci = digits[0] + ("." + digits[1:] if nsig > 1 else "")
    sci += "e" + ("-" if e < 0 else "+") + f"{abs(e):02d}"
    if e >= 0:
        whole = digits[: e + 1].ljust(e + 1, "0")
        frac = digits[e + 1 :]
    else:
        whole = "0"
        frac = "0" * (-e - 1) + digits
    fixed = whole + ("." + frac if frac else "")
    if e >= 15 and len(fixed) <= len(sci):
        # R writes more than 15 digits here (123456789012345680 for 1.2345678901234568e17, but 2^60 exactly);
        # that rule is not ported.
        raise HgamNotImplementedError(
            f"r_double_string: {x!r} (fixed notation at 1e15 or above) is not ported."
        )
    return sign + (fixed if len(fixed) <= len(sci) else sci)


def _unique_rows(
    columns: list[np.ndarray],
    factors: tuple[bool, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """mgcv counterpart: ``uniquecombs(x, ordered = TRUE)`` (smooth.r), mgcv 1.9-4.

    The unique rows and each row's 0-based unique index. One column: ``sort(unique(x))``, numeric order,
    as ``np.unique``. More than one: each row's text ``paste0(x1, "*", x2, ...)`` (R's ``as.character``,
    :func:`r_double_string`; a factor as its 1-based level code), duplicates removed on that text with the
    first occurrence kept, and the unique rows ordered by their text in the C locale (byte order, as
    Python compares ASCII strings). So two doubles that agree to 15 significant digits are one row.
    ``factors`` flags factor columns, carried as 0-based codes.

    The text is never built per row. ``*`` (ASCII 42) sorts below every character
    :func:`r_double_string` and an integer code emit (``+ - . 0-9 e``), so ordering rows by their joined
    text is ordering them by the tuple of each column's text rank. Each column's ranks come from one
    string per distinct value. The tuple is packed into one int64 mixed-radix key when the ranks' product
    allows, else compared column by column (``np.unique(axis=0)``). Equal text has equal rank, so it
    merges, and ``np.unique``'s ``return_index`` keeps the first occurrence (Jonathan, PR #105)."""
    stacked = np.column_stack(columns).astype(np.float64)
    if stacked.shape[1] == 1:
        # 1-d np.unique: the same sort and inverse as np.unique(axis=0) on the n x 1 array, without its
        # structured-view sort (about 10 s a call at 10^7; finding 0003, "slice 5").
        values, inverse = np.unique(stacked[:, 0], return_inverse=True)
        return values[:, None], inverse.reshape(-1).astype(np.int64)
    flags = factors if factors is not None else (False,) * stacked.shape[1]
    codes = np.empty(stacked.shape, dtype=np.int64)
    sizes = []
    for j, is_factor in enumerate(flags):
        values, inv = np.unique(stacked[:, j], return_inverse=True)
        text = [str(int(v) + 1) if is_factor else r_double_string(float(v)) for v in values]
        _, rank = np.unique(np.asarray(text, dtype=object), return_inverse=True)
        rank = rank.reshape(-1)
        codes[:, j] = rank[inv.reshape(-1)]
        sizes.append(int(rank.max()) + 1)
    if float(np.prod(np.asarray(sizes, dtype=np.float64))) < 2.0**62:
        key = np.zeros(stacked.shape[0], dtype=np.int64)
        for j, size in enumerate(sizes):
            key *= size
            key += codes[:, j]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(codes, axis=0, return_index=True, return_inverse=True)
    return stacked[first], inverse.reshape(-1).astype(np.int64)


def compress_covariates(
    columns: dict[str, np.ndarray],
    factors: frozenset[str] = frozenset(),
    *,
    m: int | None = None,
    rng: RRandom | None = None,
) -> CompressedTerm:
    """mgcv counterpart: ``compress.df`` (bam.r), read from mgcv 1.9-1.

    Port of ``mgcv:::compress.df`` for one term's covariate columns.

    ``uniquecombs(dat, TRUE)`` returns the unique rows sorted (:func:`_unique_rows`: numerically for one
    column, by their text for several, as for a ``t2`` term's jointly compressed covariates). mgcv then
    shuffles them (``ii <- sample(1:nrow(xu), nrow(xu)); xu[ii, ] <- xu``) and remaps the index.
    With ``rng`` (R's stream, :class:`~hgam.frontend.r_rng.RRandom`) the shuffle is drawn as
    mgcv draws it; without it the rows stay sorted. Either way ``row_values`` is unchanged.

    Args:
        columns: name to 1-d float array (numeric) or integer codes (factor), equal length.
        factors: names in ``columns`` that are factors (never binned; they multiply the
            threshold by their number of levels).
        m: ``bam``'s ``m`` argument (``None`` = the defaults).
        rng: R's stream to draw the shuffle from (``None``: no shuffle, no draw).

    Raises:
        HgamValidationError: empty input, ragged columns, or non-finite values.
    """
    if not columns:
        raise HgamValidationError("compress_covariates: no covariate columns given.")
    names = tuple(columns)
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in columns.items()}
    n = next(iter(arrays.values())).shape[0]
    if any(a.shape != (n,) for a in arrays.values()):
        raise HgamValidationError("compress_covariates: columns must be 1-d of equal length.")
    if any(not np.all(np.isfinite(a)) for a in arrays.values()):
        raise HgamValidationError(
            "compress_covariates: non-finite covariate values (NaN/Inf) are not discretised."
        )
    d = len(names)
    m_eff = default_m(d, m)
    factor_levels = 1
    numeric = [k for k in names if k not in factors]
    for k in names:
        if k in factors:
            factor_levels *= int(np.unique(arrays[k]).shape[0])
    threshold = (m_eff ** len(numeric)) * factor_levels

    flags = tuple(k in factors for k in names)
    uniq, inverse = _unique_rows([arrays[k] for k in names], flags)
    binned = False
    if uniq.shape[0] > threshold:
        binned = True
        for k in numeric:
            lo, hi = float(arrays[k].min()), float(arrays[k].max())
            # R: xu <- seq(xl[1], xl[2], length = m); dx <- xu[2] - xu[1]
            by = (hi - lo) / (m_eff - 1)
            grid = lo + np.arange(m_eff, dtype=np.float64) * by
            grid[-1] = hi
            dx = grid[1] - grid[0]
            kx = np.rint((arrays[k] - lo) / dx).astype(np.int64)
            arrays[k] = grid[kx]
        uniq, inverse = _unique_rows([arrays[k] for k in names], flags)

    if uniq.shape[0] == n:
        # R returns the (possibly binned) data itself with index 1:n.
        return CompressedTerm(
            names=names,
            values={k: arrays[k] for k in names},
            index=np.arange(n, dtype=np.int64),
            binned=binned,
        )
    # compress.df takes the index from the last uniquecombs call (k <- attr(xu, "index")), as here.
    if rng is not None:
        ii = rng.sample_int(uniq.shape[0], uniq.shape[0]) - 1
        shuffled = np.empty_like(uniq)
        shuffled[ii] = uniq
        uniq, inverse = shuffled, ii[inverse]
    return CompressedTerm(
        names=names,
        values={k: uniq[:, i] for i, k in enumerate(names)},
        index=inverse,
        binned=binned,
    )


def _smooth_groups(term: TermSpec) -> list[tuple[str, ...]]:
    """The covariate groups ``discrete.mf`` compresses for one smooth, in its order: the ``by`` variable
    (numeric or factor) first, then each margin. A ``tensor.smooth.spec`` (``ti``, ``te``, after ``tero``)
    has one one-covariate margin per variable; a one-covariate smooth (``cr``, ``cc``, ``tp``, ``ps``) is one
    group. ``sz`` is a tensor of one-covariate margins there (``tensor.possible``, bam.r), factor first;
    ``re`` is its factor. ``fs`` is ``tensor.possible`` too,
    with one margin per written term (``TermSpec.margin_order``). A ``t2`` term is not a
    ``tensor.smooth.spec`` (``nmarg <- 1``), so its covariates are one group, compressed jointly."""
    if term.basis == "parametric":
        return []
    if term.basis == "numeric":
        return []  # compressed with the parametric frame (discrete.mf's names.pmf loop)
    if term.basis not in ("cr", "cc", "tp", "ps", "ti", "te", "t2", "sz", "fs", "re"):
        raise HgamNotImplementedError(
            f"discrete_model_frame: {term.basis!r} terms are not discretised "
            "(only cr, cc, tp, ps, ti, te, t2, sz, fs, re and factors)."
        )
    by = term.by if term.by is not None else term.by_factor
    head = [(by,)] if by is not None else []
    if term.basis == "t2":
        return head + [term.variables]
    if term.basis == "fs":
        return [(v,) for v in (term.margin_order if term.margin_order is not None else term.variables)]
    return head + [(v,) for v in term.variables]


def _new_groups(model: ModelSpec) -> list[tuple[str, ...]]:
    """mgcv counterpart: ``check.term`` (bam.r), mgcv 1.9-4, over every smooth's groups in term order.

    A group whose variables were all compressed before, as a group of the same size, reuses that
    compression; a group that shares a variable with an earlier group of another size stops mgcv
    ("bam can not discretize with this nesting structure"). Returns the groups that need compressing."""
    seen: dict[str, tuple[str, ...]] = {}
    out: list[tuple[str, ...]] = []
    for term in model.terms:
        for group in _smooth_groups(term):
            prev = [seen[v] for v in group if v in seen]
            if not prev:
                out.append(group)
                for v in group:
                    seen[v] = group
                continue
            if len(group) != len(prev[0]) or any(v not in prev[0] for v in group):
                raise HgamValidationError(
                    f"discrete_model_frame: {term.label!r} compresses {group!r} beside an earlier group "
                    f"{prev[0]!r}; mgcv stops: 'bam can not discretize with this nesting structure'."
                )
    return out


def parametric_terms(model: ModelSpec) -> list[TermSpec]:
    """The parametric terms, factor and numeric, in R's ``terms`` order: by degree, then as written (the
    order of ``discrete.mf``'s ``names.pmf`` loop, bam.r)."""
    return sorted(
        (t for t in model.terms if t.basis in ("parametric", "numeric")), key=lambda t: len(t.variables)
    )


def _binned_groups(model: ModelSpec) -> list[tuple[str, ...]]:
    """:func:`_new_groups`, then each numeric parametric column no smooth compressed: ``discrete.mf``
    compresses it alone (``compress.df(mfp[i], m = mi)``, bam.r) unless ``rec$vnames`` already holds it."""
    groups = _new_groups(model)
    done = {v for g in groups for v in g}
    for term in parametric_terms(model):
        if term.basis != "numeric":
            continue
        if term.variables[0] in done:
            raise HgamNotImplementedError(
                f"discrete_model_frame: the numeric parametric term {term.label!r} is also a smooth's "
                "covariate; discrete.mf reuses the smooth's compression for it (rec$vnames, bam.r), which "
                "is not held to a fixture yet. Fit it with gam() or bam(discrete=False)."
            )
        groups.append(term.variables)
        done.add(term.variables[0])
    return groups


def _factor_names(model: ModelSpec) -> frozenset[str]:
    names: set[str] = set()
    for term in model.terms:
        if term.basis in ("parametric", "re"):
            names.update(term.variables)
        elif term.basis in ("sz", "fs"):
            names.add(term.variables[0])
        if term.by_factor is not None:
            names.add(term.by_factor)
    return frozenset(names)


@dataclass(frozen=True)
class DiscreteIndex:
    """``discrete.mf``'s return value (bam.r), 0-based.

    ``mf0`` is the padded frame; ``k`` the n by ``nk`` index matrix, one column per compression in
    ``discrete.mf``'s order and a final intercept column; ``column_of[name]`` the column of ``k`` that indexes
    ``name`` (mgcv's ``ks[name, 1] - 1``; jointly compressed variables share one); ``nr[name]`` the number of
    unique rows of ``name``'s compression, before the padding."""

    mf0: dict[str, np.ndarray]
    k: np.ndarray
    column_of: dict[str, int]
    nr: dict[str, int]


def discrete_index(model: ModelSpec, data: Mapping[str, np.ndarray], response: np.ndarray) -> DiscreteIndex:
    """mgcv counterpart: ``discrete.mf`` (bam.r) with ``full = TRUE``, mgcv 1.9-1 (unchanged in
    1.9-4): the padded frame ``mf0`` that ``bam(discrete=TRUE)`` hands ``gam.setup``.

    Under ``temp.seed(8547)`` each covariate is compressed once (``compress.df``, shuffled): first
    every smooth's ``by`` and margins in term order, then the parametric frame's columns not yet
    done, in ``model.frame``'s order: the response, the factors of the parametric terms (R's
    ``terms`` order: by degree, then as written), then the offset and ``(weights)`` (below). Every column
    is then padded to the longest with ``sample(mf0[[i]], maxr - me, replace = TRUE)``, in that order.
    ``smoothCon`` takes each sum-to-zero constraint as ``colMeans(X)`` over these rows.

    Returns ``mf0`` (each compressed column under its name, the response under ``"(response)"``, ``maxr`` rows
    each) with ``discrete.mf``'s ``k``, ``ks`` and ``nr`` (:class:`DiscreteIndex`).

    The offset and the prior weights are the parametric frame's last columns. ``interpret.gam`` puts a
    formula offset last in ``gp$pf``, so ``model.frame`` gives ``offset(x)`` before ``(weights)``; an
    ``offset=`` argument comes after ``(weights)`` as ``(offset)`` (``match.call`` orders ``bam``'s
    formals). Both orders are followed (:attr:`~hgam.engine.gam_term_spec.ModelSpec.offset_in_formula`);
    since nothing is compressed after them, the order changes only their own rows of ``mf0``, which the fit
    never reads (``make_fixtures.R`` section 69: mgcv's two fits are equal).
    """
    factors = _factor_names(model)
    groups = _new_groups(model)
    done = {v for g in groups for v in g}
    _binned_groups(model)  # refuses a numeric parametric term that is also a smooth's covariate
    parametric = parametric_terms(model)
    parametric_vars = {v for term in parametric for v in term.variables}
    # Each column as given; it is taken as float64 only while it is compressed (finding 0003).
    pmf: dict[str, np.ndarray] = {"(response)": response}
    for term in parametric:
        for name in term.variables:
            pmf.setdefault(name, data[name])
    extras = (model.weights_column, model.offset_column)
    if model.offset_in_formula:
        extras = extras[::-1]
    for extra in extras:
        if extra is not None:
            pmf.setdefault(extra, data[extra])
    groups += [(n,) for n in pmf if n not in done]
    rng = RRandom(_DISCRETE_SEED)
    mf0: dict[str, np.ndarray] = {}
    columns: list[np.ndarray] = []
    column_of: dict[str, int] = {}
    nr: dict[str, int] = {}
    for group in groups:
        values = {
            n: np.asarray(pmf[n] if n in pmf and n not in done else data[n], dtype=np.float64) for n in group
        }
        compressed = compress_covariates(values, frozenset(n for n in group if n in factors), rng=rng)
        for n in group:
            mf0[n] = compressed.values[n]
            column_of[n] = len(columns)
            nr[n] = compressed.nr
        del values
        columns.append(_narrow(compressed.index))
    maxr = max(v.shape[0] for v in mf0.values())
    for name, values in mf0.items():
        me = values.shape[0]
        if me < maxr:
            used = (
                name in done or name in parametric_vars
            )  # a term's variable, not only the offset or weights
            if (
                me == 1
                and name not in factors
                and (used or name not in (model.offset_column, model.weights_column))
            ):
                raise HgamNotImplementedError(
                    f"discrete_model_frame: {name!r} has one distinct value. mgcv pads it with R's sample(), "
                    "which then draws from 1:x; that is measured against mgcv only for the offset and the "
                    "prior weights (make_fixtures.R section 74), so a constant covariate, by variable or "
                    "response is refused."
                )
            mf0[name] = np.concatenate([values, _sample_pad(name, values, maxr - me, name in factors, rng)])
    # discrete.mf's last step: k gains an intercept index column (all row 1); ks and nr gain an
    # "(Intercept)" entry.
    columns.append(np.zeros(len(response), dtype=np.int32))
    column_of["(Intercept)"] = len(columns) - 1
    nr["(Intercept)"] = 1
    return DiscreteIndex(mf0=mf0, k=stack_index(columns), column_of=column_of, nr=nr)


def _sample_pad(name: str, values: np.ndarray, size: int, factor: bool, rng: RRandom) -> np.ndarray:
    """``sample(x, size, replace = TRUE)`` (R base, mgcv 1.9-4's ``discrete.mf`` padding of ``mf0``).

    ``sample`` treats a numeric ``x`` of length one with a finite value of at least 1 as ``sample.int(x)``:
    it draws from ``1:floor(x)``, not from ``x``. Any other ``x`` (a factor, several values, or one value
    below 1 or not finite) gives ``x[sample.int(length(x), size, replace = TRUE)]``. Both are followed
    here, with R's rejection sampling, so the stream moves on by as much as R's does (section 74f records
    the draws and the next ``runif``). :func:`discrete_index` lets a one-valued column through only for the
    offset and the prior weights, when no smooth or parametric term uses that column too: they are padded
    after every other column and the fit never reads their padded rows (section 74). Any other numeric
    column with one value is refused there."""
    if values.shape[0] == 1 and not factor:
        v = float(values[0])
        if np.isfinite(v) and v >= 1:
            if v >= 2**31:
                raise HgamNotImplementedError(
                    f"discrete_model_frame: {name!r} has one distinct value, {v:g}; R's sample() draws "
                    "from 1:x, which is not ported above .Machine$integer.max."
                )
            return rng.sample_int(int(np.floor(v)), size, replace=True).astype(values.dtype)
    return values[rng.sample_int(values.shape[0], size, replace=True) - 1]


def _narrow(index: np.ndarray) -> np.ndarray:
    """An index column as int32 when its values fit, as :func:`stack_index` stores it, so the columns waiting
    to be stacked hold half as much (the fit's memory at 3 x 10^7, finding 0003)."""
    fits = index.shape[0] == 0 or int(index.max()) <= np.iinfo(np.int32).max
    return index.astype(np.int32) if fits else index


def stack_index(columns: list[np.ndarray]) -> np.ndarray:
    """``discrete.mf``'s ``k`` (bam.r, ``k <- cbind(k, ...)``) as one n by ``len(columns)`` integer array.

    The same values as ``np.column_stack(columns).astype(np.intp)``, written into one allocation and
    emptying ``columns`` as it goes, so building ``k`` holds at most one copy of the index beyond the
    columns still to be written (the fit's memory at 10^7, finding 0003). The dtype is int32 when every
    value fits in 32 bits, as R's integer matrix ``k`` does (half the bytes of ``intp``), else
    ``intp``. Every consumer indexes with ``k`` as it comes
    (:data:`hgam.engine.discrete_ops.INDEX_DTYPES`)."""
    if not columns:
        raise HgamValidationError("stack_index: no index columns.")
    n = columns[0].shape[0]
    for j, col in enumerate(columns):
        if col.shape != (n,):
            raise HgamValidationError(f"stack_index: column {j} has shape {col.shape}, not ({n},).")
    fits = n == 0 or all(
        int(col.min()) >= np.iinfo(np.int32).min and int(col.max()) <= np.iinfo(np.int32).max
        for col in columns
    )
    k = np.empty((n, len(columns)), dtype=np.int32 if fits else np.intp)
    for j in range(len(columns)):
        col = columns[j]
        k[:, j] = col
        columns[j] = col[:0]
    return k


def binned_frame(
    model: ModelSpec,
    data: Mapping[str, np.ndarray],
    index: DiscreteIndex,
    only: frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """:func:`discretise_frame`'s frame read from :func:`discrete_index`'s ``mf0`` and ``k``, without
    compressing the covariates a second time.

    mgcv counterpart: ``discrete.mf`` (bam.r), mgcv 1.9-4: a row's discretised value is
    ``mf0[[name]][k[, ks[name, 1]]]``. :func:`compress_covariates` with ``rng`` shuffles the unique rows and
    remaps the index together, so that value is the one :func:`discretise_frame` writes, bit for bit; the
    padding is never indexed. ``only`` limits the columns replaced to those names (the others are
    ``data``'s); ``None`` replaces every numeric column a smooth reaches, as :func:`discretise_frame` does.
    """
    factors = _factor_names(model)
    out = dict(data)
    for group in _binned_groups(model):
        for name in group:
            if name in factors or (only is not None and name not in only):
                continue
            out[name] = index.mf0[name][index.k[:, index.column_of[name]]]
    return out


def discrete_model_frame(
    model: ModelSpec, data: Mapping[str, np.ndarray], response: np.ndarray
) -> dict[str, np.ndarray]:
    """mgcv counterpart: ``discrete.mf`` (bam.r) with ``full = TRUE``, mgcv 1.9-1 (unchanged in 1.9-4): the
    padded frame ``mf0`` alone (:func:`discrete_index`)."""
    return discrete_index(model, data, response).mf0


def discretise_frame(model: ModelSpec, data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """mgcv counterpart: ``discrete.mf`` (bam.r), mgcv 1.9-4, the index side.

    Each covariate group a smooth reaches (:func:`_smooth_groups`; ``check.term`` reuses an earlier
    one) is compressed once by :func:`compress_covariates` at ``m = NULL``: one covariate on its own
    (``m = 1000``), a ``t2`` term's covariates jointly (``m = 100`` per numeric column when the grid rule
    fires); factors are never binned. The returned frame has every numeric column replaced by its
    discretised value per data row, so a design built on it equals mgcv's ``Xd[[j]][k[, j], ]`` row
    for row. mgcv builds its bases on the padded frame of unique values instead; basis placement
    (``place.knots`` takes unique values) is the same, and the sum-to-zero constraints are taken over
    that frame (:func:`discrete_model_frame`).
    """
    factors = _factor_names(model)
    out = dict(data)
    for group in _binned_groups(model):
        if all(n in factors for n in group):
            continue
        compressed = compress_covariates(
            {n: np.asarray(data[n], dtype=np.float64) for n in group},
            frozenset(n for n in group if n in factors),
        )
        for n in group:
            if n not in factors:
                out[n] = compressed.row_values(n)
    return out
