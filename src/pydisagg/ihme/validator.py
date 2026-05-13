"""Validators used by the pyDisagg splitters.

Each validator raises a subclass of :class:`pydisagg.ihme.errors.PyDisaggError`.
The error types also subclass the corresponding stdlib exception
(`KeyError` / `ValueError`) so existing Python callers and `tryCatch` in R
keep working. Validators attach a sample of the offending rows as
`error.offenders` when applicable.

These functions are intentionally single-purpose: each one raises on its
first finding. To run several validators against the same DataFrame and
aggregate their failures within one parse step, use
:class:`pydisagg.ihme.errors.ErrorCollector`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas import DataFrame

from pydisagg.ihme.errors import (
    DuplicateIndexError,
    IndexMismatchError,
    IntervalError,
    MissingColumnsError,
    NaNError,
    NonPositiveError,
    PatternCoverageError,
    RealNumberError,
    UniquenessError,
)


def validate_columns(
    df: DataFrame,
    columns: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`MissingColumnsError` if any ``columns`` are absent from ``df``.

    Parameters
    ----------
    df
        DataFrame to check.
    columns
        Column names that must exist on ``df``.
    name
        Location/context string used in the rendered error message (e.g.
        ``"AgeSplitter.parse_pattern"``).
    arg
        Optional name of the offending input argument (``"data"``, ``"pattern"``,
        ``"population"``). Surfaced in the error message and on ``error.arg``.
    """
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise MissingColumnsError(
            missing=missing,
            present=df.columns,
            arg=arg,
            where=name,
        )


def validate_index(
    df: DataFrame,
    index: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`DuplicateIndexError` if rows share the same ``index`` tuple."""
    # `duplicated(keep=False)` flags every row in a duplicate-group so the
    # offenders preview can show all conflicting rows, not just the later
    # ones. `unique_keys` collapses each group to a single key for the
    # summary count.
    dup_mask = df[index].duplicated(keep=False)
    if not dup_mask.any():
        return
    dup_rows = df.loc[dup_mask, index].sort_values(index)
    unique_keys = pd.MultiIndex.from_frame(dup_rows.drop_duplicates()).to_list()
    raise DuplicateIndexError(
        summary=(
            f"{len(unique_keys)} duplicated index value"
            f"{'s' if len(unique_keys) != 1 else ''} on ({', '.join(index)})"
        ),
        arg=arg,
        where=name,
        offenders=dup_rows,
        hint=(
            "rows are considered duplicates when every column in `index` "
            "matches. Drop duplicates or extend `index` to disambiguate."
        ),
    )


def validate_nonan(
    df: DataFrame,
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`NaNError` if any cell in ``df`` is NaN."""
    nan_columns = df.columns[df.isna().any(axis=0)].to_list()
    if not nan_columns:
        return
    offenders = df[df[nan_columns].isna().any(axis=1)]
    raise NaNError(
        summary=(
            f"NaN values in {len(nan_columns)} column"
            f"{'s' if len(nan_columns) != 1 else ''}: "
            f"{', '.join(nan_columns)}"
        ),
        arg=arg,
        where=name,
        offenders=offenders,
        hint=(
            "common causes: failed merge against pattern/population (missing "
            "keys), unconverted R `NA`, or empty source rows."
        ),
    )


def validate_positive(
    df: DataFrame,
    columns: list[str],
    name: str,
    strict: bool = False,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`NonPositiveError` if any value in ``columns`` is <= 0 (strict) or < 0."""
    op = "<=" if strict else "<"
    label = "non-positive" if strict else "negative"
    bad_cols = [col for col in columns if df.eval(f"{col} {op} 0").any()]
    if not bad_cols:
        return
    mask = pd.Series(False, index=df.index)
    for col in bad_cols:
        mask = mask | df.eval(f"{col} {op} 0")
    offenders = df.loc[mask]
    raise NonPositiveError(
        summary=f"{label} value(s) in column(s): {', '.join(bad_cols)}",
        arg=arg,
        where=name,
        offenders=offenders,
        hint=(
            "standard errors / populations must be > 0. "
            "Filter or impute these rows before splitting."
        ),
    )


def validate_interval(
    df: DataFrame,
    lwr: str,
    upr: str,
    index: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`IntervalError` if any row has ``lwr >= upr``."""
    mask = df.eval(f"{lwr} >= {upr}")
    if not mask.any():
        return
    offenders = df.loc[mask]
    invalid_index = pd.MultiIndex.from_frame(offenders[index]).to_list()
    raise IntervalError(
        summary=(
            f"{len(invalid_index)} row"
            f"{'s' if len(invalid_index) != 1 else ''} have `{lwr}` >= `{upr}`"
        ),
        arg=arg,
        where=name,
        offenders=offenders,
        details=[
            f"Interval columns: `{lwr}` (lower), `{upr}` (upper)",
            f"Index columns: ({', '.join(index)})",
        ],
        hint=(
            f"the lower bound must be strictly less than the upper bound. "
            f"If you encoded a single point, set `{upr} = {lwr} + 1` or use "
            f"the nearest age-group boundary."
        ),
    )


def validate_noindexdiff(
    df_ref: DataFrame,
    df: DataFrame,
    index: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`IndexMismatchError` if ``df`` lacks any index tuples present in ``df_ref``."""
    index_ref = pd.MultiIndex.from_frame(df_ref[index])
    index_to_check = pd.MultiIndex.from_frame(df[index])
    missing_index = index_ref.difference(index_to_check).to_list()

    if not missing_index:
        return
    offenders = (
        df_ref.set_index(index)
        .loc[index_ref.difference(index_to_check)]
        .reset_index()
    )
    raise IndexMismatchError(
        summary=(
            f"missing {len(missing_index)} index value"
            f"{'s' if len(missing_index) != 1 else ''} after merge"
        ),
        arg=arg,
        where=name,
        offenders=offenders,
        details=[f"Index columns: ({', '.join(index_ref.names)})"],
        hint=(
            "the reference DataFrame has rows for index tuples that are not "
            "present in the merged result. Most often this means the "
            "pattern/population doesn't cover every data row."
        ),
    )


def validate_pat_coverage(
    df: DataFrame,
    lwr: str,
    upr: str,
    pat_lwr: str,
    pat_upr: str,
    index: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`PatternCoverageError` if pattern intervals fail to cover data intervals."""
    # Sort dataframe (don't mutate caller)
    df = df.sort_values(index + [lwr, upr, pat_lwr, pat_upr], ignore_index=True)
    df_group = df.groupby(index)

    # Check overlap or gap in pattern
    shifted_pat_upr = df_group[pat_upr].shift(1)
    connect_index = shifted_pat_upr.notnull()
    if connect_index.any():
        diff = (
            shifted_pat_upr[connect_index] - df.loc[connect_index, pat_lwr]
        ).abs()
        bad = diff[~np.isclose(diff, 0)]
    else:
        bad = pd.Series(dtype=float)

    if len(bad) > 0:
        offenders = df.loc[bad.index]
        raise PatternCoverageError(
            summary="pattern has gaps or overlaps between adjacent intervals",
            arg=arg,
            where=name,
            offenders=offenders,
            details=[
                f"Pattern interval columns: `{pat_lwr}`, `{pat_upr}`",
                f"Grouped by: ({', '.join(index)})",
            ],
            hint=(
                "within each group, adjacent pattern rows must satisfy "
                "`pat_upr[i] == pat_lwr[i+1]`. Sort and inspect the offending "
                "groups by `(index, pat_lwr)`."
            ),
        )

    # Check coverage of head and tail
    head_uncovered = df_group.first().eval(f"{lwr} < {pat_lwr}")
    tail_uncovered = df_group.last().eval(f"{upr} > {pat_upr}")
    if head_uncovered.any() or tail_uncovered.any():
        bad_keys = head_uncovered[head_uncovered].index.union(
            tail_uncovered[tail_uncovered].index
        )
        offenders = (
            df.set_index(index).loc[bad_keys].reset_index()
            if len(bad_keys) > 0
            else df.iloc[0:0]
        )
        raise PatternCoverageError(
            summary="pattern does not cover the data lower and/or upper bound",
            arg=arg,
            where=name,
            offenders=offenders,
            details=[
                f"Data interval columns: `{lwr}`, `{upr}`",
                f"Pattern interval columns: `{pat_lwr}`, `{pat_upr}`",
                f"Grouped by: ({', '.join(index)})",
            ],
            hint=(
                "extend the pattern so the lowest `pat_lwr` <= data `lwr` and "
                "the highest `pat_upr` >= data `upr` for every group."
            ),
        )


def validate_realnumber(
    df: DataFrame,
    columns: list[str],
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`RealNumberError` if any value in ``columns`` is not a finite non-zero number."""
    invalid_cols: list[str] = []
    offender_mask = pd.Series(False, index=df.index)
    for col in columns:
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        bad = numeric.isna() | ~np.isfinite(numeric) | (numeric == 0)
        if bad.any():
            invalid_cols.append(col)
            offender_mask = offender_mask | bad
    if not invalid_cols:
        return
    raise RealNumberError(
        summary=(
            f"non-finite or zero value(s) in column(s): "
            f"{', '.join(invalid_cols)}"
        ),
        arg=arg,
        where=name,
        offenders=df.loc[offender_mask],
        hint=(
            "values must be finite (not NaN / inf) and non-zero. "
            "Check for string entries, division by zero, or unconverted R `NA`."
        ),
    )


def validate_set_uniqueness(
    df: DataFrame,
    column: str,
    name: str,
    *,
    arg: str | None = None,
) -> None:
    """Raise :class:`UniquenessError` if any list in ``column`` contains repeats."""
    mask = df[column].apply(lambda x: len(x) != len(set(x)))
    if not mask.any():
        return
    offenders = df.loc[mask]
    raise UniquenessError(
        summary=(
            f"{len(offenders)} row(s) in column `{column}` contain duplicate "
            "list elements"
        ),
        arg=arg,
        where=name,
        offenders=offenders,
        hint=(
            "each list-valued cell must have unique elements. "
            "Deduplicate with `lapply(col, unique)` in R or `df[col].apply(list).map(set)` in Python."
        ),
    )
