"""R-friendly error types for pyDisagg.

Many pyDisagg users call this package from R via reticulate. Python tracebacks
render awkwardly through reticulate, and the original mixed `KeyError` /
`ValueError` raises with `\\n`-laden messages were hard to read on the R side.

This module centralizes a single `PyDisaggError` hierarchy:

* one base class so R users can `tryCatch` once
* multi-inheritance with `KeyError` / `ValueError` so existing Python catches
  keep working
* plain newlines + bullet sections so `str(e)` reads cleanly in both Python and
  R reticulate
* optional `offenders` DataFrame so callers (Python or R) can inspect the
  offending rows programmatically (`reticulate::py_last_error()$offenders`)
* a typo suggester for missing-column errors
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Iterable

from pandas import DataFrame

_MAX_OFFENDERS_IN_MESSAGE = 5
_MAX_OFFENDERS_KEPT = 50


def _in_reticulate() -> bool:
    # `reticulate` is an R package; it doesn't inject a Python module of
    # that name into the embedded interpreter. The env var is the only
    # signal that's actually set when R drives Python.
    return bool(os.environ.get("RETICULATE_PYTHON"))


def _suggest(name: str, candidates: Iterable[str]) -> str | None:
    matches = difflib.get_close_matches(name, list(candidates), n=1, cutoff=0.6)
    return matches[0] if matches else None


class PyDisaggError(Exception):
    """Base class for pyDisagg validation / config failures.

    Attributes
    ----------
    summary : str
        One-line description of the failure.
    arg : str | None
        Which input was at fault: "data", "pattern", "population", or "config".
    where : str | None
        Where the failure happened, e.g. "AgeSplitter.parse_pattern".
    offenders : pandas.DataFrame | None
        Sample of offending rows (up to 50) for programmatic inspection.
    hint : str | None
        Optional remediation hint shown in the rendered message.
    details : list[str]
        Extra bullet lines for the rendered message.
    """

    def __init__(
        self,
        summary: str,
        *,
        arg: str | None = None,
        where: str | None = None,
        offenders: DataFrame | None = None,
        hint: str | None = None,
        details: list[str] | None = None,
    ):
        self.summary = summary
        self.arg = arg
        self.where = where
        self.offenders = (
            offenders.head(_MAX_OFFENDERS_KEPT).reset_index(drop=True)
            if offenders is not None
            else None
        )
        self.hint = hint
        self.details = details or []
        super().__init__(self.render())

    def render(self) -> str:
        header_bits = ["pyDisagg"]
        if _in_reticulate():
            header_bits.append("(Python error via reticulate)")
        header = " ".join(header_bits) + ": " + self.summary
        loc_parts = []
        if self.arg is not None:
            loc_parts.append(f"`{self.arg}`")
        if self.where is not None:
            loc_parts.append(f"({self.where})")
        location_line = "  in " + " ".join(loc_parts) if loc_parts else None

        lines = [header]
        if location_line:
            lines.append(location_line)
        for d in self.details:
            lines.append("  - " + d)
        if self.offenders is not None and len(self.offenders) > 0:
            n = len(self.offenders)
            shown = min(n, _MAX_OFFENDERS_IN_MESSAGE)
            lines.append(f"  Offending rows (showing {shown} of {n}):")
            preview = self.offenders.head(_MAX_OFFENDERS_IN_MESSAGE).to_string(
                index=False
            )
            lines.extend("    " + ln for ln in preview.splitlines())
            lines.append(
                "  (full sample available as `error.offenders` / "
                "`py_last_error()$offenders` in R)"
            )
        if self.hint:
            lines.append("  Hint: " + self.hint)
        return "\n".join(lines)


class MissingColumnsError(PyDisaggError, KeyError):
    """Required columns absent from a DataFrame."""

    def __init__(
        self,
        missing: list[str],
        present: Iterable[str],
        *,
        arg: str | None = None,
        where: str | None = None,
    ):
        present = list(present)
        suggestions = {
            m: s for m in missing if (s := _suggest(m, present)) is not None
        }
        details = [f"Missing columns ({len(missing)}): {', '.join(missing)}"]
        if suggestions:
            details.append(
                "Closest matches in DataFrame: "
                + ", ".join(f"`{m}` -> `{s}`" for m, s in suggestions.items())
            )
        hint = None
        if suggestions:
            hint = (
                "column names are case-sensitive; rename in R with "
                "`names(df)[names(df) == 'old'] <- 'new'` or set them on the "
                "config object."
            )
        summary = (
            f"missing {len(missing)} required column"
            f"{'s' if len(missing) != 1 else ''}"
        )
        super().__init__(
            summary, arg=arg, where=where, details=details, hint=hint
        )

    def __str__(self):
        # KeyError.__str__ wraps the message in quotes. Override to keep our
        # rendered text readable in tracebacks and reticulate.
        return self.render()


class DuplicateIndexError(PyDisaggError, ValueError):
    pass


class NaNError(PyDisaggError, ValueError):
    pass


class NonPositiveError(PyDisaggError, ValueError):
    pass


class IntervalError(PyDisaggError, ValueError):
    pass


class IndexMismatchError(PyDisaggError, ValueError):
    pass


class PatternCoverageError(PyDisaggError, ValueError):
    pass


class RealNumberError(PyDisaggError, ValueError):
    pass


class UniquenessError(PyDisaggError, ValueError):
    pass


class ConfigError(PyDisaggError, ValueError):
    """Splitter configuration is internally inconsistent."""

    pass


class PyDisaggValidationGroup(PyDisaggError, ValueError):
    """One or more validators failed within a single parse step.

    Raised fail-fast at the end of a parse step so the user sees every
    independent problem in that step at once, but downstream steps are not
    attempted.
    """

    def __init__(
        self,
        errors: list[PyDisaggError],
        *,
        arg: str | None = None,
        where: str | None = None,
    ):
        self.errors = errors
        summary = (
            f"{len(errors)} validation problem"
            f"{'s' if len(errors) != 1 else ''} found"
        )
        details = []
        for i, e in enumerate(errors, 1):
            details.append(f"({i}) {e.summary}")
            for d in e.details:
                details.append("    " + d)
            if e.offenders is not None and len(e.offenders) > 0:
                details.append(
                    f"    offenders: {len(e.offenders)} rows "
                    f"(see `error.errors[{i - 1}].offenders`)"
                )
            if e.hint:
                details.append("    hint: " + e.hint)
        super().__init__(summary, arg=arg, where=where, details=details)


class ErrorCollector:
    """Collect validator errors within a single parse step and raise once.

    Usage::

        with ErrorCollector(arg="data", where="AgeSplitter.parse_data") as ec:
            ec.run(validate_nonan, df, name="data")
            ec.run(validate_positive, df, ["val_sd"], name="data")
        # if any failed, PyDisaggValidationGroup raised on context exit;
        # downstream parse steps never run.

    `ec.run` swallows `PyDisaggError`s and stores them. Non-pyDisagg exceptions
    propagate immediately (real bugs should not be hidden).
    """

    def __init__(self, *, arg: str | None = None, where: str | None = None):
        self.arg = arg
        self.where = where
        self.errors: list[PyDisaggError] = []

    def run(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except PyDisaggError as e:
            if not e.arg:
                e.arg = self.arg
            if not e.where:
                e.where = self.where
            # `Exception` caches the message string in `args` at __init__
            # time (see PyDisaggError.__init__ -> super().__init__(self.render())).
            # We just mutated `arg`/`where`, so re-render and overwrite
            # `args` to keep `str(e)` consistent with the new attributes.
            e.args = (e.render(),)
            self.errors.append(e)
            return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            # propagate any non-pyDisagg exception unchanged
            return False
        if not self.errors:
            return False
        if len(self.errors) == 1:
            raise self.errors[0]
        raise PyDisaggValidationGroup(
            self.errors, arg=self.arg, where=self.where
        )
