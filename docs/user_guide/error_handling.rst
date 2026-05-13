Error handling (Python & R / reticulate)
========================================

Background
----------

Many pyDisagg users call the package from R via ``reticulate``. Python
tracebacks render awkwardly through reticulate and the older error messages
(mixed ``KeyError`` / ``ValueError`` with embedded ``\n`` literals) were hard
to read on the R side.

pyDisagg now exposes a single error hierarchy rooted at
:class:`pydisagg.ihme.errors.PyDisaggError`. Every validation or configuration
failure raises a subclass that:

* still inherits the appropriate stdlib exception
  (``KeyError`` for missing columns, ``ValueError`` for everything else) so
  existing ``tryCatch`` and ``except`` blocks keep working;
* carries a structured payload (``arg``, ``where``, ``offenders``, ``hint``)
  so downstream code can inspect the failure programmatically; and
* renders as a clean multi-line message in both Python and R.

Error classes
-------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Class
     - Raised when
   * - ``MissingColumnsError``
     - A required column is absent from ``data``, ``pattern`` or ``population``.
   * - ``DuplicateIndexError``
     - Index columns do not uniquely identify rows.
   * - ``NaNError``
     - NaN values are present (often the result of a failed merge).
   * - ``NonPositiveError``
     - A column expected to be positive contains zero or negative values.
   * - ``IntervalError``
     - ``lwr >= upr`` for at least one row.
   * - ``IndexMismatchError``
     - The merged frame is missing index tuples that exist in the reference.
   * - ``PatternCoverageError``
     - Pattern intervals do not fully cover the data intervals.
   * - ``RealNumberError``
     - Draw / value columns contain NaN, Inf, zero, or non-numeric entries.
   * - ``UniquenessError``
     - A list-valued column has rows with duplicate elements.
   * - ``ConfigError``
     - The splitter's ``data`` / ``pattern`` / ``population`` configs are
       internally inconsistent.
   * - ``PyDisaggValidationGroup``
     - Several independent validators failed within a single parse step
       (raised at the *end* of that step — pyDisagg still fails fast and does
       not proceed to subsequent parse steps).

Reading an error message
------------------------

The rendered message looks like this::

    pyDisagg: missing 2 required columns
      in `pattern` (AgeSplitter.parse_pattern)
      - Missing columns (2): age_group_years_start, val_sd
      - Closest matches in DataFrame: `age_group_years_start` -> `age_start`
      Offending rows (showing 5 of 12):
         location_id  sex_id  ...
                  10       1
                  ...
      Hint: column names are case-sensitive; rename in R with
            `names(df)[names(df) == 'old'] <- 'new'` or set them on the
            config object.

The header line tells you *what* failed. The ``in \`...\``` line tells you
*which* input was at fault and *where* in the code the check happened.
``Offending rows`` is a sample of bad rows (also available programmatically),
and ``Hint`` is a remediation suggestion.

Catching errors in Python
-------------------------

.. code-block:: python

    from pydisagg.ihme.errors import PyDisaggError, MissingColumnsError

    try:
        result = splitter.split(data, pattern, population)
    except MissingColumnsError as e:
        # column-rename logic
        print("missing:", e.arg, e.details)
    except PyDisaggError as e:
        # everything else
        print(e.summary)
        if e.offenders is not None:
            print(e.offenders.head())

Catching errors from R / reticulate
-----------------------------------

.. code-block:: r

    library(reticulate)
    pd <- import("pydisagg.ihme.splitter")

    tryCatch(
      result <- splitter$split(data, pattern, population),
      error = function(e) {
        # full pyDisagg message including hint and offender preview
        message(conditionMessage(e))

        # structured access to the underlying exception
        err <- reticulate::py_last_error()
        cat("which input:", err$value$arg, "\n")
        cat("where      :", err$value$where, "\n")
        if (!is.null(err$value$offenders)) {
          View(err$value$offenders)  # data.frame of offending rows
        }
      }
    )

``diagnose()`` — preflight without raising
------------------------------------------

When you want to inspect every problem in one pass without writing a
``tryCatch``, call the splitter's ``diagnose()`` method. It runs every
validator, swallows the resulting errors, and returns a tidy ``DataFrame``::

    report = splitter.diagnose(data, pattern, population)
    # report has columns: arg, where, check, summary, n_offenders, hint

From R::

    report <- splitter$diagnose(data, pattern, population)
    View(report)

``diagnose()`` only runs the next parse step if the previous one is clean
(failures cascade, so reporting downstream failures against half-parsed data
is misleading).

Fail-fast semantics
-------------------

pyDisagg fails fast at the **parse-step** boundary:

1. ``parse_data`` runs every applicable data validator. If any fail, a
   ``PyDisaggValidationGroup`` is raised with the full list. ``parse_pattern``
   is not attempted.
2. Only if ``parse_data`` succeeds does ``parse_pattern`` run. Same contract.
3. Only if ``parse_pattern`` succeeds does ``parse_population`` run.

Independent checks within a single step are aggregated so you can fix them
all at once, but downstream steps are never run against bad data.
