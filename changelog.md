## [0.7.0] - 2026-05-12

### Breaking

- **Minimum Python version raised to 3.11.** Prior versions advertised
  `requires-python = ">=3.6"` but the code already relied on 3.11-only
  features (`enum.StrEnum`, PEP 604 `X | Y` unions, walrus operator).
  The metadata now reflects reality. Users on 3.10 or earlier need to
  upgrade.
- **Exception message format changed.** Any caller that pattern-matches
  on raw error strings (e.g. `pytest.raises(match=...)` with the old
  `"Parsing Data has missing columns: ..."` text) will need to update.
  Exception *classes* (`KeyError`, `ValueError`) are preserved.
- **`SexSplitter(model='logodds')`** now raises `ConfigError` instead of
  bare `ValueError`. `ConfigError` still subclasses `ValueError`, so
  `except ValueError` keeps working.

### Added

- **R-friendly error layer.** New `pydisagg.ihme.errors` module introduces a
  single `PyDisaggError` hierarchy (`MissingColumnsError`, `NaNError`,
  `NonPositiveError`, `IntervalError`, `IndexMismatchError`,
  `PatternCoverageError`, `RealNumberError`, `UniquenessError`,
  `DuplicateIndexError`, `ConfigError`, `PyDisaggValidationGroup`). Each
  subclass still inherits the appropriate stdlib exception
  (`KeyError`/`ValueError`) for backward compatibility, but adds structured
  `arg`, `where`, `offenders` (DataFrame), `hint`, and `details` attributes.
  Messages render cleanly through `reticulate::py_last_error()`.
- **Typo suggestions.** `MissingColumnsError` runs `difflib` against the
  DataFrame's columns and suggests close matches in the message.
- **Offender previews.** Validators now attach up to 50 offending rows to
  the raised error, with the first 5 embedded in the message text. R users
  can inspect via `py_last_error()$value$offenders`.
- **Per-step aggregation.** `ErrorCollector` runs every independent
  validator within a parse step and raises a `PyDisaggValidationGroup`
  containing all failures at once — while still failing fast at the
  parse-step boundary (downstream steps never see bad data).
- **`diagnose()` method** on `AgeSplitter`, `SexSplitter`, and `CatSplitter`.
  Runs every validator and returns a tidy DataFrame report instead of
  raising — useful for interactive debugging from R (`View()`).
- **Reticulate detection (best-effort).** Error messages add a
  `(Python error via reticulate)` preamble when the embedded Python sees
  `RETICULATE_PYTHON` in its environment. If reticulate doesn't propagate
  that variable to the child process, the preamble simply doesn't appear
  — the rest of the message is unchanged.

### Changed

- Splitter config-consistency checks moved out of `model_post_init` into
  an explicit `_check_config()` invoked from a custom `__init__` (still
  during construction). The change is so `ConfigError` reaches the caller
  unwrapped — pydantic v2 wraps any exception raised from `model_post_init`
  in a `ValidationError`, which loses our class and is confusing for
  R/reticulate users.
- Several splitter methods dropped redundant `try`/`except` wrappers that
  re-raised the same message twice.

### Migration

- `from pydisagg.ihme.errors import PyDisaggError` for the new base class.
- Existing `except KeyError` / `except ValueError` blocks continue to work.
- Existing message-string assertions in your own tests may need updating;
  see `tests/test_validator.py` for the new format.

## [0.6.2] - 2025-07-28


### Changed

- **Logodds model behavior:** The `logodds` option now raises a `ValueError` immediately instead of executing deprecated functionality. Users are directed to use `cat_splitter` function with sex-specific patterns instead.
- **Error messaging:** Updated logodds deprecation message to be more specific about alternative approaches.

### Technical

- Cleaned up unused imports (`warnings`, `scipy.special.expit`, `LogOddsModel`).

## [0.5.1] - 2024-07-09

### Added

- **Count splitting:**
  - `output_type = 'rate'` satisfies the condition that the population weighted mean of the post-split result adds up to the pre-split value.
  - `output_type = 'total'` satisfies the condition that the SUM of the post-split results adds up to the pre-split value.

- **Age splitting columns:**
  - `Population_total`: the sum of age group specific populations across a study.
  - `Population_proportion`: the normalized population in each post-split group.
  - Implication: can multiply `population_proportion` by sample study size to get the post-split pseudo sample sizes.

### Fixed

- Error messaging in sex splitting if a population is missing.

## [0.5.0] - 2024-06-17

### Added
- Sex splitting API, it requires data, ratio pattern, population. It assumes the ratio is female/male (requires draw mean and standard error).
- Propagating Zeros, there is now an optional argument to the end of the split function in AgeSplitter, `propagate_zeros=False` which can now be switched to `True` if there are 0s that you’d like to keep. *WARNING* This changes standard error of the estimate to be 0 as well. Short reason: we assume a binomial distribution that is strictly positive.

### Changes
- Restructured files, which will change import call in python but should not impact R users.
- Age-splitting API now has “Age” appended to the front of the config files for clarity/ consistency (DataConfig -> AgeDataConfig).
- Error messages. Thanks to the feedback from the users we have changed the error messaging to be more succinct.

### Bug-fix
- If a study had an age range fully contained within a single age group pattern it would error with “pattern not found”. This is now rectified and the study should be passed through. Keep in mind that the pre-split and post-split values will be the same.