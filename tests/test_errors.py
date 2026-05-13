"""Tests for the R-friendly error layer added in pyDisagg's error revamp."""

import numpy as np
import pandas as pd
import pytest

from pydisagg.ihme.errors import (
    ConfigError,
    DuplicateIndexError,
    ErrorCollector,
    MissingColumnsError,
    NaNError,
    NonPositiveError,
    PyDisaggError,
    PyDisaggValidationGroup,
)
from pydisagg.ihme.splitter import (
    AgeDataConfig,
    AgePatternConfig,
    AgePopulationConfig,
    AgeSplitter,
    CatDataConfig,
    CatPatternConfig,
    CatPopulationConfig,
    CatSplitter,
)
from pydisagg.ihme.validator import (
    validate_columns,
    validate_index,
    validate_nonan,
    validate_positive,
)


class TestMissingColumnsError:
    def test_subclasses_keyerror_and_pydisaggerror(self):
        try:
            validate_columns(
                pd.DataFrame({"a": [1]}), ["missing_col"], "where", arg="data"
            )
        except MissingColumnsError as e:
            assert isinstance(e, KeyError)
            assert isinstance(e, PyDisaggError)
            assert e.arg == "data"
            assert e.where == "where"
        else:
            pytest.fail("expected MissingColumnsError")

    def test_typo_suggestion(self):
        df = pd.DataFrame({"location_id": [1], "year_id": [2020]})
        try:
            validate_columns(df, ["locaton_id"], "w")
        except MissingColumnsError as e:
            msg = str(e)
            assert "location_id" in msg
            assert "->" in msg or "Closest matches" in msg
        else:
            pytest.fail("expected MissingColumnsError")

    def test_no_quoted_message_in_str(self):
        # KeyError's default __str__ wraps in quotes — we override it.
        try:
            validate_columns(pd.DataFrame({"a": [1]}), ["b"], "w")
        except MissingColumnsError as e:
            assert not str(e).startswith("'")


class TestOffendersAttached:
    def test_nonan_offenders(self):
        df = pd.DataFrame({"a": [1, np.nan, 3], "b": [4, 5, np.nan]})
        with pytest.raises(NaNError) as exc:
            validate_nonan(df, "w", arg="data")
        e = exc.value
        assert e.offenders is not None
        assert len(e.offenders) == 2
        assert isinstance(e.offenders, pd.DataFrame)

    def test_positive_offenders(self):
        df = pd.DataFrame({"val_sd": [1.0, -2.0, 3.0, -4.0]})
        with pytest.raises(NonPositiveError) as exc:
            validate_positive(df, ["val_sd"], "w", strict=False)
        assert len(exc.value.offenders) == 2

    def test_duplicate_index_offenders(self):
        df = pd.DataFrame(
            {"loc": [1, 1, 2, 2, 2], "year": [2000, 2000, 2001, 2001, 2002]}
        )
        with pytest.raises(DuplicateIndexError) as exc:
            validate_index(df, ["loc", "year"], "w")
        assert len(exc.value.offenders) > 0


class TestErrorCollector:
    def test_aggregates_into_group(self):
        df = pd.DataFrame({"val": [1.0, -1.0], "val_sd": [np.nan, -1.0]})
        with pytest.raises(PyDisaggValidationGroup) as exc:
            with ErrorCollector(arg="data", where="w") as ec:
                ec.run(validate_nonan, df, "w")
                ec.run(validate_positive, df, ["val", "val_sd"], "w")
        assert len(exc.value.errors) == 2
        assert exc.value.arg == "data"

    def test_single_error_unwrapped(self):
        # When only one validator fails, that error is raised directly.
        df = pd.DataFrame({"val": [1.0, np.nan]})
        with pytest.raises(NaNError):
            with ErrorCollector(arg="data", where="w") as ec:
                ec.run(validate_nonan, df, "w")
                ec.run(validate_positive, df, ["val"], "w")

    def test_passes_through_non_pydisagg_errors(self):
        with pytest.raises(RuntimeError):
            with ErrorCollector():
                raise RuntimeError("not a validation error")

    def test_non_pydisagg_supersedes_already_collected(self):
        # If a PyDisaggError was collected and then a non-pyDisagg error
        # propagates, the non-pyDisagg error must win — collected errors
        # are dropped, not silently re-raised as a group. Real bugs
        # should never be hidden behind validation noise.
        df = pd.DataFrame({"val": [1.0, np.nan]})
        with pytest.raises(RuntimeError, match="real bug"):
            with ErrorCollector(arg="data", where="w") as ec:
                ec.run(validate_nonan, df, "w")
                assert len(ec.errors) == 1
                raise RuntimeError("real bug")

    def test_propagates_arg_and_where(self):
        df = pd.DataFrame({"a": [np.nan]})
        with pytest.raises(NaNError) as exc:
            with ErrorCollector(arg="population", where="MySplitter.p") as ec:
                ec.run(validate_nonan, df, "")
        # the raised error inherits arg/where from the collector
        assert exc.value.arg == "population"
        assert exc.value.where == "MySplitter.p"


class TestFailFastPerStep:
    """Aggregation is intra-step; downstream steps must not run on bad data."""

    def _splitter(self):
        return AgeSplitter(
            data=AgeDataConfig(
                index=["location_id", "sex_id", "year_id"],
                age_lwr="age_start",
                age_upr="age_end",
                val="val",
                val_sd="val_sd",
            ),
            pattern=AgePatternConfig(
                by=["location_id", "sex_id", "year_id"],
                age_key="age_group_id",
                age_lwr="pat_age_start",
                age_upr="pat_age_end",
            ),
            population=AgePopulationConfig(
                index=["location_id", "sex_id", "year_id", "age_group_id"],
                val="population",
            ),
        )

    def test_parse_data_blocks_parse_pattern(self):
        splitter = self._splitter()
        # parse_data should raise on missing columns; parse_pattern unreached.
        bad_data = pd.DataFrame(
            {"location_id": [1], "sex_id": [1], "year_id": [2000]}
        )
        with pytest.raises(MissingColumnsError):
            splitter.split(
                data=bad_data,
                pattern=pd.DataFrame(),  # would also fail
                population=pd.DataFrame(),
            )


class TestConfigError:
    def test_age_splitter_subset_check(self):
        with pytest.raises(ConfigError) as exc:
            AgeSplitter(
                data=AgeDataConfig(
                    index=["location_id"],
                    age_lwr="a",
                    age_upr="b",
                    val="v",
                    val_sd="s",
                ),
                pattern=AgePatternConfig(
                    by=["typoed_col"],
                    age_key="age_group_id",
                    age_lwr="x",
                    age_upr="y",
                ),
                population=AgePopulationConfig(
                    index=["location_id", "age_group_id"], val="p"
                ),
            )
        assert exc.value.arg == "config"
        assert "pattern.by" in str(exc.value)

    def test_cat_splitter_target_col_check(self):
        with pytest.raises(ConfigError):
            CatSplitter(
                data=CatDataConfig(
                    index=["loc", "year", "target"],
                    cat_group="target",
                    val="v",
                    val_sd="s",
                ),
                pattern=CatPatternConfig(by=["loc", "year"], cat="target"),
                population=CatPopulationConfig(
                    index=["loc", "year"],  # missing target
                    val="p",
                ),
            )


class TestRenderedMessage:
    """Lock in the user-visible message format. Updating this test is a
    deliberate decision because R/reticulate users read these messages
    verbatim."""

    def test_full_render_shape(self):
        df = pd.DataFrame({"location_id": [1, 2], "year_id": [2000, 2001]})
        try:
            validate_columns(
                df,
                ["location_id", "locaton_id", "missing_col"],
                "AgeSplitter.parse_pattern",
                arg="pattern",
            )
        except MissingColumnsError as e:
            msg = str(e)
        else:
            pytest.fail("expected MissingColumnsError")

        # header carries the package prefix + summary
        assert msg.splitlines()[0].startswith("pyDisagg:")
        assert "missing 2 required columns" in msg
        # location line names both the offending arg and the where context
        assert "`pattern`" in msg
        assert "AgeSplitter.parse_pattern" in msg
        # details list missing columns
        assert "locaton_id" in msg and "missing_col" in msg
        # typo suggestion + R-friendly hint surface
        assert "locaton_id" in msg and "location_id" in msg
        assert "->" in msg
        assert "Hint:" in msg

    def test_offender_preview_in_message(self):
        df = pd.DataFrame({"val": [1.0, -2.0, 3.0, -4.0]})
        try:
            validate_positive(df, ["val"], "where", arg="data")
        except PyDisaggError as e:
            msg = str(e)
        else:
            pytest.fail("expected PyDisaggError")

        assert "Offending rows" in msg
        assert "showing 2 of 2" in msg
        # at least one offending value appears verbatim
        assert "-2" in msg or "-4" in msg
        assert "py_last_error()$offenders" in msg

    def test_reticulate_preamble_on(self, monkeypatch):
        # When RETICULATE_PYTHON is set, the header gains an orient-the-user
        # preamble. Render-time detection so the marker tracks env state.
        monkeypatch.setenv("RETICULATE_PYTHON", "/path/to/python")
        try:
            validate_columns(pd.DataFrame({"a": [1]}), ["b"], "w")
        except PyDisaggError as e:
            assert "(Python error via reticulate)" in str(e)
        else:
            pytest.fail("expected PyDisaggError")

    def test_reticulate_preamble_off(self, monkeypatch):
        monkeypatch.delenv("RETICULATE_PYTHON", raising=False)
        try:
            validate_columns(pd.DataFrame({"a": [1]}), ["b"], "w")
        except PyDisaggError as e:
            assert "reticulate" not in str(e)
        else:
            pytest.fail("expected PyDisaggError")


class TestDiagnose:
    def test_diagnose_returns_dataframe_without_raising(self):
        splitter = AgeSplitter(
            data=AgeDataConfig(
                index=["location_id", "sex_id", "year_id"],
                age_lwr="age_start",
                age_upr="age_end",
                val="val",
                val_sd="val_sd",
            ),
            pattern=AgePatternConfig(
                by=["location_id", "sex_id", "year_id"],
                age_key="age_group_id",
                age_lwr="pat_age_start",
                age_upr="pat_age_end",
            ),
            population=AgePopulationConfig(
                index=["location_id", "sex_id", "year_id", "age_group_id"],
                val="population",
            ),
        )
        # All three frames empty / missing — diagnose should still return a
        # DataFrame describing the failure, not raise.
        report = splitter.diagnose(
            data=pd.DataFrame(),
            pattern=pd.DataFrame(),
            population=pd.DataFrame(),
        )
        assert isinstance(report, pd.DataFrame)
        assert len(report) >= 1
        assert {
            "arg",
            "where",
            "check",
            "summary",
            "n_offenders",
            "hint",
        } <= set(report.columns)
