import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas import DataFrame
from pydantic import BaseModel

from pydisagg.disaggregate import split_datapoint
from pydisagg.ihme.errors import ConfigError, ErrorCollector, PyDisaggError
from pydisagg.ihme.schema import Schema
from pydisagg.ihme.validator import (
    validate_columns,
    validate_index,
    validate_interval,
    validate_noindexdiff,
    validate_nonan,
    validate_pat_coverage,
    validate_positive,
    validate_realnumber,
)
from pydisagg.models import LogOddsModel, RateMultiplicativeModel


class AgeDataConfig(Schema):
    index: list[str]
    age_lwr: str
    age_upr: str
    val: str
    val_sd: str
    # sample_size: str | None

    @property
    def columns(self) -> list[str]:
        base_columns = self.index + [
            self.age_lwr,
            self.age_upr,
            self.val,
            self.val_sd,
        ]
        # if self.sample_size is not None:
        #     base_columns.append(self.sample_size)
        return list(set(base_columns))


class AgePopulationConfig(Schema):
    index: list[str]
    val: str

    prefix: str = "pop_"

    @property
    def columns(self) -> list[str]:
        return self.index + [self.val]

    @property
    def val_fields(self) -> list[str]:
        return ["val"]


class AgePatternConfig(Schema):
    by: list[str]
    age_key: str
    age_lwr: str
    age_upr: str

    draws: list[str] = []
    val: str = "val"
    val_sd: str = "val_sd"
    prefix: str = "pat_"

    @property
    def index(self) -> list[str]:
        return self.by + [self.age_key]

    @property
    def columns(self) -> list[str]:
        return self.index + [
            self.age_lwr,
            self.age_upr,
            self.val,
            self.val_sd,
        ]

    @property
    def val_fields(self) -> list[str]:
        return [
            "age_lwr",
            "age_upr",
            "val",
            "val_sd",
        ]


class AgeSplitter(BaseModel):
    data: AgeDataConfig
    pattern: AgePatternConfig
    population: AgePopulationConfig

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        # Run config-consistency checks AFTER pydantic init so our
        # ConfigError reaches the caller unwrapped (pydantic v2 wraps any
        # exception raised from `model_post_init` in a ValidationError,
        # which loses our class and is confusing for R/reticulate users).
        self._check_config()

    def _check_config(self) -> None:
        """Extra validation of all the index."""
        where = "AgeSplitter init"
        # `data`, `pattern`, `population` are required pydantic fields with
        # no default; pydantic raises before this point if any are missing,
        # so we don't re-check for None here.
        extra = set(self.pattern.by) - set(self.data.index)
        if extra:
            raise ConfigError(
                "`pattern.by` must be a subset of `data.index`",
                arg="config",
                where=where,
                details=[
                    f"pattern.by   = {self.pattern.by}",
                    f"data.index   = {self.data.index}",
                    f"unexpected in pattern.by: {sorted(extra)}",
                ],
                hint="typo? check the spelling and case of the index columns.",
            )
        if self.pattern.age_key in self.data.index:
            raise ConfigError(
                "`pattern.age_key` must not appear in `data.index`",
                arg="config",
                where=where,
                details=[
                    f"pattern.age_key = {self.pattern.age_key!r}",
                    f"data.index      = {self.data.index}",
                ],
                hint=(
                    "the age key identifies a pattern row, not a data row. "
                    "Remove it from `data.index`."
                ),
            )
        if self.pattern.age_key not in self.population.index:
            raise ConfigError(
                "`pattern.age_key` must be in `population.index`",
                arg="config",
                where=where,
                details=[
                    f"pattern.age_key  = {self.pattern.age_key!r}",
                    f"population.index = {self.population.index}",
                ],
                hint=(
                    "population must be available at the pattern's age "
                    "granularity. Add the age key to `population.index`."
                ),
            )
        pop_extra = set(self.population.index) - set(
            self.data.index + self.pattern.index
        )
        if pop_extra:
            raise ConfigError(
                "`population.index` must be a subset of "
                "`data.index + pattern.index`",
                arg="config",
                where=where,
                details=[
                    f"population.index = {self.population.index}",
                    f"data.index       = {self.data.index}",
                    f"pattern.index    = {self.pattern.index}",
                    f"unexpected in population.index: {sorted(pop_extra)}",
                ],
            )

    def parse_data(self, data: DataFrame, positive_strict: bool) -> DataFrame:
        where = "AgeSplitter.parse_data"
        # missing columns blocks every downstream check; fail-fast on it
        validate_columns(data, self.data.columns, where, arg="data")

        data = data[self.data.columns].copy()
        with ErrorCollector(arg="data", where=where) as ec:
            ec.run(validate_index, data, self.data.index, where, arg="data")
            ec.run(validate_nonan, data, where, arg="data")
            ec.run(
                validate_positive,
                data,
                [self.data.val_sd],
                where,
                strict=positive_strict,
                arg="data",
            )
            ec.run(
                validate_interval,
                data,
                self.data.age_lwr,
                self.data.age_upr,
                self.data.index,
                where,
                arg="data",
            )
        return data

    def parse_pattern(
        self, data: DataFrame, pattern: DataFrame, positive_strict: bool
    ) -> DataFrame:
        where = "AgeSplitter.parse_pattern"

        # don't mutate the caller's DataFrame when computing val/val_sd
        # from draws below
        pattern = pattern.copy()

        # Check if val and val_sd are missing, and generate them if necessary
        if not all(
            col in pattern.columns
            for col in [self.pattern.val, self.pattern.val_sd]
        ):
            if not self.pattern.draws:
                raise ConfigError(
                    "`pattern` lacks `val` and `val_sd` columns and no `draws` "
                    "are configured",
                    arg="pattern",
                    where=where,
                    details=[
                        f"expected columns: `{self.pattern.val}`, "
                        f"`{self.pattern.val_sd}`",
                        f"present columns : {list(pattern.columns)}",
                    ],
                    hint=(
                        "either add the value/SE columns to your pattern "
                        "DataFrame, or set `PatternConfig.draws=[...]` so "
                        "they can be computed from draws."
                    ),
                )

            # Generate val and val_sd from draws
            validate_columns(pattern, self.pattern.draws, where, arg="pattern")
            validate_realnumber(
                pattern, self.pattern.draws, where, arg="pattern"
            )
            pattern[self.pattern.val] = pattern[self.pattern.draws].mean(axis=1)
            pattern[self.pattern.val_sd] = pattern[self.pattern.draws].std(
                axis=1
            )

        validate_columns(pattern, self.pattern.columns, where, arg="pattern")

        with ErrorCollector(arg="pattern", where=where) as ec:
            ec.run(validate_nonan, pattern, where, arg="pattern")
            ec.run(
                validate_positive,
                pattern,
                [self.pattern.val_sd],
                where,
                strict=False,
                arg="pattern",
            )
            ec.run(
                validate_interval,
                pattern,
                self.pattern.age_lwr,
                self.pattern.age_upr,
                self.pattern.index,
                where,
                arg="pattern",
            )

        pattern_copy = pattern.copy()
        rename_map = self.pattern.apply_prefix()
        pattern_copy.rename(columns=rename_map, inplace=True)

        # Merge data with pattern
        data_with_pattern = self._merge_with_pattern(data, pattern_copy)

        with ErrorCollector(arg="pattern", where=where) as ec:
            ec.run(
                validate_noindexdiff,
                data,
                data_with_pattern,
                self.data.index,
                where,
                arg="pattern",
            )
            ec.run(
                validate_pat_coverage,
                data_with_pattern,
                self.data.age_lwr,
                self.data.age_upr,
                self.pattern.age_lwr,
                self.pattern.age_upr,
                self.data.index,
                where,
                arg="pattern",
            )

        return data_with_pattern

    def _merge_with_pattern(
        self, data: DataFrame, pattern: DataFrame
    ) -> DataFrame:
        # Validate required columns
        validate_columns(
            pattern,
            self.pattern.columns,
            "AgeSplitter._merge_with_pattern",
            arg="pattern",
        )

        # Subset pattern to only the necessary columns
        pattern = pattern[self.pattern.columns].copy()

        # Proceed with merge
        data_with_pattern = data.merge(pattern, on=self.pattern.by, how="left")

        # Rest of your code (query, dropna, etc.)
        data_with_pattern = data_with_pattern.query(
            f"({self.pattern.age_lwr} >= {self.data.age_lwr} and"
            f" {self.pattern.age_lwr} < {self.data.age_upr}) or"
            f"({self.pattern.age_upr} > {self.data.age_lwr} and"
            f" {self.pattern.age_upr} <= {self.data.age_upr}) or"
            f"({self.pattern.age_lwr} <= {self.data.age_lwr} and"
            f" {self.pattern.age_upr} >= {self.data.age_upr})"
        ).dropna()

        return data_with_pattern

    def parse_population(
        self, data: DataFrame, population: DataFrame
    ) -> DataFrame:
        where = "AgeSplitter.parse_population"
        validate_columns(
            population, self.population.columns, where, arg="population"
        )

        population = population[self.population.columns].copy()

        with ErrorCollector(arg="population", where=where) as ec:
            ec.run(
                validate_index,
                population,
                self.population.index,
                where,
                arg="population",
            )
            ec.run(validate_nonan, population, where, arg="population")

        rename_map = self.population.apply_prefix()
        population.rename(columns=rename_map, inplace=True)

        data_with_population = self._merge_with_population(data, population)

        validate_noindexdiff(
            data,
            data_with_population,
            self.data.index + [self.pattern.age_key],
            where,
            arg="population",
        )
        return data_with_population

    def _merge_with_population(
        self, data: DataFrame, population: DataFrame
    ) -> DataFrame:
        data_with_population = data.merge(
            population,
            on=self.population.index,
            how="left",
        ).dropna()
        return data_with_population

    def _align_pattern_and_population(self, data: DataFrame) -> DataFrame:
        data = data.sort_values(
            self.data.index + [self.pattern.age_lwr, self.pattern.age_upr],
            ignore_index=True,
        )

        data[self.pattern.val + "_aligned"] = data[self.pattern.val]
        data[self.pattern.val_sd + "_aligned"] = data[self.pattern.val_sd]
        data[self.population.val + "_aligned"] = data[self.population.val]

        index_group = data.reset_index().groupby(self.data.index)["index"]
        index_first = index_group.first().to_list()
        index_last = index_group.last().to_list()

        data.loc[index_first, self.population.val + "_aligned"] = data.loc[
            index_first
        ].eval(
            f"{self.population.val} "
            f"/ ({self.pattern.age_upr} - {self.pattern.age_lwr}) "
            f"* ({self.pattern.age_upr} - {self.data.age_lwr})"
        )

        data.loc[index_last, self.population.val + "_aligned"] = data.loc[
            index_last
        ].eval(
            f"{self.population.val} "
            f"/ ({self.pattern.age_upr} - {self.pattern.age_lwr}) "
            f"* ({self.data.age_upr} - {self.pattern.age_lwr})"
        )

        # Not used right now, but useful in checking how we handle population partitioning
        # Can be used to split sample sizes using the pseudo-proportion
        data[self.population.val + "_total"] = data.groupby(self.data.index)[
            self.population.val + "_aligned"
        ].transform(lambda x: x.sum())
        data[self.population.val + "_proportion"] = (
            data[self.population.val + "_aligned"]
            / data[self.population.val + "_total"]
        )

        return data

    def diagnose(
        self,
        data: DataFrame,
        pattern: DataFrame,
        population: DataFrame,
        *,
        positive_strict: bool = True,
    ) -> DataFrame:
        """Run every validator and return a tidy report — does not raise.

        Useful for R users debugging interactively: ``View(splitter$diagnose(...))``.
        Each row describes one failing check.

        Returns
        -------
        pandas.DataFrame
            Columns: ``arg``, ``where``, ``check``, ``summary``, ``n_offenders``,
            ``hint``.
        """
        rows: list[dict] = []

        def record(err: PyDisaggError, check: str) -> None:
            rows.append(
                dict(
                    arg=err.arg,
                    where=err.where,
                    check=check,
                    summary=err.summary,
                    n_offenders=(
                        0 if err.offenders is None else len(err.offenders)
                    ),
                    hint=err.hint or "",
                )
            )

        try:
            parsed = self.parse_data(data, positive_strict=positive_strict)
        except PyDisaggError as e:
            record(e, "parse_data")
            return pd.DataFrame(rows)

        try:
            parsed = self.parse_pattern(
                parsed, pattern, positive_strict=positive_strict
            )
        except PyDisaggError as e:
            record(e, "parse_pattern")
            return pd.DataFrame(rows)

        try:
            self.parse_population(parsed, population)
        except PyDisaggError as e:
            record(e, "parse_population")

        return pd.DataFrame(rows)

    def split(
        self,
        data: DataFrame,
        pattern: DataFrame,
        population: DataFrame,
        model: Literal["rate", "logodds"] = "rate",
        output_type: Literal["rate", "count"] = "rate",
        propagate_zeros=False,
    ) -> DataFrame:
        """
        Splits the data based on the given pattern and population. The split
        results are added to the data as new columns.

        Parameters
        ----------
        data : DataFrame
            The data to be split.
        pattern : DataFrame
            The pattern to be used for splitting the data.
        population : DataFrame
            The population to be used for splitting the data.
        model : str, optional
            The model to be used for splitting the data, by default "rate".
            Can be "rate" or "logodds".
        output_type : str, optional
            The type of output to be returned, by default "rate".
        propagate_zeros : Bool, optional
            Whether to propagate pre-split zeros as post split zeros. Default false

        Returns
        -------
        DataFrame
            The two main output columns are: 'age_split_result' and 'age_split_result_se'.
            There are additional intermediate columns for sanity checks and
            calculations (have a prefix of pat_ or pop_, and a suffix of _aligned).

        """
        model_mapping = {
            "rate": RateMultiplicativeModel(),
            "logodds": LogOddsModel(),
        }

        if model not in model_mapping:
            raise ConfigError(
                f"unknown `model`: {model!r}",
                arg="config",
                where="AgeSplitter.split",
                details=[
                    f"valid options: {list(model_mapping.keys())}",
                ],
            )

        model_instance = model_mapping[model]

        # If not propagating zeros,then positivity has to be strict
        if self.population.prefix_status == "prefixed":
            self.population.remove_prefix()
        if self.pattern.prefix_status == "prefixed":
            self.pattern.remove_prefix()
        data = self.parse_data(data, positive_strict=not propagate_zeros)
        data = self.parse_pattern(
            data, pattern, positive_strict=not propagate_zeros
        )
        data = self.parse_population(data, population)

        data = self._align_pattern_and_population(data)

        # where split happens
        data["age_split_result"], data["age_split_result_se"] = np.nan, np.nan
        data["age_split"] = (
            0  # Indicate that the row was not split by age initially
        )

        if propagate_zeros is True:
            data_zero = data[
                (data[self.data.val] == 0)
                | (data[self.pattern.val + "_aligned"] == 0)
            ]
            data = data[data[self.data.val] > 0]
            # Manually split zero values
            data_zero["age_split_result"] = 0.0
            data_zero["age_split_result_se"] = 0.0
            data_zero["n_ages_being_split_into"] = 1

            # Warn for all zero propagation
            num_zval = (data[self.data.val] == 0).sum()
            num_zpat = (data[self.pattern.val + "_aligned"] == 0).sum()
            num_overlap = (
                (data[self.data.val] == 0)
                * (data[self.pattern.val + "_aligned"] == 0)
            ).sum()
            if num_zval > 0:
                warnings.warn(
                    f"{num_zval} zeros produced from propagating pre-split zero values"
                )
            if num_zpat > 0:
                warnings.warn(
                    f"{num_zpat} zeros produced from propagating pattern zero values"
                )
            if num_overlap > 0:
                warnings.warn(
                    f"{num_overlap} zeros produced from this were overlapping"
                )

        data_group = data.groupby(self.data.index)
        if output_type == "count":
            pop_normalize = False
        elif output_type == "rate":
            pop_normalize = True

        n_ages_being_split_into = []

        for key, data_sub in data_group:
            split_result, SE = split_datapoint(
                observed_total=data_sub[self.data.val].iloc[0],
                bucket_populations=data_sub[
                    self.population.val + "_aligned"
                ].to_numpy(),
                rate_pattern=data_sub[self.pattern.val + "_aligned"].to_numpy(),
                model=model_instance,
                output_type=output_type,  # handled by model_mapping
                normalize_pop_for_average_type_obs=pop_normalize,
                observed_total_se=data_sub[self.data.val_sd].iloc[0],
                pattern_covariance=np.diag(
                    data_sub[self.pattern.val_sd + "_aligned"].to_numpy() ** 2
                ),
            )
            index = data_group.groups[key]
            data.loc[index, "age_split_result"] = split_result
            data.loc[index, "age_split_result_se"] = SE
            # Check if the split values are different from the original values
            if not np.allclose(split_result, data_sub[self.data.val].iloc[0]):
                data.loc[index, "age_split"] = (
                    1  # Indicate that the row was split by age
                )
            n_ages_being_split_into.extend([len(index)] * len(index))

        if propagate_zeros is True:
            data = pd.concat([data, data_zero])
            n_ages_being_split_into.extend([1] * len(data_zero))

        self.pattern.remove_prefix()
        self.population.remove_prefix()

        data["n_ages_being_split_into"] = n_ages_being_split_into

        return data
