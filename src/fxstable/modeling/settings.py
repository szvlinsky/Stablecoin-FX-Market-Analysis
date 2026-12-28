"""Ustawienia oceny prognoz: sekcja `evaluation` w params.yaml."""

from __future__ import annotations

from datetime import date
from typing import Literal, Self

from pydantic import Field, model_validator

from fxstable.strict import Strict

ExperimentName = Literal["daily", "direction", "barometer", "monthly", "overnight", "official"]


class TuningConfig(Strict):
    """Plan bloków testowych modeli z parametrami (Ridge, XGBoost).

    `refit_every` i `tune_every` to liczba kolejnych chwil prognozy między estymacjami, a
    `validation_window` to długość okna walidacji w jednostkach `origin` (dni albo miesiące).
    """

    block_months: int = Field(ge=1)
    validation_start: date
    validation_window: int = Field(ge=1)
    trials: int = Field(ge=1)
    tune_every: int = Field(ge=1)
    refit_every: int = Field(ge=1)


class ExperimentConfig(Strict):
    """Jeden test pracy: horyzonty, okres testowy i modele. Bez `tuning` liczony jest tylko OLS."""

    horizons: list[int] = Field(min_length=1)
    test_start: date
    min_train: int = Field(ge=1)
    ols_refit_every: int = Field(default=1, ge=1)
    nested_against: Literal["model_a", "random_walk"]  # model węższy w teście Clarka-Westa
    tuning: TuningConfig | None = None

    @model_validator(mode="after")
    def _validation_before_test(self) -> Self:
        if self.tuning and self.tuning.validation_start >= self.test_start:
            raise ValueError("tuning.validation_start musi być przed test_start")
        return self


class EvaluationConfig(Strict):
    """`optuna: true` stroi parametry przed każdym blokiem testowym (wyniki pracy).

    `optuna: false` używa `fixed_params` w tych samych blokach: do modelu zamrożonego przed testem
    końcowym i do szybkiego sprawdzenia, ile daje samo strojenie.
    """

    optuna: bool = True
    workers: int = Field(default=1, ge=1)
    fixed_params: dict[str, dict[str, float | int]] = {}
    experiments: dict[ExperimentName, ExperimentConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _fixed_params_complete(self) -> Self:
        if not self.optuna and not self.fixed_params:
            raise ValueError("evaluation.optuna: false wymaga evaluation.fixed_params")
        return self
