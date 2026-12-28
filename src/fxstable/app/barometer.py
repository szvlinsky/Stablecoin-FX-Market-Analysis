"""Kalkulator barometru premii: główny model H2 oszacowany na całej zamrożonej próbie."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from fxstable.features.hypotheses.specs import BAROMETER
from fxstable.modeling.models import linear
from fxstable.report.barometer import monthly_frames
from fxstable.report.inputs import Inputs

Account = Literal["closed", "open"]


@dataclass(frozen=True)
class Forecast:
    """Zmiana kursu USD w walucie lokalnej, w %. Dodatnia: waluta lokalna traci."""

    change: float
    low: float
    high: float
    extrapolated: bool


def percent(log_change: float) -> float:
    """Zmiana logarytmiczna razy 100 -> zwykła zmiana procentowa."""
    return 100 * math.expm1(log_change / 100)


@dataclass(frozen=True)
class Barometer:
    intercept: float
    momentum_3: float
    premium: float
    observations: int
    premium_range: tuple[float, float]
    errors: dict[str, tuple[float, float]]  # 10. i 90. percentyl błędów testu w grupie

    def forecast(self, premium: float, momentum_3: float, account: Account) -> Forecast:
        centre = self.intercept + self.momentum_3 * momentum_3 + self.premium * premium
        low, high = self.errors[account]
        known = self.premium_range[0] <= premium <= self.premium_range[1]
        return Forecast(percent(centre), percent(centre + low), percent(centre + high), not known)


def fit_barometers(data: Inputs) -> dict[int, Barometer]:
    """Horyzont -> model B szacowany na wszystkich wierszach, których wynik jest znany."""
    columns, fitted = BAROMETER["B"], {}
    for horizon, frame in monthly_frames(data).items():
        regression = linear().fit(frame[columns], frame["target"])[-1]
        slopes = dict(zip(columns, map(float, regression.coef_), strict=True))
        errors = (frame["target"] - frame["model_b"]).groupby(frame["account"])
        low, high = errors.quantile(0.1), errors.quantile(0.9)
        fitted[horizon] = Barometer(
            intercept=float(regression.intercept_),
            momentum_3=slopes["momentum_3"],
            premium=slopes["premium"],
            observations=len(frame),
            premium_range=(float(frame["premium"].min()), float(frame["premium"].max())),
            errors={str(group): (float(low[group]), float(high[group])) for group in low.index},
        )
    return fitted


def last_known(data: Inputs) -> pd.DataFrame:
    """Ostatnie wartości obu cech każdej waluty w zamrożonej próbie."""
    monthly = data.hypothesis("monthly").dropna(subset=[*BAROMETER["B"], "account"])
    last = monthly.sort_values("month").drop_duplicates("currency", keep="last")
    return last.set_index("currency")[["month", "account", *BAROMETER["B"]]].sort_index()
