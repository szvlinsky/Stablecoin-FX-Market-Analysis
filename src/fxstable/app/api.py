"""API tylko do odczytu: `uv run --group app uvicorn fxstable.app.api:app`, opis pod `/docs`."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse

from fxstable.app.barometer import Account, Barometer, fit_barometers, last_known
from fxstable.app.data import MISSING, MODEL_CARD, has_data, load_inputs
from fxstable.modeling.settings import ExperimentName
from fxstable.report.inputs import Inputs

app = FastAPI(
    title="fxstable",
    version=version("fxstable"),
    description="Zamrożone wyniki pracy o stablecoinach i kursach walut. Dane badawcze, "
    "a nie porada inwestycyjna.",
)


@lru_cache(maxsize=1)
def _loaded() -> Inputs:
    return load_inputs()


def inputs() -> Inputs:
    data = _loaded()
    if not has_data(data):
        raise HTTPException(503, MISSING)
    return data


@lru_cache(maxsize=1)
def _fitted() -> dict[int, Barometer]:
    return fit_barometers(_loaded())


def barometers(_: Annotated[Inputs, Depends(inputs)]) -> dict[int, Barometer]:
    return _fitted()


Data = Annotated[Inputs, Depends(inputs)]
Barometers = Annotated[dict[int, Barometer], Depends(barometers)]


def records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Wiersze jako JSON; brak wartości to null, bo JSON nie zna NaN."""
    clean = table.astype(object).where(table.notna(), None)
    return [{str(key): value for key, value in row.items()} for row in clean.to_dict("records")]


@app.get("/health")
def health() -> dict[str, Any]:
    data = _loaded()
    return {"status": "ok", "data": has_data(data), "sample_end": data.settings.sample.end}


@app.get("/metrics/{experiment}")
def metrics(experiment: ExperimentName, data: Data) -> list[dict[str, Any]]:
    """Miary testu poza próbą: R² modeli A i B oraz p-wartości."""
    return records(data.measures(experiment))


@app.get("/forecasts/{experiment}")
def forecasts(
    experiment: ExperimentName,
    horizon: int,
    data: Data,
    currency: str | None = None,
    model: Literal["OLS", "Ridge", "XGBoost"] = "OLS",
) -> list[dict[str, Any]]:
    """Prognozy z okresu testowego i to, co wydarzyło się naprawdę (`target`)."""
    table = data.forecasts
    chosen = (table[["experiment", "horizon", "model"]] == [experiment, horizon, model]).all(axis=1)
    if currency is not None:
        chosen &= table["currency"] == currency.upper()
    if not chosen.any():
        raise HTTPException(404, "Brak prognoz dla tych ustawień.")
    columns = ["date", "currency", "group", "task", "version", "target", "forecast"]
    return records(table.loc[chosen, columns])


@app.get("/barometer")
def barometer(
    premium: Annotated[float, Query(gt=-100, le=300, description="Premia krypto w %")],
    momentum_3: Annotated[
        float, Query(ge=-100, le=300, description="Zmiana kursu z 3 miesięcy, log, w %")
    ],
    models: Barometers,
    horizon: int = 6,
    account: Account = "closed",
) -> dict[str, Any]:
    """Prognoza osłabienia waluty z głównego modelu H2, z przedziałem z błędów testu."""
    if horizon not in models:
        raise HTTPException(422, f"Horyzont to jedna z wartości: {sorted(models)}.")
    return asdict(models[horizon].forecast(premium, momentum_3, account))


@app.get("/barometer/last")
def barometer_last(data: Data) -> list[dict[str, Any]]:
    """Ostatnia znana premia i zmiana kursu każdej waluty w zamrożonej próbie."""
    return records(last_known(data).reset_index())


@app.get("/model-card", response_class=PlainTextResponse)
def model_card() -> str:
    return MODEL_CARD.read_text(encoding="utf-8")
