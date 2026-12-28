"""Strojenie Optuną na tej samej, rekurencyjnej ścieżce, której używa ocena końcowa.

`tune` wybiera parametry raz, na danych sprzed jednej chwili. `tuned_forecast` powtarza to przed
każdym okresem testowym (strojenie zagnieżdżone): parametry na rok 2023 wybieramy na tym, co było
znane na początku 2023 r. To odtwarza sytuację prognosty bez jednego, arbitralnego podziału.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed  # type: ignore[import-untyped]

from fxstable.modeling.evaluation import Regressor, recursive_forecast


def tune(
    panel: pd.DataFrame,
    columns: Sequence[str],
    make_model: Callable[[optuna.Trial], Regressor],
    *,
    start: int,
    stop: int,
    trials: int = 30,
    refit_every: int = 6,
    min_train: int = 200,
    seed: int = 0,
) -> optuna.Study:
    """Szuka parametrów wyłącznie na wierszach z `resolved <= stop` (okres przed testem).

    Cel: SSE modelu / SSE błądzenia losowego w oknie [start, stop). Wynik < 1 oznacza przewagę nad
    błądzeniem losowym. Panel jest przycięty PRZED strojeniem, więc okres testowy nie wpływa na
    wybór parametrów nawet pośrednio.
    """
    past = panel[panel["resolved"] <= stop].dropna(subset=["target"])

    def objective(trial: optuna.Trial) -> float:
        forecast = recursive_forecast(
            past,
            "target",
            columns,
            lambda: make_model(trial),
            start=start,
            min_train=min_train,
            refit_every=refit_every,
        )
        used = forecast.notna()
        errors = past.loc[used, "target"] - forecast[used]
        return float(np.sum(errors**2) / np.sum(past.loc[used, "target"] ** 2))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def tuned_forecast(
    panel: pd.DataFrame,
    columns: Sequence[str],
    make_model: Callable[[optuna.Trial], Regressor],
    *,
    blocks: Sequence[tuple[int, int]],
    validation_start: int,
    validation_window: int,
    trials: int = 20,
    tune_every: int = 6,
    refit_every: int = 3,
    min_train: int = 200,
    seed: int = 0,
    fixed: Mapping[str, Any] | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Prognozy z parametrami wybieranymi od nowa przed każdym blokiem testowym [początek, koniec).

    Okno walidacji to ostatnie `validation_window` jednostek czasu przed blokiem, ale nie wcześniej
    niż `validation_start`. Zwraca prognozy oraz tabelę wybranych parametrów (jeden wiersz na blok).

    `fixed` wyłącza Optunę: każdy blok dostaje te same, podane parametry. Bloki i terminy ponownej
    estymacji się nie zmieniają, więc różnica wyników pochodzi wyłącznie ze strojenia.
    """
    out = pd.Series(np.nan, index=panel.index, dtype=float)
    history = []
    for begin, end in blocks:
        if fixed is None:
            study = tune(
                panel,
                columns,
                make_model,
                start=max(validation_start, begin - validation_window),
                stop=begin,
                trials=trials,
                refit_every=tune_every,
                min_train=min_train,
                seed=seed,
            )
            params, loss = study.best_params, study.best_value
        else:
            params, loss = dict(fixed), float("nan")
        chosen = optuna.trial.FixedTrial(params)
        seen = panel[panel["origin"] < end]
        forecast = recursive_forecast(
            seen,
            "target",
            columns,
            lambda best=chosen: make_model(best),  # type: ignore[misc]
            start=begin,
            min_train=min_train,
            refit_every=refit_every,
        )
        block = seen["origin"] >= begin
        out[seen.index[block]] = forecast[block]
        history.append({"begin": begin, "validation_loss": loss, **params})
    return out, pd.DataFrame(history)


def tuned_forecasts[K: Hashable](
    experiments: Mapping[K, Mapping[str, Any]], *, workers: int = 1
) -> dict[K, tuple[pd.Series, pd.DataFrame]]:
    """Wiele wywołań `tuned_forecast` jedną pulą procesów: nazwa -> argumenty eksperymentu.

    Bloki testowe są od siebie niezależne i mają stałe ziarno, więc liczymy każdy osobno.
    Wynik jest identyczny z wersją sekwencyjną, zmienia się tylko czas.
    """
    parts = [
        (name, {**setup, "blocks": [block]})
        for name, setup in experiments.items()
        for block in setup["blocks"]
    ]
    done = Parallel(n_jobs=workers)(delayed(tuned_forecast)(**setup) for _, setup in parts)
    out = {}
    for name in experiments:
        pieces = [result for (owner, _), result in zip(parts, done, strict=True) if owner == name]
        forecast = pd.concat([piece[0] for piece in pieces], axis=1).ffill(axis=1).iloc[:, -1]
        history = pd.concat([piece[1] for piece in pieces], ignore_index=True)
        out[name] = (forecast.rename(None), history)
    return out
