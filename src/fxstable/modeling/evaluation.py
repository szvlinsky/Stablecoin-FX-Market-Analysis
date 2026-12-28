"""Jedna ścieżka oceny prognoz dla wszystkich modeli i wszystkich tabel gold.

Zasada czasu: wiersz panelu ma `origin` (kiedy cechy są znane) i `resolved` (kiedy znany jest
wynik). Model w chwili t uczy się tylko na wierszach z `resolved <= t`. Dzięki temu nakładające się
cele wielookresowe nie przeciekają do uczenia i osobne czyszczenie (purging) nie jest potrzebne.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats  # type: ignore[import-untyped]
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from fxstable.modeling.metrics import newey_west_t


class Regressor(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...  # noqa: N803  (konwencja scikit-learn)

    def predict(self, X: Any) -> Any: ...  # noqa: N803


def r2_oos(y: npt.ArrayLike, benchmark: npt.ArrayLike, forecast: npt.ArrayLike) -> float:
    """R² poza próbą (Campbell, Thompson 2008): 1 - SSE(model)/SSE(benchmark). > 0: lepszy."""
    actual = np.asarray(y, float)
    base = np.sum((actual - np.asarray(benchmark, float)) ** 2)
    return float(1 - np.sum((actual - np.asarray(forecast, float)) ** 2) / base)


def mae_gain(y: npt.ArrayLike, benchmark: npt.ArrayLike, forecast: npt.ArrayLike) -> float:
    """1 - suma błędów bezwzględnych modelu / benchmarku: R² bez podnoszenia błędów do kwadratu."""
    actual = np.asarray(y, float)
    base = np.sum(np.abs(actual - np.asarray(benchmark, float)))
    return float(1 - np.sum(np.abs(actual - np.asarray(forecast, float))) / base)


def diebold_mariano(
    y: pd.Series, first: pd.Series, second: pd.Series, dates: pd.Series, *, horizon: int
) -> tuple[float, float]:
    """Test Diebolda-Mariano z poprawką Harveya, Leybourne'a i Newbolda.

    Różnice kwadratów błędów uśredniamy po walutach w każdym okresie (waluty są skorelowane),
    a wariancję liczymy z lagiem h-1. Dodatnia statystyka: `second` dokładniejszy niż `first`.
    Zwraca statystykę i dwustronną p-wartość z rozkładu t(T-1).
    """
    gain = (y - first) ** 2 - (y - second) ** 2
    series = gain.groupby(dates.to_numpy()).mean().sort_index()
    periods = len(series)
    if periods <= 2 * horizon:
        return float("nan"), float("nan")
    small_sample = (periods + 1 - 2 * horizon + horizon * (horizon - 1) / periods) / periods
    statistic = newey_west_t(series, horizon - 1) * math.sqrt(small_sample)
    return statistic, float(2 * stats.t.sf(abs(statistic), periods - 1))


def _cluster_draws(clusters: pd.Series, draws: int, seed: int) -> list[npt.NDArray[np.intp]]:
    """Pozycje wierszy w kolejnych losowaniach całych klastrów (ze zwracaniem)."""
    codes = pd.factorize(clusters)[0]
    rows = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    picks = np.random.default_rng(seed).integers(0, len(rows), size=(draws, len(rows)))
    return [np.concatenate([rows[i] for i in pick]) for pick in picks]


def bootstrap_r2(
    y: pd.Series,
    benchmark: pd.Series,
    forecast: pd.Series,
    clusters: pd.Series,
    *,
    draws: int = 2000,
    level: float = 0.90,
    seed: int = 0,
) -> tuple[float, float]:
    """Przedział ufności R²OOS z losowania całych klastrów (walut albo bloków czasu)."""
    base, model = ((y - other).to_numpy(float) ** 2 for other in (benchmark, forecast))
    picks = _cluster_draws(clusters, draws, seed)
    values = [1 - model[rows].sum() / base[rows].sum() for rows in picks]
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def event_share(
    event: pd.Series, clusters: pd.Series, *, draws: int = 2000, level: float = 0.90, seed: int = 0
) -> dict[str, float]:
    """Częstość zdarzenia (w %) z przedziałem ufności z losowania całych klastrów."""
    flags = 100 * event.to_numpy(float)
    values = [flags[rows].mean() for rows in _cluster_draws(clusters, draws, seed)]
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return {"share": float(flags.mean()), "ci_low": float(low), "ci_high": float(high)}


def auroc(
    event: pd.Series,
    signal: pd.Series,
    clusters: pd.Series,
    *,
    draws: int = 500,
    level: float = 0.90,
    seed: int = 0,
) -> dict[str, float]:
    """Pole pod krzywą ROC: 0,5 = sygnał bez wartości, 1 = bezbłędne wskazanie zdarzeń."""
    flags, values = event.to_numpy(int), signal.to_numpy(float)
    sample = [
        roc_auc_score(flags[rows], values[rows])
        for rows in _cluster_draws(clusters, draws, seed)
        if 0 < flags[rows].sum() < len(rows)
    ]
    low, high = np.quantile(sample, [(1 - level) / 2, (1 + level) / 2])
    area = float(roc_auc_score(flags, values))
    return {"auroc": area, "ci_low": float(low), "ci_high": float(high)}


def clustered_ols(
    frame: pd.DataFrame, target: str, columns: Sequence[str], cluster: str, *, within: bool = False
) -> pd.DataFrame:
    """OLS z błędami klastrowanymi (np. po walutach). `within=True` dodaje efekty stałe klastrów.

    Efekty stałe usuwają różnice MIĘDZY krajami, więc współczynnik opisuje zmienność w czasie.
    p-wartość pochodzi z rozkładu t(G-1), gdzie G to liczba klastrów.
    """
    names = list(columns)
    used = frame.dropna(subset=[target, *names])
    values = used[[target, *names]].astype(float)
    centre = values.groupby(used[cluster]).transform("mean") if within else values.mean()
    data = (values - centre).to_numpy()
    y, x = data[:, 0], data[:, 1:]
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    scores = pd.DataFrame(x * (y - x @ beta)[:, None]).groupby(used[cluster].to_numpy()).sum()
    groups = len(scores)
    meat = scores.to_numpy().T @ scores.to_numpy() * groups / (groups - 1)
    errors = np.sqrt(np.diag(bread @ meat @ bread))
    table = pd.DataFrame({"beta": beta, "se": errors, "t": beta / errors}, index=names)
    table["p"] = 2 * stats.t.sf(table["t"].abs(), groups - 1)
    return table.assign(clusters=groups, n=len(used))


def wild_cluster_p(
    frame: pd.DataFrame,
    target: str,
    columns: Sequence[str],
    cluster: str,
    *,
    draws: int = 9999,
    seed: int = 0,
) -> float:
    """p-wartość pierwszej z `columns` w regresji z efektami stałymi klastrów (wild bootstrap).

    Cameron, Gelbach i Miller (2008): przy założeniu zerowego współczynnika znak reszt losujemy
    osobno dla każdego klastra i sprawdzamy, jak często |t| dorównuje wartości z danych. Zwykły
    błąd klastrowany jest za mały, gdy klastrów jest niewiele albo kilka z nich dominuje.
    """
    names = [target, *columns]
    used = frame.dropna(subset=names)
    values = used[names].astype(float)
    data = (values - values.groupby(used[cluster]).transform("mean")).to_numpy()
    y, x = data[:, 0], data[:, 1:]
    codes, labels = pd.factorize(used[cluster])
    groups, rest = len(labels), x[:, 1:]
    fitted = rest @ np.linalg.lstsq(rest, y, rcond=None)[0] if rest.shape[1] else 0 * y

    def by_cluster(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        total = np.zeros((groups, *rows.shape[1:]))
        np.add.at(total, codes, rows)
        return total

    kept, flipped = by_cluster(x * fitted[:, None]), by_cluster(x * (y - fitted)[:, None])
    squares = by_cluster(x[:, :, None] * x[:, None, :])
    bread = np.linalg.inv(x.T @ x)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(draws, groups))
    signs = np.vstack([np.ones(groups), signs])  # pierwszy wiersz to dane bez zmian
    moments = kept + signs[:, :, None] * flipped
    beta = moments.sum(axis=1) @ bread
    scores = moments - np.einsum("gij,dj->dgi", squares, beta)
    errors = np.sqrt(((scores @ bread[0]) ** 2).sum(axis=1))
    ratio = np.abs(beta[:, 0]) / errors
    return float(np.mean(ratio[1:] >= ratio[0] * (1 - 1e-9)))


def recursive_forecast(
    panel: pd.DataFrame,
    target: str,
    columns: Sequence[str],
    make_model: Callable[[], Regressor],
    *,
    start: int,
    min_train: int = 200,
    refit_every: int = 1,
) -> pd.Series:
    """Prognozy rekurencyjne: w każdej chwili `origin >= start` model widzi tylko przeszłość.

    `panel` musi mieć liczbowe kolumny `origin` i `resolved` w tej samej jednostce czasu.
    Zwraca prognozy w indeksie panelu; brak prognozy (za mało danych) to NaN.
    """
    features, outcome = panel[list(columns)], panel[target]
    origin, resolved = panel["origin"].to_numpy(), panel["resolved"].to_numpy()
    known = outcome.notna().to_numpy()
    out = np.full(len(panel), np.nan)
    moments = np.unique(origin[origin >= start])
    position = 0
    while position < len(moments):
        train = known & (resolved <= moments[position])
        if train.sum() < min_train:
            position += 1
            continue
        model = make_model()
        model.fit(features[train], outcome[train])
        # Między estymacjami model się nie zmienia, więc prognozujemy cały blok naraz (szybciej).
        block = moments[position : position + refit_every]
        test = (origin >= block[0]) & (origin <= block[-1])
        out[test] = np.asarray(model.predict(features[test]), float)
        position += len(block)
    return pd.Series(out, index=panel.index)


def score(
    frame: pd.DataFrame,
    target: str,
    benchmark: str,
    forecast: str,
    *,
    horizon: int,
    cluster: str = "currency",
) -> dict[str, float]:
    """Komplet miar dla jednej prognozy: R²OOS z przedziałem 90%, DM i jego p-wartość."""
    used = frame.dropna(subset=[target, benchmark, forecast])
    y, base, model = used[target], used[benchmark], used[forecast]
    low, high = (
        bootstrap_r2(y, base, model, used[cluster])
        if used[cluster].nunique() >= 5
        else (float("nan"), float("nan"))
    )
    statistic, p_value = diebold_mariano(y, base, model, used["origin"], horizon=horizon)
    return {
        "n": float(len(used)),
        "r2_oos": r2_oos(y, base, model),
        "ci_low": low,
        "ci_high": high,
        "dm": statistic,
        "p": p_value,
    }
