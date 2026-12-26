"""Eksperymenty pracy jako funkcja konfiguracji: tabele gold -> prognozy -> tabela wyników.

Każdy eksperyment ma jedną funkcję, która buduje zadania (`Task`): panel z kolumnami `origin`,
`resolved` i `target` oraz cechy modeli A i B. Dalej wszystkie idą tą samą drogą: prognozy
rekurencyjne (OLS oraz modele z parametrami, strojone albo z parametrami stałymi) i te same miary.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fxstable.config import Settings
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.registry import FeatureError
from fxstable.modeling.data import FeatureSet, Kind, load_featureset
from fxstable.modeling.evaluation import diebold_mariano, r2_oos, recursive_forecast, score
from fxstable.modeling.metrics import clark_west, holm
from fxstable.modeling.models import SPACES, linear
from fxstable.modeling.settings import EvaluationConfig, ExperimentConfig
from fxstable.modeling.tuning import tuned_forecasts

Columns = Mapping[str, Sequence[str]]  # "A" / "B" -> cechy modelu
KEYS = ["experiment", "task", "horizon", "group", "model"]


@dataclass(frozen=True)
class Task:
    """Jedno zadanie prognostyczne: panel, cechy modeli A i B oraz podział wyników na grupy."""

    name: str
    horizon: int
    panel: pd.DataFrame  # kolumny: origin, resolved, target, date, currency, group, cluster
    columns: Columns
    ols_columns: Columns
    monthly: bool = False  # jednostka `origin`: miesiąc zamiast dnia

    def origin(self, day: date) -> int:
        return day.year * 12 + day.month if self.monthly else day.toordinal()


@dataclass(frozen=True)
class Evaluation:
    """Wynik `evaluate`: prognozy (długa tabela), miary i parametry użyte w blokach testowych.

    `recent` to te same miary liczone tylko z części testu (`since` lub `seen` w `measure`).
    """

    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    parameters: pd.DataFrame
    optuna: bool
    since: date | None = None
    recent: pd.DataFrame | None = None

    @property
    def shown(self) -> pd.DataFrame:
        """Miary, o które pytał użytkownik: z podanego okresu albo z całego testu."""
        return self.metrics if self.recent is None else self.recent

    def whole(self) -> Evaluation:
        """Ten sam wynik z miarami z całego testu."""
        return replace(self, since=None, recent=None)


# --- zadania --------------------------------------------------------------------------------------


def pooled_task(
    store: FeatureSet, currencies: Sequence[str], horizon: int, kind: Kind = "return"
) -> Task:
    """Panel dzienny wskazanych walut ze stałą dla każdej z nich.

    `return`: zmiana kursu w %. `classification`: kierunek jako +0,5 (osłabienie) i -0,5, więc
    prognoza zero znaczy „nie wiadomo” i te same miary działają bez zmian.
    """
    identity = [f"is_{currency}" for currency in currencies]
    panel = store.task_frame(horizon, kind=kind)
    panel = panel[panel["currency"].isin(currencies)].reset_index(drop=True)
    # cecha pusta w całym zakresie (np. kurs równoległy poza ARS) nie wchodzi do modeli
    filled = panel.notna().any()
    target = 100 * panel["target"] if kind == "return" else panel["target"] - 0.5
    flags = pd.DataFrame({f"is_{c}": (panel["currency"] == c).astype(float) for c in currencies})
    panel = pd.concat([panel.assign(target=target, group="all"), flags], axis=1)
    panel["cluster"] = panel["date"].dt.strftime("%Y-%m")
    full = {
        v: [c for c in store.columns(f"model_{v.lower()}") if filled[c]] + identity for v in "AB"
    }
    small = {v: [*store.columns(f"small_{v.lower()}"), *identity] for v in "AB"}
    return Task("pooled", horizon, panel, full, small)


def _pooled(
    settings: Settings, features_dir: Path, cfg: ExperimentConfig, kind: Kind
) -> list[Task]:
    store = load_featureset(features_dir, settings.split)
    currencies = settings.features.scopes["pooled"].currencies
    return [pooled_task(store, currencies, horizon, kind) for horizon in cfg.horizons]


def _daily(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H1: wielkość zmiany kursu w zakresie potwierdzającym."""
    return _pooled(settings, features_dir, cfg, "return")


def _direction(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H1: kierunek zmiany kursu w zakresie potwierdzającym."""
    return _pooled(settings, features_dir, cfg, "classification")


def _read(features_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(features_dir / "hypotheses" / f"{name}.parquet")


def _monthly_tasks(
    features_dir: Path, cfg: ExperimentConfig, columns: Columns, required: Sequence[str]
) -> list[Task]:
    table = _read(features_dir, "monthly").rename(columns={"month": "date", "account": "group"})
    table["cluster"] = table["currency"]
    tasks = []
    for horizon in cfg.horizons:
        panel = table[table["horizon"] == horizon].dropna(subset=["target", *required])
        panel = panel.reset_index(drop=True)
        tasks.append(Task("official_rate", horizon, panel, columns, columns, monthly=True))
    return tasks


def _barometer(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H2, wynik główny: zmiana kursu z ostatnich 3 miesięcy (A) i premia krypto (B)."""
    columns = {"A": ["momentum_3"], "B": ["momentum_3", "premium"]}
    return _monthly_tasks(features_dir, cfg, columns, columns["B"])


def _monthly(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H2: pełne zestawy cech tabeli `monthly`."""
    columns = {v: TABLES["monthly"].columns(v) for v in ("A", "B")}
    return _monthly_tasks(features_dir, cfg, columns, ["premium", "momentum_12"])


def _by_day(name: str, panel: pd.DataFrame, currency: str, columns: Columns, horizon: int) -> Task:
    """Zadanie z jednym szeregiem dziennym: grupa jedna, klastrem jest miesiąc."""
    panel = panel.dropna(subset=["target"]).reset_index(drop=True)
    panel = panel.assign(currency=currency, group="all", cluster=panel["date"].dt.strftime("%Y-%m"))
    return Task(name, horizon, panel, columns, columns)


def _overnight(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H3: dzienna zmiana MEP i CCL prognozowana rano. Odchylenie kursu od siebie jest puste."""
    table = _read(features_dir, "overnight")
    spec, tasks = TABLES["overnight"], []
    for rate in ("mep", "ccl"):
        panel = table[table["rate"] == rate].dropna(subset=["night", "gap", "lag"])
        columns = {v: [c for c in spec.columns(v) if panel[c].notna().any()] for v in ("A", "B")}
        currency = settings.hypotheses.overnight.currency
        tasks.append(_by_day(rate, panel, currency, columns, cfg.horizons[0]))
    return tasks


def _official(settings: Settings, features_dir: Path, cfg: ExperimentConfig) -> list[Task]:
    """H4: kurs banku centralnego Boliwii na następny dzień, AR(1) z luką P2P i bez niej."""
    columns = {v: TABLES["official"].columns(v) for v in ("A", "B")}
    panel = _read(features_dir, "official").dropna(subset=["lag", "gap"])
    currency = settings.hypotheses.official.currency
    return [_by_day("central_bank", panel, currency, columns, cfg.horizons[0])]


Builder = Callable[[Settings, Path, ExperimentConfig], list[Task]]
EXPERIMENTS: dict[str, Builder] = {
    "daily": _daily,
    "direction": _direction,
    "barometer": _barometer,
    "monthly": _monthly,
    "overnight": _overnight,
    "official": _official,
}


# --- prognozy -------------------------------------------------------------------------------------


def forecast_blocks(task: Task, start: date, months: int) -> list[tuple[int, int]]:
    """Kolejne bloki testowe [początek, koniec) od `start` do ostatniej prognozy w panelu."""
    last = int(task.panel["origin"].max())
    edges = [task.origin(start)]
    while edges[-1] <= last:
        shifted = pd.Timestamp(start) + pd.DateOffset(months=months * len(edges))
        edges.append(task.origin(shifted.date()))
    return list(zip(edges[:-1], edges[1:], strict=True))


def _forecast(
    tasks: Sequence[Task], cfg: ExperimentConfig, evaluation: EvaluationConfig
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Prognozy A i B wszystkich modeli: po jednej kolumnie `<model>_<wersja>` na panel."""
    frames = []
    for task in tasks:
        frame = task.panel[["origin", "date", "currency", "group", "cluster", "target"]].copy()
        for version, columns in task.ols_columns.items():
            frame[f"OLS_{version}"] = recursive_forecast(
                task.panel,
                "target",
                columns,
                linear,
                start=task.origin(cfg.test_start),
                min_train=cfg.min_train,
                refit_every=cfg.ols_refit_every,
            )
        frames.append(frame)
    if cfg.tuning is None:
        return frames, pd.DataFrame()

    plan = cfg.tuning
    setups = {
        (number, model, version): {
            "panel": task.panel,
            "columns": task.columns[version],
            "make_model": space,
            "blocks": forecast_blocks(task, cfg.test_start, plan.block_months),
            "validation_start": task.origin(plan.validation_start),
            "validation_window": plan.validation_window,
            "trials": plan.trials,
            "tune_every": plan.tune_every,
            "refit_every": plan.refit_every,
            "min_train": cfg.min_train,
            "fixed": None if evaluation.optuna else evaluation.fixed_params[model],
        }
        for number, task in enumerate(tasks)
        for model, space in SPACES.items()
        for version in task.columns
    }
    history = []
    for (number, model, version), (forecast, chosen) in tuned_forecasts(
        setups, workers=evaluation.workers
    ).items():
        frames[number][f"{model}_{version}"] = forecast
        task = tasks[number]
        history.append(
            chosen.assign(task=task.name, horizon=task.horizon, model=model, version=version)
        )
    return frames, pd.concat(history, ignore_index=True)


# --- miary ----------------------------------------------------------------------------------------


def _measures(group: pd.DataFrame, model: str, horizon: int, nested: str) -> dict[str, float]:
    """R² względem błądzenia losowego i testy B względem A oraz względem błądzenia losowego."""
    used = group.assign(rw=0.0, first=group[f"{model}_A"], second=group[f"{model}_B"])
    y, origin = used["target"], used["origin"]
    full = score(used, "target", "rw", "second", horizon=horizon, cluster="cluster")
    narrow = used["first"] if nested == "model_a" else used["rw"]
    return {
        "n": len(used),
        "r2_a": r2_oos(y, used["rw"], used["first"]),
        "r2_b": full["r2_oos"],
        "r2_b_low": full["ci_low"],
        "r2_b_high": full["ci_high"],
        "r2_b_vs_a": r2_oos(y, used["first"], used["second"]),
        "p_dm_b_vs_rw": full["p"],
        "p_dm_b_vs_a": diebold_mariano(y, used["first"], used["second"], origin, horizon)[1],
        "p_cw": clark_west(y, narrow, used["second"], origin, horizon - 1)[1],
    }


def measure(
    name: str,
    tasks: Sequence[Task],
    frames: Sequence[pd.DataFrame],
    nested: str,
    since: date | None = None,
    seen: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tabela wyników eksperymentu; korekta Holma obejmuje wszystkie jego testy Clarka-Westa.

    `since` zostawia prognozy wydane od tego dnia, a `seen` pomija te, które są już w podanej tabeli
    prognoz (ich wynik był znany). Porównujemy modele na wspólnych wierszach.
    """
    rows = []
    for task, frame in zip(tasks, frames, strict=True):
        models = [str(c).removesuffix("_B") for c in frame if str(c).endswith("_B")]
        test = frame.dropna(subset=[f"{m}_{v}" for m in models for v in "AB"])
        if since is not None:
            test = test[test["date"] >= pd.Timestamp(since)]
        if seen is not None:
            chosen = (
                seen[["experiment", "task", "horizon"]] == [name, task.name, task.horizon]
            ).all(axis=1)
            known = pd.MultiIndex.from_frame(seen.loc[chosen, ["currency", "origin"]])
            test = test[~pd.MultiIndex.from_frame(test[["currency", "origin"]]).isin(known)]
        for group, part in test.groupby("group"):
            for model in models:
                label = dict(zip(KEYS, (name, task.name, task.horizon, group, model), strict=True))
                rows.append(label | _measures(part, model, task.horizon, nested))
    table = pd.DataFrame(rows)
    return table.assign(p_cw_holm=holm(table["p_cw"])) if rows else table


def _long(task: Task, frame: pd.DataFrame) -> pd.DataFrame:
    """Prognozy w długiej postaci: wiersz na chwilę, walutę, model i wersję.

    Grupa może być pusta (brak indeksu otwartości): miary jej nie obejmują, ale prognoza zostaje.
    """
    keys = ["origin", "date", "currency", "group", "target"]
    models = [c for c in frame if str(c).endswith(("_A", "_B"))]
    out = frame.melt(id_vars=keys, value_vars=models, value_name="forecast")
    out = out.dropna(subset=["target", "forecast"])
    parts = out.pop("variable").str.rsplit("_", n=1, expand=True)
    return out.assign(task=task.name, horizon=task.horizon, model=parts[0], version=parts[1])


def evaluate(
    settings: Settings,
    features_dir: Path,
    *,
    only: Sequence[str] | None = None,
    since: date | None = None,
    seen: pd.DataFrame | None = None,
    on_result: Callable[[str, pd.DataFrame], None] = lambda name, table: None,
) -> Evaluation:
    """Liczy wskazane eksperymenty (domyślnie wszystkie z params.yaml) i zwraca komplet wyników."""
    config = settings.evaluation
    names = list(only) if only else list(config.experiments)
    unknown = sorted(set(names) - {str(name) for name in config.experiments})
    if unknown:
        raise FeatureError(f"nieznane eksperymenty {unknown}; dostępne: {[*config.experiments]}")
    forecasts, metrics, parameters, recent = [], [], [], []
    for name in names:
        experiment = config.experiments[name]  # type: ignore[index]
        tasks = EXPERIMENTS[name](settings, features_dir, experiment)
        frames, chosen = _forecast(tasks, experiment, config)
        table = measure(name, tasks, frames, experiment.nested_against)
        late = table
        if since is not None or seen is not None:
            late = measure(name, tasks, frames, experiment.nested_against, since, seen)
            recent.append(late)
        long = pd.concat([_long(t, f) for t, f in zip(tasks, frames, strict=True)])
        forecasts.append(long.assign(experiment=name))
        metrics.append(table)
        parameters.append(chosen.assign(experiment=name))
        on_result(name, late)
    return Evaluation(
        pd.concat(forecasts, ignore_index=True),
        pd.concat(metrics, ignore_index=True),
        pd.concat(parameters, ignore_index=True),
        config.optuna,
        since,
        pd.concat(recent, ignore_index=True) if recent else None,
    )


# --- zapis ----------------------------------------------------------------------------------------


def _number(value: Any) -> Any:
    if isinstance(value, float | np.floating):
        return None if math.isnan(value) else round(float(value), 4)
    return int(value) if isinstance(value, np.integer) else value


def nested_metrics(metrics: pd.DataFrame) -> dict[str, Any]:
    """Miary jako drzewo eksperyment -> zadanie -> model, czytelne dla `dvc metrics diff`."""
    tree: dict[str, Any] = {}
    for row in metrics.to_dict("records"):
        node = tree
        for key in (row["experiment"], f"{row['task']}_h{row['horizon']}", row["group"]):
            node = node.setdefault(str(key), {})
        node[str(row["model"])] = {str(k): _number(v) for k, v in row.items() if k not in KEYS}
    return tree


def save(result: Evaluation, output_dir: Path, reports_dir: Path) -> list[Path]:
    """Zapisuje prognozy, miary i parametry. Pliki tekstowe mają LF, jak inne wyjścia DVC."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    files = [output_dir / name for name in ("forecasts.parquet", "metrics.csv", "parameters.csv")]
    result.forecasts.to_parquet(files[0], index=False)
    result.shown.to_csv(files[1], index=False, lineterminator="\n")
    result.parameters.to_csv(files[2], index=False, lineterminator="\n")
    report = {
        "optuna": result.optuna,
        "since": str(result.since) if result.since else None,
        "metrics": nested_metrics(result.shown),
    }
    files.append(reports_dir / "metrics.json")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    files[-1].write_text(text, encoding="utf-8", newline="\n")
    return files
