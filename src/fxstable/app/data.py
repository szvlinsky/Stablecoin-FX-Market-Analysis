"""Dane API i aplikacji: zamrożone wyniki pracy i powtórzenia badania na nowszych danych."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from fxstable.config import (
    DEFAULT_EVALUATION_DIR,
    DEFAULT_FEATURES_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPLICATIONS_DIR,
    DEFAULT_THESIS_DIR,
    PROJECT_ROOT,
    load_settings,
)
from fxstable.report.inputs import Inputs

MODEL_CARD = PROJECT_ROOT / "docs" / "model_card.md"
EVENTS = Path(__file__).with_name("events.csv")
MISSING = "Brak danych badania. Uruchom `dvc checkout` albo podłącz folder `data` do kontenera."


def load_inputs() -> Inputs:
    """Te same pliki, z których powstaje raport pracy."""
    return Inputs(
        load_settings(), DEFAULT_PROCESSED_DIR, DEFAULT_FEATURES_DIR, DEFAULT_EVALUATION_DIR
    )


def has_data(data: Inputs) -> bool:
    files = [data.evaluation_dir / name for name in ("forecasts.parquet", "metrics.csv")]
    tables = ("clock", "monthly", "overnight", "official")
    files += [data.features_dir / "hypotheses" / f"{name}.parquet" for name in tables]
    return all(path.exists() for path in files)


def thesis_table(name: str) -> pd.DataFrame:
    """Tabela pracy jako tekst, z polskim zapisem liczb."""
    path = DEFAULT_THESIS_DIR / "tables" / f"{name}.csv"
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str).fillna("")


def overview() -> pd.DataFrame:
    """Tabela wszystkich przypadków pracy z liczbami zamiast tekstu."""
    table = thesis_table("8_6_przeglad")
    for name in table.columns.difference(["Przypadek", "Rynek"]):
        plain = table[name].str.replace("−", "-").str.replace(",", ".")
        table[name] = pd.to_numeric(plain.str.replace(r"\s", "", regex=True), errors="coerce")
    return table


def events(path: Path = EVENTS) -> pd.DataFrame:
    """Wydarzenia znane z góry. `known_since`: najpóźniejsza data ogłoszenia terminu."""
    table = pd.read_csv(path, parse_dates=["time_utc", "known_since"])
    return table.assign(time_utc=table["time_utc"].dt.tz_localize("UTC")).sort_values("time_utc")


def upcoming(table: pd.DataFrame, currency: str, now: pd.Timestamp, each: int = 2) -> pd.DataFrame:
    """Po `each` najbliższych wyborów, publikacji i decyzji Fed, już wtedy ogłoszonych."""
    announced = table["known_since"].dt.tz_localize("UTC") <= now
    chosen = table["currency"].isin([currency, "USD"]) & (table["time_utc"] >= now)
    found = table[announced & chosen]
    kind = found["event"].str.extract(r"^(\w+)", expand=False)
    nearest: pd.DataFrame = found.groupby(kind).head(each)
    return nearest


def election_nights(table: pd.DataFrame, overnight: pd.DataFrame) -> pd.DataFrame:
    """Pierwsza sesja po każdych wyborach: nocny ruch USDT i zmiana kursu."""
    votes = table[table["event"].str.startswith("Wybory")].assign(
        day=lambda frame: frame["time_utc"].dt.tz_localize(None).dt.normalize()
    )
    sessions = overnight.dropna(subset=["night", "target"]).sort_values("date")
    sessions = sessions.assign(date=sessions["date"].astype(votes["day"].dtype))
    joined = pd.merge_asof(
        votes,
        sessions[["date", "night", "target"]],
        left_on="day",
        right_on="date",
        direction="forward",
        tolerance=pd.Timedelta(days=4),
    )
    return joined.dropna(subset=["night"])[["date", "event", "night", "target"]]


def replications(folder: Path = DEFAULT_REPLICATIONS_DIR) -> dict[str, pd.DataFrame]:
    """Porównania zapisane przez `fxstable replicate`: koniec próby -> miary pracy i nowe."""
    found = sorted(folder.glob("*/comparison_metrics.csv"))
    dated = [path for path in found if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.parent.name)]
    return {path.parent.name: pd.read_csv(path) for path in dated}
