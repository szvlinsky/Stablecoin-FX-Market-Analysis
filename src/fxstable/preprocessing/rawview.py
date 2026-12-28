"""Odczyt raw dla silver: najnowsza wersja każdego rekordu, opcjonalnie stan z chwili raw_asof."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from fxstable.catalog import connect, has_data, latest_sql
from fxstable.ingestion.datasets import ALL_DATASETS, Dataset

DATASETS: dict[str, Dataset] = {d.name: d for d in ALL_DATASETS}


def has_dataset(raw_dir: Path, name: str) -> bool:
    return has_data(raw_dir, DATASETS[name])


def read_latest(raw_dir: Path, name: str, asof: datetime | None = None) -> pd.DataFrame:
    """Wczytuje zbiór raw jako DataFrame (czas w UTC, ns; daty jako datetime)."""
    dataset = DATASETS[name]
    if not has_data(raw_dir, dataset):
        return pd.DataFrame()
    frame = connect().execute(latest_sql(raw_dir, dataset, asof)).df()
    for column in dataset.all_columns:
        if column.dtype == "timestamp" and column.name in frame:
            frame[column.name] = pd.to_datetime(frame[column.name], utc=True).astype(
                "datetime64[ns, UTC]"
            )
        elif column.dtype == "date" and column.name in frame:
            frame[column.name] = pd.to_datetime(frame[column.name]).astype("datetime64[ns]")
    return frame
