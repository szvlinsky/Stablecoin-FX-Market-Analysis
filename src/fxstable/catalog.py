"""Katalog: spis zawartości raw liczony zapytaniami SQL (DuckDB) bezpośrednio z plików Parquet.

Zawsze liczony z raw (nigdy ręcznie). Dla każdego rekordu bierzemy najnowszą wersję
(największe fetched_at_utc), więc korekty nie dublują danych.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from fxstable.ingestion.datasets import ALL_DATASETS, CCXT_MARKETS, CCXT_OHLCV, Dataset

Table = tuple[list[str], list[tuple[Any, ...]]]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")  # rzutowanie czasu na datę ma być w UTC
    return con


def _glob(raw_dir: Path, dataset: Dataset) -> str:
    return (raw_dir / dataset.name).as_posix() + "/**/*.parquet"


def has_data(raw_dir: Path, dataset: Dataset) -> bool:
    return any((raw_dir / dataset.name).glob("**/*.parquet"))


def latest_sql(raw_dir: Path, dataset: Dataset, asof: datetime | None = None) -> str:
    """Najnowsza wersja każdego rekordu. Partycje w nazwach katalogów są pomijane
    (hive_partitioning=false): wartości kolumn partycji są też w samych plikach.

    asof (opcjonalnie) odcina wersje pobrane później: stan raw widziany w tamtej chwili.
    """
    key = ", ".join(dataset.key)
    options = "union_by_name=true, hive_partitioning=false"
    where = ""
    if asof is not None:
        where = f"WHERE fetched_at_utc <= TIMESTAMPTZ '{asof.astimezone(UTC).isoformat()}' "
    return (
        f"SELECT * FROM read_parquet('{_glob(raw_dir, dataset)}', {options}) {where}"
        f"QUALIFY row_number() OVER (PARTITION BY {key} ORDER BY fetched_at_utc DESC) = 1"
    )


def _run(con: duckdb.DuckDBPyConnection, sql: str) -> Table:
    cursor = con.execute(sql)
    columns = [d[0] for d in cursor.description]
    return columns, cursor.fetchall()


def ccxt_catalog(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> Table:
    """Wiersz na (giełda, para): zakres, luki, płynność, flaga active (z migawki rynków)."""
    active_sql = (
        "SELECT NULL::VARCHAR AS venue, NULL::VARCHAR AS symbol, NULL::BOOLEAN AS active "
        "WHERE false"
    )
    if has_data(raw_dir, CCXT_MARKETS):
        active_sql = f"SELECT venue, symbol, active FROM ({latest_sql(raw_dir, CCXT_MARKETS)})"
    sql = f"""
    WITH candles AS ({latest_sql(raw_dir, CCXT_OHLCV)}),
    ordered AS (
      SELECT venue, symbol, CAST(open_time_utc AS DATE) AS d, volume,
             lag(CAST(open_time_utc AS DATE)) OVER w AS prev_d,
             row_number() OVER (PARTITION BY venue, symbol ORDER BY open_time_utc DESC) AS rn
      FROM candles WHERE timeframe = '1d'
      WINDOW w AS (PARTITION BY venue, symbol ORDER BY open_time_utc)
    ),
    stats AS (
      SELECT venue, symbol, min(d) AS first_day, max(d) AS last_day, count(*) AS n_obs,
             1 - count(*)::DOUBLE / (date_diff('day', min(d), max(d)) + 1) AS missing_share,
             coalesce(max(date_diff('day', prev_d, d) - 1), 0) AS longest_gap_days,
             median(volume) FILTER (WHERE rn <= 90) AS vol90
      FROM ordered GROUP BY venue, symbol
    )
    SELECT s.venue, s.symbol, a.active, s.first_day, s.last_day, s.n_obs,
           round(s.missing_share, 3) AS missing_share, s.longest_gap_days,
           round(s.vol90) AS vol90
    FROM stats s LEFT JOIN ({active_sql}) a USING (venue, symbol)
    ORDER BY s.symbol, s.venue
    """
    return _run(con, sql)


def series_catalog(con: duckdb.DuckDBPyConnection, raw_dir: Path, dataset: Dataset) -> Table:
    """Jeden wiersz na serię zbioru: zakres, liczba obserwacji i najdłuższa przerwa (dni)."""
    group = ", ".join(c for c in dataset.key if c != dataset.time_col)
    sql = f"""
    WITH latest AS ({latest_sql(raw_dir, dataset)}),
    ordered AS (
      SELECT {group}, CAST({dataset.time_col} AS DATE) AS d,
             lag(CAST({dataset.time_col} AS DATE)) OVER (
               PARTITION BY {group} ORDER BY {dataset.time_col}
             ) AS prev_d
      FROM latest
    )
    SELECT {group}, min(d) AS first_day, max(d) AS last_day, count(*) AS n_obs,
           coalesce(max(date_diff('day', prev_d, d) - 1), 0) AS longest_gap_days
    FROM ordered GROUP BY {group} ORDER BY {group}
    """
    return _run(con, sql)


def build_catalog(raw_dir: Path, names: list[str] | None = None) -> dict[str, Table]:
    """Katalogi zbiorów z danymi (pomija puste); names zawęża do wybranych zbiorów."""
    con = connect()
    tables: dict[str, Table] = {}
    for dataset in ALL_DATASETS:
        if dataset is CCXT_MARKETS or (names and dataset.name not in names):
            continue
        if not has_data(raw_dir, dataset):
            continue
        if dataset is CCXT_OHLCV:
            tables[dataset.name] = ccxt_catalog(con, raw_dir)
        else:
            tables[dataset.name] = series_catalog(con, raw_dir, dataset)
    return tables
