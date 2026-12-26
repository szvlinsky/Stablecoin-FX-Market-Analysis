from pathlib import Path

import pandas as pd
import pytest

from fxstable.contracts import ContractError, Table, check_order, check_unique, check_utc

START = pd.date_range("2026-01-05", periods=3, tz="UTC")
QUOTES = Table(
    "quotes",
    key=("pair", "from_utc"),
    columns={"pair": "str", "from_utc": "any", "known_utc": "any"},
    moments=("from_utc", "known_utc"),
)


@pytest.fixture
def quotes() -> pd.DataFrame:
    return pd.DataFrame({"pair": "USDTRY", "from_utc": START, "known_utc": START})


def test_unique_check_counts_duplicated_keys() -> None:
    frame = pd.DataFrame({"s": ["a", "a", "a"], "t": [1, 3, 2]})
    assert check_unique(frame, ["s", "t"], "x") == []
    duplicated = pd.concat([frame, frame.iloc[:1]])
    assert "1 zduplikowanych" in check_unique(duplicated, ["s", "t"], "x")[0]


def test_utc_check_flags_naive_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "naive": pd.to_datetime(["2026-01-01"]),
            "ok": pd.to_datetime(["2026-01-01"], utc=True),
        }
    )
    assert "naive" in check_utc(frame, ["naive", "ok"], "x")[0]


def test_order_check_counts_values_known_before_they_were_quoted() -> None:
    start = pd.date_range("2026-01-05", periods=3, tz="UTC")
    end = start + pd.Timedelta(hours=1)
    frame = pd.DataFrame({"from": start, "to": end, "known": end})
    assert check_order(frame, ["from", "to", "known"], "x") == []
    frame.loc[1, "known"] = start[0]
    assert "1 wierszy" in check_order(frame, ["from", "to", "known"], "x")[0]


def test_valid_table_is_written_and_reads_back(tmp_path: Path, quotes: pd.DataFrame) -> None:
    path = tmp_path / "silver" / "quotes.parquet"
    QUOTES.write(quotes, path)
    assert len(pd.read_parquet(path)) == 3


def test_broken_table_never_reaches_the_disk(tmp_path: Path, quotes: pd.DataFrame) -> None:
    path = tmp_path / "quotes.parquet"
    late = quotes.assign(known_utc=START - pd.Timedelta(hours=1))
    with pytest.raises(ContractError, match=r"1 zduplikowanych.*odwróconą kolejnością"):
        QUOTES.write(pd.concat([late, late.iloc[:1]]), path)
    with pytest.raises(ContractError, match="kolumny niezgodne"):
        QUOTES.write(quotes[["from_utc", "pair", "known_utc"]], path)
    assert not path.exists()


def test_table_without_columns_checks_only_the_key() -> None:
    panel = Table("panel", key=("day",))
    assert panel.violations(pd.DataFrame({"day": [1, 2], "x": [0, 0]})) == []
    assert panel.violations(pd.DataFrame({"day": [1, 1]})) != []
