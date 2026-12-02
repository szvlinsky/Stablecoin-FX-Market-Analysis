import csv
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from fxstable.config import Settings
from fxstable.ingestion.ccxt_source import OhlcvExchange, to_ms
from fxstable.ingestion.discovery import (
    discover_all,
    discover_venue,
    summarize_by_currency,
    write_catalog,
)

SETTINGS = Settings.model_validate(
    {
        "period": {
            "warmup_start_date": "2026-01-01",
            "start_date": "2026-01-01",
            "end_date": "2026-01-10",
        },
        "venues": {"alpha": {"page_limit": 4}, "beta": {}, "gamma": {"enabled": False}},
        "discovery": {"stable_bases": ["USDT", "USDC"], "fiat_quotes": ["TRY", "BRL"]},
    }
)
END = date(2026, 1, 10)


def candles(n: int, volume: float = 1.0) -> list[list[float]]:
    return [[float(to_ms(date(2026, 1, d))), 1.0, 1.0, 1.0, 1.0, volume] for d in range(1, n + 1)]


def market(base: str, quote: str, *, active: bool = True) -> dict[str, Any]:
    return {
        "symbol": f"{base}/{quote}",
        "base": base,
        "quote": quote,
        "spot": True,
        "active": active,
    }


class FakeExchange:
    """Atrapa giełdy: stronicuje z góry zadane świece i zapisuje użyte limity."""

    def __init__(
        self,
        markets: list[dict[str, Any]],
        series: dict[str, list[list[float]]],
        *,
        ohlcv: bool = True,
        broken: frozenset[str] = frozenset(),
    ) -> None:
        self.markets = {m["symbol"]: m for m in markets}
        self.has = {"fetchOHLCV": ohlcv}
        self._series = series
        self._broken = broken
        self.limits: list[int | None] = []

    def load_markets(self) -> dict[str, dict[str, Any]]:
        return self.markets

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: int | None, limit: int | None
    ) -> list[list[float]]:
        self.limits.append(limit)
        if symbol in self._broken:
            raise RuntimeError("boom")
        rows = [r for r in self._series.get(symbol, []) if since is None or r[0] >= since]
        return rows[: limit or 100]


def alpha(broken: frozenset[str] = frozenset()) -> FakeExchange:
    return FakeExchange(
        [
            market("USDT", "TRY"),
            market("USDC", "TRY", active=False),
            market("USDT", "BRL"),
            market("BTC", "TRY"),
            market("USDT", "XYZ"),
        ],
        {
            "USDT/TRY": candles(10),
            "USDC/TRY": candles(3),
            "USDT/BRL": candles(10, volume=50.0),
            "BTC/TRY": candles(10),
        },
        broken=broken,
    )


def beta() -> FakeExchange:
    return FakeExchange([market("USDT", "TRY")], {"USDT/TRY": candles(5)})


def test_discover_venue_collects_coverage_for_stable_fiat_pairs() -> None:
    result = discover_venue(
        "alpha", alpha(), settings=SETTINGS, end_date=END, page_limit=4, sleep=lambda _: None
    )
    assert [e.market.symbol for e in result.entries] == ["USDT/BRL", "USDC/TRY", "USDT/TRY"]
    by_symbol = {e.market.symbol: e for e in result.entries}
    cov = by_symbol["USDT/TRY"].coverage
    assert cov is not None
    assert cov.n_obs == 10
    assert by_symbol["USDC/TRY"].market.active is False
    assert result.unrecognized_quotes == ["XYZ"]


def test_discover_venue_records_pair_error_and_continues() -> None:
    exchange = alpha(broken=frozenset({"USDT/TRY"}))
    result = discover_venue(
        "alpha", exchange, settings=SETTINGS, end_date=END, page_limit=4, sleep=lambda _: None
    )
    by_symbol = {e.market.symbol: e for e in result.entries}
    assert by_symbol["USDT/TRY"].coverage is None
    assert by_symbol["USDT/TRY"].error == "RuntimeError: boom"
    assert by_symbol["USDT/BRL"].coverage is not None


def test_discover_venue_requires_ohlcv_support() -> None:
    exchange = FakeExchange([market("USDT", "TRY")], {}, ohlcv=False)
    with pytest.raises(ValueError, match="OHLCV"):
        discover_venue(
            "alpha",
            exchange,
            settings=SETTINGS,
            end_date=END,
            page_limit=None,
            sleep=lambda _: None,
        )


def test_discover_all_uses_enabled_venues_and_their_page_limit() -> None:
    exchanges = {"alpha": alpha(), "beta": beta()}
    created: list[str] = []

    def factory(name: str) -> OhlcvExchange:
        created.append(name)
        return exchanges[name]

    result = discover_all(SETTINGS, end_date=END, exchange_factory=factory, sleep=lambda _: None)
    assert created == ["alpha", "beta"]
    assert set(result.venues) == {"alpha", "beta"}
    assert set(exchanges["alpha"].limits) == {4}
    assert set(exchanges["beta"].limits) == {None}


def test_discover_all_isolates_venue_failures() -> None:
    def factory(name: str) -> OhlcvExchange:
        if name == "beta":
            raise ConnectionError("blocked")
        return alpha()

    result = discover_all(SETTINGS, end_date=END, exchange_factory=factory, sleep=lambda _: None)
    assert set(result.venues) == {"alpha"}
    assert result.errors == {"beta": "ConnectionError: blocked"}


def test_explicit_venue_list_overrides_enabled_flag() -> None:
    result = discover_all(
        SETTINGS,
        end_date=END,
        exchange_factory=lambda _: beta(),
        venues=["gamma"],
        sleep=lambda _: None,
    )
    assert set(result.venues) == {"gamma"}


def test_unknown_venue_is_rejected() -> None:
    with pytest.raises(ValueError, match="nope"):
        discover_all(SETTINGS, end_date=END, exchange_factory=lambda _: beta(), venues=["nope"])


def test_summarize_by_currency_ranks_by_liquidity() -> None:
    result = discover_all(
        SETTINGS,
        end_date=END,
        exchange_factory=lambda name: alpha() if name == "alpha" else beta(),
        sleep=lambda _: None,
    )
    rows = summarize_by_currency(result.entries)
    assert [r["currency"] for r in rows] == ["BRL", "TRY"]
    try_row = rows[1]
    assert try_row["n_venues"] == 2
    assert try_row["venues"] == "alpha,beta"
    assert try_row["max_n_obs"] == 10
    assert try_row["earliest_first"] == "2026-01-01"
    assert try_row["active_anywhere"] is True


def test_write_catalog_writes_csv_summary_and_manifest(tmp_path: Path) -> None:
    result = discover_all(
        SETTINGS, end_date=END, exchange_factory=lambda _: alpha(), sleep=lambda _: None
    )
    path = tmp_path / "catalog" / "discovery.csv"
    write_catalog(
        result,
        SETTINGS,
        path,
        generated_at=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        end_date=END,
        ccxt_version="0.0.0",
    )

    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6  # 3 pary x 2 giełdy (alpha, beta)
    assert {"venue", "symbol", "active", "n_obs", "error"} <= set(rows[0])

    assert (tmp_path / "catalog" / "discovery_by_currency.csv").exists()
    manifest = json.loads((tmp_path / "catalog" / "discovery.manifest.json").read_text("utf-8"))
    assert manifest["config_fingerprint"] == SETTINGS.fingerprint()
    assert manifest["venues_ok"] == ["alpha", "beta"]
    assert manifest["venues_failed"] == {}
    assert manifest["unrecognized_quotes"]["alpha"] == ["XYZ"]
    assert manifest["end_date_effective"] == "2026-01-10"
