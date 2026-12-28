from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import pytest

from fxstable.config import Settings
from fxstable.ingestion.errors import MissingCredentialsError
from fxstable.ingestion.sources.ccxt_ohlcv import (
    DAY_MS,
    HOUR_MS,
    OhlcvExchange,
    candles_to_rows,
    coverage_notes,
    fetch_daily_history,
    make_exchange,
    pairs_for_venue,
    plan,
)

NOW = datetime(2026, 1, 12, 15, 0, tzinfo=UTC)


def ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def candle(day: date, volume: float = 1.0) -> list[float]:
    return [float(ms(day)), 1.0, 2.0, 0.5, 1.5, volume]


JAN = [candle(date(2026, 1, d)) for d in range(1, 13)]


def market(
    base: str, quote: str, *, spot: bool = True, active: bool | None = True
) -> dict[str, Any]:
    return {
        "symbol": f"{base}/{quote}",
        "base": base,
        "quote": quote,
        "spot": spot,
        "active": active,
        "maker": 0.001,
        "taker": None,
    }


def serve(
    rows: list[list[float]], page_size: int, window_days: int | None = None
) -> Callable[[int], list[list[float]]]:
    """Giełda zwracająca świece od since; z window_days tylko okno od since (jak KuCoin)."""

    def fetch_page(since_ms: int) -> list[list[float]]:
        found = [r for r in rows if r[0] >= since_ms]
        if window_days is not None:
            found = [r for r in found if r[0] < since_ms + window_days * DAY_MS]
        return found[:page_size]

    return fetch_page


def test_history_paginates_and_end_is_exclusive() -> None:
    rows = fetch_daily_history(serve(JAN, 3), ms(date(2026, 1, 1)), ms(date(2026, 1, 6)))
    assert [r[0] for r in rows] == [r[0] for r in JAN[:5]]


def test_history_skips_empty_pages_before_listing() -> None:
    listing = [candle(date(2026, 1, d)) for d in range(1, 13)]
    fetch = serve(listing, 100, window_days=40)
    rows = fetch_daily_history(fetch, ms(date(2025, 6, 1)), ms(date(2026, 1, 13)))
    assert len(rows) == 12


def test_history_empty_exchange_terminates() -> None:
    assert fetch_daily_history(serve([], 3), ms(date(2025, 1, 1)), ms(date(2026, 1, 1))) == []


def test_history_survives_exchange_that_ignores_since() -> None:
    def always_latest(_since_ms: int) -> list[list[float]]:
        return JAN[-3:]

    rows = fetch_daily_history(always_latest, ms(date(2026, 1, 1)), ms(date(2026, 3, 1)))
    assert [r[0] for r in rows] == [r[0] for r in JAN[-3:]]


def test_coverage_notes_report_gaps_and_a_series_that_ends_early() -> None:
    end = ms(date(2026, 1, 13))
    assert coverage_notes(JAN, end, DAY_MS) == {}
    assert coverage_notes([*JAN[:3], *JAN[5:]], end, DAY_MS) == {"missing": 2}
    assert coverage_notes(JAN[:8], end, DAY_MS) == {"behind_end": 4}
    assert coverage_notes([], end, DAY_MS) == {}


def test_pairs_select_stable_fiat_spot_markets_including_inactive_and_extras() -> None:
    markets = {
        m["symbol"]: m
        for m in [
            market("USDT", "TRY"),
            market("USDC", "TRY", active=False),
            market("USDT", "PLN"),
            market("BTC", "TRY"),
            market("USDT", "BRL", spot=False),
            market("BTC", "USDT"),
        ]
    }
    pairs, missing = pairs_for_venue(
        markets, ["USDT", "USDC"], ["TRY", "BRL"], ["BTC/USDT", "ETH/USDT"]
    )
    assert [p.symbol for p in pairs] == ["USDC/TRY", "USDT/TRY", "BTC/USDT"]
    assert {p.symbol: p.active for p in pairs}["USDC/TRY"] is False
    assert missing == ["ETH/USDT"]
    assert next(p for p in pairs if p.symbol == "USDT/TRY").taker is None


def test_candles_to_rows_sets_available_at_and_skips_candles_without_close() -> None:
    pairs, _ = pairs_for_venue({"USDT/TRY": market("USDT", "TRY")}, ["USDT"], ["TRY"])
    broken: list[Any] = [float(ms(date(2026, 1, 3))), 1.0, 1.0, 1.0, None, 1.0]
    candles: list[list[Any]] = [JAN[0], broken]
    rows = candles_to_rows("alpha", pairs[0], candles)
    assert len(rows) == 1
    assert rows[0]["open_time_utc"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert rows[0]["available_at_utc"] == datetime(2026, 1, 2, tzinfo=UTC)
    assert rows[0]["timeframe"] == "1d"


class FakeExchange:
    def __init__(
        self, markets: list[dict[str, Any]], series: Mapping[str, list[list[float]]]
    ) -> None:
        self.markets = {m["symbol"]: m for m in markets}
        self.has = {"fetchOHLCV": True}
        self._series = series
        self.limits: list[int | None] = []

    def load_markets(self) -> dict[str, dict[str, Any]]:
        return self.markets

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None,
        limit: int | None,
        params: Mapping[str, Any],
    ) -> list[list[float]]:
        self.limits.append(limit)
        rows = [r for r in self._series.get(symbol, []) if since is None or r[0] >= since]
        if "until" in params:  # jak Indodax: ostatnie świece przed końcem okna
            return [r for r in rows if r[0] <= params["until"] * 1000][-3:]
        return rows[: limit or 100]


def alpha() -> FakeExchange:
    return FakeExchange(
        [market("USDT", "TRY"), market("USDC", "TRY", active=False), market("BTC", "USDT")],
        {"USDT/TRY": JAN, "USDC/TRY": JAN[:3], "BTC/USDT": JAN},
    )


def factory_for(
    exchanges: Mapping[str, OhlcvExchange],
) -> Callable[[str, Mapping[str, str]], OhlcvExchange]:
    def factory(name: str, credentials_env: Mapping[str, str]) -> OhlcvExchange:
        return exchanges[name]

    return factory


def test_plan_builds_markets_snapshot_and_candle_jobs_per_venue(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(ccxt={"extra_pairs": {"alpha": ["BTC/USDT"]}})
    exchange = alpha()
    result = plan(
        settings,
        now=NOW,
        exchange_factory=factory_for({"alpha": exchange, "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    labels = sorted(job.label for job in result.jobs if job.group == "alpha")
    assert labels == [
        "alpha BTC/USDT",
        "alpha USDC/TRY",
        "alpha USDT/TRY",
        "alpha markets",
    ]
    assert result.errors == {}


def test_job_returns_only_closed_candles_and_uses_page_limit(
    make_settings: Callable[..., Settings],
) -> None:
    exchange = alpha()
    result = plan(
        make_settings(),
        now=NOW,
        exchange_factory=factory_for({"alpha": exchange, "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    job = next(j for j in result.jobs if j.label == "alpha USDT/TRY")
    output = job.fetch(None)
    assert len(output.rows) == 11  # świece 1..11 stycznia; dzisiejsza (12.01) jest niedomknięta
    assert max(r["open_time_utc"] for r in output.rows) == datetime(2026, 1, 11, tzinfo=UTC)
    assert set(exchange.limits) == {4}
    assert job.partition == {"timeframe": "1d", "venue": "alpha", "symbol": "USDT/TRY"}


def test_page_window_reads_the_whole_history_of_a_venue_that_returns_the_last_candles(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(ccxt={"venues": {"alpha": {"page_window": 2}}})
    result = plan(
        settings,
        now=NOW,
        exchange_factory=factory_for({"alpha": alpha(), "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    output = next(j for j in result.jobs if j.label == "alpha USDT/TRY").fetch(None)
    assert [r["open_time_utc"].day for r in output.rows] == list(range(1, 12))


def test_incremental_job_starts_from_since(make_settings: Callable[..., Settings]) -> None:
    result = plan(
        make_settings(),
        now=NOW,
        exchange_factory=factory_for({"alpha": alpha(), "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    job = next(j for j in result.jobs if j.label == "alpha USDT/TRY")
    since = datetime(2026, 1, 8, tzinfo=UTC)
    rows = job.fetch(since).rows
    assert min(r["open_time_utc"] for r in rows) == since


def test_markets_job_carries_active_flag_and_fees(make_settings: Callable[..., Settings]) -> None:
    result = plan(
        make_settings(),
        now=NOW,
        exchange_factory=factory_for({"alpha": alpha(), "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    job = next(j for j in result.jobs if j.label == "alpha markets")
    by_symbol = {r["symbol"]: r for r in job.fetch(None).rows}
    assert by_symbol["USDC/TRY"]["active"] is False
    assert by_symbol["USDT/TRY"]["maker"] == 0.001


def test_plan_isolates_venue_failures_and_missing_extra_pairs(
    make_settings: Callable[..., Settings],
) -> None:
    def factory(name: str, credentials_env: Mapping[str, str]) -> OhlcvExchange:
        if name == "beta":
            raise MissingCredentialsError("beta: brak zmiennych ['BETA_KEY']")
        return alpha()

    settings = make_settings(ccxt={"extra_pairs": {"alpha": ["ETH/USDT"]}})
    result = plan(settings, now=NOW, exchange_factory=factory, sleep=lambda _: None)
    assert {j.group for j in result.jobs} == {"alpha"}
    assert result.errors["ccxt:beta"].startswith("[auth]")
    assert result.errors["ccxt:alpha ETH/USDT"] == "para nie jest notowana na giełdzie"


def test_plan_respects_explicit_venue_list_over_enabled_flag(
    make_settings: Callable[..., Settings],
) -> None:
    result = plan(
        make_settings(),
        now=NOW,
        exchange_factory=factory_for({"gamma": alpha()}),
        sleep=lambda _: None,
        venues=["gamma"],
    )
    assert {j.group for j in result.jobs} == {"gamma"}


def test_make_exchange_requires_credentials_from_environment() -> None:
    with pytest.raises(MissingCredentialsError, match="NOPE_FXSTABLE_TEST"):
        make_exchange("luno", {"apiKey": "NOPE_FXSTABLE_TEST_KEY"})


def test_make_exchange_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="Nieznane id"):
        make_exchange("no-such-exchange", {})


def test_hourly_venue_gets_an_extra_job_with_hourly_availability(
    make_settings: Callable[..., Settings],
) -> None:
    start = ms(date(2026, 1, 10))
    hours = [[float(start + i * HOUR_MS), 1.0, 2.0, 0.5, 1.5, 1.0] for i in range(60)]
    exchange = FakeExchange([market("USDT", "TRY")], {"USDT/TRY": hours})
    settings = make_settings(ccxt={"venues": {"alpha": {"hourly": True}}})
    result = plan(
        settings,
        now=NOW,
        exchange_factory=factory_for({"alpha": exchange, "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    job = next(j for j in result.jobs if j.label == "alpha USDT/TRY 1h")
    assert job.partition["timeframe"] == "1h"
    rows = job.fetch(None).rows
    assert len(rows) == 48  # 10. i 11.01 w całości, bez trwającej doby 12.01
    assert rows[0]["timeframe"] == "1h"
    assert rows[0]["available_at_utc"] == datetime(2026, 1, 10, 1, tzinfo=UTC)


def test_hourly_pairs_add_hours_only_for_the_listed_pairs(
    make_settings: Callable[..., Settings],
) -> None:
    exchange = alpha()
    venues = {"alpha": {"hourly_pairs": ["USDT/TRY", "USDT/XXX"]}}
    result = plan(
        make_settings(ccxt={"venues": venues}),
        now=NOW,
        exchange_factory=factory_for({"alpha": exchange, "beta": FakeExchange([], {})}),
        sleep=lambda _: None,
    )
    assert [j.label for j in result.jobs if j.label.endswith(" 1h")] == ["alpha USDT/TRY 1h"]
    assert result.errors == {"ccxt:alpha USDT/XXX": "para nie jest notowana na giełdzie"}
