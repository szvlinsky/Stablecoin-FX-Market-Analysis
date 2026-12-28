"""Tabele testów hipotez: chwile cech i wyników, odporność na przyszłość i zapis."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.features.dataset import FeaturePaths
from fxstable.features.hypotheses.build import build_tables, run_hypotheses
from fxstable.features.hypotheses.clock import clock_panel
from fxstable.features.hypotheses.inputs import usdt_prices
from fxstable.features.hypotheses.monthly import month_code, monthly_panel
from fxstable.features.hypotheses.official import official_panel
from fxstable.features.hypotheses.overnight import local_context, overnight_panel, session_days
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.registry import FeatureError
from fxstable.features.settings import ClockTest, HypothesesConfig, MonthlyTest
from fxstable.features.timing import timing_profile

DAY, HOUR = pd.Timedelta(days=1), pd.Timedelta(hours=1)
CLOCK = ClockTest(currencies=["BRL"], window=21, max_change_pct=5)


@pytest.fixture
def cfg(make_settings: Callable[..., Settings]) -> HypothesesConfig:
    return make_settings().hypotheses


@pytest.fixture
def monthly(cfg: HypothesesConfig) -> MonthlyTest:
    return cfg.monthly


def month(text: str) -> pd.Timestamp:
    return pd.Timestamp(f"{text}-01")


def make_rates(months: int = 40) -> pd.DataFrame:
    """Dwie waluty: HIG z premią ok. 40% i LOW ok. 0,5%."""
    rng = np.random.default_rng(3)
    first = pd.date_range("2020-01-01", periods=months, freq="MS")
    parts = []
    for currency, premium in (("HIG", 40.0), ("LOW", 0.5)):
        rate = 10 * np.exp(np.cumsum(rng.normal(0.01, 0.02, months)))
        parts.append(
            pd.DataFrame(
                {
                    "currency": currency, "country": currency, "month": first,
                    "premium_pct": premium + rng.normal(scale=0.1, size=months),
                    "parallel_rate": rate, "official_rate": rate, "volume_decile": 5.0,
                    "openness": 0.2 if currency == "HIG" else np.nan,
                    "available_at_utc": (first + pd.DateOffset(months=2)).tz_localize("UTC"),
                }
            )
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def usdt(days: int = 60, start: str = "2024-01-01", seed: int = 5) -> pd.Series:
    """Cena godzinowa USDT; indeks = koniec świecy."""
    index = pd.date_range(start, periods=24 * days, freq="h", tz="UTC") + HOUR
    steps = np.random.default_rng(seed).normal(scale=0.002, size=len(index))
    return pd.Series(1000 * np.exp(np.cumsum(steps)), index=index)


# --- monthly ----------------------------------------------------------------------------


def test_monthly_target_starts_after_the_month_of_the_features(monthly: MonthlyTest) -> None:
    rates = make_rates()
    panel = monthly_panel(rates, 3, monthly)
    row = panel[(panel["currency"] == "HIG") & (panel["month"] == month("2021-06"))].iloc[0]
    rate = rates[rates["currency"] == "HIG"].set_index("month")["official_rate"]
    expected = 100 * np.log(float(rate[month("2021-10")]) / float(rate[month("2021-07")]))
    assert np.isclose(row["target"], expected)
    assert (row["origin"], row["resolved"]) == (month_code("2021-06"), month_code("2021-10"))


def test_monthly_features_do_not_change_when_the_future_changes(monthly: MonthlyTest) -> None:
    rates = make_rates()
    changed = rates.copy()
    changed.loc[changed["month"] > month("2022-01"), ["official_rate", "premium_pct"]] *= 3
    first, second = monthly_panel(rates, 3, monthly), monthly_panel(changed, 3, monthly)
    past = first["origin"] <= month_code("2022-01")
    columns = first.columns.difference(["target", "devaluation"])
    pd.testing.assert_frame_equal(first.loc[past, columns], second.loc[past, columns])


def test_a_missing_month_leaves_a_gap_instead_of_shifting_the_series(monthly: MonthlyTest) -> None:
    rates = make_rates()
    panel = monthly_panel(rates[rates["month"] != month("2021-06")], 3, monthly)
    high = panel[panel["currency"] == "HIG"].set_index("month").isna()
    assert high.loc[month("2021-06"), "log_rate"]
    assert high.loc[month("2021-07"), "momentum_1"]
    assert high.loc[month("2021-05"), "target"]  # początek okna celu nieznany


def test_groups_use_thresholds_and_keep_unknown_as_missing(monthly: MonthlyTest) -> None:
    panel = monthly_panel(make_rates(), 3, monthly)
    levels = panel.dropna(subset=["premium_level"]).groupby("currency")["premium_level"].unique()
    assert levels["HIG"].tolist() == ["high"] and levels["LOW"].tolist() == ["low"]
    assert panel.loc[panel["premium_median_12"].isna(), "premium_level"].isna().all()
    assert panel.loc[panel["currency"] == "HIG", "account"].eq("closed").all()
    assert panel.loc[panel["currency"] == "LOW", "account"].isna().all()


def test_devaluation_is_counted_only_after_the_next_month(monthly: MonthlyTest) -> None:
    rates = make_rates()
    rates["official_rate"] = 10.0
    rates.loc[rates["month"] >= month("2021-06"), "official_rate"] = 12.0  # skok o 20%
    panel = monthly_panel(rates, 3, monthly)
    event = panel[panel["currency"] == "HIG"].set_index("month")["devaluation"]
    assert event[event == 1].index.tolist() == [month(f"2021-0{number}") for number in (2, 3, 4)]
    assert event.iloc[-4:].isna().all() and event.iloc[:-4].notna().all()


# --- overnight --------------------------------------------------------------------------


def test_sessions_are_weekdays_with_a_new_quote() -> None:
    days = pd.date_range("2024-01-04", "2024-01-09")  # czwartek-wtorek
    quotes = pd.Series([1.0, 1.1, 1.2, 1.2, 1.2, 1.3], index=days)
    # poniedziałek powtarza kurs, a sobotnia zmiana to nie sesja
    assert session_days(quotes, []).strftime("%m-%d").tolist() == ["01-05", "01-09"]
    assert session_days(quotes, [date(2024, 1, 9)]).strftime("%m-%d").tolist() == ["01-05"]


def test_change_over_a_gap_in_the_source_is_not_one_night() -> None:
    days = pd.bdate_range("2024-01-08", "2024-01-12")  # poniedziałek-piątek
    quotes = pd.Series([1000.0, 1010.0, 1010.0, 1030.0, 1040.0], index=days)  # środa powtórzona
    gap = overnight_panel(quotes, usdt(), []).dropna(subset=["target"])
    assert gap["date"].tolist() == [pd.Timestamp("2024-01-12")]
    closed = overnight_panel(quotes, usdt(), [date(2024, 1, 10)]).dropna(subset=["target"])
    assert closed["date"].tolist() == [pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-12")]
    assert closed["nights"].tolist() == [2, 1]


def test_overnight_features_are_known_before_the_market_opens() -> None:
    prices = usdt()
    days = pd.bdate_range("2024-01-03", "2024-02-20")
    quotes = pd.Series(np.linspace(900, 1100, len(days)), index=days)
    first = overnight_panel(quotes, prices, [])
    later = prices.copy()
    later[later.index > "2024-02-05 13:00"] *= 2  # 13:00 UTC = 10:00 w Buenos Aires
    second = overnight_panel(quotes, later, [])
    known = first["date"] <= "2024-02-05"
    columns = ["night", "gap", "lag", "nights"]
    pd.testing.assert_frame_equal(first.loc[known, columns], second.loc[known, columns])
    assert not first["night"].equals(second["night"])


def test_overnight_move_spans_the_time_when_the_market_is_closed() -> None:
    prices = usdt()
    days = pd.bdate_range("2024-01-03", "2024-01-09")
    quotes = pd.Series(np.arange(1000.0, 1000 + len(days)), index=days)
    panel = overnight_panel(quotes, prices, []).set_index("date")
    friday, monday = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    close, morning = friday.tz_localize("UTC") + 20 * HOUR, monday.tz_localize("UTC") + 13 * HOUR
    expected = 100 * np.log(prices[morning] / prices[close])
    assert panel.loc[monday, "night"] == pytest.approx(expected)
    assert panel["nights"].tolist()[1:] == [1.0, 3.0, 1.0]


def test_local_context_uses_only_previous_sessions() -> None:
    days = pd.bdate_range("2024-01-01", periods=60)
    steps = np.random.default_rng(8).normal(size=(60, 3)).cumsum(axis=0)
    levels = pd.DataFrame(steps, index=days, columns=["mep", "blue", "official"])
    changed = levels.copy()
    changed.iloc[40:] += 50  # sesja 40 i późniejsze: na zamknięciu 39 jeszcze nieznane
    first, second = local_context(levels, "mep"), local_context(changed, "mep")
    pd.testing.assert_frame_equal(first.iloc[:41], second.iloc[:41])
    assert not np.allclose(first.iloc[41:46], second.iloc[41:46])


# --- official ---------------------------------------------------------------------------


def test_official_rate_forecast_uses_p2p_from_the_previous_morning() -> None:
    p2p = usdt()
    days = pd.date_range("2024-01-10", "2024-02-20")
    official = pd.Series(np.linspace(9.0, 12.0, len(days)), index=days)
    changed = p2p.copy()
    changed[changed.index > "2024-02-09 12:00"] *= 2
    first, second = official_panel(official, p2p), official_panel(official, changed)
    known = first["date"] <= "2024-02-10"
    pd.testing.assert_frame_equal(first.loc[known], second.loc[known])
    assert not first.loc[~known, "gap"].equals(second.loc[~known, "gap"])


# --- clock ------------------------------------------------------------------------------


def lagged_market(premium_noise: float = 0.1) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Kurs z 13:00 UTC i USDT, który tylko powtarza ten sam kurs z szumem (nic nie prognozuje)."""
    index = pd.date_range("2024-01-01", periods=24 * 400, freq="h", tz="UTC")
    rng = np.random.default_rng(11)
    fx = pd.Series(5 * np.exp(np.cumsum(rng.normal(scale=0.002, size=len(index)))), index=index)
    noise = rng.normal(scale=premium_noise / 100, size=len(index))
    prices = fx * np.exp(noise)
    quoted = index[index.hour == 13]
    quotes = pd.DataFrame(
        {
            "date": quoted.tz_localize(None).normalize(), "rate": fx[quoted].to_numpy(),
            "quoted_from_utc": quoted, "quoted_to_utc": quoted,
        }
    )  # fmt: skip
    return quotes, prices[index.hour == 0], prices


def test_joining_by_date_creates_a_forecast_out_of_the_clock() -> None:
    quotes, daily, prices = lagged_market()
    panel = clock_panel(quotes, daily, prices, CLOCK).dropna()
    by_date = panel["excess_by_date"].corr(panel["target"])
    in_window = panel["excess_in_window"].corr(panel["target"])
    assert by_date > 0.5  # "przewaga", choć USDT tylko powtarza kurs
    assert abs(in_window) < 0.15


def test_clock_panel_marks_suspicious_quotes_and_the_day_before_them() -> None:
    quotes, daily, prices = lagged_market()
    rate = quotes["rate"].to_numpy(copy=True)
    rate[50] *= 1.2  # błędne notowanie: skok i powrót
    rate[80] = rate[79]  # powtórzony kurs
    quotes["rate"] = rate
    usable = clock_panel(quotes, daily, prices, CLOCK)["usable"]
    assert usable[~usable].index.tolist() == [49, 50, 51, 79, 80]


def test_window_price_is_missing_when_there_was_no_trade_near_the_fixing() -> None:
    quotes, daily, prices = lagged_market()
    moment = pd.DatetimeIndex(quotes["quoted_to_utc"])[30]
    silent = prices[(prices.index <= moment - 5 * HOUR) | (prices.index > moment)]
    panel = clock_panel(quotes, daily, silent, CLOCK)
    assert panel["usdt_in_window"].isna().tolist() == [i == 30 for i in range(len(panel))]


def test_timing_profile_finds_the_hour_of_the_quote() -> None:
    prices = usdt(300)
    days = pd.date_range("2024-01-05", "2024-10-01")
    quotes = pd.Series(prices[days.tz_localize("UTC") + 20 * HOUR].to_numpy(), index=days)
    profile = timing_profile(quotes, prices, range(-24, 48, 4))
    assert profile.idxmax() == 20
    assert profile.max() > 0.999


# --- cały etap --------------------------------------------------------------------------


@pytest.fixture
def silver() -> dict[str, pd.DataFrame]:
    """Najmniejszy komplet tabel silver zgodny z sekcją `hypotheses` konfiguracji testowej."""
    ars, brl, offers = usdt(80), usdt(80, seed=6), usdt(80, seed=7)

    def hours(prices: pd.Series, venue: str, symbol: str) -> pd.DataFrame:
        frame = pd.DataFrame({"available_at_utc": prices.index, "close": prices.to_numpy()})
        return frame.assign(venue=venue, symbol=symbol)

    hourly = pd.concat([hours(ars, "alpha", "USDT/ARS"), hours(brl, "alpha", "USDT/BRL")])
    days = pd.bdate_range("2024-01-02", "2024-03-15")
    midnight = days.tz_localize("UTC")
    rng = np.random.default_rng(9)
    names = ("argentina_mep", "bluelytics_blue", "bluelytics_oficial")
    reference = pd.concat(
        pd.DataFrame(
            {
                "name": name, "date": days, "available_at_utc": midnight + DAY,
                "value": 1000 * np.exp(np.cumsum(rng.normal(scale=0.01, size=len(days)))),
            }
        )
        for name in names
    )  # fmt: skip
    fixings = pd.concat(
        pd.DataFrame(
            {
                "source": source, "currency": currency, "date": days, "rate": prices.to_numpy(),
                "quoted_from_utc": midnight + quoted * HOUR,
                "quoted_to_utc": midnight + quoted * HOUR,
                "available_at_utc": midnight + quoted * HOUR,
            }
        )
        for source, currency, quoted, prices in (
            ("ptax", "BRL", 13, brl[midnight + 13 * HOUR]),
            ("bolivia", "BOB", 4, offers[midnight + 4 * HOUR]),
        )
    )  # fmt: skip
    return {
        "crypto_hourly": hourly,
        "crypto_daily": hourly[pd.DatetimeIndex(hourly["available_at_utc"]).hour == 0],
        "fx_daily": pd.DataFrame(
            {
                "pair": "USDBRL", "date": days, "close": brl[midnight].to_numpy(),
                "bad_tick": False, "nonpositive": False, "snapshot_utc": midnight,
                "available_at_utc": midnight + DAY,
            }
        ),
        "official_fixings": fixings,
        "monthly_rates": make_rates(),
        "p2p_prices": pd.DataFrame(
            {
                "platform": "binance_p2p", "fiat": "BOB", "mid": offers.to_numpy(),
                "available_at_utc": offers.index,
            }
        ),
        "reference_daily": reference,
        "series_selection": pd.DataFrame(
            {"currency": ["ARS", "BRL"], "role": "primary", "venue": "alpha"}
        ),
    }  # fmt: skip


def test_tables_have_unique_keys_and_results_known_after_the_forecast(
    silver: dict[str, pd.DataFrame], cfg: HypothesesConfig
) -> None:
    tables = build_tables(silver, cfg)
    assert set(tables) == set(TABLES)
    for name, table in tables.items():
        spec = TABLES[name]
        assert not table.duplicated(list(spec.keys)).any()
        assert set(spec.outcomes) <= set(table.columns)
        assert not set(spec.columns("B")) & set(spec.outcomes)
        assert spec.columns("B")[: len(spec.baseline)] == spec.columns("A")
        known = table.dropna(subset=["resolved"])
        assert len(known) > 20 and (known["resolved"] > known["origin"]).all()
    assert set(tables["clock"]["source"]) == {"yahoo", "ptax"}
    assert set(tables["overnight"]["rate"]) == {"mep", "blue"}
    assert tables["official"]["date"].min() == pd.Timestamp("2024-01-20") + 3 * DAY
    assert tables["official"]["date"].dt.day_of_week.between(1, 5).all()


def test_features_of_every_table_ignore_data_that_were_not_yet_available(
    silver: dict[str, pd.DataFrame], cfg: HypothesesConfig
) -> None:
    moment = pd.Timestamp("2024-02-21", tz="UTC")
    known = {
        name: table[table["available_at_utc"] <= moment] if "available_at_utc" in table else table
        for name, table in silver.items()
    }
    full, early = build_tables(silver, cfg), build_tables(known, cfg)
    for name, spec in TABLES.items():
        keys = list(spec.keys)
        got = early[name].drop(columns=list(spec.outcomes)).set_index(keys)
        expected = full[name].set_index(keys).loc[got.index, got.columns]
        assert len(got) > 0
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)


def test_stage_writes_tables_and_a_report(
    silver: dict[str, pd.DataFrame], make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    paths = FeaturePaths(tmp_path / "silver", tmp_path / "gold", tmp_path / "reports")
    paths.processed_dir.mkdir()
    with pytest.raises(FeatureError, match="brak tabel silver"):
        run_hypotheses(make_settings(), paths)
    for name, table in silver.items():
        table.to_parquet(paths.processed_dir / f"{name}.parquet", index=False)
    report = run_hypotheses(make_settings(), paths)
    assert {path.stem for path in paths.hypothesis("clock").parent.iterdir()} == set(TABLES)
    saved = (paths.reports_dir / "hypotheses.json").read_bytes()
    assert json.loads(saved) == report and b"\r" not in saved
    assert set(report["monthly"]["groups"]) == {"3/closed", "3/brak", "6/closed", "6/brak"}


def test_missing_venue_or_candles_fail_with_a_hint(silver: dict[str, pd.DataFrame]) -> None:
    with pytest.raises(FeatureError, match="brak giełdy głównej"):
        usdt_prices(silver, "TRY", "crypto_hourly")
    with pytest.raises(FeatureError, match="brak świec beta USDT/BRL"):
        usdt_prices(silver, "BRL", "crypto_hourly", venue="beta")
