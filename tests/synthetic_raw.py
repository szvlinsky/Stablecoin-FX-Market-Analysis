"""Sztuczny zbiór raw o znanej prawdzie: na nim test sprawdza cały potok bez danych i sieci.

Cena dolara każdej waluty błądzi losowo co godzinę (w weekend prawie stoi), a USDT pokazuje ją
zawsze. Kursy tradycyjne to ta sama cena zapisana o swojej godzinie. Wynikają z tego trzy fakty,
które badanie ma odkryć:
* rynek otwarty: premia nie prognozuje kursu, a pozorny związek daje samo łączenie po dacie;
* Argentyna: nocny ruch USDT prognozuje MEP i CCL, bo sesja kończy się o 20:00 UTC;
* zamknięty rachunek kapitałowy: kurs oficjalny goni rynkowy, więc premia go wyprzedza.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fxstable.ingestion import datasets as ds
from fxstable.ingestion.storage import arrow_schema

DAY, HOUR = pd.Timedelta(days=1), pd.Timedelta(hours=1)
HOURS = pd.date_range("2021-01-01", "2026-12-25", freq="h", tz="UTC")
DAYS = pd.date_range("2021-01-01", "2026-12-24", tz="UTC")
WEEKDAYS = DAYS[DAYS.day_of_week < 5]
FETCHED = pd.Timestamp("2026-12-25 12:00", tz="UTC")

# waluta: (kurs początkowy, zmienność dzienna w %, trend roczny w %)
CURRENCIES = {
    "TRY": (8, 0.7, 25), "BRL": (5.2, 0.9, 0), "ARS": (150, 1.2, 40), "MXN": (20, 0.8, 0),
    "COP": (3500, 0.9, 0), "PLN": (3.8, 0.7, 0), "UAH": (28, 0.5, 5), "ZAR": (15, 0.9, 0),
    "NGN": (400, 1.0, 20), "KRW": (1100, 0.6, 0), "IDR": (14000, 0.5, 0), "KZT": (420, 0.6, 0),
    "BOB": (12, 0.8, 0), "USD": (1, 0.02, 0),
}  # fmt: skip
# giełda: (waluty, wolumen, świece dzienne, świece godzinowe)
VENUES = {
    "binance": (["TRY", "BRL", "ARS", "PLN", "ZAR", "NGN"], 9e5, True, True),
    "bitso": (["MXN", "COP", "ARS"], 5e5, False, True),
    "whitebit": (["UAH", "KZT", "PLN", "TRY"], 3e5, True, False),
    "bithumb": (["KRW"], 8e5, False, True),
    "indodax": (["IDR"], 8e5, True, True),
    "btcturk": (["TRY"], 4e5, True, False),
    "bitget": (["BRL"], 4e5, True, False),
    "bybit": (["PLN"], 4e5, True, False),
    "luno": (["ZAR"], 4e5, True, False),
    "upbit": (["KRW"], 4e5, True, False),
    "bitfinex": (["USD"], 9e5, True, False),
}
CLOSED = {"ARS": 100, "NGN": 60, "UAH": 25, "GHS": 30, "COP": 8, "BRL": 4, "ZAR": 4, "TRY": 12}
OPEN = ["MXN", "CLP", "CAD", "GBP", "CHF", "JPY", "SEK", "PEN"]


def write(root: Path, dataset: ds.Dataset, frame: pd.DataFrame) -> None:
    frame = frame.assign(fetched_at_utc=FETCHED, run_id="synthetic")
    for column in dataset.all_columns:
        if column.dtype == "date":
            frame[column.name] = pd.to_datetime(frame[column.name]).dt.date
    schema = arrow_schema(dataset)
    table = pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)
    folder = root / dataset.name
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, folder / "part-synthetic.parquet")


class World:
    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.price = {name: self._walk(*setup) for name, setup in CURRENCIES.items()}

    def _walk(self, start: float, daily: float, trend: float) -> pd.Series:
        steps = self.rng.normal(trend / 100 / 8760, daily / 100 / 24**0.5, len(HOURS))
        steps[HOURS.day_of_week >= 5] /= 10  # w weekend rynek prawie stoi
        steps[0] = 0
        return pd.Series(start * np.exp(np.cumsum(steps)), index=HOURS)

    def noise(self, size: int, percent: float) -> np.ndarray:
        return np.exp(self.rng.normal(0, percent / 100, size))

    def bars(self, price: pd.Series, hours: int) -> pd.DataFrame:
        """Świece o długości `hours` z cen w pełnych godzinach; koniec to początek kolejnej."""
        values = price.to_numpy()
        count = (len(values) - 1) // hours
        windows = np.lib.stride_tricks.sliding_window_view(values, hours + 1)[::hours][:count]
        opened = pd.DatetimeIndex(price.index[:-1:hours][:count])
        return pd.DataFrame(
            {
                "open_time_utc": opened,
                "available_at_utc": opened + pd.Timedelta(hours=hours),
                "open": windows[:, 0],
                "high": windows.max(axis=1),
                "low": windows.min(axis=1),
                "close": windows[:, -1],
            }
        )

    # --- giełdy ----------------------------------------------------------------------------------

    def candles(self) -> pd.DataFrame:
        parts = []

        def add(
            venue: str, base: str, quote: str, bars: pd.DataFrame, frame: str, vol: float
        ) -> None:
            names = {"venue": venue, "symbol": f"{base}/{quote}", "base": base, "quote": quote}
            volume = vol * self.noise(len(bars), 20)
            parts.append(bars.assign(**names, timeframe=frame, volume=volume))

        for venue, (currencies, volume, daily, hourly) in VENUES.items():
            for currency in currencies:
                price = self.price[currency] * self.noise(len(HOURS), 0.1)
                if daily:
                    add(venue, "USDT", currency, self.bars(price, 24), "1d", volume)
                if hourly:
                    recent = self.bars(price[price.index >= "2023-01-01"], 1)
                    add(venue, "USDT", currency, recent, "1h", volume / 24)
        add("binance", "BTC", "USDT", self.bars(self._walk(30000, 3, 20), 24), "1d", 1e3)
        add("binance", "USDC", "USDT", self.bars(self._walk(1, 0.02, 0), 24), "1d", 1e7)
        return pd.concat(parts, ignore_index=True)

    # --- kursy -----------------------------------------------------------------------------------

    def yahoo_daily(self) -> pd.DataFrame:
        parts = []
        for currency in [c for c in CURRENCIES if c not in ("BOB", "USD")]:
            rate = self.price[currency] / self.official_gap(currency)
            bars = self.bars(rate, 24).rename(columns={"available_at_utc": "known"})
            bars = bars[bars["open_time_utc"].isin(WEEKDAYS)]
            pair = {"pair": f"USD{currency}", "ticker": f"USD{currency}=X"}
            # `close` Yahoo to cena z 00:00 UTC, a high i low obejmują dobę po tej chwili
            bars = bars.assign(
                **pair, base_ccy="USD", quote_ccy=currency, close=bars["open"],
                date=bars["open_time_utc"].dt.tz_localize(None), available_at_utc=bars["known"],
            )  # fmt: skip
            parts.append(bars)
        return pd.concat(parts, ignore_index=True)

    @staticmethod
    def official_gap(currency: str) -> pd.Series | float:
        """Rynkowa cena dolara względem kursu oficjalnego: w Argentynie luka znika w 2025 r."""
        if currency == "ARS":
            before = pd.Timestamp("2025-04-14", tz="UTC") > HOURS
            return pd.Series(np.where(before, 1.5, 1.01), HOURS)
        return 1.2 if currency == "NGN" else 1.0

    def yahoo_hourly(self) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        for currency in ("TRY", "BRL", "MXN", "PLN", "COP", "ZAR", "KRW", "IDR"):
            recent = self.price[currency][pd.Timestamp("2025-06-01", tz="UTC") <= HOURS]
            bars = self.bars(recent, 1)
            bars = bars.loc[bars["open_time_utc"].dt.day_of_week < 5]
            parts.append(bars.assign(pair=f"USD{currency}", ticker=f"USD{currency}=X"))
        return pd.concat(parts, ignore_index=True)

    def at(self, currency: str, hour: int) -> np.ndarray:
        return self.price[currency].reindex(WEEKDAYS + hour * HOUR).to_numpy()

    def fixings(self) -> pd.DataFrame:
        euro = self._walk(1.1, 0.5, 0).reindex(WEEKDAYS + 13 * HOUR).to_numpy()
        quoted = WEEKDAYS + pd.Timedelta("13:10:00")

        def table(
            source: str, base: str, quote: str, value: np.ndarray, start: pd.DatetimeIndex,
            end: pd.DatetimeIndex, known: pd.DatetimeIndex, days: pd.DatetimeIndex = WEEKDAYS,
        ) -> pd.DataFrame:  # fmt: skip
            return pd.DataFrame(
                {
                    "source": source, "base_ccy": base, "quote_ccy": quote,
                    "date": days.tz_localize(None), "value": value, "quoted_from_utc": start,
                    "quoted_to_utc": end, "available_at_utc": known,
                }
            )  # fmt: skip

        def average(currency: str, first: int, last: int) -> np.ndarray:
            return np.mean([self.at(currency, hour) for hour in range(first, last + 1)], axis=0)

        parts = [table("ecb", "EUR", "USD", euro, quoted, quoted, quoted + 2 * HOUR)]
        for currency in ("TRY", "BRL", "MXN", "PLN", "ZAR", "KRW", "IDR"):
            rate = euro * self.at(currency, 13)
            parts.append(table("ecb", "EUR", currency, rate, quoted, quoted, quoted + 2 * HOUR))
        ten = WEEKDAYS + 10 * HOUR
        parts.append(table("nbp", "USD", "PLN", self.at("PLN", 10), ten, ten, ten + HOUR))
        start, end = WEEKDAYS + 13 * HOUR, WEEKDAYS + 16 * HOUR
        parts.append(table("ptax", "USD", "BRL", average("BRL", 13, 16), start, end, end))
        start, end = WEEKDAYS + 13 * HOUR, WEEKDAYS + 18 * HOUR
        parts.append(table("trm", "USD", "COP", average("COP", 13, 18), start, end, end + HOUR))
        # Boliwia: kurs na dzień d to średnia z doby kończącej się o 04:00 dnia d
        days = DAYS[pd.Timestamp("2025-12-01", tz="UTC") <= DAYS]
        mean = self.price["BOB"].rolling(24).mean().reindex(days + 4 * HOUR).to_numpy()
        start, end = days - 20 * HOUR, days + 4 * HOUR
        parts.append(table("bolivia", "USD", "BOB", mean, start, end, end, days))
        return pd.concat(parts, ignore_index=True)

    # --- serie dzienne ---------------------------------------------------------------------------

    def series(self, days: pd.DatetimeIndex, level: float, lag: int) -> pd.DataFrame:
        steps = self.rng.normal(0, 0.01, len(days))
        return pd.DataFrame(
            {
                "date": days.tz_localize(None),
                "value": level * np.exp(np.cumsum(steps)),
                "available_at_utc": days + lag * DAY,
            }
        )

    def argentina(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rates = [self.series(DAYS, 40, 4).assign(series="deposit_30d")]
        for name, level in (("mep", 1.0), ("ccl", 1.01)):
            value = level * self.at("ARS", 20) * self.noise(len(WEEKDAYS), 0.2)
            rates.append(self.series(WEEKDAYS, 1, 1).assign(series=name, value=value))
        blue = self.at("ARS", 17) * self.noise(len(WEEKDAYS), 0.3)
        official = (self.price["ARS"] / self.official_gap("ARS")).reindex(WEEKDAYS).to_numpy()
        local = [
            self.series(WEEKDAYS, 1, 1).assign(rate_type=name, value_buy=value, value_sell=value)
            for name, value in (("blue", blue), ("oficial", official))
        ]
        return pd.concat(rates), pd.concat(local)

    # --- MFW i P2P -------------------------------------------------------------------------------

    def monthly(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        months = pd.date_range("2018-01-01", "2026-10-01", freq="MS")
        rates, openness = [], []
        for currency in [*CLOSED, *OPEN]:
            premium = self.rng.normal(0, 1.5, len(months))
            change = self.rng.normal(0, 1.0, len(months))
            if currency in CLOSED:
                wave = np.sin(np.arange(len(months)) / 9 + self.rng.uniform(0, 6))
                premium = premium + CLOSED[currency] * np.clip(wave, 0, None)
                change[1:] += 0.08 * premium[:-1]  # kurs oficjalny goni rynkowy
            rate = 100 * np.exp(np.cumsum(change) / 100)
            rates.append(
                pd.DataFrame(
                    {
                        "currency": currency, "country": f"X{currency}", "month": months,
                        "premium_pct": premium, "parallel_rate": rate * (1 + premium / 100),
                        "official_rate": rate, "volume_decile": 6.0,
                        "available_at_utc": (months + pd.DateOffset(months=1)).tz_localize("UTC"),
                    }
                )
            )  # fmt: skip
            years = pd.date_range("2016-01-01", "2023-01-01", freq="YS")
            level = np.full(len(years), 0.2 if currency in CLOSED else 0.9)
            if currency == "PEN":  # kraj, który otworzył rachunek w trakcie próby
                level[years.year < 2020] = 0.2
            openness.append(
                pd.DataFrame(
                    {"country": f"X{currency}", "year": years, "openness": level,
                     "available_at_utc": years.tz_localize("UTC") + 550 * DAY}
                )
            )  # fmt: skip
        return pd.concat(rates, ignore_index=True), pd.concat(openness, ignore_index=True)

    def offers(self) -> pd.DataFrame:
        times = HOURS[(pd.Timestamp("2025-10-01", tz="UTC") <= HOURS) & (HOURS.hour % 2 == 0)][:-1]
        daily = DAYS[-365:]
        parts = [
            ("binance_p2p", "BOB", "buy", times, 1.002 * self.price["BOB"].reindex(times)),
            ("binance_p2p", "BOB", "sell", times, 0.998 * self.price["BOB"].reindex(times)),
            ("yadio", "ARS", "mid", daily, 1.01 * self.price["ARS"].reindex(daily)),
        ]
        return pd.concat(
            pd.DataFrame(
                {
                    "platform": platform, "fiat": fiat, "side": side, "time_utc": moments,
                    "low": price.to_numpy(), "high": price.to_numpy(), "median": price.to_numpy(),
                    "vwap": price.to_numpy(), "available_at_utc": moments,
                }
            )
            for platform, fiat, side, moments, price in parts
        )  # fmt: skip

    def snapshots(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        now = pd.Timestamp("2026-12-24 11:24", tz="UTC")
        ads = pd.concat(
            pd.DataFrame(
                {
                    "fiat": "ARS", "side": side, "time_utc": now, "rank": np.arange(1.0, 11),
                    "price": 1000.0 + shift, "quantity": 100.0 * size, "min_fiat": 1.0,
                    "max_fiat": 9.0, "month_orders": 5.0, "merchant": True, "available_at_utc": now,
                }
            )
            for side, shift, size in (("buy", 5, 1), ("sell", -5, 3))
        )  # fmt: skip
        venues = pd.DataFrame(
            {
                "fiat": "ARS", "venue": ["a", "b", "c", "d"], "p2p": [True, True, False, False],
                "ask": [1010.0, 1012, 1001, 1002], "bid": [1000.0, 1001, 995, 996],
                "quoted_utc": now, "time_utc": now, "available_at_utc": now,
            }
        )  # fmt: skip
        return ads, venues


def write_raw(root: Path) -> None:
    world = World()
    candles = world.candles()
    write(root, ds.CCXT_OHLCV, candles)
    markets = candles[["venue", "symbol", "base", "quote"]].drop_duplicates()
    write(root, ds.CCXT_MARKETS, markets.assign(active=True, maker=0.001, taker=0.001))
    write(root, ds.YAHOO_FX, world.yahoo_daily())
    write(root, ds.YAHOO_FX_HOURLY, world.yahoo_hourly())
    write(root, ds.OFFICIAL_FIXINGS, world.fixings())
    argentina, bluelytics = world.argentina()
    write(root, ds.ARGENTINA_RATES, argentina)
    write(root, ds.BLUELYTICS, bluelytics)

    def many(
        names: list[str], column: str, days: pd.DatetimeIndex, level: float, lag: int
    ) -> pd.DataFrame:
        return pd.concat(world.series(days, level, lag).assign(**{column: n}) for n in names)

    market = ["DXY", "BRENT", "GOLD", "COPPER", "SOYBEAN", "COFFEE", "SPX", "MOVE", "EEM", "EMB"]
    prices = many(market, "series", WEEKDAYS, 100, 1)
    prices = prices.assign(ticker="X", **dict.fromkeys(("open", "high", "low", "close"), 0.0))
    for column in ("open", "high", "low", "close"):
        prices[column] = prices["value"]
    write(root, ds.YAHOO_MARKET, prices)
    fred = ["VIXCLS", "DGS3MO", "DGS2", "DGS10", "DFF", "DTWEXBGS", "DTWEXEMEGS", "DCOILBRENTEU"]
    write(root, ds.FRED, many(fred, "series_id", WEEKDAYS, 5, 2))
    areas = ["US", "TR", "BR", "AR", "MX", "CO", "PL", "KR", "ID"]
    write(root, ds.BIS_POLICY_RATES, many(areas, "area", DAYS, 6, 1))
    since_2019 = pd.date_range("2019-01-01", "2026-12-24", tz="UTC")
    coins = ["USDT", "USDC", "DAI", "USDT_Tron", "USDT_Ethereum"]
    supply = many(coins, "series", since_2019, 1e10, 1)
    total = supply.groupby(["date", "available_at_utc"], as_index=False)["value"].sum()
    supply = pd.concat([supply, total.assign(series="total")])
    write(root, ds.DEFILLAMA_STABLECOINS, supply.rename(columns={"value": "circulating_usd"}))
    write(root, ds.FEAR_GREED, world.series(DAYS, 50, 1))
    rates, openness = world.monthly()
    write(root, ds.IMF_CPER, rates)
    write(root, ds.KAOPEN, openness)
    write(root, ds.P2P_PRICES, world.offers())
    ads, venues = world.snapshots()
    write(root, ds.P2P_ADS, ads)
    write(root, ds.P2P_VENUES, venues)
