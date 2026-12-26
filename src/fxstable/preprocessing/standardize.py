"""Standaryzacja: czas w UTC, stopy zwrotu i flagi jakości (bez poprawek cen i imputacji)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from fxstable.preprocessing.schemas import CRYPTO_DAILY, FX_DAILY, REFERENCE_DAILY
from fxstable.preprocessing.venues import HISTORY_CAP_DAYS, UNVERIFIED_VOLUME_VENUES

if TYPE_CHECKING:
    from fxstable.preprocessing.settings import FlagsConfig

NS_UTC: Final = "datetime64[ns, UTC]"
CAP_SLACK_DAYS = 10  # tolerancja przy ocenie, że długość serii wynika z limitu giełdy


def _log_return(close: pd.Series, keys: list[pd.Series]) -> pd.Series:
    positive = close.where(close > 0)
    return pd.Series(
        np.log(positive / positive.groupby(keys, sort=False).shift(1)), index=close.index
    )


def standardize_crypto(
    candles: pd.DataFrame,
    markets: pd.DataFrame,
    flags: FlagsConfig,
    *,
    last_day: date,
    stale_days: int,
) -> pd.DataFrame:
    """Świece dzienne z segmentami ciągłości i flagami (delisting: ostatnia świeca starsza niż
    stale_days względem last_day).

    Stopa zwrotu liczona tylko między kolejnymi dniami (przy luce NaN). Flagi: zero_volume,
    price_jump, utc_aligned (otwarcie o 00:00 UTC), delisted, history_capped,
    volume_units_verified. Ceny i wolumeny nie są zmieniane.
    """
    df = candles.sort_values(["venue", "symbol", "open_time_utc"]).reset_index(drop=True)
    keys = [df["venue"], df["symbol"]]
    group = df.groupby(["venue", "symbol"], sort=False)

    df["date"] = df["open_time_utc"].dt.floor("D")
    df["gap_days"] = group["date"].diff().dt.days
    new_segment = (df["gap_days"] > flags.max_gap_days).astype(int)
    df["segment_id"] = new_segment.groupby(keys, sort=False).cumsum()
    df["ret_log"] = _log_return(df["close"], keys).where(df["gap_days"] == 1)
    df["zero_volume"] = df["volume"] == 0
    df["price_jump"] = df["ret_log"].abs() > flags.jump_log.crypto

    open_hour = (df["open_time_utc"] - df["date"]).dt.total_seconds() / 3600
    df["utc_aligned"] = open_hour.groupby(keys, sort=False).transform("max") == 0

    span = (group["date"].transform("max") - group["date"].transform("min")).dt.days + 1
    cap = df["venue"].map(HISTORY_CAP_DAYS)
    df["history_capped"] = cap.notna() & (span <= cap + CAP_SLACK_DAYS)
    df["volume_units_verified"] = ~df["venue"].isin(UNVERIFIED_VOLUME_VENUES)

    if markets.empty:
        inactive = pd.Series(False, index=df.index)
    else:
        active = markets[["venue", "symbol", "active"]].drop_duplicates(["venue", "symbol"])
        merged = df[["venue", "symbol"]].merge(active, on=["venue", "symbol"], how="left")
        inactive = merged["active"].eq(False).set_axis(df.index)
    cutoff = pd.Timestamp(last_day, tz="UTC") - pd.Timedelta(days=stale_days)
    ended = group["date"].transform("max") < cutoff
    df["delisted"] = inactive | ended
    return CRYPTO_DAILY.conform(df)


def standardize_fx(fx: pd.DataFrame, flags: FlagsConfig) -> pd.DataFrame:
    """Dzienne kursy FX z momentem obserwacji i flagami.

    snapshot_utc to 00:00 UTC daty `date`: audyt godzinowy (`fxstable audit fx-timing`) pokazuje,
    że `close` dzienny Yahoo zgadza się z ceną godzinową o 00:00 UTC przez cały rok (offset 0 h
    od północy Londynu zimą, +1 h latem), a `high` i `low` obejmują okno 24 h sięgające po tej
    chwili, więc nie są znane w momencie decyzji (patrz panel).

    bad_tick: skok powyżej progu `jump_log.fx`, po którym następnego dnia kurs wraca niemal
    dokładnie (suma obu zwrotów < 20% skoku). To błąd notowania, nie zdarzenie rynkowe
    (np. USDZAR 2024-11-15: 14,86 zamiast 18,2, przy cenie USDT/ZAR bez zmian); panel pomija takie
    obserwacje. Flaga dnia d korzysta ze zwrotu z dnia d+1, więc nie wolno jej użyć jako cechy.
    Panel jej nie zawiera: usuwa tylko sam wiersz d, a cechy z dni d+1 i późniejszych liczone są
    wtedy, gdy błąd jest już rozpoznany.
    """
    df = fx.sort_values(["pair", "date"]).drop_duplicates(["pair", "date"], keep="last")
    df = df.reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    keys = [df["pair"]]
    df["gap_days"] = df.groupby("pair", sort=False)["date"].diff().dt.days
    df["ret_log"] = _log_return(df["close"], keys)
    df["nonpositive"] = ~(df["close"] > 0)
    df["stale_quote"] = df["ret_log"] == 0
    df["jump"] = df["ret_log"].abs() > flags.jump_log.fx
    next_ret = df.groupby("pair", sort=False)["ret_log"].shift(-1)
    round_trip = (df["ret_log"] + next_ret).abs() < 0.2 * df["ret_log"].abs()
    df["bad_tick"] = df["jump"] & round_trip
    snapshot = df["date"].dt.tz_localize("UTC")
    df["snapshot_utc"] = snapshot.astype(NS_UTC)
    df["available_at_utc"] = df["available_at_utc"].astype(NS_UTC)
    return FX_DAILY.conform(df)


def standardize_reference(frames: Mapping[str, pd.DataFrame], flags: FlagsConfig) -> pd.DataFrame:
    """Dane referencyjne w jednej tabeli długiej: name, source, date, value, available_at_utc.

    Źródła: yahoo_market (close), fred (value), defillama (circulating_usd), bluelytics
    (średnia kupna i sprzedaży), fear_greed (value), bis_policy_rates (stopa polityki; nazwa
    `bis_<obszar>`), argentina_rates (stopa depozytowa, MEP, CCL). Flagi:
    nonpositive oraz jump (tylko kontrakty terminowe).
    """
    parts: list[pd.DataFrame] = []

    def add(
        source: str, series: pd.Series, date: pd.Series, value: pd.Series, avail: pd.Series
    ) -> None:
        parts.append(
            pd.DataFrame(
                {
                    "source": source,
                    "series": series.astype(str),
                    "date": pd.to_datetime(date).dt.normalize(),
                    "value": value.astype(float),
                    "available_at_utc": avail.astype(NS_UTC),
                }
            )
        )

    market = frames.get("yahoo_market")
    if market is not None and not market.empty:
        add("yahoo_market", market["series"], market["date"], market["close"],
            market["available_at_utc"])  # fmt: skip
    fred = frames.get("fred")
    if fred is not None and not fred.empty:
        add("fred", fred["series_id"], fred["date"], fred["value"], fred["available_at_utc"])
    llama = frames.get("defillama_stablecoins")
    if llama is not None and not llama.empty:
        add("defillama", llama["series"], llama["date"], llama["circulating_usd"],
            llama["available_at_utc"])  # fmt: skip
    blue = frames.get("bluelytics")
    if blue is not None and not blue.empty:
        mid = (blue["value_buy"] + blue["value_sell"]) / 2
        add("bluelytics", blue["rate_type"], blue["date"], mid, blue["available_at_utc"])
    sentiment = frames.get("fear_greed")
    if sentiment is not None and not sentiment.empty:
        add("fear_greed", pd.Series("index", index=sentiment.index), sentiment["date"],
            sentiment["value"], sentiment["available_at_utc"])  # fmt: skip
    policy = frames.get("bis_policy_rates")
    if policy is not None and not policy.empty:
        add("bis", policy["area"], policy["date"], policy["value"], policy["available_at_utc"])
    argentina = frames.get("argentina_rates")
    if argentina is not None and not argentina.empty:
        add("argentina", argentina["series"], argentina["date"], argentina["value"],
            argentina["available_at_utc"])  # fmt: skip
    if not parts:
        return REFERENCE_DAILY.empty()

    # brak wartości to nie obserwacja: as-of ma sięgnąć po ostatnią znaną (BIS: NaN w weekendy)
    ref = pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    ref["name"] = ref["source"] + "_" + ref["series"].str.lower()
    ref = ref.sort_values(["name", "date"]).drop_duplicates(["name", "date"], keep="last")
    ref = ref.reset_index(drop=True)
    keys = [ref["name"]]
    ref["gap_days"] = ref.groupby("name", sort=False)["date"].diff().dt.days
    ref["nonpositive"] = ~(ref["value"] > 0)
    ret = _log_return(ref["value"], keys)
    ref["jump"] = (ref["source"] == "yahoo_market") & (ret.abs() > flags.jump_log.market)
    return REFERENCE_DAILY.conform(ref)
