"""Panel dzienny *as-of*: dla każdego dnia roboczego i waluty ostatnie znane wartości zmiennych.

Konwencja czasu: decyzja w dniu roboczym d zapada o 00:00 UTC (origin_utc). Z każdego źródła
bierzemy ostatnią obserwację z available_at_utc <= origin_utc (dla serii krypto minus
crypto_extra_lag_days). Kurs FX z daty d jest znany w momencie decyzji z konstrukcji: wartość
dzienna Yahoo odpowiada cenie z początku doby londyńskiej (00:00 do 01:00), a świeca krypto z
dnia d-1 zamyka się o 00:00 UTC. Cele prognozy (y_h = log(fx[d+h] / fx[d])) liczy się dopiero
w warstwie gold, w krokach wierszowych tego panelu (dni robocze).

Panel niczego nie przycina: zaczyna się od pierwszego kursu waluty, a zmienne krypto są NaN
(has_crypto = False) do pierwszej dostępnej świecy. O próbie (start, warmup, wspólne wiersze
modeli A i B) decyduje warstwa gold. Serie referencyjne wchodzą jako `<źródło>_<seria>`,
np. bluelytics_blue (kurs równoległy ARS) i fear_greed_index.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING

import pandas as pd

from fxstable.preprocessing.standardize import NS_UTC

if TYPE_CHECKING:
    from fxstable.preprocessing.settings import PreprocessConfig

CRYPTO_PREFIXES = ("cr_lc", "cr_usd", "btc", "usdc_usdt", "cr2")


def age_limit(prefix: str, max_age_days: Mapping[str, int]) -> int | None:
    """Limit wieku obserwacji dla zmiennej o danym prefiksie (źródło ccxt lub referencyjne)."""
    if prefix in CRYPTO_PREFIXES:
        return max_age_days.get("ccxt")
    for source, limit in max_age_days.items():
        if prefix.startswith(f"{source}_"):
            return limit
    return None


def _mask_stale(
    panel: pd.DataFrame, prefix: str, columns: Mapping[str, str], limit: int | None
) -> pd.DataFrame:
    """Zeruje (NaN) wartości starsze niż limit; wiek i moment dostępności zostają widoczne."""
    if limit is None:
        return panel
    fresh = ~(panel[f"{prefix}_age_d"] > limit)
    for column in columns.values():
        panel[column] = panel[column].where(fresh)
    return panel


def _asof(
    panel: pd.DataFrame,
    right: pd.DataFrame,
    prefix: str,
    columns: Mapping[str, str],
    *,
    lag_days: int = 0,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Dołącza ostatnią obserwację dostępną w momencie origin_utc minus lag_days."""
    avail = f"{prefix}_avail"
    right = right.dropna(subset=["available_at_utc"])
    if cutoff is not None:
        right = right[right["available_at_utc"] <= cutoff]
    keep = right[["available_at_utc", *columns]].rename(
        columns={"available_at_utc": avail, **dict(columns)}
    )
    keep[avail] = keep[avail].astype(NS_UTC)
    keep = keep.sort_values(avail)
    left = panel.assign(_t=panel["origin_utc"] - pd.Timedelta(days=lag_days)).sort_values("_t")
    merged = pd.merge_asof(left, keep, left_on="_t", right_on=avail, direction="backward")
    merged[f"{prefix}_age_d"] = (merged["origin_utc"] - merged[avail]).dt.total_seconds() / 86400
    return merged.drop(columns="_t").sort_values("date").reset_index(drop=True)


def _candles(crypto: pd.DataFrame, venue: str, symbol: str) -> pd.DataFrame:
    return crypto[(crypto["venue"] == venue) & (crypto["symbol"] == symbol)]


def build_currency_panel(
    *,
    currency: str,
    pair: str,
    primary: tuple[str, str],
    secondary: tuple[str, str] | None,
    fx: pd.DataFrame,
    crypto: pd.DataFrame,
    reference: pd.DataFrame,
    settings: PreprocessConfig,
    last_day: date,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Panel jednej waluty. cutoff (opcjonalny) odcina wszystko, co nowsze: do testu wycieku."""
    quotes = fx[fx["pair"] == pair].set_index("date")
    days = pd.bdate_range(quotes.index.min(), last_day)
    panel = pd.DataFrame({"currency": currency, "date": days})
    panel["origin_utc"] = panel["date"].dt.tz_localize("UTC").astype(NS_UTC)
    if cutoff is not None:
        panel = panel[panel["origin_utc"] <= cutoff].reset_index(drop=True)

    for column in ("close", "high", "low"):
        panel["fx" if column == "close" else f"fx_{column}"] = panel["date"].map(quotes[column])
    panel["fx_snapshot_utc"] = panel["date"].map(quotes["snapshot_utc"])
    for flag in ("stale_quote", "jump"):
        panel[f"fx_{flag}"] = panel["date"].map(quotes[flag]).fillna(False).astype(bool)

    lag = settings.crypto_extra_lag_days
    series = {
        "cr_lc": (primary, {"close": "cr_lc_close", "high": "cr_lc_high", "low": "cr_lc_low",
                            "volume": "cr_lc_volume", "zero_volume": "cr_lc_zero_volume",
                            "segment_id": "cr_lc_segment"}),
        "cr_usd": ((settings.aux.usd_leg.venue, settings.aux.usd_leg.symbol),
                   {"close": "cr_usd_close"}),
        "btc": ((settings.aux.btc.venue, settings.aux.btc.symbol), {"close": "btc_close"}),
        "usdc_usdt": ((settings.aux.usdc_usdt.venue, settings.aux.usdc_usdt.symbol),
                      {"close": "usdc_usdt_close"}),
    }  # fmt: skip
    if secondary is not None:
        series["cr2"] = (secondary, {"close": "cr2_close", "volume": "cr2_volume"})
    for prefix, ((venue, symbol), columns) in series.items():
        panel = _asof(
            panel, _candles(crypto, venue, symbol), prefix, columns, lag_days=lag, cutoff=cutoff
        )
        panel = _mask_stale(panel, prefix, columns, age_limit(prefix, settings.max_age_days))

    for name in sorted(reference["name"].unique()) if not reference.empty else []:
        part = reference[reference["name"] == name]
        panel = _asof(panel, part, name, {"value": name}, cutoff=cutoff)
        panel = _mask_stale(panel, name, {"value": name}, age_limit(name, settings.max_age_days))

    panel["has_crypto"] = panel["cr_lc_close"].notna()
    front = ["currency", "date", "origin_utc", "has_crypto"]
    return panel[front + [c for c in panel.columns if c not in front]]
