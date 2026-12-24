"""Panel dzienny *as-of*: dla każdego dnia roboczego i waluty ostatnie znane wartości zmiennych.

Konwencja czasu: decyzja w dniu roboczym d zapada o 00:00 UTC (origin_utc). Z każdego źródła
bierzemy ostatnią obserwację z available_at_utc <= origin_utc (dla serii krypto minus
crypto_extra_lag_days). Kurs FX z daty d jest znany w momencie decyzji z konstrukcji: close
dzienny Yahoo odpowiada cenie godzinowej o 00:00 UTC przez cały rok (audyt godzinowy: offset 0 h
w zimie i +1 h od północy Londynu w lecie), a świeca krypto z dnia d-1 zamyka się o 00:00 UTC.
Cele prognozy (y_h = log(fx[d+h] / fx[d])) liczy się dopiero w warstwie gold, w krokach
wierszowych tego panelu (dni robocze).

Panel niczego nie przycina: zaczyna się od pierwszego kursu waluty, a zmienne krypto są NaN
(has_crypto = False) do pierwszej dostępnej świecy. O próbie (start, warmup, wspólne wiersze
modeli A i B) decyduje warstwa gold. Serie referencyjne wchodzą jako `<źródło>_<seria>`,
np. bluelytics_blue (kurs równoległy ARS) i fear_greed_index.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from fxstable.preprocessing.standardize import NS_UTC

if TYPE_CHECKING:
    from fxstable.preprocessing.settings import PreprocessConfig

CRYPTO_PREFIXES = ("cr_lc", "cr_usd", "btc", "usdc_usdt", "cr2")
CANDLE_COLUMNS = ("close", "high", "low", "volume", "zero_volume")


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
    """Dołącza ostatnią obserwację dostępną w momencie origin_utc minus lag_days.

    Wydania tygodniowe (H.10, EIA) ogłaszają kilka dni naraz, więc z obserwacji o tej samej chwili
    dostępności obowiązuje ta z najpóźniejszego dnia.
    """
    avail = f"{prefix}_avail"
    right = right.dropna(subset=["available_at_utc"])
    if cutoff is not None:
        right = right[right["available_at_utc"] <= cutoff]
    right = right.sort_values(["available_at_utc", "date"])
    right = right.drop_duplicates("available_at_utc", keep="last")
    keep = right[["available_at_utc", *columns]].rename(
        columns={"available_at_utc": avail, **dict(columns)}
    )
    keep[avail] = keep[avail].astype(NS_UTC)
    left = panel.assign(_t=panel["origin_utc"] - pd.Timedelta(days=lag_days)).sort_values("_t")
    merged = pd.merge_asof(left, keep, left_on="_t", right_on=avail, direction="backward")
    merged[f"{prefix}_age_d"] = (merged["origin_utc"] - merged[avail]).dt.total_seconds() / 86400
    return merged.drop(columns="_t").sort_values("date").reset_index(drop=True)


def _candles(crypto: pd.DataFrame, venue: str, symbol: str) -> pd.DataFrame:
    return crypto[(crypto["venue"] == venue) & (crypto["symbol"] == symbol)]


def _fall_back(panel: pd.DataFrame, venues: tuple[str, str | None], limit: int) -> pd.DataFrame:
    """Gdy giełda główna milczy dłużej niż limit (np. wycofała parę), wchodzi dodatkowa.

    Decyduje wyłącznie wiek ostatniej znanej świecy, więc przełączenie nie korzysta z przyszłości.
    `cr_lc_venue` pokazuje, z której giełdy pochodzi cena; w dniach zastępstwa nie ma już drugiej
    giełdy do porównania, więc `cr2_close` jest puste.
    """
    main, spare = venues
    use = pd.Series(False, index=panel.index)
    if spare is not None:
        use = (panel["cr_lc_age_d"] > limit) & panel["cr2_close"].notna()
        for name in (*CANDLE_COLUMNS, "avail", "age_d"):
            panel[f"cr_lc_{name}"] = panel[f"cr_lc_{name}"].where(~use, panel[f"cr2_{name}"])
        panel["cr2_close"] = panel["cr2_close"].where(~use)
    source = pd.Series(np.where(use, spare or "", main), index=panel.index)
    panel["cr_lc_venue"] = source.where(panel["cr_lc_close"].notna())
    return panel


def _consensus(
    panel: pd.DataFrame,
    crypto: pd.DataFrame,
    venues: Sequence[tuple[str, str]],
    settings: PreprocessConfig,
    cutoff: pd.Timestamp | None,
) -> pd.DataFrame:
    """Mediana cen z giełd (as-of, z limitem wieku) oraz rozproszenie cen między giełdami.

    Zwraca cr_cons_close (mediana, NaN gdy świeżych giełd < min_venues), cr_cons_n i
    cr_cons_disp (odchylenie standardowe logarytmów cen; NaN przy mniej niż dwóch giełdach).
    """
    base = panel[["origin_utc", "date"]]
    limit = age_limit("cr_lc", settings.max_age_days)
    closes: dict[str, pd.Series] = {}
    for i, (venue, symbol) in enumerate(venues):
        if _candles(crypto, venue, symbol).empty:
            continue
        prefix = f"cv{i}"
        columns = {"close": f"{prefix}_close"}
        merged = _asof(
            base,
            _candles(crypto, venue, symbol),
            prefix,
            columns,
            lag_days=settings.crypto_extra_lag_days,
            cutoff=cutoff,
        )
        merged = _mask_stale(merged, prefix, columns, limit)
        closes[prefix] = merged.set_index("date")[f"{prefix}_close"]
    prices = pd.DataFrame(closes, columns=list(closes)).reindex(panel["date"])
    prices = prices.where(prices > 0)
    n = prices.notna().sum(axis=1)
    enough = n >= settings.consensus.min_venues
    logs = prices.transform(np.log)
    return pd.DataFrame(
        {
            "cr_cons_close": prices.median(axis=1).where(enough).to_numpy(),
            "cr_cons_n": n.to_numpy(dtype=float),
            "cr_cons_disp": logs.std(axis=1, ddof=0).where(enough & (n >= 2)).to_numpy(),
        },
        index=panel.index,
    )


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
    consensus: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Panel jednej waluty. cutoff (opcjonalny) odcina wszystko, co nowsze: do testu wycieku."""
    quotes = fx[(fx["pair"] == pair) & ~fx["bad_tick"]].set_index("date").sort_index()
    days = pd.bdate_range(quotes.index.min(), last_day)
    panel = pd.DataFrame({"currency": currency, "date": days})
    panel["origin_utc"] = panel["date"].dt.tz_localize("UTC").astype(NS_UTC)
    if cutoff is not None:
        panel = panel[panel["origin_utc"] <= cutoff].reset_index(drop=True)

    panel["fx"] = panel["date"].map(quotes["close"])
    # Yahoo: close z dnia d to notowanie z początku dnia (open == close w ok. 70% dni), a high i
    # low obejmują cały dzień d, czyli czas PO decyzji. Do panelu trafia więc zakres ostatniego
    # zakończonego dnia (poprzedni bar), żeby cechy zmienności nie znały przyszłości.
    # Audyt godzinowy (fxstable audit fx-timing) potwierdza, że okno high/low zaczyna się najpóźniej
    # o północy tylko dla walut z audited_currencies. Dla pozostałych (iliquidne pary Yahoo)
    # okno jest nieustalone i mogłoby sięgać po migawkę, więc zakres jest opóźniony o dzień więcej.
    bars_back = 1 if currency in settings.audited_currencies else 2
    panel["fx_prev_high"] = panel["date"].map(quotes["high"].shift(bars_back))
    panel["fx_prev_low"] = panel["date"].map(quotes["low"].shift(bars_back))
    panel["fx_snapshot_utc"] = panel["date"].map(quotes["snapshot_utc"])
    for flag in ("stale_quote", "jump"):
        panel[f"fx_{flag}"] = panel["date"].map(quotes[flag]).fillna(False).astype(bool)

    lag = settings.crypto_extra_lag_days
    series = {
        "cr_lc": (primary, {name: f"cr_lc_{name}" for name in CANDLE_COLUMNS}),
        "cr_usd": ((settings.aux.usd_leg.venue, settings.aux.usd_leg.symbol),
                   {"close": "cr_usd_close"}),
        "btc": ((settings.aux.btc.venue, settings.aux.btc.symbol), {"close": "btc_close"}),
        "usdc_usdt": ((settings.aux.usdc_usdt.venue, settings.aux.usdc_usdt.symbol),
                      {"close": "usdc_usdt_close"}),
    }  # fmt: skip
    if secondary is not None:
        series["cr2"] = (secondary, {name: f"cr2_{name}" for name in CANDLE_COLUMNS})
    for prefix, ((venue, symbol), columns) in series.items():
        panel = _asof(
            panel, _candles(crypto, venue, symbol), prefix, columns, lag_days=lag, cutoff=cutoff
        )
        panel = _mask_stale(panel, prefix, columns, age_limit(prefix, settings.max_age_days))
    venues = (primary[0], secondary[0] if secondary is not None else None)
    panel = _fall_back(panel, venues, settings.max_age_days["ccxt"])

    if consensus:
        panel = panel.join(_consensus(panel, crypto, consensus, settings, cutoff))

    for name in sorted(reference["name"].unique()) if not reference.empty else []:
        part = reference[reference["name"] == name]
        panel = _asof(panel, part, name, {"value": name}, cutoff=cutoff)
        panel = _mask_stale(panel, name, {"value": name}, age_limit(name, settings.max_age_days))
        panel = panel.copy()  # scala bloki pamięci: kolumny dochodzą pojedynczo

    panel["has_crypto"] = panel["cr_lc_close"].notna()
    front = ["currency", "date", "origin_utc", "has_crypto"]
    return panel[front + [c for c in panel.columns if c not in front]]
