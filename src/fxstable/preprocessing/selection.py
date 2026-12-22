"""Wybór serii do panelu: reguły jakości z konfiguracji plus ręczne nadpisania."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import pandas as pd

from fxstable.preprocessing.validate import PreprocessingError

if TYPE_CHECKING:
    from fxstable.preprocessing.settings import SelectionConfig

SELECTION_COLUMNS = [
    "currency", "role", "venue", "symbol", "vol_median", "first_day", "last_day", "source",
]  # fmt: skip


def evaluate_candidates(stats: pd.DataFrame, cfg: SelectionConfig) -> pd.DataFrame:
    """Dopisuje do statystyk serii: powody odrzucenia (reasons) i flagę qualifies.

    Serie zakończone (delisting) kandydują jak inne, a migawka `active` nie wpływa na wybór.
    """
    out = stats.copy()
    out["currency"] = out["quote"]
    out["stablecoin"] = out["base"]
    rules: list[tuple[pd.Series, str]] = [
        (out["history_days"] < cfg.min_history_days, f"historia<{cfg.min_history_days}d"),
        (out["missing_share"] > cfg.max_missing_share, f"braki>{cfg.max_missing_share:.0%}"),
        (
            out["zero_volume_share"] > cfg.max_zero_volume_share,
            f"dni_bez_obrotu>{cfg.max_zero_volume_share:.0%}",
        ),
        (out["vol_median"] < cfg.min_median_volume, f"wolumen<{cfg.min_median_volume:,.0f}"),
    ]
    if cfg.require_utc_open:
        rules.append((out["open_hour_max"] != 0, "doba_inna_niz_UTC"))
    masks = [(mask.fillna(False).astype(bool), label) for mask, label in rules]
    out["reasons"] = [
        ";".join(label for mask, label in masks if mask.iloc[i]) for i in range(len(out))
    ]
    out["qualifies"] = out["reasons"] == ""
    return out


def consensus_series(
    candidates: pd.DataFrame, picks: Sequence[tuple[str, str]], currency: str, stablecoin: str
) -> list[tuple[str, str]]:
    """Giełdy do ceny konsensusowej: serie spełniające reguły plus wybrane (główna, dodatkowa).

    Statystyki selekcji kończą się przed OOS, ale o tym, czy giełda wchodzi do mediany w danym
    dniu, decyduje wyłącznie dostępność jej świec as-of.
    """
    pool = candidates[
        (candidates["currency"] == currency)
        & (candidates["stablecoin"] == stablecoin)
        & candidates["qualifies"]
    ]
    series = [(str(v), str(s)) for v, s in zip(pool["venue"], pool["symbol"], strict=True)]
    return sorted({*series, *picks})


def choose_series(
    candidates: pd.DataFrame, currencies: Sequence[str], cfg: SelectionConfig
) -> pd.DataFrame:
    """Dla każdej waluty: giełda główna (największa mediana wolumenu) i dodatkowa.

    Wpisy z cfg.manual nadpisują reguły. Waluta bez serii spełniającej reguły nie dostaje
    wiersza roli primary (raport wymienia takie waluty).
    """
    rows: list[dict[str, object]] = []
    for currency in currencies:
        pool = candidates[
            (candidates["currency"] == currency) & (candidates["stablecoin"] == cfg.stablecoin)
        ]
        picks: list[tuple[str, str, str]] = []
        manual = cfg.manual.get(currency)
        if manual is not None:
            picks.append(("primary", manual.primary.venue, manual.primary.symbol))
            if manual.secondary is not None:
                picks.append(("secondary", manual.secondary.venue, manual.secondary.symbol))
            source = "manual"
        else:
            ranked = pool[pool["qualifies"]].sort_values("vol_median", ascending=False)
            if not ranked.empty:
                first = ranked.iloc[0]
                picks.append(("primary", first["venue"], first["symbol"]))
                others = ranked[ranked["venue"] != first["venue"]]
                if not others.empty:
                    picks.append(("secondary", others.iloc[0]["venue"], others.iloc[0]["symbol"]))
            source = "rule"
        for role, venue, symbol in picks:
            match = candidates[(candidates["venue"] == venue) & (candidates["symbol"] == symbol)]
            if match.empty:
                raise PreprocessingError(f"{currency}: brak serii {venue} {symbol} w raw")
            found = match.iloc[0]
            rows.append(
                {
                    "currency": currency,
                    "role": role,
                    "venue": venue,
                    "symbol": symbol,
                    "vol_median": found["vol_median"],
                    "first_day": found["first_day"],
                    "last_day": found["last_day"],
                    "source": source,
                }
            )
    return pd.DataFrame(rows, columns=SELECTION_COLUMNS)
