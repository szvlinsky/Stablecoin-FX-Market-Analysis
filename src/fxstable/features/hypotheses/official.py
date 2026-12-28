"""H4: poranna cena P2P a kurs banku centralnego Boliwii na następny dzień."""

from __future__ import annotations

import pandas as pd

from fxstable.features.hypotheses.inputs import DAY, HOUR, LEVEL_WINDOW, Tables, ordinals
from fxstable.features.ops import excess, known_at, pct_log
from fxstable.features.settings import HypothesesConfig


def official_panel(
    official: pd.Series, p2p: pd.Series, *, hour_utc: int = 12, lead_days: int = 1
) -> pd.DataFrame:
    """Czy cena P2P z rana dnia d-1 prognozuje kurs oficjalny ogłaszany na dzień d.

    Kurs na dzień d jest już znany wczesnym rankiem dnia d, więc powstaje z transakcji dnia d-1.
    Dlatego prognoza musi powstać rano dnia d-1 (12:00 UTC = 8:00 w La Paz), przed tymi
    transakcjami. `lead_days=0` z godziną 4 odtwarza błędne, spóźnione ustawienie.
    """
    days = pd.DatetimeIndex(official.index).sort_values()
    rate = pct_log(official.reindex(days))
    moments = (days - lead_days * DAY).tz_localize("UTC") + hour_utc * HOUR
    price = pd.Series(pct_log(known_at(p2p, moments)).to_numpy(), index=days)
    panel = pd.DataFrame({"target": rate.diff()}, index=days)
    panel["lag"] = panel["target"].shift(1)
    panel["gap"] = excess(price - rate.shift(1), LEVEL_WINDOW)
    panel["p2p_change"] = price.diff()
    panel["origin"] = ordinals(days)
    panel["resolved"] = panel["origin"] + 1
    return panel.rename_axis("date").reset_index()


def official_table(
    silver: Tables, cfg: HypothesesConfig, *, hour_utc: int | None = None, lead_days: int = 1
) -> pd.DataFrame:
    """Tabela `official`. Nowy kurs dotyczy dni od wtorku do soboty; pozostałe go powtarzają."""
    test = cfg.official
    fixings, p2p = silver["official_fixings"], silver["p2p_prices"]
    rate = fixings[(fixings["source"] == test.source) & (fixings["currency"] == test.currency)]
    offers = p2p[(p2p["platform"] == test.platform) & (p2p["fiat"] == test.currency)]
    panel = official_panel(
        rate.set_index("date")["rate"],
        offers.set_index("available_at_utc")["mid"],
        hour_utc=test.origin_hour_utc if hour_utc is None else hour_utc,
        lead_days=lead_days,
    )
    new_rate: pd.Series = panel["date"].dt.day_of_week.between(1, 5)
    return panel[new_rate & (panel["date"] >= pd.Timestamp(test.start))].reset_index(drop=True)
