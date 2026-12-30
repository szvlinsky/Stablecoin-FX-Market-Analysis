"""Sekcja 6 (H3): nocne i weekendowe ceny USDT a kursy MEP i CCL na następnej sesji."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed  # type: ignore[import-untyped]

from fxstable.features.hypotheses.inputs import usdt_prices
from fxstable.features.hypotheses.overnight import (
    follows_previous,
    overnight_panel,
    session_days,
)
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.ops import known_at, pct_log
from fxstable.features.timing import timing_profile
from fxstable.modeling.evaluation import (
    clustered_ols,
    diebold_mariano,
    r2_oos,
    recursive_forecast,
    score,
)
from fxstable.modeling.metrics import clark_west, holm
from fxstable.modeling.models import linear
from fxstable.report.explain import mean_abs_shap
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.report.rule import beats_both
from fxstable.viz import charts, theme

HOUR = pd.Timedelta(hours=1)
SECTION = "6 Argentyna"
RATES = ("MEP", "CCL")
MODELS = ("OLS", "Ridge", "XGBoost")
SERIES = {
    "argentina_mep": "MEP",
    "argentina_ccl": "CCL",
    "bluelytics_blue": "blue",
    "bluelytics_oficial": "oficjalny",
}
COLORS = {
    "USDT": theme.ROLES["stablecoin"],
    "blue": theme.ROLES["blue"],
    "MEP": theme.ROLES["mep"],
    "CCL": theme.ROLES["ccl"],
}
THREE = ["night", "gap", "lag"]  # nocny ruch USDT, luka na zamknięciu, ostatnia zmiana kursu
RESTART = pd.Timestamp("2024-01-01").toordinal()  # początek prognoz regresji z trzema cechami
AFTER_CLOSE = [1, 3, 6, 9, 12, 15, 17]  # godziny od 17:00 dnia poprzedzającego sesję
PERIODS = {
    "05.2023–12.12.2023": (None, "2023-12-12"),
    "13.12.2023–11.04.2025": ("2023-12-13", "2025-04-11"),
    "od 14.04.2025": ("2025-04-14", None),
}
EVENTS = {
    "2025-04-14": "pierwsza sesja po zniesieniu większości ograniczeń (cepo)",
    "2025-04-16": "trzecia sesja po zniesieniu ograniczeń",
    "2025-04-21": "pierwsza sesja po Wielkanocy",
    "2025-09-08": "poniedziałek po wyborach w prowincji Buenos Aires",
    "2025-09-22": "zapowiedź wsparcia ze strony Departamentu Skarbu USA",
    "2025-10-27": "poniedziałek po wyborach do Kongresu",
}
FEATURES = {  # nazwy wspólne dla MEP i CCL
    "night": "nocna zmiana ceny USDT",
    "gap": "luka między USDT a kursem",
    "lag": "ostatnia zmiana kursu",
    "momentum_5": "zmiana kursu z 5 sesji",
    "volatility_10": "zmienność kursu z 10 sesji",
    "official_5": "zmiana kursu oficjalnego z 5 sesji",
    "spread_ccl": "odchylenie drugiego kursu (CCL lub MEP)",
    "spread_mep": "odchylenie drugiego kursu (CCL lub MEP)",
    "spread_blue": "odchylenie kursu blue",
    "spread_official": "odchylenie kursu oficjalnego",
}
FROM_USDT = [FEATURES["night"], FEATURES["gap"]]  # to dodaje model B
NIGHTS = {(0.0, 0.5): "poniżej 0,5%", (0.5, 1.0): "0,5–1%", (1.0, np.inf): "co najmniej 1%"}
REGION = {"BRL": "night_brl", "MXN": "night_mxn"}  # nocne ruchy USDT w walutach regionu
OPEN_MARKETS = ("BRL", "MXN", "PLN", "ZAR", "KRW", "IDR", "TRY")


class Market:
    """Notowania z Argentyny: kursy dzienne, dni sesyjne i godzinowe ceny USDT."""

    def __init__(self, data: Inputs) -> None:
        cfg = data.settings.hypotheses.overnight
        reference = data.silver["reference_daily"]
        quotes = reference[reference["name"].isin(SERIES)]
        quotes = quotes.pivot(index="date", columns="name", values="value").rename(columns=SERIES)
        self.quotes = quotes[quotes.index >= pd.Timestamp(cfg.start)]
        self.holidays = cfg.holidays
        self.prices = usdt_prices(data.silver, "ARS", "crypto_hourly", "binance")
        self.start = data.experiment("overnight").test_start.toordinal()

    def daily(self, rate: str) -> pd.DataFrame:
        """Kursy i cena USDT z zamknięcia w dniach sesyjnych kursu `rate`."""
        days = session_days(self.quotes[rate], self.holidays)
        at_close = known_at(self.prices, days.tz_localize("UTC") + 20 * HOUR)
        return self.quotes.reindex(days).assign(USDT=at_close.to_numpy())


def three_feature_forecast(
    market: Market, rate: str, timing: Mapping[str, int], prices: pd.Series | None = None
) -> pd.DataFrame:
    """Prognozy OLS z trzema cechami od 2024 r.; `timing` zmienia godziny (prognozy, zamknięcia)."""
    used = market.prices if prices is None else prices
    panel = overnight_panel(market.quotes[rate], used, market.holidays, **timing)
    panel = panel.dropna(subset=["target", *THREE]).reset_index(drop=True)
    panel["rw"], panel["month"] = 0.0, panel["date"].dt.to_period("M").astype(str)
    panel["forecast"] = recursive_forecast(
        panel, "target", THREE, linear, start=RESTART, min_train=100
    )
    return panel[panel["origin"] >= RESTART]


def _many(market: Market, cases: list[tuple[str, dict[str, int]]]) -> list[pd.DataFrame]:
    """Warianty godzin liczone równolegle; kolejność wyników = kolejność `cases`."""
    done = Parallel(n_jobs=8)(
        delayed(three_feature_forecast)(market, rate, timing) for rate, timing in cases
    )
    return list(done)


def _test_r2(frame: pd.DataFrame, start: int) -> float:
    used = frame[frame["origin"] >= start]
    return r2_oos(used["target"], used["rw"], used["forecast"])


def _prices_of_dollar(market: Market, out: Output) -> None:
    daily = market.daily("MEP")
    premium = pd.DataFrame(
        {
            name: 100 * (daily[name] / daily["oficjalny"] - 1)
            for name in ("CCL", "MEP", "blue", "USDT")
        }
    )
    out.figure(
        "6_1_kursy_rownolegle",
        charts.lines(
            premium,
            title="Rynkowe ceny dolara w Argentynie",
            subtitle="Odchylenie od kursu oficjalnego, dni sesyjne",
            source="Binance, argentinadatos, Bluelytics; opracowanie własne.",
            colors=COLORS,
            unit="%",
            zero=True,
            events={"2023-12-13": "dewaluacja", "2025-04-14": "koniec cepo"},
        ),
    )
    order = ["USDT", "CCL", "blue", "MEP"]
    rows = []
    for label, (first, last) in PERIODS.items():
        part = premium.loc[slice(first, last), order]
        rows.append({"Okres": label, "Sesje": len(part), **part.median().to_dict()})
    medians = pd.DataFrame(rows)
    out.table("6_1_odchylenia", medians, digits=1)

    offsets = list(range(31))
    profile = pd.DataFrame(
        {
            name: timing_profile(market.daily(name)[name][:"2024-12-31"], market.prices, offsets)
            for name in ("MEP", "CCL", "blue")
        }
    )
    earliest, latest = medians.iloc[0], medians.iloc[2]
    out.quote(
        SECTION,
        {
            "odchylenie przed dewaluacją, najniższe (%)": (earliest[order].min(), 0),
            "odchylenie przed dewaluacją, najwyższe (%)": (earliest[order].max(), 0),
            **{f"mediana {name} po cepo (%)": (latest[name], 1) for name in ("USDT", "CCL", "MEP")},
            **{f"godzina {name} (UTC)": (profile[name].idxmax(), 0) for name in profile},
            "zgodność MEP": (profile["MEP"].max(), 2),
            "zgodność CCL": (profile["CCL"].max(), 2),
        },
    )


def _election_weekend(market: Market, out: Output) -> None:
    """Wybory do Kongresu 26.10.2025: USDT notowany całą dobę, MEP dopiero w poniedziałek."""
    hours = pd.date_range("2025-10-24 09:00", "2025-10-28 09:00", freq="h")
    mep = market.quotes["MEP"].dropna()
    closes = mep.set_axis(mep.index + 17 * HOUR)
    moments = (hours + 3 * HOUR).tz_localize("UTC")
    weekend = pd.DataFrame(
        {
            "MEP": closes.reindex(closes.index.union(hours)).ffill().reindex(hours).to_numpy(),
            "USDT": known_at(market.prices, moments).to_numpy(),
        },
        index=hours,
    )
    out.figure(
        "6_3_wybory",
        charts.lines(
            weekend,
            title="Cena USDT i kurs MEP wokół wyborów z 26 października 2025 r.",
            subtitle="Pesos za dolara, czas w Buenos Aires; MEP = ostatnie znane zamknięcie",
            source="Binance, argentinadatos; opracowanie własne.",
            colors=COLORS,
            events={"2025-10-26 18:00": "koniec głosowania", "2025-10-27 10:30": "otwarcie giełdy"},
        ),
    )
    friday, monday = (pd.Timestamp(day) for day in ("2025-10-24", "2025-10-27"))
    usdt = weekend["USDT"]
    fall = 100 * (1 - usdt[monday + 10 * HOUR] / usdt[friday + 17 * HOUR])
    out.quote(
        SECTION,
        {
            "wybory: spadek USDT (%)": (fall, 1),
            "wybory: spadek MEP (%)": (100 * (1 - mep[monday] / mep[friday]), 1),
        },
    )


def overnight_forecasts(data: Inputs) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    """Kurs -> (panel z prognozami `overnight`, cechy modelu B)."""
    table, found = data.hypothesis("overnight"), {}
    for rate in RATES:
        panel = table[table["rate"] == rate.lower()].dropna(subset=["target", *THREE])
        panel = panel.reset_index(drop=True).assign(rw=0.0)
        panel["currency"] = data.settings.hypotheses.overnight.currency
        panel["month"] = panel["date"].dt.to_period("M").astype(str)
        columns = [c for c in TABLES["overnight"].columns("B") if panel[c].notna().any()]
        found[rate] = (data.with_forecasts(panel, "overnight", 1, rate.lower()), columns)
    return found


def _main(data: Inputs, panels: Mapping[str, tuple[pd.DataFrame, list[str]]]) -> pd.DataFrame:
    saved = data.measures("overnight").set_index(["task", "model"]).to_dict("index")
    both = {
        (rate, model): beats_both(panel, f"{model}_A", f"{model}_B", horizon=1)
        for rate, (panel, _) in panels.items()
        for model in MODELS
    }
    corrected = holm(pd.Series({key: found["p_cw"] for key, found in both.items()}))
    rows = []
    for rate, (panel, _) in panels.items():
        test = panel.dropna(subset=["OLS_B"])
        for model in MODELS:
            row = saved[(rate.lower(), model)]
            hits = np.sign(test[f"{model}_B"]) == np.sign(test["target"])
            low, high = (theme.number(row[name]) for name in ("r2_b_low", "r2_b_high"))
            rows.append(
                {
                    "Kurs": rate,
                    "Model": model,
                    "R² A": row["r2_a"],
                    "R² B": row["r2_b"],
                    "90% przedział B": f"{low} do {high}",
                    "p DM (B a błądzenie losowe)": row["p_dm_b_vs_rw"],
                    "p DM (B a A)": row["p_dm_b_vs_a"],
                    "p CW (B a A)": row["p_cw"],
                    "p CW po korekcie Holma": row["p_cw_holm"],
                    "p DM (B a oba)": both[rate, model]["p_dm"],
                    "p CW (B a oba)": both[rate, model]["p_cw"],
                    "p CW (B a oba) po korekcie Holma": corrected[rate, model],
                    "Trafny kierunek B (%)": 100 * hits.mean(),
                    "Sesje": row["n"],
                }
            )
    return pd.DataFrame(rows)


def _importance(data: Inputs, panels: Mapping[str, tuple[pd.DataFrame, list[str]]]) -> pd.DataFrame:
    """Udział każdej cechy w średniej |SHAP| modelu XGBoost B w okresie testowym (%)."""
    shares = {}
    for rate in RATES:
        panel, columns = panels[rate]
        blocks = data.chosen("overnight", 1, rate.lower(), "XGBoost", "B")
        values = mean_abs_shap(panel, columns, blocks).rename(index=FEATURES)
        shares[rate] = 100 * values / values.sum()
    return pd.DataFrame(shares).sort_values("MEP", ascending=False)


def _main_results(data: Inputs, market: Market, out: Output) -> None:
    panels = overnight_forecasts(data)
    main = _main(data, panels)
    three = {str(c): 3 for c in main if str(c).startswith("p ")}
    out.table("6_2_wynik_glowny", main, digits={**three, "Trafny kierunek B (%)": 1})
    importance = _importance(data, panels)
    out.figure(
        "6_2_shap",
        charts.bars(
            importance,
            title="Udział cech w wartościach SHAP: Argentyna",
            subtitle="XGBoost, model B, następna sesja, okres testowy, %",
            source="opracowanie własne.",
            colors=[
                theme.ROLES["model_b" if name in FROM_USDT else "model_a"]
                for name in importance.index
            ],
            unit="%",
        ),
    )
    panel, _ = panels["MEP"]
    best = main[main["Model"] == "OLS"].set_index("Kurs")
    test = panel[panel["origin"] >= market.start]
    spread = test.groupby(test["date"].dt.year)["target"].std()
    out.quote(
        SECTION,
        {
            "model A, najniższe R²": (main["R² A"].min(), 2),
            "model A, najwyższe R²": (main["R² A"].max(), 2),
            "sesje w teście": (len(test), 0),
            **{f"{rate}, OLS B, R²": (best.loc[rate, "R² B"], 2) for rate in RATES},
            **{f"{rate}, {name}": (best.loc[rate, name], 3) for name in three for rate in RATES},
            **{f"zmienność MEP w {year} r. (%)": (spread[year], 2) for year in spread.index},
            **{
                f"{rate}, SHAP: {name} (%)": (importance.loc[name, rate], 1)
                for rate in RATES
                for name in importance.index
            },
            **{
                f"{rate}, SHAP: cechy z USDT (%)": (importance.loc[FROM_USDT, rate].sum(), 1)
                for rate in RATES
            },
        },
    )


def _hour_of_forecast(market: Market, out: Output) -> None:
    # 17:00 w Buenos Aires to 4 godziny przed północą UTC
    cases = [(rate, {"origin_hour_utc": after - 4}) for rate in RATES for after in AFTER_CLOSE]
    values = [_test_r2(frame, market.start) for frame in _many(market, cases)]
    size = len(AFTER_CLOSE)
    by_hour = pd.DataFrame(
        {rate: values[i * size : (i + 1) * size] for i, rate in enumerate(RATES)},
        index=pd.Index(AFTER_CLOSE),
    )
    out.figure(
        "6_5_godzina_prognozy",
        charts.curve(
            by_hour,
            title="Dokładność zależnie od godziny wydania prognozy",
            subtitle="R² poza próbą, OLS z trzema cechami",
            source="opracowanie własne.",
            colors=COLORS,
            xlabel="Godziny od 17:00 dnia poprzedzającego sesję (9 = 2:00 w nocy, 17 = 10:00 rano)",
            digits=2,
        ),
    )
    out.quote(
        SECTION,
        {
            f"prognoza {rate} z {(17 + after) % 24}:00": (by_hour.loc[after, rate], 2)
            for rate in RATES
            for after in (1, 9, 17)
        },
    )


def _hour_of_quote(market: Market, out: Output) -> None:
    """Godziny notowania nie podaje żadne źródło, więc wynik musi znieść inne założenie."""
    rates, closes = (*RATES, "blue"), list(range(15, 24))
    frames = _many(market, [(rate, {"close_hour_utc": h}) for rate in rates for h in closes])
    values = np.reshape([_test_r2(frame, market.start) for frame in frames], (3, len(closes)))
    table = pd.DataFrame(values, index=pd.Index(rates, name="Kurs"), columns=closes)
    out.table("6_6_godzina_notowania", table.add_suffix(":00").reset_index())
    for rate in rates:
        near = table.loc[rate, 17:]
        numbers = {"najniższe": near.min(), "najwyższe": near.max()}
        out.quote(SECTION, {f"{rate}, {k} R² 17–23 UTC": (v, 2) for k, v in numbers.items()})
    out.quote(SECTION, {f"blue, {h}:00": (table.loc["blue", h], 2) for h in (15, 20)})


def _when_it_helps(data: Inputs, market: Market, out: Output) -> None:
    bitso = usdt_prices(data.silver, "ARS", "crypto_hourly", "bitso")
    rows: list[dict[str, Any]] = []
    best_days = pd.DataFrame()
    for rate in RATES:
        plain = three_feature_forecast(market, rate, {})
        other = three_feature_forecast(market, rate, {}, bitso)
        dev, test = (plain[plain["origin"] < market.start], plain[plain["origin"] >= market.start])
        gain = test["target"] ** 2 - (test["target"] - test["forecast"]) ** 2
        top = gain.nlargest(5).index
        if rate == "MEP":
            best_days = test.loc[top].sort_values("date")
        size, years = test["target"].abs(), test["date"].dt.year
        first, last = years.min(), years.max()
        groups = {
            f"{first}–{last} (test)": test,
            "2024 (przed testem)": dev,
            "2024, po weekendzie lub święcie": dev[dev["nights"] > 1],
            "2024, po jednej nocy": dev[dev["nights"] == 1],
            **{str(year): test[years == year] for year in range(first, last + 1)},
            "po weekendzie lub święcie": test[test["nights"] > 1],
            "po jednej nocy": test[test["nights"] == 1],
            "bez 5 najlepszych dni": test.drop(top),
            "bez 5% największych ruchów": test[size <= size.quantile(0.95)],
            "cena USDT z giełdy Bitso": other[other["origin"] >= market.start],
        }
        for label, group in groups.items():
            measures = score(group, "target", "rw", "forecast", horizon=1, cluster="month")
            rows.append({"Próba": label, "Kurs": rate, "Sesje": len(group), **measures})
    when = pd.DataFrame(rows)
    parts = {rate: when[when["Kurs"] == rate].set_index("Próba") for rate in RATES}
    shown = pd.DataFrame(index=parts["MEP"].index)
    for rate, part in parts.items():
        names = {"Sesje": f"Sesje {rate}", "r2_oos": f"R² {rate}", "p": f"p {rate}"}
        shown = shown.join(part[list(names)].rename(columns=names))
    out.table("6_3_kiedy_pomaga", shown.reset_index(), digits={"p MEP": 3, "p CCL": 3})

    events = best_days["date"].dt.strftime("%Y-%m-%d").map(EVENTS).fillna("–")
    top_days = pd.DataFrame(
        {
            "Sesja": best_days["date"].dt.strftime("%d.%m.%Y"),
            "Rzeczywista zmiana MEP (%)": best_days["target"],
            "Prognoza (%)": best_days["forecast"],
            "Zdarzenie": events,
        }
    )
    out.table("6_4_najlepsze_dni", top_days, digits=1)

    out.quote(
        SECTION,
        {
            f"{label}, {rate}": (shown.loc[label, f"R² {rate}"], 2)
            for label in shown.index
            for rate in RATES
        },
    )
    out.quote(SECTION, {"najlepsze sesje z opisanym zdarzeniem": ((events != "–").sum(), 0)})


def _size_of_night(market: Market, out: Output) -> None:
    """Wielkość nocnej zmiany ceny USDT jest znana przed prognozą, a wielkość zmiany kursu nie."""
    rows: list[dict[str, Any]] = []
    last: dict[str, tuple[Any, int]] = {}
    for rate in RATES:
        table = three_feature_forecast(market, rate, {})
        size, test = table["night"].abs(), table["origin"] >= market.start
        for label, part in {"2024 (przed testem)": ~test, "od 2025 r. (test)": test}.items():
            for (low, high), name in NIGHTS.items():
                group = table[part & (size >= low) & (size < high)]
                hits = np.sign(group["night"]) == np.sign(group["target"])
                rows.append(
                    {
                        "Kurs": rate,
                        "Próba": label,
                        "Nocna zmiana ceny USDT": name,
                        "Sesje": len(group),
                        "R²": r2_oos(group["target"], group["rw"], group["forecast"]),
                        "Zgodny kierunek (%)": 100 * hits.mean(),
                    }
                )
        years = table["date"].dt.year
        for year in (2025, 2026):
            group = table[years == year]
            slope = np.polyfit(group["night"], group["target"], 1)[0] if len(group) > 2 else np.nan
            last |= {
                f"{rate}, reakcja na nocną zmianę w {year} r.": (slope, 2),
                f"{rate}, noce poniżej 0,5% w {year} r.": ((size[years == year] < 0.5).sum(), 0),
                f"{rate}, sesje w {year} r.": (len(group), 0),
            }
    table = pd.DataFrame(rows)
    out.table("6_9_wielkosc_nocy", table, digits={"Zgodny kierunek (%)": 0})
    of_test = table[table["Próba"] == "od 2025 r. (test)"]
    for _, row in of_test.iterrows():
        last[f"{row['Kurs']}, nocna zmiana {row['Nocna zmiana ceny USDT']}, R²"] = (row["R²"], 2)
    out.quote(SECTION, last)


def _beyond_the_region(data: Inputs, market: Market, out: Output) -> None:
    """Czy USDT/ARS wnosi więcej niż nocny ruch dolara w Brazylii i Meksyku (te same godziny)."""
    cfg = data.settings.hypotheses.overnight
    rows = []
    for rate in RATES:
        panel = overnight_panel(market.quotes[rate], market.prices, market.holidays)
        days = pd.DatetimeIndex(panel["date"]).tz_localize("UTC")
        close, morning = (
            days[:-1] + cfg.close_hour_utc * HOUR,
            days[1:] + cfg.origin_hour_utc * HOUR,
        )
        for currency, name in REGION.items():
            prices = usdt_prices(data.silver, currency, "crypto_hourly")
            before, after = (
                pct_log(known_at(prices, at, 4 * HOUR)).to_numpy() for at in (close, morning)
            )
            panel[name] = np.r_[np.nan, after - before]
        panel = panel.dropna(subset=["target", *THREE, *REGION.values()]).reset_index(drop=True)
        for label, base in {
            "ostatnia zmiana kursu": ["lag"],
            "ostatnia zmiana kursu oraz BRL i MXN": ["lag", *REGION.values()],
        }.items():
            first, second = (
                recursive_forecast(panel, "target", names, linear, start=RESTART, min_train=100)
                for names in (base, [*base, "night", "gap"])
            )
            test = panel["origin"] >= market.start
            y, dates = panel.loc[test, "target"], panel.loc[test, "origin"]
            first, second = first[test], second[test]
            rows.append(
                {
                    "Kurs": rate,
                    "Zmienne modelu A": label,
                    "R² A": r2_oos(y, 0 * y, first),
                    "R² B": r2_oos(y, 0 * y, second),
                    "p DM (B a A)": diebold_mariano(y, first, second, dates, horizon=1)[1],
                    "p CW (B a A)": clark_west(y, first, second, dates, horizon=1)[1],
                    "Sesje": len(y),
                }
            )
    table = pd.DataFrame(rows)
    out.table("6_8_kontrola_regionu", table, digits={"p DM (B a A)": 3, "p CW (B a A)": 3})
    controlled = table[table["Zmienne modelu A"].str.contains("BRL")].set_index("Kurs")
    out.quote(
        SECTION,
        {
            f"{rate}, z BRL i MXN, {name}": (controlled.loc[rate, name], 3 if "p " in name else 2)
            for rate in RATES
            for name in ("R² A", "R² B", "p DM (B a A)", "p CW (B a A)")
        },
    )


def _who_adjusts(market: Market, out: Output) -> None:
    """Czy lukę między USDT a kursem lokalnym zamyka następna zmiana kursu, czy USDT."""
    rows = []
    for rate in RATES:
        level = market.daily(rate).apply(pct_log)
        days = pd.DatetimeIndex(level.index)
        change = level.diff()[follows_previous(days, market.holidays)].reindex(days)
        gap = level["USDT"] - level[rate]
        frame = pd.DataFrame(
            {
                "gap": gap - gap.rolling(60, min_periods=30).mean(),
                "usdt": level["USDT"].diff(),
                "local": level[rate].diff(),
                "usdt_next": change["USDT"].shift(-1),
                "local_next": change[rate].shift(-1),
                "month": days.to_period("M").astype(str),
            }
        ).dropna()
        late = frame.index >= pd.Timestamp("2025-04-14")
        for label, part in {"do 11.04.2025": frame[~late], "od 14.04.2025": frame[late]}.items():
            for target, side in {"local_next": rate, "usdt_next": "USDT"}.items():
                fit = clustered_ols(part, target, ["gap", "usdt", "local"], "month").loc["gap"]
                rows.append(
                    {
                        "Para": f"USDT i {rate}",
                        "Okres": label,
                        "Zmienia się": side,
                        "Reakcja na lukę": fit["beta"],
                        "Błąd std.": fit["se"],
                        "p": fit["p"],
                        "Sesje": fit["n"],
                    }
                )
    table = pd.DataFrame(rows).astype({"Sesje": int})
    out.table("6_5_kto_sie_dostosowuje", table, digits={"p": 3})
    of_usdt = table[table["Zmienia się"] == "USDT"]["p"]
    local = table[table["Zmienia się"] != "USDT"]
    labels = local["Zmienia się"] + " " + local["Okres"]
    out.quote(
        SECTION,
        {
            "USDT, najniższe p": (of_usdt.min(), 3),
            "USDT, najwyższe p": (of_usdt.max(), 3),
            **{f"{n}, p": (p, 3) for n, p in zip(labels, local["p"], strict=True)},
            **{
                f"{n}, reakcja": (b, 2)
                for n, b in zip(labels, local["Reakcja na lukę"], strict=True)
            },
        },
    )


def weekends(data: Inputs) -> pd.DataFrame:
    """Rynki otwarte: ruch USDT w piątek po fixingu EBC i w weekend a poniedziałkowy fixing."""
    fixings, parts = data.silver["official_fixings"], []
    for currency in OPEN_MARKETS:
        prices = usdt_prices(data.silver, currency, "crypto_hourly")
        rate = fixings[(fixings["source"] == "ecb") & (fixings["currency"] == currency)]
        rate = rate.sort_values("date").reset_index(drop=True)
        rate["next"], rate["break"] = rate["rate"].shift(-1), rate["date"].shift(-1) - rate["date"]
        friday = (rate["date"].dt.day_of_week == 4) & (rate["break"] == pd.Timedelta(days=3))
        rate = rate[friday & (rate["quoted_to_utc"] >= prices.index[0])]
        days = pd.DatetimeIndex(rate["date"])
        closing = days.tz_localize("UTC") + 21 * HOUR
        fixing, start, end = (
            pct_log(known_at(prices, moment, 3 * HOUR)).to_numpy()
            for moment in (pd.DatetimeIndex(rate["quoted_to_utc"]), closing, closing + 47 * HOUR)
        )
        parts.append(
            pd.DataFrame(
                {
                    "currency": currency,
                    "date": days,
                    "target": pct_log(rate["next"] / rate["rate"]).to_numpy(),
                    "friday": start - fixing,
                    "weekend": end - start,
                    "origin": [day.toordinal() + 2 for day in days],
                }
            )
        )
    weeks = pd.concat(parts, ignore_index=True).dropna()
    usual = (weeks[["friday", "weekend"]].abs() < 15).all(axis=1)  # bez błędnych transakcji
    weeks = weeks[usual].reset_index(drop=True)
    month = weeks["date"].dt.to_period("M").astype(str)
    return weeks.assign(resolved=weeks["origin"] + 1, rw=0.0, month=month)


def weekend_forecasts(weeks: pd.DataFrame) -> pd.DataFrame:
    """Prognozy poniedziałkowego fixingu bez weekendowej zmiany ceny USDT (A) i z nią (B)."""
    done = weeks.copy()
    for version, used in {"A": ["friday"], "B": ["friday", "weekend"]}.items():
        done[version] = recursive_forecast(
            done, "target", used, linear, start=RESTART, min_train=40
        )
    return done.dropna(subset=["B"])


def _open_markets(data: Inputs, out: Output) -> None:
    weeks = weekends(data)
    groups = {currency: weeks[weeks["currency"] == currency] for currency in OPEN_MARKETS}
    groups["razem bez TRY"] = weeks[weeks["currency"] != "TRY"]
    rows = []
    for label, part in groups.items():
        group = part.sort_values(["origin", "currency"]).reset_index(drop=True)
        fit = clustered_ols(group, "target", ["friday", "weekend"], "month")
        test = weekend_forecasts(group)
        y, rw = test["target"], test["rw"]
        rows.append(
            {
                "Waluta": label,
                "Weekendy": len(group),
                "β: piątek po fixingu": fit.loc["friday", "beta"],
                "β: weekend": fit.loc["weekend", "beta"],
                "p (weekend)": fit.loc["weekend", "p"],
                "R² A": r2_oos(y, rw, test["A"]),
                "R² B": r2_oos(y, rw, test["B"]),
                "p CW (B a A)": clark_west(y, test["A"], test["B"], test["origin"], horizon=1)[1],
                "Weekendy w teście": len(test),
            }
        )
    table = pd.DataFrame(rows)
    out.table("6_7_weekend_rynki_otwarte", table, digits={"p (weekend)": 3, "p CW (B a A)": 3})
    indexed = table.set_index("Waluta")
    pooled, lira = indexed.loc["razem bez TRY"], indexed.loc["TRY"]
    out.quote(
        SECTION,
        {
            "piątek, najmniej": (table["β: piątek po fixingu"].min(), 2),
            "piątek, najwięcej": (table["β: piątek po fixingu"].max(), 2),
            "weekend razem, β": (pooled["β: weekend"], 2),
            "weekend razem, p": (pooled["p (weekend)"], 3),
            "weekend razem, R² A": (pooled["R² A"], 3),
            "weekend razem, R² B": (pooled["R² B"], 3),
            "weekend TRY, β": (lira["β: weekend"], 2),
            "weekend TRY, p": (lira["p (weekend)"], 3),
        },
    )


def build(data: Inputs, out: Output) -> None:
    theme.use()
    market = Market(data)
    _prices_of_dollar(market, out)
    _election_weekend(market, out)
    _main_results(data, market, out)
    _hour_of_forecast(market, out)
    _hour_of_quote(market, out)
    _when_it_helps(data, market, out)
    _size_of_night(market, out)
    _beyond_the_region(data, market, out)
    _who_adjusts(market, out)
    _open_markets(data, out)
