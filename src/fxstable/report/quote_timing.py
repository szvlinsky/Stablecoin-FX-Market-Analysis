"""Sekcja 2 (H1): premia połączona po dacie a premia z chwili kwotowania kursu."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from fxstable.features.hypotheses.inputs import usdt_prices
from fxstable.features.ops import excess, known_at, pct_log
from fxstable.modeling.evaluation import r2_oos, recursive_forecast
from fxstable.modeling.metrics import clark_west, holm
from fxstable.modeling.models import linear
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.viz import charts, theme

HOUR = pd.Timedelta(hours=1)
START = pd.Timestamp("2024-07-01").toordinal()
SOURCES = {"yahoo": "Yahoo Finance", "ecb": "EBC", "ptax": "PTAX", "trm": "TRM", "nbp": "NBP"}
ORDER = ["MXN", "BRL", "PLN", "COP", "ZAR", "TRY", "IDR", "KRW"]
LIQUID = ["BRL", "MXN", "PLN"]
AFTER_FIXING = 14  # godziny od kursu EBC do ceny USDT
PUBLISHED = {"MXN": 0.48, "BRL": 0.81, "TRY": 1.08, "COP": 1.49, "ZAR": 2.05}  # Aldasoro i in.

BY_DATE, TOGETHER = "Korelacja: ta sama data", "Korelacja: ta sama chwila"
OUT_DATE, OUT_TOGETHER = "R² poza próbą: ta sama data", "R² poza próbą: ta sama chwila"
FORMULA, MEASURED = "R² ze wzoru", "R² zmierzone"
P_VALUE, CLOCK_SHARE = "p (CW): ta sama chwila", "Udział zegara w wariancji premii (%)"

# Nazwa, początek i koniec ustalania kursu (godziny UTC, czas zimowy), odstęp do końca doby.
TIMELINE = [
    ("Yahoo Finance", 0.0, 0.0, "24 godziny"),
    ("NBP, tabela A", 10.0, 10.0, "14 godzin"),
    ("EBC", 13 + 1 / 6, 13 + 1 / 6, "11 godzin"),
    ("PTAX (Brazylia)", 13.0, 16 + 1 / 6, "od 8 do 11 godzin"),
    ("TRM (Kolumbia)", 12.5, 18.0, "od 6 do 11,5 godziny"),
]


def _forecast(frame: pd.DataFrame, column: str) -> pd.Series:
    return recursive_forecast(
        frame, "target", [column], linear, start=START, min_train=150, refit_every=21
    ).dropna()


def comparison(frame: pd.DataFrame) -> dict[str, float]:
    """Ta sama premia połączona po dacie i zmierzona w chwili kwotowania, na tych samych dniach."""
    used = frame[frame["usable"]].dropna(subset=["excess_by_date", "excess_in_window", "target"])
    used = used.astype({"resolved": int})
    mixed, aligned, move = used["excess_by_date"], used["excess_in_window"], used["target"]
    by_date, together = (_forecast(used, name) for name in ("excess_by_date", "excess_in_window"))
    test = used.loc[together.index]
    return {
        "Dni": len(used),
        BY_DATE: mixed.corr(move),
        TOGETHER: aligned.corr(move),
        FORMULA: move.var() / (move.var() + aligned.var()),
        MEASURED: mixed.corr(move) ** 2,
        OUT_DATE: r2_oos(used.loc[by_date.index, "target"], 0 * by_date, by_date),
        OUT_TOGETHER: r2_oos(test["target"], 0 * together, together),
        P_VALUE: clark_west(test["target"], 0 * together, together, test["origin"], horizon=1)[1],
        CLOCK_SHARE: 100 * (1 - aligned.var() / mixed.var()),
    }


def hour_curves(data: Inputs, clock: pd.DataFrame) -> pd.DataFrame:
    """Korelacja premii z następną zmianą kursu zależnie od godziny pobrania ceny USDT."""
    curves = {}
    for currency in [*LIQUID, "TRY"]:
        prices = usdt_prices(data.silver, currency, "crypto_hourly")
        part = clock[(clock["currency"] == currency) & (clock["source"] == "yahoo")]
        part = part[part["quoted_from_utc"] >= prices.index[0] + 30 * 24 * HOUR]
        quoted, usable = pd.DatetimeIndex(part["quoted_from_utc"]), part["usable"]
        column = {}
        for hours in range(-12, 25):
            usdt = known_at(prices, quoted + hours * HOUR, 3 * HOUR).to_numpy()
            premium = pct_log(pd.Series(usdt / part["rate"].to_numpy(), index=part.index))
            column[hours] = excess(premium, 21)[usable].corr(part.loc[usable, "target"])
        curves[currency] = column
    return pd.DataFrame(curves)


def partial_correlation(first: pd.Series, second: pd.Series, given: pd.Series) -> float:
    """Korelacja dwóch zmiennych po usunięciu z obu liniowego wpływu trzeciej."""
    a, b, c = first.corr(second), first.corr(given), second.corr(given)
    return float((a - b * c) / np.sqrt((1 - b**2) * (1 - c**2)))


def _known_to_the_market(data: Inputs, clock: pd.DataFrame) -> pd.DataFrame:
    """Czy ruch USDT po kursie EBC mówi więcej niż ruch działającego wtedy rynku walutowego.

    Tylko notowania od poniedziałku do czwartku, bo po piątkowym rynek się zamyka.
    """
    bars, rows = data.processed("fx_hourly"), {}
    for currency in LIQUID:
        part = clock[(clock["currency"] == currency) & (clock["source"] == "ecb")]
        weekday = part["date"].dt.day_of_week < 4
        part = part[part["usable"] & weekday & (part["origin"] >= START)]
        fixing = pd.DatetimeIndex(part["quoted_to_utc"])
        market = bars[bars["pair"] == f"USD{currency}"].set_index("available_at_utc")["close"]
        moves = {"target": part["target"].reset_index(drop=True)}
        for name, prices in {
            "usdt": usdt_prices(data.silver, currency, "crypto_hourly"),
            "market": market.sort_index(),
        }.items():
            before, after = (
                pct_log(known_at(prices, fixing + hours * HOUR, 3 * HOUR)).reset_index(drop=True)
                for hours in (0, AFTER_FIXING)
            )
            moves[name] = after - before
        used = pd.DataFrame(moves).dropna()
        used = used[used["usdt"].abs() < 8]  # bez błędnych transakcji
        rows[currency] = {
            "Dni": len(used),
            "Korelacja z następną zmianą kursu": used["usdt"].corr(used["target"]),
            "Po odjęciu ruchu rynku walutowego": partial_correlation(
                used["usdt"], used["target"], used["market"]
            ),
        }
    return pd.DataFrame(rows).T.astype({"Dni": int})


def timeline() -> Figure:
    """Schemat: o której godzinie powstają kursy, a o której cena USDT z tą samą datą."""
    fig, ax = theme.figure(2.5)
    blue, orange = theme.ROLES["aligned"], theme.ROLES["naive"]
    for row, (_, start, end, gap) in enumerate(TIMELINE):
        ax.plot([end, 24], [-row] * 2, color=orange, lw=6, alpha=0.35, solid_capstyle="butt")
        if end > start:
            ax.plot([start, end], [-row] * 2, color=blue, lw=6, solid_capstyle="butt", zorder=3)
        else:
            style = {"color": blue, "edgecolor": "white", "linewidth": 1.2, "clip_on": False}
            ax.scatter([start], [-row], s=52, zorder=4, **style)
        ax.text((end + 24) / 2, 0.2 - row, gap, ha="center", va="bottom", fontsize=8.5)
    bottom = 0.45 - len(TIMELINE)
    ax.plot([24, 24], [bottom, 0.55], color=theme.INK, lw=1.4, zorder=5)
    ax.text(24.15, 0.68, "cena USDT z tą samą datą", ha="right", va="bottom", fontsize=8.5)
    ax.set_yticks([-row for row in range(len(TIMELINE))], [name for name, *_ in TIMELINE])
    ax.tick_params(axis="y", labelcolor=theme.INK)
    ax.set_xticks(range(0, 25, 3), [f"{hour % 24}:00" for hour in range(0, 25, 3)])
    ax.grid(axis="x", color=theme.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.4, 24.6)
    ax.set_ylim(bottom, 1.15)
    ax.set_xlabel("Godzina UTC w dniu kwotowania")
    return fig  # type: ignore[no-any-return]


def _levels(clock: pd.DataFrame) -> pd.DataFrame:
    """Średnia bezwzględna premia w okresie badania BIS (Aldasoro i in., 2026)."""
    rows = {}
    for currency, value in PUBLISHED.items():
        part = clock[(clock["currency"] == currency) & (clock["source"] == "yahoo")]
        part = part[part["usable"] & part["date"].between("2021-01-01", "2025-11-30")]
        part = part.dropna(subset=["premium_by_date", "premium_in_window"])
        rows[currency] = {
            "Dni": len(part),
            "Ta sama data": part["premium_by_date"].abs().mean(),
            "Ta sama chwila": part["premium_in_window"].abs().mean(),
            "Aldasoro i in. (2026)": value,
        }
    return pd.DataFrame(rows).T.astype({"Dni": int})


def _lira_mean(clock: pd.DataFrame) -> float:
    """R² samej średniej dla TRY wobec EBC: ile daje trend, bez żadnej premii."""
    lira = clock[(clock["currency"] == "TRY") & (clock["source"] == "ecb") & clock["usable"]]
    lira = lira.dropna(subset=["excess_in_window", "excess_by_date", "target"])
    lira = lira.astype({"resolved": int}).assign(constant=0.0)
    mean_only = _forecast(lira, "constant")
    return r2_oos(lira.loc[mean_only.index, "target"], 0 * mean_only, mean_only)


def build(data: Inputs, out: Output) -> None:
    theme.use()
    clock = data.hypothesis("clock")
    parts = clock.groupby(["currency", "source"], sort=False)
    results = pd.DataFrame({key: comparison(part) for key, part in parts}).T.astype({"Dni": int})

    out.figure("0_os_czasu", timeline())
    yahoo = results.xs("yahoo", level=1).loc[ORDER]
    shown = yahoo.drop(columns=CLOCK_SHARE).rename_axis("Waluta").reset_index()
    out.table("2_1_yahoo", shown, digits={P_VALUE: 3})

    fixing = results.drop(index="yahoo", level=1)
    official = fixing.loc[[key for name in ORDER for key in fixing.index if key[0] == name]]
    labels = [f"{currency}, {SOURCES[source]}" for currency, source in official.index]
    official = official.set_index(pd.Index(labels, name="Waluta i źródło kursu"))
    out.table("2_2_kursy_oficjalne", official.reset_index(), digits={P_VALUE: 3, CLOCK_SHARE: 0})
    out.figure(
        "2_1_kursy_oficjalne",
        charts.dumbbell(
            official,
            BY_DATE,
            TOGETHER,
            title="Premia USDT a następna zmiana kursu oficjalnego",
            subtitle="Korelacja zależnie od godziny, z której pochodzi cena USDT",
            source="opracowanie własne; giełdy przez ccxt, EBC, NBP, Banco Central do Brasil, "
            "Superintendencia Financiera de Colombia.",
            names=("cena USDT z końca doby UTC", "cena USDT z okna kwotowania"),
        ),
    )

    curves = hour_curves(data, clock)
    out.figure(
        "2_2_zaleznosc_od_godziny",
        charts.curve(
            curves,
            title="Korelacja premii z następną dzienną zmianą kursu",
            subtitle="Zależnie od godziny pobrania ceny USDT",
            source="opracowanie własne; dane godzinowe z giełd Binance i Bitso, Yahoo Finance.",
            xlabel="Godziny między notowaniem kursu (0) a ceną USDT",
            reference=(0, "chwila notowania kursu"),
        ),
    )
    known = _known_to_the_market(data, clock)
    out.table("2_4_ruch_rynku", known.rename_axis("Waluta").reset_index())
    levels = _levels(clock)
    out.table("2_3_porownanie_bis", levels.rename_axis("Waluta").reset_index())

    adjusted = holm(results[P_VALUE])
    significant = adjusted[adjusted < 0.05].drop(index="yahoo", level=1)
    older = curves.loc[:0].abs().max()
    at_14, at_24 = curves.loc[14, LIQUID], curves.loc[24, LIQUID]
    out.quote(
        "2 godziny",
        {
            **{f"{c} po dacie": (yahoo.loc[c, BY_DATE], 2) for c in LIQUID},
            **{f"{c} R² po dacie (%)": (100 * yahoo[OUT_DATE][c], 0) for c in LIQUID},
            **{f"{c} ta sama chwila": (yahoo.loc[c, TOGETHER], 2) for c in LIQUID},
            **{f"{c} R² ta sama chwila": (yahoo.loc[c, OUT_TOGETHER], 2) for c in LIQUID},
            **{f"{c} wzór": (yahoo.loc[c, FORMULA], 2) for c in ("MXN", "BRL", "KRW")},
            **{f"{c} zmierzone": (yahoo.loc[c, MEASURED], 2) for c in ("MXN", "BRL", "KRW")},
            "COP Yahoo ta sama chwila": (yahoo.loc["COP", TOGETHER], 2),
            "IDR Yahoo ta sama chwila": (yahoo.loc["IDR", TOGETHER], 2),
            "MXN EBC po dacie": (fixing.loc[("MXN", "ecb"), BY_DATE], 2),
            "BRL EBC po dacie": (fixing.loc[("BRL", "ecb"), BY_DATE], 2),
            "PLN NBP po dacie": (fixing.loc[("PLN", "nbp"), BY_DATE], 2),
            "MXN EBC ta sama chwila": (fixing.loc[("MXN", "ecb"), TOGETHER], 2),
            "najniższa korelacja po synchronizacji": (fixing[TOGETHER].min(), 2),
            "najwyższa korelacja po synchronizacji": (fixing[TOGETHER].max(), 2),
            "najwyższe R² po synchronizacji": (fixing[OUT_TOGETHER].max(), 2),
            "kursy oficjalne istotne po korekcie Holma": (len(significant), 0),
            "sama średnia TRY, R²": (_lira_mean(clock), 2),
            "udział zegara MXN EBC (%)": (fixing.loc[("MXN", "ecb"), CLOCK_SHARE], 0),
            "udział zegara PLN EBC (%)": (fixing.loc[("PLN", "ecb"), CLOCK_SHARE], 0),
            "udział zegara PLN NBP (%)": (fixing.loc[("PLN", "nbp"), CLOCK_SHARE], 0),
            "udział zegara BRL EBC (%)": (fixing.loc[("BRL", "ecb"), CLOCK_SHARE], 0),
            "udział zegara BRL PTAX (%)": (fixing.loc[("BRL", "ptax"), CLOCK_SHARE], 0),
            "liczba testów": (len(results), 0),
            "cena starsza od kursu, bez BRL": (older.drop("BRL").max(), 2),
            "8 godzin MXN": (curves.loc[8, "MXN"], 2),
            "8 godzin PLN": (curves.loc[8, "PLN"], 2),
            "ta sama chwila, BRL": (curves.loc[0, "BRL"], 2),
            "14 godzin, najmniej": (at_14.min(), 2),
            "14 godzin, najwięcej": (at_14.max(), 2),
            "doba, najmniej": (at_24.min(), 2),
            "doba, najwięcej": (at_24.max(), 2),
            "doba TRY": (curves.loc[24, "TRY"], 2),
            **{
                f"{c}, {AFTER_FIXING} godzin po EBC, {name}": (known.loc[c, column], 2)
                for c in LIQUID
                for name, column in zip(("USDT", "ponad rynek"), known.columns[1:], strict=True)
            },
            "poziom MXN po dacie": (levels.loc["MXN", "Ta sama data"], 2),
            "poziom MXN ta sama chwila": (levels.loc["MXN", "Ta sama chwila"], 2),
            "poziom ZAR po dacie": (levels.loc["ZAR", "Ta sama data"], 2),
            "poziom ZAR ta sama chwila": (levels.loc["ZAR", "Ta sama chwila"], 2),
        },
    )
