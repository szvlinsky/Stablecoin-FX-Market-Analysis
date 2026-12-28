"""Sekcja 7 (H4, pilotaż): kursy ogłaszane z opóźnieniem (Boliwia, Kolumbia) i P2P w Argentynie."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxstable.features.hypotheses.inputs import usdt_prices
from fxstable.features.hypotheses.official import official_panel, official_table
from fxstable.features.ops import known_at
from fxstable.modeling.evaluation import diebold_mariano, r2_oos, recursive_forecast
from fxstable.modeling.metrics import clark_west
from fxstable.modeling.models import linear
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.viz import charts, theme

EPISODE = ("2026-09-10", "2026-10-05")  # gwałtowny spadek i odbicie kursu oficjalnego
MODELS = {"ar": ["lag"], "p2p": ["lag", "gap"]}
SIDES = {"buy": "chcą sprzedać USDT", "sell": "chcą kupić USDT"}
SECTION = "7 Boliwia i P2P"
COLOMBIA = {
    "ar": ["lag"],
    "usdt": ["lag", "gap"],
    "market": ["lag", "market_gap"],
    "both": ["lag", "market_gap", "gap"],
}
WINDOW = 6  # godzin: mediana cen USDT/COP, bo pojedyncze transakcje bywają błędne


def official_forecasts(data: Inputs, **timing: int) -> pd.DataFrame:
    """Prognozy AR(1) bez luki P2P i z nią; `timing` zmienia godzinę i dzień prognozy."""
    frame = official_table(data.silver, data.settings.hypotheses, **timing)
    frame = frame.dropna(subset=["target", "lag", "gap"]).reset_index(drop=True).assign(rw=0.0)
    least = data.experiment("official").min_train
    for name, used in MODELS.items():
        frame[name] = recursive_forecast(frame, "target", used, linear, start=0, min_train=least)
    return frame.dropna(subset=["p2p"])


def _results(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for label, used in samples.items():
        y, dates, rw, simple, full = (
            used[name] for name in ("target", "origin", "rw", "ar", "p2p")
        )
        rows.append(
            {
                "Prognoza wydana": label,
                "R² AR(1) a błądzenie losowe": r2_oos(y, rw, simple),
                "R² z P2P a błądzenie losowe": r2_oos(y, rw, full),
                "p DM (P2P a błądzenie losowe)": diebold_mariano(y, rw, full, dates, 1)[1],
                "R² z P2P a AR(1)": r2_oos(y, simple, full),
                "p DM (P2P a AR(1))": diebold_mariano(y, simple, full, dates, 1)[1],
                "p CW (P2P a AR(1))": clark_west(y, simple, full, dates, 0)[1],
                "Dni": len(used),
            }
        )
    return pd.DataFrame(rows)


def _official_rate(data: Inputs, out: Output) -> None:
    offers, fixings = data.silver["p2p_prices"], data.silver["official_fixings"]
    chosen = (offers["platform"] == "binance_p2p") & (offers["fiat"] == "BOB")
    p2p = offers[chosen].set_index("available_at_utc")["mid"].sort_index()
    official = fixings[fixings["source"] == "bolivia"].set_index("date")["rate"].sort_index()
    daily = p2p.tz_localize(None).resample("D").median()
    published = official.reindex(daily.index).ffill()
    out.figure(
        "7_1_boliwia",
        charts.lines(
            pd.DataFrame({"USDT na rynku P2P": daily, "bank centralny": published}),
            title="Cena USDT na rynku P2P i kurs banku centralnego Boliwii",
            subtitle="Boliviano za dolara; mediana dzienna ofert Binance P2P i kurs oficjalny",
            source="mauforonda/dolares (CC BY 4.0), Banco Central de Bolivia; opracowanie własne.",
            colors={
                "USDT na rynku P2P": theme.ROLES["stablecoin"],
                "bank centralny": theme.ROLES["official"],
            },
            events={"2025-12-01": "kurs referencyjny", "2026-06-29": "kurs z rynku"},
        ),
    )

    correct = official_forecasts(data)
    results = _results(
        {
            "8:00 dnia d−1, cała próba": correct,
            "8:00 dnia d−1, bez epizodu z września": correct[~correct["date"].between(*EPISODE)],
            "0:00 dnia d (za późno), cała próba": official_forecasts(data, hour_utc=4, lead_days=0),
        }
    )
    three = {str(c): 3 for c in results if str(c).startswith("p ")}
    out.table("7_1_boliwia", results, digits=three)

    gap = 100 * (daily / published - 1)
    gap = gap[gap.index >= data.settings.hypotheses.official.start.isoformat()]
    monthly, squares = gap.resample("MS").median(), correct["target"] ** 2
    right, calm, late = (results.iloc[row] for row in range(3))
    out.quote(
        SECTION,
        {
            "miesięczne odchylenie, minimum (%)": (monthly.min(), 1),
            "miesięczne odchylenie, maksimum (%)": (monthly.max(), 1),
            "R² AR(1) względem błądzenia losowego": (right["R² AR(1) a błądzenie losowe"], 2),
            "R² względem błądzenia losowego": (right["R² z P2P a błądzenie losowe"], 2),
            "R² względem AR(1)": (right["R² z P2P a AR(1)"], 2),
            "p DM względem błądzenia losowego": (right["p DM (P2P a błądzenie losowe)"], 3),
            "p DM względem AR(1)": (right["p DM (P2P a AR(1))"], 3),
            "p CW względem AR(1)": (right["p CW (P2P a AR(1))"], 3),
            "R² względem AR(1) bez epizodu": (calm["R² z P2P a AR(1)"], 2),
            "R² względem AR(1), prognoza spóźniona": (late["R² z P2P a AR(1)"], 2),
            "dni w teście": (right["Dni"], 0),
            "udział 8 największych zmian (%)": (
                100 * squares.nlargest(8).sum() / squares.sum(),
                0,
            ),
            "kurs przed spadkiem": (official[pd.Timestamp("2026-09-09")], 2),
            "kurs najniższy": (official[EPISODE[0] : EPISODE[1]].min(), 2),
        },
    )


def colombian_forecasts(
    data: Inputs, *, hour_utc: int = 12, window: int = WINDOW, market: bool = False
) -> pd.DataFrame:
    """Prognozy kursu TRM z dnia d wydane rano dnia d (12:00 UTC = 7:00), przed oknem transakcji.

    Ten sam schemat co dla Boliwii. `market=True` dodaje zwykły kurs USD/COP znany w tej chwili.
    """
    fixings, spot = data.silver["official_fixings"], data.processed("fx_hourly")
    rate = fixings[fixings["source"] == "trm"].set_index("date")["rate"]
    candles = usdt_prices(data.silver, "COP", "crypto_hourly")
    usdt = candles.rolling(f"{window}h").median()
    frame = official_panel(rate, usdt, hour_utc=hour_utc, lead_days=0)
    names = {"ar": COLOMBIA["ar"], "usdt": COLOMBIA["usdt"]}
    if market:
        quotes = spot[spot["pair"] == "USDCOP"].set_index("available_at_utc")["close"]
        frame["market_gap"] = official_panel(rate, quotes, hour_utc=hour_utc, lead_days=0)["gap"]
        names = COLOMBIA
    used = sorted({column for columns in names.values() for column in columns})
    frame = frame.dropna(subset=["target", *used]).reset_index(drop=True)
    least = data.experiment("official").min_train
    for name, columns in names.items():
        frame[name] = recursive_forecast(frame, "target", columns, linear, start=0, min_train=least)
    return frame.dropna(subset=list(names)).reset_index(drop=True)


def _gain(used: pd.DataFrame, base: str, model: str) -> dict[str, Any]:
    y, dates = used["target"], used["origin"]
    return {
        "R²": r2_oos(y, used[base], used[model]),
        "p (DM)": diebold_mariano(y, used[base], used[model], dates, 1)[1],
        "p (CW)": clark_west(y, used[base], used[model], dates, 0)[1],
        "Od": used["date"].min().strftime("%d.%m.%Y"),
        "Dni": len(used),
    }


def _colombia(data: Inputs, out: Output, bolivian_start: pd.Timestamp) -> None:
    """Kolumbia: kurs też ogłaszany z opóźnieniem, ale zwykły rynek walutowy cały czas działa."""
    whole, common = colombian_forecasts(data), colombian_forecasts(data, market=True)
    late = colombian_forecasts(data, hour_utc=18)
    recent = whole[whole["date"] >= bolivian_start]
    usdt, spot = "AR(1) i USDT", "AR(1) i kurs rynkowy"
    rows = [
        (usdt, "AR(1)", "cała próba", _gain(whole, "ar", "usdt")),
        (usdt, "AR(1)", "okres testu dla Boliwii", _gain(recent, "ar", "usdt")),
        (usdt, "AR(1)", "okres z kursem rynkowym", _gain(common, "ar", "usdt")),
        (spot, "AR(1)", "okres z kursem rynkowym", _gain(common, "ar", "market")),
        (f"{spot} oraz USDT", spot, "okres z kursem rynkowym", _gain(common, "market", "both")),
        (f"{usdt} z 13:00 (za późno)", "AR(1)", "cała próba", _gain(late, "ar", "usdt")),
    ]
    table = pd.DataFrame(
        [{"Model": m, "Punkt odniesienia": b, "Próba": s, **gain} for m, b, s, gain in rows]
    )
    out.table("7_5_kolumbia", table, digits={"R²": 3, "p (DM)": 3, "p (CW)": 3})

    # Czy próba tak krótka jak w Boliwii wykryłaby zależność, która w Kolumbii istnieje?
    length = len(official_forecasts(data))
    spans = [whole.iloc[i : i + length] for i in range(len(whole) - length + 1)]
    short = pd.DataFrame([_gain(span, "ar", "usdt") for span in spans])
    detected = (short["R²"] > 0) & (short["p (DM)"] < 0.05)
    out.quote(
        SECTION,
        {
            "Kolumbia, R² USDT względem AR(1)": (rows[0][3]["R²"], 2),
            "Kolumbia, R² kursu rynkowego względem AR(1)": (rows[3][3]["R²"], 2),
            "Kolumbia, R² USDT ponad kurs rynkowy": (rows[4][3]["R²"], 3),
            "Kolumbia, p DM USDT ponad kurs rynkowy": (rows[4][3]["p (DM)"], 3),
            "Kolumbia, R² względem AR(1), prognoza spóźniona": (rows[5][3]["R²"], 2),
            "Kolumbia, krótkie próby z istotną poprawą (%)": (100 * detected.mean(), 0),
            "Kolumbia, krótkie próby z dodatnim R² (%)": (100 * (short["R²"] > 0).mean(), 0),
            **{
                f"Kolumbia, R² przy medianie z {hours} h": (
                    _gain(colombian_forecasts(data, window=hours), "ar", "usdt")["R²"],
                    2,
                )
                for hours in (1, 3, 6, 12)
            },
        },
    )


def _argentine_ads(data: Inputs, out: Output) -> None:
    """Pierwszy zrzut ogłoszeń i cen platform: stały punkt odniesienia, niezależny od daty."""
    ads, venues = data.processed("p2p_ads"), data.processed("p2p_venues")
    if ads.empty or venues.empty:
        return
    ads = ads[ads["time_utc"] == ads["time_utc"].min()]
    book = ads.groupby("side").agg(
        n=("price", "size"),
        price=("price", "median"),
        quantity=("quantity", "sum"),
        merchants=("merchant", "mean"),
    )
    shown = pd.DataFrame(
        {
            "Ogłoszeniodawcy": [SIDES[str(side)] for side in book.index],
            "Ogłoszenia": book["n"].to_numpy(),
            "Mediana ceny (ARS)": book["price"].to_numpy(),
            "Suma USDT": book["quantity"].to_numpy(),
            "Zweryfikowani handlarze (%)": 100 * book["merchants"].to_numpy(),
        }
    )
    whole = {"Mediana ceny (ARS)": 0, "Suma USDT": 0, "Zweryfikowani handlarze (%)": 0}
    out.table("7_2_ogloszenia_ars", shown, digits=whole)

    venues = venues[venues["time_utc"] == venues["time_utc"].min()]
    fresh = venues["time_utc"] - venues["quoted_utc"] < pd.Timedelta(hours=1)
    sane = (venues["ask"] > 0) & (venues["bid"] > 0) & (venues["ask"] >= venues["bid"])
    valid = venues[fresh & sane].copy()
    valid["mid"] = (valid["ask"] + valid["bid"]) / 2
    valid["spread"] = 100 * (valid["ask"] / valid["bid"] - 1)
    valid["type"] = np.where(valid["p2p"], "platformy P2P", "giełdy i aplikacje")
    summary = valid.groupby("type").agg(
        **{
            "Platformy": ("venue", "size"),
            "Mediana ceny (ARS)": ("mid", "median"),
            "Najniższa cena": ("mid", "min"),
            "Najwyższa cena": ("mid", "max"),
            "Mediana spreadu (%)": ("spread", "median"),
        }
    )
    whole = {"Mediana ceny (ARS)": 0, "Najniższa cena": 0, "Najwyższa cena": 0}
    table = summary.rename_axis("Rodzaj").reset_index()
    out.table("7_3_platformy_ars", table, digits=whole)

    price, spread = summary["Mediana ceny (ARS)"], summary["Mediana spreadu (%)"]
    ratio = price["platformy P2P"] / price["giełdy i aplikacje"]
    out.quote(
        SECTION,
        {
            "popyt do podaży": (book.loc["sell", "quantity"] / book.loc["buy", "quantity"], 1),
            "cena P2P (ARS)": (price["platformy P2P"], 0),
            "cena na giełdach (ARS)": (price["giełdy i aplikacje"], 0),
            "różnica cen (%)": (100 * (ratio - 1), 1),
            "spread P2P (%)": (spread["platformy P2P"], 2),
            "spread giełd (%)": (spread["giełdy i aplikacje"], 2),
        },
    )


def _p2p_against_exchange(data: Inputs, out: Output) -> None:
    """Dzienny kurs P2P (Yadio) a cena giełdowa USDT/ARS pobrana o różnych godzinach."""
    offers = data.silver["p2p_prices"]
    yadio = offers[offers["platform"] == "yadio"].set_index("time_utc")["mid"].sort_index()
    days, price = pd.DatetimeIndex(yadio.index).normalize(), yadio.to_numpy()
    candles = usdt_prices(data.silver, "ARS", "crypto_hourly", "binance")
    rows: list[tuple[Any, ...]] = []
    for hour in (0, 6, 12, 18):
        exchange = known_at(candles, days + pd.Timedelta(hours=hour)).to_numpy()
        gap = 100 * np.log(price / exchange)
        moves = pd.DataFrame({"p2p": np.diff(np.log(price)), "ex": np.diff(np.log(exchange))})
        correlation = moves.dropna().corr().loc["p2p", "ex"]
        rows.append((f"{hour}:00", np.median(gap), np.mean(np.abs(gap)), correlation, len(price)))
    names = ["Godzina ceny giełdowej (UTC)", "Mediana różnicy (%)"]
    names += ["Średnia bezwzględna różnica (%)", "Korelacja dziennych zmian", "Dni"]
    table = pd.DataFrame(rows, columns=names)
    out.table("7_4_p2p_a_gielda", table)
    out.quote(
        SECTION,
        {
            "różnica Yadio (%)": (table["Mediana różnicy (%)"].mean(), 1),
            "najniższa korelacja Yadio": (table["Korelacja dziennych zmian"].min(), 2),
            "najwyższa korelacja Yadio": (table["Korelacja dziennych zmian"].max(), 2),
        },
    )


def build(data: Inputs, out: Output) -> None:
    theme.use()
    _official_rate(data, out)
    _colombia(data, out, official_forecasts(data)["date"].min())
    _argentine_ads(data, out)
    _p2p_against_exchange(data, out)
