"""Sekcja 1: źródła danych, godziny kursów, poziom premii i jej zgodność z danymi MFW."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from fxstable.features.hypotheses.inputs import usdt_prices
from fxstable.features.timing import audit_fixings
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.viz import charts, theme

RULES = {
    "ecb": ("EBC", "uzgodnienie o 14:10 czasu Frankfurtu"),
    "nbp": ("NBP, tabela A", "kwotowania o 11:00 czasu Warszawy"),
    "ptax": ("PTAX, Brazylia", "średnia z czterech pomiarów, 10:00–13:10 w Brasílii"),
    "trm": ("TRM, Kolumbia", "średnia ważona transakcji, 7:30–13:00 w Bogocie"),
}
VENUES = {
    "binance": "Binance", "bybit": "Bybit", "whitebit": "WhiteBIT", "bitso": "Bitso",
    "luno": "Luno", "bitget": "Bitget", "foxbit": "Foxbit", "okx": "OKX", "btcturk": "BtcTurk",
    "upbit": "Upbit", "bithumb": "Bithumb", "indodax": "Indodax",
}  # fmt: skip
COMPARED = ("BRL", "MXN", "PLN", "TRY", "COP", "ZAR", "KRW", "IDR", "UAH", "KZT")
MIN_DAYS = 150  # krótsza wspólna historia: giełdy nie porównujemy


def _span(dates: pd.Series | pd.Index) -> str:
    return f"{dates.min():%m.%Y}–{dates.max():%m.%Y}"


def _quantile(q: float) -> Callable[[pd.Series], float]:
    return lambda values: float(values.quantile(q))


def premiums(data: Inputs) -> pd.DataFrame:
    """Dni panelu z ceną USDT i premią (%) względem kursu USD/waluta."""
    panel = data.processed("panel_daily")
    daily = panel[panel["has_crypto"]].copy()
    daily["premium"] = 100 * (daily["cr_lc_close"] / (daily["fx"] * daily["cr_usd_close"]) - 1)
    return daily.dropna(subset=["premium"])


def tracking(data: Inputs, currency: str, venue: str, symbol: str) -> tuple[int, float]:
    """Liczba dni i korelacja zmian USDT/waluta oraz USD/waluta w tej samej dobie UTC."""
    fx, crypto = data.silver["fx_daily"], data.silver["crypto_daily"]
    rate = fx[fx["pair"] == f"USD{currency}"].drop_duplicates("date").set_index("date")["close"]
    rate.index = pd.DatetimeIndex(rate.index).tz_localize(None)
    rate = np.log(rate.sort_index().asfreq("D"))
    price = crypto[(crypto["venue"] == venue) & (crypto["symbol"] == symbol)]
    days = pd.to_datetime(price["open_time_utc"], utc=True).dt.tz_localize(None)
    close = price.set_index(days)["close"]
    close = np.log(close[~close.index.duplicated()].sort_index().asfreq("D"))
    # Świeca z dnia d kończy się w chwili notowania kursu z dnia d+1.
    moves = pd.DataFrame({"usdt": close.diff(), "rate": rate.shift(-1) - rate}).dropna()
    moves = moves[(moves["rate"] != 0) & (moves["rate"].abs() < 0.1)]
    return len(moves), float(moves["usdt"].corr(moves["rate"]))


def _sources(data: Inputs, daily: pd.DataFrame, bolivia: pd.Series) -> pd.DataFrame:
    silver = data.silver
    reference, fixings = silver["reference_daily"], silver["official_fixings"]
    central = fixings["source"] != "bolivia"
    ads = data.processed("p2p_ads")

    def series(name: str) -> str:
        return _span(reference.loc[reference["name"] == name, "date"])

    rows = [
        ("Cena USDT w walucie lokalnej", "giełdy przez ccxt", "dzienna i godzinowa",
         "zamknięcie świecy", "koniec świecy", _span(daily["origin_utc"])),
        ("Kurs USD/waluta", "Yahoo Finance", "dzienna", "cena z 00:00 UTC", "00:00 UTC",
         _span(silver["fx_daily"]["date"])),
        ("Kursy banków centralnych", "EBC, NBP, PTAX, TRM", "dzienna",
         "kurs z godzin podanych w tabeli 1.2", "chwila publikacji",
         _span(fixings.loc[central, "date"])),
        ("Kursy MEP i CCL", "ArgentinaDatos", "dzienna", "koniec sesji", "20:00 UTC",
         series("argentina_mep")),
        ("Kurs blue i oficjalny ARS", "Bluelytics", "dzienna", "notowanie popołudniowe",
         "ok. 17:00 UTC", series("bluelytics_blue")),
        ("Premia krypto i kurs oficjalny", "MFW, WP-CPER", "miesięczna", "średnia z miesiąca",
         "po końcu następnego miesiąca", _span(silver["monthly_rates"]["month"])),
        ("Otwartość kapitałowa", "Chinn i Ito", "roczna", "indeks 0–1", "tylko do grupowania",
         "2018–2023"),
        ("Oferty P2P USDT/BOB", "Binance P2P, M. Foronda", "co ok. 27 min", "mediana ofert",
         "chwila zrzutu", _span(bolivia.index)),
        ("Kurs oficjalny BOB", "bank centralny Boliwii", "dzienna", "transakcje z dnia d−1",
         "przed początkiem dnia d", _span(fixings.loc[~central, "date"])),
        ("Oferty P2P USDT/ARS", "Binance P2P, CriptoYa", "własny zrzut", "pojedyncze ogłoszenia",
         "chwila zrzutu", "–" if ads.empty else f"{ads['time_utc'].min():%d.%m.%Y}"),
        ("Podaż stablecoinów", "DefiLlama", "dzienna", "wartość w obiegu", "następny dzień",
         series("defillama_total")),
        ("Stopy, ryzyko, surowce", "BIS, FRED, Yahoo Finance", "dzienna", "wartość zamknięcia",
         "chwila publikacji", series("fred_vixcls")),
    ]  # fmt: skip
    names = ["Zbiór", "Dostawca", "Częstotliwość", "Co oznacza wartość", "Znana od", "Zakres"]
    return pd.DataFrame(rows, columns=names)


def _coverage(data: Inputs, daily: pd.DataFrame, bolivia: pd.Series) -> pd.DataFrame:
    origins = daily.groupby("currency")["origin_utc"]
    spans = pd.DataFrame({"start": origins.min(), "end": origins.max()}).sort_values("start")
    spans.index = pd.Index([f"USDT/{name}, dziennie" for name in spans.index])
    hourly = usdt_prices(data.silver, "ARS", "crypto_hourly", "binance").index
    months = data.silver["monthly_rates"]["month"]
    last = (months.max() + pd.offsets.MonthEnd()).tz_localize("UTC")
    extra = pd.DataFrame(
        {
            "start": [hourly.min(), bolivia.index.min(), months.min().tz_localize("UTC")],
            "end": [hourly.max(), bolivia.index.max(), last],
        },
        index=["USDT/ARS, godzinowo", "P2P USDT/BOB, co ok. 27 min", "Premia MFW, miesięcznie"],
    )
    return pd.concat([spans, extra])


def _against_imf(daily: pd.DataFrame, imf: pd.DataFrame) -> pd.DataFrame:
    """Średnie miesięczne premii własnej (co najmniej 15 dni) i premii MFW."""
    month = daily["origin_utc"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    own = daily.assign(month=month).groupby(["currency", "month"])["premium"]
    means = own.agg(own="mean", days="size").reset_index()
    both = means[means["days"] >= 15].merge(imf, on=["currency", "month"])
    rows = {
        currency: {
            "Miesiące": len(group),
            "Korelacja": group["own"].corr(group["premium_pct"]),
            "Mediana własna (%)": group["own"].median(),
            "Mediana MFW (%)": group["premium_pct"].median(),
            "Mediana |różnicy| (pp)": (group["own"] - group["premium_pct"]).abs().median(),
        }
        for currency, group in both.groupby("currency")
    }
    table = pd.DataFrame(rows).T.astype({"Miesiące": int})
    return table.sort_values("Korelacja", ascending=False)


def _venues(data: Inputs) -> pd.DataFrame:
    """Giełda główna i najlepsza z pozostałych: zgodność ceny USDT z kursem."""
    crypto, selection = data.silver["crypto_daily"], data.silver["series_selection"]
    pairs = crypto.loc[crypto["base"] == "USDT", ["quote", "venue", "symbol"]].drop_duplicates()
    primary = selection[selection["role"] == "primary"].set_index("currency")["venue"]
    rows = []
    for currency in COMPARED:
        found = {
            str(item.venue): tracking(data, currency, str(item.venue), str(item.symbol))
            for item in pairs[pairs["quote"] == currency].itertuples()
        }
        found = {venue: result for venue, result in found.items() if result[0] >= MIN_DAYS}
        main = str(primary[currency])
        others = [(value, venue, days) for venue, (days, value) in found.items() if venue != main]
        second: tuple[str, int | None, float | None] = ("–", None, None)
        if others:
            value, venue, days = max(others)
            second = (VENUES[venue], days, value)
        rows.append((currency, VENUES[main], *found[main], *second))
    names = ["Waluta", "Giełda główna", "Dni", "Korelacja"]
    names += ["Najlepsza inna", "Dni (inna)", "Korelacja (inna)"]
    return pd.DataFrame(rows, columns=names).astype({"Dni (inna)": "Int64"})


def _supply(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wartość stablecoinów w obiegu (mld USD) i struktura rynku na koniec każdego roku."""
    names = ["defillama_total", "defillama_usdt", "defillama_usdc"]
    wide = reference[reference["name"].isin(names)].pivot(
        index="date", columns="name", values="value"
    )
    wide = (wide[wide.index >= "2019-01-01"] / 1e9).dropna()
    total, usdt, usdc = (wide[name] for name in names)
    market = pd.DataFrame({"USDT": usdt, "USDC": usdc, "pozostałe": total - usdt - usdc})
    shares = {f"{name} (%)": 100 * market[name] / total for name in market}
    yearly = pd.DataFrame({"Razem (mld USD)": total, **shares}).resample("YE").last()
    last = pd.Timestamp(wide.index.max())
    labels = [str(day.year) for day in pd.DatetimeIndex(yearly.index)]
    if (last.month, last.day) != (12, 31):  # rok w toku: miesiąc ostatniej obserwacji
        labels[-1] = f"{last:%m.%Y}"
    yearly.index = pd.Index(labels)
    return market, yearly


def _timing(audit: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Źródło": [RULES[source][0] for source in audit["source"]],
            "Waluta": audit["currency"].to_numpy(),
            "Godziny kwotowania według przepisów": [RULES[s][1] for s in audit["source"]],
            "Najlepsze przesunięcie (h)": audit["best_shift_h"].astype(int).to_numpy(),
            "Mediana różnicy w oknie (pb)": audit["median_bp_at0"].to_numpy(),
            "Najmniejsza różnica poza oknem (pb)": audit["median_bp_next"].to_numpy(),
            "Dni": audit["n_days"].to_numpy(),
        }
    )


def build(data: Inputs, out: Output) -> None:
    theme.use()
    silver = data.silver
    imf, offers, fixings = (
        silver[name] for name in ("monthly_rates", "p2p_prices", "official_fixings")
    )
    boliviano = (offers["platform"] == "binance_p2p") & (offers["fiat"] == "BOB")
    bolivia = offers[boliviano].set_index("available_at_utc")["mid"]
    daily = premiums(data)

    out.table("1_1_zrodla", _sources(data, daily, bolivia))
    out.figure(
        "1_1_zakres_danych",
        charts.coverage(
            _coverage(data, daily, bolivia),
            title="Zakres dostępnych danych",
            subtitle="Od pierwszej do ostatniej obserwacji",
            source="opracowanie własne na podstawie giełd, MFW i repozytorium M. Forondy.",
        ),
    )
    central = fixings[fixings["source"] != "bolivia"]
    audit = audit_fixings(central, data.processed("fx_hourly"))
    audit = audit.sort_values(["source", "currency"])
    out.table("1_2_godziny_kursow", _timing(audit), digits=1)

    premium = daily.groupby("currency").agg(
        n=("premium", "size"),
        start=("origin_utc", "min"),
        median=("premium", "median"),
        low=("premium", _quantile(0.1)),
        high=("premium", _quantile(0.9)),
    )
    premium = premium.sort_values("median", ascending=False)
    shown = premium.assign(start=premium["start"].dt.strftime("%m.%Y"))
    names = {"n": "Dni", "start": "Od", "median": "Mediana", "low": "P10", "high": "P90"}
    out.table("1_3_premia", shown.rename(columns=names).rename_axis("Waluta").reset_index())
    out.figure(
        "1_2_rozklad_premii",
        charts.forest(
            premium.drop(index=["ARS", "NGN"]),
            estimate="median",
            low="low",
            high="high",
            title="Rozkład premii USDT",
            subtitle="Mediana oraz zakres od 10. do 90. percentyla, %; bez ARS i NGN",
            source="opracowanie własne; giełdy przez ccxt, Yahoo Finance.",
            digits=1,
        ),
    )

    validation = _against_imf(daily, imf)
    out.table("1_4_walidacja_mfw", validation.rename_axis("Waluta").reset_index())
    venues = _venues(data)
    out.table("1_5_gieldy", venues)

    market, yearly = _supply(silver["reference_daily"])
    colors = {"USDT": theme.SERIES[0], "USDC": theme.SERIES[1], "pozostałe": theme.NEUTRAL}
    out.figure(
        "1_3_podaz_stablecoinow",
        charts.lines(
            market,
            title="Wartość stablecoinów w obiegu",
            subtitle="mld USD",
            source="DefiLlama; opracowanie własne.",
            colors=colors,
        ),
    )
    by_year = yearly.rename_axis("Koniec okresu").reset_index()
    out.table("1_6_podaz_stablecoinow", by_year, digits=1)

    main = venues.set_index("Waluta")["Korelacja"]
    agrees = audit.loc[audit["best_shift_h"] == 0, "median_bp_at0"]
    medians = {
        f"{currency} mediana premii (%)": (premium.loc[currency, "median"], 2)
        for currency in ("MXN", "BRL", "ARS", "NGN")
    }
    with_imf = {
        f"korelacja z MFW {currency}": (validation.loc[currency, "Korelacja"], 2)
        for currency in ("ARS", "COP", "UAH", "MXN", "NGN")
    }
    out.quote(
        "1 dane",
        {
            **medians,
            "ARS 90. percentyl premii (%)": (premium.loc["ARS", "high"], 2),
            **with_imf,
            "PLN WhiteBIT": (tracking(data, "PLN", "whitebit", "USDT/PLN")[1], 2),
            **{f"{name} giełda główna": (main[name], 2) for name in ("PLN", "UAH", "KZT")},
            "waluty w panelu MFW": (imf["currency"].nunique(), 0),
            "kursy zgodne z przepisami": (len(agrees), 0),
            "kursy sprawdzone": (len(audit), 0),
            "najmniejsza różnica w oknie (pb)": (agrees.min(), 1),
            "największa różnica w oknie (pb)": (agrees.max(), 1),
            "stablecoiny 2019 (mld USD)": (yearly.loc["2019", "Razem (mld USD)"], 1),
            "stablecoiny 2025 (mld USD)": (yearly.loc["2025", "Razem (mld USD)"], 1),
            "stablecoiny na koniec próby (mld USD)": (yearly["Razem (mld USD)"].iloc[-1], 1),
            "udział USDT na koniec próby (%)": (yearly["USDT (%)"].iloc[-1], 0),
            "udział USDC na koniec próby (%)": (yearly["USDC (%)"].iloc[-1], 0),
        },
    )
