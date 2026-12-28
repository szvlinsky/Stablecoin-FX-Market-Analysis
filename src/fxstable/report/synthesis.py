"""Sekcja 8: czy główny wynik zależy od wyboru premii, dwóch krajów albo sposobu porównania.

Uzupełnia test H2 (premia z cen USDT, waluty z równą wagą, epizody, Boliwia) i zestawia wszystkie
części pracy na jednej skali.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd

from fxstable.features.hypotheses.inputs import DAY
from fxstable.features.hypotheses.monthly import month_code
from fxstable.features.ops import pct_log
from fxstable.modeling.evaluation import (
    bootstrap_r2,
    clustered_ols,
    r2_oos,
    recursive_forecast,
    wild_cluster_p,
)
from fxstable.modeling.metrics import clark_west
from fxstable.modeling.models import linear
from fxstable.report.argentina import overnight_forecasts, weekend_forecasts, weekends
from fxstable.report.barometer import TWO, monthly_frames
from fxstable.report.bolivia import colombian_forecasts, official_forecasts
from fxstable.report.daily_panel import DailyPanel
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.viz import charts, theme

SECTION = "8 synteza"
WITHOUT = "bez ARS i NGN"
FULL_MONTH = 15  # najmniej dni z notowaniem USDT w miesiącu
ENOUGH = 12  # najmniej miesięcy prognoz, by ocenić jedną walutę
PEG, PEG_END = 6.96, pd.Timestamp("2026-06-29")  # stały kurs boliviano i pierwszy dzień bez niego
FEATURES = {"model_a": ["momentum_3"], "model_b": ["momentum_3", "premium"]}
MARKET = {"open": "rynek działa", "closed": "rynek zamknięty lub ograniczony"}

Frames = Mapping[int, pd.DataFrame]


def _dollar_price(data: Inputs) -> tuple[pd.DataFrame, pd.Series]:
    """Dzienna cena USDT (100 ln, mediana giełd) w walutach lokalnych i w dolarach."""
    candles = data.silver["crypto_daily"]
    candles = candles[candles["symbol"].str.startswith("USDT/")]
    day = candles["available_at_utc"].dt.tz_localize(None).dt.normalize() - DAY
    keys = [day.rename("day"), candles["quote"]]
    prices = pct_log(candles["close"]).groupby(keys).median().unstack()
    return prices.drop(columns="USD"), prices["USD"]


def _with_usdt(data: Inputs, frames: Frames) -> dict[int, pd.DataFrame]:
    """Prognozy `model_usdt`: współczynniki z premii MFW, ale na wejściu premia z cen USDT."""
    local, dollar = _dollar_price(data)
    daily = local.sub(dollar.reindex(local.index).fillna(0), axis=0).resample("MS")
    price = daily.mean().where(daily.count() >= FULL_MONTH).rename_axis(columns="currency")
    known = price.rename_axis("month").reset_index()
    known = known.melt(id_vars="month", value_name="usdt").dropna()
    cfg, found = data.experiment("barometer"), {}
    start = month_code(f"{cfg.test_start:%Y-%m}")
    for h, frame in frames.items():
        merged = frame.merge(known, on=["month", "currency"], how="left")
        merged["usdt"] -= merged["log_rate"]
        # wiersze z premią USDT dostają `resolved` = nieskończoność, więc model się na nich nie uczy
        swapped = merged.assign(premium=merged["usdt"], resolved=np.iinfo(np.int64).max)
        both = pd.concat([merged, swapped.dropna(subset=["premium"])])
        result = recursive_forecast(
            both.reset_index(drop=True),
            "target",
            FEATURES["model_b"],
            linear,
            start=start,
            min_train=cfg.min_train,
        )
        merged["model_usdt"] = pd.Series(
            result.to_numpy()[len(merged) :], index=both.index[len(merged) :]
        )
        found[h] = merged
    return found


def _usdt_premium(frames: Frames) -> pd.DataFrame:
    """Te same waluty i miesiące: premia MFW (z cen bitcoina) i premia z cen USDT."""
    rows = []
    for name in ("zamknięty", f"zamknięty, {WITHOUT}", "otwarty"):
        for h, frame in frames.items():
            used = frame.dropna(subset=["model_b", "model_usdt"])
            used = used[used["account"] == ("open" if name == "otwarty" else "closed")]
            if WITHOUT in name:
                used = used[~used["currency"].isin(TWO)]
            y, rw, dates = used["target"], used["rw"], used["origin"]
            rows.append(
                {
                    "Rachunek kapitałowy": name,
                    "Horyzont (mies.)": h,
                    "Waluty": used["currency"].nunique(),
                    "Obserwacje": len(used),
                    "R² model A": r2_oos(y, rw, used["model_a"]),
                    "R² premia MFW": r2_oos(y, rw, used["model_b"]),
                    "R² premia USDT": r2_oos(y, rw, used["model_usdt"]),
                    "p CW (premia USDT a A)": clark_west(
                        y, used["model_a"], used["model_usdt"], dates, h - 1
                    )[1],
                }
            )
    return pd.DataFrame(rows)


def _difference(frames: Frames) -> pd.DataFrame:
    """Jedna regresja dla wszystkich walut: o ile silniej premia działa przy rachunku zamkniętym."""
    rows = []
    for name in ("wszystkie waluty", WITHOUT):
        for h, frame in frames.items():
            used = frame.dropna(subset=["account"])
            if name == WITHOUT:
                used = used[~used["currency"].isin(TWO)]
            closed = (used["account"] == "closed").astype(float)
            used = used.assign(
                closed=closed,
                premium_closed=closed * used["premium"],
                momentum_closed=closed * used["momentum_3"],
            )
            columns = ["premium_closed", "premium", "momentum_3", "momentum_closed", "closed"]
            fit = clustered_ols(used, "target", columns, "currency", within=True)
            opened, extra = (float(fit["beta"][key]) for key in ("premium", "premium_closed"))
            rows.append(
                {
                    "Próba": name,
                    "Horyzont (mies.)": h,
                    "β rachunek otwarty": opened,
                    "β rachunek zamknięty": opened + extra,
                    "Różnica": extra,
                    "p bootstrap": wild_cluster_p(used, "target", columns, "currency"),
                    "Waluty": int(fit["clusters"].iloc[0]),
                }
            )
    return pd.DataFrame(rows)


def permutation_p(
    values: npt.NDArray[np.float64],
    chosen: npt.NDArray[np.bool_],
    *,
    draws: int = 9999,
    seed: int = 0,
) -> float:
    """Jednostronne p: czy `values` z grupy `chosen` są wyższe (średnia rang, losowe etykiety)."""
    ranks, rng = pd.Series(values).rank().to_numpy(), np.random.default_rng(seed)
    observed = ranks[chosen].mean()
    drawn = np.array([ranks[rng.permutation(chosen)].mean() for _ in range(draws)])
    return float((np.sum(drawn >= observed - 1e-9) + 1) / (draws + 1))


def _by_currency(frames: Frames) -> pd.DataFrame:
    """Każda waluta waży tyle samo: w ilu z nich model z premią był dokładniejszy."""
    rows = []
    for base, label in {"rw": "błądzenie losowe", "model_a": "model A"}.items():
        for h, frame in frames.items():
            used = frame.dropna(subset=["model_b", "account"])
            groups = dict(list(used.groupby("currency")))
            groups = {name: group for name, group in groups.items() if len(group) >= ENOUGH}
            with np.errstate(divide="ignore"):  # kurs sztywny: błądzenie losowe bezbłędne
                gain = np.array(
                    [r2_oos(g["target"], g[base], g["model_b"]) for g in groups.values()], float
                )
            closed = np.array([(g["account"] == "closed").mean() > 0.5 for g in groups.values()])
            better = gain > 0
            rows.append(
                {
                    "Punkt odniesienia": label,
                    "Horyzont (mies.)": h,
                    "Zamknięty: waluty": int(closed.sum()),
                    "Zamknięty: model B lepszy": int((better & closed).sum()),
                    "Otwarty: waluty": int((~closed).sum()),
                    "Otwarty: model B lepszy": int((better & ~closed).sum()),
                    "p permutacyjne": permutation_p(gain, closed),
                }
            )
    return pd.DataFrame(rows)


def _episodes(test: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Osłabienia o ponad 10% w pół roku; sąsiednie miesiące jednej waluty to jeden epizod."""
    events = test[(test["account"] == "closed") & (test["devaluation"] == 1)]
    rows = []
    for currency, group in events.sort_values("origin").groupby("currency"):
        number = (group["origin"].diff() > 6).cumsum()
        for _, run in group.groupby(number):
            y, first = run["target"], run.iloc[0]
            rows.append(
                {
                    "Waluta": currency,
                    "Początek": f"{first['month']:%m.%Y}",
                    "Miesiące": len(run),
                    "Premia na początku (%)": 100 * np.expm1(first["premium"] / 100),
                    "Wysoka premia": "tak" if first["premium"] > threshold else "nie",
                    "Średnia zmiana kursu": y.mean(),
                    "Średnia prognoza A": run["model_a"].mean(),
                    "Średnia prognoza B": run["model_b"].mean(),
                    "Model B lepszy": "tak"
                    if r2_oos(y, run["model_a"], run["model_b"]) > 0
                    else "nie",
                }
            )
    order = ["Premia na początku (%)"]
    return pd.DataFrame(rows).sort_values(order, ascending=False).reset_index(drop=True)


def _bolivian_exit(data: Inputs, frames: Frames) -> dict[int, pd.DataFrame]:
    """Koniec stałego kursu w Boliwii: zdarzenie spoza próby MFW, z premią z cen USDT.

    Model uczy się tylko na danych MFW dla innych walut. Dane MFW o boliviano kończą się w 2023 r.
    """
    offers, fixings = data.silver["p2p_prices"], data.silver["official_fixings"]
    offers = offers[(offers["platform"] == "binance_p2p") & (offers["fiat"] == "BOB")]
    day = offers["available_at_utc"].dt.tz_localize(None).dt.normalize()
    price = pct_log(offers.groupby(day)["mid"].median())
    price = price - _dollar_price(data)[1].reindex(price.index).fillna(0)
    rate = fixings[fixings["source"] == "bolivia"].set_index("date")["rate"].sort_index()
    last = rate.index.max() + DAY
    days = pd.date_range(price.index.min() - pd.DateOffset(months=4), last - DAY)
    official = pct_log(rate[rate.index >= PEG_END].reindex(days).ffill().fillna(PEG))
    monthly = official.resample("MS").mean()
    if not last.is_month_start:  # ostatni miesiąc niepełny
        monthly = monthly.iloc[:-1]
    months = pd.DatetimeIndex(monthly.index)
    premium = price.resample("MS").mean().reindex(months) - monthly
    cfg, found = data.experiment("barometer"), {}
    for h, frame in frames.items():
        case = pd.DataFrame(
            {
                "month": months,
                "momentum_3": monthly.diff(3).to_numpy(),
                "premium": premium.to_numpy(),
                "target": (monthly.shift(-1 - h) - monthly.shift(-1)).to_numpy(),
                "origin": months.year * 12 + months.month,
                "resolved": np.iinfo(np.int64).max,
            }
        ).dropna()
        both = pd.concat([frame[frame["currency"] != "BOB"], case], ignore_index=True)
        for name, columns in FEATURES.items():
            both[name] = recursive_forecast(
                both,
                "target",
                columns,
                linear,
                start=int(case["origin"].min()),
                min_train=cfg.min_train,
            )
        found[h] = both.iloc[-len(case) :].assign(rw=0.0).reset_index(drop=True)
    return found


def _bolivian_table(cases: Frames) -> pd.DataFrame:
    rows = []
    for h, case in cases.items():
        y, rw = case["target"], case["rw"]
        moved = case[y > 10]
        rows.append(
            {
                "Horyzont (mies.)": h,
                "Prognozy": len(case),
                "R² model A": r2_oos(y, rw, case["model_a"]),
                "R² model B": r2_oos(y, rw, case["model_b"]),
                "Okresy z końcem stałego kursu": len(moved),
                "Średnia zmiana kursu": moved["target"].mean(),
                "Średnia prognoza A": moved["model_a"].mean(),
                "Średnia prognoza B": moved["model_b"].mean(),
                "Pozostałe: średnia prognoza B": case.loc[y <= 10, "model_b"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _overview(data: Inputs, frames: Frames) -> pd.DataFrame:
    """Ile model z ceną stablecoina wnosi ponad LEPSZY z dwóch modeli bez niej."""
    daily, rates = DailyPanel(data).returns, overnight_forecasts(data)
    weeks = weekends(data)
    weeks = weeks[weeks["currency"] != "TRY"].sort_values(["origin", "currency"])
    names = {"OLS_A": "a", "OLS_B": "b", "model_a": "a", "model_b": "b", "A": "a", "B": "b"}
    names |= {"ar": "a", "p2p": "b", "market": "a", "both": "b"}
    cases: list[tuple[str, str, pd.DataFrame]] = []
    for h, frame in daily.items():
        cases.append(("open", f"H1: cztery waluty, {h} d.", frame))
    for h, frame in frames.items():
        cases.append(
            ("open", f"H2: rachunek otwarty, {h} mies.", frame[frame["account"] == "open"])
        )
    week = weekend_forecasts(weeks.reset_index(drop=True))
    cases.append(("open", "Weekendy, kurs EBC, sześć walut", week))
    colombian = colombian_forecasts(data, market=True).drop(columns=["ar", "usdt"])
    cases.append(("open", "Kolumbia, kurs TRM", colombian.assign(rw=0.0)))
    for h, frame in frames.items():
        group = frame[frame["account"] == "closed"]
        cases.append(("closed", f"H2: rachunek zamknięty, {h} mies.", group))
    for rate, (panel, _) in rates.items():
        cases.append(("closed", f"H3: Argentyna, {rate}", panel))
    cases.append(("closed", "H4: Boliwia, kurs oficjalny", official_forecasts(data)))
    rows = {}
    for market, label, frame in cases:
        used = frame.rename(columns=names).dropna(subset=["target", "a", "b"])
        y = used["target"]
        base = used["a"] if r2_oos(y, used["rw"], used["a"]) > 0 else used["rw"]
        if label.startswith("H2"):
            clusters = used["currency"]
        else:
            clusters = used["origin"].map(lambda day: f"{pd.Timestamp.fromordinal(int(day)):%Y-%m}")
        low, high = (
            bootstrap_r2(y, base, used["b"], clusters)
            if clusters.nunique() > 5
            else (np.nan, np.nan)
        )
        rows[label] = {
            "market": market,
            "r2_oos": r2_oos(y, base, used["b"]),
            "ci_low": low,
            "ci_high": high,
            "n": len(used),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def build(data: Inputs, out: Output) -> None:
    theme.use()
    frames = monthly_frames(data)
    tests = {h: frame.dropna(subset=["model_b"]) for h, frame in frames.items()}

    usdt = _usdt_premium(_with_usdt(data, frames))
    out.table("8_1_premia_usdt", usdt, digits={"p CW (premia USDT a A)": 3})
    difference = _difference(frames)
    out.table("8_2_wspolny_test", difference, digits={"p bootstrap": 3})
    currencies = _by_currency(frames)
    out.table("8_3_waluty", currencies, digits={"p permutacyjne": 3})
    episodes = _episodes(tests[6], data.settings.hypotheses.monthly.premium_threshold_pct)
    points = ["Premia na początku (%)", "Średnia zmiana kursu"]
    points += ["Średnia prognoza A", "Średnia prognoza B"]
    out.table("8_4_epizody", episodes, digits=dict.fromkeys(points, 1))
    cases = _bolivian_exit(data, frames)
    bolivia = _bolivian_table(cases)
    moves = {str(c): 1 for c in bolivia if str(c).startswith(("Średnia", "Pozostałe"))}
    out.table("8_5_boliwia_koniec_stalego_kursu", bolivia, digits=moves)

    overview = _overview(data, frames)
    out.table(
        "8_6_przeglad",
        pd.DataFrame(
            {
                "Przypadek": overview.index,
                "Rynek": overview["market"].map(MARKET),
                "R² ponad lepszy z prostych modeli": overview["r2_oos"].to_numpy(float),
                "90% od": overview["ci_low"].to_numpy(float),
                "90% do": overview["ci_high"].to_numpy(float),
                "Obserwacje": overview["n"].to_numpy(int),
            }
        ),
    )
    out.figure(
        "8_1_przeglad",
        charts.forest(
            overview,
            role="market",
            names=MARKET,
            title="Ile cena stablecoina wnosi do prognozy",
            subtitle="R² poza próbą względem lepszego z dwóch modeli bez stablecoinów; "
            "odcinki: przedział 90%",
            source="opracowanie własne.",
        ),
    )

    for _, row in usdt.iterrows():
        label = f"{row['Rachunek kapitałowy']}, {row['Horyzont (mies.)']} mies."
        out.quote(
            SECTION,
            {
                f"{label}: R² premia MFW": (row["R² premia MFW"], 2),
                f"{label}: R² premia USDT": (row["R² premia USDT"], 2),
                f"{label}: p CW premia USDT": (row["p CW (premia USDT a A)"], 3),
            },
        )
    for _, row in difference.iterrows():
        label = f"różnica β, {row['Próba']}, {row['Horyzont (mies.)']} mies."
        out.quote(SECTION, {label: (row["Różnica"], 2), f"{label}, p": (row["p bootstrap"], 3)})
    for _, row in currencies.iterrows():
        label = f"waluty, {row['Punkt odniesienia']}, {row['Horyzont (mies.)']} mies., p"
        out.quote(SECTION, {label: (row["p permutacyjne"], 3)})
    better, high = episodes["Model B lepszy"] == "tak", episodes["Wysoka premia"] == "tak"
    half = cases[6].set_index("month")
    out.quote(
        SECTION,
        {
            "epizody": (len(episodes), 0),
            "epizody z wysoką premią": (high.sum(), 0),
            "epizody z wysoką premią, model B lepszy": ((better & high).sum(), 0),
            "epizody z niską premią, model B lepszy": ((better & ~high).sum(), 0),
            "Boliwia: premia najwyższa": (half["premium"].max(), 1),
            "Boliwia: zmiana w pół roku": (half["target"].max(), 1),
        },
    )
