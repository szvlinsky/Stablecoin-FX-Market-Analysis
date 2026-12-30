"""Sekcja 8: czy główny wynik zależy od wyboru premii, dwóch krajów albo sposobu porównania.

Uzupełnia test H2 (premia z cen USDT, waluty z równą wagą, epizody, Boliwia) i zestawia wszystkie
części pracy na jednej skali.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
from joblib import Parallel, delayed  # type: ignore[import-untyped]

from fxstable.features.hypotheses.inputs import DAY, official_rate, p2p_prices
from fxstable.features.hypotheses.monthly import month_code
from fxstable.features.hypotheses.specs import BAROMETER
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
from fxstable.modeling.settings import ExperimentConfig
from fxstable.report.argentina import overnight_forecasts, weekend_forecasts, weekends
from fxstable.report.barometer import ACCOUNTS, TWO, WITHOUT, monthly_frames
from fxstable.report.bolivia import colombian_forecasts, official_forecasts
from fxstable.report.daily_panel import DailyPanel
from fxstable.report.inputs import Inputs
from fxstable.report.monthly_models import MODELS, wide_frames
from fxstable.report.output import Output
from fxstable.report.rule import beats_both
from fxstable.viz import charts, theme

SECTION = "8 synteza"
NEVER = np.iinfo(np.int64).max  # `resolved` wierszy, na których model się nie uczy
FULL_MONTH = 15  # najmniej dni z notowaniem USDT w miesiącu
ENOUGH = 12  # najmniej miesięcy prognoz, by ocenić jedną walutę
PEG, PEG_END = 6.96, pd.Timestamp("2026-06-29")  # stały kurs boliviano i pierwszy dzień bez niego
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
        swapped = merged.assign(premium=merged["usdt"], resolved=NEVER)
        both = pd.concat([merged, swapped.dropna(subset=["premium"])])
        result = recursive_forecast(
            both.reset_index(drop=True),
            "target",
            BAROMETER["B"],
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
                        y, used["model_a"], used["model_usdt"], dates, horizon=h
                    )[1],
                }
            )
    return pd.DataFrame(rows)


def _unseen_country(frame: pd.DataFrame, columns: list[str], cfg: ExperimentConfig) -> pd.Series:
    """Prognozy dla zamkniętego kraju spoza danych do nauki; ARS i NGN są pomijane razem."""
    start = month_code(f"{cfg.test_start:%Y-%m}")
    names = frame.loc[(frame["account"] == "closed") & (frame["origin"] >= start), "currency"]

    def one(block: list[str]) -> pd.Series:
        inside = frame["currency"].isin(block)
        hidden = frame.assign(resolved=frame["resolved"].where(~inside, NEVER))
        found = recursive_forecast(
            hidden, "target", columns, linear, start=start, min_train=cfg.min_train
        )
        return found[inside.to_numpy()]

    blocks = [TWO, *([name] for name in names.unique() if name not in TWO)]
    done = Parallel(n_jobs=8, prefer="threads")(delayed(one)(block) for block in blocks)
    forecasts: pd.Series = pd.concat(list(done)).reindex(frame.index)
    return forecasts


def _checks(
    data: Inputs, frames: Frames, with_usdt: Frames
) -> tuple[pd.DataFrame, dict[str, float]]:
    """H2: trend zamiast premii, kraj spoza próby, premia z cen USDT i bardziej złożone modele."""
    cfg, trend = data.experiment("barometer"), "momentum_12"
    start = month_code(f"{cfg.test_start:%Y-%m}")
    rows, unseen, wide = [], {}, wide_frames(data)
    for h, frame in frames.items():
        with_trend = frame.dropna(subset=[trend]).reset_index(drop=True)
        hidden = frame.copy()
        for version, columns in BAROMETER.items():
            name = f"model_{version.lower()}"
            with_trend[name] = recursive_forecast(
                with_trend,
                "target",
                [*columns, trend],
                linear,
                start=start,
                min_train=cfg.min_train,
            )
            hidden[name] = _unseen_country(frame, columns, cfg)
        for currency in TWO:
            one = hidden[hidden["currency"] == currency].dropna(subset=["model_b"])
            for name, forecast in {"A": one["model_a"], "B": one["model_b"]}.items():
                unseen[f"{currency}, {h} mies., R² {name}"] = r2_oos(
                    one["target"], one["rw"], forecast
                )
        cases = {
            "wynik główny": frame,
            "z trendem kursu z 12 miesięcy": with_trend,
            "kraj nieznany modelowi": hidden,
            "premia z cen USDT": with_usdt[h].assign(model_b=with_usdt[h]["model_usdt"]),
        }
        for model in MODELS if h in wide else ():
            names = {f"{model}_A": "model_a", f"{model}_B": "model_b"}
            cases[f"szerszy zestaw cech, {model}"] = wide[h].rename(columns=names)
        for label, case in cases.items():
            closed = case[case["account"] == "closed"]
            row: dict[str, object] = {"Wariant": label, "Horyzont (mies.)": h}
            for prefix, used in {
                "": closed,
                f"{WITHOUT}: ": closed[~closed["currency"].isin(TWO)],
            }.items():
                found = beats_both(used, "model_a", "model_b", horizon=h)
                row |= {
                    f"{prefix}R² A": found["r2_a"],
                    f"{prefix}R² B": found["r2_b"],
                    f"{prefix}p CW (B a oba)": found["p_cw"],
                }
            rows.append(row)
    order = {name: i for i, name in enumerate(dict.fromkeys(row["Wariant"] for row in rows))}
    table = pd.DataFrame(rows).sort_values("Wariant", key=lambda c: c.map(order), kind="stable")
    return table.reset_index(drop=True), unseen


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


def closing(monthly: pd.DataFrame) -> pd.DataFrame:
    """Dokłada zmianę kursu równoległego w oknie celu (`parallel`) i premię na jego końcu (`left`).

    Premia to różnica logarytmów obu kursów, więc zmienia się o `parallel - target`: znika, gdy
    dogania ją kurs oficjalny albo gdy wraca kurs równoległy.
    """
    frame = monthly.sort_values(["currency", "origin"]).reset_index(drop=True)
    level = frame["log_rate"] + frame["premium"]
    h = int(frame["horizon"].iloc[0])
    later, first, left = (
        values.groupby(frame["currency"]).shift(-lead)
        for values, lead in ((level, 1 + h), (level, 1), (frame["premium"], 1 + h))
    )
    return frame.assign(parallel=later - first, left=left)


def _who_closes_the_gap(data: Inputs) -> pd.DataFrame:
    """Reakcja obu kursów na premię (efekty stałe walut): który z nich domyka lukę."""
    monthly, rows = data.hypothesis("monthly"), []
    moves = {"target": "kurs oficjalny", "parallel": "kurs równoległy", "left": "pozostała premia"}
    for h in data.experiment("barometer").horizons:
        frame = closing(monthly[monthly["horizon"] == h])
        frame = frame.dropna(subset=[*moves, *BAROMETER["B"], "account"])
        for account, label in ACCOUNTS.items():
            group = frame[frame["account"] == account]
            for name, used in {label: group, f"{label}, {WITHOUT}": _without_two(group)}.items():
                row: dict[str, object] = {"Rachunek kapitałowy": name, "Horyzont (mies.)": h}
                for target, move in moves.items():
                    columns = ["premium", "momentum_3"]
                    fit = clustered_ols(used, target, columns, "currency", within=True)
                    row[f"β: {move}"] = fit.loc["premium", "beta"]
                    row[f"p: {move}"] = wild_cluster_p(used, target, columns, "currency")
                rows.append(row | {"Waluty": used["currency"].nunique(), "Obserwacje": len(used)})
    return pd.DataFrame(rows).sort_values("Rachunek kapitałowy", kind="stable", ignore_index=True)


def _without_two(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[~frame["currency"].isin(TWO)]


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
    offers = p2p_prices(data.silver, "binance_p2p", "BOB").tz_localize(None)
    price = pct_log(offers.resample("D").median())
    price = price - _dollar_price(data)[1].reindex(price.index).fillna(0)
    rate = official_rate(data.silver, "bolivia", "BOB")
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
                "resolved": NEVER,
            }
        ).dropna()
        both = pd.concat([frame[frame["currency"] != "BOB"], case], ignore_index=True)
        for version, columns in BAROMETER.items():
            both[f"model_{version.lower()}"] = recursive_forecast(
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
    cases: list[tuple[str, str, pd.DataFrame, int]] = []
    for h, frame in daily.items():
        cases.append(("open", f"H1: cztery waluty, {h} d.", frame, h))
    for h, frame in frames.items():
        cases.append(
            ("open", f"H2: rachunek otwarty, {h} mies.", frame[frame["account"] == "open"], h)
        )
    week = weekend_forecasts(weeks.reset_index(drop=True))
    cases.append(("open", "Weekendy, kurs EBC, sześć walut", week, 1))
    colombian = colombian_forecasts(data, market=True).drop(columns=["ar", "usdt"])
    cases.append(("open", "Kolumbia, kurs TRM", colombian.assign(rw=0.0), 1))
    for h, frame in frames.items():
        group = frame[frame["account"] == "closed"]
        cases.append(("closed", f"H2: rachunek zamknięty, {h} mies.", group, h))
    for rate, (panel, _) in rates.items():
        cases.append(("closed", f"H3: Argentyna, {rate}", panel, 1))
    cases.append(("closed", "H4: Boliwia, kurs oficjalny", official_forecasts(data), 1))
    rows = {}
    for market, label, frame, h in cases:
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
            **beats_both(used, "a", "b", horizon=h),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def build(data: Inputs, out: Output) -> None:
    theme.use()
    frames = monthly_frames(data)
    tests = {h: frame.dropna(subset=["model_b"]) for h, frame in frames.items()}

    with_usdt = _with_usdt(data, frames)
    usdt = _usdt_premium(with_usdt)
    out.table("8_1_premia_usdt", usdt, digits={"p CW (premia USDT a A)": 3})
    checks, unseen = _checks(data, frames, with_usdt)
    out.table("8_7_sprawdziany", checks, digits={str(c): 3 for c in checks if "p CW" in str(c)})
    out.quote(SECTION, {f"nieznany kraj, {name}": (value, 2) for name, value in unseen.items()})
    difference = _difference(frames)
    out.table("8_2_wspolny_test", difference, digits={"p bootstrap": 3})
    gap = _who_closes_the_gap(data)
    out.table("8_8_kto_domyka_luke", gap, digits={str(c): 3 for c in gap if "p: " in str(c)})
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
                "R² A": overview["r2_a"].to_numpy(float),
                "R² B": overview["r2_b"].to_numpy(float),
                "R² ponad lepszy z prostych modeli": overview["r2_oos"].to_numpy(float),
                "90% od": overview["ci_low"].to_numpy(float),
                "90% do": overview["ci_high"].to_numpy(float),
                "p CW (B a oba)": overview["p_cw"].to_numpy(float),
                "Obserwacje": overview["n"].to_numpy(int),
            }
        ),
        digits={"p CW (B a oba)": 3},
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
    for _, row in gap.iterrows():
        label = f"luka, {row['Rachunek kapitałowy']}, {row['Horyzont (mies.)']} mies."
        moves_of_gap = [str(name) for name in gap if str(name).startswith(("β", "p:"))]
        digits = {name: 2 if name.startswith("β") else 3 for name in moves_of_gap}
        out.quote(SECTION, {f"{label}, {name}": (row[name], digits[name]) for name in digits})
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
