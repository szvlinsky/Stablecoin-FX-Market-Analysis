"""Sekcja 4 (H2): premia krypto MFW a kurs oficjalny według otwartości rachunku kapitałowego."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from fxstable.features.hypotheses.monthly import devaluation_ahead, month_code
from fxstable.features.hypotheses.specs import BAROMETER
from fxstable.modeling.evaluation import (
    auroc,
    clustered_ols,
    diebold_mariano,
    event_share,
    mae_gain,
    r2_oos,
    recursive_forecast,
    score,
    wild_cluster_p,
)
from fxstable.modeling.metrics import clark_west, holm
from fxstable.modeling.models import linear
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output
from fxstable.report.rule import beats_both
from fxstable.viz import charts, theme

ACCOUNTS = {"closed": "zamknięty", "open": "otwarty"}
LEVELS = {"high": "wysoka premia", "low": "niska premia"}
TWO = ["ARS", "NGN"]  # dwie gospodarki, z których pochodzi większość poprawy
WITHOUT = "bez ARS i NGN"
EDGES = [-100, 0, 2, 5, 10, 20, 40, np.inf]
WARNINGS = [5, 10, 20]  # progi premii (%) jako sygnału ostrzegawczego
QUIET = 6  # miesiące poniżej progu, po których jego przekroczenie jest nowym ostrzeżeniem
BUCKETS = ["poniżej 0%", "0–2%", "2–5%", "5–10%", "10–20%", "20–40%", "powyżej 40%"]
SOURCE = "opracowanie własne na danych MFW WP-CPER."


def _interval(row: Mapping[Any, Any] | pd.Series) -> str:
    return f"[{theme.number(row['ci_low'])}; {theme.number(row['ci_high'])}]"


def monthly_frames(data: Inputs) -> dict[int, pd.DataFrame]:
    """Panel miesięczny z prognozami `barometer`; brak prognozy oznacza okres uczenia."""
    monthly, frames = data.hypothesis("monthly"), {}
    for h in data.experiment("barometer").horizons:
        frame = monthly[monthly["horizon"] == h]
        frame = frame.dropna(subset=["target", "momentum_3", "premium"]).reset_index(drop=True)
        frame = data.with_forecasts(frame, "barometer", h, "official_rate")
        frames[h] = frame.rename(columns={"OLS_A": "model_a", "OLS_B": "model_b"}).assign(rw=0.0)
    return frames


def _main(tests: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for h, test in tests.items():
        for account in ACCOUNTS:
            group = test[test["account"] == account]
            y, dates, rw = group["target"], group["origin"], group["rw"]
            first, second = group["model_a"], group["model_b"]
            joint = beats_both(group, "model_a", "model_b", horizon=h)
            rows.append(
                {
                    "account": account,
                    "horizon": h,
                    "currencies": group["currency"].nunique(),
                    "r2_a": r2_oos(y, rw, first),
                    "p_b_a": diebold_mariano(y, first, second, dates, horizon=h)[1],
                    "p_cw": clark_west(y, rw, second, dates, horizon=h)[1],
                    "p_cw_a": clark_west(y, first, second, dates, horizon=h)[1],
                    "p_dm_both": joint["p_dm"],
                    "p_cw_both": joint["p_cw"],
                    **score(group, "target", "rw", "model_b", horizon=h),
                }
            )
    table = pd.DataFrame(rows).astype({"n": int})
    return table.assign(
        p_holm=holm(table["p_cw"]),
        p_dm_holm=holm(table["p"]),
        p_a_holm=holm(table["p_cw_a"]),
        p_both_holm=holm(table["p_cw_both"]),
    )


def _main_shown(main: pd.DataFrame) -> pd.DataFrame:
    shown = pd.DataFrame(
        {
            "Rachunek kapitałowy": main["account"].map(ACCOUNTS),
            "Horyzont (mies.)": main["horizon"],
            "Waluty": main["currencies"],
            "Obserwacje": main["n"],
            "R² model A": main["r2_a"],
            "R² model B": main["r2_oos"],
            "90% przedział (B)": main.apply(_interval, axis=1),
            "DM": main["dm"],
            "p DM (B a błądzenie losowe)": main["p"],
            "p DM (B a A)": main["p_b_a"],
            "p CW (B a błądzenie losowe)": main["p_cw"],
            "p CW po korekcie Holma": main["p_holm"],
            "p CW (B a A)": main["p_cw_a"],
            "p CW (B a A) po korekcie Holma": main["p_a_holm"],
            "p DM (B a oba)": main["p_dm_both"],
            "p CW (B a oba)": main["p_cw_both"],
            "p CW (B a oba) po korekcie Holma": main["p_both_holm"],
        }
    )
    return shown.sort_values(["Rachunek kapitałowy", "Horyzont (mies.)"], ascending=[False, True])


def _two_dimensions(test: pd.DataFrame) -> pd.DataFrame:
    """Otwartość rachunku razy wysokość premii, horyzont 6 miesięcy."""
    rows = []
    for account, name in ACCOUNTS.items():
        for level, label in LEVELS.items():
            group = test[(test["account"] == account) & (test["premium_level"] == level)]
            result = score(group, "target", "rw", "model_b", horizon=6)
            rows.append(
                {
                    "Grupa": f"rachunek {name}, {label}",
                    "Waluty": group["currency"].nunique(),
                    "Obserwacje": int(result["n"]),
                    "R² model B": result["r2_oos"],
                    "90% przedział": _interval(result),
                    "p": result["p"],
                }
            )
    return pd.DataFrame(rows)


def _buckets(events: pd.DataFrame) -> pd.DataFrame:
    """Częstość dużego osłabienia waluty w przedziałach wysokości premii."""
    bucket = pd.cut(events["premium_pct"], EDGES, labels=BUCKETS)
    rows = {}
    for label, group in events.groupby(bucket, observed=True):
        currencies = group["currency"].nunique()
        result = event_share(group["event"], group["currency"])
        if currencies < 5:  # losowanie kilku walut nie daje przedziału
            result |= {"ci_low": np.nan, "ci_high": np.nan}
        rows[f"{label} (n = {theme.number(len(group), 0)})"] = {**result, "waluty": currencies}
    return pd.DataFrame(rows).T


def _signals(events: pd.DataFrame) -> pd.DataFrame:
    closed = events["account"] == "closed"
    samples = {
        "wszystkie waluty": events,
        "rachunek zamknięty": events[closed],
        "rachunek zamknięty, bez ARS i NGN": events[closed & ~events["currency"].isin(TWO)],
    }
    rows = []
    for name, group in samples.items():
        row = {"Próba": name, "Obserwacje": len(group), "Zdarzenia": int(group["event"].sum())}
        for column, label in {"premium": "premia", "momentum_3": "zmiana kursu z 3 mies."}.items():
            result = auroc(group["event"], group[column], group["currency"])
            row[f"AUROC: {label}"] = result["auroc"]
            row[f"90% przedział ({label})"] = _interval(result)
        rows.append(row)
    return pd.DataFrame(rows)


def warning_panel(data: Inputs) -> pd.DataFrame:
    """Waluta x miesiąc: premia, jej maksimum z poprzednich miesięcy i późniejsze osłabienie.

    Nowe ostrzeżenie to `premium_pct` powyżej progu i `before` nie wyższe od niego. Liczenie każdego
    miesiąca z wysoką premią zawyża trafność: kilkuletni epizod w Argentynie daje kilkadziesiąt
    trafień, choć decyzję podejmuje się raz, na początku.
    """
    monthly = data.hypothesis("monthly")
    panel = monthly[monthly["horizon"] == 3].sort_values(["currency", "origin"], ignore_index=True)
    panel["premium_pct"] = 100 * np.expm1(panel["premium"] / 100)
    groups, size = panel.groupby("currency"), data.settings.hypotheses.monthly.event_size_pct
    for months in (6, 12):
        panel[f"hit_{months}"] = groups["log_rate"].transform(
            devaluation_ahead, months=months, size_pct=size
        )
    panel["before"] = groups["premium_pct"].transform(
        lambda level: level.shift(1).rolling(QUIET, min_periods=QUIET).max()
    )
    return panel.dropna(subset=["premium_pct", "before"])


def _warnings(panel: pd.DataFrame) -> pd.DataFrame:
    samples = {
        "wszystkie waluty": panel,
        WITHOUT: panel[~panel["currency"].isin(TWO)],
        "rachunek zamknięty": panel[panel["account"] == "closed"],
    }
    rows = []
    for name, group in samples.items():
        for threshold in WARNINGS:
            usual = group[group["before"] <= threshold]
            alarm = usual[usual["premium_pct"] > threshold]
            row: dict[str, Any] = {"Próba": name, "Próg premii (%)": threshold}
            row |= {"Ostrzeżenia": len(alarm), "Waluty": alarm["currency"].nunique()}
            for months in (6, 12):
                hit = alarm[f"hit_{months}"].dropna()
                row[f"Znany wynik, {months} mies."] = len(hit)
                row[f"Trafne, {months} mies."] = int(hit.sum())
                row[f"Trafne, {months} mies. (%)"] = 100 * hit.mean()
                row[f"Zwykła częstość, {months} mies. (%)"] = 100 * usual[f"hit_{months}"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def _scale(tests: Mapping[int, pd.DataFrame]) -> dict[str, tuple[float, int]]:
    """Czy wyższa premia zapowiada większe osłabienie, gdy osłabienie w ogóle nastąpiło."""
    test = tests[6]
    events = test[(test["devaluation"] == 1) & (test["account"] == "closed")]
    few = events[~events["currency"].isin(TWO)]
    return {
        f"skala, {name}, korelacja rang": (group["premium"].corr(group["target"], "spearman"), 2)
        for name, group in {"rachunek zamknięty": events, WITHOUT: few}.items()
    }


def _absolute_errors(tests: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Miara, w której kilka największych dewaluacji nie dostaje dodatkowej wagi."""
    closed, opened = ACCOUNTS["closed"], ACCOUNTS["open"]
    rows = []
    for name in (closed, f"{closed}, bez ARS i NGN", opened):
        for h, test in tests.items():
            used = test[test["account"] == ("open" if name == opened else "closed")]
            if "bez" in name:
                used = used[~used["currency"].isin(TWO)]
            y, rw = used["target"], used["rw"]
            rows.append(
                {
                    "Rachunek kapitałowy": name,
                    "Horyzont (mies.)": h,
                    "R² model A": r2_oos(y, rw, used["model_a"]),
                    "R² model B": r2_oos(y, rw, used["model_b"]),
                    "Mniejszy błąd bezwzględny, A (%)": 100 * mae_gain(y, rw, used["model_a"]),
                    "Mniejszy błąd bezwzględny, B (%)": 100 * mae_gain(y, rw, used["model_b"]),
                    "Obserwacje": len(used),
                }
            )
    return pd.DataFrame(rows)


def _separate_estimation(data: Inputs, frames: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Te same modele szacowane osobno w każdej grupie krajów, a nie wspólnie.

    Sprawdza, czy przewaga modelu B nad A przy otwartym rachunku nie bierze się tylko z tego, że
    wielkie dewaluacje w krajach zamkniętych zmieniają wspólne współczynniki.
    """
    cfg = data.experiment("barometer")
    rows = []
    for account, label in ACCOUNTS.items():
        for h, frame in frames.items():
            group = frame[frame["account"] == account].reset_index(drop=True)
            start = month_code(f"{cfg.test_start:%Y-%m}")
            first, second = (
                recursive_forecast(
                    group, "target", names, linear, start=start, min_train=cfg.min_train
                )
                for names in BAROMETER.values()
            )
            done = second.notna()
            y, dates = group.loc[done, "target"], group.loc[done, "origin"]
            first, second = first[done], second[done]
            rows.append(
                {
                    "Rachunek kapitałowy": label,
                    "Horyzont (mies.)": h,
                    "R² model A": r2_oos(y, 0 * y, first),
                    "R² model B": r2_oos(y, 0 * y, second),
                    "p DM (B a A)": diebold_mariano(y, first, second, dates, horizon=h)[1],
                    "p CW (B a A)": clark_west(y, first, second, dates, horizon=h)[1],
                    "Obserwacje": len(y),
                }
            )
    return pd.DataFrame(rows)


def _panel_fits(frames: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Regresja z efektami stałymi walut; p z błędów klastrowanych i z wild bootstrap."""
    rows = []
    for name in ("zamknięty", "zamknięty, bez ARS i NGN", "otwarty"):
        for h, frame in frames.items():
            group = frame[frame["account"] == ("open" if name == "otwarty" else "closed")]
            if "bez" in name:
                group = group[~group["currency"].isin(TWO)]
            columns = ["premium", "momentum_3"]
            fit = clustered_ols(group, "target", columns, "currency", within=True).loc["premium"]
            counts = (fit["clusters"], fit["n"])
            wild = wild_cluster_p(group, "target", columns, "currency")
            rows.append((name, h, fit["beta"], fit["se"], fit["p"], wild, *counts))
    names = ["Rachunek kapitałowy", "Horyzont (mies.)", "β premii", "Błąd std.", "p", "p bootstrap"]
    table = pd.DataFrame(rows, columns=[*names, "Waluty", "Obserwacje"])
    return table.astype({"Waluty": int, "Obserwacje": int})


def _robustness(test: pd.DataFrame) -> pd.DataFrame:
    closed, median = test[test["account"] == "closed"], test["premium_median_12"]
    last = int(test["month"].dt.year.max())
    checks = {
        "rachunek zamknięty (wynik główny)": closed,
        "bez ARS": closed[closed["currency"] != "ARS"],
        "bez NGN": closed[closed["currency"] != "NGN"],
        "bez ARS i NGN": closed[~closed["currency"].isin(TWO)],
        f"tylko lata 2024–{last}": closed[closed["origin"] >= month_code("2024-01")],
        "obrót krypto co najmniej w 5. decylu": closed[closed["volume_decile"] >= 5],
        "podział według premii > 3%": test[median > 3],
        "podział według premii > 5%": test[test["premium_level"] == "high"],
        "podział według premii > 10%": test[median > 10],
    }
    rows = []
    for name, group in checks.items():
        result = score(group, "target", "rw", "model_b", horizon=6)
        y, rw, second = group["target"], group["rw"], group["model_b"]
        nested = clark_west(y, rw, second, group["origin"], horizon=6)
        rows.append(
            {
                "Wariant": name,
                "Waluty": group["currency"].nunique(),
                "Obserwacje": len(group),
                "R² model B": result["r2_oos"],
                "90% przedział": _interval(result),
                "p DM": result["p"],
                "p CW": nested[1],
            }
        )
    return pd.DataFrame(rows)


def _cumulative_gain(test: pd.DataFrame) -> pd.DataFrame:
    """Narastająca przewaga modelu B nad błądzeniem losowym (% łącznego błędu obu grup)."""
    base = (test["target"] - test["rw"]) ** 2
    gain = base - (test["target"] - test["model_b"]) ** 2
    table = gain.groupby([test["account"], test["month"]]).sum().unstack(0).fillna(0).cumsum()
    return (100 * table / base.sum())[list(ACCOUNTS)].rename(columns=ACCOUNTS)


def build(data: Inputs, out: Output) -> None:
    theme.use()
    monthly = data.hypothesis("monthly")
    frames = monthly_frames(data)
    tests = {h: frame.dropna(subset=["model_b"]) for h, frame in frames.items()}

    latest = monthly[monthly["horizon"] == 3].copy()
    latest["premium_pct"] = 100 * np.expm1(latest["premium"] / 100)
    premium = latest.pivot(index="month", columns="currency", values="premium_pct")
    premium = premium[[*TWO, "UAH"]]
    opened = latest[latest["account"] == "open"].groupby("month")["premium_pct"].median()
    premium["otwarte (mediana)"] = opened
    palette = dict(zip(premium.columns, [*theme.SERIES[:3], theme.NEUTRAL], strict=True))
    out.figure(
        "4_1_premia_w_czasie",
        charts.lines(
            premium[premium.index >= "2019-01-01"],
            colors=palette,
            title="Premia krypto względem kursu oficjalnego",
            subtitle="%, średnie miesięczne",
            source="MFW WP-CPER; Chinn i Ito; opracowanie własne.",
            unit="%",
            zero=True,
        ),
    )

    main = _main(tests)
    shown = _main_shown(main)
    three = {str(c): 3 for c in shown if str(c).startswith("p ")}
    out.table("4_1_wynik_glowny", shown, digits=three)
    cells = _two_dimensions(tests[6])
    out.table("4_2_dwa_wymiary", cells, digits={"p": 3})

    events = latest.rename(columns={"devaluation": "event"})
    events = events.dropna(subset=["event", "premium", "momentum_3"])
    buckets = _buckets(events)
    out.figure(
        "4_3_czestosc_dewaluacji",
        charts.forest(
            buckets,
            estimate="share",
            title="Częstość osłabienia waluty o ponad 10% w ciągu pół roku",
            subtitle="Odsetek miesięcy według wysokości premii; odcinki: przedział 90%",
            source=SOURCE,
            digits=0,
        ),
    )
    signals = _signals(events)
    out.table("4_3_auroc", signals)
    fits = _panel_fits(frames)
    out.table("4_4_regresja_panelowa", fits, digits={"p": 3, "p bootstrap": 3})
    robust = _robustness(tests[6])
    out.table("4_5_odpornosc", robust, digits={"p DM": 3, "p CW": 3})
    warnings = _warnings(warning_panel(data))
    out.table("4_6_progi_ostrzegawcze", warnings, digits=0)
    absolute = _absolute_errors(tests)
    percent = {str(c): 1 for c in absolute if "(%)" in str(c)}
    out.table("4_7_blad_bezwzgledny", absolute, digits=percent)
    separate = _separate_estimation(data, frames)
    out.table("4_8_osobna_estymacja", separate, digits={"p DM (B a A)": 3, "p CW (B a A)": 3})
    gain = _cumulative_gain(tests[6])
    out.figure(
        "4_4_zysk_skumulowany",
        charts.lines(
            gain,
            colors={name: theme.ROLES[key] for key, name in ACCOUNTS.items()},
            title="Skumulowana przewaga modelu B nad błądzeniem losowym",
            subtitle="Horyzont 6 miesięcy, % łącznego błędu obu grup",
            source=SOURCE,
            unit="%",
            zero=True,
        ),
    )

    section, result = "4 barometr", main.set_index(["account", "horizon"])
    closed, area = result.loc["closed"], signals.set_index("Próba")
    beta = fits.set_index(["Rachunek kapitałowy", "Horyzont (mies.)"])
    checks, share = robust.set_index("Wariant"), buckets["share"]
    errors = absolute.set_index(["Rachunek kapitałowy", "Horyzont (mies.)"])
    places = {"R² model A": 2, "R² model B": 2, "p DM (B a A)": 3, "p CW (B a A)": 3}
    for _, row in separate.iterrows():
        label = f"osobno, {row['Rachunek kapitałowy']}, {row['Horyzont (mies.)']} mies."
        out.quote(section, {f"{label}, {c}": (row[c], digits) for c, digits in places.items()})
    for _, sample in warnings.iterrows():
        label = f"premia powyżej {sample['Próg premii (%)']}%, {sample['Próba']}"
        shares = {str(c): sample[str(c)] for c in warnings if "mies. (%)" in str(c)}
        out.quote(section, {f"{label}: {c}": (value, 0) for c, value in shares.items()})
    out.quote(section, _scale(tests))
    for h in frames:
        out.quote(
            section,
            {
                f"R² {h} mies. (%)": (100 * closed["r2_oos"][h], 0),
                f"p DM {h} mies.": (closed.loc[h, "p"], 3),
                f"p CW po korekcie, {h} mies.": (closed.loc[h, "p_holm"], 3),
                f"β {h} mies.": (beta.loc[("zamknięty", h), "β premii"], 2),
                f"β {h} mies. bez ARS i NGN": (
                    beta.loc[("zamknięty, bez ARS i NGN", h), "β premii"],
                    2,
                ),
                f"p {h} mies. bez ARS i NGN": (beta.loc[("zamknięty, bez ARS i NGN", h), "p"], 3),
                f"p bootstrap {h} mies.": (beta.loc[("zamknięty", h), "p bootstrap"], 3),
                f"p bootstrap {h} mies. bez ARS i NGN": (
                    beta.loc[("zamknięty, bez ARS i NGN", h), "p bootstrap"],
                    3,
                ),
                f"p CW (B a A) po korekcie, {h} mies.": (closed.loc[h, "p_a_holm"], 3),
                f"p DM (B a oba), {h} mies.": (closed.loc[h, "p_dm_both"], 3),
                f"p CW (B a oba) po korekcie, {h} mies.": (closed.loc[h, "p_both_holm"], 3),
                f"otwarty: p CW (B a A) po korekcie, {h} mies.": (
                    result.loc[("open", h), "p_a_holm"],
                    3,
                ),
                **{
                    f"{name}, {h} mies., błąd bezwzględny {model} (%)": (
                        errors.loc[(name, h), f"Mniejszy błąd bezwzględny, {model} (%)"],
                        0,
                    )
                    for name in ("zamknięty", "zamknięty, bez ARS i NGN", "otwarty")
                    for model in "AB"
                },
            },
        )
    out.quote(
        section,
        {
            "otwarty: najniższe p CW po korekcie": (result.loc["open"]["p_holm"].min(), 3),
            "najniższe p DM po korekcie": (result["p_dm_holm"].min(), 3),
            "R² bez ARS i NGN": (checks.loc["bez ARS i NGN", "R² model B"], 2),
            "p CW bez ARS i NGN": (checks.loc["bez ARS i NGN", "p CW"], 3),
            "p DM bez ARS i NGN": (checks.loc["bez ARS i NGN", "p DM"], 3),
            "R² od 2024 r.": (robust["R² model B"].iloc[4], 2),
            "R² próg 3%": (checks.loc["podział według premii > 3%", "R² model B"], 2),
            "R² próg 10%": (checks.loc["podział według premii > 10%", "R² model B"], 2),
            "zamknięty i wysoka premia": (cells["R² model B"].iloc[0], 2),
            "zamknięty i niska premia": (cells["R² model B"].iloc[1], 2),
            "częstość: ujemna premia (%)": (share.iloc[0], 0),
            "częstość: 10–20% (%)": (share.iloc[4], 0),
            "częstość: powyżej 40% (%)": (share.iloc[6], 0),
            "waluty z premią powyżej 40%": (buckets["waluty"].iloc[6], 0),
            "AUROC premii": (area.loc["wszystkie waluty", "AUROC: premia"], 2),
            "AUROC zmiany kursu": (
                area.loc["wszystkie waluty", "AUROC: zmiana kursu z 3 mies."],
                2,
            ),
            "AUROC bez ARS i NGN": (
                area.loc["rachunek zamknięty, bez ARS i NGN", "AUROC: premia"],
                2,
            ),
            "skumulowana przewaga, rachunek zamknięty (%)": (gain["zamknięty"].iloc[-1], 0),
        },
    )
