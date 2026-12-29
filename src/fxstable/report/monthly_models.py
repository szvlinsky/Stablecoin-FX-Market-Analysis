"""Sekcja 5 (H2): czy modele z pełnym zestawem cech i strojeniem są lepsze od prostej regresji."""

from __future__ import annotations

import pandas as pd

from fxstable.features.hypotheses.monthly import month_code
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output

MODELS = ("OLS", "Ridge", "XGBoost")
ACCOUNTS = {"closed": "zamknięty", "open": "otwarty"}
SHOWN = 6  # horyzont (mies.) pokazywany w szczegółach


def wide_frames(data: Inputs) -> dict[int, pd.DataFrame]:
    """Horyzont -> prognozy z szerszego zestawu cech, kolumny `OLS_A`, `OLS_B` itd."""
    monthly, frames = data.hypothesis("monthly"), {}
    for h in data.experiment("monthly").horizons:
        frame = monthly[monthly["horizon"] == h].dropna(subset=["target", "premium", "momentum_12"])
        frame = data.with_forecasts(frame.reset_index(drop=True), "monthly", h, "official_rate")
        frames[h] = frame.assign(rw=0.0)
    return frames


def _penalty(data: Inputs) -> pd.DataFrame:
    """Kara Ridge i R² walidacyjne wybrane na początku każdego roku testowego."""
    blocks = {
        v: data.chosen("monthly", SHOWN, "official_rate", "Ridge", v).set_index("begin")
        for v in "AB"
    }
    years = [str((int(begin) - 1) // 12) for begin in blocks["A"].index]
    table = pd.DataFrame({"Rok": years})
    for version, chosen in blocks.items():
        table[f"α model {version}"] = chosen["alpha"].to_numpy()
    for version, chosen in blocks.items():
        table[f"R² walidacyjne {version} (%)"] = 100 * (1 - chosen["validation_loss"].to_numpy())
    return table


def _results(data: Inputs) -> pd.DataFrame:
    order = ["group", "horizon", "model"]
    saved = data.measures("monthly").sort_values(order, ignore_index=True)
    return pd.DataFrame(
        {
            "Rachunek": saved["group"].map(ACCOUNTS),
            "Horyzont (mies.)": saved["horizon"],
            "Model": saved["model"],
            "R² A": saved["r2_a"],
            "R² B": saved["r2_b"],
            "p DM (B a A)": saved["p_dm_b_vs_a"],
            "p DM (B a błądzenie losowe)": saved["p_dm_b_vs_rw"],
            "p CW (B a błądzenie losowe)": saved["p_cw"],
            "p CW po korekcie Holma": saved["p_cw_holm"],
            "Obserwacje": saved["n"],
        }
    )


def build(data: Inputs, out: Output) -> None:
    frames = wide_frames(data)
    penalty = _penalty(data)
    digits = {"α model A": 0, "α model B": 0}
    digits |= {"R² walidacyjne A (%)": 1, "R² walidacyjne B (%)": 1}
    out.table("5_1_kara_ridge", penalty, digits=digits)
    results = _results(data)
    three = {str(c): 3 for c in results if str(c).startswith("p ")}
    out.table("5_2_modele_panel", results, digits=three)

    group = frames[SHOWN]
    start = month_code(f"{data.experiment('monthly').test_start:%Y-%m}")
    before = group.loc[group["resolved"] <= start, "target"].max()
    group = group[(group["account"] == "closed") & group["OLS_A"].notna()]
    largest = group.nlargest(20, "target")
    names = {"target": "rzeczywista zmiana"} | {f"{m}_B": f"prognoza {m}" for m in MODELS}
    values = group[list(names)]
    sizes = pd.DataFrame(
        {
            "20 największych osłabień": values.loc[largest.index].mean(),
            "pozostałe miesiące": values.drop(largest.index).mean(),
            "najwyższa wartość": values.max(),
        }
    ).rename(index=names)
    out.table("5_3_najwieksze_dewaluacje", sizes.rename_axis("Średnia").reset_index(), digits=1)

    alarms = group.nlargest(6, "XGBoost_B")
    by_model = results.set_index(["Rachunek", "Horyzont (mies.)", "Model"])
    best_open = by_model.loc["otwarty", ["R² A", "R² B"]].max(axis=None)
    corrected = by_model["p CW po korekcie Holma"]
    ols, xgb = (by_model.loc["zamknięty"].loc[SHOWN].loc[name] for name in ("OLS", "XGBoost"))
    mean, top = sizes["20 największych osłabień"], sizes["najwyższa wartość"]
    out.quote(
        "5 modele miesięczne",
        {
            "kara B na początku": (penalty["α model B"].iloc[0], 0),
            "kara B na końcu": (penalty["α model B"].iloc[-1], 0),
            "walidacja B na początku (%)": (penalty["R² walidacyjne B (%)"].iloc[0], 1),
            "walidacja B na końcu (%)": (penalty["R² walidacyjne B (%)"].iloc[-1], 1),
            "walidacja A na końcu (%)": (penalty["R² walidacyjne A (%)"].iloc[-1], 1),
            "OLS A": (ols["R² A"], 2),
            "OLS B": (ols["R² B"], 2),
            "OLS p DM (B a A)": (ols["p DM (B a A)"], 3),
            "XGBoost A": (xgb["R² A"], 2),
            "XGBoost B": (xgb["R² B"], 2),
            "XGBoost p DM (B a A)": (xgb["p DM (B a A)"], 3),
            "najlepszy wynik przy otwartym rachunku": (best_open, 2),
            "ARS i NGN wśród 20 osłabień": (largest["currency"].isin(["ARS", "NGN"]).sum(), 0),
            "największa zmiana przed testem": (before, 1),
            "największa zmiana w teście": (top["rzeczywista zmiana"], 1),
            "średnia rzeczywista": (mean["rzeczywista zmiana"], 1),
            "średnia OLS": (mean["prognoza OLS"], 1),
            "średnia XGBoost": (mean["prognoza XGBoost"], 1),
            "najwyższe prognozy XGBoost, od": (alarms["XGBoost_B"].min(), 0),
            "najwyższe prognozy XGBoost, do": (alarms["XGBoost_B"].max(), 0),
            "rzeczywista zmiana po nich": (alarms["target"].mean(), 0),
            "w tym ARS": ((alarms["currency"] == "ARS").sum(), 0),
            "p CW po korekcie, najniższe": (corrected["zamknięty"].min(), 3),
            "p CW po korekcie, najwyższe": (corrected["zamknięty"].max(), 3),
        },
    )
