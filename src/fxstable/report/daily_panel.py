"""Sekcja 3 (H1): prognozy w panelu dziennym, stałe walut, SHAP i odporność."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from fxstable.modeling.evaluation import bootstrap_r2, diebold_mariano, r2_oos, recursive_forecast
from fxstable.modeling.experiments import Task, pooled_task
from fxstable.modeling.metrics import clark_west, holm, rmse_vs_rw
from fxstable.modeling.models import linear
from fxstable.modeling.settings import ExperimentName
from fxstable.report.explain import mean_abs_shap
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output, Quotes
from fxstable.viz import charts, theme

MODELS = ("OLS", "Ridge", "XGBoost")
KEYS = ["Horyzont (dni)", "Model"]
GROUPS = {
    "historia kursu": ["base", "fx_range", "calendar"],
    "ryzyko globalne i stopy USA": ["risk", "us_macro", "global_risk"],
    "różnica stóp procentowych": ["carry"],
    "surowce": ["commodities"],
    "premia stablecoina": ["premium", "premium_cons", "cross_venue", "weekend"],
    "podaż stablecoinów": ["supply", "supply_chain"],
    "kurs stablecoina do dolara": ["peg"],
    "zmienność i nastroje na rynku krypto": ["crypto_range", "sentiment"],
}
COIN = [
    "premia stablecoina", "podaż stablecoinów", "kurs stablecoina do dolara",
    "zmienność i nastroje na rynku krypto",
]  # fmt: skip
INSIDE = ["AUC A w obrębie waluty", "AUC B w obrębie waluty"]


class DailyPanel:
    """Zadania H1 z prognozami zapisanymi przez `evaluate` (nic nie jest strojone ponownie)."""

    def __init__(self, data: Inputs) -> None:
        self.data, self.cfg = data, data.experiment("daily")
        self.start = self.cfg.test_start.toordinal()
        self.currencies = list(data.settings.features.scopes["pooled"].currencies)
        self.identity = [f"is_{currency}" for currency in self.currencies]
        self.tasks = {h: pooled_task(data.store, self.currencies, h) for h in self.cfg.horizons}
        self.returns = {h: self._test(task, "daily") for h, task in self.tasks.items()}
        self.directions = {
            h: self._test(
                pooled_task(data.store, self.currencies, h, "classification"), "direction"
            )
            for h in data.experiment("direction").horizons
        }

    def _test(self, task: Task, experiment: ExperimentName) -> pd.DataFrame:
        frame = self.data.with_forecasts(task.panel, experiment, task.horizon, task.name)
        return frame.dropna(subset=[f"{model}_B" for model in MODELS]).assign(rw=0.0)

    def ols(self, task: Task, extra: Sequence[str], min_train: int) -> dict[str, pd.Series]:
        """Prognozy A i B regresji z małym zestawem cech i podanymi stałymi."""
        return {
            version: recursive_forecast(
                task.panel,
                "target",
                [*self.data.store.columns(f"small_{version.lower()}"), *extra],
                linear,
                start=self.start,
                min_train=min_train,
                refit_every=self.cfg.ols_refit_every,
            )
            for version in "AB"
        }


def _pair(panel: pd.DataFrame, pair: dict[str, pd.Series], begin: int, h: int) -> list[float]:
    """R² A, R² B i p Clarka-Westa na dniach od `begin`, w których prognoza istnieje."""
    done = pair["B"].notna() & (panel["origin"] >= begin)
    y, dates, first, second = (
        column[done] for column in (panel["target"], panel["origin"], pair["A"], pair["B"])
    )
    p_value = clark_west(y, first, second, dates, horizon=h)[1]
    return [r2_oos(y, 0 * y, first), r2_oos(y, 0 * y, second), p_value]


def _overview(panel: DailyPanel) -> pd.DataFrame:
    rows = {}
    for currency, used in panel.tasks[1].panel.groupby("currency"):
        early = used["origin"] < panel.start
        rows[str(currency)] = {
            "Mediana premii (%)": 100 * used["prem_level"].median(),
            "90% dni z premią od (%)": 100 * used["prem_level"].quantile(0.05),
            "do (%)": 100 * used["prem_level"].quantile(0.95),
            "Odch. std. zmiany dziennej (%)": used["target"].std(),
            "Średnia zmiana roczna (%)": 252 * used["target"].mean(),
            "Dni do 2024 r.": int(early.sum()),
            "Dni w teście": int((~early).sum()),
        }
    table = pd.DataFrame(rows).T.loc[panel.currencies]
    return table.astype({"Dni do 2024 r.": int, "Dni w teście": int})


def _returns(panel: DailyPanel) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabela wyników oraz zmniejszenie błędu modelu B względem A z przedziałem."""
    rows: list[dict[str, Any]] = []
    gains: dict[str, dict[str, float]] = {}
    for h, test in panel.returns.items():
        y, dates, rw = test["target"], test["origin"], test["rw"]
        for model in MODELS:
            first, second = test[f"{model}_A"], test[f"{model}_B"]
            low, high = bootstrap_r2(y, first, second, test["cluster"])
            gains[f"{model}, {h} dni" if h > 1 else f"{model}, 1 dzień"] = {
                "r2_oos": 100 * r2_oos(y, first, second),
                "ci_low": 100 * low,
                "ci_high": 100 * high,
            }
            rows.append(
                {
                    "Horyzont (dni)": h,
                    "Model": model,
                    "R² A": r2_oos(y, rw, first),
                    "R² B": r2_oos(y, rw, second),
                    "RMSE B / RMSE błądzenia": rmse_vs_rw(y, second),
                    "p DM (B a błądzenie)": diebold_mariano(y, rw, second, dates, horizon=h)[1],
                    "p DM (B a A)": diebold_mariano(y, first, second, dates, horizon=h)[1],
                    "p CW (B a A)": clark_west(y, first, second, dates, horizon=h)[1],
                }
            )
    table = pd.DataFrame(rows)
    table["p CW po korekcie Holma"] = holm(table["p CW (B a A)"])
    table["Obserwacje"] = [len(test) for test in panel.returns.values() for _ in MODELS]
    return table, pd.DataFrame(gains).T


def _directions(panel: DailyPanel) -> pd.DataFrame:
    rows = []
    for h, test in panel.directions.items():
        up = (test["target"] > 0).astype(int)
        groups = [g.index for _, g in test.groupby("currency") if up[g.index].nunique() == 2]
        for model in MODELS:
            signals = {version: test[f"{model}_{version}"] for version in "AB"}
            statistic, p_value = diebold_mariano(
                test["target"], signals["A"], signals["B"], test["origin"], horizon=h
            )
            row: dict[str, Any] = {"Horyzont (dni)": h, "Model": model}
            for version, signal in signals.items():
                row[f"AUC {version}"] = roc_auc_score(up, signal)
            for version, signal in signals.items():
                inside = [roc_auc_score(up[rows_], signal[rows_]) for rows_ in groups]
                row[f"AUC {version} w obrębie waluty"] = np.mean(inside)
            for version, signal in signals.items():
                row[f"Trafność {version} (%)"] = 100 * np.mean((signal > 0) == (up > 0))
            row["Zawsze „osłabienie” (%)"] = 100 * up.mean()
            row |= {"DM (B a A)": statistic, "p DM (B a A)": p_value, "Obserwacje": len(test)}
            rows.append(row)
    return pd.DataFrame(rows)


def _lira(panel: DailyPanel) -> pd.DataFrame:
    rows = []
    for h, test in panel.returns.items():
        lira = test["currency"] == "TRY"
        for model in MODELS:
            row: dict[str, Any] = {"Horyzont (dni)": h, "Model": model}
            for label, group in {"TRY": test[lira], "BRL, MXN, PLN": test[~lira]}.items():
                y, first, second = group["target"], group[f"{model}_A"], group[f"{model}_B"]
                row[f"{label}: R² A"] = r2_oos(y, group["rw"], first)
                row[f"{label}: R² B"] = r2_oos(y, group["rw"], second)
                p_value = diebold_mariano(y, first, second, group["origin"], horizon=h)[1]
                row[f"{label}: p DM (B a A)"] = p_value
            rows.append(row)
    return pd.DataFrame(rows)


def _lira_drift(panel: DailyPanel, horizon: int, window: int = 63) -> pd.Series:
    """Prognoza TRY bez modelu: średnia dzienna zmiana z ostatnich `window` dni razy horyzont."""
    frame = panel.data.store.frame
    history = frame[frame["currency"] == "TRY"].set_index("date")["base_ret_lag1"]
    return 100 * horizon * history.rolling(window, min_periods=30).mean()


def _fixed_effects(panel: DailyPanel) -> pd.DataFrame:
    rows = []
    for h, task in panel.tasks.items():
        row: dict[str, Any] = {"Horyzont (dni)": h}
        for label, extra in {"bez stałych": [], "ze stałymi": panel.identity}.items():
            pair = panel.ols(task, extra, panel.cfg.min_train)
            names = [f"{label}: {name}" for name in ("R² A", "R² B", "p CW (B a A)")]
            row |= dict(zip(names, _pair(task.panel, pair, panel.start, h), strict=True))
        test = panel.returns[h]
        test = test[test["currency"] == "TRY"]
        drift = test["date"].map(_lira_drift(panel, h))
        row["TRY: R² samego dryfu"] = r2_oos(test["target"], test["rw"], drift)
        rows.append(row)
    return pd.DataFrame(rows)


def _importance(panel: DailyPanel, horizon: int) -> pd.Series:
    """Udział grup cech w średniej |SHAP| modelu XGBoost B w okresie testowym (%)."""
    task = panel.tasks[horizon]
    blocks = panel.data.chosen("daily", horizon, task.name, "XGBoost", "B")
    values = mean_abs_shap(task.panel, task.columns["B"], blocks)
    label_of = {group: label for label, groups in GROUPS.items() for group in groups}
    owner = {name: label_of.get(group) for name, group in panel.data.store.group_of().items()}
    owner |= dict.fromkeys(panel.identity, "stała waluty")
    groups = [owner[str(name)] for name in values.index]
    return 100 * values.groupby(groups).sum() / values.sum()


def _robustness(panel: DailyPanel, wide: list[str]) -> pd.DataFrame:
    frozen, names, start = panel.data.settings.split.oos_start, panel.currencies, panel.start
    variants = {
        "cztery waluty (wynik główny)": (names, start),
        "bez TRY": ([c for c in names if c != "TRY"], start),
        "dziewięć walut": (wide, start),
        f"cztery waluty, od {frozen:%m.%Y}": (names, frozen.toordinal()),
    }
    rows = []
    for label, (chosen, begin) in variants.items():
        row: dict[str, Any] = {"Wariant": label}
        for h in panel.cfg.horizons:
            task = pooled_task(panel.data.store, chosen, h)
            pair = panel.ols(task, [f"is_{currency}" for currency in chosen], 600)
            columns = [f"{h} d.: {name}" for name in ("R² A", "R² B", "p CW")]
            row |= dict(zip(columns, _pair(task.panel, pair, begin, h), strict=True))
        rows.append(row)
    return pd.DataFrame(rows)


def _where_gains_come_from(panel: DailyPanel, wide: list[str]) -> pd.DataFrame:
    """Wkład walut w poprawę R² modelu B względem A w panelu dziewięciu walut."""
    rows = {}
    for h in (1, 21):
        task = pooled_task(panel.data.store, wide, h)
        pair = panel.ols(task, [f"is_{currency}" for currency in wide], 600)
        y = task.panel["target"]
        saved = ((y - pair["A"]) ** 2 - (y - pair["B"]) ** 2).groupby(task.panel["currency"]).sum()
        rows[f"{h} d.: poprawa R² (pp)"] = 100 * saved / (y[pair["B"].notna()] ** 2).sum()
    table = pd.DataFrame(rows)
    table.loc["razem"] = table.sum()
    return table


def _quotes(
    panel: DailyPanel,
    overview: pd.DataFrame,
    returns: pd.DataFrame,
    reduction: pd.DataFrame,
    direction: pd.DataFrame,
) -> Quotes:
    change, sign = returns.set_index(KEYS), direction.set_index(KEYS)
    small = {version: panel.data.store.columns(f"small_{version}") for version in "ab"}
    task, inside = panel.tasks[1], sign[INSIDE]
    worse = sign[(sign["DM (B a A)"] < 0) & (sign["p DM (B a A)"] < 0.05)]
    last = [name for name in reduction.index if name.endswith("21 dni")]
    return {
        "premia MXN (%)": (overview.loc["MXN", "Mediana premii (%)"], 2),
        "premia BRL (%)": (overview.loc["BRL", "Mediana premii (%)"], 2),
        "górna granica premii bez TRY (%)": (overview.drop("TRY")["do (%)"].max(), 1),
        "górna granica premii TRY (%)": (overview.loc["TRY", "do (%)"], 1),
        "trend TRY (% rocznie)": (overview.loc["TRY", "Średnia zmiana roczna (%)"], 0),
        "dni uczące MXN": (overview.loc["MXN", "Dni do 2024 r."], 0),
        "dni uczące PLN": (overview.loc["PLN", "Dni do 2024 r."], 0),
        "zmienne A, mały zestaw": (len(small["a"]), 0),
        "zmienne B, mały zestaw": (len(small["b"]), 0),
        "zmienne A, pełny zestaw": (len(task.columns["A"]) - len(panel.identity), 0),
        "zmienne B, pełny zestaw": (len(task.columns["B"]) - len(panel.identity), 0),
        "najniższe p po korekcie Holma": (returns["p CW po korekcie Holma"].min(), 3),
        "OLS 21 dni A, R²": (change.loc[(21, "OLS"), "R² A"], 3),
        "OLS 21 dni B, R²": (change.loc[(21, "OLS"), "R² B"], 3),
        "XGBoost 21 dni B, R²": (change.loc[(21, "XGBoost"), "R² B"], 3),
        "XGBoost 21 dni, mniejszy błąd (%)": (reduction.loc["XGBoost, 21 dni", "r2_oos"], 1),
        "górna granica poprawy, 1 i 5 dni (%)": (reduction.drop(last)["ci_high"].max(), 1),
        "górna granica poprawy, 21 dni (%)": (reduction.loc[last, "ci_high"].max(), 1),
        "przypadki z przedziałem powyżej zera": ((reduction["ci_low"] > 0).sum(), 0),
        "AUC najniższe, 1 dzień": (sign.loc[1, ["AUC A", "AUC B"]].min(axis=None), 2),
        "AUC najwyższe": (sign[["AUC A", "AUC B"]].max(axis=None), 2),
        "AUC w walucie, 1 dzień, od": (inside.loc[1].min(axis=None), 2),
        "AUC w walucie, 1 dzień, do": (inside.loc[1].max(axis=None), 2),
        "AUC w walucie, 21 dni, do": (inside.loc[21].max(axis=None), 2),
        "największa zmiana AUC": ((inside[INSIDE[1]] - inside[INSIDE[0]]).abs().max(), 2),
        "kierunek: istotnie gorsze B": (len(worse), 0),
        "kierunek: B lepsze od A": ((sign["DM (B a A)"] > 0).sum(), 0),
    }


def build(data: Inputs, out: Output) -> None:
    theme.use()
    panel, section = DailyPanel(data), "3 panel dzienny"
    overview = _overview(panel)
    out.table("3_1_waluty", overview.rename_axis("Waluta").reset_index())

    returns, reduction = _returns(panel)
    three = {str(c): 3 for c in returns if str(c).startswith(("R²", "RMSE", "p "))}
    out.table("3_2_zmiana_kursu", returns, digits=three)
    out.figure(
        "3_1_model_b_a_model_a",
        charts.forest(
            reduction,
            title="Błąd prognozy modelu B względem modelu A",
            subtitle="Zmniejszenie średniego błędu kwadratowego, %; dodatnie = B lepszy; "
            "odcinki: przedział 90%",
            source="opracowanie własne.",
            digits=1,
        ),
    )
    direction = _directions(panel)
    hits = {"Trafność A (%)": 1, "Trafność B (%)": 1, "Zawsze „osłabienie” (%)": 1}
    out.table("3_3_kierunek", direction, digits={"p DM (B a A)": 3, **hits})
    out.quote(section, _quotes(panel, overview, returns, reduction, direction))

    lira = _lira(panel)
    out.table("3_4_lira", lira, digits=3)
    by_currency = lira.set_index(KEYS).loc[21].loc["XGBoost"]
    trap = _fixed_effects(panel)
    out.table("3_5_stale_walut", trap, digits=3)
    effects = trap.set_index("Horyzont (dni)")
    out.quote(
        section,
        {
            f"{group}, XGBoost {version}, 21 d.": (by_currency[f"{group}: R² {version}"], 3)
            for group in ("TRY", "BRL, MXN, PLN")
            for version in "AB"
        },
    )
    out.quote(
        section,
        {
            f"{label}, {h} d., p": (effects.loc[h, f"{label}: p CW (B a A)"], 3)
            for label in ("bez stałych", "ze stałymi")
            for h in effects.index
        },
    )
    drift = effects["TRY: R² samego dryfu"]
    out.quote(section, {f"dryf TRY, {h} d., R²": (drift[h], 3) for h in drift.index})

    shares = pd.DataFrame({h: _importance(panel, h) for h in panel.tasks}).fillna(0)
    ranking = shares[1].sort_values(ascending=False)
    roles = ["model_b" if name in COIN else "model_a" for name in ranking.index]
    out.figure(
        "3_2_shap_grupy",
        charts.bars(
            ranking,
            title="Udział grup cech w wartościach SHAP",
            subtitle="XGBoost, model B, horyzont 1 dnia, okres testowy, %",
            source="opracowanie własne.",
            colors=[theme.ROLES[role] for role in roles],
            digits=1,
            unit="%",
        ),
    )
    coin = shares.loc[COIN].sum()
    out.quote(section, {f"SHAP stablecoiny, {h} d. (%)": (coin[h], 0) for h in coin.index})

    wide = [c for c in data.settings.features.scopes["extended"].currencies if c != "ARS"]
    out.table("3_6_odpornosc", _robustness(panel, wide), digits=3)
    source = _where_gains_come_from(panel, wide)
    out.table("3_7_dziewiec_walut", source.rename_axis("Waluta").reset_index())
    day, month = source.columns
    won = 100 * source[month]["KRW"] / source[month]["razem"]
    out.quote(
        section,
        {
            "SHAP premia, 1 d. (%)": (shares.loc["premia stablecoina", 1], 0),
            "SHAP historia kursu, 1 d. (%)": (shares.loc["historia kursu", 1], 0),
            "COP i IDR, 1 d. (pp)": (source.loc[["COP", "IDR"], day].sum(), 2),
            "dziewięć walut razem, 1 d. (pp)": (source.loc["razem", day], 2),
            "udział KRW, 21 d. (%)": (won, 0),
        },
    )
