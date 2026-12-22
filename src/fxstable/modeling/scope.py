"""Kryteria wejścia walut do zakresów modeli (liczone wyłącznie na okresie treningowym)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from fxstable.config import CurrencyRules
from fxstable.modeling.data import FeatureSet


def _winsorized(s: pd.Series) -> pd.Series:
    return s.clip(lower=float(s.quantile(0.01)), upper=float(s.quantile(0.99)))


def scope_diagnostics(fs: FeatureSet, rules: CurrencyRules) -> pd.DataFrame:
    """Waluta -> wiersze treningowe, AR(1), VR(5) i wynik kryteriów (kolumna `eligible`).

    Historia: wiersze próby wspólnej A i B (jak w modelu). Szum: zwroty y1 i y5 z całej historii
    kursu do `split.initial_train_end`, bo szum dotyczy kursu, a nie próby z krypto.
    """
    train_end = pd.Timestamp(fs.split.initial_train_end)
    frame = fs.frame[fs.frame["date"] <= train_end]
    rows = {}
    for currency, part in frame.groupby("currency"):
        r1, r5 = _winsorized(part["y1"].dropna()), _winsorized(part["y5"].dropna())
        rows[str(currency)] = {"ar1": r1.autocorr(1), "vr5": r5.var() / (5 * r1.var())}
    out = pd.DataFrame(rows).T
    out.insert(0, "train_rows", fs.coverage(1)["train"].reindex(out.index).fillna(0).astype(int))
    out["ok_history"] = out["train_rows"] >= rules.min_train_rows
    out["ok_noise"] = (out["ar1"] >= rules.min_ar1) & (out["vr5"] >= rules.min_vr5)
    out["eligible"] = out["ok_history"] & out["ok_noise"]
    return out.rename_axis("currency")


def scope_violations(
    diagnostics: pd.DataFrame, scopes: Mapping[str, Sequence[str]], apply_to: Sequence[str]
) -> dict[str, list[str]]:
    """Zakresy z `apply_to` -> waluty, które nie spełniają kryteriów (pusty słownik = zgodne)."""
    ok = diagnostics["eligible"]
    bad = {name: [c for c in scopes[name] if not bool(ok.get(c, False))] for name in apply_to}
    return {name: currencies for name, currencies in bad.items() if currencies}
