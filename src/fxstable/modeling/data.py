"""Dostęp do zbioru gold niezależny od biblioteki modelu (XGBoost, LightGBM, CatBoost, sklearn).

Zbiór to zwykła ramka pandas: cechy float64, braki jako NaN (wszystkie trzy biblioteki GBM
obsługują NaN natywnie), nazwy kolumn z liter, cyfr i `_` (LightGBM nie przyjmuje innych znaków).
Ten moduł robi to, co łatwo zepsuć ręcznie i co powoduje wyciek informacji z przyszłości:

* `FeatureSet.task_frame`: wiersze z znanym celem, podział `dev`/`oos`, bez wierszy `purged`
  (cel zahacza o okres poza próbą), próba wspólna modeli A i B (`has_stablecoin`) oraz `origin`
  i `resolved` (dni jako liczby całkowite), których wymaga `modeling.evaluation.recursive_forecast`;
* `FeatureSet.columns` / `group_of`: zestawy kolumn modeli i mapa cecha -> grupa (np. do
  sumowania wartości SHAP w grupy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from fxstable.config import Split
from fxstable.features.registry import FeatureError

FEATURE_NAME = re.compile(r"^[A-Za-z0-9_]+$")
Kind = Literal["return", "classification"]
META = ["currency", "date", "t_end", "origin", "resolved", "split", "lvl"]


def _ordinal(days: pd.Series) -> pd.Series:
    return pd.Series([day.toordinal() for day in days], index=days.index, dtype=int)


@dataclass(frozen=True)
class FeatureSet:
    frame: pd.DataFrame
    dictionary: pd.DataFrame
    split: Split

    def columns(self, model: str = "model_b") -> list[str]:
        """Cechy zestawu z `features.groups` (np. model_a, model_b)."""
        flag = f"w_{model}"
        if flag not in self.dictionary.columns:
            known = sorted(c[2:] for c in self.dictionary.columns if c.startswith("w_"))
            raise FeatureError(f"nieznany zestaw cech {model!r}; dostępne: {known}")
        return [str(c) for c in self.dictionary.loc[self.dictionary[flag], "cecha"]]

    def group_of(self) -> dict[str, str]:
        return dict(zip(self.dictionary["cecha"], self.dictionary["grupa"], strict=True))

    def task_frame(self, horizon: int, *, kind: Kind = "return") -> pd.DataFrame:
        """Wiersze do uczenia i oceny dla jednego horyzontu.

        Zwraca kolumny META, kolumnę `target` i wszystkie cechy. `target`: log-zwrot (`return`)
        albo 1/0 dla wzrostu/spadku (`classification`; zero wypada).
        Zostaje tylko próba wspólna modeli A i B (`has_stablecoin`).
        Wiersze `purged` (cel zahacza o okres poza próbą) nie są zwracane nigdy.
        """
        f = self.frame
        column = f"y{horizon}"
        if column not in f.columns:
            raise FeatureError(f"brak celu {column} w zbiorze")
        target = f[column]
        if kind == "classification":
            target = pd.Series(np.where(target > 0, 1.0, 0.0), index=f.index).where(
                target.notna() & (target != 0)
            )
        end, oos_start = f[f"end{horizon}"], pd.Timestamp(self.split.oos_start)
        split = pd.Series(
            np.where(f["date"] >= oos_start, "oos", np.where(end < oos_start, "dev", "purged")),
            index=f.index,
        )
        keep = target.notna() & split.isin(["dev", "oos"]) & f["has_stablecoin"]
        out = f.loc[keep].copy()
        out["t_end"], out["split"], out["target"] = end[keep], split[keep], target[keep]
        out["origin"], out["resolved"] = _ordinal(out["date"]), _ordinal(out["t_end"])
        return out[[*META, "target", *self.dictionary["cecha"]]]

    def coverage(self, horizon: int) -> pd.DataFrame:
        """Liczba wierszy próby wspólnej: waluta x okres (`train`, `test`, `oos`).

        Pierwsza kontrola przed modelowaniem: waluta bez wierszy w którymś okresie nie nadaje
        się do oceny w tym okresie.
        """
        task = self.task_frame(horizon)
        test_start = pd.Timestamp(self.split.initial_train_end) + pd.Timedelta(days=1)
        period = np.where(
            task["split"] == "oos", "oos", np.where(task["date"] < test_start, "train", "test")
        )
        counts = task.groupby(["currency", period]).size().unstack(fill_value=0)
        return counts.reindex(columns=["train", "test", "oos"], fill_value=0)


def load_featureset(features_dir: Path, split: Split) -> FeatureSet:
    """Wczytuje dataset.parquet i dictionary.csv; nazwy cech muszą pasować do LightGBM/CatBoost."""
    frame = pd.read_parquet(features_dir / "dataset.parquet")
    dictionary = pd.read_csv(features_dir / "dictionary.csv")
    bad = [n for n in dictionary["cecha"] if not FEATURE_NAME.match(n)]
    if bad:
        raise FeatureError(f"nazwy cech niezgodne z LightGBM/CatBoost: {bad}")
    return FeatureSet(frame, dictionary, split)
