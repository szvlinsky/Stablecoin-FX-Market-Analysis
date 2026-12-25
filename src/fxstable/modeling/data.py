"""Dostęp do zbioru gold niezależny od biblioteki modelu (XGBoost, LightGBM, CatBoost, sklearn).

Zbiór to zwykła ramka pandas: cechy float64, braki jako NaN (wszystkie trzy biblioteki GBM
obsługują NaN natywnie), nazwy kolumn z liter, cyfr i `_` (LightGBM nie przyjmuje innych znaków).
Ten moduł robi to, co łatwo zepsuć ręcznie i co powoduje wyciek informacji z przyszłości:

* `FeatureSet.task_frame`: wiersze z znanym celem, podział `dev`/`oos`, bez wierszy `purged`
  (cel zahacza o okres poza próbą), próba wspólna modeli A i B (`has_stablecoin`) oraz `origin`
  i `resolved` (dni jako liczby całkowite), których wymaga `modeling.evaluation.recursive_forecast`;
* `walk_forward_folds`: gotowe foldy (co `refit_every` dni i zamrożony OOS) do pracy z dowolną
  biblioteką. Wyniki końcowe liczy `recursive_forecast`: ta sama zasada czasu, jedna ścieżka oceny;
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
Kind = Literal["return", "classification", "volatility"]
META = ["currency", "date", "t_end", "origin", "resolved", "split", "lvl"]


def _ordinal(days: pd.Series) -> pd.Series:
    return pd.Series([day.toordinal() for day in days], index=days.index, dtype=int)


@dataclass(frozen=True)
class FeatureSet:
    frame: pd.DataFrame
    dictionary: pd.DataFrame
    split: Split

    def columns(self, model: str = "model_b") -> list[str]:
        """Cechy zestawu z `features.groups` (np. model_a, model_b, model_b_ext)."""
        flag = f"w_{model}"
        if flag not in self.dictionary.columns:
            known = sorted(c[2:] for c in self.dictionary.columns if c.startswith("w_"))
            raise FeatureError(f"nieznany zestaw cech {model!r}; dostępne: {known}")
        return [str(c) for c in self.dictionary.loc[self.dictionary[flag], "cecha"]]

    def group_of(self) -> dict[str, str]:
        return dict(zip(self.dictionary["cecha"], self.dictionary["grupa"], strict=True))

    def task_frame(
        self, horizon: int, *, kind: Kind = "return", common: bool = True
    ) -> pd.DataFrame:
        """Wiersze do uczenia i oceny dla jednego horyzontu.

        Zwraca kolumny META, kolumnę `target` i wszystkie cechy. `target`: log-zwrot (`return`),
        1/0 dla wzrostu/spadku (`classification`; zero wypada) albo średni |zwrot| w oknie
        (`volatility`, tylko horyzonty z `vol_horizons`).
        `common=True` zostawia próbę wspólną modeli A i B (`has_stablecoin`).
        Wiersze `purged` (cel zahacza o okres poza próbą) nie są zwracane nigdy.
        """
        f = self.frame
        column = f"v{horizon}" if kind == "volatility" else f"y{horizon}"
        if column not in f.columns:
            raise FeatureError(f"brak celu {column} w zbiorze ({kind}, h={horizon})")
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
        keep = target.notna() & split.isin(["dev", "oos"])
        if common:
            keep &= f["has_stablecoin"]
        out = f.loc[keep].copy()
        out["t_end"], out["split"], out["target"] = end[keep], split[keep], target[keep]
        out["origin"], out["resolved"] = _ordinal(out["date"]), _ordinal(out["t_end"])
        return out[[*META, "target", *self.dictionary["cecha"]]]

    def coverage(self, horizon: int, *, kind: Kind = "return") -> pd.DataFrame:
        """Liczba wierszy próby wspólnej: waluta x okres (`train`, `test`, `oos`).

        Pierwsza kontrola przed modelowaniem: waluta bez wierszy w którymś okresie nie nadaje
        się do oceny w tym okresie.
        """
        task = self.task_frame(horizon, kind=kind)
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


@dataclass(frozen=True)
class Fold:
    period: Literal["test", "oos"]
    origin: pd.Timestamp  # pierwszy dzień testu; model widzi tylko cele rozstrzygnięte przed nim
    train: pd.Index
    test: pd.Index


def walk_forward_folds(
    task: pd.DataFrame, split: Split, refit_every: int = 21, min_train_rows: int = 1
) -> list[Fold]:
    """Foldy testu walk-forward (co `refit_every` dni) i jeden zamrożony fold OOS.

    Test: od dnia po `split.initial_train_end` do końca okresu `dev`; w każdym bloku uczymy
    na wierszach `dev`, których cel został rozstrzygnięty (`t_end`) przed początkiem bloku.
    OOS: uczenie na całym `dev`, ocena na `oos`; nic z OOS nie trafia do uczenia.
    """
    test_start = pd.Timestamp(split.initial_train_end) + pd.Timedelta(days=1)
    oos_start = pd.Timestamp(split.oos_start)
    dev, oos = task[task["split"] == "dev"], task[task["split"] == "oos"]
    dates = np.sort(dev.loc[dev["date"] >= test_start, "date"].unique())
    folds: list[Fold] = []
    for i in range(0, len(dates), refit_every):
        block = dates[i : i + refit_every]
        origin = pd.Timestamp(block[0])
        train = dev[dev["t_end"] < origin]
        if len(train) < min_train_rows:
            raise FeatureError(f"fold {origin.date()}: za mało wierszy uczących ({len(train)})")
        folds.append(Fold("test", origin, train.index, dev[dev["date"].isin(block)].index))
    if not oos.empty:
        if dev["t_end"].max() >= oos_start:
            raise FeatureError("wiersz dev ma cel rozstrzygnięty w okresie OOS (błąd podziału)")
        folds.append(Fold("oos", oos_start, dev.index, oos.index))
    return folds
