"""Dane wejściowe raportu: tabele silver i gold oraz prognozy zapisane przez `fxstable evaluate`."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

from fxstable.config import Settings
from fxstable.features.hypotheses.inputs import read_silver
from fxstable.features.registry import FeatureError
from fxstable.modeling.data import FeatureSet, load_featureset
from fxstable.modeling.settings import ExperimentConfig, ExperimentName


@dataclass(frozen=True)
class Inputs:
    settings: Settings
    processed_dir: Path
    features_dir: Path
    evaluation_dir: Path

    @cached_property
    def silver(self) -> dict[str, pd.DataFrame]:
        return read_silver(self.processed_dir)

    @cached_property
    def store(self) -> FeatureSet:
        return load_featureset(self.features_dir, self.settings.split)

    @cached_property
    def forecasts(self) -> pd.DataFrame:
        path = self.evaluation_dir / "forecasts.parquet"
        if not path.exists():
            raise FeatureError(f"brak {path.name}: uruchom fxstable evaluate")
        return pd.read_parquet(path)

    @cached_property
    def parameters(self) -> pd.DataFrame:
        return pd.read_csv(self.evaluation_dir / "parameters.csv")

    def measures(self, experiment: ExperimentName) -> pd.DataFrame:
        """Miary całego testu zapisane przez `evaluate`; raport nie liczy ich drugi raz."""
        table = pd.read_csv(self.evaluation_dir / "metrics.csv")
        return table[table["experiment"] == experiment]

    def processed(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.processed_dir / f"{name}.parquet")

    def hypothesis(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.features_dir / "hypotheses" / f"{name}.parquet")

    def experiment(self, name: ExperimentName) -> ExperimentConfig:
        return self.settings.evaluation.experiments[name]

    def with_forecasts(
        self, panel: pd.DataFrame, experiment: ExperimentName, horizon: int, task: str
    ) -> pd.DataFrame:
        """Dołącza do panelu kolumny `<model>_<wersja>`; brak prognozy zostaje jako NaN."""
        found = self.forecasts
        found = found[
            (found["experiment"] == experiment)
            & (found["horizon"] == horizon)
            & (found["task"] == task)
        ]
        wide = found.assign(name=found["model"] + "_" + found["version"]).pivot(
            index=["currency", "origin"], columns="name", values="forecast"
        )
        return panel.join(wide, on=["currency", "origin"])

    def chosen(
        self, experiment: ExperimentName, horizon: int, task: str, model: str, version: str
    ) -> pd.DataFrame:
        """Parametry wybrane przed kolejnymi blokami testowymi (`begin` = początek bloku)."""
        table = self.parameters
        rows = table[
            (table["experiment"] == experiment)
            & (table["horizon"] == horizon)
            & (table["task"] == task)
            & (table["model"] == model)
            & (table["version"] == version)
        ]
        return rows.dropna(axis=1, how="all").sort_values("begin").reset_index(drop=True)
