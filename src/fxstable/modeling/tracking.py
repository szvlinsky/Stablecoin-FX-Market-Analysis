"""Dziennik eksperymentów w MLflow (opcjonalny: `fxstable evaluate --track`).

DVC odpowiada za odtworzenie wyniku, a MLflow za porównywanie prób. Moduł jest jedynym miejscem,
które zna MLflow, więc reszta kodu działa bez tej biblioteki. Dziennik jest lokalny: baza SQLite
i katalog `mlruns/` w repozytorium, oba poza gitem.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fxstable.config import PROJECT_ROOT, Settings
from fxstable.modeling.experiments import Evaluation

DEFAULT_STORE = PROJECT_ROOT / "mlflow.db"
MEASURES = ["n", "r2_a", "r2_b", "r2_b_vs_a", "p_dm_b_vs_rw", "p_dm_b_vs_a", "p_cw", "p_cw_holm"]


class TrackingError(RuntimeError):
    """MLflow nie jest zainstalowany albo dziennik jest niedostępny."""


def require_mlflow() -> None:
    """Sprawdza instalację przed obliczeniami, żeby strojenie nie poszło na marne."""
    if importlib.util.find_spec("mlflow") is None:
        raise TrackingError("brak MLflow: uruchom `uv sync --group tracking`")


def flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'tuning': {'trials': 15}} -> {'tuning.trials': 15}: parametry MLflow są płaskie."""
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        flat |= flatten(value, f"{name}.") if isinstance(value, dict) else {name: value}
    return flat


def _git(*arguments: str) -> str:
    done = subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def provenance(root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Skąd pochodzi wynik: commit, niezapisane zmiany i skrót danych z dvc.lock."""
    lock = root / "dvc.lock"
    data = hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else "brak"
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    commit = _git("rev-parse", "HEAD") or "brak"
    return {"git_commit": commit, "git_dirty": str(dirty).lower(), "dvc_lock_sha256": data}


def run_metrics(rows: pd.DataFrame) -> dict[str, float]:
    """Miary jednego modelu z nazwami `h6.closed.r2_b`; braki pomijamy (MLflow ich nie rysuje)."""
    return {
        f"{row['task']}.h{row['horizon']}.{row['group']}.{name}": float(row[name])
        for row in rows.to_dict("records")
        for name in MEASURES
        if not math.isnan(float(row[name]))
    }


def log_evaluation(
    result: Evaluation,
    settings: Settings,
    artifacts: Sequence[Path] = (),
    store: Path = DEFAULT_STORE,
) -> int:
    """Zapisuje jeden przebieg MLflow na eksperyment i model. Zwraca liczbę przebiegów.

    Przebiegi z jednego wywołania łączy znacznik `evaluation_id`.
    """
    # Bez wysyłania statystyk użycia: nic z projektu nie opuszcza komputera.
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["DO_NOT_TRACK"] = "true"
    require_mlflow()
    import mlflow

    store = store.resolve()
    mlflow.set_tracking_uri(f"sqlite:///{store.as_posix()}")
    client = mlflow.MlflowClient()
    common = {
        **provenance(),
        "evaluation_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "optuna": str(result.optuna).lower(),
        "since": str(result.since or ""),
    }
    count = 0
    for (name, model), rows in result.metrics.groupby(["experiment", "model"]):
        title = f"fxstable-{name}"
        if client.get_experiment_by_name(title) is None:
            client.create_experiment(title, artifact_location=(store.parent / "mlruns").as_uri())
        mlflow.set_experiment(title)
        config = settings.evaluation.experiments[name].model_dump(mode="json")  # type: ignore[index]
        parameters = {"model": model, "optuna": result.optuna, "sample.end": settings.sample.end}
        if not result.optuna and model != "OLS":
            parameters |= flatten(settings.evaluation.fixed_params[str(model)], "fixed.")
        with mlflow.start_run(run_name=str(model), tags=common):
            mlflow.log_params({**flatten(config), **parameters})
            mlflow.log_metrics(run_metrics(rows))
            for path in artifacts:
                mlflow.log_artifact(str(path))
        count += 1
    return count
