"""Opis tabel hipotez: klucze, kolumny znające przyszłość i cechy modeli A i B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from fxstable.contracts import Table


@dataclass(frozen=True)
class TableSpec:
    """Opis tabeli hipotezy, w tym cechy porównywanych modeli: B to zawsze A plus stablecoin."""

    keys: tuple[str, ...]
    outcomes: tuple[str, ...]  # kolumny, które z założenia znają przyszłość (nie są cechami)
    baseline: tuple[str, ...]  # model A
    stablecoin: tuple[str, ...]  # to, co dodaje model B

    def contract(self, name: str) -> Table:
        return Table(name, key=self.keys, moments=("origin", "resolved"))

    def columns(self, model: Literal["A", "B"]) -> list[str]:
        return [*self.baseline, *(self.stablecoin if model == "B" else ())]


# Nazwy tabel = nazwy sekcji `hypotheses` w params.yaml i plików data/features/hypotheses/.
TABLES: dict[str, TableSpec] = {
    "clock": TableSpec(
        keys=("currency", "source", "date"),
        outcomes=(
            "target", "resolved", "usable", "usdt_by_date", "premium_by_date", "excess_by_date",
        ),
        baseline=(),
        stablecoin=("excess_in_window",),
    ),
    "monthly": TableSpec(
        keys=("horizon", "currency", "month"),
        outcomes=("target", "devaluation"),
        baseline=("momentum_1", "momentum_3", "momentum_6", "momentum_12", "volatility_12"),
        stablecoin=("premium", "premium_change_3", "premium_median_12"),
    ),
    # odchylenie kursu od samego siebie (np. spread_mep dla MEP) jest puste
    "overnight": TableSpec(
        keys=("rate", "date"),
        outcomes=("target",),
        baseline=(
            "lag", "momentum_5", "volatility_10", "official_5",
            "spread_mep", "spread_ccl", "spread_blue", "spread_official",
        ),
        stablecoin=("night", "gap"),
    ),
    "official": TableSpec(
        keys=("date",), outcomes=("target",), baseline=("lag",), stablecoin=("gap",)
    ),
}  # fmt: skip

# Test główny H2 używa tylko dwóch cech; pełny zestaw tabeli `monthly` to sprawdzian odporności.
BAROMETER = {"A": ["momentum_3"], "B": ["momentum_3", "premium"]}
