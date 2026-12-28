"""Składa raport z sekcji. Kolejność = kolejność rozdziału z wynikami."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib as mpl

from fxstable.features.registry import FeatureError
from fxstable.report import (
    argentina,
    barometer,
    bolivia,
    daily_panel,
    data_overview,
    monthly_models,
    quote_timing,
    synthesis,
)
from fxstable.report.inputs import Inputs
from fxstable.report.output import Output

SECTIONS: dict[str, Callable[[Inputs, Output], None]] = {
    "data": data_overview.build,
    "timing": quote_timing.build,
    "daily": daily_panel.build,
    "barometer": barometer.build,
    "monthly": monthly_models.build,
    "argentina": argentina.build,
    "bolivia": bolivia.build,
    "synthesis": synthesis.build,
}


def build_report(
    data: Inputs,
    folder: Path,
    only: Sequence[str] | None = None,
    on_section: Callable[[str], None] = lambda name: None,
) -> Output:
    """Liczy wskazane sekcje (domyślnie wszystkie). `numbers.json` powstaje tylko z kompletu."""
    names = list(only) if only else list(SECTIONS)
    unknown = sorted(set(names) - set(SECTIONS))
    if unknown:
        raise FeatureError(f"nieznane sekcje {unknown}; dostępne: {list(SECTIONS)}")
    mpl.use("Agg")
    out = Output(folder)
    for name in names:
        on_section(name)
        SECTIONS[name](data, out)
    if set(names) == set(SECTIONS):
        out.save_numbers()
    return out
