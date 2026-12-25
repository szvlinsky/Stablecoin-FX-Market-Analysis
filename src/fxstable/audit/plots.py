"""Wykresy audytu czasu migawki (jeden plik PNG na walutę)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_currency(name: str, result: dict[str, Any], path: Path) -> None:
    panels = 4 if "lead_lag" in result else 3
    fig, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 3.4))
    for label, curve in {"wszystkie": result["snapshot"], **result["groups"]}.items():
        axes[0].plot(curve.index, curve["median_bp"], marker="o", ms=3, label=label)
    axes[0].set(
        title=f"{name}: close dzienny vs cena godzinowa",
        xlabel="przesunięcie od północy Londynu [h]",
        ylabel="mediana |różnicy| [bp]",
        yscale="log",
    )
    axes[0].legend(fontsize=7)
    rng = result["range"]
    axes[1].plot(rng.index, rng["mean_bp"], marker="o", ms=3)
    axes[1].set(
        title="high/low dzienne vs okno 24 h",
        xlabel="początek okna [h od północy Londynu]",
        yscale="log",
    )
    result["noise"]["ar1"].plot.bar(ax=axes[2], title="AR(1) dziennych zwrotów", rot=20)
    if "lead_lag" in result:
        result["lead_lag"].plot.bar(
            ax=axes[3], title="korelacja: krypto(t) z FX(t+k)", xlabel="k [h]"
        )
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
