"""Motyw wykresów: kolory, czcionka, rozmiary pod stronę A4, polskie liczby i zapis do pliku.

Paleta to osiem barw w stałej kolejności, sprawdzonych pod kątem ślepoty barw. Kolor należy do
POJĘCIA (np. „rynek segmentowany”), a nie do kolejności serii, więc to samo pojęcie ma ten
sam kolor w każdym notatniku. Tekst zawsze jest w kolorze tekstu, nigdy w kolorze serii.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, DateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import Formatter

from fxstable.config import PROJECT_ROOT

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEUTRAL = "#a3a3a3"
SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
DIVERGING = ("#dc3c3d", "#efefef", "#257de0")

ROLES = {
    "closed": SERIES[0],  # zamknięty rachunek kapitałowy, wysoka premia: rynek segmentowany
    "open": SERIES[2],  # otwarty rachunek kapitałowy, niska premia: rynek zintegrowany
    "aligned": SERIES[0],  # dane zsynchronizowane
    "naive": SERIES[1],  # dane niezsynchronizowane (wyciek)
    "model_a": NEUTRAL,  # model bez premii
    "model_b": SERIES[0],  # model z premią
    "official": NEUTRAL,
    "stablecoin": SERIES[0],
    "blue": SERIES[1],
    "mep": SERIES[2],
    "ccl": INK,  # czwarta barwa z palety myli się z trzema pierwszymi przy ślepocie barw
}

WIDTH = 6.3  # cale: szerokość tekstu na stronie A4 z marginesami 3 i 2 cm
FIGURES = PROJECT_ROOT / "reports" / "thesis" / "figures"
LINE = 0.165  # wysokość wiersza podpisu w calach
CAPTION = "podpis"  # znacznik tytułu, podtytułu i źródła rysunku


def use() -> None:
    """Włącza motyw globalnie. Wywołać raz na początku notatnika."""
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.labelsize": 8.5,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.prop_cycle": cycler(color=list(SERIES)),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,  # czcionki osadzone jako TrueType: tekst w PDF da się zaznaczyć
        }
    )


def number(value: float, digits: int = 2) -> str:
    """Liczba po polsku: przecinek dziesiętny, typograficzny minus, bez „minus zera”."""
    text = f"{value:,.{digits}f}"
    if not text.strip("-0.,"):
        text = text.lstrip("-")
    return text.replace(",", " ").replace(".", ",").replace("-", "−")


class PolishTicks(Formatter):
    """Etykiety osi po polsku. Miejsc po przecinku jest tyle, ile wymaga krok siatki.

    Stała liczba miejsc dawałaby przy kroku 0,05 powtórzone etykiety „0,1; 0,1; 0,2; 0,2”.
    """

    def __init__(self, digits: int, unit: str = "") -> None:
        self.digits, self.unit = digits, unit

    def __call__(self, x: float, pos: int | None = None) -> str:
        return number(x, self.digits) + self.unit

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        ticks, places = np.asarray(values, dtype=float), self.digits
        while places < 6 and not np.allclose(ticks, ticks.round(places), rtol=0, atol=1e-9):
            places += 1
        return [number(value, places) + self.unit for value in ticks]


def polish_axis(ax: Axes, *, x: int | None = None, y: int | None = None, unit: str = "") -> None:
    """Etykiety osi po polsku; `x`/`y` to najmniejsza liczba miejsc po przecinku."""
    for axis, digits in ((ax.xaxis, x), (ax.yaxis, y)):
        if digits is not None:
            axis.set_major_formatter(PolishTicks(digits, unit))


def date_axis(ax: Axes) -> None:
    """Daty po polsku, tak dokładne, jak wymaga rozpiętość osi (od godzin do lat)."""
    low, high = ax.get_xlim()
    days = high - low
    pattern = (
        "%d.%m\n%H:%M"
        if days < 10
        else "%d.%m.%Y"
        if days < 90
        else "%m.%Y"
        if days < 4 * 365
        else "%Y"
    )
    ax.xaxis.set_major_locator(AutoDateLocator(minticks=4, maxticks=8))  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_formatter(DateFormatter(pattern))  # type: ignore[no-untyped-call]


def figure(height: float = 3.0, *, rows: int = 1, cols: int = 1, **kwargs: Any) -> Any:
    """Rysunek o szerokości strony. Zwraca (Figure, Axes albo tablica Axes)."""
    return plt.subplots(rows, cols, figsize=(WIDTH, height), layout="constrained", **kwargs)


def finish(fig: Figure, title: str, *, subtitle: str = "", source: str = "") -> Figure:
    """Tytuł (wniosek), podtytuł (co i w jakiej jednostce) oraz źródło: stały układ rysunków."""
    height = float(fig.get_size_inches()[1])
    heading = textwrap.wrap(title, 78)
    detail = textwrap.wrap(subtitle, 104)
    note = textwrap.wrap(f"Źródło: {source}", 112) if source else []
    top = (len(heading) * 0.19 + len(detail) * LINE + 0.14) / height
    bottom = (len(note) * LINE + 0.05) / height if note else 0.0
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0, bottom, 1, 1 - top - bottom))  # type: ignore[call-arg]
    fig.text(
        0.01,
        1 - 0.07 / height,
        "\n".join(heading),
        fontsize=10.5,
        weight="bold",
        va="top",
        gid=CAPTION,
    )
    fig.text(
        0.01,
        1 - (len(heading) * 0.19 + 0.07) / height,
        "\n".join(detail),
        fontsize=8.5,
        color=MUTED,
        va="top",
        gid=CAPTION,
    )
    fig.text(
        0.01, 0.02 / height, "\n".join(note), fontsize=7.5, color=MUTED, va="bottom", gid=CAPTION
    )
    return fig


def _save_plain(fig: Figure, path: Path) -> None:
    """Sam wykres: bez podpisów i niższy o ich wysokość. Rysunek wraca potem do pełnej wersji."""
    captions = [text for text in fig.texts if text.get_gid() == CAPTION]
    engine = fig.get_layout_engine()
    if engine is None or not captions:
        fig.savefig(path)
        return
    width, height = (float(size) for size in fig.get_size_inches())
    rect = engine.get()["rect"]
    for text in captions:
        text.set_visible(False)
    engine.set(rect=(0, 0, 1, 1))  # type: ignore[call-arg]
    fig.set_size_inches(width, height * rect[3])
    fig.savefig(path)
    fig.set_size_inches(width, height)
    engine.set(rect=rect)  # type: ignore[call-arg]
    for text in captions:
        text.set_visible(True)


def save(fig: Figure, name: str, folder: Path = FIGURES) -> Path:
    """Zapisuje PDF i PNG 300 dpi do `reports/thesis/figures`.

    `<name>_plain.png` nie ma tytułu ani źródła: w pracy podpisy są w tekście pod rysunkiem.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})  # powtarzalny skrót
    path = folder / f"{name}.png"
    fig.savefig(path)
    _save_plain(fig, folder / f"{name}_plain.png")
    return path
