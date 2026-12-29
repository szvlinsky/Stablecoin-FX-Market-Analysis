"""Szablony form wykresów. Każda funkcja zwraca gotowy `Figure` z tytułem, podtytułem i źródłem.

Nowy wykres w pracy = wybór formy stąd, a nie nowy kod matplotlib w notatniku:

* `lines`      zmiana w czasie, serie podpisane na końcach linii;
* `forest`     oszacowania z przedziałami ufności (współczynniki, R²OOS);
* `dumbbell`   dwa stany tej samej jednostki (np. przed synchronizacją i po niej);
* `bars`       porównanie wielkości między kategoriami;
* `curve`      zależność od parametru, z zaznaczonym punktem odniesienia.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import date2num
from matplotlib.figure import Figure

from fxstable.viz import theme

BACKING = {"facecolor": theme.SURFACE, "edgecolor": "none", "pad": 0.6}  # tło liczb nad siatką


def _end_labels(
    ax: Axes,
    ends: Mapping[str, tuple[float, float]],
    colors: Mapping[str, str],
    gap: float = 0.062,
) -> None:
    """Podpisy na końcach linii: znacznik w kolorze serii i nazwa w kolorze tekstu.

    Zbyt bliskie podpisy są rozsuwane i łączone z linią cienkim łącznikiem.
    """
    low, high = ax.get_ylim()
    span = high - low
    placed: list[tuple[str, float, float, float]] = []
    previous = -np.inf
    for name, (x, y) in sorted(ends.items(), key=lambda item: item[1][1]):
        spot = max((y - low) / span, previous + gap)
        placed.append((name, x, y, spot))
        previous = spot
    overflow = max(0.0, previous - 1.0)
    for name, x, y, spot in placed:
        level = spot - overflow
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(1.03, level),
            textcoords=("axes fraction", "axes fraction"),
            arrowprops={"arrowstyle": "-", "color": theme.NEUTRAL, "linewidth": 0.6},
            annotation_clip=False,
        )
        ax.plot(
            [1.03, 1.05],
            [level, level],
            transform=ax.transAxes,
            color=colors[name],
            linewidth=2.4,
            clip_on=False,
        )
        ax.text(1.06, level, name, transform=ax.transAxes, fontsize=8.5, va="center")


def lines(
    frame: pd.DataFrame,
    *,
    title: str,
    subtitle: str = "",
    source: str = "",
    colors: Mapping[str, str] | None = None,
    digits: int = 0,
    unit: str = "",
    zero: bool = False,
    events: Mapping[str, str] | None = None,
) -> Figure:
    """Serie w czasie. `events`: data -> krótki opis pionowej linii odniesienia."""
    fig, ax = theme.figure(3.2)
    palette = colors or dict(zip(frame.columns, theme.SERIES, strict=False))
    ends = {}
    for name in frame.columns:
        series = frame[name].dropna()
        ax.plot(series.index, series.to_numpy(), color=palette[name], label=name)
        last = float(date2num(series.index[-1]))  # type: ignore[no-untyped-call]
        ends[str(name)] = (last, float(series.iloc[-1]))
    if zero:
        ax.axhline(0, color=theme.MUTED, linewidth=0.8)
    ax.margins(x=0.01, y=0.14 if events else 0.05)
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    previous, level = -np.inf, 0
    for day, text in (events or {}).items():
        moment = float(date2num(pd.Timestamp(day)))  # type: ignore[no-untyped-call]
        # Opis zdarzenia bliskiego poprzedniemu schodzi o wiersz niżej, żeby się nie nakładały.
        level = level + 1 if moment - previous < 0.25 * span else 0
        previous = moment
        ax.axvline(moment, color=theme.MUTED, linewidth=1.0, linestyle=(0, (6, 4)))
        ax.annotate(
            text,
            xy=(moment, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2 - 11 * level),
            textcoords="offset points",
            fontsize=8,
            color=theme.MUTED,
            va="top",
            bbox=BACKING,
        )
    theme.polish_axis(ax, y=digits, unit=unit)
    theme.date_axis(ax)
    if len(frame.columns) > 1:
        _end_labels(ax, ends, {str(name): color for name, color in palette.items()})
    return theme.finish(fig, title, subtitle=subtitle, source=source)


def forest(
    table: pd.DataFrame,
    *,
    title: str,
    subtitle: str = "",
    source: str = "",
    estimate: str = "r2_oos",
    role: str | None = None,
    names: Mapping[str, str] | None = None,
    digits: int = 2,
) -> Figure:
    """Oszacowania z przedziałami. Indeks tabeli = etykiety, `role` = kolumna z kluczem ROLES."""
    rows = len(table)
    fig, ax = theme.figure(1.25 + 0.27 * rows)
    seen: set[str] = set()
    for position, (_, row) in enumerate(table.iterrows()):
        key = str(row[role]) if role else "model_b"
        color = theme.ROLES[key]
        if pd.notna(row["ci_low"]) and pd.notna(row["ci_high"]):
            ax.plot(
                [row["ci_low"], row["ci_high"]],
                [position] * 2,
                color=color,
                linewidth=1.8,
                alpha=0.55,
            )
        label = (names or {}).get(key) if key not in seen else None
        seen.add(key)
        ax.plot(
            row[estimate],
            position,
            "o",
            color=color,
            markersize=7,
            markeredgecolor=theme.SURFACE,
            markeredgewidth=1.2,
            label=label,
        )
        edge = row["ci_high"] if pd.notna(row["ci_high"]) else row[estimate]
        ax.annotate(
            theme.number(float(row[estimate]), digits),
            xy=(max(float(edge), float(row[estimate])), position),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            bbox=BACKING,
        )
    ax.axvline(0, color=theme.MUTED, linewidth=0.9, zorder=1)
    ax.set_yticks(range(rows), [str(name) for name in table.index], color=theme.INK)
    ax.set_ylim(rows - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.margins(x=0.12)
    theme.polish_axis(ax, x=digits if digits < 3 else 2)
    if names and len(seen) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(seen), borderaxespad=0)
    return theme.finish(fig, title, subtitle=subtitle, source=source)


def dumbbell(
    table: pd.DataFrame,
    first: str,
    second: str,
    *,
    title: str,
    subtitle: str = "",
    source: str = "",
    names: tuple[str, str],
    digits: int = 2,
) -> Figure:
    """Dwa stany tej samej jednostki połączone odcinkiem."""
    fig, ax = theme.figure(1.35 + 0.29 * len(table))
    rows = np.arange(len(table))
    ax.hlines(rows, table[first], table[second], color=theme.GRID, linewidth=3, zorder=1)
    for column, name, role in zip((first, second), names, ("naive", "aligned"), strict=True):
        ax.scatter(
            table[column],
            rows,
            s=58,
            color=theme.ROLES[role],
            edgecolor=theme.SURFACE,
            linewidth=1.2,
            label=name,
            zorder=3,
        )
    for row, (left, right) in enumerate(zip(table[first], table[second], strict=True)):
        for value, other in ((left, right), (right, left)):
            side = 1 if value >= other else -1
            ax.annotate(
                theme.number(float(value), digits),
                xy=(value, row),
                xytext=(8 * side, 0),
                textcoords="offset points",
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=8.5,
                bbox=BACKING,
            )
    ax.axvline(0, color=theme.MUTED, linewidth=0.9, zorder=1)
    ax.set_yticks(rows, [str(name) for name in table.index], color=theme.INK)
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.margins(x=0.14)
    theme.polish_axis(ax, x=1)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0)
    return theme.finish(fig, title, subtitle=subtitle, source=source)


def bars(
    values: pd.Series | pd.DataFrame,
    *,
    title: str,
    subtitle: str = "",
    source: str = "",
    colors: Sequence[str] | str = theme.SERIES[0],
    digits: int = 1,
    unit: str = "",
) -> Figure:
    """Poziome słupki z wartością na końcu. Kolumny ramki to panele o wspólnych wierszach i osi."""
    panels = values.to_frame() if isinstance(values, pd.Series) else values
    count = panels.shape[1]
    fig, axes = theme.figure(1.05 + 0.27 * len(panels), count)
    rows = np.arange(len(panels))
    for ax, (name, column) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        ax.barh(rows, column.to_numpy(), height=0.62, color=colors)
        for row, value in enumerate(column):
            ax.annotate(
                theme.number(float(value), digits) + unit,
                xy=(value, row),
                xytext=(4 if value >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=8.5,
            )
        ax.axvline(0, color=theme.MUTED, linewidth=0.9)
        ax.set_yticks(rows, [str(label) for label in panels.index], color=theme.INK)
        ax.set_ylim(len(panels) - 0.4, -0.6)
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.margins(x=0.14 * count)
        if count > 1:
            ax.set_title(str(name), loc="left", fontsize=9.5, color=theme.INK)
    return theme.finish(fig, title, subtitle=subtitle, source=source)


def curve(
    frame: pd.DataFrame,
    *,
    title: str,
    subtitle: str = "",
    source: str = "",
    xlabel: str = "",
    reference: tuple[float, str] | None = None,
    colors: Mapping[str, str] | None = None,
    digits: int = 1,
) -> Figure:
    """Zależność od parametru liczbowego (indeks ramki); `reference` = (wartość, opis)."""
    fig, ax = theme.figure(3.2)
    palette = colors or dict(zip(frame.columns, theme.SERIES, strict=False))
    ends = {}
    for name in frame.columns:
        ax.plot(frame.index, frame[name], color=palette[name])
        ends[str(name)] = (float(frame.index[-1]), float(frame[name].iloc[-1]))
    ax.axhline(0, color=theme.MUTED, linewidth=0.8)
    if reference:
        ax.axvline(reference[0], color=theme.MUTED, linewidth=1.0, linestyle=(0, (6, 4)))
        ax.annotate(
            reference[1],
            xy=(reference[0], 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2),
            textcoords="offset points",
            fontsize=8,
            color=theme.MUTED,
            va="top",
        )
    ax.set_xlabel(xlabel)
    ax.margins(x=0.01, y=0.12 if reference else 0.05)
    theme.polish_axis(ax, y=digits)
    if len(frame.columns) > 1:
        _end_labels(ax, ends, {str(name): color for name, color in palette.items()})
    return theme.finish(fig, title, subtitle=subtitle, source=source)
