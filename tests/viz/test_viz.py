from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import matplotlib.image
import pandas as pd
import pytest

matplotlib.use("Agg")

from fxstable.viz import charts, tables, theme  # noqa: E402


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [(1234.5, 1, "1 234,5"), (-0.126, 2, "−0,13"), (0.0, 0, "0"), (-0.001, 2, "0,00")],
)
def test_numbers_follow_polish_typography(value: float, digits: int, expected: str) -> None:
    assert theme.number(value, digits) == expected


def test_every_template_draws_and_saves(tmp_path: Path) -> None:
    theme.use()
    days = pd.date_range("2024-01-01", periods=30, freq="D")
    wide = pd.DataFrame({"a": range(30), "b": range(30, 60)}, index=days, dtype=float)
    table = pd.DataFrame(
        {"r2_oos": [0.2, -0.1], "ci_low": [0.1, -0.2], "ci_high": [0.3, 0.05]}, index=["x", "y"]
    )
    spans = pd.DataFrame({"start": ["2020-01-01"], "end": ["2024-01-01"]}, index=["TRY"])
    event = pd.DataFrame({"ARS": [1.0, 5.0, 2.0], "NGN": [2.0, 3.0, 1.0]}, index=[-1, 0, 1])
    figures = [
        charts.lines(wide, title="t", events={"2024-01-10": "zdarzenie"}),
        charts.forest(table, title="t"),
        charts.dumbbell(table, "ci_low", "ci_high", title="t", names=("przed", "po")),
        charts.bars(table["r2_oos"], title="t"),
        charts.paths({"g": event}, title="t", colors={"g": theme.SERIES[0]}),
        charts.curve(wide.reset_index(drop=True), title="t", reference=(5, "punkt")),
        charts.coverage(spans, title="t"),
    ]
    for number, figure in enumerate(figures):
        assert theme.save(figure, f"f{number}", tmp_path).stat().st_size > 5_000
        assert (tmp_path / f"f{number}.pdf").exists()


def test_plain_version_drops_captions_and_keeps_the_figure_unchanged(tmp_path: Path) -> None:
    theme.use()
    values = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    figure = charts.bars(values, title="Tytuł", subtitle="podtytuł", source="opracowanie własne.")
    before = tuple(figure.get_size_inches())
    full = matplotlib.image.imread(theme.save(figure, "f", tmp_path))
    plain = matplotlib.image.imread(tmp_path / "f_plain.png")
    assert plain.shape[1] == full.shape[1] and plain.shape[0] < 0.9 * full.shape[0]
    assert tuple(figure.get_size_inches()) == before
    assert all(text.get_visible() for text in figure.texts)


def test_table_uses_polish_numbers_and_saves_csv(tmp_path: Path) -> None:
    frame = pd.DataFrame({"waluta": ["ARS", "TRY"], "n": [1200, 5], "r2": [0.456, float("nan")]})
    style = tables.show(frame, "Tabela", name="t", index=False, folder=tmp_path)
    text = (tmp_path / "t.csv").read_text(encoding="utf-8-sig")
    assert text.splitlines() == ["waluta;n;r2", "ARS;1 200;0,46", "TRY;5;–"]
    assert "<caption>Tabela</caption>" in style.to_html()


def test_verify_quotes_stops_on_a_stale_number() -> None:
    tables.verify_quotes({"R²": (0.4561, "0,46"), "spadek": (-3.0, "−3")})
    with pytest.raises(AssertionError, match="w tekście 0,40, policzone 0,46"):
        tables.verify_quotes({"R²": (0.4561, "0,40")})


def test_tiny_p_values_are_not_shown_as_zero() -> None:
    frame = pd.DataFrame({"p": [0.00002, 0.0412], "n": [0, 3]})
    text = tables.polish(frame, {"p": 3})
    assert text["p"].tolist() == ["<0,001", "0,041"]
    assert text["n"].tolist() == ["0", "3"]


@pytest.mark.parametrize(
    ("ticks", "digits", "expected"),
    [
        ([0.0, 0.05, 0.1, 0.15], 1, ["0,00", "0,05", "0,10", "0,15"]),
        ([0.0, 0.1, 0.1 + 0.2], 1, ["0,0", "0,1", "0,3"]),
        ([-10.0, 0.0, 10.0], 0, ["−10%", "0%", "10%"]),
    ],
)
def test_axis_labels_never_repeat(ticks: list[float], digits: int, expected: list[str]) -> None:
    unit = "%" if digits == 0 else ""
    assert theme.PolishTicks(digits, unit).format_ticks(ticks) == expected


@pytest.mark.parametrize(
    ("start", "end", "pattern"),
    [
        ("2025-10-24", "2025-10-28", r"\d\d\.\d\d\n\d\d:\d\d"),
        ("2023-05-01", "2025-11-30", r"\d\d\.\d{4}"),
        ("2018-01-01", "2026-11-30", r"\d{4}"),
    ],
)
def test_dates_match_the_span_of_the_axis(start: str, end: str, pattern: str) -> None:
    days = pd.date_range(start, end, periods=20)
    figure = charts.lines(pd.DataFrame({"a": range(20)}, index=days, dtype=float), title="t")
    figure.canvas.draw()
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert labels and all(re.fullmatch(pattern, label) for label in labels)


def test_descriptions_of_close_events_do_not_overlap() -> None:
    days = pd.date_range("2025-10-24", periods=100, freq="h")
    frame = pd.DataFrame({"a": range(100)}, index=days, dtype=float)
    events = {"2025-10-26 18:00": "koniec głosowania", "2025-10-27 10:30": "otwarcie giełdy"}
    figure = charts.lines(frame, title="t", events=events)
    figure.canvas.draw()
    first, second = (
        text.get_window_extent()
        for text in figure.axes[0].texts
        if text.get_text() in events.values()
    )
    assert not first.overlaps(second)
