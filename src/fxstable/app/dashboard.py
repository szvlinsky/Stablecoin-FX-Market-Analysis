"""Aplikacja: `uv run --group app streamlit run src/fxstable/app/dashboard.py`."""

from __future__ import annotations

import re
from collections.abc import Callable

import altair as alt
import pandas as pd
import streamlit as st

from fxstable.app.barometer import Barometer, fit_barometers, last_known
from fxstable.app.data import (
    MISSING,
    MODEL_CARD,
    has_data,
    load_inputs,
    replications,
    thesis_table,
)
from fxstable.modeling.evaluation import r2_oos
from fxstable.modeling.settings import ExperimentName
from fxstable.report.barometer import ACCOUNTS, TWO, monthly_frames
from fxstable.report.inputs import Inputs
from fxstable.report.quote_timing import ORDER
from fxstable.viz.theme import INK, NEUTRAL, ROLES, number

DAYS = alt.Axis(format="%d.%m.%Y")
LINES = {"rzeczywista zmiana": INK, "model A": NEUTRAL, "model B": ROLES["model_b"]}


@st.cache_resource
def _data() -> Inputs:
    return load_inputs()


@st.cache_resource
def _frames() -> dict[int, pd.DataFrame]:
    return monthly_frames(_data())


@st.cache_resource
def _barometers() -> dict[int, Barometer]:
    return fit_barometers(_data())


def _show(chart: alt.Chart | alt.LayerChart, table: pd.DataFrame) -> None:
    """Wykres i te same dane w tabeli, bo sam kolor nie wystarcza każdemu czytelnikowi."""
    st.altair_chart(chart, width="stretch")
    with st.expander("Dane z wykresu"):
        st.dataframe(table, hide_index=True)


def _scatter(frame: pd.DataFrame, x: str, y: str, color: str, span: float) -> alt.Chart:
    """`span`: zasięg osi X, wspólny dla porównywanych wykresów."""
    chart: alt.Chart = (
        alt.Chart(frame)
        .mark_circle(size=64, opacity=0.35, color=color)
        .encode(
            alt.X(f"{x}:Q", scale=alt.Scale(domain=[-span, span])),
            alt.Y(f"{y}:Q"),
            tooltip=[
                "data:T",
                alt.Tooltip(f"{x}:Q", format=".2f"),
                alt.Tooltip(f"{y}:Q", format=".2f"),
            ],
        )
    )
    return chart


def _forecast_lines(frame: pd.DataFrame, a: str, b: str) -> None:
    """Prognozy A i B obok tego, co się wydarzyło."""
    names = {"target": "rzeczywista zmiana", a: "model A", b: "model B"}
    wide = frame[["date", *names]].rename(columns={"date": "data", **names})
    long = wide.melt("data", var_name="seria", value_name="zmiana kursu (log, %)")
    scale = alt.Scale(domain=list(LINES), range=list(LINES.values()))
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            alt.X("data:T", title="data prognozy", axis=DAYS),
            alt.Y("zmiana kursu (log, %):Q"),
            alt.Color("seria:N", scale=scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=["data:T", "seria:N", alt.Tooltip("zmiana kursu (log, %):Q", format=".2f")],
        )
    )
    _show(chart, wide)


def _r2(frame: pd.DataFrame, a: str, b: str) -> None:
    """R² obu modeli względem błądzenia losowego."""
    y, columns = frame["target"], st.columns(3)
    for column, name, forecast in zip(columns, ("model A", "model B"), (a, b), strict=False):
        column.metric(f"R² poza próbą, {name}", number(r2_oos(y, 0 * y, frame[forecast])))
    columns[2].metric("Obserwacje", number(len(frame), 0))


def _with_ols(
    table: pd.DataFrame, experiment: ExperimentName, task: str, currency: str
) -> pd.DataFrame:
    """Dni testu z prognozami OLS dla tabeli, która opisuje jedną walutę."""
    joined = _data().with_forecasts(table.assign(currency=currency), experiment, 1, task)
    return joined.dropna(subset=["OLS_A", "OLS_B", "target"])


def _first(currencies: list[str]) -> int:
    """Argentyna na początek, bo to najważniejszy przykład w pracy."""
    return currencies.index("ARS") if "ARS" in currencies else 0


def start() -> None:
    st.title("Czy cena stablecoina pomaga prognozować kursy walut?")
    st.write(
        "Tylko tam, gdzie zwykły rynek walutowy jest zamknięty lub ograniczony. "
        "Model A zna historię kursu i rynku, a model B także dane o stablecoinach."
    )
    verdicts: dict[str, tuple[ExperimentName, str, int, str]] = {
        "H1: rynek otwarty": ("daily", "all", 1, "zgodna: brak istotnej poprawy"),
        "H2: zamknięty rachunek kapitałowy": (
            "barometer",
            "closed",
            6,
            "częściowo zgodna: większość poprawy z Argentyny i Nigerii",
        ),
        "H3: Argentyna między sesjami (MEP)": (
            "overnight",
            "all",
            1,
            "warunkowo zgodna: działa w czasie napięć",
        ),
        "H4: Boliwia, cena P2P": ("official", "all", 1, "niepotwierdzona: 84 dni testu"),
    }
    rows = []
    for name, (experiment, group, horizon, verdict) in verdicts.items():
        table = _data().measures(experiment)
        table = table[(table["group"] == group) & (table["horizon"] == horizon)]
        row = table[(table["model"] == "OLS") & (table["task"] != "ccl")].iloc[0]
        scores = {"R² model A": number(row["r2_a"]), "R² model B": number(row["r2_b"])}
        rows.append({"Hipoteza": name, **scores, "Ocena": verdict})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "R² względem błądzenia losowego: 0 oznacza prognozę nie lepszą niż „kurs się nie zmieni”. "
        "H2 w horyzoncie 6 miesięcy, pozostałe na następny dzień."
    )


def clock() -> None:
    st.title("H1: złudzenie godzin")
    st.write(
        "Dzienna cena USDT i dzienny kurs mają tę samą datę, ale różne godziny. Cena USDT z końca "
        "doby „zna” już zmianę kursu, którą ma prognozować."
    )
    currency = st.selectbox("Waluta", ORDER)
    link = st.radio("Cena USDT", ["ta sama data", "ta sama chwila"], horizontal=True)
    table = _data().hypothesis("clock")
    table = table[(table["currency"] == currency) & (table["source"] == "yahoo") & table["usable"]]
    table = table.dropna(subset=["excess_by_date", "excess_in_window", "target"])
    left, right = st.columns(2)
    for place, name, column in (
        (left, "ta sama data", "excess_by_date"),
        (right, "ta sama chwila", "excess_in_window"),
    ):
        place.metric(f"Korelacja: {name}", number(table[column].corr(table["target"])))
    by_date = link == "ta sama data"
    span = float(table[["excess_by_date", "excess_in_window"]].abs().max().max())
    x, y = "odchylenie premii (%)", "następna zmiana kursu (%)"
    chosen = "excess_by_date" if by_date else "excess_in_window"
    shown = table[["date", chosen, "target"]].set_axis(["data", x, y], axis=1)
    _show(_scatter(shown, x, y, ROLES["naive" if by_date else "aligned"], span), shown)
    st.subheader("Wszystkie waluty")
    st.dataframe(thesis_table("2_1_yahoo"), hide_index=True)


def capital() -> None:
    st.title("H2: premia przy zamkniętym rachunku kapitałowym")
    left, right = st.columns(2)
    horizon = left.selectbox("Horyzont (miesiące)", list(_frames()), index=1)
    names = {label: key for key, label in ACCOUNTS.items()}
    account = names[right.radio("Rachunek kapitałowy", list(names), horizontal=True)]
    without = st.checkbox("Pomiń Argentynę i Nigerię")
    test = _frames()[horizon].dropna(subset=["model_a", "model_b"])
    group = test[test["account"] == account]
    if without:
        group = group[~group["currency"].isin(TWO)]
    _r2(group, "model_a", "model_b")

    currencies = sorted(group["currency"].unique())
    currency = st.selectbox("Waluta", currencies, index=_first(currencies))
    one = group[group["currency"] == currency].sort_values("month")
    one = one.rename(columns={"month": "date"})
    st.subheader(f"{currency}: prognoza i rzeczywista zmiana kursu oficjalnego")
    _forecast_lines(one, "model_a", "model_b")
    st.subheader(f"{currency}: premia krypto")
    premium = one[["date", "premium"]].set_axis(["data", "premia (%)"], axis=1)
    line = alt.Chart(premium).mark_line(strokeWidth=2, color=ROLES["stablecoin"])
    tooltip = ["data:T", alt.Tooltip("premia (%):Q", format=".2f")]
    _show(line.encode(alt.X("data:T", axis=DAYS), alt.Y("premia (%):Q"), tooltip=tooltip), premium)
    _calculator(horizon)


def _calculator(horizon: int) -> None:
    st.header("Kalkulator barometru")
    known, model = last_known(_data()), _barometers()[horizon]
    codes = list(known.index)
    currency = st.selectbox("Zacznij od waluty", codes, index=_first(codes))
    row = known.loc[currency]
    left, right = st.columns(2)
    premium = left.number_input(
        "Premia (%)", -50.0, 300.0, round(float(row["premium"]), 1), key=f"premium_{currency}"
    )
    momentum = right.number_input(
        "Zmiana kursu z 3 miesięcy (%)",
        -100.0,
        300.0,
        round(float(row["momentum_3"]), 1),
        key=f"momentum_{currency}",
    )
    result = model.forecast(premium, momentum, row["account"])
    st.metric(f"Prognoza zmiany kursu dolara na {horizon} mies.", f"{number(result.change, 1)}%")
    st.write(
        f"Przedział z 80% błędów testu: od {number(result.low, 1)}% "
        f"do {number(result.high, 1)}%. Plus oznacza osłabienie waluty lokalnej."
    )
    st.caption(
        f"Wartości początkowe: {row['month']:%m.%Y}. Rachunek {ACCOUNTS[row['account']]}. "
        f"Model oszacowano na {number(model.observations, 0)} obserwacjach z zamrożonej próby."
    )
    if row["account"] == "open":
        st.warning("Przy otwartym rachunku model nie był lepszy od błądzenia losowego.")
    if result.extrapolated:
        st.warning("Takiej premii nie było w danych. Prognoza przedłuża linię poza próbę.")


def argentina() -> None:
    st.title("H3: Argentyna między sesjami")
    st.write("Czy nocna zmiana ceny USDT zapowiada kurs dolara na następnej sesji?")
    rate = st.radio("Kurs", ["mep", "ccl"], format_func=str.upper, horizontal=True)
    table = _data().hypothesis("overnight")
    currency = _data().settings.hypotheses.overnight.currency
    table = _with_ols(table[table["rate"] == rate], "overnight", rate, currency)
    skipped = st.slider("Pomiń sesje, w których model B zyskał najwięcej", 0, 20, 0)
    gain = table["target"] ** 2 - (table["target"] - table["OLS_B"]) ** 2
    kept = table.loc[gain.sort_values(ascending=False).index[skipped:]].sort_values("date")
    _r2(kept, "OLS_A", "OLS_B")
    x, y = "nocna zmiana ceny USDT (%)", "zmiana kursu na sesji (%)"
    shown = kept[["date", "night", "target"]].set_axis(["data", x, y], axis=1)
    _show(_scatter(shown, x, y, ROLES["stablecoin"], float(table["night"].abs().max())), shown)
    st.subheader("Kiedy sygnał pomagał")
    st.dataframe(thesis_table("6_3_kiedy_pomaga"), hide_index=True)
    st.caption("To dokładność prognozy, a nie zysk z handlu: praca nie ocenia opłacalności.")


def official() -> None:
    st.title("H4: Boliwia i Kolumbia")
    st.write(
        "Boliwia to pilotaż na 84 dniach. W Kolumbii działa zwykły rynek, więc można sprawdzić, "
        "czy USDT wnosi coś ponad niego."
    )
    currency = _data().settings.hypotheses.official.currency
    table = _with_ols(_data().hypothesis("official"), "official", "central_bank", currency)
    _r2(table, "OLS_A", "OLS_B")
    _forecast_lines(table, "OLS_A", "OLS_B")
    st.subheader("Boliwia")
    st.dataframe(thesis_table("7_1_boliwia"), hide_index=True)
    st.subheader("Kolumbia")
    st.dataframe(thesis_table("7_5_kolumbia"), hide_index=True)


def method() -> None:
    st.title("Dane i metoda")
    settings = _data().settings
    st.write(f"Próba kończy się {settings.sample.end:%d.%m.%Y}. Aplikacja nie pobiera danych.")
    st.dataframe(thesis_table("1_1_zrodla"), hide_index=True)
    card = MODEL_CARD.read_text(encoding="utf-8")
    card = re.sub(r"\[(.+?)\]\(\w+\.md\)", r"\1", card)  # odnośniki działają tylko w repozytorium
    st.markdown(re.sub(r"^#", "##", card, flags=re.MULTILINE))


def fresh() -> None:
    st.title("Nowe dane")
    found = replications()
    if not found:
        st.info("Test końcowy jeszcze się nie odbył. Wynik pojawi się po `fxstable replicate`.")
        return
    end = st.selectbox("Koniec próby", sorted(found, reverse=True))
    st.write("Praca, cała dłuższa próba i same nowe prognozy:")
    st.dataframe(found[end], hide_index=True)


PAGES: dict[str, Callable[[], None]] = {
    "Start": start,
    "H1: złudzenie godzin": clock,
    "H2: barometr premii": capital,
    "H3: Argentyna": argentina,
    "H4: Boliwia i Kolumbia": official,
    "Dane i metoda": method,
    "Nowe dane": fresh,
}


def main() -> None:
    st.set_page_config(page_title="Stablecoiny a kursy walut", layout="wide")
    page = st.sidebar.radio("Strona", list(PAGES))
    if has_data(_data()):
        PAGES[page]()
    else:
        st.error(MISSING)


if __name__ == "__main__":
    main()
