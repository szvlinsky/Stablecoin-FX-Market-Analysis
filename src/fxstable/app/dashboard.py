"""Aplikacja: `uv run --group app streamlit run src/fxstable/app/dashboard.py`."""

from __future__ import annotations

import re
from collections.abc import Callable

import altair as alt
import pandas as pd
import streamlit as st

from fxstable.app import dolar
from fxstable.app.barometer import Barometer, fit_barometers, last_known
from fxstable.app.data import (
    MISSING,
    MODEL_CARD,
    election_nights,
    events,
    has_data,
    load_inputs,
    overview,
    replications,
    thesis_table,
    upcoming,
)
from fxstable.modeling.evaluation import r2_oos
from fxstable.modeling.settings import ExperimentName
from fxstable.report.barometer import ACCOUNTS, monthly_frames, warning_panel
from fxstable.report.inputs import Inputs
from fxstable.report.quote_timing import ORDER
from fxstable.report.synthesis import MARKET
from fxstable.viz.theme import INK, NEUTRAL, ROLES, number

DAY = "%d.%m.%Y"
DAYS, YEARS = alt.Axis(format=DAY), alt.Axis(format="%Y", tickCount="year")
COMMA = alt.Axis(labelExpr="replace(datum.label, '.', ',')")
MONTH = alt.Tooltip("data:T", format="%m.%Y")
GAIN = "R² ponad lepszy z prostych modeli"
VERDICTS = [
    {
        "Hipoteza": "H1: rynek otwarty",
        "Ocena": "wyniki zgodne",
        "Dlaczego": "brak istotnej poprawy w żadnym horyzoncie",
    },
    {
        "Hipoteza": "H2: zamknięty rachunek kapitałowy",
        "Ocena": "częściowo zgodne",
        "Dlaczego": "poprawa istotna, ale jej większość pochodzi z Argentyny i Nigerii",
    },
    {
        "Hipoteza": "H3: rynek zamknięty w nocy (Argentyna)",
        "Ocena": "warunkowo zgodne",
        "Dlaczego": "pomaga po nocach z dużą zmianą, w spokojnym 2026 r. już nie",
    },
    {
        "Hipoteza": "H4: kurs ogłaszany z opóźnieniem (Boliwia)",
        "Ocena": "brak potwierdzenia",
        "Dlaczego": "tylko 84 dni testu",
    },
]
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


def _forecast_lines(frame: pd.DataFrame, a: str, b: str, axis: alt.Axis = DAYS) -> None:
    """Prognozy A i B obok tego, co się wydarzyło."""
    names = {"target": "rzeczywista zmiana", a: "model A", b: "model B"}
    wide = frame[["date", *names]].rename(columns={"date": "data", **names})
    long = wide.melt("data", var_name="seria", value_name="zmiana kursu (log, %)")
    scale = alt.Scale(domain=list(LINES), range=list(LINES.values()))
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            alt.X("data:T", title="data prognozy", axis=axis),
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


def _calendar(currency: str) -> None:
    """Terminy znane z góry. Kalendarz nie jest cechą żadnego modelu."""
    st.subheader("Najbliższe wydarzenia")
    coming = upcoming(events(), currency, pd.Timestamp.now("UTC"))
    if coming.empty:
        st.info("Kalendarz się skończył. Nowe terminy dopisuje się w pliku `events.csv`.")
        return
    local = coming["time_utc"].dt.tz_convert("Europe/Warsaw")
    shown = pd.DataFrame(
        {
            "Czas polski": local.dt.strftime(f"{DAY} %H:%M"),
            "Wydarzenie": coming["event"],
            "Termin znany od": coming["known_since"].dt.strftime(DAY),
            "Źródło": coming["source"],
        }
    )
    link = st.column_config.LinkColumn(display_text="otwórz")
    st.dataframe(shown, hide_index=True, column_config={"Źródło": link})
    scope = "tylko decyzje Fed"
    if currency == "ARS":
        scope = "wybory (godzina zamknięcia lokali), inflację i decyzje Fed"
    st.caption(f"Kalendarz obejmuje {scope}. Terminy mogą się zmienić, a modele ich nie używają.")


def verdict() -> None:
    st.title("Czy cena stablecoina pomaga prognozować kursy walut?")
    st.write(
        "Tylko tam, gdzie zwykły rynek walutowy jest zamknięty lub ograniczony, i głównie w czasie "
        "napięć. Wykres pokazuje, ile cena stablecoina wnosi ponad **lepszy** z dwóch prostych "
        "modeli: historię kursu i rynku (A) albo prognozę „kurs się nie zmieni”."
    )
    table = overview()
    scale = alt.Scale(domain=list(MARKET.values()), range=[ROLES[key] for key in MARKET])
    base = alt.Chart(table).encode(
        alt.Y("Przypadek:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        alt.Color(
            "Rynek:N", scale=scale, legend=alt.Legend(orient="top", title=None, labelLimit=0)
        ),
        tooltip=["Przypadek", "R² A", "R² B", GAIN, "p CW (B a oba)", "Obserwacje"],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK, strokeWidth=1).encode(x="x:Q")
    span = base.mark_rule(strokeWidth=2).encode(
        alt.X("90% od:Q", title=GAIN, axis=COMMA), alt.X2("90% do:Q")
    )
    points = base.mark_circle(size=110, opacity=1).encode(alt.X(f"{GAIN}:Q"))
    _show((zero + span + points).properties(height=30 * len(table)), table)
    st.caption("Odcinki to przedziały 90%. Dla Boliwii próba jest za krótka, aby taki obliczyć.")
    st.subheader("Oceny hipotez")
    st.dataframe(pd.DataFrame(VERDICTS), hide_index=True)


def clock() -> None:
    st.title("Pułapka godzin")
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


def currency_card() -> None:
    st.title("Karta waluty")
    known, left, right = last_known(_data()), *st.columns(2)
    codes = list(known.index)
    currency = left.selectbox("Waluta", codes, index=_first(codes))
    horizon = right.selectbox("Horyzont (miesiące)", list(_frames()), index=1)
    row = known.loc[currency]
    premium, momentum = float(row["premium"]), float(row["momentum_3"])
    with st.expander("Zmień założenia"):
        one, two = st.columns(2)
        premium = one.number_input(
            "Premia (%)", -50.0, 300.0, round(premium, 1), key=f"premium_{currency}"
        )
        momentum = two.number_input(
            "Zmiana kursu z 3 miesięcy (%)",
            -100.0,
            300.0,
            round(momentum, 1),
            key=f"momentum_{currency}",
        )
    result = _barometers()[horizon].forecast(premium, momentum, row["account"])

    test = _frames()[horizon].dropna(subset=["model_a", "model_b"])
    level = _data().settings.hypotheses.monthly.premium_threshold_pct
    high = test["premium_median_12"] > level
    alike = test[(test["account"] == row["account"]) & (high == (premium > level))]
    recent = alike[alike["month"] >= "2024-01-01"]
    quality, lately = (r2_oos(g["target"], g["rw"], g["model_b"]) for g in (alike, recent))
    cells = st.columns(3)
    cells[0].metric("Premia", f"{number(premium, 1)}%")
    cells[1].metric(f"Prognoza na {horizon} mies.", f"{number(result.change, 1)}%")
    cells[2].metric("R² w podobnych sytuacjach", number(quality))
    st.write(
        f"Plus oznacza osłabienie waluty lokalnej. 80% błędów testu daje przedział od "
        f"{number(result.low, 1)}% do {number(result.high, 1)}%. Podobne sytuacje: rachunek "
        f"kapitałowy {ACCOUNTS[row['account']]}, premia {'powyżej' if premium > level else 'do'} "
        f"{level:g}% (liczba walut: {alike['currency'].nunique()}). Od 2024 r. R² wynosi tam "
        f"{number(lately)}."
    )
    if row["account"] == "open" or min(quality, lately) <= 0:
        st.warning(
            "Nie opieraj się na tej prognozie: w całym teście albo od 2024 r. model nie był tu "
            "lepszy niż „kurs się nie zmieni”."
        )
    elif premium <= level:
        st.info("Słaby sygnał: przy niskiej premii model niewiele wnosi.")
    else:
        st.info("Sygnał warto sprawdzić. Mówi, że napięcie narasta, a nie kiedy kurs się zmieni.")
    if result.extrapolated:
        st.warning("Takiej premii nie było w danych. Prognoza przedłuża linię poza próbę.")

    history = _data().hypothesis("monthly")
    history = history[(history["horizon"] == horizon) & (history["currency"] == currency)]
    shown = history[["month", "premium"]].dropna().set_axis(["data", "premia (%)"], axis=1)
    st.subheader("Premia krypto")
    line = alt.Chart(shown).mark_line(strokeWidth=2, color=ROLES["stablecoin"])
    tooltip = [MONTH, alt.Tooltip("premia (%):Q", format=".1f")]
    chart = line.encode(alt.X("data:T", axis=YEARS), alt.Y("premia (%):Q"), tooltip=tooltip)
    votes = events().query("currency == @currency and event.str.startswith('Wybory')")
    votes = votes.assign(data=votes["time_utc"].dt.tz_localize(None))
    votes = votes[votes["data"] <= shown["data"].max()]
    if len(votes):
        label = [alt.Tooltip("event:N", title="wydarzenie"), alt.Tooltip("data:T", format=DAY)]
        marks = alt.Chart(votes).mark_rule(strokeDash=[4, 4], strokeWidth=2, color=NEUTRAL)
        chart = marks.encode(alt.X("data:T"), tooltip=label) + chart
    _show(chart, shown)
    if len(votes):
        st.caption("Linie przerywane to dni wyborów.")
    own = test[test["currency"] == currency].sort_values("month").rename(columns={"month": "date"})
    if len(own):
        st.subheader("Prognozy z testu i to, co się wydarzyło")
        _r2(own, "model_a", "model_b")
        _forecast_lines(own, "model_a", "model_b", YEARS)
    _calendar(currency)
    st.caption(f"Ostatnie dane tej waluty: {row['month']:%m.%Y}. MFW podaje je z opóźnieniem.")


def warnings() -> None:
    st.title("Ile warte jest ostrzeżenie?")
    st.write(
        "Ostrzeżenie pojawia się, gdy premia przekracza próg po co najmniej sześciu miesiącach "
        "poniżej niego. Trafne jest wtedy, gdy waluta osłabła potem o ponad 10%."
    )
    left, right = st.columns(2)
    threshold = left.slider("Próg premii (%)", 3, 30, 10)
    closed = right.checkbox("Tylko zamknięty rachunek kapitałowy")
    panel = warning_panel(_data())
    if closed:
        panel = panel[panel["account"] == "closed"]
    quiet = panel[panel["before"] <= threshold]
    alarms = quiet[quiet["premium_pct"] > threshold]
    cells = st.columns(3)
    cells[0].metric("Ostrzeżenia od 2018 r.", number(len(alarms), 0))
    for cell, months in zip(cells[1:], (6, 12), strict=True):
        hits = alarms[f"hit_{months}"].dropna()
        cell.metric(f"Trafne w {months} mies.", f"{int(hits.sum())} z {len(hits)}")
        cell.caption(f"Zwykła częstość: {number(100 * quiet[f'hit_{months}'].mean(), 0)}%")
    st.info(
        "To sygnał „zwróć uwagę”, a nie prognoza dewaluacji: większość ostrzeżeń się nie "
        "sprawdza, a w Argentynie i Nigerii premia była wysoka przez całe lata."
    )
    outcome = {1.0: "tak", 0.0: "nie"}
    shown = pd.DataFrame(
        {
            "Miesiąc": alarms["month"].dt.strftime("%Y-%m"),
            "Waluta": alarms["currency"],
            "Premia (%)": alarms["premium_pct"].round(1),
            "Osłabienie w 6 mies.": alarms["hit_6"].map(outcome).fillna("brak danych"),
            "Osłabienie w 12 mies.": alarms["hit_12"].map(outcome).fillna("brak danych"),
        }
    )
    st.dataframe(shown.sort_values("Miesiąc", ascending=False), hide_index=True)


def next_day() -> None:
    st.title("Prognoza na następny dzień")
    case = st.radio("Rynek", ["Argentyna", "Boliwia i Kolumbia"], horizontal=True)
    if case == "Argentyna":
        argentina()
    else:
        official()


def argentina() -> None:
    st.write(
        "Giełda jest zamknięta od 17:00, a USDT notuje się całą noc. Jego ruch do 10:00 rano "
        "zapowiada zmianę kursu między zamknięciami sesji, ale głównie po nocach z dużą zmianą."
    )
    rate = st.radio("Kurs", ["mep", "ccl"], format_func=str.upper, horizontal=True)
    table = _data().hypothesis("overnight")
    currency = _data().settings.hypotheses.overnight.currency
    table = _with_ols(table[table["rate"] == rate], "overnight", rate, currency)
    moved = st.slider("Najmniejsza nocna zmiana ceny USDT (%)", 0.0, 3.0, 0.0, 0.25)
    kept = table[table["night"].abs() >= moved].sort_values("date")
    _r2(kept, "OLS_A", "OLS_B")
    x, y = "nocna zmiana ceny USDT (%)", "zmiana kursu na sesji (%)"
    shown = kept[["date", "night", "target"]].set_axis(["data", x, y], axis=1)
    _show(_scatter(shown, x, y, ROLES["stablecoin"], float(table["night"].abs().max())), shown)
    st.subheader("Kiedy sygnał pomagał")
    st.dataframe(thesis_table("6_3_kiedy_pomaga"), hide_index=True)
    st.caption("To dokładność prognozy, a nie zysk z handlu: praca nie ocenia opłacalności.")
    st.subheader("Noce po wyborach")
    st.write(
        "Wybory są w niedzielę, gdy giełda stoi, a USDT nadal się notuje. Dlatego po nich jego "
        "nocna cena może znaczyć więcej niż zwykle. To przypuszczenie: przypadków jest za mało, "
        "aby je sprawdzić."
    )
    nights = election_nights(events(), _data().hypothesis("overnight").query("rate == @rate"))
    nights["date"] = nights["date"].dt.strftime(DAY)
    for column in ("night", "target"):
        nights[column] = nights[column].map(lambda value: number(value, 1))
    st.dataframe(nights.set_axis(["Sesja", "Po czym", x, y], axis=1), hide_index=True)
    _calendar(currency)


def official() -> None:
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
    st.title("Metoda i dane")
    settings = _data().settings
    st.write(f"Próba kończy się {settings.sample.end:%d.%m.%Y}. Aplikacja nie pobiera danych.")
    st.dataframe(thesis_table("1_1_zrodla"), hide_index=True)
    card = MODEL_CARD.read_text(encoding="utf-8")
    card = re.sub(r"\[(.+?)\]\(\w+\.md\)", r"\1", card)  # odnośniki działają tylko w repozytorium
    st.markdown(re.sub(r"^#", "##", card, flags=re.MULTILINE))
    st.subheader("Test na nowych danych")
    found = replications()
    if found:
        end = st.selectbox("Koniec próby", sorted(found, reverse=True))
        st.dataframe(found[end], hide_index=True)
    else:
        st.info("Test końcowy jeszcze się nie odbył. Wynik pojawi się po `fxstable replicate`.")


PAGES: dict[str, Callable[[], None]] = {
    "Kiedy ufać": verdict,
    "Karta waluty": currency_card,
    "Ostrzeżenia": warnings,
    "Następny dzień": next_day,
    "Dólar hoy": lambda: dolar.page(_data()),
    "Pułapka godzin": clock,
    "Metoda i dane": method,
}


def main() -> None:
    st.set_page_config(page_title="Stablecoiny a kursy walut", layout="wide")
    page = st.sidebar.radio("Strona", list(PAGES))
    st.sidebar.caption(f"Dane do {_data().settings.sample.end:%d.%m.%Y}, zamrożone.")
    if has_data(_data()):
        PAGES[page]()
    else:
        st.error(MISSING)


if __name__ == "__main__":
    main()
