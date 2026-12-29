"""Strona „Dólar hoy” po hiszpańsku: ceny z dziś wpisuje użytkownik, tło daje zamrożona próba."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from fxstable.report.argentina import Market
from fxstable.report.inputs import Inputs
from fxstable.viz.theme import number

FREE = "2025-04-14"  # pierwsza sesja po zniesieniu większości ograniczeń (cepo)
EDGES = (0.0, 0.25, 0.5, 1.0, np.inf)  # przedziały nocnego ruchu USDT (%)


def cost_per_dollar(prices: dict[str, float], fees: dict[str, float]) -> pd.Series:
    """Cena dolara z prowizją (%), od najtańszej."""
    full = {name: price * (1 + fees.get(name, 0.0) / 100) for name, price in prices.items()}
    return pd.Series(full).sort_values()


def gap_history(market: Market) -> pd.Series:
    """USDT względem kursu oficjalnego (%) na zamknięciach sesji od zniesienia ograniczeń."""
    daily = market.daily("MEP")
    gap: pd.Series = 100 * (daily["USDT"] / daily["oficjalny"] - 1)
    return gap[gap.index >= pd.Timestamp(FREE)].dropna()


def same_direction(table: pd.DataFrame, move: float) -> tuple[int, int]:
    """Ile razy kurs poszedł za USDT po nocach z ruchem o podobnej wielkości (trafne, wszystkie)."""
    place = int(np.searchsorted(EDGES, abs(move), side="right")) - 1
    size = table["night"].abs()
    alike = table[(size >= EDGES[place]) & (size < EDGES[place + 1])]
    return int((np.sign(alike["night"]) == np.sign(alike["target"])).sum()), len(alike)


def _pesos(value: float) -> str:
    return f"$ {value:,.0f}".replace(",", ".")


def _night_message(move: float, hits: int, total: int) -> None:
    record = f"Con noches parecidas, el MEP cerró en la misma dirección {hits} de {total} veces"
    if abs(move) < EDGES[1]:
        st.info(f"Movimiento normal: no dice nada. {record}, como tirar una moneda.")
    elif abs(move) < EDGES[3]:
        st.info(f"Señal débil. {record}.")
    else:
        st.warning(
            f"Movimiento grande y poco común. {record}. Puede haber una noticia fuera del horario "
            "de la bolsa: averiguá qué pasó antes de decidir."
        )


def page(data: Inputs) -> None:
    st.title("Dólar hoy")
    market = Market(data)
    last = market.daily("MEP").dropna(subset=["MEP", "oficjalny", "USDT"]).iloc[-1]
    st.write(
        "Escribí los precios de hoy. La página no descarga cotizaciones: los valores iniciales son "
        f"del {last.name:%d.%m.%Y}."
    )
    names = {"Oficial": "oficjalny", "MEP": "MEP", "USDT": "USDT"}
    cells = st.columns(3)
    prices = {
        name: cell.number_input(f"{name} (pesos)", 1.0, 1e6, round(float(last[key])) * 1.0, 1.0)
        for cell, (name, key) in zip(cells, names.items(), strict=True)
    }
    fees = {
        name: cell.number_input(f"Comisión {name} (%)", 0.0, 20.0, 0.0, 0.1)
        for cell, name in zip(cells, names, strict=True)
    }

    st.subheader("¿Dónde sale más barato?")
    full = cost_per_dollar(prices, fees)
    for cell, (name, value) in zip(st.columns(3), full.items(), strict=True):
        extra = 100 * (value / full.iloc[0] - 1)
        cell.metric(str(name), _pesos(value))
        cell.caption("el más barato" if extra == 0 else f"{number(extra, 1)}% más caro")
    st.caption(
        "Sin impuestos ni límites de compra. Un USDT no es un dólar en el banco: "
        "depende de su emisor y de la plataforma."
    )

    st.subheader("¿La brecha está alta?")
    gap, history = 100 * (prices["USDT"] / prices["Oficial"] - 1), gap_history(market)
    share = 100 * float((history < gap).mean())
    st.write(
        f"El USDT está **{number(gap, 1)}%** sobre el oficial. Desde abril de 2025 lo habitual fue "
        f"{number(history.median(), 1)}%, y la brecha fue menor que la de hoy en "
        f"{number(share, 0)} de cada 100 ruedas."
    )

    st.subheader("¿Dice algo lo que pasó de noche?")
    close = st.number_input(
        "USDT a las 17:00 de la última rueda (pesos)", 1.0, 1e6, prices["USDT"], 1.0
    )
    move = 100 * float(np.log(prices["USDT"] / close))
    table = data.hypothesis("overnight").dropna(subset=["night", "target"])
    table = table[(table["rate"] == "mep") & (table["origin"] >= market.start)]
    st.write(f"Desde el cierre, el USDT se movió **{number(move, 2)}%**.")
    _night_message(move, *same_direction(table, move))
    st.caption(
        "Es historia de 2025 y 2026, no un pronóstico ni una recomendación de inversión. "
        "En 2026, un año tranquilo, la señal dejó de ayudar."
    )
