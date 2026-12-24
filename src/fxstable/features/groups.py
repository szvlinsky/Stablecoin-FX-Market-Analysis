"""Grupy cech. Każda funkcja dostaje panel jednej waluty (wiersze = dni z obserwowanym kursem,
kolumna `lvl` = poziom celu) i używa wyłącznie operacji wstecznych (diff, rolling, shift >= 0),
więc cecha w dniu t zależy tylko od wierszy <= t, a panel *as-of* gwarantuje, że te wiersze
były znane w momencie decyzji."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fxstable.features.ops import safe_log
from fxstable.features.registry import feature_group
from fxstable.features.settings import FeaturesConfig

# waluta -> (kolumna kursu równoległego, kolumna kursu oficjalnego z tego samego źródła)
PARALLEL_RATES: dict[str, tuple[str, str]] = {"ARS": ("bluelytics_blue", "bluelytics_oficial")}

# waluta -> obszar BIS stopy polityki (kolumna panelu bis_<obszar>); brak serii = cechy NaN
POLICY_AREA: dict[str, str] = {
    "TRY": "TR", "BRL": "BR", "ARS": "AR", "MXN": "MX", "COP": "CO", "PLN": "PL",
    "UAH": "UA", "KRW": "KR", "IDR": "ID", "KZT": "KZ", "ZAR": "ZA", "NGN": "NG",
}  # fmt: skip

# waluta -> kolumna panelu ze stopą lokalną, gdy seria BIS się nie nadaje: BIS skończył serię AR
# 2025-07-10, więc dla ARS w całej próbie używamy stopy depozytów 30-dniowych
LOCAL_RATE: dict[str, str] = {"ARS": "argentina_deposit_30d"}

NAN = np.nan


def _col(p: pd.DataFrame, name: str) -> pd.Series:
    """Kolumna panelu albo NaN, gdy jest strukturalnie niedostępna (np. brak drugiej giełdy)."""
    return p[name] if name in p.columns else pd.Series(NAN, index=p.index)


def _frame(group: str, columns: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame({f"{group}_{name}": s for name, s in columns.items()})


def _parkinson_var(high: pd.Series, low: pd.Series) -> pd.Series:
    """Dzienna wariancja Parkinsona: (ln(H/L))^2 / (4 ln 2); tylko dla H >= L > 0."""
    ok = (low > 0) & (high >= low)
    log_range = safe_log(high.where(ok) / low.where(ok))
    return log_range * log_range / float(4 * np.log(2))


def _root_mean(variance: pd.Series, window: int) -> pd.Series:
    """Zmienność z okna: pierwiastek średniej dziennych wariancji."""
    mean = variance.rolling(window).mean()
    return pd.Series(np.sqrt(mean), index=mean.index)


def _after_closed(p: pd.DataFrame) -> pd.Series:
    return pd.Series(p["date"].diff().dt.days >= 3, index=p.index)


@feature_group("base")
def base(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Opóźnione zwroty, momentum i zmienność własnego kursu (poziomu celu)."""
    lv = safe_log(p["lvl"])
    r1, w = lv.diff(), cfg.windows
    cols = {f"ret_lag{k}": r1.shift(k - 1) for k in cfg.lags}
    for name, n in (("short", w.short), ("medium", w.medium), ("long", w.long)):
        cols[f"mom_{name}"] = lv.diff(n)
        cols[f"vol_{name}"] = r1.rolling(n).std()
    return _frame("base", cols)


@feature_group("fx_range", requires=("fx_prev_high", "fx_prev_low"))
def fx_range(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Zmienność Parkinsona kursu z ostatnich zakończonych barów (okno krótkie i średnie)."""
    daily = _parkinson_var(p["fx_prev_high"], p["fx_prev_low"])
    w = cfg.windows
    return _frame(
        "range", {"fx_short": _root_mean(daily, w.short), "fx_medium": _root_mean(daily, w.medium)}
    )


@feature_group("calendar")
def calendar(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Pierwszy dzień po przerwie w notowaniach kursu (weekend lub święto)."""
    return _frame("cal", {"after_closed": _after_closed(p).astype(float)})


@feature_group("risk", requires=("fred_vixcls",))
def risk(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Globalna awersja do ryzyka: poziom i zmiany indeksu VIX."""
    vix = p["fred_vixcls"]
    return _frame(
        "risk", {"vix": vix, "vix_chg_1": vix.diff(), "vix_chg_short": vix.diff(cfg.windows.short)}
    )


@feature_group(
    "us_macro",
    requires=("yahoo_market_dxy", "fred_dtwexemegs", "fred_dgs10", "fred_dgs2", "fred_dff"),
)
def us_macro(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Dolar i stopy USA: DXY, dolar rynków wschodzących, rentowności, nachylenie, Fed Funds."""
    n = cfg.windows.short
    dxy, em = safe_log(p["yahoo_market_dxy"]), safe_log(p["fred_dtwexemegs"])
    spread = p["fred_dgs10"] - p["fred_dgs2"]
    return _frame(
        "macro",
        {
            "dxy_ret_1": dxy.diff(), "dxy_ret_short": dxy.diff(n), "emdollar_ret_short": em.diff(n),
            "ust10_chg_short": p["fred_dgs10"].diff(n), "ust2_chg_short": p["fred_dgs2"].diff(n),
            "term_spread": spread, "term_spread_chg_short": spread.diff(n),
            "fedfunds": p["fred_dff"],
        },
    )  # fmt: skip


def _commodities(
    p: pd.DataFrame, cfg: FeaturesConfig, group: str, names: tuple[str, ...]
) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for name in names:
        s = safe_log(p[f"yahoo_market_{name}"])
        cols[f"{name}_ret_1"], cols[f"{name}_ret_short"] = s.diff(), s.diff(cfg.windows.short)
    return _frame(group, cols)


@feature_group(
    "commodities", requires=("yahoo_market_brent", "yahoo_market_gold", "yahoo_market_copper")
)
def commodities(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Surowce: ropa, złoto, miedź (zwroty 1 dzień i okno krótkie)."""
    return _commodities(p, cfg, "comm", ("brent", "gold", "copper"))


@feature_group("commodities_ext", requires=("yahoo_market_soybean", "yahoo_market_coffee"))
def commodities_ext(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Dodatkowe surowce rolne (soja, kawa), tylko do wyszukiwania modelu."""
    return _commodities(p, cfg, "commx", ("soybean", "coffee"))


@feature_group(
    "global_risk",
    requires=("yahoo_market_spx", "yahoo_market_move", "yahoo_market_eem", "yahoo_market_emb"),
)
def global_risk(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Globalny cykl finansowy: S&P 500, MOVE, akcje (EEM) i obligacje (EMB) EM."""
    n = cfg.windows.short
    spx, eem, emb = (safe_log(p[f"yahoo_market_{name}"]) for name in ("spx", "eem", "emb"))
    move = p["yahoo_market_move"]
    return _frame(
        "grisk",
        {
            "spx_ret_1": spx.diff(), "spx_ret_short": spx.diff(n),
            "move": move, "move_chg_short": move.diff(n),
            "eem_ret_short": eem.diff(n), "emb_ret_short": emb.diff(n),
            "eem_vs_spx_short": (eem - spx).diff(n),
        },
    )  # fmt: skip


@feature_group("carry", requires=("bis_us",))
def carry(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Carry: stopa lokalna (BIS; ARS: depozyty 30 dni) minus stopa USA, poziom i zmiana."""
    currency = str(p["currency"].iloc[0]) if len(p) else ""
    area = POLICY_AREA.get(currency)
    column = LOCAL_RATE.get(currency) or (f"bis_{area.lower()}" if area else "")
    local = _col(p, column)
    diff = local - p["bis_us"]
    return _frame("carry", {"diff": diff, "diff_chg_medium": diff.diff(cfg.windows.medium)})


@feature_group("parallel", requires=("bluelytics_blue", "bluelytics_oficial"))
def parallel(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Luka kursu równoległego względem oficjalnego (tylko ARS; dla reszty NaN)."""
    currency = str(p["currency"].iloc[0]) if len(p) else ""
    if currency in PARALLEL_RATES:
        blue, official = (p[c] for c in PARALLEL_RATES[currency])
        gap = safe_log(blue / official)
    else:
        gap = pd.Series(NAN, index=p.index)
    return _frame(
        "parallel",
        {"gap": gap, "gap_chg_1": gap.diff(), "gap_chg_short": gap.diff(cfg.windows.short)},
    )


@feature_group("premium", requires=("cr_lc_close", "cr_usd_close", "fx"))
def premium(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Premia stablecoina: ln(cena lokalna / (kurs celu * cena USD)), odchylenie i zmiany."""
    # lvl = kurs, który prognozujemy: dla ARS równoległy (blue), dla reszty Yahoo. Względem kursu
    # oficjalnego premia ARS powtarzałaby lukę z grupy `parallel`, którą zna już model A.
    w = cfg.windows
    prem = safe_log(p["cr_lc_close"] / (p["lvl"] * p["cr_usd_close"]))
    return _frame(
        "prem",
        {
            "level": prem, "dev": prem - prem.rolling(w.medium).mean(), "chg_1": prem.diff(),
            "chg_short": prem.diff(w.short), "vol_medium": prem.diff().rolling(w.medium).std(),
            "impl_ret_1": safe_log(p["cr_lc_close"]).diff(),  # implikowany zwrot kursu
        },
    )  # fmt: skip


@feature_group(
    "supply", requires=("defillama_usdt", "defillama_usdc", "defillama_dai", "defillama_total")
)
def supply(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Wzrost podaży stablecoinów (USDT, USDC, DAI, łącznie) w oknie krótkim i średnim."""
    cols: dict[str, pd.Series] = {}
    for name in ("usdt", "usdc", "dai", "total"):
        s = safe_log(p[f"defillama_{name}"])
        cols[f"{name}_g_short"], cols[f"{name}_g_medium"] = (
            s.diff(cfg.windows.short),
            s.diff(cfg.windows.medium),
        )
    return _frame("supply", cols)


@feature_group("premium_cons", requires=("cr_cons_close", "cr_usd_close", "fx"))
def premium_cons(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Premia konsensusowa (mediana cen z giełd) i rozproszenie cen między giełdami."""
    w = cfg.windows
    prem = safe_log(p["cr_cons_close"] / (p["lvl"] * p["cr_usd_close"]))
    disp = _col(p, "cr_cons_disp")
    return _frame(
        "pcons",
        {
            "level": prem, "dev": prem - prem.rolling(w.medium).mean(),
            "chg_short": prem.diff(w.short),
            "disp": disp, "disp_chg_short": disp.diff(w.short),
        },
    )  # fmt: skip


@feature_group(
    "supply_chain",
    requires=("defillama_usdt", "defillama_usdt_tron", "defillama_usdt_ethereum"),
)
def supply_chain(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Podaż USDT według łańcucha (Tron, Ethereum): wzrost oraz udział Trona w podaży USDT."""
    cols: dict[str, pd.Series] = {}
    for name in ("tron", "ethereum"):
        s = safe_log(p[f"defillama_usdt_{name}"])
        cols[f"{name}_g_short"], cols[f"{name}_g_medium"] = (
            s.diff(cfg.windows.short),
            s.diff(cfg.windows.medium),
        )
    share = p["defillama_usdt_tron"] / p["defillama_usdt"].where(p["defillama_usdt"] > 0)
    cols["tron_share"], cols["tron_share_chg_medium"] = share, share.diff(cfg.windows.medium)
    return _frame("supchain", cols)


@feature_group("peg", requires=("cr_usd_close", "usdc_usdt_close"))
def peg(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Odchylenie od parytetu: USDT/USD i USDC/USDT (poziom oraz średni moduł w oknie krótkim)."""
    usdt = safe_log(p["cr_usd_close"])
    return _frame(
        "peg",
        {
            "usdt_dev": usdt, "usdt_dev_abs_short": usdt.abs().rolling(cfg.windows.short).mean(),
            "usdc_usdt_dev": safe_log(p["usdc_usdt_close"]),
        },
    )  # fmt: skip


@feature_group("crypto_range", requires=("cr_lc_high", "cr_lc_low", "fx_prev_high", "fx_prev_low"))
def crypto_range(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Zmienność Parkinsona ceny USDT oraz jej stosunek do zmienności kursu."""
    w = cfg.windows
    crypto = _parkinson_var(p["cr_lc_high"], p["cr_lc_low"])
    short = _root_mean(crypto, w.short)
    rate = _root_mean(_parkinson_var(p["fx_prev_high"], p["fx_prev_low"]), w.short)
    return _frame(
        "range",
        {
            "cr_short": short, "cr_medium": _root_mean(crypto, w.medium),
            "ratio_short": short / rate.where(rate > 0),
        },
    )  # fmt: skip


@feature_group("sentiment", requires=("fear_greed_index",))
def sentiment(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Sentyment rynku krypto: Fear & Greed (poziom i zmiana w oknie krótkim)."""
    fg = p["fear_greed_index"]
    return _frame("sent", {"fg": fg, "fg_chg_short": fg.diff(cfg.windows.short)})


@feature_group("weekend", requires=("cr_lc_close",))
def weekend(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Ruch ceny USDT w czasie, gdy rynek walutowy był zamknięty (odstęp między dniami >= 3)."""
    move = safe_log(p["cr_lc_close"]).diff().where(_after_closed(p), 0.0)
    return _frame("weekend", {"move": move})


@feature_group("cross_venue")
def cross_venue(p: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Spread między giełdą główną a dodatkową (NaN, gdy waluta nie ma drugiej giełdy)."""
    spread = safe_log(p["cr_lc_close"] / _col(p, "cr2_close"))
    return _frame(
        "xv", {"spread": spread, "spread_abs_short": spread.abs().rolling(cfg.windows.short).mean()}
    )
