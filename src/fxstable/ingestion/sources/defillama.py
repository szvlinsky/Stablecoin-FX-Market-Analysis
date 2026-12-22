"""Kapitalizacja stablecoinów z DeFiLlama: seria 'total' oraz wskazane symbole."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import DEFILLAMA_STABLECOINS
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    JsonGetter,
    PlanResult,
    day_start,
    keep_available,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

TOTAL = "total"


def resolve_stablecoin_id(listing: Any, symbol: str) -> str:
    """Znajduje id stablecoina po symbolu; przy wielu trafieniach bierze największy."""
    try:
        assets = listing["peggedAssets"]
        matches = [a for a in assets if str(a["symbol"]).upper() == symbol.upper()]
    except (KeyError, TypeError) as exc:
        raise ValueError("DeFiLlama: nieoczekiwany format listy stablecoinów") from exc
    if not matches:
        raise ValueError(f"DeFiLlama: brak stablecoina o symbolu {symbol!r}")

    def size(asset: dict[str, Any]) -> float:
        circulating = asset.get("circulating") or {}
        value = circulating.get("peggedUSD")
        return float(value) if value is not None else 0.0

    return str(max(matches, key=size)["id"])


def parse_chart(series: str, payload: Any) -> list[dict[str, Any]]:
    """Mapuje odpowiedź /stablecoincharts/all (lista: date, totalCirculating[USD])."""
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"DeFiLlama {series}: oczekiwano niepustej listy")
    rows: list[dict[str, Any]] = []
    for item in payload:
        try:
            day = datetime.fromtimestamp(int(item["date"]), UTC).date()
            block = item.get("totalCirculatingUSD") or item["totalCirculating"]
            rows.append(
                {
                    "series": series,
                    "date": day,
                    "circulating_usd": float(block["peggedUSD"]),
                    "available_at_utc": day_start(day) + timedelta(days=1),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"DeFiLlama {series}: nieoczekiwany format rekordu {item!r}") from exc
    return rows


def plan(settings: Settings, *, now: datetime, fetch_json: JsonGetter) -> PlanResult:
    base = settings.defillama.base_url.rstrip("/")
    now_utc = now.astimezone(UTC)
    ids: dict[str, str] = {}  # pamięć podręczna symbol -> id (zadania tej grupy idą kolejno)

    def job(series: str, symbol: str | None, chain: str = "all") -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            params: dict[str, str] | None = None
            if symbol is not None:
                if symbol not in ids:
                    ids[symbol] = resolve_stablecoin_id(
                        fetch_json(f"{base}/stablecoins", {"includePrices": "false"}), symbol
                    )
                params = {"stablecoin": ids[symbol]}
            payload = fetch_json(f"{base}/stablecoincharts/{chain}", params)
            kept, dropped = keep_available(parse_chart(series, payload), now_utc)
            return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

        return Job(
            "defillama", "defillama", series, DEFILLAMA_STABLECOINS, {"series": series}, fetch
        )

    cfg = settings.defillama
    jobs = [job(TOTAL, None), *(job(s, s) for s in cfg.symbols)]
    for chain in cfg.chains:  # podaż na łańcuchu: seria USDT_TRON itd.
        jobs += [job(f"{s}_{chain.upper()}", s, chain) for s in cfg.chain_symbols]
    return PlanResult(jobs, {})
