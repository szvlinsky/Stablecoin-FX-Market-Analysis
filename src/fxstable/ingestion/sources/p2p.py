"""Rynek P2P: dzienna seria Yadio oraz zrzuty ogłoszeń Binance i cen platform z CriptoYa.

Binance i CriptoYa nie udostępniają historii, więc każde uruchomienie dopisuje jeden zrzut z chwili
pobrania. Nazw ani identyfikatorów ogłoszeniodawców celowo nie zapisujemy.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import P2P_ADS, P2P_PRICES, P2P_VENUES
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    JsonGetter,
    JsonPoster,
    PlanResult,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

PAGE_ROWS, MAX_PAGES = 20, 5
SIDES = {"BUY": "buy", "SELL": "sell"}  # buy: użytkownik kupuje USDT (cena ask)


def parse_yadio(payload: Any, fiat: str) -> list[dict[str, Any]]:
    """Średni kurs P2P z doby według Yadio (serwis oddaje tylko ostatnie 365 dni)."""
    try:
        rows = []
        for item in payload:
            day = datetime.strptime(item["date"], "%m/%d/%Y").replace(tzinfo=UTC)
            rows.append(
                {
                    "platform": "yadio",
                    "fiat": fiat,
                    "side": "mid",
                    "time_utc": day,
                    "low": None,
                    "high": None,
                    "median": float(item["rate"]),
                    "vwap": None,
                    "available_at_utc": day + timedelta(days=1),
                }
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Yadio {fiat}: nieoczekiwany format odpowiedzi ({exc})") from exc
    return rows


def binance_ads(url: str, fiat: str, now: datetime, post_json: JsonPoster) -> list[dict[str, Any]]:
    """Bieżące ogłoszenia USDT/fiat (oferty, nie transakcje), do 100 na stronę rynku."""
    rows: list[dict[str, Any]] = []
    for trade_type, side in SIDES.items():
        rank = 0
        for page in range(1, MAX_PAGES + 1):
            body = {
                "fiat": fiat,
                "asset": "USDT",
                "tradeType": trade_type,
                "page": page,
                "rows": PAGE_ROWS,
                "payTypes": [],
                "publisherType": None,
            }
            ads = post_json(url, body).get("data") or []
            for item in ads:
                rank += 1
                advert, who = item["adv"], item["advertiser"]
                rows.append(
                    {
                        "fiat": fiat,
                        "side": side,
                        "time_utc": now,
                        "rank": float(rank),
                        "price": float(advert["price"]),
                        "quantity": float(advert["tradableQuantity"]),
                        "min_fiat": float(advert["minSingleTransAmount"]),
                        "max_fiat": float(advert["maxSingleTransAmount"]),
                        "month_orders": float(who.get("monthOrderCount") or 0),
                        "merchant": who.get("userType") == "merchant",
                        "available_at_utc": now,
                    }
                )
            if len(ads) < PAGE_ROWS:
                break
    return rows


def parse_criptoya(payload: Any, fiat: str, now: datetime) -> list[dict[str, Any]]:
    """Ceny kupna i sprzedaży USDT na giełdach, w aplikacjach i na platformach P2P."""
    try:
        return [
            {
                "fiat": fiat,
                "venue": venue,
                "p2p": venue.endswith("p2p"),
                "ask": float(quote["ask"]),
                "bid": float(quote["bid"]),
                "quoted_utc": datetime.fromtimestamp(quote["time"], UTC),
                "time_utc": now,
                "available_at_utc": now,
            }
            for venue, quote in payload.items()
        ]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"CriptoYa {fiat}: nieoczekiwany format odpowiedzi ({exc})") from exc


def plan(
    settings: Settings, *, now: datetime, fetch_json: JsonGetter, post_json: JsonPoster
) -> PlanResult:
    cfg = settings.p2p
    now_utc = now.astimezone(UTC).replace(microsecond=0)

    def jobs(fiat: str) -> list[Job]:
        def yadio(since: datetime | None) -> FetchOutput:
            rows = parse_yadio(fetch_json(f"{cfg.yadio_url.rstrip('/')}/{fiat}", None), fiat)
            return known_output(rows, now_utc)

        def ads(since: datetime | None) -> FetchOutput:
            return FetchOutput(binance_ads(cfg.binance_url, fiat, now_utc, post_json))

        def venues(since: datetime | None) -> FetchOutput:
            payload = fetch_json(f"{cfg.criptoya_url.rstrip('/')}/USDT/{fiat}/1", None)
            return FetchOutput(parse_criptoya(payload, fiat, now_utc))

        partition = {"platform": "yadio", "fiat": fiat, "side": "mid"}
        return [
            Job("p2p", "yadio", f"Yadio {fiat}", P2P_PRICES, partition, yadio),
            Job("p2p", "binance_p2p", f"ogłoszenia {fiat}", P2P_ADS, {"fiat": fiat}, ads),
            Job("p2p", "criptoya", f"platformy {fiat}", P2P_VENUES, {"fiat": fiat}, venues),
        ]

    return PlanResult([job for fiat in cfg.fiats for job in jobs(fiat)], {})
