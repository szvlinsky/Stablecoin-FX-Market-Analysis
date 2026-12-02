"""Przegląd rynków stablecoin/fiat na wielu giełdach: kto, od kiedy i jak płynnie notuje."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from fxstable.config import Settings
from fxstable.ingestion.ccxt_source import (
    Coverage,
    MarketInfo,
    OhlcvExchange,
    fetch_daily_history,
    make_page_fetcher,
    select_fiat_markets,
    summarize_coverage,
    to_ms,
    unrecognized_quotes,
)
from fxstable.ingestion.retry import with_retry

CATALOG_FIELDS = [
    "venue", "symbol", "base", "quote", "active", "first", "last", "n_obs",
    "missing_share", "longest_gap_days", "stale_days", "median_volume_90d", "error",
]  # fmt: skip
CURRENCY_FIELDS = [
    "currency", "n_venues", "venues", "earliest_first", "max_n_obs",
    "max_median_volume_90d", "active_anywhere",
]  # fmt: skip


@dataclass(frozen=True)
class CatalogEntry:
    venue: str
    market: MarketInfo
    coverage: Coverage | None  # None, gdy pobranie świec tej pary się nie udało
    error: str | None = None


@dataclass(frozen=True)
class VenueDiscovery:
    entries: list[CatalogEntry]
    unrecognized_quotes: list[str]


@dataclass(frozen=True)
class DiscoveryResult:
    venues: dict[str, VenueDiscovery]
    errors: dict[str, str]  # giełdy, których nie udało się przejrzeć

    @property
    def entries(self) -> list[CatalogEntry]:
        return [entry for venue in self.venues.values() for entry in venue.entries]


def entry_to_row(entry: CatalogEntry) -> dict[str, object]:
    cov = entry.coverage
    return {
        "venue": entry.venue,
        "symbol": entry.market.symbol,
        "base": entry.market.base,
        "quote": entry.market.quote,
        "active": entry.market.active,
        "first": cov.first.isoformat() if cov and cov.first else "",
        "last": cov.last.isoformat() if cov and cov.last else "",
        "n_obs": cov.n_obs if cov else "",
        "missing_share": round(cov.missing_share, 3) if cov else "",
        "longest_gap_days": cov.longest_gap_days if cov else "",
        "stale_days": cov.stale_days if cov and cov.stale_days is not None else "",
        "median_volume_90d": (
            round(cov.median_volume_90d) if cov and cov.median_volume_90d is not None else ""
        ),
        "error": entry.error or "",
    }


def discover_venue(
    venue: str,
    exchange: OhlcvExchange,
    *,
    settings: Settings,
    end_date: date,
    page_limit: int | None,
    retry_on: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
    on_entry: Callable[[CatalogEntry], None] | None = None,
) -> VenueDiscovery:
    """Przegląda rynki jednej giełdy. Błąd pojedynczej pary nie przerywa przeglądu."""
    with_retry(exchange.load_markets, retry_on=retry_on, sleep=sleep)
    if not exchange.has.get("fetchOHLCV"):
        raise ValueError("giełda nie udostępnia świec OHLCV (fetchOHLCV)")

    disc = settings.discovery
    markets = select_fiat_markets(exchange.markets, disc.stable_bases, disc.fiat_quotes)
    start_ms = to_ms(settings.period.warmup_start_date)
    end_ms = to_ms(end_date + timedelta(days=1))

    entries: list[CatalogEntry] = []
    for market in markets:
        fetch_page = make_page_fetcher(
            exchange, market.symbol, page_limit=page_limit, retry_on=retry_on, sleep=sleep
        )
        try:
            candles = fetch_daily_history(fetch_page, start_ms, end_ms)
            entry = CatalogEntry(venue, market, summarize_coverage(candles, end_date))
        except Exception as exc:
            entry = CatalogEntry(venue, market, None, error=f"{type(exc).__name__}: {exc}")
        entries.append(entry)
        if on_entry is not None:
            on_entry(entry)

    unknown = unrecognized_quotes(exchange.markets, disc.stable_bases, disc.fiat_quotes)
    return VenueDiscovery(entries, unknown)


def discover_all(
    settings: Settings,
    *,
    end_date: date,
    exchange_factory: Callable[[str], OhlcvExchange],
    venues: Sequence[str] | None = None,
    retry_on: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
    on_entry: Callable[[CatalogEntry], None] | None = None,
) -> DiscoveryResult:
    """Przegląda wiele giełd. Awaria jednej giełdy jest zapisywana i nie zatrzymuje reszty.

    Bez argumentu venues bierze giełdy włączone w konfiguracji; jawna lista nadpisuje flagę.
    """
    names = list(venues) if venues else list(settings.enabled_venues())
    unknown = sorted(set(names) - set(settings.venues))
    if unknown:
        raise ValueError(f"Giełdy spoza params.yaml: {unknown}")

    results: dict[str, VenueDiscovery] = {}
    errors: dict[str, str] = {}
    for name in names:
        try:
            results[name] = discover_venue(
                name,
                exchange_factory(name),
                settings=settings,
                end_date=end_date,
                page_limit=settings.venues[name].page_limit,
                retry_on=retry_on,
                sleep=sleep,
                on_entry=on_entry,
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return DiscoveryResult(results, errors)


def summarize_by_currency(entries: Sequence[CatalogEntry]) -> list[dict[str, object]]:
    """Jeden wiersz na walutę: na ilu giełdach notowana, od kiedy i z jaką płynnością."""
    groups: dict[str, list[tuple[CatalogEntry, Coverage]]] = {}
    for entry in entries:
        cov = entry.coverage
        if cov is not None and cov.n_obs > 0:
            groups.setdefault(entry.market.quote, []).append((entry, cov))

    ranked: list[tuple[float, dict[str, object]]] = []
    for currency, items in groups.items():
        firsts = [c.first for _, c in items if c.first is not None]
        volumes = [c.median_volume_90d for _, c in items if c.median_volume_90d is not None]
        venue_names = sorted({e.venue for e, _ in items})
        top_volume = max(volumes, default=0.0)
        row: dict[str, object] = {
            "currency": currency,
            "n_venues": len(venue_names),
            "venues": ",".join(venue_names),
            "earliest_first": min(firsts).isoformat(),
            "max_n_obs": max(c.n_obs for _, c in items),
            "max_median_volume_90d": round(top_volume),
            "active_anywhere": any(e.market.active for e, _ in items),
        }
        ranked.append((top_volume, row))
    return [row for _, row in sorted(ranked, key=lambda pair: -pair[0])]


def _write_csv(path: Path, fields: list[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_catalog(
    result: DiscoveryResult,
    settings: Settings,
    path: Path,
    *,
    generated_at: datetime,
    end_date: date,
    ccxt_version: str,
) -> None:
    """Zapisuje katalog (CSV), podsumowanie po walutach (CSV) i manifest (JSON).

    Manifest wiąże wynik z konfiguracją (odcisk) i momentem przeglądu, bo katalog
    to migawka stanu giełd i za miesiąc może wyglądać inaczej.
    """
    entries = result.entries
    _write_csv(path, CATALOG_FIELDS, [entry_to_row(e) for e in entries])
    _write_csv(
        path.with_name(f"{path.stem}_by_currency.csv"),
        CURRENCY_FIELDS,
        summarize_by_currency(entries),
    )
    manifest: dict[str, Any] = {
        "generated_at": generated_at.astimezone(UTC).isoformat(),
        "config_fingerprint": settings.fingerprint(),
        "period": settings.period.model_dump(mode="json"),
        "end_date_effective": end_date.isoformat(),
        "ccxt_version": ccxt_version,
        "n_entries": len(entries),
        "venues_ok": sorted(result.venues),
        "venues_failed": result.errors,
        "unrecognized_quotes": {v: d.unrecognized_quotes for v, d in result.venues.items()},
    }
    path.with_name(f"{path.stem}.manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
