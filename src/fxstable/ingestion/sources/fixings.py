"""Kursy oficjalne o znanej godzinie kwotowania: EBC, PTAX (Brazylia), NBP i TRM (Kolumbia).

Służą do sprawdzenia, czy premia stablecoina prognozuje kurs, czy tylko miesza godziny. Godziny są
faktem o źródle, dlatego stoją w kodzie, a nie w params.yaml:

* EBC: uzgodnienie kursów o 14:10 czasu Frankfurtu, publikacja ok. 16:00;
* PTAX: średnia z czterech odpytań dealerów, zaczynanych między 10:00-10:10 a 13:00-13:10 czasu
  Brasílii (Resolução BCB 45/2020). API podaje faktyczną chwilę publikacji: zwykle kilka minut po
  ostatnim odpytaniu, a 24 i 31 grudnia (skrócony handel) już ok. 10:00-11:00;
* NBP, tabela A: publikacja 11:45-12:15, kwotowania o 11:00;
* TRM: średnia ważona transakcji z 7:30-13:00 czasu Bogoty; obowiązuje od następnego dnia, więc
  dzień kwotowania to `vigenciadesde` minus jeden dzień.

`fxstable audit fx-timing` potwierdza te godziny na danych: kurs oficjalny zgadza się z godzinowym
kursem Yahoo najlepiej właśnie w przyjętym oknie (wyjątek: IDR, bo rynek w Dżakarcie jest już wtedy
zamknięty).
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Callable, Collection
from contextlib import suppress
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from fxstable.ingestion.datasets import OFFICIAL_FIXINGS
from fxstable.ingestion.http import NotFoundError
from fxstable.ingestion.sources.base import (
    BytesGetter,
    FetchOutput,
    Job,
    JsonGetter,
    PlanResult,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

FRANKFURT, BRASILIA = ZoneInfo("Europe/Berlin"), ZoneInfo("America/Sao_Paulo")
WARSAW, BOGOTA = ZoneInfo("Europe/Warsaw"), ZoneInfo("America/Bogota")
NBP_MAX_DAYS = 93  # limit jednego zapytania API NBP

Row = dict[str, Any]


def _moment(day: date, hour: int, minute: int, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time(hour, minute), zone).astimezone(UTC)


def _row(
    source: str,
    pair: tuple[str, str],
    day: date,
    value: float,
    window: tuple[datetime, datetime],
    available: datetime,
) -> Row:
    return {
        "source": source,
        "base_ccy": pair[0],
        "quote_ccy": pair[1],
        "date": day,
        "value": value,
        "quoted_from_utc": window[0],
        "quoted_to_utc": window[1],
        "available_at_utc": available,
    }


def parse_ecb(payload: bytes, currencies: Collection[str], start: date) -> list[Row]:
    """Pełna historia z pliku ZIP: jednostki waluty za 1 EUR (dolar potrzebny do kursu USD)."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        text = archive.read("eurofxref-hist.csv").decode("utf-8")
    rows: list[Row] = []
    for record in csv.DictReader(io.StringIO(text)):
        day = date.fromisoformat(record["Date"])
        if day < start:
            continue
        moment = _moment(day, 14, 10, FRANKFURT)
        published = _moment(day, 16, 0, FRANKFURT)
        for currency in currencies:
            raw = record.get(currency)
            if raw is None:
                raise ValueError(f"EBC: brak waluty {currency} w pliku")
            if raw.strip() not in ("", "N/A"):
                pair = ("EUR", currency)
                rows.append(_row("ecb", pair, day, float(raw), (moment, moment), published))
    if not rows:
        raise ValueError("EBC: plik nie zawiera kursów z podanego okresu")
    return rows


def parse_ptax(payload: Any) -> list[Row]:
    """Kurs dnia jako średnia kupna i sprzedaży; okno 10:00-13:10, najdalej do publikacji."""
    try:
        records = payload["value"]
        rows: list[Row] = []
        for record in records:
            stamp = datetime.fromisoformat(record["dataHoraCotacao"]).replace(tzinfo=BRASILIA)
            day, published = stamp.date(), stamp.astimezone(UTC)
            value = (float(record["cotacaoCompra"]) + float(record["cotacaoVenda"])) / 2
            end = min(_moment(day, 13, 10, BRASILIA), published)
            window = (_moment(day, 10, 0, BRASILIA), end)
            rows.append(_row("ptax", ("USD", "BRL"), day, value, window, published))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PTAX: nieoczekiwany format odpowiedzi ({exc})") from exc
    return rows


def parse_nbp(payload: Any) -> list[Row]:
    """Kurs średni z tabeli A."""
    try:
        rows = []
        for record in payload["rates"]:
            day = date.fromisoformat(record["effectiveDate"])
            quoted = _moment(day, 11, 0, WARSAW)
            published = _moment(day, 12, 15, WARSAW)
            pair = ("USD", "PLN")
            rows.append(_row("nbp", pair, day, float(record["mid"]), (quoted, quoted), published))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"NBP: nieoczekiwany format odpowiedzi ({exc})") from exc
    return rows


def parse_trm(payload: Any) -> list[Row]:
    """TRM: `date` to dzień transakcji, a kurs jest znany najpóźniej z początkiem obowiązywania."""
    try:
        rows = []
        for record in payload:
            valid_from = datetime.fromisoformat(record["vigenciadesde"]).date()
            day = valid_from - timedelta(days=1)
            window = (_moment(day, 7, 30, BOGOTA), _moment(day, 13, 0, BOGOTA))
            published = _moment(valid_from, 0, 0, BOGOTA)
            value = float(record["valor"])
            rows.append(_row("trm", ("USD", "COP"), day, value, window, published))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"TRM: nieoczekiwany format odpowiedzi ({exc})") from exc
    return rows


def plan(
    settings: Settings, *, now: datetime, fetch_json: JsonGetter, fetch_bytes: BytesGetter
) -> PlanResult:
    cfg = settings.fixings
    today = now.astimezone(UTC)

    def ecb(start: date) -> list[Row]:
        payload = fetch_bytes(cfg.ecb_url, None)
        return parse_ecb(payload, ["USD", *cfg.ecb_currencies], start)

    def ptax(start: date) -> list[Row]:
        params = {
            "@dataInicial": f"'{start:%m-%d-%Y}'",
            "@dataFinalCotacao": f"'{today:%m-%d-%Y}'",
            "$format": "json",
        }
        return parse_ptax(fetch_json(cfg.ptax_url, params))

    def nbp(start: date) -> list[Row]:
        rows: list[Row] = []
        while start <= today.date():
            end = min(start + timedelta(days=NBP_MAX_DAYS - 1), today.date())
            url = f"{cfg.nbp_url.rstrip('/')}/{start.isoformat()}/{end.isoformat()}/"
            with suppress(NotFoundError):  # zakres bez notowań, np. sam weekend na końcu
                rows += parse_nbp(fetch_json(url, {"format": "json"}))
            start = end + timedelta(days=1)
        return rows

    def trm(start: date) -> list[Row]:
        params = {
            "$where": f"vigenciadesde >= '{start.isoformat()}'",
            "$order": "vigenciadesde",
            "$limit": "10000",
        }
        return parse_trm(fetch_json(cfg.trm_url, params))

    def job(source: str, load: Callable[[date], list[Row]]) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            rows = load(since.date() if since else settings.ingest.history_start)
            return known_output(rows, today)

        return Job("fixings", source, source, OFFICIAL_FIXINGS, {"source": source}, fetch)

    loaders = {"ecb": ecb, "ptax": ptax, "nbp": nbp, "trm": trm}
    return PlanResult([job(name, load) for name, load in loaders.items()], {})
