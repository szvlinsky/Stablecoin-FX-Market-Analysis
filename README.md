# Stablecoin FX Market Analysis

[![CI](https://github.com/szvlinsky/Stablecoin-FX-Market-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/szvlinsky/Stablecoin-FX-Market-Analysis/actions/workflows/ci.yml)

Kiedy cena stablecoina (USDT) niesie informację o kursie waluty rynku wschodzącego, której nie ma jeszcze w samym
kursie? Repozytorium zawiera odtwarzalny potok danych i jedną ścieżkę oceny prognoz, na których opiera się praca
magisterska. Tekst pracy, notatniki i dane są poza repozytorium.

## Potok

```mermaid
flowchart LR
    src["13 modułów źródeł<br/>(API i pliki)"] -->|ingest| raw[("raw<br/>data/raw")]
    raw -->|select, standardize| silver[("silver<br/>data/processed")]
    silver -->|panel| silver
    silver -->|features, hypotheses| gold[("gold<br/>data/features")]
    gold --> modeling["modeling<br/>jedna ścieżka oceny"]
```

| Warstwa | Etapy DVC | Co zawiera | Czego nie robi |
|---|---|---|---|
| **raw** | `ingest` | Odpowiedzi źródeł. Tylko dopisywane: korekta w źródle to nowa wersja rekordu z czasem pobrania. | Nie nadpisuje i nie usuwa. |
| **silver** | `select`, `standardize`, `panel` | Czas UTC, najnowsza wersja rekordu, flagi jakości, wybór giełd, panel dzienny *as-of* i osobne tabele do testów hipotez. | Nie poprawia wartości, tylko je oznacza. |
| **gold** | `features`, `hypotheses` | Cechy i cele panelu dziennego oraz jedna tabela na każdy test. | Nie skaluje i nie dzieli danych na próby. |

## Uruchomienie

```bash
uv sync --locked                    # środowisko dokładnie z uv.lock
cp .env.example .env                # klucze FRED i Luno; bez klucza to jedno źródło zgłosi błąd
uv run fxstable ingest              # raw
uv run dvc commit -f ingest         # zapisz stan raw w dvc.lock
uv run dvc repro                    # silver i gold
uv run fxstable audit data          # kontrole na prawdziwych danych
```

Etap `ingest` jest w `dvc.yaml` zamrożony: `dvc repro` niczego nie pobiera, więc wynik zależy tylko od zapisanego
stanu `data/raw`. Pobranie wybranych źródeł to `uv run fxstable ingest bis fred`, a pełnej historii `--full`.
Nieudane pobranie kończy komendę kodem 1 i ma status `error` w manifeście `data/raw/_runs`.

## Zasady, których pilnuje kod

| Zasada | Gdzie | Co ją sprawdza |
|---|---|---|
| Każda wartość ma chwilę, od której jest znana (`available_at_utc`), ustaloną z kalendarza publikacji źródła. | [ingestion/sources](src/fxstable/ingestion/sources) | Kontrakt silver: wartość nie może być dostępna, zanim powstała ([validate.py](src/fxstable/preprocessing/validate.py)). |
| Panel zawiera tylko to, co było znane o 00:00 UTC dnia decyzji. | [panel.py](src/fxstable/preprocessing/panel.py) | `audit data`: obcięcie danych w dniu T nie zmienia żadnej wartości z dni do T. |
| Cena USDT i kurs pochodzą z tej samej chwili. Dobę UTC giełd o innej dobie składamy ze świec godzinowych. | [candles.py](src/fxstable/preprocessing/candles.py) | `audit data` i `audit fx-timing`. |
| Model B to model A i wyłącznie cechy stablecoinów. | [groups.py](src/fxstable/features/groups.py), [hypotheses.py](src/fxstable/features/hypotheses.py) | Testy w [tests/features](tests/features). |
| Wybór giełd i walut nie zna okresu testowego (statystyki kończą się na `split.initial_train_end`). | [selection.py](src/fxstable/preprocessing/selection.py), [scope.py](src/fxstable/modeling/scope.py) | Testy i kryteria walut w `audit data`. |
| Model w chwili t uczy się tylko na wynikach znanych do t. Strojenie używa tej samej ścieżki co ocena. | [evaluation.py](src/fxstable/modeling/evaluation.py), [tuning.py](src/fxstable/modeling/tuning.py) | Testy w [tests/modeling](tests/modeling). |
| Silver i gold kończą się na `sample.end`. Późniejsze dane czekają na jeden test końcowy. | [pipeline.py](src/fxstable/preprocessing/pipeline.py) | `audit data`. |

Wszystkie ustawienia są w [params.yaml](params.yaml). Sprawdza je `fxstable.config.Settings` (nieznany klucz to błąd),
a DVC śledzi, od których zależy dany etap.

## Tabele gold i hipotezy

| Hipoteza | Tabela | Jeden wiersz to | Pytanie |
|---|---|---|---|
| H1: rynek otwarty | `dataset` | waluta i dzień | Czy cechy stablecoinów poprawiają prognozę kursu na 1, 5 i 21 dni? |
| H1: rynek otwarty | `hypotheses/clock` | waluta, źródło kursu i dzień | Ile „przewidywalności” powstaje z łączenia danych po dacie zamiast po godzinie? |
| H2: zamknięty rachunek kapitałowy | `hypotheses/monthly` | horyzont, waluta i miesiąc | Czy wysoka premia poprzedza osłabienie kursu oficjalnego (59 walut, dane MFW)? |
| H3: rynek zamknięty w nocy | `hypotheses/overnight` | kurs i dzień sesji | Czy zmiana USDT/ARS między sesjami zapowiada kurs MEP, CCL i blue na następnej sesji? |
| H4: kurs ustalany urzędowo | `hypotheses/official` | dzień | Czy poranna cena P2P zapowiada kurs banku centralnego Boliwii na następny dzień? |

Klucze, kolumny znające przyszłość oraz cechy modeli A i B każdej tabeli `hypotheses/` opisuje słownik `TABLES`
w [hypotheses.py](src/fxstable/features/hypotheses.py). Cechy panelu dziennego opisuje `data/features/dictionary.csv`.

## Eksperyment w kilku liniach

Każda tabela ma kolumny `origin` (kiedy cechy są znane) i `resolved` (kiedy znany jest wynik), więc jedna funkcja
liczy prognozy rekurencyjne dla wszystkich:

```python
import pandas as pd

from fxstable.config import DEFAULT_FEATURES_DIR
from fxstable.features.hypotheses import TABLES
from fxstable.modeling.evaluation import recursive_forecast, score
from fxstable.modeling.models import linear

table = pd.read_parquet(DEFAULT_FEATURES_DIR / "hypotheses/monthly.parquet").query("horizon == 6")
start = table.loc[table["month"] >= "2021-01-01", "origin"].min()
table = table.assign(random_walk=0.0)
for model in ("A", "B"):
    columns = TABLES["monthly"].columns(model)
    table[model] = recursive_forecast(table, "target", columns, linear, start=start)
    print(model, score(table, "target", "random_walk", model, horizon=6))
```

`score` zwraca R² poza próbą względem błądzenia losowego, przedział ufności i test Diebolda-Mariano.
`tuned_forecast` dodaje strojenie zagnieżdżone Optuną: parametry na każdy blok testowy wybiera na danych sprzed niego.
W panelu dziennym te same kolumny daje `load_featureset(...).task_frame(horizon)`.

| Chcę dodać | Co zrobić |
|---|---|
| źródło danych | moduł w `ingestion/sources/`, zbiór w `ingestion/datasets.py`, plan w `ingestion/plans.py`, wpis w `params.yaml` |
| cechę dzienną | funkcja z `@feature_group` w `features/groups.py` i nazwa grupy w `features.groups` |
| model | funkcja z interfejsem scikit-learn w `modeling/models.py` |

## Źródła i chwila dostępności

| Źródło | Dane | Od kiedy wartość jest znana |
|---|---|---|
| Giełdy krypto (CCXT: Binance, Bitso, BtcTurk, WhiteBIT i inne) | USDT i USDC do walut lokalnych, świece dzienne i godzinowe | koniec świecy |
| Yahoo Finance | kursy walut, indeksy, surowce | kurs dzienny to migawka z 00:00 UTC (potwierdza ją `audit fx-timing`), pozostałe od następnej doby |
| EBC, NBP, Banco Central do Brasil, Superintendencia Financiera (TRM) | kursy oficjalne z oknem kwotowania | godzina publikacji |
| FRED | rentowności, VIX, indeksy dolara, ropa | kalendarz wydań (np. H.10 w poniedziałek za poprzedni tydzień) |
| BIS | stopy banków centralnych | od następnej doby |
| MFW ([WP/24/133](https://www.imf.org/en/publications/wp/issues/2024/06/28/crypto-as-a-marketplace-for-capital-flight-550966)), [indeks Chinna-Ito](https://web.pdx.edu/~ito/Chinn-Ito_website.htm) | miesięczna premia krypto, otwartość rachunku kapitałowego | dwa miesiące po początku miesiąca, lipiec drugiego roku po roku indeksu |
| Bluelytics, ArgentinaDatos | kurs blue, MEP i CCL, stopa depozytów w Argentynie | od następnej doby, stopa po 4 dniach |
| [Archiwum M. Forondy](https://github.com/mauforonda/dolares) (CC BY 4.0), Yadio, Binance P2P, CriptoYa | ceny P2P w Boliwii i Argentynie | chwila notowania |
| DefiLlama, Alternative.me | podaż stablecoinów, indeks Fear & Greed | od następnej doby |

## Podział czasu

Podział jest w `params.yaml` (`split`): trening początkowy do 2024-12-31, test od 2025-01-01, okres poza próbą od
2026-07-01. Dane po `sample.end` (2026-11-30) są pobrane, ale nie wchodzą do żadnej tabeli. Służą jednemu testowi
końcowemu, po zablokowaniu protokołu (tag git, `params.yaml` i `dvc.lock`).

Zakres potwierdzający (`features.scopes.pooled`: TRY, BRL, MXN, PLN) musi spełniać kryteria `currency_rules` liczone
wyłącznie na okresie treningowym, a waluty muszą mieć potwierdzoną porę notowań (`preprocess.audited_currencies`).
Pozostałe waluty służą sprawdzeniu odporności wyników.

## Kontrola jakości

- **CI** (GitHub Actions): zgodność `uv.lock`, `ruff`, `mypy --strict` i testy bez sieci i danych.
- **Kontrakty silver** ([schemas.py](src/fxstable/preprocessing/schemas.py)): kolumny, typy, unikalne klucze, UTC i kolejność chwil.
- **`fxstable audit data`**: kontrole na prawdziwych danych, m.in. cele przeliczone od zera, zgodność gold z silver,
  odporność na obcięcie danych i kursy Yahoo porównane z fixingami banków centralnych. Błąd kończy komendę kodem 1.
- **`fxstable audit fx-timing`**: o której godzinie powstaje dzienny kurs Yahoo, jakie okno obejmują `high` i `low`
  oraz czy kursy oficjalne pasują do rynku w przyjętych godzinach kwotowania.
- **Metryki etapów** ([reports/preprocessing](reports/preprocessing), [reports/features](reports/features)) są w git, więc
  `dvc metrics diff` i przegląd zmian pokazują wpływ zmiany kodu lub danych.

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"
```

## Znane ograniczenia danych

- Kursy Yahoo dla COP i IDR w ok. 4% dni różnią się od fixingów o ponad 1% (COP głównie w poniedziałki), dlatego obie
  waluty są poza zakresem potwierdzającym.
- Giełdy nie udostępniają historii ogłoszeń P2P. Każde `ingest p2p` zapisuje stan z chwili pobrania, a dłuższe szeregi
  są tylko dla Boliwii (od sierpnia 2024 r.) i Argentyny (ostatni rok, dane Yadio).
- Boliwia zmieniła definicję kursu oficjalnego 24 września 2026 r.: średnią ważoną transakcji zastąpiła mediana ważona.
- BIS zakończył serię stopy Argentyny w lipcu 2025 r., więc carry dla ARS używa stopy depozytów 30-dniowych.
- Godziny kwotowania kursów oficjalnych pochodzą z przepisów i są potwierdzone na danych, poza IDR: o 14:10 czasu
  Frankfurtu rynek w Dżakarcie jest już zamknięty, więc kurs EBC powstaje ze starszych cen.
- Nie ma publicznego magazynu DVC. `dvc.lock` zapisuje skrót danych użytych w pracy, ale nowe pobranie odda stan źródeł
  z dnia pobrania.

## Układ kodu

```
src/fxstable/
  config.py         Settings: walidacja params.yaml
  ingestion/        raw: źródła, ponawianie, wersje rekordów, manifest uruchomienia
  preprocessing/    silver: standaryzacja, wybór giełd, panel as-of, kontrakty
  features/         gold: rejestr cech, cele, tabele hipotez
  modeling/         dostęp do gold, modele, strojenie, ocena prognoz
  audit/            kontrole na prawdziwych danych
  viz/              wspólny motyw wykresów i tabel dla notatników
tests/              testy w układzie zgodnym z src
```
