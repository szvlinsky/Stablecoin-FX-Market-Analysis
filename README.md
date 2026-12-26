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
    gold -->|evaluate| results[("wyniki<br/>data/evaluation")]
    results -->|report| thesis["tabele i rysunki<br/>reports/thesis"]
    results -.->|--track| mlflow["MLflow<br/>(lokalnie, opcjonalnie)"]
```

| Warstwa | Etapy DVC | Co zawiera | Czego nie robi |
|---|---|---|---|
| **raw** | `ingest` | Odpowiedzi źródeł. Tylko dopisywane: korekta w źródle to nowa wersja rekordu z czasem pobrania. | Nie nadpisuje i nie usuwa. |
| **silver** | `select`, `standardize`, `panel` | Czas UTC, najnowsza wersja rekordu, flagi jakości, wybór giełd, panel dzienny *as-of* i osobne tabele do testów hipotez. | Nie poprawia wartości, tylko je oznacza. |
| **gold** | `features`, `hypotheses` | Cechy i cele panelu dziennego oraz jedna tabela na każdy test. | Nie skaluje i nie dzieli danych na próby. |
| **wyniki** | `evaluate` | Prognozy poza próbą, miary i parametry modeli A i B w każdym teście. | Nie zmienia danych ani cech. |
| **raport** | `report` | Wszystkie tabele i rysunki pracy oraz liczby cytowane w tekście (`numbers.json`). | Nie stroi modeli, czyta gotowe prognozy. |

## Uruchomienie

```bash
uv sync --locked                    # środowisko dokładnie z uv.lock
cp .env.example .env                # klucze FRED i Luno; bez klucza to jedno źródło zgłosi błąd
uv run fxstable ingest              # raw
uv run dvc commit -f ingest         # zapisz stan raw w dvc.lock
uv run dvc repro                    # silver, gold, wyniki i raport
uv run fxstable audit data          # kontrole na prawdziwych danych
```

Etap `ingest` jest w `dvc.yaml` zamrożony: `dvc repro` niczego nie pobiera, więc wynik zależy tylko od zapisanego
stanu `data/raw`. Pobranie wybranych źródeł to `uv run fxstable ingest bis fred`, a pełnej historii `--full`.
Nieudane pobranie kończy komendę kodem 1 i ma status `error` w manifeście `data/raw/_runs`.

## Zamrożenie wyników i powtórzenie po czasie

Wyniki pracy wyznaczają trzy rzeczy: commit (tag `thesis-v1`), `params.yaml` i skrót danych w `dvc.lock`. Próba kończy
się na `sample.end`, a `sample.raw_asof` ukrywa wszystko, co pobrano później. Warstwa raw jest tylko dopisywana, więc po
kolejnym `ingest` komenda `dvc repro` daje te same tabele co w pracy.

```bash
uv run fxstable ingest                        # np. po trzech miesiącach: dopisz nowe dane
uv run fxstable replicate --end 2027-03-24    # to samo badanie na dłuższej próbie
```

`replicate` zmienia wyłącznie koniec próby: cechy, modele, zakresy strojenia i początek testu zostają. Pliki pracy są
nietknięte, a wyniki trafiają do `data/replications/<koniec>`:

| Plik | Co porównuje |
|---|---|
| `comparison_metrics.csv` | miary każdego modelu: praca (`_thesis`), cała dłuższa próba (`_longer`) i tylko prognozy, których wyniku praca nie znała (`_recent`) |
| `comparison_numbers.csv` | każda liczba cytowana w pracy i jej nowa wartość |
| `report/` | komplet tabel i rysunków z nowymi danymi |

Trzy miesiące to mało na wniosek o samych nowych danych: test miesięczny ma wtedy najwyżej kilka nowych miesięcy,
a MFW publikuje dane z opóźnieniem. Kolumna `_recent` pokazuje kierunek, a nie rozstrzyga hipotezy.

Pojedyncze sekcje raportu liczy `uv run fxstable report barometer argentina` (nazwy: `data`, `timing`, `daily`,
`barometer`, `monthly`, `argentina`, `bolivia`).

## Praca z DVC

| Chcę | Komenda |
|---|---|
| sprawdzić, czy wyniki odpowiadają kodowi i danym | `uv run dvc status` |
| przeliczyć to, co się zmieniło | `uv run dvc repro` |
| przeliczyć wszystko od zera (ok. 5 minut) | `uv run dvc repro -f` |
| przeliczyć jeden etap z poprzednikami | `uv run dvc repro evaluate` |
| porównać miary i parametry z inną gałęzią lub tagiem | `uv run dvc metrics diff thesis-v1`, `uv run dvc params diff thesis-v1` |
| wrócić do stanu z pracy | `git switch --detach thesis-v1`, potem `uv run dvc checkout` |

Przed przejściem na inny commit zapisz nowo pobrane dane (`uv run dvc commit -f ingest`), bo `dvc checkout` odtwarza
`data/raw` z tamtego commita. Gdy wynik komendy trafia do pliku lub potoku w systemie Windows, ustaw `PYTHONUTF8=1`.

Git przechowuje kod, `dvc.lock`, tabele i liczby, ale nie dane. Są one w `.dvc/cache` na komputerze, na którym powstały,
więc świeży klon potrzebuje tej pamięci: `uv run dvc cache dir --local <ścieżka>`, a potem `uv run dvc checkout`. Kopię
zapasową na innym dysku tworzą dwie komendy, a `uv run dvc pull` ją odczytuje:

```bash
uv run dvc remote add --local -d kopia <ścieżka>
uv run dvc push
```

## Ocena prognoz

```bash
uv run fxstable evaluate                          # wszystkie testy, ustawienia z params.yaml
uv run fxstable evaluate barometer official       # wybrane testy
uv run fxstable evaluate overnight --no-optuna    # stałe parametry zamiast strojenia
uv run fxstable evaluate overnight --since 2027-01-01          # miary tylko z nowszych prognoz
uv run --group tracking fxstable evaluate --track              # zapis w lokalnym MLflow
uv run --group tracking mlflow ui --backend-store-uri sqlite:///mlflow.db
```

| Test | Hipoteza | Modele |
|---|---|---|
| `daily` | H1, wielkość zmiany kursu | OLS, Ridge, XGBoost |
| `direction` | H1, kierunek zmiany kursu | OLS, Ridge, XGBoost |
| `barometer` | H2, wynik główny | OLS z dwiema cechami |
| `monthly` | H2, szerszy zestaw cech | OLS, Ridge, XGBoost |
| `overnight` | H3 | OLS, Ridge, XGBoost |
| `official` | H4 | OLS |

Wywołanie bez opcji to etap DVC `evaluate`: zapisuje `data/evaluation` i `reports/evaluation/metrics.json`. Wariant
(wybrane testy, inny przełącznik, `--since`, inny plik `--params`) nie nadpisuje tych plików. Wynik widać na ekranie
i w MLflow, a pliki powstają po podaniu `--output-dir`.

**Optuna** (`evaluation.optuna`) jest potrzebna do uczciwej oceny: parametry na każdy blok testowy wybiera na danych
sprzed niego. Wyłączenie jej wstawia w te same bloki `evaluation.fixed_params`, więc różnica wyników pokazuje, ile daje
samo strojenie. Tak samo wygląda praca z modelem końcowym: ocena ze strojeniem, zamrożenie parametrów w `fixed_params`,
a potem jeden test na nowych danych z `optuna: false`. OLS nie ma parametrów, więc przełącznik go nie dotyczy.

**MLflow** służy do porównywania prób, a DVC do odtworzenia wyniku. Każdy przebieg zapisuje parametry, miary, commit
i skrót `dvc.lock`. Dziennik jest lokalny (`mlflow.db`, `mlruns/`, oba poza gitem), a wysyłanie statystyk użycia jest
wyłączone. Biblioteka jest w osobnej grupie `tracking`, bo dodaje około 30 pakietów.

## Architektura i wzorce

| Podejście | Na czym polega tutaj | Gdzie |
|---|---|---|
| Architektura warstwowa (medallion) | raw → silver → gold; każda warstwa czyta tylko poprzednią | `ingestion`, `preprocessing`, `features` |
| Dane tylko dopisywane, z wersjami | korekta źródła to nowa wersja rekordu, więc można odtworzyć stan z dowolnego dnia (`sample.raw_asof`, `--asof`) | [storage.py](src/fxstable/ingestion/storage.py), [rawview.py](src/fxstable/preprocessing/rawview.py) |
| Poprawność w czasie (point-in-time) | każda wartość ma `available_at_utc`, a złączenia są typu *as-of* | [panel.py](src/fxstable/preprocessing/panel.py) |
| Potok jako graf (DAG) | etapy z jawnymi wejściami, parametrami i wyjściami; liczone jest tylko to, co się zmieniło | [dvc.yaml](dvc.yaml) |
| Konfiguracja jako kod | jeden plik, ścisła walidacja, brak ustawień ukrytych w kodzie | [params.yaml](params.yaml), [config.py](src/fxstable/config.py) |
| Adapter i plan | każde źródło zwraca listę zadań `Job`, a wspólny wykonawca je pobiera, ponawia i zapisuje | [sources](src/fxstable/ingestion/sources), [runner.py](src/fxstable/ingestion/runner.py) |
| Wstrzykiwanie zależności | funkcje pobierające dostają klienta HTTP, więc testy nie potrzebują sieci | [sources](src/fxstable/ingestion/sources) |
| Rejestr | grupa cech to funkcja z dekoratorem `@feature_group`; konfiguracja wybiera ją po nazwie | [registry.py](src/fxstable/features/registry.py) |
| Kontrakty danych | kolumny, klucz i kolejność chwil każdej tabeli sprawdza jej zapis; naruszenie zatrzymuje potok | [contracts.py](src/fxstable/contracts.py), [schemas.py](src/fxstable/preprocessing/schemas.py) |
| Strategia | te same bloki testowe z Optuną albo ze stałymi parametrami; modele wymienne przez `SPACES` | [tuning.py](src/fxstable/modeling/tuning.py), [models.py](src/fxstable/modeling/models.py) |
| Funkcyjny rdzeń, zapis na brzegu | obliczenia to czyste funkcje na ramkach danych, a pliki obsługują komendy | [experiments.py](src/fxstable/modeling/experiments.py), [evaluation.py](src/fxstable/modeling/evaluation.py) |

**Strategia badawcza:** modele zagnieżdżone (B to A i cechy stablecoinów), błądzenie losowe jako punkt odniesienia,
rozszerzane okno uczenia, strojenie zagnieżdżone, korekta Holma na liczbę porównań i osobny zbiór danych na test końcowy.

## Zasady, których pilnuje kod

| Zasada | Gdzie | Co ją sprawdza |
|---|---|---|
| Każda wartość ma chwilę, od której jest znana (`available_at_utc`), ustaloną z kalendarza publikacji źródła. | [ingestion/sources](src/fxstable/ingestion/sources) | Kontrakt silver: wartość nie może być dostępna, zanim powstała ([contracts.py](src/fxstable/contracts.py)). |
| Panel zawiera tylko to, co było znane o 00:00 UTC dnia decyzji. | [panel.py](src/fxstable/preprocessing/panel.py) | `audit data`: obcięcie danych w dniu T nie zmienia żadnej wartości z dni do T. |
| Cena USDT i kurs pochodzą z tej samej chwili. Dobę UTC giełd o innej dobie składamy ze świec godzinowych. | [candles.py](src/fxstable/preprocessing/candles.py) | `audit data` i `audit fx-timing`. |
| Model B to model A i wyłącznie cechy stablecoinów. | [groups.py](src/fxstable/features/groups.py), [hypotheses](src/fxstable/features/hypotheses) | Testy w [tests/features](tests/features). |
| Wybór giełd i walut nie zna okresu testowego (statystyki kończą się na `split.initial_train_end`). | [selection.py](src/fxstable/preprocessing/selection.py), [scope.py](src/fxstable/audit/scope.py) | Testy i kryteria walut w `audit data`. |
| Model w chwili t uczy się tylko na wynikach znanych do t. Strojenie używa tej samej ścieżki co ocena. | [evaluation.py](src/fxstable/modeling/evaluation.py), [tuning.py](src/fxstable/modeling/tuning.py) | Testy w [tests/modeling](tests/modeling). |
| Silver i gold kończą się na `sample.end`. Późniejsze dane czekają na jeden test końcowy (patrz „Podział czasu”). | [pipeline.py](src/fxstable/preprocessing/pipeline.py) | `audit data`. |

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
w [hypotheses](src/fxstable/features/hypotheses). Cechy panelu dziennego opisuje `data/features/dictionary.csv`.

## Eksperyment w kilku liniach

Każda tabela ma kolumny `origin` (kiedy cechy są znane) i `resolved` (kiedy znany jest wynik), więc jedna funkcja
liczy prognozy rekurencyjne dla wszystkich:

```python
import pandas as pd

from fxstable.config import DEFAULT_FEATURES_DIR
from fxstable.features.hypotheses.specs import TABLES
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
| źródło danych | moduł w `ingestion/sources/`, zbiór w `ingestion/datasets.py`, wpis w rejestrze `SOURCES` (`ingestion/plans.py`), wpis w `params.yaml` |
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
2026-07-01. Próba kończy się 2026-12-24 (`sample.end`). Późniejsze dane nie wchodzą do żadnej tabeli i są niewidziane:
sprawdza je dopiero `fxstable replicate`. Protokół ustalono na danych do końca listopada 2026 r., a grudzień dołączono
przed zamrożeniem, bez zmiany cech, modeli i zakresów strojenia (część wyników z grudnia była już wtedy znana).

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
- **Metryki etapów** ([reports/preprocessing](reports/preprocessing), [reports/features](reports/features), [reports/evaluation](reports/evaluation)) i liczby
  z pracy ([reports/thesis](reports/thesis)) są w git, więc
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
  modeling/         dostęp do gold, modele, strojenie, ocena prognoz, eksperymenty, MLflow
  report/           tabele, rysunki i liczby pracy; powtórzenie badania na nowszych danych
  audit/            kontrole na prawdziwych danych
  viz/              wspólny motyw wykresów i tabel dla notatników
tests/              testy w układzie zgodnym z src
```
