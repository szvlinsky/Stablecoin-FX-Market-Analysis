# Stablecoin FX Market Analysis

[![CI](https://github.com/szvlinsky/Stablecoin-FX-Market-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/szvlinsky/Stablecoin-FX-Market-Analysis/actions/workflows/ci.yml)

> **In short.** Does the price of a dollar stablecoin (USDT) carry information about emerging-market exchange rates that
> the rates themselves do not yet show? This repository is the reproducible pipeline behind a master's thesis: versioned
> raw data, point-in-time features, nested out-of-sample tests and every table quoted in the text. Documentation is in
> Polish.

Kiedy cena stablecoina (USDT) niesie informację o kursie waluty rynku wschodzącego, której nie ma jeszcze w samym
kursie? Repozytorium zawiera odtwarzalny potok danych i jedną ścieżkę oceny prognoz, na których opiera się praca
magisterska. Tekst pracy, notatniki i dane są poza repozytorium.

## Wyniki

Model B to model A i cechy stablecoinów. R² jest liczone poza próbą względem błądzenia losowego. Cena stablecoina
pomaga dopiero wtedy, gdy model B jest istotnie lepszy **i** od modelu A, **i** od błądzenia losowego.

| Hipoteza | Rynek | Wynik |
|---|---|---|
| H1 | otwarty (TRY, BRL, MXN, PLN) | Brak istotnej poprawy. Silny związek premii z kursem (korelacja 0,79–0,93 dla BRL, MXN i PLN) powstaje z łączenia danych po dacie. W tej samej chwili wynosi od -0,01 do 0,12. |
| H2 | zamknięty rachunek kapitałowy (59 walut MFW w panelu) | Premia poprzedza osłabienie kursu oficjalnego: R² 27%, 37% i 43% na 3, 6 i 12 miesięcy. Bez ARS i NGN R² na 6 miesięcy spada do 8%. Premia z cen USDT daje prawie ten sam wynik (7 walut). |
| H3 | Argentyna między sesjami | Nocny ruch USDT daje R² 15% dla MEP i 20% dla CCL. Po korekcie Holma p = 0,085, a przewaga skupia się w kilku sesjach. |
| H4 | Boliwia, cena P2P | Pilotaż na 84 dniach: bez istotnej przewagi nad modelem AR(1). W Kolumbii USDT wyprzedza kurs TRM, ale nie wnosi nic ponad zwykły rynek. |

Wspólny test ([synthesis.py](src/fxstable/report/synthesis.py)) jest zgodny z tym podziałem: premia działa silniej przy
zamkniętym rachunku (p ≤ 0,006). Bez ARS i NGN różnica nie jest jednak istotna.

Wszystkie liczby z pracy są w [numbers.json](reports/thesis/numbers.json), a tabele w [reports/thesis](reports/thesis/tables).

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
| **raport** | `report` | Wszystkie tabele i rysunki pracy oraz liczby cytowane w tekście (`numbers.json`). | Nie stroi modeli, czyta gotowe prognozy i ich miary. |

## Uruchomienie

Potrzebny jest [uv](https://docs.astral.sh/uv/) i klucz API FRED. Nowe pobranie odda dane z dnia pobrania, więc dokładne
wyniki pracy wymagają pamięci DVC z komputera, na którym powstały ([szczegóły](docs/reproducibility.md)).

```bash
uv sync --locked                    # środowisko dokładnie z uv.lock
cp .env.example .env                # klucze FRED i Luno; bez klucza to jedno źródło zgłosi błąd
uv run fxstable ingest              # raw
uv run dvc commit -f ingest         # zapisz stan raw w dvc.lock
uv run dvc repro                    # silver, gold, wyniki i raport (ok. 5 minut)
uv run fxstable audit data          # kontrole na prawdziwych danych
```

Bez danych i kluczy cały potok można sprawdzić na sztucznym zbiorze o znanych odpowiedziach (ok. 2 minut):

```bash
uv run pytest --no-cov tests/test_full_pipeline.py
```

## Aplikacja i API

Aplikacja odpowiada na pytania analityka: kiedy ufać cenie stablecoina, co mówi ona o wybranej walucie i ile warte są
ostrzeżenia. Obie części tylko czytają gotowe wyniki, więc działają bez internetu. Potrzebują folderu `data` z `dvc checkout`.

Strona „Dólar hoy” jest po hiszpańsku i dla kogoś, kto w Argentynie kupuje dolary. Ceny z danego dnia wpisuje się ręcznie,
a strona porównuje koszt z prowizją i pokazuje, jak dzisiejsza różnica wypada na tle historii. Nie wydaje prognoz.

Kalendarz w aplikacji ([events.csv](src/fxstable/app/events.csv)) zawiera wybory i publikacje inflacji w Argentynie oraz
decyzje Fed, z datą ogłoszenia terminu i źródłem. Dopisuje się go ręcznie. Modele z niego nie korzystają.

```bash
uv run --group app streamlit run src/fxstable/app/dashboard.py    # aplikacja: http://localhost:8501
uv run --group app uvicorn fxstable.app.api:app                   # API: http://localhost:8000/docs
docker compose up --build                                         # obie naraz w kontenerach
```

Tag `v*` uruchamia wydanie ([release.yml](.github/workflows/release.yml)): testy, obraz w GitHub Container Registry
i wpis w Releases. Obraz nie zawiera danych, trzeba podłączyć folder `data`.

## Dokumentacja

| Dokument | Zawiera |
|---|---|
| [Architektura](docs/architecture.md) | wzorce, zasady, których pilnuje kod, układ kodu i sposób rozbudowy |
| [Dane](docs/data.md) | źródła, chwila dostępności, tabele gold, podział czasu i ograniczenia |
| [Ocena prognoz](docs/evaluation.md) | testy, Optuna, MLflow i własny eksperyment |
| [Odtwarzanie wyników](docs/reproducibility.md) | tag `thesis-v5`, powtórzenie na nowych danych, DVC i kontrola jakości |
| [Karta modelu](docs/model_card.md) | barometr premii: dokładność, ograniczenia i kiedy mu nie ufać |
| [Plan testu końcowego](docs/final_test.md) | co i jak sprawdzą dane po 24 grudnia 2026 r. |
| [params.yaml](params.yaml) | wszystkie ustawienia badania z uzasadnieniem |

Sposób cytowania podaje [CITATION.cff](CITATION.cff). Do obrony pracy kod nie ma licencji.
