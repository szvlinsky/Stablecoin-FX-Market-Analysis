# Architektura

Jak zbudowany jest potok i jakich zasad pilnuje kod. Dane opisuje [data.md](data.md).

## Architektura i wzorce

| Podejście | Na czym polega tutaj | Gdzie |
|---|---|---|
| Architektura warstwowa (medallion) | raw → silver → gold; każda warstwa czyta tylko poprzednią | `ingestion`, `preprocessing`, `features` |
| Dane tylko dopisywane, z wersjami | korekta źródła to nowa wersja rekordu, więc można odtworzyć stan z dowolnego dnia (`sample.raw_asof`, `--asof`) | [storage.py](../src/fxstable/ingestion/storage.py), [rawview.py](../src/fxstable/preprocessing/rawview.py) |
| Poprawność w czasie (point-in-time) | każda wartość ma `available_at_utc`, a złączenia są typu *as-of* | [panel.py](../src/fxstable/preprocessing/panel.py) |
| Potok jako graf (DAG) | etapy z jawnymi wejściami, parametrami i wyjściami; liczone jest tylko to, co się zmieniło | [dvc.yaml](../dvc.yaml) |
| Konfiguracja jako kod | jeden plik, ścisła walidacja, brak ustawień ukrytych w kodzie | [params.yaml](../params.yaml), [config.py](../src/fxstable/config.py) |
| Adapter i plan | każde źródło zwraca listę zadań `Job`, a wspólny wykonawca je pobiera, ponawia i zapisuje | [sources](../src/fxstable/ingestion/sources), [runner.py](../src/fxstable/ingestion/runner.py) |
| Wstrzykiwanie zależności | funkcje pobierające dostają klienta HTTP, więc testy nie potrzebują sieci | [sources](../src/fxstable/ingestion/sources) |
| Rejestr | grupa cech to funkcja z dekoratorem `@feature_group`; konfiguracja wybiera ją po nazwie | [registry.py](../src/fxstable/features/registry.py) |
| Kontrakty danych | kolumny, klucz i kolejność chwil każdej tabeli sprawdza jej zapis; naruszenie zatrzymuje potok | [contracts.py](../src/fxstable/contracts.py), [schemas.py](../src/fxstable/preprocessing/schemas.py) |
| Strategia | te same bloki testowe z Optuną albo ze stałymi parametrami; modele wymienne przez `SPACES` | [tuning.py](../src/fxstable/modeling/tuning.py), [models.py](../src/fxstable/modeling/models.py) |
| Funkcyjny rdzeń, zapis na brzegu | obliczenia to czyste funkcje na ramkach danych, a pliki obsługują komendy | [experiments.py](../src/fxstable/modeling/experiments.py), [evaluation.py](../src/fxstable/modeling/evaluation.py) |

**Strategia badawcza:** modele zagnieżdżone (B to A i cechy stablecoinów), błądzenie losowe jako punkt odniesienia,
rozszerzane okno uczenia, strojenie zagnieżdżone, korekta Holma na liczbę porównań i osobny zbiór danych na test końcowy.

## Zasady, których pilnuje kod

| Zasada | Gdzie | Co ją sprawdza |
|---|---|---|
| Każda wartość ma chwilę, od której jest znana (`available_at_utc`), ustaloną z kalendarza publikacji źródła. | [ingestion/sources](../src/fxstable/ingestion/sources) | Kontrakt silver: wartość nie może być dostępna, zanim powstała ([contracts.py](../src/fxstable/contracts.py)). |
| Panel zawiera tylko to, co było znane o 00:00 UTC dnia decyzji. | [panel.py](../src/fxstable/preprocessing/panel.py) | `audit data`: obcięcie danych w dniu T nie zmienia żadnej wartości z dni do T. |
| Cena USDT i kurs pochodzą z tej samej chwili. Dobę UTC giełd o innej dobie składamy ze świec godzinowych. | [candles.py](../src/fxstable/preprocessing/candles.py) | `audit data` i `audit fx-timing`. |
| Model B to model A i wyłącznie cechy stablecoinów. | [groups.py](../src/fxstable/features/groups.py), [hypotheses](../src/fxstable/features/hypotheses) | Testy w [tests/features](../tests/features). |
| Wybór giełd i walut nie zna okresu testowego (statystyki kończą się na `split.initial_train_end`). | [selection.py](../src/fxstable/preprocessing/selection.py), [scope.py](../src/fxstable/audit/scope.py) | Testy i kryteria walut w `audit data`. |
| Model w chwili t uczy się tylko na wynikach znanych do t. Strojenie używa tej samej ścieżki co ocena. | [evaluation.py](../src/fxstable/modeling/evaluation.py), [tuning.py](../src/fxstable/modeling/tuning.py) | Testy w [tests/modeling](../tests/modeling). |
| Silver i gold kończą się na `sample.end`. Późniejsze dane czekają na jeden test końcowy ([podział czasu](data.md#podział-czasu)). | [pipeline.py](../src/fxstable/preprocessing/pipeline.py) | `audit data`. |

Wszystkie ustawienia są w [params.yaml](../params.yaml). Sprawdza je `fxstable.config.Settings` (nieznany klucz to błąd),
a DVC śledzi, od których zależy dany etap.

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
  app/              API (FastAPI) i aplikacja (Streamlit): tylko odczyt gotowych wyników
  viz/              wspólny motyw wykresów i tabel raportu
tests/              testy w układzie zgodnym z src
```

## Jak rozbudować

| Chcę dodać | Co zrobić |
|---|---|
| źródło danych | moduł w `ingestion/sources/`, zbiór w `ingestion/datasets.py`, wpis w rejestrze `SOURCES` (`ingestion/plans.py`), wpis w `params.yaml` |
| cechę dzienną | funkcja z `@feature_group` w `features/groups.py` i nazwa grupy w `features.groups` |
| model | funkcja z interfejsem scikit-learn w `modeling/models.py` |
| stronę aplikacji | funkcja w `app/dashboard.py` i wpis w `PAGES` |
