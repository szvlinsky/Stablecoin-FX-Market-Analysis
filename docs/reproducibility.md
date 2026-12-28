# Odtwarzanie wyników

Zamrożony stan pracy, powtórzenie badania na nowych danych i codzienna praca z DVC.

## Zamrożenie wyników i powtórzenie po czasie

Wyniki pracy wyznaczają trzy rzeczy: commit (tag `thesis-v3`), `params.yaml` i skrót danych w `dvc.lock`. Próba kończy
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
`barometer`, `monthly`, `argentina`, `bolivia`, `synthesis`).

## Praca z DVC

| Chcę | Komenda |
|---|---|
| sprawdzić, czy wyniki odpowiadają kodowi i danym | `uv run dvc status` |
| przeliczyć to, co się zmieniło | `uv run dvc repro` |
| przeliczyć wszystko od zera (ok. 5 minut) | `uv run dvc repro -f` |
| przeliczyć jeden etap z poprzednikami | `uv run dvc repro evaluate` |
| porównać miary i parametry z inną gałęzią lub tagiem | `uv run dvc metrics diff thesis-v3`, `uv run dvc params diff thesis-v3` |
| wrócić do stanu z pracy | `git switch --detach thesis-v3`, potem `uv run dvc checkout` |

Przed przejściem na inny commit zapisz nowo pobrane dane (`uv run dvc commit -f ingest`), bo `dvc checkout` odtwarza
`data/raw` z tamtego commita. Gdy wynik komendy trafia do pliku lub potoku w systemie Windows, ustaw `PYTHONUTF8=1`.

Git przechowuje kod, `dvc.lock`, tabele i liczby, ale nie dane. Są one w `.dvc/cache` na komputerze, na którym powstały,
więc świeży klon potrzebuje tej pamięci: `uv run dvc cache dir --local <ścieżka>`, a potem `uv run dvc checkout`. Kopię
zapasową na innym dysku tworzą dwie komendy, a `uv run dvc pull` ją odczytuje:

```bash
uv run dvc remote add --local -d kopia <ścieżka>
uv run dvc push
```

## Kontrola jakości

- **CI** (GitHub Actions): zgodność `uv.lock`, `ruff`, `mypy --strict` i testy bez sieci i danych.
- **Test całego potoku** ([test_full_pipeline.py](../tests/test_full_pipeline.py)): sztuczny zbiór raw przechodzi drogę od
  silver do raportu, a badanie ma odkryć fakty, które w nim zapisano. Lokalnie pomija go `-m "not slow"`.
- **Dziennik**: komendy piszą postęp, błędy i czas trwania na stderr, a tabele wyników na stdout.
- **Kontrakty silver** ([schemas.py](../src/fxstable/preprocessing/schemas.py)): kolumny, typy, unikalne klucze, UTC i kolejność chwil.
- **`fxstable audit data`**: kontrole na prawdziwych danych, m.in. cele przeliczone od zera, zgodność gold z silver,
  odporność na obcięcie danych i kursy Yahoo porównane z fixingami banków centralnych. Błąd kończy komendę kodem 1.
- **`fxstable audit fx-timing`**: o której godzinie powstaje dzienny kurs Yahoo, jakie okno obejmują `high` i `low`
  oraz czy kursy oficjalne pasują do rynku w przyjętych godzinach kwotowania.
- **Metryki etapów** ([reports/preprocessing](../reports/preprocessing), [reports/features](../reports/features), [reports/evaluation](../reports/evaluation)) i liczby
  z pracy ([reports/thesis](../reports/thesis)) są w git, więc
  `dvc metrics diff` i przegląd zmian pokazują wpływ zmiany kodu lub danych.

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"
```
