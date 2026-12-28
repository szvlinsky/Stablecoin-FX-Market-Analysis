# Ocena prognoz

Testy pracy, strojenie, dziennik prób i własny eksperyment.

## Komenda `evaluate`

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

## Reguła oceny

Cena stablecoina pomaga, gdy model B jest lepszy od **obu** modeli bez niej: modelu A i błądzenia losowego. Wspólna
wartość p to większa z dwóch wartości p, a korekta Holma obejmuje wszystkie porównania danej hipotezy
([rule.py](../src/fxstable/report/rule.py)).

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
