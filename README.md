# Stablecoin FX Market Analysis

Czy zmienne z rynku stablecoinów (USDT) poprawiają prognozy kursów walut rynków wschodzących?
Dane, cechy i (w kolejnym kroku) modele w jednym odtwarzalnym potoku.

## Architektura: bronze → silver → gold

| Warstwa | Katalog | Komenda | Co robi |
|---|---|---|---|
| **bronze** | `data/raw` | `uv run fxstable ingest` | Surowe pobrania (tylko dopisywane, z wersjami i czasem pobrania): CCXT, Yahoo Finance, FRED, DefiLlama, Bluelytics, Fear & Greed, BIS, ArgentinaDatos. |
| **silver** | `data/processed` | `uv run fxstable preprocess all` | Czas UTC, najnowsza wersja rekordu, flagi jakości (bez poprawiania wartości), wybór giełd, panel dzienny *as-of*. |
| **gold** | `data/features` | `uv run fxstable features` | Cechy (grupy w `features/groups.py`) i cele (zwrot i zmienność w horyzoncie h) gotowe do modelowania. |

Zasady, które trzymają całość w ryzach:

- **Brak wycieku informacji.** Panel zawiera tylko wartości opublikowane przed północą UTC dnia decyzji
  (`available_at_utc`), a cechy gold używają wyłącznie operacji wstecznych. Test przechodzi po każdej grupie cech.
- **Silver tylko oznacza dane.** Wyjątki: pominięcie błędnego notowania (`bad_tick`) i zerowanie wartości starszych
  niż `max_age_days`.
- **Gold niczego nie skaluje ani nie przycina**: to, co zależy od podziału trening/test, należy do modelowania.
- **Jedno źródło prawdy:** `params.yaml` (walidowany przez `fxstable.config.Settings`); DVC śledzi parametry i dane.

## Podział czasu i dostęp do danych dla modeli

Podział jest zapisany w `params.yaml` (`split`): trening początkowy do 2024-12-31, test walk-forward od 2025-01-01
i test poza próbą (OOS, model zamrożony) od 2026-07-01. OOS nie wpływa na uczenie, strojenie ani wybór giełd:
statystyki selekcji w silver kończą się dzień przed `oos_start`. Zbiór gold od podziału nie zależy.

`fxstable.modeling.data` daje to, co łatwo zepsuć ręcznie (próba wspólna modeli A i B, wiersze `purged`,
czyszczenie celów), niezależnie od biblioteki modelu (XGBoost, LightGBM, CatBoost), a `fxstable.modeling.metrics`
RMSE względem błądzenia losowego i test Clarka-Westa:

```python
from fxstable.config import PROJECT_ROOT, load_settings
from fxstable.modeling.data import load_featureset, walk_forward_folds

S = load_settings()
fs = load_featureset(PROJECT_ROOT / "data/features", S.split)
task = fs.task_frame(5)  # kind: "return" | "classification" | "volatility"
cols = fs.columns("model_b")  # "model_a", "model_b", "model_b_ext"
for fold in walk_forward_folds(task, S.split, refit_every=21):  # fold.period: "test" | "oos"
    train, test = task.loc[fold.train], task.loc[fold.test]
```

## Zakresy walut i kryteria ex ante

`features.scopes` w `params.yaml`: `pooled` (TRY, BRL, MXN, PLN: zakres potwierdzający), `pooled_wide` (dodatkowo UAH
i KZT, odporność), `ars` (ARS osobno: cel to kurs „blue" z innej pory dnia) i `extended` (wszystkie 10).
Zakres potwierdzający musi spełniać `currency_rules` (liczone **tylko na okresie treningowym**): min. 400 wierszy
we wspólnej próbie oraz brak szumu notowań Yahoo (AR(1) ≥ −0,15, VR(5) ≥ 0,8), a jego waluty muszą mieć potwierdzoną
porę notowań (`preprocess.audited_currencies`, wynik `audit fx-timing`). IDR odpada na szumie, KRW na krótkiej
historii, COP, UAH i KZT na braku potwierdzenia pory notowań. Tabela kryteriów: notatnik 02, sekcja 5.

## Dane z literatury (ingest)

Model A (benchmark bez stablecoinów) zawiera, poza cechami własnego kursu: VIX, dolara i rentowności USA, surowce,
**globalny cykl finansowy** (S&P 500, MOVE, EEM, EMB; Yahoo) i **carry** (stopa polityki banku centralnego waluty minus
stopa USA; BIS, `bis` w `params.yaml`; dla ARS stopa depozytów 30-dniowych z ArgentinaDatos, bo BIS skończył serię w 2025). Dzięki temu różnica B − A mierzy wyłącznie informację ze stablecoinów, a nie
zastępcze informacje fundamentalne. Po dodaniu nowych źródeł:

```bash
uv run fxstable ingest yahoo_market bis   # tylko nowe serie (ingest w dvc.yaml jest zamrożony)
uv run dvc repro                          # silver i gold; potem dvc status i commit dvc.lock
```

**Pora ceny krypto.** Kurs FX jest z 00:00 UTC, a doba Bitso kończy się o 06:00, Bithumb o 15:00. Dla giełd z
`hourly: true` bronze pobiera też świece godzinowe, a silver składa z nich dobę UTC (`preprocessing/candles.py`);
zgodność pilnuje `fxstable audit data`. **Premia** liczona jest względem kursu, który prognozujemy: dla ARS względem
blue, dla reszty względem Yahoo.

Dwie dodatkowe grupy cech (tylko model B, bez nowych źródeł poza podażą na łańcuchach):

- **`premium_cons`** – premia liczona od mediany cen USDT/waluta z wszystkich giełd spełniających reguły selekcji
  (plus wybrane główna i dodatkowa), as-of i z limitem wieku świec; `preprocess.consensus.min_venues` to minimalna liczba
  świeżych giełd (poniżej: NaN). Rozproszenie cen między giełdami (`pcons_disp`) mierzy fragmentację rynku.
  Lista giełd wynika ze statystyk selekcji, ale o udziale giełdy w danym dniu decyduje wyłącznie dostępność jej świec.
- **`supply_chain`** – podaż USDT na łańcuchach Tron i Ethereum (DeFiLlama, `defillama.chains`) oraz udział Trona.
  Nowe serie: `uv run fxstable ingest defillama`.

## Protokół dat i prognoza prospektywna

Dane do `sample.end` (2026-11-30) zostały obejrzane, więc wracają do uczenia; czystym OOS jest tylko przyszłość.
Notebook `06` stroi Optunę do `split.initial_train_end`, wybiera model po teście walk-forward, zamraża go (uczenie na całym obejrzanym okresie) i prognozuje
dni od `split.prospective_start`. Cechy dla tych dni powstają w osobnym katalogu `data/live` (`sample.end` = dziś); główny gold ich nie zawiera.
Prognozy trafiają do `reports/forecasts/ledger.csv` (wpis zapisany raz nie jest nadpisywany), a cele dojrzewają z czasem.

```bash
uv run fxstable ingest        # świeże dane (poza dvc repro, które ma zamrożony ingest)
# potem notebooks/06_models_forecast.ipynb, sekcja 5
```

## Audyt danych

```bash
uv run fxstable audit data                   # kontrole silver/gold na prawdziwych danych -> reports/audit/
uv run fxstable audit fx-timing --plots      # godzinowy audyt pory notowań FX (wymaga internetu: Yahoo, Binance)
```

`audit data` sprawdza m.in. przeliczenie celów od zera, zgodność gold z panelem oraz odporność panelu as-of
i cech na obcięcie danych w dniu T (brak przecieku z przyszłości); kończy się kodem 1 przy błędzie.
`audit fx-timing` porównuje dzienny close Yahoo z barami godzinowymi (pora migawki, okno high/low,
zamknięcie rynku, relacja kryptowaluty–FX); wyniki trafiają do `reports/audit/fx_timing/`.

## Notatniki

| Notatnik | Dane | Treść |
|---|---|---|
| `01_data_overview` | silver (`data/processed`) | wybór serii, flagi jakości, kompletność panelu *as-of* |
| `02_exploratory_data_analysis` | gold (`data/features`) | cechy, pokrycie walut i okresów, cele, korelacje (tylko okres `dev`) |
| `03_random_walk` | gold | błądzenie losowe (zero) i z dryfem: skala błędu do pokonania |
| `04_xgboost_baseline` | gold | model A vs B, walk-forward + OOS, Clark-West, SHAP wg grup |
| `05_ars_optuna_xgb_shap` | gold, panel | ARS solo: wybór kursu docelowego (blue/oficjalny/krypto/MEP-CCL), Optuna, XGBoost, SHAP |
| `06_models_forecast` | gold, `data/live` | ARS, TRY, BRL, MXN: XGBoost, LightGBM, CatBoost, Optuna, test, model zamrożony, prognoza i rejestr prospektywny |

## Uruchomienie

```bash
uv sync                                # środowisko z uv.lock (grupy dev i modeling: XGBoost, scikit-learn, Optuna, MLflow, SHAP)
uv run fxstable ingest                 # bronze (w wydaniu pracy zamrożone w dvc.yaml)
uv run fxstable preprocess all         # silver
uv run fxstable features               # gold
dvc repro                              # to samo jako potok DVC
uv run pytest -m "not integration"     # testy; uv run ruff check . && uv run mypy
```

## Układ kodu

```
src/fxstable/
  config.py            Settings (params.yaml)
  ingestion/           bronze
  preprocessing/       silver: standardize, selection, panel, validate, schemas
  features/            gold: registry, groups, targets, dataset
  modeling/            data (dostęp do gold, foldy walk-forward), metrics
notebooks/             przegląd danych, EDA, błądzenie losowe, XGBoost, ARS: Optuna + SHAP, trzy modele i prognoza
tests/                 testy jednostkowe warstw
```

Nowa cecha to jedna funkcja z dekoratorem `@feature_group` w `features/groups.py` i wpis w `params.yaml`
(`features.groups`); słownik cech (`data/features/dictionary.csv`) powstaje automatycznie z kodu.
