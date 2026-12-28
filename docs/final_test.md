# Plan testu końcowego

Spisany 28 grudnia 2026 r., przed obejrzeniem jakichkolwiek wyników na danych po 24 grudnia 2026 r.

## Zasady

1. Test odbywa się raz, nie wcześniej niż 24 maja 2027 r.: `uv run fxstable replicate --end 2027-05-24`.
2. Do tego czasu wolno pobierać dane (`fxstable ingest`), ale nie wolno liczyć na nich prognoz ani miar.
3. Cechy, modele, zakresy strojenia i wersje bibliotek (`uv.lock`) pozostają bez zmian.
4. Raportowane są wszystkie wyniki, także niekorzystne. Zmiana planu wymaga dopisku z datą i powodem.

## Zmiany planu

- **28 grudnia 2026 r., przed pobraniem nowych danych.** Źródło kursów MEP i CCL powtarza czasem stary kurs w zwykły
  dzień handlowy. Zmiana liczona przez taką lukę obejmowała kilka sesji, a nie jedną noc, więc takie obserwacje
  odpadają. Dni wolne opisuje lista `hypotheses.overnight.holidays`. Przed testem trzeba ją porównać z urzędowym
  kalendarzem na 2027 r.

## Co uznamy za potwierdzenie

Liczą się tylko prognozy, których wyniku praca nie znała: kolumny `_recent` w `comparison_metrics.csv`.

| Hipoteza | Test | Zgodne z pracą | Niezgodne z pracą |
|---|---|---|---|
| H1: rynek otwarty | `daily`, 9 porównań | żadne `p_cw_holm` nie jest niższe niż 0,05 | choć jedno `p_cw_holm` < 0,05 |
| H2: zamknięty rachunek | `barometer`, grupa `closed`, 3 i 6 miesięcy | R² modelu B dodatnie i wyższe niż modelu A | R² modelu B ujemne lub niższe niż modelu A |
| H3: Argentyna między sesjami | `overnight`, OLS, MEP i CCL | R² modelu B dodatnie i wyższe niż modelu A | R² modelu B ujemne lub niższe niż modelu A |
| H4: Boliwia | `official` | R² modelu B nie jest istotnie wyższe niż AR(1) (`p_cw_holm` ≥ 0,05) | `p_cw_holm` < 0,05: cena P2P jednak pomaga |

Gdy horyzonty albo kursy dają sprzeczne wyniki, ocena brzmi „nierozstrzygnięte”.

## Czego ten test nie rozstrzygnie

- **H2:** dojdzie około pięciu miesięcy danych, a prognozy na 3 i 6 miesięcy nakładają się na siebie. Wynik pokaże
  kierunek, a nie istotność.
- **Wydarzenia z kalendarza** (dopisane 29 grudnia 2026 r., bez zmiany planu): do 24 maja 2027 r. wypada pięć publikacji
  inflacji w Argentynie i trzy decyzje Fed. Wszystkie w trakcie sesji w Buenos Aires, a nie w nocy. Wyborów ogólnokrajowych
  w tym czasie nie ma. Test nie pokaże więc, czy USDT pomaga bardziej po zapowiedzianych wydarzeniach.
- **H3:** praca wiąże poprawę z okresami napięć. Spokojne pięć miesięcy może dać R² bliskie zera i nie będzie to
  dowód przeciw hipotezie, ale zostanie opisane jako brak potwierdzenia.
