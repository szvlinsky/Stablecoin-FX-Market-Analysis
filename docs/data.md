# Dane

Źródła, chwila dostępności każdej wartości, tabele do modeli i podział czasu.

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

## Tabele gold i hipotezy

| Hipoteza | Tabela | Jeden wiersz to | Pytanie |
|---|---|---|---|
| H1: rynek otwarty | `dataset` | waluta i dzień | Czy cechy stablecoinów poprawiają prognozę kursu na 1, 5 i 21 dni? |
| H1: rynek otwarty | `hypotheses/clock` | waluta, źródło kursu i dzień | Ile „przewidywalności” powstaje z łączenia danych po dacie zamiast po godzinie? |
| H2: zamknięty rachunek kapitałowy | `hypotheses/monthly` | horyzont, waluta i miesiąc | Czy wysoka premia poprzedza osłabienie kursu oficjalnego (59 walut, dane MFW)? |
| H3: rynek zamknięty w nocy | `hypotheses/overnight` | kurs i dzień sesji (`target` tylko wtedy, gdy oba notowania są z kolejnych dni roboczych) | Czy zmiana USDT/ARS między sesjami zapowiada kurs MEP, CCL i blue na następnej sesji? |
| H4: kurs ustalany urzędowo | `hypotheses/official` | dzień | Czy poranna cena P2P zapowiada kurs banku centralnego Boliwii na następny dzień? Porównanie z Kolumbią (TRM) liczy `fxstable report`. |

Klucze, kolumny znające przyszłość oraz cechy modeli A i B każdej tabeli `hypotheses/` opisuje słownik `TABLES`
w [hypotheses](../src/fxstable/features/hypotheses). Cechy panelu dziennego opisuje `data/features/dictionary.csv`.

## Podział czasu

Podział jest w `params.yaml` (`split`): trening początkowy do 2024-12-31, test od 2025-01-01, okres poza próbą od
2026-07-01. Próba kończy się 2026-12-24 (`sample.end`). Późniejsze dane nie wchodzą do żadnej tabeli i są niewidziane:
sprawdza je dopiero `fxstable replicate`. Protokół ustalono na danych do końca listopada 2026 r., a grudzień dołączono
przed zamrożeniem, bez zmiany cech, modeli i zakresów strojenia (część wyników z grudnia była już wtedy znana).

Zakres potwierdzający (`features.scopes.pooled`: TRY, BRL, MXN, PLN) musi spełniać kryteria `currency_rules` liczone
wyłącznie na okresie treningowym, a waluty muszą mieć potwierdzoną porę notowań (`preprocess.audited_currencies`).
Pozostałe waluty służą sprawdzeniu odporności wyników.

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
