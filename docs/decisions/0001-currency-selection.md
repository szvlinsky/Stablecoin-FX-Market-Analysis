# 0001: Dobór walut do badania

Data: 2026-12-02 · Status: przyjęta

## Kontekst
Badamy, czy zmienne z rynku stablecoinów poprawiają prognozy logarytmicznych
stóp zwrotu kursów walut rynków wschodzących. Pary USDT/fiat na Binance Spot
istnieją dla wielu walut, ale z bardzo różną historią i płynnością. Aktualna
lista aktywnych par obarczona jest błędem przeżywalności, dlatego przejrzeliśmy
także pary wycofane (`fxstable discover-binance --include-inactive`).

## Reguły doboru
Waluta wchodzi do próby, jeśli jednocześnie:
1. para USDT/waluta ma co najmniej 2 lata ciągłej historii dziennej,
2. mediana dziennego wolumenu z ostatnich 90 dni życia serii wynosi co najmniej
   ok. 200 tys. USD,
3. seria nie jest zakłócona zdarzeniem strukturalnym (np. sankcje),
4. istnieje wiarygodny kurs oficjalny do wyznaczenia zmiennej objaśnianej
   (weryfikacja w kroku z danymi FX).

Dobór opiera się wyłącznie na dostępności i płynności danych, nie na
przewidywalności stóp zwrotu, aby nie wprowadzić błędu selekcji próby.

## Decyzja
Wchodzą: TRY, BRL, ARS, MXN, COP, PLN.

Uwagi: ARS ma kontrole kapitałowe i rozjazd kursów (oficjalny/równoległy);
PLN: para wycofana, seria kończy się 2026-07-01 (panel niezbalansowany);
COP ma 2,2 roku historii (granica reguły 1).

Wykluczone (wyniki discovery, próba do 2026-09-01):
- ZAR: luka 797 dni (34% dni brakuje),
- UAH: wolumen ok. 33 tys. USD dziennie,
- NGN: seria kończy się 2024-03, RUB: 2024-01 (wycofane pary),
- CZK, RON: za krótkie (1–2 lata, wycofane),
- AED, KZT, IDR: poniżej 1 roku; THB: brak danych w próbie,
- USDT/USD, USDC/USD: od 2025-11, rozważane jako miara odchylenia od parytetu.

## Konsekwencje
Panel jest niezbalansowany: różne starty i końce serii. Walidację i cechy
trzeba na to przygotować; wynik dla krótkich serii traktujemy ostrożniej.