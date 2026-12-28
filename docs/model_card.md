# Karta modelu: barometr premii

Główny model hipotezy H2. Korzystają z niego kalkulator w aplikacji i adres `/barometer` w API.

| | |
|---|---|
| **Co prognozuje** | zmianę oficjalnego kursu dolara w walucie lokalnej za 3, 6 i 12 miesięcy |
| **Model** | regresja liniowa z dwiema cechami: premią krypto MFW i zmianą kursu z ostatnich 3 miesięcy |
| **Dane** | 59 walut, dane miesięczne od 2018 r., próba zamrożona 24 grudnia 2026 r. |
| **Punkt odniesienia** | błądzenie losowe, czyli prognoza „kurs się nie zmieni” |
| **Test** | od 2021 r.; w każdym miesiącu model uczy się tylko na wynikach, które były już znane |

## Dokładność poza próbą

| Rachunek kapitałowy | 3 miesiące | 6 miesięcy | 12 miesięcy |
|---|---|---|---|
| zamknięty | R² 0,27 | R² 0,37 | R² 0,43 |
| otwarty | R² −0,02 | R² −0,04 | R² −0,05 |

## Kiedy nie ufać prognozie

- **Rachunek jest otwarty.** Model nie był tam lepszy od błądzenia losowego.
- **Potrzebna jest data albo dokładna skala.** Premia nie wskazuje terminu, a przed 20 największymi osłabieniami
  model prognozował średnio 15% zamiast 67%.
- **Szukasz pewnego ostrzeżenia.** Od 2018 r. premia przekroczyła 10% po spokojnym okresie 20 razy. W ciągu sześciu
  miesięcy waluta osłabła o ponad 10% w 4 z 19 znanych przypadków, a zwykle dzieje się tak w 8% miesięcy.
- **Kraj nie przypomina Argentyny ani Nigerii.** Z tych dwóch krajów pochodzi większość poprawy. Bez nich R² na
  6 miesięcy spada do 0,08.
- **Premia jest wyższa niż w danych.** Model przedłuża wtedy linię poza to, co widział. Aplikacja o tym ostrzega.

Kalkulator podaje przedział, w którym mieściło się 80% błędów z testu w danej grupie krajów. Przy tak małej liczbie
dużych dewaluacji rzeczywisty błąd może być znacznie większy. Wynik nie jest poradą inwestycyjną.

## Utrzymanie

Model jest zamrożony. Zmieni go dopiero nowa wersja badania, a nie nowe dane. Jedyny test na nowych danych opisuje
[plan testu końcowego](final_test.md).
