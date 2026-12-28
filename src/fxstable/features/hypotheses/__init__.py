"""Tabele testów hipotez (gold): jeden moduł i jeden plik Parquet na hipotezę.

`origin` mówi, kiedy znane są cechy, a `resolved`, kiedy znany jest wynik: model w chwili t uczy się
tylko na wierszach z `resolved <= t`. Jednostką jest miesiąc (`monthly`) albo dzień. Funkcje
`*_panel` przyjmują godziny jako argumenty, bo raport sprawdza wrażliwość wyników na nie.
"""
