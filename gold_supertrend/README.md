# Backtest SuperTrend na złocie

Skrypt `backtest_supertrend.py` testuje strategię SuperTrend na złocie (domyślnie kontrakty `GC=F` z Yahoo Finance albo Twoje dane z pliku CSV).

## Instalacja

```bash
pip install -r requirements.txt
```

## Użycie

```bash
# domyślnie: GC=F od 2010, SuperTrend(10, 3), long + short, koszt 2 bps za stronę
python backtest_supertrend.py --plot wynik.png

# tylko pozycje long, inne parametry
python backtest_supertrend.py --mode long-only --atr-period 14 --multiplier 2.5

# własne dane (np. eksport XAUUSD H1 z MT4/MT5 albo CSV ze Stooq)
python backtest_supertrend.py --csv xauusd_h1.csv --plot wynik.png --trades-csv transakcje.csv

# optymalizacja na 70% danych + test na pozostałych 30% (out-of-sample)
python backtest_supertrend.py --optimize --split 0.7 --plot oos.png
```

Wszystkie opcje: `python backtest_supertrend.py --help`

## Zasady

- Trend wzrostowy SuperTrendu oznacza pozycję LONG. Trend spadkowy oznacza SHORT (albo brak pozycji w trybie `long-only`).
- Sygnał powstaje na zamknięciu świecy, a zlecenie wykonuje się po cenie otwarcia następnej świecy, więc backtest nie korzysta z przyszłych danych.
- Przy wejściu cały kapitał trafia w pozycję (bez dźwigni). Koszt (`--fee-bps`) jest liczony przy każdym wejściu i wyjściu.
- Wynik zawiera: CAGR, Sharpe, Sortino, max drawdown, Calmar, skuteczność, profit factor i listę transakcji. Wszystko jest porównane z Buy & Hold.

Uwaga: wyniki z optymalizacji na całym okresie są zawyżone (dopasowanie do historii). Wiarygodniejszy jest wynik out-of-sample z `--split`.
