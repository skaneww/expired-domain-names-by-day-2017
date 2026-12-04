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

# 15 minut z Yahoo (tylko ostatnie ~60 dni), SuperTrend 12/3 + DEMA 200 z hl2
python backtest_supertrend.py --interval 15m --atr-period 12 --ema 200 --ma-type dema --ma-source hl2

# własne dane (np. eksport XAUUSD H1 z MT4/MT5 albo CSV ze Stooq)
python backtest_supertrend.py --csv xauusd_h1.csv --plot wynik.png --trades-csv transakcje.csv

# filtr trendu EMA 200 (long tylko nad EMA, short tylko pod EMA)
python backtest_supertrend.py --ema 200 --plot wynik.png

# EMA 200 + stop loss 2×ATR + take profit 1:2
python backtest_supertrend.py --ema 200 --sl-atr 2 --tp-rr 2 --plot wynik.png

# dźwignia 5× ze stop-outem brokera przy 50% depozytu
python backtest_supertrend.py --ema 200 --leverage 5

# stop loss 2×ATR i take profit 2× ryzyko (1:2)
python backtest_supertrend.py --sl-atr 2 --tp-rr 2 --plot wynik.png

# stop loss 1,5% i take profit 4%, tylko long
python backtest_supertrend.py --mode long-only --sl-pct 1.5 --tp-pct 4

# optymalizacja na 70% danych + test na pozostałych 30% (out-of-sample)
python backtest_supertrend.py --optimize --split 0.7 --plot oos.png
```

Wszystkie opcje: `python backtest_supertrend.py --help`

## Zasady

- Trend wzrostowy SuperTrendu oznacza pozycję LONG. Trend spadkowy oznacza SHORT (albo brak pozycji w trybie `long-only`).
- Sygnał powstaje na zamknięciu świecy, a zlecenie wykonuje się po cenie otwarcia następnej świecy, więc backtest nie korzysta z przyszłych danych.
- Przy wejściu cały kapitał trafia w pozycję (bez dźwigni). Koszt (`--fee-bps`) jest liczony przy każdym wejściu i wyjściu.
- Wynik zawiera: CAGR, Sharpe, Sortino, max drawdown, Calmar, skuteczność, profit factor i listę transakcji. Wszystko jest porównane z Buy & Hold.

## Filtr trendu EMA

Filtr jest domyślnie wyłączony. Włączasz go opcją `--ema 200` (możesz podać dowolny okres, np. `--ema 100`).

- `--ma-type dema` zamienia EMA na DEMA (podwójna EMA: 2×EMA − EMA(EMA)), która szybciej reaguje na zmiany ceny.
- `--ma-source hl2` liczy średnią z (High+Low)/2 zamiast z ceny zamknięcia, tak jak „source” w TradingView. Dostępne źródła to `close`, `hl2`, `hlc3` i `ohlc4`.
- Przykład odpowiadający wskaźnikom „Supertrend 12 hl2 3” i „DEMA 200 hl2” z TradingView: `--atr-period 12 --multiplier 3 --ema 200 --ma-type dema --ma-source hl2`.

- LONG otwiera się tylko wtedy, gdy SuperTrend jest wzrostowy i cena zamknęła się nad EMA.
- SHORT otwiera się tylko wtedy, gdy SuperTrend jest spadkowy i cena zamknęła się pod EMA.
- Gdy SuperTrend i EMA się nie zgadzają, strategia nie ma pozycji. Wejście nastąpi, gdy cena przetnie EMA w kierunku trwającego trendu SuperTrendu.
- Filtr blokuje tylko wejścia. Otwarta pozycja trwa do zmiany SuperTrendu albo do SL/TP.
- `--ema-exit` dodatkowo zamyka pozycję, gdy cena zamknie się po złej stronie EMA. W liście transakcji taki powód wyjścia to „EMA”. Uwaga: przy cenie krążącej wokół EMA daje to dużo krótkich transakcji.

Wskaźniki (EMA, ATR) liczone są także na świecach sprzed `--start`, żeby EMA 200 była gotowa od pierwszego dnia backtestu. Dla Yahoo skrypt sam pobiera dodatkową historię (dla interwałów od 1d wzwyż). Dla pliku CSV używana jest cała historia z pliku. Jeśli jest jej za mało, skrypt wypisze ostrzeżenie.

## Dźwignia

`--leverage 5` oznacza pozycję 5× większą niż kapitał (depozyt = cały kapitał). `--stop-out 50` (domyślnie) to poziom depozytu, przy którym broker zamyka pozycję. W UE dla klientów detalicznych wynosi on 50%, a maksymalna dźwignia na złoto to 1:20.

- Przy 20× stop-out następuje już przy ruchu ceny o ~2,5% przeciwko pozycji. Strata wynosi wtedy połowę kapitału.
- Gdy cena otworzy się z luką za poziomem stop-outu, pozycja zamyka się po cenie otwarcia. Kapitał nie spada poniżej zera (ochrona przed ujemnym saldem).
- Koszt transakcyjny liczony jest od wartości pozycji, więc rośnie razem z dźwignią.
- Backtest nie uwzględnia swapów (kosztu trzymania pozycji przez noc). Przy dużej dźwigni mocno obniżają one wynik.

## Stop loss i take profit

Oba są domyślnie wyłączone. Poziomy liczy się raz, przy wejściu, od ceny wejścia:

| Opcja | Znaczenie |
|---|---|
| `--sl-pct 1.5` | stop loss 1,5% od wejścia |
| `--sl-atr 2` | stop loss 2×ATR (ATR ze świecy, na której powstał sygnał) |
| `--tp-pct 4` | take profit 4% od wejścia |
| `--tp-atr 6` | take profit 6×ATR |
| `--tp-rr 2` | take profit = 2× odległość stop lossa (wymaga SL) |

Jak to jest liczone:

- Poziomy są sprawdzane w każdej świecy po cenach High i Low, także w świecy wejścia.
- Gdy cena otworzy się już za stopem albo za take profitem (luka cenowa), wyjście następuje po cenie otwarcia. Tak to wygląda na realnym rachunku.
- Gdy w jednej świecy dotknięte są oba poziomy, skrypt przyjmuje, że pierwszy był stop loss. To wariant ostrożny. Dla dokładniejszych wyników użyj danych z niższego interwału, np. H1.
- Po wyjściu z SL/TP strategia nie wchodzi ponownie w tym samym trendzie. Czeka na następną zmianę kierunku SuperTrendu.
- Jeśli żaden poziom nie zostanie trafiony, pozycja zamyka się normalnie, na zmianie trendu.

W raporcie są liczby wyjść przez SL, TP i sygnał, a w liście transakcji kolumna „Powód wyjścia”.

Uwaga: wyniki z optymalizacji na całym okresie są zawyżone (dopasowanie do historii). Wiarygodniejszy jest wynik out-of-sample z `--split`.
