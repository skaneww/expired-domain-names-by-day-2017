#!/usr/bin/env python3
"""
Backtest strategii SuperTrend na złocie (XAUUSD / kontrakty GC=F).

Zasady strategii
----------------
* SuperTrend liczony klasycznie (jak w TradingView):
    ATR = średnia Wildera (RMA) z True Range, okres `--atr-period`
    górne pasmo = (H+L)/2 + mnożnik * ATR
    dolne pasmo = (H+L)/2 - mnożnik * ATR
* Trend wzrostowy  -> pozycja LONG.
* Trend spadkowy   -> pozycja SHORT (tryb long-short) albo brak pozycji (tryb long-only).
* Sygnał powstaje na zamknięciu świecy, a zlecenie wykonuje się po cenie
  OTWARCIA następnej świecy, więc nie ma "patrzenia w przyszłość" (look-ahead bias).
* Koszt transakcyjny (prowizja + spread/poślizg) w punktach bazowych za stronę.

Źródła danych
-------------
* Yahoo Finance (pakiet yfinance): domyślnie ticker GC=F (kontrakty na złoto).
* Plik CSV: kolumny Date/Open/High/Low/Close (wielkość liter bez znaczenia).
  Obsługiwane są też eksporty z MetaTradera (<DATE>, <TIME>, <OPEN>, ...)
  i polskie nagłówki ze Stooq (Data, Otwarcie, Najwyzszy, Najnizszy, Zamkniecie).

Przykłady
---------
    python backtest_supertrend.py
    python backtest_supertrend.py --start 2010-01-01 --atr-period 10 --multiplier 3 --plot wynik.png
    python backtest_supertrend.py --mode long-only --fee-bps 3
    python backtest_supertrend.py --csv xauusd_h1.csv --plot wynik.png --trades-csv transakcje.csv
    python backtest_supertrend.py --optimize --split 0.7
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Wczytywanie danych
# --------------------------------------------------------------------------- #

_COLUMN_ALIASES = {
    # angielskie
    "date": "Date", "datetime": "Date", "time": "Time", "timestamp": "Date",
    "open": "Open", "high": "High", "low": "Low", "close": "Close",
    "volume": "Volume", "tickvol": "Volume", "vol": "Volume",
    # polskie (Stooq)
    "data": "Date", "otwarcie": "Open", "najwyzszy": "High",
    "najnizszy": "Low", "zamkniecie": "Close", "wolumen": "Volume",
}


def load_csv(path: str) -> pd.DataFrame:
    """Wczytuje OHLC z CSV (format ogólny, MetaTrader albo Stooq)."""
    df = pd.read_csv(path, sep=None, engine="python")  # wykrywa , ; lub tab
    rename = {}
    for col in df.columns:
        key = str(col).strip().strip("<>").lower()
        if key in _COLUMN_ALIASES:
            rename[col] = _COLUMN_ALIASES[key]
    df = df.rename(columns=rename)

    if "Date" not in df.columns:
        raise ValueError(f"Brak kolumny z datą w pliku {path}. Kolumny: {list(df.columns)}")
    if "Time" in df.columns:  # MetaTrader: osobno data i godzina
        df["Date"] = df["Date"].astype(str) + " " + df["Time"].astype(str)
        df = df.drop(columns="Time")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    return _clean_ohlc(df)


def load_yahoo(ticker: str, start: str | None, end: str | None, interval: str) -> pd.DataFrame:
    """Pobiera OHLC z Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Brak pakietu yfinance. Zainstaluj go: pip install yfinance  (albo użyj --csv)")

    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        sys.exit(f"Nie udało się pobrać danych dla {ticker}. Sprawdź ticker/połączenie albo użyj --csv.")
    if isinstance(df.columns, pd.MultiIndex):  # nowsze yfinance zwracają MultiIndex
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return _clean_ohlc(df)


def _clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"Open", "High", "Low", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"Brak kolumn: {sorted(missing)}")
    df = df[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")]
    # Odrzuć ewidentnie błędne świece (np. zerowe ceny z eksportu)
    df = df[(df > 0).all(axis=1)]
    return df


# --------------------------------------------------------------------------- #
# Wskaźnik SuperTrend
# --------------------------------------------------------------------------- #

def supertrend(df: pd.DataFrame, atr_period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """
    Zwraca kopię df z kolumnami:
      ATR, ST (linia SuperTrend), ST_dir (+1 trend wzrostowy, -1 spadkowy, 0 rozgrzewka).
    """
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(df)

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])

    # ATR Wildera (RMA), pierwsza wartość = średnia prosta z `atr_period` świec
    atr = np.full(n, np.nan)
    if n >= atr_period:
        atr[atr_period - 1] = tr[:atr_period].mean()
        for i in range(atr_period, n):
            atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    hl2 = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    st = np.full(n, np.nan)
    direction = np.zeros(n, dtype=int)

    start = atr_period - 1
    if n > start:
        upper[start] = basic_upper[start]
        lower[start] = basic_lower[start]
        direction[start] = 1 if close[start] >= hl2[start] else -1
        st[start] = lower[start] if direction[start] == 1 else upper[start]

        for i in range(start + 1, n):
            # Pasma "zaciskają się" w kierunku ceny, nigdy się nie cofają w trakcie trendu
            upper[i] = (basic_upper[i]
                        if basic_upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]
                        else upper[i - 1])
            lower[i] = (basic_lower[i]
                        if basic_lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]
                        else lower[i - 1])

            if direction[i - 1] == -1 and close[i] > upper[i]:
                direction[i] = 1
            elif direction[i - 1] == 1 and close[i] < lower[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]

            st[i] = lower[i] if direction[i] == 1 else upper[i]

    out = df.copy()
    out["ATR"] = atr
    out["ST"] = st
    out["ST_dir"] = direction
    return out


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #

@dataclass
class BacktestResult:
    data: pd.DataFrame        # świece + wskaźnik + pozycja + equity
    trades: pd.DataFrame      # lista transakcji
    stats: dict               # statystyki strategii
    bh_stats: dict            # statystyki buy & hold dla porównania


def run_backtest(df: pd.DataFrame, mode: str = "long-short", fee_bps: float = 2.0,
                 initial_capital: float = 10_000.0) -> BacktestResult:
    """
    df musi zawierać Open/High/Low/Close oraz ST_dir (wynik funkcji supertrend()).

    Symulacja jak na rachunku: przy każdym wejściu kupujemy/sprzedajemy tyle uncji,
    ile wynosi cały bieżący kapitał (bez dźwigni), i trzymamy tę liczbę uncji do wyjścia.
    Kapitał jest wyceniany na zamknięciu każdej świecy.
    """
    d = df.copy()
    o = d["Open"].to_numpy(dtype=float)
    c = d["Close"].to_numpy(dtype=float)
    n = len(d)

    target = d["ST_dir"].to_numpy(dtype=float)
    if mode == "long-only":
        target = np.where(target > 0, 1.0, 0.0)
    elif mode == "short-only":
        target = np.where(target < 0, -1.0, 0.0)
    elif mode != "long-short":
        raise ValueError("mode musi być: long-short, long-only albo short-only")

    # Pozycja po otwarciu świecy i = sygnał z zamknięcia świecy i-1 (brak look-ahead)
    pos = np.zeros(n)
    pos[1:] = target[:-1]

    fee = fee_bps / 10_000.0
    idx = d.index
    equity = np.empty(n)
    cash = float(initial_capital)    # kapitał zrealizowany
    units = 0.0                      # uncje (+ long, - short)
    entry_price = 0.0
    entry_i = 0
    start_equity = cash
    side = 0.0
    trades = []

    def close_trade(i_out: int, exit_price: float, still_open: bool, eq_after: float) -> None:
        trades.append(["LONG" if side > 0 else "SHORT", idx[entry_i], entry_price,
                       idx[i_out], exit_price, i_out - entry_i,
                       (eq_after / start_equity - 1.0) * 100.0, still_open])

    for i in range(n):
        if pos[i] != side:
            if side != 0:                                    # zamknięcie po cenie otwarcia
                cash += units * (o[i] - entry_price)
                cash -= abs(units) * o[i] * fee
                close_trade(i, o[i], False, cash)
                units = 0.0
            if pos[i] != 0:                                  # otwarcie nowej pozycji
                start_equity = cash
                cash -= cash * fee
                units = pos[i] * cash / o[i]
                entry_price, entry_i = o[i], i
            side = pos[i]
        equity[i] = cash + units * (c[i] - entry_price)

    if side != 0:                                            # pozycja otwarta na końcu danych
        close_trade(n - 1, c[-1], True, equity[-1])

    trades = pd.DataFrame(trades, columns=["Kierunek", "Wejście", "Cena wejścia", "Wyjście",
                                           "Cena wyjścia", "Świece", "Zwrot %", "Otwarta"])
    d["Position"] = pos
    d["Equity"] = equity
    d["BuyHold"] = initial_capital * c / o[0]

    stats = _compute_stats(d["Equity"], idx, trades, exposure=np.mean(pos != 0))
    bh_stats = _compute_stats(d["BuyHold"], idx, None, exposure=1.0)
    return BacktestResult(d, trades, stats, bh_stats)


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 24 * 3600)
    return (len(index) - 1) / years if years > 0 else 252.0


def _compute_stats(equity: pd.Series, index: pd.DatetimeIndex, trades: pd.DataFrame | None,
                   exposure: float) -> dict:
    eq = equity.to_numpy(dtype=float)
    rets = np.diff(eq) / eq[:-1]
    ppy = _periods_per_year(index)
    years = (index[-1] - index[0]).days / 365.25

    total = eq[-1] / eq[0] - 1.0
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1.0 if years > 0 and eq[-1] > 0 else np.nan
    vol = rets.std(ddof=1) * np.sqrt(ppy) if len(rets) > 1 else np.nan
    sharpe = rets.mean() / rets.std(ddof=1) * np.sqrt(ppy) if len(rets) > 1 and rets.std() > 0 else np.nan
    downside = rets[rets < 0]
    sortino = (rets.mean() / np.sqrt(np.mean(downside ** 2)) * np.sqrt(ppy)
               if len(downside) > 0 else np.nan)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 and not np.isnan(cagr) else np.nan

    s = {
        "Kapitał końcowy": eq[-1],
        "Zwrot całkowity %": total * 100,
        "CAGR %": cagr * 100,
        "Zmienność roczna %": vol * 100,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max drawdown %": max_dd * 100,
        "Calmar": calmar,
        "Czas w rynku %": exposure * 100,
    }
    if trades is not None:
        closed = trades[~trades["Otwarta"]] if len(trades) else trades
        r = closed["Zwrot %"] if len(closed) else pd.Series(dtype=float)
        wins, losses = r[r > 0], r[r <= 0]
        s.update({
            "Liczba transakcji": len(trades),
            "Skuteczność %": (len(wins) / len(r) * 100) if len(r) else np.nan,
            "Śr. zysk %": wins.mean() if len(wins) else np.nan,
            "Śr. strata %": losses.mean() if len(losses) else np.nan,
            "Profit factor": (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.nan,
            "Najlepsza %": r.max() if len(r) else np.nan,
            "Najgorsza %": r.min() if len(r) else np.nan,
            "Śr. długość (świece)": closed["Świece"].mean() if len(closed) else np.nan,
        })
    return s


# --------------------------------------------------------------------------- #
# Optymalizacja parametrów
# --------------------------------------------------------------------------- #

def optimize(df: pd.DataFrame, periods, multipliers, mode: str, fee_bps: float,
             metric: str, split: float | None, top: int = 10) -> tuple[pd.DataFrame, tuple]:
    """
    Siatka parametrów. Gdy podano split (np. 0.7), parametry dobierane są na pierwszych 70%
    danych (in-sample), a najlepszy zestaw jest sprawdzany na pozostałych 30% (out-of-sample).
    """
    cut = int(len(df) * split) if split else len(df)
    rows = []
    for p, m in itertools.product(periods, multipliers):
        ind = supertrend(df, p, m)                 # wskaźnik na całości -> brak luki na rozgrzewkę
        res = run_backtest(ind.iloc[:cut], mode, fee_bps)
        rows.append({"ATR": p, "Mnożnik": m, **{k: res.stats[k] for k in
                     ("CAGR %", "Sharpe", "Max drawdown %", "Calmar", "Profit factor",
                      "Liczba transakcji")}})
    table = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    best = (int(table.loc[0, "ATR"]), float(table.loc[0, "Mnożnik"]))
    print(f"\n=== Top {top} parametrów wg '{metric}'"
          f"{' (in-sample: ' + _range(df.iloc[:cut]) + ')' if split else ''} ===")
    print(table.head(top).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    return table, best


def _range(df: pd.DataFrame) -> str:
    return f"{df.index[0]:%Y-%m-%d} – {df.index[-1]:%Y-%m-%d}"


# --------------------------------------------------------------------------- #
# Raport i wykres
# --------------------------------------------------------------------------- #

def print_report(res: BacktestResult, title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"Okres: {_range(res.data)}  ({len(res.data)} świec)")
    keys = list(res.stats.keys())
    width = max(len(k) for k in keys) + 2
    print(f"{'':{width}}{'SuperTrend':>14}{'Buy & Hold':>14}")
    for k in keys:
        a = res.stats[k]
        b = res.bh_stats.get(k)
        fa, fb = _fmt(a), ("" if k not in res.bh_stats else _fmt(b))
        print(f"{k:<{width}}{fa:>14}{fb:>14}")


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{x:,d}"
    return f"{x:,.2f}"


def plot_results(res: BacktestResult, path: str, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("Brak matplotlib - pomijam wykres (pip install matplotlib).")
        return

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    up, down = "#008a17", "#ec4647"
    c_strat, c_bh = "#257de0", "#f47230"

    d = res.data
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 10), sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1], "hspace": 0.08})

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("white")
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.tick_params(colors=ink2, labelsize=9)

    # 1) Cena + SuperTrend
    ax1.plot(d.index, d["Close"], color=ink, linewidth=1.0, label="Cena zamknięcia")
    st_up = d["ST"].where(d["ST_dir"] == 1)
    st_dn = d["ST"].where(d["ST_dir"] == -1)
    ax1.plot(d.index, st_up, color=up, linewidth=2, label="SuperTrend – trend wzrostowy")
    ax1.plot(d.index, st_dn, color=down, linewidth=2, label="SuperTrend – trend spadkowy")
    t = res.trades
    if len(t):
        longs, shorts = t[t["Kierunek"] == "LONG"], t[t["Kierunek"] == "SHORT"]
        ax1.scatter(longs["Wejście"], longs["Cena wejścia"], marker="^", s=60, color=up,
                    edgecolor="white", linewidth=1.5, zorder=5, label="Wejście LONG")
        ax1.scatter(shorts["Wejście"], shorts["Cena wejścia"], marker="v", s=60, color=down,
                    edgecolor="white", linewidth=1.5, zorder=5, label="Wejście SHORT")
    ax1.set_ylabel("Cena (USD)", color=ink2)
    ax1.set_title(title, color=ink, fontsize=13, loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink2)

    # 2) Krzywa kapitału
    ax2.plot(d.index, d["Equity"], color=c_strat, linewidth=2, label="SuperTrend")
    ax2.plot(d.index, d["BuyHold"], color=c_bh, linewidth=2, label="Buy & Hold")
    ax2.set_ylabel("Kapitał", color=ink2)
    ax2.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink2)
    for series, color in ((d["Equity"], c_strat), (d["BuyHold"], c_bh)):
        ax2.annotate(f"{series.iloc[-1]:,.0f}", xy=(d.index[-1], series.iloc[-1]),
                     xytext=(6, 0), textcoords="offset points", va="center",
                     fontsize=9, color=ink2)

    # 3) Obsunięcie kapitału (drawdown)
    dd = (d["Equity"] / d["Equity"].cummax() - 1) * 100
    ax3.fill_between(d.index, dd, 0, color=c_strat, alpha=0.25, linewidth=0)
    ax3.plot(d.index, dd, color=c_strat, linewidth=1)
    ax3.set_ylabel("Drawdown %", color=ink2)
    ax3.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax3.xaxis.get_major_locator()))

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nWykres zapisany: {path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest SuperTrend na złocie",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_argument_group("dane")
    src.add_argument("--csv", help="plik CSV z danymi OHLC (zamiast Yahoo Finance)")
    src.add_argument("--ticker", default="GC=F", help="ticker Yahoo (GC=F futures, GLD ETF)")
    src.add_argument("--start", default=None,
                     help="data początkowa (dla Yahoo domyślnie 2010-01-01, dla CSV cały plik)")
    src.add_argument("--end", default=None, help="data końcowa")
    src.add_argument("--interval", default="1d",
                     help="interwał Yahoo: 1d, 1wk, 1h (1h tylko ~730 dni wstecz)")

    st = p.add_argument_group("strategia")
    st.add_argument("--atr-period", type=int, default=10, help="okres ATR")
    st.add_argument("--multiplier", type=float, default=3.0, help="mnożnik ATR")
    st.add_argument("--mode", choices=["long-short", "long-only", "short-only"],
                    default="long-short")
    st.add_argument("--fee-bps", type=float, default=2.0,
                    help="koszt za stronę w punktach bazowych (2 bps = 0.02%%)")
    st.add_argument("--capital", type=float, default=10_000.0, help="kapitał początkowy")

    opt = p.add_argument_group("optymalizacja")
    opt.add_argument("--optimize", action="store_true", help="przeszukaj siatkę parametrów")
    opt.add_argument("--periods", type=_ints, default=_ints("7,10,14,20,30"),
                     help="okresy ATR do sprawdzenia, po przecinku")
    opt.add_argument("--multipliers", type=_floats, default=_floats("1.5,2,2.5,3,3.5,4,5"),
                     help="mnożniki do sprawdzenia, po przecinku")
    opt.add_argument("--metric", default="Sharpe",
                     choices=["Sharpe", "CAGR %", "Calmar", "Profit factor"])
    opt.add_argument("--split", type=float, default=None,
                     help="część danych do optymalizacji, np. 0.7 (reszta = test out-of-sample)")

    out = p.add_argument_group("wyniki")
    out.add_argument("--plot", default=None, help="zapisz wykres PNG pod tą ścieżką")
    out.add_argument("--trades-csv", default=None, help="zapisz listę transakcji do CSV")
    out.add_argument("--show-trades", type=int, default=10, help="ile ostatnich transakcji wypisać")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)

    if a.csv:
        df = load_csv(a.csv)
        if a.start:
            df = df[df.index >= pd.Timestamp(a.start)]
        if a.end:
            df = df[df.index <= pd.Timestamp(a.end)]
        name = a.csv
    else:
        df = load_yahoo(a.ticker, a.start or "2010-01-01", a.end, a.interval)
        name = a.ticker

    if len(df) < max(a.atr_period, max(a.periods) if a.optimize else 0) + 2:
        sys.exit("Za mało danych do backtestu.")

    period, mult = a.atr_period, a.multiplier
    if a.optimize:
        _, (period, mult) = optimize(df, a.periods, a.multipliers, a.mode, a.fee_bps,
                                     a.metric, a.split)
        print(f"\nNajlepsze parametry: ATR={period}, mnożnik={mult}")

    ind = supertrend(df, period, mult)
    title = f"SuperTrend({period}, {mult:g}) – {name} – {a.mode}, koszt {a.fee_bps:g} bps/stronę"

    if a.optimize and a.split:
        cut = int(len(ind) * a.split)
        print_report(run_backtest(ind.iloc[:cut], a.mode, a.fee_bps, a.capital),
                     "IN-SAMPLE (dane użyte do optymalizacji)")
        res = run_backtest(ind.iloc[cut:], a.mode, a.fee_bps, a.capital)
        print_report(res, "OUT-OF-SAMPLE (dane niewidziane przez optymalizację)")
        title += " – out-of-sample"
    else:
        res = run_backtest(ind, a.mode, a.fee_bps, a.capital)
        print_report(res, title)

    if len(res.trades) and a.show_trades:
        print(f"\nOstatnie {min(a.show_trades, len(res.trades))} transakcji:")
        print(res.trades.tail(a.show_trades).to_string(
            index=False, float_format=lambda x: f"{x:,.2f}"))

    if a.trades_csv:
        res.trades.to_csv(a.trades_csv, index=False)
        print(f"\nTransakcje zapisane: {a.trades_csv}")
    if a.plot:
        plot_results(res, a.plot, title)


if __name__ == "__main__":
    main()
