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
* Opcjonalnie stop loss i take profit (w % ceny, w ATR albo TP jako wielokrotność ryzyka).
  Po wyjściu z SL/TP strategia czeka na kolejną zmianę trendu SuperTrend.
* Opcjonalny filtr trendu EMA albo DEMA (np. 200): LONG tylko nad średnią, SHORT tylko pod.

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
    python backtest_supertrend.py --sl-atr 2 --tp-rr 2 --plot wynik.png
    python backtest_supertrend.py --sl-pct 1.5 --tp-pct 4 --mode long-only
    python backtest_supertrend.py --ema 200 --sl-atr 2 --tp-rr 2 --plot wynik.png
    python backtest_supertrend.py --ema 200 --leverage 5
    python backtest_supertrend.py --csv xauusd_m15.csv --atr-period 12 --ema 200 --ma-type dema --ma-source hl2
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


def load_yahoo(ticker: str, start: str | None, end: str | None, interval: str,
               period: str | None = None) -> pd.DataFrame:
    """Pobiera OHLC z Yahoo Finance (start/end albo `period`, np. "60d")."""
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Brak pakietu yfinance. Zainstaluj go: pip install yfinance  (albo użyj --csv)")

    if period:
        df = yf.download(ticker, period=period, interval=interval, auto_adjust=False,
                         progress=False)
    else:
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
    # Yahoo (zwłaszcza stare dane kontraktów) ma świece z High < Close albo Low > Open:
    # rozszerz High/Low tak, aby obejmowały Open i Close (ważne dla SL/TP)
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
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


def price_source(df: pd.DataFrame, source: str = "close") -> np.ndarray:
    """Źródło ceny jak w TradingView: close, open, hl2, hlc3, ohlc4."""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    sources = {"close": c, "open": o, "hl2": (h + l) / 2, "hlc3": (h + l + c) / 3,
               "ohlc4": (o + h + l + c) / 4}
    if source not in sources:
        raise ValueError(f"source musi być jednym z: {', '.join(sources)}")
    return sources[source]


def _ema_array(x: np.ndarray, period: int) -> np.ndarray:
    """EMA z rozgrzewką: pierwsza wartość = średnia prosta z `period` pierwszych liczb."""
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < period:
        return out
    s0 = valid[0]
    alpha = 2.0 / (period + 1)
    out[s0 + period - 1] = x[s0:s0 + period].mean()
    for i in range(s0 + period, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def add_ema(df: pd.DataFrame, period: int = 200, kind: str = "ema",
            source: str = "close") -> pd.DataFrame:
    """
    Dodaje kolumnę EMA = linia filtra trendu:
      kind="ema"  -> EMA(źródło, period)
      kind="dema" -> DEMA = 2*EMA - EMA(EMA)  (szybsza, mniej opóźniona)
    Wcześniej niż po rozgrzewce (EMA: period świec, DEMA: 2*period-1) wartość = NaN,
    więc filtr nie wpuszcza wtedy żadnych wejść.
    """
    src = price_source(df, source)
    e1 = _ema_array(src, period)
    if kind == "ema":
        ema = e1
    elif kind == "dema":
        ema = 2 * e1 - _ema_array(e1, period)
    else:
        raise ValueError("kind musi być 'ema' albo 'dema'")
    out = df.copy()
    out["EMA"] = ema
    return out


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #

@dataclass
class StopRules:
    """
    Stop loss i take profit liczone od ceny wejścia. Każde pole jest opcjonalne.
      sl_pct / tp_pct  - odległość w % ceny wejścia (np. 1.5 = 1,5%)
      sl_atr / tp_atr  - odległość jako wielokrotność ATR ze świecy sygnałowej
      tp_rr            - take profit jako wielokrotność odległości stop lossa (risk:reward)
    """
    sl_pct: float | None = None
    sl_atr: float | None = None
    tp_pct: float | None = None
    tp_atr: float | None = None
    tp_rr: float | None = None

    def __post_init__(self) -> None:
        if self.sl_pct is not None and self.sl_atr is not None:
            raise ValueError("Podaj tylko jeden stop loss: sl_pct albo sl_atr")
        if sum(x is not None for x in (self.tp_pct, self.tp_atr, self.tp_rr)) > 1:
            raise ValueError("Podaj tylko jeden take profit: tp_pct, tp_atr albo tp_rr")
        if self.tp_rr is not None and self.sl_pct is None and self.sl_atr is None:
            raise ValueError("tp_rr wymaga stop lossa (sl_pct albo sl_atr)")
        for name in ("sl_pct", "sl_atr", "tp_pct", "tp_atr", "tp_rr"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ValueError(f"{name} musi być dodatni")

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.sl_pct, self.sl_atr, self.tp_pct,
                                           self.tp_atr, self.tp_rr))

    def levels(self, side: float, entry: float, atr: float) -> tuple[float, float]:
        """Zwraca (poziom SL, poziom TP); NaN = brak danego zlecenia."""
        sl_dist = (entry * self.sl_pct / 100 if self.sl_pct is not None
                   else atr * self.sl_atr if self.sl_atr is not None else np.nan)
        tp_dist = (entry * self.tp_pct / 100 if self.tp_pct is not None
                   else atr * self.tp_atr if self.tp_atr is not None
                   else sl_dist * self.tp_rr if self.tp_rr is not None else np.nan)
        return entry - side * sl_dist, entry + side * tp_dist

    def describe(self) -> str:
        parts = []
        if self.sl_pct is not None:
            parts.append(f"SL {self.sl_pct:g}%")
        if self.sl_atr is not None:
            parts.append(f"SL {self.sl_atr:g}×ATR")
        if self.tp_pct is not None:
            parts.append(f"TP {self.tp_pct:g}%")
        if self.tp_atr is not None:
            parts.append(f"TP {self.tp_atr:g}×ATR")
        if self.tp_rr is not None:
            parts.append(f"TP {self.tp_rr:g}R")
        return ", ".join(parts)


@dataclass
class BacktestResult:
    data: pd.DataFrame        # świece + wskaźnik + pozycja + equity
    trades: pd.DataFrame      # lista transakcji
    stats: dict               # statystyki strategii
    bh_stats: dict            # statystyki buy & hold dla porównania


def run_backtest(df: pd.DataFrame, mode: str = "long-short", fee_bps: float = 2.0,
                 initial_capital: float = 10_000.0,
                 stops: StopRules | None = None, ema_filter: bool = False,
                 ema_exit: bool = False, leverage: float = 1.0,
                 stop_out: float = 50.0) -> BacktestResult:
    """
    df musi zawierać Open/High/Low/Close, ATR oraz ST_dir (wynik funkcji supertrend()).

    Symulacja jak na rachunku: przy każdym wejściu kupujemy/sprzedajemy tyle uncji,
    ile wynosi cały bieżący kapitał (bez dźwigni), i trzymamy tę liczbę uncji do wyjścia.
    Kapitał jest wyceniany na zamknięciu każdej świecy.

    Stop loss / take profit (jeśli ustawione):
      * poziomy liczone przy wejściu od ceny wejścia (ATR ze świecy sygnałowej),
      * sprawdzane w każdej świecy na podstawie High/Low, także w świecy wejścia,
      * luka cenowa za poziomem -> wykonanie po cenie otwarcia (realny poślizg),
      * SL i TP trafione w tej samej świecy -> przyjmujemy SL (wariant ostrożny),
      * po wyjściu z SL/TP czekamy na kolejną zmianę trendu SuperTrend
        (nie wchodzimy ponownie w tym samym trendzie).

    Filtr trendu EMA (ema_filter=True, wymaga kolumny EMA z add_ema()):
      * LONG tylko gdy Close > EMA, SHORT tylko gdy Close < EMA (na świecy sygnałowej),
      * gdy SuperTrend i EMA się nie zgadzają -> brak pozycji; wejście nastąpi, gdy
        cena przetnie EMA w kierunku trwającego trendu SuperTrend,
      * filtr blokuje tylko WEJŚCIA; otwarta pozycja trwa do zmiany SuperTrendu / SL / TP,
      * ema_exit=True: dodatkowo zamknij pozycję, gdy cena zamknie się po złej stronie EMA.

    Dźwignia (leverage > 1), jak na rachunku CFD:
      * wartość pozycji = dźwignia × kapitał, depozyt = cały kapitał,
      * koszt transakcyjny liczony od wartości pozycji (rośnie razem z dźwignią),
      * stop-out: broker zamyka pozycję, gdy kapitał spadnie do `stop_out`% depozytu
        (w UE dla klientów detalicznych 50%); przy 20× to ruch ceny o ~2,5% przeciwko nam,
      * luka cenowa za poziomem stop-outu -> zamknięcie po cenie otwarcia,
        ochrona przed ujemnym saldem: kapitał nie spada poniżej zera,
      * po stop-oucie (jak po SL) strategia czeka na kolejną zmianę trendu.
    """
    if mode not in ("long-short", "long-only", "short-only"):
        raise ValueError("mode musi być: long-short, long-only albo short-only")
    allowed = {"long-short": (1, -1), "long-only": (1,), "short-only": (-1,)}[mode]
    stops = stops or StopRules()

    d = df.copy()
    o = d["Open"].to_numpy(dtype=float)
    h = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    c = d["Close"].to_numpy(dtype=float)
    atr = d["ATR"].to_numpy(dtype=float)
    st_dir = d["ST_dir"].to_numpy(dtype=int)
    if ema_filter:
        if "EMA" not in d.columns:
            raise ValueError("ema_filter=True wymaga kolumny EMA (użyj add_ema())")
        ema = d["EMA"].to_numpy(dtype=float)
    n = len(d)

    fee = fee_bps / 10_000.0
    idx = d.index
    equity = np.empty(n)
    pos = np.zeros(n)                # pozycja po otwarciu świecy
    sl_line = np.full(n, np.nan)     # poziomy SL/TP do wykresu
    tp_line = np.full(n, np.nan)
    cash = float(initial_capital)    # kapitał zrealizowany
    units = 0.0                      # uncje (+ long, - short)
    entry_price = sl = tp = 0.0
    entry_i = 0
    start_equity = cash
    side = 0
    blocked = 0                      # kierunek trendu zablokowany po wyjściu z SL/TP
    trades = []
    if leverage <= 0:
        raise ValueError("leverage musi być dodatnia")
    levered = leverage > 1
    so = stop_out / 100.0
    liq = np.nan                     # cena stop-outu (tylko z dźwignią)

    def close_position(i_out: int, exit_price: float, reason: str) -> None:
        nonlocal cash, units, side
        cash += units * (exit_price - entry_price)
        cash -= abs(units) * exit_price * fee
        cash = max(cash, 0.0)                                # ochrona przed ujemnym saldem
        trades.append(["LONG" if side > 0 else "SHORT", idx[entry_i], entry_price,
                       idx[i_out], exit_price, i_out - entry_i,
                       (cash / start_equity - 1.0) * 100.0, reason, False])
        units, side = 0.0, 0

    for i in range(n):
        # 1) Sygnał z zamknięcia poprzedniej świecy -> zlecenie na otwarciu tej świecy
        want, exit_reason = 0, "Sygnał"
        if i > 0:
            sig = st_dir[i - 1]
            if blocked and sig != blocked:
                blocked = 0                                  # trend się zmienił -> odblokuj
            if ema_filter:                                   # NaN (rozgrzewka) -> False
                trend_ok = ((sig > 0 and c[i - 1] > ema[i - 1]) or
                            (sig < 0 and c[i - 1] < ema[i - 1]))
            else:
                trend_ok = True
            if sig in allowed and sig != blocked:
                if trend_ok or (side == sig and not ema_exit):
                    want = sig                               # nowe wejście albo trzymanie
                elif side == sig:
                    exit_reason = "EMA"                      # cena po złej stronie EMA
        if want != side:
            if side != 0:
                close_position(i, o[i], exit_reason)
            if want != 0 and cash > initial_capital * 1e-6:  # konto wyzerowane -> koniec
                start_equity = cash
                cash -= cash * fee * leverage
                units = want * leverage * cash / o[i]
                entry_price, entry_i, side = o[i], i, want
                sl, tp = stops.levels(side, entry_price, atr[i - 1])
                if levered:                                  # depozyt = cash
                    liq = entry_price - side * (1 - so) * cash / abs(units)
        pos[i] = side

        # 2) Stop loss / stop-out / take profit w trakcie świecy
        if side != 0 and (stops.active or levered):
            if stops.active:
                sl_line[i], tp_line[i] = sl, tp
            # poziom "przeciwko nam": SL albo stop-out brokera - ten, który cena trafi pierwszy
            adv, adv_reason = sl, "SL"
            if levered and (np.isnan(adv) or (side > 0 and liq > adv) or (side < 0 and liq < adv)):
                adv, adv_reason = liq, "Stop-out"
            exit_price, reason = None, None
            if side > 0:
                if not np.isnan(adv) and o[i] <= adv:
                    exit_price, reason = o[i], adv_reason    # luka poniżej stopa
                elif not np.isnan(tp) and o[i] >= tp:
                    exit_price, reason = o[i], "TP"          # luka powyżej TP
                elif not np.isnan(adv) and lo[i] <= adv:
                    exit_price, reason = adv, adv_reason
                elif not np.isnan(tp) and h[i] >= tp:
                    exit_price, reason = tp, "TP"
            else:
                if not np.isnan(adv) and o[i] >= adv:
                    exit_price, reason = o[i], adv_reason
                elif not np.isnan(tp) and o[i] <= tp:
                    exit_price, reason = o[i], "TP"
                elif not np.isnan(adv) and h[i] >= adv:
                    exit_price, reason = adv, adv_reason
                elif not np.isnan(tp) and lo[i] <= tp:
                    exit_price, reason = tp, "TP"
            if exit_price is not None:
                blocked = side
                close_position(i, exit_price, reason)

        equity[i] = cash + units * (c[i] - entry_price)

    if side != 0:                                            # pozycja otwarta na końcu danych
        trades.append(["LONG" if side > 0 else "SHORT", idx[entry_i], entry_price,
                       idx[-1], c[-1], n - 1 - entry_i,
                       (equity[-1] / start_equity - 1.0) * 100.0, "Otwarta", True])

    trades = pd.DataFrame(trades, columns=["Kierunek", "Wejście", "Cena wejścia", "Wyjście",
                                           "Cena wyjścia", "Świece", "Zwrot %", "Powód wyjścia",
                                           "Otwarta"])
    d["Position"] = pos
    d["SL"] = sl_line
    d["TP"] = tp_line
    d["Equity"] = equity
    d["BuyHold"] = initial_capital * c / o[0]

    stats = _compute_stats(d["Equity"], idx, trades, exposure=np.mean(pos != 0))
    if stops.active or ema_exit:
        reasons = trades["Powód wyjścia"]
        if stops.active:
            stats["Wyjścia przez SL"] = int((reasons == "SL").sum())
            stats["Wyjścia przez TP"] = int((reasons == "TP").sum())
        if ema_exit:
            stats["Wyjścia przez EMA"] = int((reasons == "EMA").sum())
        stats["Wyjścia przez sygnał"] = int((reasons == "Sygnał").sum())
    if levered:
        stats["Stop-outy (broker)"] = int((trades["Powód wyjścia"] == "Stop-out").sum())
    bh_stats = _compute_stats(d["BuyHold"], idx, None, exposure=1.0)
    return BacktestResult(d, trades, stats, bh_stats)


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 24 * 3600)
    return (len(index) - 1) / years if years > 0 else 252.0


def _compute_stats(equity: pd.Series, index: pd.DatetimeIndex, trades: pd.DataFrame | None,
                   exposure: float) -> dict:
    eq = equity.to_numpy(dtype=float)
    # po wyzerowaniu konta (dźwignia) zwroty = 0, żeby uniknąć dzielenia przez zero
    rets = np.divide(np.diff(eq), eq[:-1], out=np.zeros(len(eq) - 1), where=eq[:-1] > 0)
    ppy = _periods_per_year(index)
    years = (index[-1] - index[0]).days / 365.25

    total = eq[-1] / eq[0] - 1.0
    if eq[-1] <= 0:
        cagr = -1.0
    else:
        cagr = (eq[-1] / eq[0]) ** (1 / years) - 1.0 if years > 0 else np.nan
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

def optimize(df: pd.DataFrame, periods, multipliers, metric: str, split: float | None,
             first=None, top: int = 10, **bt_kwargs) -> tuple[pd.DataFrame, tuple]:
    """
    Siatka parametrów. Gdy podano split (np. 0.7), parametry dobierane są na pierwszych 70%
    danych (in-sample), a najlepszy zestaw jest sprawdzany na pozostałych 30% (out-of-sample).
    `first` = początek backtestu; wcześniejsze świece służą tylko do rozgrzania wskaźników.
    `bt_kwargs` = ustawienia przekazywane do run_backtest (mode, fee_bps, stops, ...).
    """
    base = _from(df, first)
    cut = int(len(base) * split) if split else len(base)
    rows = []
    for p, m in itertools.product(periods, multipliers):
        ind = _from(supertrend(df, p, m), first)   # wskaźnik na całości -> brak luki na rozgrzewkę
        res = run_backtest(ind.iloc[:cut], **bt_kwargs)
        rows.append({"ATR": p, "Mnożnik": m, **{k: res.stats[k] for k in
                     ("CAGR %", "Sharpe", "Max drawdown %", "Calmar", "Profit factor",
                      "Liczba transakcji")}})
    table = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    best = (int(table.loc[0, "ATR"]), float(table.loc[0, "Mnożnik"]))
    print(f"\n=== Top {top} parametrów wg '{metric}'"
          f"{' (in-sample: ' + _range(base.iloc[:cut]) + ')' if split else ''} ===")
    print(table.head(top).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    return table, best


def _from(df: pd.DataFrame, first) -> pd.DataFrame:
    return df[df.index >= first] if first is not None else df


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


def plot_results(res: BacktestResult, path: str, title: str, ma_label: str = "EMA") -> None:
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
    c_ema = "#6a4ce2"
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
    if "EMA" in d.columns:
        ax1.plot(d.index, d["EMA"], color=c_ema, linewidth=1.5, label=f"{ma_label} (filtr trendu)")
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
        sl_hits = t[t["Powód wyjścia"] == "SL"]
        tp_hits = t[t["Powód wyjścia"] == "TP"]
        if len(sl_hits):
            ax1.scatter(sl_hits["Wyjście"], sl_hits["Cena wyjścia"], marker="x", s=50,
                        color=ink, linewidth=1.5, zorder=6, label="Wyjście – stop loss")
        if len(tp_hits):
            ax1.scatter(tp_hits["Wyjście"], tp_hits["Cena wyjścia"], marker="o", s=50,
                        facecolor="white", edgecolor=ink, linewidth=1.5, zorder=6,
                        label="Wyjście – take profit")
    ax1.set_ylabel("Cena (USD)", color=ink2)
    # legenda nad wykresem, żeby nie zasłaniała ceny
    n_items = len(ax1.get_legend_handles_labels()[0])
    rows = -(-n_items // 4)
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9,
               labelcolor=ink2, ncol=min(4, n_items))
    ax1.set_title(title, color=ink, fontsize=13, loc="left", pad=10 + rows * 17)

    # 2) Krzywa kapitału
    ax2.plot(d.index, d["Equity"], color=c_strat, linewidth=2, label="SuperTrend")
    ax2.plot(d.index, d["BuyHold"], color=c_bh, linewidth=2, label="Buy & Hold")
    ax2.set_ylabel("Kapitał", color=ink2)
    ax2.legend(loc="best", frameon=False, fontsize=9, labelcolor=ink2)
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

# Przybliżona liczba dni kalendarzowych na świecę (do pobrania historii na rozgrzewkę)
_CAL_DAYS_PER_BAR = {"1d": 1.5, "5d": 7.5, "1wk": 7.5, "1mo": 31, "3mo": 92}
# Ile historii Yahoo udostępnia dla interwałów śróddziennych
_YAHOO_INTRADAY_MAX = {"1m": "7d", "2m": "60d", "5m": "60d", "15m": "60d", "30m": "60d",
                       "60m": "730d", "90m": "60d", "1h": "730d"}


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
                     help="interwał Yahoo: 1wk, 1d, 1h (ok. 2 lata wstecz), 15m (60 dni wstecz)")

    st = p.add_argument_group("strategia")
    st.add_argument("--atr-period", type=int, default=10, help="okres ATR")
    st.add_argument("--multiplier", type=float, default=3.0, help="mnożnik ATR")
    st.add_argument("--mode", choices=["long-short", "long-only", "short-only"],
                    default="long-short")
    st.add_argument("--fee-bps", type=float, default=2.0,
                    help="koszt za stronę w punktach bazowych (2 bps = 0.02%%)")
    st.add_argument("--capital", type=float, default=10_000.0, help="kapitał początkowy")

    flt = p.add_argument_group("filtr trendu (domyślnie wyłączony)")
    flt.add_argument("--ema", type=int, default=None,
                     help="filtr EMA, np. 200: LONG tylko nad EMA, SHORT tylko pod EMA")
    flt.add_argument("--ema-exit", action="store_true",
                     help="zamykaj pozycję, gdy cena zamknie się po złej stronie EMA")
    flt.add_argument("--ma-type", choices=["ema", "dema"], default="ema",
                     help="rodzaj średniej w filtrze: ema albo dema (podwójna EMA)")
    flt.add_argument("--ma-source", choices=["close", "hl2", "hlc3", "ohlc4"], default="close",
                     help="z jakiej ceny liczyć średnią (jak 'source' w TradingView)")

    lev = p.add_argument_group("dźwignia (domyślnie brak)")
    lev.add_argument("--leverage", type=float, default=1.0,
                     help="dźwignia, np. 20 = pozycja 20× większa niż kapitał")
    lev.add_argument("--stop-out", type=float, default=50.0,
                     help="poziom depozytu w %%, przy którym broker zamyka pozycję (UE: 50)")

    risk = p.add_argument_group("stop loss / take profit (od ceny wejścia, domyślnie wyłączone)")
    risk.add_argument("--sl-pct", type=float, default=None, help="stop loss w %% ceny, np. 1.5")
    risk.add_argument("--sl-atr", type=float, default=None,
                      help="stop loss jako wielokrotność ATR, np. 2")
    risk.add_argument("--tp-pct", type=float, default=None, help="take profit w %% ceny, np. 4")
    risk.add_argument("--tp-atr", type=float, default=None,
                      help="take profit jako wielokrotność ATR, np. 6")
    risk.add_argument("--tp-rr", type=float, default=None,
                      help="take profit jako wielokrotność ryzyka (odległości SL), np. 2 = 1:2")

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
    try:
        stops = StopRules(a.sl_pct, a.sl_atr, a.tp_pct, a.tp_atr, a.tp_rr)
    except ValueError as e:
        sys.exit(f"Błąd parametrów SL/TP: {e}")
    if a.ema_exit and not a.ema:
        sys.exit("--ema-exit wymaga --ema (np. --ema 200)")
    if a.ema is not None and a.ema < 2:
        sys.exit("--ema musi być >= 2")
    if a.leverage <= 0 or not 0 <= a.stop_out < 100:
        sys.exit("--leverage musi być > 0, a --stop-out w przedziale 0-100")

    # Wskaźniki liczymy także na świecach sprzed --start (rozgrzewka), a sam backtest
    # zaczyna się dokładnie od --start - tak samo dla strategii i dla Buy & Hold.
    ma_warmup = (a.ema or 0) * (2 if a.ma_type == "dema" else 1)
    warmup = max(ma_warmup, a.atr_period, max(a.periods) if a.optimize else 0)
    ma_label = f"{a.ma_type.upper()} {a.ema}" + (f" ({a.ma_source})" if a.ma_source != "close" else "")
    if a.csv:
        df = load_csv(a.csv)                                 # cały plik = maks. historia
        if a.end:
            df = df[df.index <= pd.Timestamp(a.end)]
        first = pd.Timestamp(a.start) if a.start else None
        name = a.csv
    elif a.interval in _YAHOO_INTRADAY_MAX:
        # Yahoo daje dane śróddzienne tylko z ostatnich dni -> pobierz maksimum,
        # pierwsze świece posłużą do rozgrzania wskaźników
        df = load_yahoo(a.ticker, None, None, a.interval, period=_YAHOO_INTRADAY_MAX[a.interval])
        if a.end:
            df = df[df.index <= pd.Timestamp(a.end)]
        first = pd.Timestamp(a.start) if a.start else None
        name = f"{a.ticker} {a.interval}"
    else:
        first = pd.Timestamp(a.start or "2010-01-01")
        days_per_bar = _CAL_DAYS_PER_BAR.get(a.interval, 0)
        dl_start = first - pd.Timedelta(days=int(warmup * days_per_bar * 1.2) + 1)
        df = load_yahoo(a.ticker, f"{dl_start:%Y-%m-%d}", a.end, a.interval)
        name = a.ticker

    if len(_from(df, first)) < 2 or len(df) <= warmup + 1:
        sys.exit(f"Za mało danych do backtestu ({len(df)} świec, rozgrzewka wskaźników: {warmup}).")
    if a.ema:
        df = add_ema(df, a.ema, a.ma_type, a.ma_source)
        cold = int(_from(df, first)["EMA"].isna().sum())
        if cold:
            print(f"Uwaga: za mało historii przed startem - {ma_label} jest gotowa dopiero "
                  f"po {cold} świecach backtestu (do tego czasu brak wejść).")
    bt = dict(mode=a.mode, fee_bps=a.fee_bps, initial_capital=a.capital, stops=stops,
              ema_filter=bool(a.ema), ema_exit=a.ema_exit, leverage=a.leverage,
              stop_out=a.stop_out)

    period, mult = a.atr_period, a.multiplier
    if a.optimize:
        _, (period, mult) = optimize(df, a.periods, a.multipliers, a.metric, a.split,
                                     first=first, **bt)
        print(f"\nNajlepsze parametry: ATR={period}, mnożnik={mult}")

    ind = _from(supertrend(df, period, mult), first)
    title = f"SuperTrend({period}, {mult:g}) – {name} – {a.mode}, koszt {a.fee_bps:g} bps/stronę"
    if a.ema:
        title += f" – filtr {ma_label}" + (" (+wyjście)" if a.ema_exit else "")
    if stops.active:
        title += f" – {stops.describe()}"
    if a.leverage != 1:
        title += f" – dźwignia {a.leverage:g}×"

    if a.optimize and a.split:
        cut = int(len(ind) * a.split)
        print_report(run_backtest(ind.iloc[:cut], **bt),
                     "IN-SAMPLE (dane użyte do optymalizacji)")
        res = run_backtest(ind.iloc[cut:], **bt)
        print_report(res, "OUT-OF-SAMPLE (dane niewidziane przez optymalizację)")
        title += " – out-of-sample"
    else:
        res = run_backtest(ind, **bt)
        print_report(res, title)

    if len(res.trades) and a.show_trades:
        print(f"\nOstatnie {min(a.show_trades, len(res.trades))} transakcji:")
        print(res.trades.tail(a.show_trades).to_string(
            index=False, float_format=lambda x: f"{x:,.2f}"))

    if a.trades_csv:
        res.trades.to_csv(a.trades_csv, index=False)
        print(f"\nTransakcje zapisane: {a.trades_csv}")
    if a.plot:
        plot_results(res, a.plot, title, ma_label.split(" (")[0] if a.ema else "EMA")


if __name__ == "__main__":
    main()
