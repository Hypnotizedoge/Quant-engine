"""Pluggable market data and macro providers.

Priority for ETFs/equities:
  1. Polygon.io (POLYGON_API_KEY)
  2. Tiingo (TIINGO_API_KEY)
  3. Alpha Vantage (ALPHAVANTAGE_API_KEY)
  4. Stooq public CSV fallback

Priority for macro series:
  1. FRED API (FRED_API_KEY)
  2. FRED public CSV endpoint fallback

Also includes a deterministic synthetic multi-asset regime generator so the
pipeline can be tested offline without API keys.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import random
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PriceSeries = Dict[str, float]  # ISO date "YYYY-MM-DD" -> adjusted close or level


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Minimal .env parser (avoids third-party python-dotenv dependency)."""
    path = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _http_get_text(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "quant-tilt-agent/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_polygon_daily(ticker: str, start: str, end: str, api_key: str) -> PriceSeries:
    """Fetch split- and dividend-adjusted daily bars from Polygon.io."""
    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{urllib.parse.quote(ticker)}/range/1/day/"
        f"{start}/{end}?adjusted=true&sort=asc&limit=50000&apiKey={urllib.parse.quote(api_key)}"
    )
    payload = json.loads(_http_get_text(url))
    results = payload.get("results") or []
    series: PriceSeries = {}
    for row in results:
        ts_ms = row.get("t")
        close = row.get("c")
        if ts_ms is not None and close is not None:
            date_str = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            series[date_str] = float(close)
    return series


def fetch_tiingo_daily(ticker: str, start: str, end: str, api_key: str) -> PriceSeries:
    """Fetch total-return adjusted daily closes from Tiingo."""
    url = (
        f"https://api.tiingo.com/tiingo/daily/{urllib.parse.quote(ticker)}/prices"
        f"?startDate={start}&endDate={end}&token={urllib.parse.quote(api_key)}"
    )
    rows = json.loads(_http_get_text(url, headers={"Content-Type": "application/json"}))
    series: PriceSeries = {}
    for row in rows:
        date_str = str(row.get("date", ""))[:10]
        adj_close = row.get("adjClose") or row.get("close")
        if date_str and adj_close is not None:
            series[date_str] = float(adj_close)
    return series


def fetch_alphavantage_daily(ticker: str, start: str, end: str, api_key: str) -> PriceSeries:
    """Fetch daily adjusted closes from Alpha Vantage."""
    url = (
        "https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={urllib.parse.quote(ticker)}&outputsize=full&apikey={urllib.parse.quote(api_key)}"
    )
    payload = json.loads(_http_get_text(url))
    ts = payload.get("Time Series (Daily)") or {}
    series: PriceSeries = {}
    for date_str, vals in ts.items():
        if start <= date_str <= end:
            adj = vals.get("5. adjusted close") or vals.get("4. close")
            if adj is not None:
                series[date_str] = float(adj)
    return dict(sorted(series.items()))



def fetch_yahoo_daily(ticker: str, start: str, end: str) -> PriceSeries:
    """Free fallback: Yahoo Finance v8 chart JSON (adjusted close, no API key needed)."""
    p1 = int(dt.datetime.fromisoformat(start + "T00:00:00+00:00").timestamp())
    p2 = int(dt.datetime.fromisoformat(end + "T23:59:59+00:00").timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div,splits"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }
    payload = json.loads(_http_get_text(url, headers=headers))
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return {}
    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    adj_list = (indicators.get("adjclose") or [{}])[0].get("adjclose")
    close_list = (indicators.get("quote") or [{}])[0].get("close") or []
    vals = adj_list if adj_list else close_list

    series: PriceSeries = {}
    for ts, val in zip(timestamps, vals):
        if ts is None or val is None:
            continue
        date_str = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        if start <= date_str <= end:
            series[date_str] = float(val)
    return dict(sorted(series.items()))



def fetch_stooq_daily(ticker: str, start: str, end: str) -> PriceSeries:
    """Free fallback: Stooq US ETF daily CSV."""
    symbol = f"{ticker.lower()}.us"
    url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(symbol)}&i=d"
    text = _http_get_text(url)
    reader = csv.DictReader(io.StringIO(text))
    series: PriceSeries = {}
    for row in reader:
        date_str = (row.get("Date") or "").strip()
        close = row.get("Close")
        if date_str and close and start <= date_str <= end:
            try:
                series[date_str] = float(close)
            except ValueError:
                continue
    return dict(sorted(series.items()))



def fetch_fred_series(series_id: str, start: str, end: str, api_key: Optional[str] = None) -> PriceSeries:
    """Fetch macro series from FRED API (if key provided) or public FRED CSV."""
    if api_key:
        url = (
            "https://api.stlouisfed.org/fred/series/observations"
            f"?series_id={urllib.parse.quote(series_id)}&observation_start={start}"
            f"&observation_end={end}&api_key={urllib.parse.quote(api_key)}&file_type=json"
        )
        payload = json.loads(_http_get_text(url))
        series: PriceSeries = {}
        for obs in payload.get("observations") or []:
            val = obs.get("value")
            date_str = obs.get("date")
            if date_str and val not in (None, "."):
                series[date_str] = float(val)
        return dict(sorted(series.items()))


    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(series_id)}"
    text = _http_get_text(url)
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # header
    series = {}
    for row in reader:
        if len(row) < 2:
            continue
        date_str, val = row[0].strip(), row[1].strip()
        if val not in ("", ".") and start <= date_str <= end:
            try:
                series[date_str] = float(val)
            except ValueError:
                continue
    return dict(sorted(series.items()))



def fetch_boc_valet_series(series_code: str, start: str, end: str) -> PriceSeries:
    """Fetch official Canadian macro/yield series from Bank of Canada Valet API (no API key)."""
    url = f"https://www.bankofcanada.ca/valet/observations/{urllib.parse.quote(series_code)}/json?start_date={start}"
    payload = json.loads(_http_get_text(url))
    series: PriceSeries = {}
    for obs in payload.get("observations") or []:
        date_str = obs.get("d")
        val = (obs.get(series_code) or {}).get("v")
        if date_str and val is not None and str(val).strip() != "" and start <= date_str <= end:
            try:
                series[date_str] = float(val)
            except ValueError:
                continue
    return dict(sorted(series.items()))


def fetch_etf_prices(ticker: str, start: str, end: str) -> Tuple[PriceSeries, str]:
    """Fetch daily adjusted prices using the highest-priority configured provider."""
    load_dotenv()
    providers = [
        ("polygon", os.environ.get("POLYGON_API_KEY"), fetch_polygon_daily),
        ("tiingo", os.environ.get("TIINGO_API_KEY"), fetch_tiingo_daily),
        ("alphavantage", os.environ.get("ALPHAVANTAGE_API_KEY"), fetch_alphavantage_daily),
    ]
    errors: List[str] = []
    for name, key, fn in providers:
        if not key:
            continue
        try:
            data = fn(ticker, start, end, key)
            if data:
                return data, name
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    for free_name, free_fn in (("yahoo", fetch_yahoo_daily), ("stooq", fetch_stooq_daily)):
        try:
            data = free_fn(ticker, start, end)
            if data:
                return data, free_name
            errors.append(f"{free_name}: returned empty series")
        except Exception as exc:
            errors.append(f"{free_name}: {exc}")

    raise RuntimeError(f"Failed to fetch {ticker}: {'; '.join(errors)}")


def generate_synthetic_regime_dataset(
    tickers: List[str],
    start: str = "2015-01-02",
    end: str = "2026-10-30",
    seed: int = 42,
) -> Tuple[Dict[str, PriceSeries], Dict[str, PriceSeries]]:
    """Generate a realistic multi-asset + macro dataset across 4 macro regimes.

    Useful for offline testing, unit tests, and verifying signal/backtest logic
    before connecting live paid API keys.
    """
    rng = random.Random(seed)
    d0 = dt.date.fromisoformat(start)
    d1 = dt.date.fromisoformat(end)

    dates: List[str] = []
    cur = d0
    while cur <= d1:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += dt.timedelta(days=1)

    # 4 regimes cycling with realistic persistence (~9-18 months each):
    # 0: Goldilocks (growth up, inflation low)
    # 1: Reflation / Inflation Shock (growth mixed, inflation high -> commodities/gold/value win, long bonds hurt)
    # 2: Risk-Off / Deflationary Recession (equities & credit down, Treasuries & gold up, VIX & HY OAS spike)
    # 3: Recovery / Early Cycle (small caps, EM, credit, value rally, curve steepens)
    regime_schedule = [0, 0, 1, 2, 3, 0, 1, 1, 2, 3, 0, 3]
    block_len = max(1, len(dates) // len(regime_schedule))

    # Annualized drift & vol per asset per regime
    asset_params: Dict[str, Dict[int, Tuple[float, float]]] = {
        "SPY":  {0: (0.14, 0.13), 1: (0.04, 0.17), 2: (-0.22, 0.28), 3: (0.20, 0.16)},
        "QQQ":  {0: (0.20, 0.17), 1: (-0.04, 0.23), 2: (-0.24, 0.30), 3: (0.18, 0.20)},
        "IWM":  {0: (0.12, 0.18), 1: (0.05, 0.21), 2: (-0.28, 0.32), 3: (0.26, 0.21)},
        "EFA":  {0: (0.10, 0.15), 1: (0.06, 0.18), 2: (-0.24, 0.28), 3: (0.19, 0.17)},
        "EEM":  {0: (0.11, 0.19), 1: (0.09, 0.22), 2: (-0.28, 0.31), 3: (0.24, 0.22)},
        "VLUE": {0: (0.10, 0.15), 1: (0.12, 0.17), 2: (-0.24, 0.27), 3: (0.24, 0.18)},
        "MTUM": {0: (0.18, 0.16), 1: (0.06, 0.19), 2: (-0.18, 0.25), 3: (0.16, 0.17)},
        "QUAL": {0: (0.15, 0.13), 1: (0.05, 0.16), 2: (-0.14, 0.22), 3: (0.17, 0.15)},
        "USMV": {0: (0.10, 0.10), 1: (0.04, 0.12), 2: (-0.09, 0.17), 3: (0.11, 0.11)},
        "IEF":  {0: (0.04, 0.06), 1: (-0.07, 0.09), 2: (0.11, 0.08), 3: (0.02, 0.06)},
        "TLT":  {0: (0.05, 0.13), 1: (-0.18, 0.18), 2: (0.22, 0.17), 3: (-0.02, 0.14)},
        "SHY":  {0: (0.025, 0.015), 1: (0.04, 0.02), 2: (0.03, 0.015), 3: (0.02, 0.015)},
        "HYG":  {0: (0.08, 0.07), 1: (0.01, 0.09), 2: (-0.15, 0.16), 3: (0.13, 0.08)},
        "LQD":  {0: (0.06, 0.06), 1: (-0.06, 0.09), 2: (0.02, 0.10), 3: (0.07, 0.07)},
        "GLD":  {0: (0.05, 0.13), 1: (0.16, 0.15), 2: (0.10, 0.16), 3: (0.04, 0.13)},
        "DBC":  {0: (0.02, 0.16), 1: (0.22, 0.20), 2: (-0.18, 0.24), 3: (0.12, 0.17)},
    }

    prices: Dict[str, PriceSeries] = {t: {} for t in tickers}
    levels: Dict[str, float] = {t: 100.0 for t in tickers}

    macro: Dict[str, PriceSeries] = {
        "T10Y2Y": {},
        "BAMLH0A0HYM2": {},
        "VIXCLS": {},
        "CPIAUCSL": {},
        "DTWEXBGS": {},
    }
    cpi_level = 240.0
    dxy_level = 100.0

    for idx, date_str in enumerate(dates):
        regime = regime_schedule[min(idx // block_len, len(regime_schedule) - 1)]
        common_equity_shock = rng.gauss(0.0, 1.0)
        common_rate_shock = rng.gauss(0.0, 1.0)

        for t in tickers:
            mu, vol = asset_params.get(t, {0: (0.08, 0.15), 1: (0.03, 0.16), 2: (-0.10, 0.20), 3: (0.12, 0.16)})[regime]
            # Blend common factor + idiosyncratic shock
            if t in ("IEF", "TLT", "SHY"):
                z = 0.7 * common_rate_shock + 0.714 * rng.gauss(0.0, 1.0)
            elif t in ("GLD", "DBC"):
                z = 0.25 * common_equity_shock + 0.968 * rng.gauss(0.0, 1.0)
            else:
                z = 0.75 * common_equity_shock + 0.661 * rng.gauss(0.0, 1.0)

            daily_ret = (mu / 252.0) + (vol / math.sqrt(252.0)) * z
            levels[t] *= math.exp(daily_ret)
            prices[t][date_str] = round(levels[t], 4)

        # Macro state aligned to regime
        curve_target = {0: 1.1, 1: -0.35, 2: -0.5, 3: 1.6}[regime]
        hy_oas_target = {0: 3.4, 1: 4.5, 2: 7.2, 3: 3.8}[regime]
        vix_target = {0: 14.5, 1: 21.0, 2: 33.0, 3: 17.5}[regime]
        cpi_ann = {0: 0.020, 1: 0.062, 2: 0.012, 3: 0.026}[regime]
        dxy_drift = {0: 0.0, 1: 0.05, 2: 0.08, 3: -0.06}[regime]

        cpi_level *= math.exp(cpi_ann / 252.0)
        dxy_level *= math.exp(dxy_drift / 252.0 + rng.gauss(0.0, 0.003))

        macro["T10Y2Y"][date_str] = round(curve_target + rng.gauss(0.0, 0.12), 3)
        macro["BAMLH0A0HYM2"][date_str] = round(max(2.0, hy_oas_target + rng.gauss(0.0, 0.25)), 3)
        macro["VIXCLS"][date_str] = round(max(10.0, vix_target + rng.gauss(0.0, 1.8)), 2)
        macro["CPIAUCSL"][date_str] = round(cpi_level, 3)
        macro["DTWEXBGS"][date_str] = round(dxy_level, 3)

    return prices, macro
