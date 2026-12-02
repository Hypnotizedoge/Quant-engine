"""Data loader, local CSV cache, and point-in-time macro lag enforcement."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from data.providers import (
    PriceSeries,
    fetch_boc_valet_series,
    fetch_etf_prices,
    fetch_fred_series,
    fetch_yahoo_daily,
    generate_synthetic_regime_dataset,
    load_dotenv,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
CONFIG_PATH = ROOT_DIR / "config" / "universe.json"


def load_universe_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def get_all_tickers(cfg: dict) -> List[str]:
    tickers: List[str] = []
    for sleeve in cfg["sleeves"].values():
        for ticker in sleeve:
            if ticker not in tickers:
                tickers.append(ticker)
    return tickers


def _save_series_csv(path: Path, series: PriceSeries) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "value"])
        for date_str, val in sorted(series.items()):
            writer.writerow([date_str, val])


def _load_series_csv(path: Path) -> PriceSeries:
    series: PriceSeries = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            series[row["date"]] = float(row["value"])
    return series


def apply_publication_lag(series: PriceSeries, lag_days: int) -> PriceSeries:
    """Shift macro observation dates forward by publication_lag_days to prevent lookahead bias."""
    if lag_days <= 0:
        return dict(series)
    lagged: PriceSeries = {}
    for date_str, val in sorted(series.items()):
        known_date = (dt.date.fromisoformat(date_str) + dt.timedelta(days=lag_days)).isoformat()
        lagged[known_date] = val
    return lagged


def align_series_to_calendar(
    raw_series: PriceSeries,
    calendar_dates: List[str],
    forward_fill: bool = True,
) -> Dict[str, float]:
    """Align a series to a trading calendar using only observations available on or before each date."""
    sorted_items = sorted(raw_series.items())
    aligned: Dict[str, float] = {}
    ptr = 0
    last_val = None
    n = len(sorted_items)

    for d in calendar_dates:
        while ptr < n and sorted_items[ptr][0] <= d:
            last_val = sorted_items[ptr][1]
            ptr += 1
        if last_val is not None:
            if forward_fill or (ptr > 0 and sorted_items[ptr - 1][0] == d):
                aligned[d] = last_val
    return aligned


def load_market_and_macro_data(
    start: str = "2015-01-02",
    end: str | None = None,
    demo: bool = False,
    refresh: bool = False,
) -> Tuple[List[str], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, str]]:
    """Return (dates, aligned_prices, aligned_lagged_macro, source_map)."""
    end = end or dt.date.today().isoformat()
    load_dotenv()
    cfg = load_universe_config()
    tickers = get_all_tickers(cfg)
    macro_cfg = cfg["macro_series"]
    source_map: Dict[str, str] = {}

    if demo:
        raw_prices, raw_macro = generate_synthetic_regime_dataset(tickers, start=start, end=end)
        for t in tickers:
            source_map[t] = "synthetic_demo"
        for m in macro_cfg:
            source_map[m] = "synthetic_demo"
    else:
        raw_prices = {}
        raw_macro = {}
        for t in tickers:
            cache_file = CACHE_DIR / f"etf_{t}.csv"
            if cache_file.exists() and not refresh:
                raw_prices[t] = _load_series_csv(cache_file)
                source_map[t] = "cache"
            else:
                series, provider = fetch_etf_prices(t, start, end)
                _save_series_csv(cache_file, series)
                raw_prices[t] = series
                source_map[t] = provider

        fred_key = os.environ.get("FRED_API_KEY")
        effective_lags: Dict[str, int] = {}
        for m_id, meta in macro_cfg.items():
            cache_file = CACHE_DIR / f"macro_{m_id}.csv"
            effective_lags[m_id] = int(meta.get("publication_lag_days", 1))
            if cache_file.exists() and not refresh:
                raw_macro[m_id] = _load_series_csv(cache_file)
                source_map[m_id] = "cache"
            elif meta.get("source") == "YAHOO":
                series = {}
                try:
                    series = fetch_yahoo_daily(meta.get("yahoo_ticker", m_id), start, end)
                except Exception:
                    series = {}
                if series:
                    if meta.get("append_only") and cache_file.exists():
                        merged = _load_series_csv(cache_file)
                        merged.update(series)
                        series = merged
                    _save_series_csv(cache_file, series)
                    raw_macro[m_id] = series
                    source_map[m_id] = "yahoo"
                else:
                    # Safe fallback: FRED VIXCLS (enforcing 1d lag) or existing cache (never overwrite with empty CSV)
                    try:
                        fb = fetch_fred_series(m_id, start, end, api_key=fred_key)
                    except Exception:
                        fb = {}
                    if fb:
                        _save_series_csv(cache_file, fb)
                        raw_macro[m_id] = fb
                        source_map[m_id] = "fred_fallback"
                        effective_lags[m_id] = max(1, effective_lags[m_id])
                    elif cache_file.exists():
                        raw_macro[m_id] = _load_series_csv(cache_file)
                        source_map[m_id] = "cache_fallback"
                    else:
                        raw_macro[m_id] = {}
                        source_map[m_id] = "missing"
            elif meta.get("source") == "BOC":
                series = {}
                try:
                    series = fetch_boc_valet_series(meta.get("boc_code", m_id), start, end)
                except Exception:
                    series = {}
                if series:
                    _save_series_csv(cache_file, series)
                    raw_macro[m_id] = series
                    source_map[m_id] = "boc_valet"
                elif cache_file.exists():
                    raw_macro[m_id] = _load_series_csv(cache_file)
                    source_map[m_id] = "cache_fallback"
                else:
                    raw_macro[m_id] = {}
                    source_map[m_id] = "missing"
            else:
                series = fetch_fred_series(meta.get("fred_id", m_id), start, end, api_key=fred_key)
                if series:
                    _save_series_csv(cache_file, series)
                    raw_macro[m_id] = series
                    source_map[m_id] = "fred_api" if fred_key else "fred_csv"
                elif cache_file.exists():
                    raw_macro[m_id] = _load_series_csv(cache_file)
                    source_map[m_id] = "cache_fallback"
                else:
                    raw_macro[m_id] = {}
                    source_map[m_id] = "missing"

    # Build common trading calendar from SPY (or union of ETFs if SPY missing)
    calendar_dates = sorted(raw_prices.get("SPY") or next(iter(raw_prices.values())).keys())
    calendar_dates = [d for d in calendar_dates if start <= d <= end]

    aligned_prices: Dict[str, Dict[str, float]] = {}
    for t, series in raw_prices.items():
        aligned_prices[t] = align_series_to_calendar(series, calendar_dates, forward_fill=True)

    aligned_macro: Dict[str, Dict[str, float]] = {}
    for m_id, meta in macro_cfg.items():
        lag_d = effective_lags.get(m_id, int(meta.get("publication_lag_days", 1))) if not demo else int(meta.get("publication_lag_days", 1))
        lagged = apply_publication_lag(raw_macro[m_id], lag_d)
        aligned_macro[m_id] = align_series_to_calendar(lagged, calendar_dates, forward_fill=True)

    return calendar_dates, aligned_prices, aligned_macro, source_map
