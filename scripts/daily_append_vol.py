"""Daily append-only collector for Implied Volatility (VIXI, AXVI, VIX, GVZ, OVX, MOVE)
and 5-minute Intraday Realized Variance / Downside Semivariance (for live VRP).

Pure Python 3 stdlib (zero external pip dependencies). Designed to run locally or
via GitHub Actions (.github/workflows/daily_vol_append.yml) every trading day.

Usage:
  python scripts/daily_append_vol.py
  python scripts/daily_append_vol.py --import-investing path/to/vixi.csv --target VIXI
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"

# Implied Volatility series to append daily (Yahoo ticker -> cache filename key)
IV_SERIES: Dict[str, Tuple[str, str]] = {
    "VIXI": ("VIXI.TS", "5d"),     # S&P/TSX 60 VIX (Yahoo exposes latest daily close)
    "AXVI": ("^AXVI", "1mo"),      # S&P/ASX 200 VIX
    "VIXCLS": ("^VIX", "1mo"),     # CBOE S&P 500 VIX
    "GVZCLS": ("^GVZ", "1mo"),     # CBOE Gold ETF VIX
    "OVXCLS": ("^OVX", "1mo"),     # CBOE Crude Oil ETF VIX
    "MOVE": ("^MOVE", "1mo"),      # ICE BofA Treasury MOVE Index
}

# ETFs for 5-minute intraday Realized Variance & Downside Semivariance (for VRP)
RV5_TICKERS: Dict[str, str] = {
    "SPY": "SPY",
    "GLD": "GLD",
    "DBC": "DBC",
    "TLT": "TLT",
    "XIU_TO": "XIU.TO",  # iShares S&P/TSX 60 ETF
    "STW_AX": "STW.AX",  # SPDR S&P/ASX 200 ETF
}


def _http_get_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quant-tilt-agent/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_yahoo_daily_recent(ticker: str, rng: str = "1mo") -> Dict[str, float]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range={rng}&interval=1d"
    payload = _http_get_json(url)
    result = (payload.get("chart", {}).get("result") or [{}])[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    tz_offset = int(result.get("meta", {}).get("gmtoffset") or 0)

    out: Dict[str, float] = {}
    for ts, close in zip(timestamps, closes):
        if ts is None or close is None:
            continue
        val = float(close)
        if math.isnan(val) or math.isinf(val) or val <= 0:
            continue
        # Convert timestamp using exchange's local GMT offset so date matches exchange trading date
        local_dt = dt.datetime.fromtimestamp(ts + tz_offset, tz=dt.timezone.utc)
        out[local_dt.strftime("%Y-%m-%d")] = round(val, 4)
    return out


def fetch_yahoo_5m_rv(ticker: str, rng: str = "5d", min_bars: int = 20) -> Dict[str, Dict[str, float]]:
    """Compute daily 5-minute intraday realized variance and downside semivariance."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range={rng}&interval=5m"
    payload = _http_get_json(url)
    result = (payload.get("chart", {}).get("result") or [{}])[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    tz_offset = int(result.get("meta", {}).get("gmtoffset") or 0)

    by_day: Dict[str, List[float]] = {}
    for ts, close in zip(timestamps, closes):
        if ts is None or close is None:
            continue
        val = float(close)
        if math.isnan(val) or math.isinf(val) or val <= 0:
            continue
        local_dt = dt.datetime.fromtimestamp(ts + tz_offset, tz=dt.timezone.utc)
        by_day.setdefault(local_dt.strftime("%Y-%m-%d"), []).append(val)

    out: Dict[str, Dict[str, float]] = {}
    for d_str, px in sorted(by_day.items()):
        if len(px) < min_bars:
            continue
        rv_sum = 0.0
        rsv_down = 0.0
        for a, b in zip(px[:-1], px[1:]):
            r = math.log(b / a)
            rv_sum += r * r
            if r < 0.0:
                rsv_down += r * r
        ann_vol_pct = math.sqrt(max(0.0, rv_sum) * 252.0) * 100.0
        out[d_str] = {
            "rv5_intraday": round(rv_sum, 8),
            "rsv5_down": round(rsv_down, 8),
            "rv5_ann_pct": round(ann_vol_pct, 3),
            "n_bars": len(px),
        }
    return out


def merge_simple_csv(path: Path, new_rows: Dict[str, float]) -> Tuple[int, int]:
    """Append-only merge into a date,value CSV. Never deletes existing history."""
    existing: Dict[str, float] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("date") and row.get("value"):
                    existing[row["date"].strip()] = float(row["value"])
    before = len(existing)
    for d, v in new_rows.items():
        if d not in existing:
            existing[d] = v
    added = len(existing) - before
    if added > 0 or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "value"])
            for d, v in sorted(existing.items()):
                w.writerow([d, v])
    return before, added


def merge_rv_csv(path: Path, new_rows: Dict[str, Dict[str, float]]) -> Tuple[int, int]:
    """Append-only merge into a date,rv5_intraday,rsv5_down,rv5_ann_pct,n_bars CSV."""
    cols = ["date", "rv5_intraday", "rsv5_down", "rv5_ann_pct", "n_bars"]
    existing: Dict[str, Dict[str, object]] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("date"):
                    existing[row["date"].strip()] = row
    before = len(existing)
    for d, vals in new_rows.items():
        # Update only if new date OR we got more complete bars for today
        prev_bars = int(float(existing[d]["n_bars"])) if d in existing else -1
        if d not in existing or int(vals["n_bars"]) > prev_bars:
            existing[d] = {"date": d, **vals}
    added = len(existing) - before
    if new_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for d in sorted(existing.keys()):
                w.writerow(existing[d])
    return before, added


def parse_investing_csv(csv_path: Path) -> Dict[str, float]:
    """Parse Investing.com historical CSV ('Date','Price',...) into ISO date -> float."""
    parsed: Dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_d = (row.get("Date") or "").strip().strip('"')
            raw_p = (row.get("Price") or "").strip().strip('"').replace(",", "")
            if not raw_d or not raw_p:
                continue
            d_iso = None
            for fmt in ("%m/%d/%Y", "%b %d, %Y", "%Y-%m-%d", "%d/%m/%Y"):
                try:
                    d_iso = dt.datetime.strptime(raw_d, fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            if d_iso:
                try:
                    parsed[d_iso] = float(raw_p)
                except ValueError:
                    pass
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily append-only IV & 5m RV collector")
    parser.add_argument("--import-investing", type=str, default=None, help="Path to Investing.com CSV to import")
    parser.add_argument("--target", type=str, default=None, help="Target cache key (e.g. VIXI or AXVI)")
    parser.add_argument("--out-dir", type=str, default=str(CACHE_DIR), help="Output cache directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.import_investing:
        if not args.target:
            raise SystemExit("Please specify --target (e.g., --target VIXI or --target AXVI)")
        rows = parse_investing_csv(Path(args.import_investing))
        before, added = merge_simple_csv(out_dir / f"macro_{args.target}.csv", rows)
        print(f"[IMPORT] {args.target}: parsed={len(rows)}, existed={before}, added={added}")
        return

    print("=== 1. APPENDING DAILY IMPLIED VOLATILITY ===")
    for key, (ticker, rng) in IV_SERIES.items():
        try:
            rows = fetch_yahoo_daily_recent(ticker, rng=rng)
            before, added = merge_simple_csv(out_dir / f"macro_{key}.csv", rows)
            latest_d = max(rows.keys()) if rows else "NONE"
            latest_v = rows.get(latest_d, "NA")
            print(f"  {key:8s} ({ticker:7s}): fetched={len(rows):2d} | added={added:2d} | total={before + added:5d} | latest={latest_d} ({latest_v})")
        except Exception as exc:
            print(f"  {key:8s} ({ticker:7s}): ERROR {exc}")

    print("\n=== 2. APPENDING DAILY 5-MIN INTRADAY REALIZED VARIANCE ===")
    for key, ticker in RV5_TICKERS.items():
        try:
            rows = fetch_yahoo_5m_rv(ticker, rng="5d")
            before, added = merge_rv_csv(out_dir / f"rv5_{key}.csv", rows)
            latest_d = max(rows.keys()) if rows else "NONE"
            latest_v = rows[latest_d]["rv5_ann_pct"] if latest_d in rows else "NA"
            print(f"  {key:8s} ({ticker:7s}): days={len(rows):2d} | added={added:2d} | total={before + added:5d} | latest={latest_d} (ann_rv={latest_v}%)")
        except Exception as exc:
            print(f"  {key:8s} ({ticker:7s}): ERROR {exc}")


if __name__ == "__main__":
    main()
