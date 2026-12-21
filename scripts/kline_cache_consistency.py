#!/usr/bin/env python3
"""Full-pull vs incremental-cache consistency check.

Samples Binance + OKX, 15m/1h/4h/1d, and both short/long detectors.
Never writes repo state/ or pool files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest"
sys.path.insert(0, str(BT))

import kline_cache as KC  # noqa: E402
import scan_15m as SC  # noqa: E402
import scan_htf as HTF  # noqa: E402
import scan_ihs_long as SIL  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

SAMPLES = [
    ("binance", "BTCUSDT"),
    ("binance", "ETHUSDT"),
    ("binance", "FIGHTUSDT"),
    ("okx", "BTC-USDT-SWAP"),
    ("okx", "ETH-USDT-SWAP"),
    ("okx", "USELESS-USDT-SWAP"),
]
TFS = [
    ("15m", 800, "1h", 300),
    ("1h", 600, "4h", 300),
    ("4h", 500, "1d", 200),
]


def _fetch(exchange, symbol, interval, limit, live=False):
    if exchange == "okx":
        return KC.fetch_okx_closed(symbol, interval, limit, live=live)
    return KC.fetch_binance_closed(symbol, interval, limit, live=live)


def _same_bars(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    cols = ["open_time", "open", "high", "low", "close"]
    aa = a[cols].reset_index(drop=True)
    bb = b[cols].reset_index(drop=True)
    if not (aa["open_time"].astype("int64") == bb["open_time"].astype("int64")).all():
        return False
    for c in ("open", "high", "low", "close"):
        if not (aa[c].astype(float) - bb[c].astype(float)).abs().le(1e-10).all():
            return False
    return True


def _short_keys(exchange, symbol, tf, df, df_up):
    if tf == "15m":
        rows, _ = SC.scan_symbol(exchange, symbol, df, df_up, SC.now_utc())
    else:
        dfi = add_indicators(df)
        dupi = add_indicators(df_up) if df_up is not None and len(df_up) else None
        rows = HTF.live_rows(symbol, tf, dfi, dupi)
    return sorted((str(r.get("H_time")), str(r.get("status")), bool(r.get("nested_signal"))) for r in rows or [])


def _long_keys(df):
    dfi = df.copy()
    if "atr" not in dfi.columns and len(dfi) >= 2:
        from hs_backtest import atr
        dfi["atr"] = atr(dfi["high"].to_numpy(float), dfi["low"].to_numpy(float), dfi["close"].to_numpy(float), 14)
    rows = SIL.detect(dfi)
    return sorted((int(r.get("t") or -1), str(r.get("kind") or ""), str(r.get("status") or "")) for r in rows or [])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cache_dir = Path(tempfile.mkdtemp(prefix="kline_consistency_"))
    os.environ["HS_KLINE_CACHE"] = "1"
    os.environ["HS_KLINE_CACHE_DIR"] = str(cache_dir)
    KC.reset_runtime()

    report = {"samples": [], "ok": True, "full_seconds": 0.0, "incremental_seconds": 0.0}
    t_full = 0.0
    t_inc = 0.0
    for exchange, symbol in SAMPLES:
        for tf, limit, up, up_limit in TFS:
            item = {"exchange": exchange, "symbol": symbol, "tf": tf}
            try:
                t0 = time.monotonic()
                full = _fetch(exchange, symbol, tf, limit, live=True)
                full_up = _fetch(exchange, symbol, up, up_limit, live=True)
                t_full += time.monotonic() - t0

                # Seed cache with a truncated history, then incremental splice.
                if full is not None and len(full) > 5:
                    KC.save_cached(exchange, symbol, tf, full.iloc[:-2])
                if full_up is not None and len(full_up) > 5:
                    KC.save_cached(exchange, symbol, up, full_up.iloc[:-1])
                KC.reset_runtime()
                t1 = time.monotonic()
                inc = _fetch(exchange, symbol, tf, limit, live=False)
                inc_up = _fetch(exchange, symbol, up, up_limit, live=False)
                t_inc += time.monotonic() - t1

                bars_ok = _same_bars(full.tail(limit), inc.tail(limit)) and _same_bars(full_up.tail(up_limit), inc_up.tail(up_limit))
                short_full = _short_keys(exchange, symbol, tf, full, full_up)
                short_inc = _short_keys(exchange, symbol, tf, inc, inc_up)
                long_full = _long_keys(full)
                long_inc = _long_keys(inc)
                item.update({
                    "bars_ok": bars_ok,
                    "short_ok": short_full == short_inc,
                    "long_ok": long_full == long_inc,
                    "n_full": 0 if full is None else len(full),
                    "n_inc": 0 if inc is None else len(inc),
                    "short_full": short_full,
                    "short_inc": short_inc,
                    "long_full": long_full,
                    "long_inc": long_inc,
                })
                if not (bars_ok and item["short_ok"] and item["long_ok"]):
                    report["ok"] = False
            except Exception as e:  # noqa: BLE001
                item["error"] = f"{type(e).__name__}: {e}"
                report["ok"] = False
            report["samples"].append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)

    report["full_seconds"] = round(t_full, 2)
    report["incremental_seconds"] = round(t_inc, 2)
    report["cache_stats"] = KC.stats()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
