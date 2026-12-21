"""Re-fetch live closed klines and re-check scan candidates before ticket/notify/chart.

Incremental cache is screening-only. Any neck-break / valid-break / stage candidate
must be recomputed on a fresh live pull, then redrawn, before it is registered.
Trading rules themselves are not changed: the same scan functions are reused.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def _sig_key(sig: dict) -> tuple:
    return (
        str(sig.get("exchange") or "binance"),
        str(sig.get("symbol") or ""),
        str(sig.get("timeframe") or "15m"),
        str(sig.get("H_time") or ""),
        str(sig.get("status") or ""),
        bool(sig.get("nested_signal")),
    )


def _live_binance(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    import kline_cache as KC
    return KC.fetch_binance_closed(symbol, interval, limit, live=True)


def _live_okx(inst_id: str, interval: str, limit: int) -> pd.DataFrame:
    import kline_cache as KC
    return KC.fetch_okx_closed(inst_id, interval, limit, live=True)


def live_frames(exchange: str, symbol: str, tf: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    tf = str(tf or "15m").lower()
    if tf.startswith("nested-"):
        tf = tf[len("nested-"):]
    if tf == "15m":
        lim, up, up_lim = 800, "1h", 300
    elif tf == "1h":
        lim, up, up_lim = 600, "4h", 300
    elif tf == "4h":
        lim, up, up_lim = 500, "1d", 200
    else:
        raise ValueError(f"unsupported tf {tf}")
    if exchange == "okx":
        df = _live_okx(symbol, tf, lim)
        df_up = _live_okx(symbol, up, up_lim)
    else:
        df = _live_binance(symbol, tf, lim)
        df_up = _live_binance(symbol, up, up_lim)
    return df, df_up


def _redraw_short(sig: dict, df: pd.DataFrame, *, log=print) -> None:
    import scan_15m as SC
    from hs_backtest import add_indicators

    dfi = add_indicators(df) if "atr" not in df.columns else df
    chart = sig.get("chart")
    path = Path(chart) if chart else None
    if path is None:
        tf = str(sig.get("timeframe") or "15m")
        prefix = "okx_" if sig.get("exchange") == "okx" else ""
        path = HERE / "scan_out" / f"{prefix}{sig.get('symbol')}_live.png"
        if tf in ("1h", "4h"):
            path = HERE / "scan_out" / "htf" / tf / f"{prefix}{sig.get('symbol')}_live.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    SC.plot_setup(dfi, sig, path, title_extra=str(sig.get("tier_cn") or ""),
                  tf_label={"15m": "15m", "1h": "1H", "4h": "4H"}.get(str(sig.get("timeframe") or "15m"), "15m"))
    sig["chart"] = str(path)
    try:
        sig["chart_spec"] = SC.chart_spec(dfi, sig, str(sig.get("timeframe") or "15m"))
    except Exception as e:  # noqa: BLE001
        sig["chart_spec"] = None
        sig["chart_spec_error"] = f"{type(e).__name__}: {e}"
        sig["live_verified"] = False
        log(
            f"live-verify short chart_spec failed {sig.get('exchange')}:{sig.get('symbol')} "
            f"{sig.get('timeframe')}: {type(e).__name__}: {e}"
        )
        raise
    sig["live_verified"] = True


def verify_short_candidates(signals: list[dict], *, log=print) -> list[dict]:
    """Keep only short-side candidates that still exist on a live recompute."""
    import scan_15m as SC
    import scan_htf as HTF
    from hs_backtest import add_indicators

    kept = []
    cache: dict[tuple, tuple] = {}
    now = SC.now_utc()
    for sig in signals or []:
        if not isinstance(sig, dict):
            continue
        exchange = str(sig.get("exchange") or "binance")
        symbol = str(sig.get("symbol") or "")
        tf = str(sig.get("timeframe") or "15m")
        base_tf = tf[len("nested-"):] if tf.startswith("nested-") else tf
        key = (exchange, symbol, base_tf)
        try:
            if key not in cache:
                df, df_up = live_frames(exchange, symbol, base_tf)
                cache[key] = (df, df_up)
            df, df_up = cache[key]
            if df is None or len(df) < 120:
                log(f"live-verify drop {exchange}:{symbol} {tf}: short live history")
                continue
            if base_tf == "15m":
                found, dfi = SC.scan_symbol(exchange, symbol, df, df_up, now)
            else:
                dfi = add_indicators(df)
                dupi = add_indicators(df_up) if df_up is not None and len(df_up) else None
                found = HTF.live_rows(symbol, base_tf, dfi, dupi)
            match = None
            want = _sig_key(sig)
            for row in found or []:
                row = dict(row)
                row.setdefault("exchange", exchange)
                row.setdefault("symbol", symbol)
                row.setdefault("timeframe", tf if sig.get("nested_signal") else base_tf)
                if _sig_key(row) == want or (
                    str(row.get("H_time") or "") == str(sig.get("H_time") or "")
                    and str(row.get("status") or "") == str(sig.get("status") or "")
                    and bool(row.get("nested_signal")) == bool(sig.get("nested_signal"))
                ):
                    match = row
                    break
            if match is None:
                log(f"live-verify drop {exchange}:{symbol} {tf} {sig.get('status')} {sig.get('H_time')}")
                continue
            merged = dict(sig)
            merged.update({k: match[k] for k in match if k not in ("chart",)})
            _redraw_short(merged, df, log=log)
            if merged.get("live_verified") is not True or not merged.get("chart_spec"):
                log(
                    f"live-verify drop {exchange}:{symbol} {tf}: short redraw/chart_spec incomplete"
                )
                continue
            kept.append(merged)
        except Exception as e:  # noqa: BLE001
            log(f"live-verify error {exchange}:{symbol} {tf}: {type(e).__name__}: {e}")
            continue
    return kept


def verify_ihs_candidates(signals: list[dict], *, log=print) -> list[dict]:
    import scan_ihs_long as SIL
    import ihs_long_notify_path as IHS

    kept = []
    cache: dict[tuple, pd.DataFrame] = {}
    for sig in signals or []:
        if not isinstance(sig, dict):
            continue
        exchange = str(sig.get("exchange") or "binance")
        symbol = str(sig.get("symbol") or "")
        tf = str(sig.get("timeframe") or "15m")
        key = (exchange, symbol, tf)
        try:
            if key not in cache:
                df, _up = live_frames(exchange, symbol, tf)
                cache[key] = IHS._ensure_closed_bars(df, IHS._tf_cfg(tf)["bar"])
            df = cache[key]
            if df is None or len(df) < 120:
                log(f"live-verify drop ihs {exchange}:{symbol} {tf}: short live history")
                continue
            rows = SIL.detect(df, max_age_bars=IHS._tf_cfg(tf)["fresh_bars"])
            match = None
            for row in rows or []:
                mapped = IHS.ihs_row_to_signal(row, df, exchange=exchange, symbol=symbol, timeframe=tf)
                if str(mapped.get("H_time") or "") == str(sig.get("H_time") or "") and str(mapped.get("status") or "") == str(sig.get("status") or ""):
                    match = mapped
                    break
            if match is None:
                log(f"live-verify drop ihs {exchange}:{symbol} {tf} {sig.get('status')} {sig.get('H_time')}")
                continue
            merged = dict(sig)
            merged.update(match)
            try:
                from render_ihs_long_chart import plot_ihs_long
                import chart_payload_spec as CPS
                chart_dir = HERE / "scan_out" / "charts"
                chart_dir.mkdir(parents=True, exist_ok=True)
                cpath = plot_ihs_long(df, merged, chart_dir / f"{exchange}_{symbol}_{tf}_ihs.png",
                                      tf_label=IHS._tf_cfg(tf)["label"])
                merged["chart"] = str(cpath)
                spec = CPS.build_compact_spec(
                    df, merged, tf, side="long",
                    tf_label=IHS._tf_cfg(tf)["label"],
                )
                CPS.put_front(merged, "chart_spec", spec)
            except Exception as e:  # noqa: BLE001
                log(f"live-verify ihs redraw failed {symbol}: {type(e).__name__}: {e}")
                continue
            merged["live_verified"] = True
            kept.append(merged)
        except Exception as e:  # noqa: BLE001
            log(f"live-verify ihs error {exchange}:{symbol} {tf}: {type(e).__name__}: {e}")
            continue
    return kept
