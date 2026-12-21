#!/usr/bin/env python3
"""Pool anomaly filter: kick thin / pump-dump / idiosyncratic extreme contracts.

Derived from:
- 三栋 2026-12-11 t513: kick 冲高回落、盘面小、波动不正常、小资金可撬动；不足100不硬凑
- lesson AEON: head bar abs-range ~15.6x prior-20 median, vol ~196x
- t513 plan: exclude market-wide bars; absolute volume floor alone not authorized
- Dry-run 2026-12-16: soft thin_q1+mild removed (mis-kicked FF/CKB); single AEON-class
  bar on top-quartile volume alone does not kick (needs count>=2 or q<=3)

Does NOT change stop/TP/RR/no-chase. Does NOT expand pool past current top-100.
Already-pushed / watchlist tracking continues outside this module (watchlist != pool).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

LOOKBACK_BARS = 20
RANGE_EXTREME = 15.0
VOL_EXTREME = 20.0
RANGE_SPIKE = 12.0
SPIKE_COUNT_KICK = 3
PUMP_RANGE = 8.0
PUMP_RETRACE = 0.80
PUMP_WITHIN = 4
PUMP_COUNT_KICK = 3
FLAT_COUNT_KICK = 2
MARKET_WIDE_RANGE = 8.0
MARKET_WIDE_FRAC = 0.20
# Re-evaluate anomaly at most this often (pool volume rank may refresh more often).
ANOMALY_CACHE_MAX_AGE_SEC = 6 * 3600

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent


def anomaly_cache_path(exchange: str) -> Path:
    """Resolve the 6h anomaly-filter cache file.

    When HS_KLINE_CACHE_DIR is set, persist under <cache>/anomaly/ so GitHub
    Actions restore/save of data/kline_cache reuses the cache across chained
    scans. Relative HS_KLINE_CACHE_DIR values resolve against the repo root,
    matching kline_cache.cache_dir(). Unset or empty falls back to
    backtest/scan_out/.
    """
    name = f"anomaly_cache_{exchange}.json"
    raw = os.environ.get("HS_KLINE_CACHE_DIR", "").strip()
    if not raw:
        return _HERE / "scan_out" / name
    base = Path(raw)
    if not base.is_absolute():
        base = _ROOT / base
    return (base / "anomaly" / name).resolve()


@dataclass
class AnomalyStats:
    symbol: str
    quote_volume_24h: float
    max_range_mult: float
    max_range_mult_idio: float
    aeon_class_count: int
    spike12_idio_count: int
    pump_dump_count: int
    flat_or_zero_count: int
    vol_quartile: int
    kick: bool
    reasons: list[str]


def _series_range(h: np.ndarray, l: np.ndarray) -> np.ndarray:
    return np.maximum(h - l, 0.0)


def bar_multiples(df: pd.DataFrame, lookback: int = LOOKBACK_BARS) -> tuple[np.ndarray, np.ndarray]:
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    rng = _series_range(h, l)
    n = len(df)
    r_mult = np.full(n, np.nan)
    v_mult = np.full(n, np.nan)
    for i in range(lookback, n):
        med_r = np.median(rng[i - lookback:i])
        med_v = np.median(v[i - lookback:i])
        r_mult[i] = (rng[i] / med_r) if med_r > 0 else np.nan
        v_mult[i] = (v[i] / med_v) if med_v > 0 else np.nan
    return r_mult, v_mult


def _ts_ms(t) -> int:
    try:
        return int(pd.Timestamp(t).timestamp() * 1000)
    except Exception:
        return int(t)


def market_wide_timestamps(
    by_symbol: dict[str, pd.DataFrame],
    range_thr: float = MARKET_WIDE_RANGE,
    frac: float = MARKET_WIDE_FRAC,
) -> set[int]:
    counts: dict[int, int] = {}
    totals: dict[int, int] = {}
    for df in by_symbol.values():
        if df is None or df.empty or len(df) <= LOOKBACK_BARS:
            continue
        r_mult, _ = bar_multiples(df)
        times = df["open_time"].to_numpy()
        for i, t in enumerate(times):
            if i < LOOKBACK_BARS:
                continue
            key = _ts_ms(t)
            totals[key] = totals.get(key, 0) + 1
            rm = r_mult[i]
            if rm == rm and rm >= range_thr:
                counts[key] = counts.get(key, 0) + 1
    wide: set[int] = set()
    for t, tot in totals.items():
        if tot > 0 and counts.get(t, 0) / tot >= frac:
            wide.add(t)
    return wide


def pump_dump_indices(df: pd.DataFrame, r_mult: np.ndarray, wide: set[int]) -> list[int]:
    h = df["high"].to_numpy(dtype=float)
    o = df["open"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    times = df["open_time"].to_numpy()
    out: list[int] = []
    n = len(df)
    for i in range(LOOKBACK_BARS, n - 1):
        rm = r_mult[i]
        if not (rm == rm and rm >= PUMP_RANGE):
            continue
        if _ts_ms(times[i]) in wide:
            continue
        if c[i] < o[i] and (h[i] - o[i]) < 0.5 * max(h[i] - lows[i], 1e-12):
            continue
        up = h[i] - o[i]
        if up <= 0:
            continue
        end = min(n, i + 1 + PUMP_WITHIN)
        for j in range(i + 1, end):
            if (h[i] - c[j]) / up >= PUMP_RETRACE:
                out.append(i)
                break
    return out


def volume_quartiles(vols: dict[str, float]) -> dict[str, int]:
    items = sorted(vols.items(), key=lambda x: x[1])
    n = len(items)
    out: dict[str, int] = {}
    if n == 0:
        return out
    for i, (sym, _) in enumerate(items):
        q = int(i * 4 / n) + 1
        out[sym] = min(4, max(1, q))
    return out


def decide_kick(
    *,
    aeon_class_count: int,
    spike12_idio_count: int,
    pump_dump_count: int,
    flat_or_zero_count: int,
    vol_quartile: int,
) -> tuple[bool, list[str]]:
    """Refined kick rules (no absolute volume floor; no soft thin-only)."""
    reasons: list[str] = []
    # AEON-class: one extreme idiosyncratic bar kicks unless symbol is top-quartile volume
    # (liquid single-bar news); two or more always kick.
    if aeon_class_count >= 2 or (aeon_class_count >= 1 and vol_quartile <= 3):
        reasons.append(f"aeon_class_idio x{aeon_class_count} (q={vol_quartile})")
    if spike12_idio_count >= SPIKE_COUNT_KICK:
        reasons.append(f"idio_spike12 x{spike12_idio_count}>={SPIKE_COUNT_KICK}")
    if pump_dump_count >= PUMP_COUNT_KICK:
        reasons.append(f"pump_dump x{pump_dump_count}>={PUMP_COUNT_KICK}")
    if flat_or_zero_count >= FLAT_COUNT_KICK:
        reasons.append(f"flat_or_zero x{flat_or_zero_count}>={FLAT_COUNT_KICK}")
    return bool(reasons), reasons


def evaluate_symbol(
    symbol: str,
    df: pd.DataFrame,
    quote_volume_24h: float,
    wide: set[int],
    vol_quartile: int,
) -> AnomalyStats:
    if df is None or df.empty or len(df) <= LOOKBACK_BARS + 5:
        return AnomalyStats(
            symbol=symbol,
            quote_volume_24h=quote_volume_24h,
            max_range_mult=0.0,
            max_range_mult_idio=0.0,
            aeon_class_count=0,
            spike12_idio_count=0,
            pump_dump_count=0,
            flat_or_zero_count=0,
            vol_quartile=vol_quartile,
            kick=False,
            reasons=["insufficient_bars"],
        )
    r_mult, v_mult = bar_multiples(df)
    times = df["open_time"].to_numpy()
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)

    aeon = 0
    spike12 = 0
    flat = 0
    max_r = 0.0
    max_r_idio = 0.0
    for i in range(LOOKBACK_BARS, len(df)):
        rm = r_mult[i]
        vm = v_mult[i]
        if rm == rm:
            max_r = max(max_r, float(rm))
        tms = _ts_ms(times[i])
        idio = tms not in wide
        if rm == rm and idio:
            max_r_idio = max(max_r_idio, float(rm))
            if rm >= RANGE_EXTREME and vm == vm and vm >= VOL_EXTREME:
                aeon += 1
            if rm >= RANGE_SPIKE:
                spike12 += 1
        if idio and (v[i] <= 0 or h[i] <= l[i]):
            flat += 1

    pumps = pump_dump_indices(df, r_mult, wide)
    kick, reasons = decide_kick(
        aeon_class_count=aeon,
        spike12_idio_count=spike12,
        pump_dump_count=len(pumps),
        flat_or_zero_count=flat,
        vol_quartile=vol_quartile,
    )
    return AnomalyStats(
        symbol=symbol,
        quote_volume_24h=quote_volume_24h,
        max_range_mult=max_r,
        max_range_mult_idio=max_r_idio,
        aeon_class_count=aeon,
        spike12_idio_count=spike12,
        pump_dump_count=len(pumps),
        flat_or_zero_count=flat,
        vol_quartile=vol_quartile,
        kick=kick,
        reasons=reasons,
    )


def filter_pool_symbols(
    frames: dict[str, pd.DataFrame],
    volumes: dict[str, float],
) -> tuple[list[str], list[AnomalyStats], set[int]]:
    wide = market_wide_timestamps(frames)
    qmap = volume_quartiles(volumes)
    ordered = sorted(volumes.keys(), key=lambda s: volumes[s], reverse=True)
    stats: list[AnomalyStats] = []
    kept: list[str] = []
    for sym in ordered:
        st = evaluate_symbol(
            sym,
            frames.get(sym) if frames else pd.DataFrame(),
            volumes.get(sym, 0.0),
            wide,
            qmap.get(sym, 2),
        )
        stats.append(st)
        if not st.kick:
            kept.append(sym)
    return kept, stats, wide


def stats_to_rows(stats: Iterable[AnomalyStats]) -> list[dict]:
    return [asdict(s) for s in stats]


def _load_cache(path: Path, max_age: float) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        asof = float(data.get("asof_unix") or 0)
        if asof <= 0 or (time.time() - asof) > max_age:
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def apply_anomaly_to_top_n(
    *,
    exchange: str,
    ordered_symbols: list[str],
    volumes: dict[str, float],
    fetch_fn: Callable[[str], pd.DataFrame],
    cache_path: Path,
    max_age: float = ANOMALY_CACHE_MAX_AGE_SEC,
    log=print,
) -> tuple[list[str], list[dict], dict]:
    """Filter within already-ranked top-N; do not backfill. Uses disk cache.

    fetch_fn(symbol) -> DataFrame with open_time, open, high, low, close, volume.
    """
    cache = _load_cache(cache_path, max_age)
    cached_decisions = {}
    if cache and cache.get("exchange") == exchange:
        for row in cache.get("stats") or []:
            if isinstance(row, dict) and row.get("symbol"):
                cached_decisions[str(row["symbol"])] = row

    need = [s for s in ordered_symbols if s not in cached_decisions]
    frames: dict[str, pd.DataFrame] = {}
    if need:
        log(f"anomaly filter {exchange}: fetch {len(need)}/{len(ordered_symbols)} symbols")
        for i, sym in enumerate(need):
            try:
                frames[sym] = fetch_fn(sym)
            except Exception as e:  # noqa: BLE001
                log(f"anomaly fetch fail {exchange}:{sym}: {type(e).__name__}: {e}")
                frames[sym] = pd.DataFrame()
            if (i + 1) % 25 == 0:
                log(f"anomaly filter {exchange}: fetched {i+1}/{len(need)}")
        # evaluate only need, but market-wide needs all frames we have
        # merge cached: for market-wide we only use freshly fetched — acceptable
        sub_vol = {s: volumes.get(s, 0.0) for s in need}
        _kept, new_stats, _wide = filter_pool_symbols(frames, sub_vol)
        for st in new_stats:
            cached_decisions[st.symbol] = asdict(st)
    else:
        log(f"anomaly filter {exchange}: cache hit for all {len(ordered_symbols)}")

    # Recompute quartiles on full top-N volumes (stable within this build)
    qmap = volume_quartiles({s: volumes.get(s, 0.0) for s in ordered_symbols})
    kept: list[str] = []
    kicked_rows: list[dict] = []
    all_stats: list[dict] = []
    for sym in ordered_symbols:
        row = dict(cached_decisions.get(sym) or {})
        if not row:
            row = {
                "symbol": sym,
                "quote_volume_24h": volumes.get(sym, 0.0),
                "max_range_mult": 0.0,
                "max_range_mult_idio": 0.0,
                "aeon_class_count": 0,
                "spike12_idio_count": 0,
                "pump_dump_count": 0,
                "flat_or_zero_count": 0,
                "vol_quartile": qmap.get(sym, 2),
                "kick": False,
                "reasons": ["no_decision"],
            }
        # refresh quartile + kick with current top-N quartiles
        row["vol_quartile"] = qmap.get(sym, row.get("vol_quartile") or 2)
        row["quote_volume_24h"] = volumes.get(sym, float(row.get("quote_volume_24h") or 0))
        kick, reasons = decide_kick(
            aeon_class_count=int(row.get("aeon_class_count") or 0),
            spike12_idio_count=int(row.get("spike12_idio_count") or 0),
            pump_dump_count=int(row.get("pump_dump_count") or 0),
            flat_or_zero_count=int(row.get("flat_or_zero_count") or 0),
            vol_quartile=int(row["vol_quartile"]),
        )
        row["kick"] = kick
        row["reasons"] = reasons
        all_stats.append(row)
        if kick:
            kicked_rows.append(row)
        else:
            kept.append(sym)

    payload = {
        "asof_unix": time.time(),
        "asof_shanghai": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
        "exchange": exchange,
        "n_in": len(ordered_symbols),
        "n_kept": len(kept),
        "n_kicked": len(kicked_rows),
        "stats": all_stats,
        "kicked": [
            {"symbol": r["symbol"], "reasons": r["reasons"], "quote_volume_24h": r["quote_volume_24h"]}
            for r in kicked_rows
        ],
        "rules": {
            "RANGE_EXTREME": RANGE_EXTREME,
            "VOL_EXTREME": VOL_EXTREME,
            "RANGE_SPIKE": RANGE_SPIKE,
            "SPIKE_COUNT_KICK": SPIKE_COUNT_KICK,
            "PUMP_COUNT_KICK": PUMP_COUNT_KICK,
            "FLAT_COUNT_KICK": FLAT_COUNT_KICK,
            "MARKET_WIDE_FRAC": MARKET_WIDE_FRAC,
            "no_backfill": True,
            "no_absolute_volume_floor": True,
            "aeon_single_bar_skips_top_quartile_volume": True,
            "cache_max_age_sec": max_age,
        },
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except OSError as e:
        log(f"anomaly cache write failed: {e}")
    return kept, kicked_rows, payload
