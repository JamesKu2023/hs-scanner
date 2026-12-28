"""T-33 倒头肩（IHS）做多通知「短路径」桥接 — 切产包草稿（未 apply 到生产）。

Planned production location: /workspace/trading/backtest/ihs_long_notify_path.py  (new file)

Called by scan_runner.run_once AFTER the short 15m / nested / 1H / 4H parts, inside the
runner lock. It only ADDS a separate long-side payload:

  * pool      : same core_pool.json (Binance) + cached okx_pool.json (read-only; never
                rebuilds or writes the pools, unlike okx_market.load_okx_pool)
  * data      : same closed-15m fetchers as scan_15m (binance_data / okx_market), unclosed
                bar dropped; ATR14 from production hs_backtest.atr (same as scan_15m
                add_indicators)
  * detect    : candidate scan_ihs_long.detect (first-break lock, far/stale exclusion,
                five-wave annotation as of break bar t) — unchanged
  * gate      : candidate ihs_notify_gate.filter_ihs_neck_break_notify_rows +
                may_enter_ihs_neck_break_notify_review — unchanged. 观望 / far /
                hard_fail / 夹角出带 are never sent. 五浪未完成与计数差异只标注。
  * payload   : own payload (side=long, pattern=ihs, tier=ihs_long). Does NOT go through
                scan_runner.summarize / build_payload / apply_notify_presentation, because
                those contain short-side presentation (stop > entry > t1 official RR,
                "现价已低于官方入场，不要市价追空").
  * night     : quiet / night = existing scan_runner.is_quiet_hours (00:00–08:59 Beijing).
                No new night mechanism.
  * dedupe    : own ledger scan_out/ihs_long_notify_state.json + explicit signal_id with
                "ihs-long" prefix, so it never collides with short H rows and never touches
                pushed_state.json or notify_runtime/delivery.sqlite.
  * dry_run   : builds the payload and writes it to <out_dir>/ihs_long_dry_run_payload.json
                (default out_dir = a temp dir); never POSTs, never writes production
                scan_out, never touches the dedupe ledger.
  * kill      : file backtest/ihs_long_notify_disabled  or  env IHS_LONG_NOTIFY=0 -> skip.

Does not place orders. 只通知，不下单。测试通过不是盈利验证。
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent              # .../backtest
ROOT = HERE.parent                                  # .../trading
RESEARCH = ROOT / "research"
# Only APPEND production paths (never re-order sys.path), so the short-side import
# resolution inside scan_runner is untouched.
# The candidate IHS modules re-order sys.path on import (insert their dirs at front).
# Snapshot and restore sys.path around the import so the host process (scan_runner)
# keeps exactly its previous import search order.
_SAVED_SYS_PATH = list(sys.path)
try:
    _extra = [HERE, RESEARCH]
    if HERE.name == "patches" and (HERE.parent / "backtest").is_dir():
        # Draft location inside the candidate (patches/): also see candidate backtest/.
        _extra.append(HERE.parent / "backtest")
    for _p in _extra:
        if str(_p) not in sys.path:
            sys.path.append(str(_p))
    import scan_ihs_long as SIL  # noqa: E402
    import ihs_notify_gate as IG  # noqa: E402
    from hs_backtest import atr as _atr14  # noqa: E402
finally:
    sys.path[:] = _SAVED_SYS_PATH

TZ = ZoneInfo("Asia/Shanghai")
BAR_15 = pd.Timedelta(minutes=15)
BAR_1H = pd.Timedelta(hours=1)
KLINE_LIMIT_15M = 800           # same as scan_15m.KLINE_LIMIT_15M
ENTRY_FRESH_BARS = SIL.ENTRY_FRESH_BARS  # 24
# t505 隔离：读本候选 pools/；不写生产池
if "candidates" in HERE.parts:
    CORE_POOL_PATH = ROOT / "pools" / "core_pool.json"
    OKX_POOL_PATH = ROOT / "pools" / "okx_pool.json"
else:
    CORE_POOL_PATH = ROOT / "core_pool.json"
    OKX_POOL_PATH = ROOT / "okx_pool.json"
OUT_DIR = HERE / "scan_out"
SIGNALS_OUT = OUT_DIR / "ihs_long_signals.json"
STATE_PATH = OUT_DIR / "ihs_long_notify_state.json"
KILL_FLAG = HERE / "ihs_long_notify_disabled"
STATE_KEEP_DAYS = 14
TIER_IHS_LONG = "ihs_long"
TIER_CN = "15m·倒头肩做多·未验证"
SIDE_CN = "做多"
PATTERN_CN = "倒头肩（头肩底）"
EXCHANGE_CN = {"binance": "币安", "okx": "欧易"}
IHS_NOTIFY_STATUSES = ("可入场", "已破位·等回踩")   # subset of short NECK_BREAK_NOTIFY_STATUSES
OKX_MAX_CONSEC_FAIL = 5

TF_CONFIG = {
    "15m": {
        "tf": "15m",
        "label": "15m",
        "tier_cn": "15m·倒头肩做多·未验证",
        "bar": BAR_15,
        "okx_bar": "15m",
        "limit": KLINE_LIMIT_15M,
        "up_tf": "1h",
        "up_bar": BAR_1H,
        "fresh_bars": ENTRY_FRESH_BARS,
        "valid_bars": ENTRY_FRESH_BARS,
        "valid_extra_bars": 2,
        "signals_rel": "ihs_long_signals.json",
        "cache_name": "_cycle_bars_cache.pkl",
    },
    "1h": {
        "tf": "1h",
        "label": "1H",
        "tier_cn": "1H·倒头肩做多·未验证",
        "bar": pd.Timedelta(hours=1),
        "okx_bar": "1H",
        "limit": 600,
        "up_tf": "4h",
        "up_bar": pd.Timedelta(hours=4),
        "fresh_bars": 2,
        "valid_bars": 3,
        "valid_extra_bars": 1,
        "signals_rel": "htf/1h/ihs_long_signals.json",
        "cache_name": "_htf_cycle_bars_cache.pkl",
    },
    "4h": {
        "tf": "4h",
        "label": "4H",
        "tier_cn": "4H·倒头肩做多·未验证",
        "bar": pd.Timedelta(hours=4),
        "okx_bar": "4H",
        "limit": 500,
        "up_tf": "1d",
        "up_bar": pd.Timedelta(days=1),
        "fresh_bars": 1,
        "valid_bars": 2,
        "valid_extra_bars": 1,
        "signals_rel": "htf/4h/ihs_long_signals.json",
        "cache_name": "_htf_cycle_bars_cache.pkl",
    },
}


def _tf_cfg(timeframe: str | None) -> dict:
    tf = str(timeframe or "15m").strip().lower()
    if tf not in TF_CONFIG:
        raise ValueError(f"unsupported ihs-long timeframe: {timeframe!r}")
    return TF_CONFIG[tf]


def _noop_log(msg: str) -> None:
    print(msg, flush=True)


def enabled() -> bool:
    if os.environ.get("IHS_LONG_NOTIFY", "").strip().lower() in ("0", "false", "off", "no"):
        return False
    return not KILL_FLAG.exists()


def _now_sh() -> datetime:
    return datetime.now(TZ)


def _to_sh(ts) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")


def _fmt(x, nd=6) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    s = f"{v:.{nd}g}"
    return s


# --------------------------------------------------------------------------- pools (read-only)
def _read_pool(path: Path, key: str) -> list[str]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    syms = d.get("symbols") if isinstance(d, dict) else d
    out = []
    for s in syms or []:
        out.append(s.get(key) if isinstance(s, dict) else str(s))
    return [s for s in out if s]


def load_pools() -> dict[str, list[str]]:
    pools = {
        "binance": _read_pool(CORE_POOL_PATH, "symbol"),
        "okx": _read_pool(OKX_POOL_PATH, "instId"),
    }
    try:  # T-76：剔除已停盘/非 TRADING/非 live 合约
        import contract_trading_filter as CTF
        pools = {ex: CTF.filter_symbols(ex, syms) for ex, syms in pools.items()}
    except Exception:  # noqa: BLE001
        pass
    return pools


# --------------------------------------------------------------------------- data
def _ensure_htf_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Copy +同源 add_indicators for HTF gate input. Never mutates the cache object.

    Matches scan_15m / scan_htf: ATR14 + EMA/RSI/MACD via hs_backtest.add_indicators.
    """
    if df is None or not len(df):
        return df
    out = df.copy()
    if "dt" not in out.columns and "open_time" in out.columns:
        out["dt"] = pd.to_datetime(out["open_time"], unit="ms", utc=True)
    need = (
        "atr" not in out.columns
        or "ema20" not in out.columns
        or "ema60" not in out.columns
        or "rsi" not in out.columns
        or ("macd_hist" not in out.columns and "macdhist" not in out.columns)
    )
    if not need:
        return out.reset_index(drop=True)
    try:
        from hs_backtest import add_indicators
        if "volume" not in out.columns:
            out["volume"] = 0.0
        out = add_indicators(out)
    except Exception:
        if "atr" not in out.columns and len(out) >= 2 and all(c in out.columns for c in ("high", "low", "close")):
            out["atr"] = _atr14(
                out["high"].to_numpy(float),
                out["low"].to_numpy(float),
                out["close"].to_numpy(float),
                14,
            )
    return out.reset_index(drop=True)


def _ensure_closed_bars(df: pd.DataFrame, bar_delta: pd.Timedelta) -> pd.DataFrame:
    if df is None or not len(df):
        return pd.DataFrame()
    out = df.copy()
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    bar_ms = int(bar_delta.total_seconds() * 1000)
    if "close_time" in out.columns:
        out = out[out["close_time"].astype("int64") < now_ms].copy()
    elif "open_time" in out.columns:
        out = out[out["open_time"].astype("int64") + bar_ms <= now_ms].copy()
    if not len(out):
        return pd.DataFrame()
    if "dt" not in out.columns and "open_time" in out.columns:
        out["dt"] = pd.to_datetime(out["open_time"], unit="ms", utc=True)
    out = out.reset_index(drop=True)
    if "atr" not in out.columns and len(out) >= 2:
        out["atr"] = _atr14(out["high"].to_numpy(float), out["low"].to_numpy(float),
                            out["close"].to_numpy(float), 14)
    return out


def fetch_closed_tf(exchange: str, sym: str, timeframe: str = "15m") -> pd.DataFrame:
    """Closed bars for 15m / 1h / 4h (same rule as scan_15m / scan_htf / okx_market)."""
    cfg = _tf_cfg(timeframe)
    try:
        import kline_cache as KC
        if exchange == "okx":
            df = KC.fetch_okx_closed(sym, cfg["tf"], cfg["limit"])
        else:
            df = KC.fetch_binance_closed(sym, cfg["tf"], cfg["limit"])
    except Exception as e:
        try:
            import kline_cache as KC
            KC.note_error(f"ihs.fetch_closed_tf {exchange}:{sym} {timeframe}", e)
        except Exception:
            print(f"  kline_cache error ihs {exchange}:{sym}: {type(e).__name__}: {e}", flush=True)
        if exchange == "okx":
            import okx_market
            df = okx_market.fetch_okx_klines(sym, cfg["okx_bar"], cfg["limit"])
        else:
            import binance_data
            df = binance_data.fetch(sym, cfg["tf"], cfg["limit"])
    return _ensure_closed_bars(df, cfg["bar"])


def fetch_closed_15m(exchange: str, sym: str) -> pd.DataFrame:
    """Closed 15m bars only (backward-compatible wrapper)."""
    return fetch_closed_tf(exchange, sym, "15m")


# --------------------------------------------------------------------------- row mapping
def _idx_time(df: pd.DataFrame, i) -> str | None:
    try:
        i = int(i)
    except (TypeError, ValueError):
        return None
    if i < 0 or i >= len(df) or "dt" not in df.columns:
        return None
    return _to_sh(df["dt"].iloc[i])


def ihs_row_to_signal(row: dict, df: pd.DataFrame, *, exchange: str, symbol: str,
                      timeframe: str = "15m") -> dict:
    """Map one detect row to a notify signal. Official long fields are explicit:
    entry = break_level (neck at break bar), stop = RS low − 0.5·ATR, TP1 = neck + 1H,
    TP2 = neck + 1.5H (candidate ihs_same_hr_ls.pack_structure)."""
    cfg = _tf_cfg(timeframe)
    tf = cfg["tf"]
    t = row.get("t")
    break_open = _idx_time(df, t)
    valid_until = None
    if break_open is not None:
        # 15m: break_open + (24+2)*15m; 1h/4h: break_open + (valid_bars+1)*bar (mirror scan_htf).
        vu = pd.Timestamp(break_open).tz_localize("Asia/Shanghai") + (
            int(cfg["valid_bars"]) + int(cfg["valid_extra_bars"])
        ) * cfg["bar"]
        valid_until = vu.strftime("%Y-%m-%d %H:%M")
    h_time = _idx_time(df, row.get("H"))
    status = row.get("status")
    # P0-1：物理形态主键不含动态 status，同一倒头肩不随「可入场 / 已破位·等回踩」漂移。
    r_time = _idx_time(df, row.get("R"))
    sig_id = "|".join(["ihs-long", exchange, symbol, tf, str(h_time or ""), str(r_time or "")])
    gate = row.get("notify_structure_gate") or {}
    out = {
        "signal_id": sig_id,
        "side": "long",
        "side_cn": SIDE_CN,
        "pattern": "ihs",
        "pattern_cn": PATTERN_CN,
        "tier": TIER_IHS_LONG,
        "tier_cn": cfg["tier_cn"],
        "timeframe": tf,
        "tf": tf,
        "exchange": exchange,
        "exchange_cn": EXCHANGE_CN.get(exchange, exchange),
        "symbol": symbol,
        "status": status,
        "kind": row.get("kind"),
        "structure_id": row.get("structure_id"),
        "L": row.get("L"), "H": row.get("H"), "R": row.get("R"),
        "t": t, "break_i": row.get("break_i"), "first_break_t": row.get("first_break_t"),
        "L_time": _idx_time(df, row.get("L")),
        "H_time": h_time,
        "R_time": _idx_time(df, row.get("R")),
        "break_bar_shanghai": break_open,
        "valid_until_shanghai": valid_until,
        "neck": row.get("neck"),
        "break_level": row.get("break_level"),
        "entry": row.get("break_level"),
        "official_entry": row.get("break_level"),
        "stop": row.get("stop"),
        "stop_rule_cn": "右肩低 − 0.5×破位棒ATR",
        "target_1h": row.get("t1"),
        "target_15h": row.get("t2"),
        "rr": row.get("rr_est"),
        "neck_standard_angle_deg": row.get("neck_standard_angle_deg"),
        "age": row.get("age"),
        "max_age_bars": row.get("max_age_bars"),
        "entry_discipline": row.get("entry_discipline"),
        "notify_structure_gate": gate,
        "wave_case": gate.get("wave_case"),
        "wave_eval_end": gate.get("wave_eval_end"),
        "wave_eval_asof": gate.get("wave_eval_asof"),
        "validated": False,
        "suggested_risk_pct": row.get("suggested_risk_pct", 0.5),
        "lt": row.get("lt"), "rt": row.get("rt"),
        "y1": row.get("y1"), "y2": row.get("y2"),
        "ls_low": row.get("ls_low"), "head_low": row.get("head_low"), "rs_low": row.get("rs_low"),
        "head_height": row.get("head_height"),
        "sym_preferred_L": row.get("sym_preferred_L"),
        "sym_preferred_L_time": row.get("sym_preferred_L_time"),
        "sym_preferred_ls_px": row.get("sym_preferred_ls_px"),
        "sym_peak_ratio": row.get("sym_peak_ratio"),
        "score100_summary_line": row.get("score100_summary_line"),
        # T-76：补 score100 数值（评分模块写 score100_total），只展示
        "score100": row.get("score100") if row.get("score100") is not None else row.get("score100_total"),
        "score100_total": row.get("score100_total"),
        "score100_pattern": row.get("score100_pattern"),
        "score100_volume": row.get("score100_volume"),
        "score100_rsi": row.get("score100_rsi"),
        "score100_macd": row.get("score100_macd"),
        "chart": None,
        "chart_note": None,  # filled after plot_ihs_long; None means not yet drawn
        # T-45/T-46 2026-12-17：倒头肩峰谷 K 线形态标注带进通知（只展示）
        "candle_pattern_labels": row.get("candle_pattern_labels"),
        "p0": row.get("p0"),
        # C: persist HTF / EMA / BTC display context onto the notify signal (read-only).
        "htf_supports_long": row.get("htf_supports_long"),
        "htf_supports_short": row.get("htf_supports_short"),
        "htf_mode": row.get("htf_mode") if row.get("htf_mode") is not None else row.get("htf_support_mode"),
        "htf_reason": row.get("htf_reason") if row.get("htf_reason") is not None else row.get("htf_support_reason"),
        "htf_support_mode": row.get("htf_support_mode"),
        "htf_support_reason": row.get("htf_support_reason"),
        "htf_ema_bias": (
            row.get("htf_ema_bias")
            if row.get("htf_ema_bias") is not None
            else (row.get("htf_align_state") or row.get("htf_align_text"))
        ),
        "htf_align_state": row.get("htf_align_state"),
        "htf_align_text": row.get("htf_align_text"),
        "htf_align_tf": row.get("htf_align_tf"),
        "btc_wind": row.get("btc_wind"),
        "btc_line": row.get("btc_line"),
        "htf_strict_yellow": row.get("htf_strict_yellow"),
        "htf_strict_yellow_text": row.get("htf_strict_yellow_text"),
        "strict_gate": row.get("strict_gate"),
        "strict_mode": row.get("strict_mode"),
        "htf_strict_blocked": row.get("htf_strict_blocked"),
        "daily_headwind_yellow": row.get("daily_headwind_yellow"),
        "daily_headwind_yellow_text": row.get("daily_headwind_yellow_text"),
        "suggested_risk_u": row.get("suggested_risk_u"),
        "yellow_risk_cap_u": row.get("yellow_risk_cap_u"),
        "suggested_risk_u_text": row.get("suggested_risk_u_text"),
    }
    try:
        import first_break_prep as _FBP
        _FBP.stamp_bar_ohlc(out, df, break_i=row.get("break_i", t))
    except Exception:
        pass
    out["notify_title"] = f"【{SIDE_CN}·倒头肩】{EXCHANGE_CN.get(exchange, exchange)} {symbol} {cfg['label']} {status}"
    out["notify_line"] = format_notify_line(out)
    yt = out.get("daily_headwind_yellow_text") or (
        "日线逆风·黄牌" if out.get("daily_headwind_yellow") else None
    )
    if yt and yt not in str(out["notify_line"]):
        out["notify_line"] = str(out["notify_line"]) + " " + str(yt)
    if out.get("suggested_risk_u_text") and str(out["suggested_risk_u_text"]) not in str(out["notify_line"]):
        out["notify_line"] = str(out["notify_line"]) + " " + str(out["suggested_risk_u_text"])
    out["notify_body"] = out["notify_line"]
    return attach_ihs_score100_text(out)


def score100_display_line(sig: dict) -> str:
    try:
        import symmetry_select_and_score100 as S100
        return S100.notification_score_line(sig, prefix=True)
    except Exception:  # noqa: BLE001
        pass
    line = str(sig.get("score100_summary_line") or "").strip()
    if line and "/40" not in line.replace("40/100", ""):
        if not line.startswith("100分评分"):
            return "100分评分：" + line
        return line
    return "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"


def attach_ihs_score100_text(sig: dict) -> dict:
    """Always put the 100-score line near the front of IHS webhook text."""
    line = score100_display_line(sig)
    if not line:
        return sig
    for field in ("notify_line", "notify_body", "text", "note"):
        text = sig.get(field)
        if not isinstance(text, str) or not text:
            if field in ("notify_line", "notify_body"):
                sig[field] = line
            continue
        if line in text or "100分评分" in text:
            continue
        parts = text.split("\n")
        parts.insert(1 if parts and parts[0].startswith("概要：") else 0, line)
        sig[field] = "\n".join(parts)
    return sig


def _fmt_rr2(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.2f}" if math.isfinite(v) else "—"


def format_notify_line(s: dict) -> str:
    _tf_raw = str(s.get("timeframe") or s.get("tf") or "15m").strip().lower()
    _tf_lbl = TF_CONFIG.get(_tf_raw, {}).get("label", _tf_raw or "15m")
    parts = [
        f"【{SIDE_CN}·倒头肩】{s.get('exchange_cn')} {s.get('symbol')} {_tf_lbl} {s.get('status')}",
        f"入场(破位颈线) {_fmt(s.get('entry'))}",
        f"止损 {_fmt(s.get('stop'))}（{s.get('stop_rule_cn')}）",
        f"TP1 {_fmt(s.get('target_1h'))}",
        f"盈亏比 {_fmt_rr2(s.get('rr'))}",
        f"破位棒 {s.get('break_bar_shanghai') or '—'}",
        f"五浪 {s.get('wave_case') or '—'}",
        "未回踩不追多（入场纪律，不扣发）",
        "未验证，建议风险 0.5%，只通知不下单",
    ]
    return "概要：大周期首次突破颈线，观察预警、暂不入场、等待本周期站稳确认。\n" + "｜".join(parts)


def eligible_ihs_rows(rows: list[dict]) -> list[dict]:
    kept = IG.filter_ihs_neck_break_notify_rows(rows)
    return [r for r in kept
            if r.get("status") in IHS_NOTIFY_STATUSES
            and IG.may_enter_ihs_neck_break_notify_review(r)]


# --------------------------------------------------------------------------- scan
def scan_pool(fetch_fn=None, pools: dict | None = None, log=_noop_log, *,
              timeframe: str = "15m", max_age_bars: int | None = None) -> tuple[list[dict], dict]:
    cfg = _tf_cfg(timeframe)
    tf = cfg["tf"]
    eff_max_age = int(cfg["fresh_bars"]) if max_age_bars is None else int(max_age_bars)
    cycle_cache: dict = {}
    if fetch_fn is None:
        _cpath = OUT_DIR / cfg["cache_name"]
        if _cpath.exists():
            try:
                import pickle
                _raw = pickle.loads(_cpath.read_bytes())
                if isinstance(_raw, dict) and time.time() - float(_raw.get("ts") or 0) <= 1200.0:
                    cycle_cache = _raw.get("bars") or {}
            except Exception:
                cycle_cache = {}
    use_default_fetch = fetch_fn is None
    if fetch_fn is None:
        fetch_fn = lambda ex, s: fetch_closed_tf(ex, s, tf)
    pools = pools or load_pools()
    signals: list[dict] = []
    stats = {
        "timeframe": tf, "scanned": 0, "failed": 0, "detected": 0,
        "eligible": 0, "cache_hits": 0, "htf_cache_hits": 0, "by_exchange": {},
    }
    newest = None
    try:
        import htf_strict_gate as _HSG0
        _HSG0.reset_round_cache()
    except Exception:
        pass
    for exchange in ("binance", "okx"):
        try:
            import htf_strict_gate as _HSG1
            _HSG1.prefetch_btc_background(exchange, allow_fetch=True)
        except Exception:
            pass
        consec = 0
        ex_stat = {"scanned": 0, "failed": 0}
        for sym in pools.get(exchange) or []:
            if exchange == "okx" and consec >= OKX_MAX_CONSEC_FAIL:
                log(f"ihs-long({tf}) okx: stopped after {OKX_MAX_CONSEC_FAIL} consecutive failures")
                break
            try:
                cached_df = cycle_cache.get((exchange, sym, tf)) if use_default_fetch else None
                if cached_df is not None and len(cached_df):
                    df = _ensure_closed_bars(cached_df, cfg["bar"])
                    stats["cache_hits"] += 1
                else:
                    df = fetch_fn(exchange, sym)
                    if df is not None and len(df):
                        df = df.copy()
                        if "dt" not in df.columns and "open_time" in df.columns:
                            df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
                        if "atr" not in df.columns and len(df) >= 2:
                            df["atr"] = _atr14(
                                df["high"].to_numpy(float),
                                df["low"].to_numpy(float),
                                df["close"].to_numpy(float),
                                14,
                            )
                consec = 0
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                ex_stat["failed"] += 1
                consec += 1
                log(f"ihs-long({tf}) FAIL fetch {exchange}:{sym}: {type(e).__name__} {e}")
                continue
            if df is None or len(df) < 120:
                continue
            try:
                rows = SIL.detect(df, max_age_bars=eff_max_age)
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                ex_stat["failed"] += 1
                log(f"ihs-long({tf}) FAIL detect {exchange}:{sym}: {type(e).__name__} {e}")
                continue
            stats["scanned"] += 1
            ex_stat["scanned"] += 1
            stats["detected"] += len(rows)
            if "dt" in df.columns and len(df):
                last = pd.Timestamp(df["dt"].iloc[-1])
                newest = last if newest is None or last > newest else newest
            try:
                import scan_ihs_long as _SILw
                import reverse_relay as _RR
                _tickets, _states = _RR.load_stage_tracking_readonly()
                _obs = _RR.collect_reverse_observe_rows(
                    exchange=exchange, symbol=sym, tf=tf,
                    watch_structs=list(getattr(_SILw, "IHS_WATCH_BUF", []) or []),
                    active_tickets=_tickets, ticket_states=_states, side="long",
                )
                if _obs:
                    for _o in _obs:
                        _RR.fill_missing_trade_levels(_o, df)
                    rows = list(rows) + _obs
                    _RR.persist_reverse_incubating(_obs)
                for _r in rows:
                    _r.setdefault("side", "long")
                    _r.setdefault("pattern", "ihs")
                    _RR.attach_reverse_relay_to_row(_r, active_tickets=_tickets, ticket_states=_states)
                getattr(_SILw, "IHS_WATCH_BUF", []).clear()
            except Exception:
                try:
                    import scan_ihs_long as _SILw
                    getattr(_SILw, "IHS_WATCH_BUF", []).clear()
                except Exception:
                    pass
            # t543：通知前接高周期支持做多门（15m→1H / 1H→4H / 4H→1D 已收盘）；缺失不放行
            df_htf = None
            htf_ts = None
            if rows:
                try:
                    cached_up = cycle_cache.get((exchange, sym, cfg["up_tf"])) if use_default_fetch else None
                    if cached_up is not None and len(cached_up):
                        # Copy first: never write indicators back onto the shared cache frame.
                        df_htf = _ensure_htf_indicators(cached_up)
                        stats["htf_cache_hits"] += 1
                    else:
                        import htf_board_fill_candidate as HBF
                        df_htf = HBF.fetch_up_frame_cached(exchange, sym, tf)
                        if df_htf is not None and len(df_htf):
                            df_htf = _ensure_htf_indicators(df_htf)
                    if "dt" in df.columns and len(df):
                        htf_ts = pd.Timestamp(df["dt"].iloc[-1]) + cfg["bar"]
                except Exception as e:  # noqa: BLE001
                    log(f"ihs-long({tf}) HTF fetch skip {exchange}:{sym}: {type(e).__name__}: {e}")
                    df_htf = None
            for r in rows:
                try:
                    r.setdefault("exchange", exchange)
                    r.setdefault("symbol", sym)
                    r.setdefault("timeframe", tf)
                    IG.attach_ihs_structure_gate(
                        r, df, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=cfg["up_bar"],
                        require_htf=True,
                    )
                    r["may_enter_notify_review"] = IG.may_enter_ihs_neck_break_notify_review(r)
                    if r.get("may_enter_notify_review"):
                        try:
                            import htf_strict_gate as HSG
                            HSG.attach_htf_strict_gate(
                                r, side="long", tf=tf, asof_ts=htf_ts, df_direct=df_htf,
                                direct_bar_delta=cfg["up_bar"], cycle_cache=cycle_cache,
                                allow_fetch=True,
                            )
                            r["may_enter_notify_review"] = IG.may_enter_ihs_neck_break_notify_review(r)
                            if r.get("may_enter_notify_review") and not r.get("htf_strict_blocked"):
                                try:
                                    import ltf_preentry_split as LPS
                                    LPS.attach_to_row(r)
                                except Exception:
                                    pass
                        except Exception as e:  # noqa: BLE001
                            log(f"ihs-long HTF strict gate skip {sym}: {type(e).__name__}: {e}")
                            try:
                                import htf_strict_gate as _HSG
                                if _HSG.resolve_strict_mode() == "enforce":
                                    r["may_enter_notify_review"] = False
                                    r["htf_strict_blocked"] = True
                            except Exception:
                                r["may_enter_notify_review"] = False
                    if r.get("htf_supports_long") is False:
                        try:
                            import htf_short_support as _HSS
                            _HSS.maybe_log_htf_gate_block(
                                r, side="long", df_htf=df_htf, htf_ts=htf_ts,
                            )
                        except Exception:
                            pass
                except Exception as e:  # noqa: BLE001
                    log(f"ihs-long HTF gate skip {sym}: {type(e).__name__}: {e}")
                    r["may_enter_notify_review"] = False
            for r in eligible_ihs_rows(rows):
                try:
                    import candle_pattern_labels as CPL
                    CPL.annotate_row_candle_patterns(r, df)
                except Exception as e:  # noqa: BLE001
                    log(f"ihs-long candle label skip {sym}: {type(e).__name__}: {e}")
                try:
                    import pattern_cull_and_score100 as PCS
                    # T-47 候选：倒头肩路径原本不取上一周期；打分前按需只读取该币 1H（带超时与缓存）补齐分数板高周期。
                    # 取数失败只标缺失；补齐异常不影响淘汰判定与通知。
                    r.setdefault("exchange", exchange)
                    r.setdefault("symbol", sym)
                    r["timeframe"] = tf
                    PCS.attach_cull_and_score100(r, df, htf_fetch=True)
                    if r.get("notify_blocked_by_cull") or r.get("pattern_cull") is True or r.get("culled_pattern") is True:
                        log(f"ihs-long({tf}) cull {sym} {r.get('sym_preferred_L_time')} {r.get('pattern_cull_reasons')}")
                        continue
                except Exception as e:  # noqa: BLE001
                    log(f"ihs-long({tf}) score/cull skip {sym}: {type(e).__name__}: {e}")
                    continue
                sig = ihs_row_to_signal(r, df, exchange=exchange, symbol=sym, timeframe=tf)
                # 百分制 + 五浪进正文；做多图用 detect 行几何（L/H/R/lt/rt/y1/y2）
                try:
                    import notify_compose as NC
                    from render_ihs_long_chart import plot_ihs_long
                    NC.attach_annotations(sig, df, side="long", chart_dir=None)  # score only
                    chart_dir = OUT_DIR / "charts"
                    chart_dir.mkdir(parents=True, exist_ok=True)
                    # ensure geometry on plot row
                    plot_row = dict(r)
                    plot_row.update({k: sig.get(k) for k in (
                        "entry", "official_entry", "break_level", "neck", "stop",
                        "target_1h", "target_15h", "rr", "neck_standard_angle_deg",
                        "status", "exchange", "symbol", "wave_case",
                        "intra_leg_legs", "four_layer_intra_leg_short_label") if sig.get(k) is not None})
                    for need in ("lt", "rt", "y1", "y2", "L", "H", "R"):
                        if plot_row.get(need) is None and r.get(need) is not None:
                            plot_row[need] = r.get(need)
                    cpath = plot_ihs_long(df, plot_row, chart_dir / f"{exchange}_{sym}_{tf}_ihs.png", tf_label=cfg["label"])
                    # 图上标注在 plot_row 上算出；同步回通知信号
                    if plot_row.get("candle_pattern_labels"):
                        sig["candle_pattern_labels"] = plot_row.get("candle_pattern_labels")
                    sig["chart"] = str(cpath)
                    sig["chart_note"] = "倒头肩做多图（左肩/头/右肩/颈线）"
                    try:
                        import symmetry_select_and_score100 as _S100
                        _S100.sanitize_score_fields(sig)
                    except Exception:  # noqa: BLE001
                        pass
                except Exception as e:  # noqa: BLE001
                    sig["chart"] = None
                    sig["chart_note"] = f"出图失败 {type(e).__name__}: {e}"
                    log(f"ihs-long annotate/chart skip {sym}: {type(e).__name__}: {e}")
                sig = attach_ihs_score100_text(sig)
                # T-84：附图精简 chart_spec（放 signal 最前，webhook 截断也不丢），本机据此拉公开K线重画倒头肩图
                try:
                    import chart_payload_spec as _CPS
                    _pr = dict(r)
                    _pr.update({k: sig.get(k) for k in (
                        "entry", "official_entry", "break_level", "neck", "stop",
                        "target_1h", "target_15h", "rr", "neck_standard_angle_deg",
                        "status", "exchange", "symbol", "wave_case") if sig.get(k) is not None})
                    if sig.get("score100_summary_line"):
                        _pr["score100_summary_line"] = sig.get("score100_summary_line")
                    _CPS.attach_front(sig, _CPS.build_compact_spec(df, _pr, tf, side="long", tf_label=cfg["label"]))
                except Exception as e:  # noqa: BLE001  chart only
                    log(f"ihs-long chart_spec skip {sym}: {type(e).__name__}: {e}")
                try:
                    import candle_pattern_labels as _CPL
                    if not sig.get("candle_pattern_labels"):
                        _CPL.annotate_row_candle_patterns(sig, df)
                    _CPL.append_candle_pattern_notify_text(sig, fields=("notify_body", "notify_line"))
                except Exception as e:  # noqa: BLE001  annotation only
                    log(f"ihs-long candle text skip {sym}: {type(e).__name__}: {e}")
                try:  # T-87：无量突破醒目标注（仅参考，不扣发）
                    import break_volume_note as _BVN
                    if _BVN.row_is_low_volume(sig):
                        for _f in ("notify_line", "notify_body"):
                            if isinstance(sig.get(_f), str):
                                sig[_f] = _BVN.mark_summary(sig[_f])
                except Exception:
                    pass
                signals.append(sig)
        stats["by_exchange"][exchange] = ex_stat
    stats["eligible"] = len(signals)
    stats["last_bar_shanghai"] = _to_sh(newest) if newest is not None else ""
    return signals, stats


# --------------------------------------------------------------------------- dedupe ledger (own file)
def _load_state(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("pushed"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"pushed": {}}


def _legacy_ihs_ids(sig: dict) -> list[str]:
    sid = str(sig.get("signal_id") or "")
    parts = sid.split("|")
    out = []
    # New key: ihs-long|ex|sym|tf|H|R  → legacy ihs-long|ex|sym|tf|H
    if len(parts) >= 6 and parts[0] == "ihs-long":
        out.append("|".join(parts[:5]))
        status = str(sig.get("status") or "")
        if status:
            out.append("|".join(parts[:5] + [status]))
    h_time = str(sig.get("H_time") or "")
    exchange = str(sig.get("exchange") or "binance")
    symbol = str(sig.get("symbol") or "")
    tf = str(sig.get("timeframe") or sig.get("tf") or "")
    if h_time and symbol:
        base = "|".join(["ihs-long", exchange, symbol, tf, h_time])
        if base not in out:
            out.append(base)
        status = str(sig.get("status") or "")
        if status:
            with_status = base + "|" + status
            if with_status not in out:
                out.append(with_status)
    return out


def _ihs_legacy_blocks(sig: dict, rec) -> bool:
    try:
        import paper_journal as PJ
        return PJ.legacy_record_matches_signal(sig, rec)
    except Exception:
        return True


def _ihs_already_pushed(sig: dict, pushed: dict) -> bool:
    sid = str(sig.get("signal_id") or "")
    if sid and sid in pushed:
        return True
    for legacy in _legacy_ihs_ids(sig):
        if legacy in pushed and _ihs_legacy_blocks(sig, pushed.get(legacy)):
            return True
    return False


def _fresh(signals: list[dict], state: dict, now: datetime) -> list[dict]:
    out = []
    for s in signals:
        if _ihs_already_pushed(s, state.get("pushed") or {}):
            continue
        vu = s.get("valid_until_shanghai")
        if vu:
            try:
                if pd.Timestamp(vu).tz_localize("Asia/Shanghai") <= pd.Timestamp(now):
                    continue
            except (TypeError, ValueError):
                pass
        out.append(s)
    return out


def _mark(signals: list[dict], state: dict, now: datetime) -> None:
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    for s in signals:
        state["pushed"][s["signal_id"]] = {"first_pushed": ts, "symbol": s.get("symbol"),
                                           "exchange": s.get("exchange"), "status": s.get("status"),
                                           "R_time": s.get("R_time"),
                                           "delivery_status": "accepted_not_delivered"}
    cutoff = pd.Timestamp(now) - pd.Timedelta(days=STATE_KEEP_DAYS)
    for k in list(state["pushed"]):
        try:
            if pd.Timestamp(state["pushed"][k]["first_pushed"]).tz_localize("Asia/Shanghai") < cutoff:
                del state["pushed"][k]
        except (TypeError, ValueError, KeyError):
            pass


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _json_default(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return str(v)
    return str(v)


# --------------------------------------------------------------------------- payload
def build_ihs_long_payload(rows: list[dict], *, scan_time: str, last_bar: str,
                           quiet: bool, stats: dict | None = None,
                           timeframe: str = "15m") -> dict:
    import hashlib as _hl
    cfg = _tf_cfg(timeframe)
    tf = cfg["tf"]
    _sids = ",".join(sorted(str(s.get("signal_id") or "") for s in rows))
    _nid = "notification-" + _hl.sha256(f"ihs-long|{tf}|{last_bar}|{_sids}".encode("utf-8")).hexdigest()[:32]
    return {
        "test": False,
        "kind": "signals",
        "notification_id": _nid,
        "side": "long",
        "side_cn": SIDE_CN,
        "pattern": "ihs",
        "pattern_cn": PATTERN_CN,
        "ihs_long": True,
        "tier": TIER_IHS_LONG,
        "tier_cn": cfg["tier_cn"],
        "timeframe": tf,
        "tf": tf,
        "scan_time": scan_time,
        "last_bar_shanghai": last_bar,
        "quiet": bool(quiet),
        "night": bool(quiet),
        "night_note": ("夜间 00:00–08:59：即时精简通知（沿用现网 quiet/night 标记）" if quiet else ""),
        "validated": False,
        "suggested_risk_pct": 0.5,
        "counts_toward_breaker": False,
        "n_entry": sum(1 for s in rows if s.get("status") == "可入场"),
        "n_retest": sum(1 for s in rows if s.get("status") == "已破位·等回踩"),
        "signals": rows,
        "notify_lines": [s.get("notify_line") for s in rows],
        "scan_stats": stats or {},
        "rule": "倒头肩做多（T-33 镜像短边）：开盘≤外延颈且收盘>颈且首次；止损=右肩低−0.5ATR；"
                "TP1=颈+1H；RR_MIN=1.0；夹角[-9,+6]（做空[-6,+9]镜像）；高周期支持做多（缺失不放行）；下降五浪只标注；远离/超24根不发",
        "disclaimer": "倒头肩做多（未验证）：建议风险 0.5%，独立去重账本 ihs_long_notify_state，"
                      "不计入也不受 15m 熔断影响。只通知，不下单。测试通过不是盈利验证。",
    }


# --------------------------------------------------------------------------- entry point
def run_ihs_long_notify(*, dry_run: bool = False, log=None, post_fn=None,
                        quiet_fn=None, fetch_fn=None, pools: dict | None = None,
                        out_dir: Path | None = None, now: datetime | None = None,
                        timeframe: str = "15m", catchup_valid_window: bool = False) -> dict:
    """One IHS-long notify pass for timeframe (15m / 1h / 4h). Never raises to the caller.

    dry_run=True: no POST, no production scan_out write, no ledger write; the would-send
    payload is written under out_dir (temp dir if None).
    """
    log = log or _noop_log
    now = now or _now_sh()
    cfg = _tf_cfg(timeframe)
    tf = cfg["tf"]
    eff_max_age = (1 + int(cfg["valid_bars"])) if (catchup_valid_window and tf != "15m") else int(cfg["fresh_bars"])
    summary = {"enabled": enabled(), "dry_run": bool(dry_run), "timeframe": tf, "n_eligible": 0,
               "n_fresh": 0, "posted": False, "rc": 0}
    if not summary["enabled"]:
        log(f"ihs-long({tf}): disabled (ihs_long_notify_disabled / IHS_LONG_NOTIFY=0); skip")
        return summary
    t0 = time.monotonic()
    try:
        signals, stats = scan_pool(
            fetch_fn=fetch_fn, pools=pools, log=log,
            timeframe=tf, max_age_bars=eff_max_age,
        )
        quiet = bool(quiet_fn(now)) if quiet_fn else (now.astimezone(TZ).hour < 9)
        scan_time = now.strftime("%Y-%m-%d %H:%M")
        if dry_run:
            fresh = list(signals)   # ledger is not consulted/written in dry-run
            payload = build_ihs_long_payload(fresh, scan_time=scan_time,
                                             last_bar=stats.get("last_bar_shanghai", ""),
                                             quiet=quiet, stats=stats, timeframe=tf)
            od = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="ihs_long_dry_"))
            dry_name = "ihs_long_dry_run_payload.json" if tf == "15m" else f"ihs_long_{tf}_dry_run_payload.json"
            _write_json(od / dry_name, payload)
            summary.update(n_eligible=len(signals), n_fresh=len(fresh),
                           dry_run_payload=str(od / dry_name))
            log(f"DRY-RUN no webhook: ihs-long({tf}) (做多·倒头肩) eligible={len(signals)} "
                f"would_send={len(fresh)} quiet={quiet} payload={summary['dry_run_payload']}")
            for line in payload["notify_lines"]:
                log(f"DRY-RUN ihs-long({tf}) line: " + str(line))
            return summary

        _sig_out = SIGNALS_OUT if tf == "15m" else (OUT_DIR / cfg["signals_rel"])
        _write_json(_sig_out, {"asof_shanghai": scan_time, "timeframe": tf, "stats": stats, "signals": signals})
        state = _load_state(STATE_PATH)
        fresh = _fresh(signals, state, now)
        if fresh and os.environ.get("HS_LIVE_VERIFY", "1").strip().lower() not in {"0", "false", "off", "no"}:
            try:
                import candidate_live_verify as CLV
                fresh = CLV.verify_ihs_candidates(fresh, log=log)
            except Exception as _e:  # noqa: BLE001
                log(f"ihs-long({tf}) live-verify error; refusing unverified tickets: {type(_e).__name__}: {_e}")
                fresh = []
        summary.update(n_eligible=len(signals), n_fresh=len(fresh))
        log(f"ihs-long({tf}) (做多·倒头肩) eligible={len(signals)} fresh={len(fresh)} quiet={quiet} "
            f"scanned={stats.get('scanned')} cache_hits={stats.get('cache_hits')} failed={stats.get('failed')} "
            f"secs={time.monotonic() - t0:.1f}")
        if not fresh:
            return summary
        # T-89：所有周期倒头肩未确认有效突破颈线前，不推送、不进入小级别跟踪；
        # 仅静默登记待有效突破确认票据，由 stage_tracking_followup 确认有效突破后再发首条推送并启动小周期跟踪。
        _mark(fresh, state, now)
        _write_json(STATE_PATH, state)
        try:
            import stage_tracking_followup as _STF
            _STF.register_delivered_tickets(
                fresh, source="ihs_long_pending_valid_break", notification_id=None, log=log,
            )
        except Exception as _e:  # noqa: BLE001
            log(f"stage-tracking register skip (ihs-long): {type(_e).__name__}: {_e}")
        summary["posted"] = False
        summary["pending_valid_break"] = len(fresh)
        # 15m/1H/4H 倒头肩首根收盘破颈发预备预警；有效突破确认仍走既有 T-87。
        if str(tf).lower() in ("15m", "1h", "4h") and not dry_run:
            try:
                import scan_runner as _SR
                fresh_prep = [
                    s for s in (fresh or [])
                    if isinstance(s, dict) and str(s.get("status") or "") not in ("观望", "watch")
                ]
                posted = _SR._post_15m_first_break_prep(fresh_prep, log=log)
                summary["posted"] = bool(posted)
                summary["first_break_prep"] = bool(posted)
            except Exception as _prep_ex:  # noqa: BLE001
                _syms = ",".join(
                    f"{s.get('exchange') or '-'} {s.get('symbol') or '-'} {s.get('timeframe') or s.get('tf') or tf}"
                    for s in (fresh or []) if isinstance(s, dict)
                ) or "-"
                log(
                    f"[ERROR] ihs-long 15m first-break prep send failed "
                    f"symbols={_syms} err={type(_prep_ex).__name__}: {_prep_ex}\n"
                    + traceback.format_exc()
                )
        log(
            f"pending_valid_break {len(fresh)} new ihs-long({tf}) signal(s) registered "
            f"(awaiting valid break; prep_posted={bool(summary.get('posted'))})"
        )
        return summary
    except Exception:
        log("ihs-long notify path error (short path unaffected):\n" + traceback.format_exc())
        summary["rc"] = 1
        return summary
