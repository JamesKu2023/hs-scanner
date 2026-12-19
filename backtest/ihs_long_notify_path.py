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
                five-wave gate as of break bar t) — unchanged
  * gate      : candidate ihs_notify_gate.filter_ihs_neck_break_notify_rows +
                may_enter_ihs_neck_break_notify_review — unchanged. 观望 / far /
                hard_fail / 情形甲错套 / 夹角出带 are never sent.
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
def fetch_closed_15m(exchange: str, sym: str) -> pd.DataFrame:
    """Closed 15m bars only (same rule as scan_15m.fetch_klines / okx_market.fetch_okx_klines)."""
    if exchange == "okx":
        import okx_market
        df = okx_market.fetch_okx_klines(sym, "15m", KLINE_LIMIT_15M)
    else:
        import binance_data
        df = binance_data.fetch(sym, "15m", KLINE_LIMIT_15M)
        if df is not None and len(df):
            now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
            df = df[df["close_time"] < now_ms].copy()
            df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df = df.reset_index(drop=True)
    if df is None or not len(df):
        return pd.DataFrame()
    df = df.copy()
    if "dt" not in df.columns:
        df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    if "atr" not in df.columns:
        df["atr"] = _atr14(df["high"].to_numpy(float), df["low"].to_numpy(float),
                           df["close"].to_numpy(float), 14)
    return df


# --------------------------------------------------------------------------- row mapping
def _idx_time(df: pd.DataFrame, i) -> str | None:
    try:
        i = int(i)
    except (TypeError, ValueError):
        return None
    if i < 0 or i >= len(df) or "dt" not in df.columns:
        return None
    return _to_sh(df["dt"].iloc[i])


def ihs_row_to_signal(row: dict, df: pd.DataFrame, *, exchange: str, symbol: str) -> dict:
    """Map one detect row to a notify signal. Official long fields are explicit:
    entry = break_level (neck at break bar), stop = RS low − 0.5·ATR, TP1 = neck + 1H,
    TP2 = neck + 1.5H (candidate ihs_same_hr_ls.pack_structure)."""
    t = row.get("t")
    break_open = _idx_time(df, t)
    valid_until = None
    if break_open is not None:
        # detect freshness: age=(n-1)-t <= 24 with n-1 = last CLOSED bar. The last closed bar
        # stays t+24 from its close (open+15m) until the next bar closes (+15m), i.e. until
        # break-bar open + 26*15m. So expiry = break open + (24+2) bars, matching the gate.
        vu = pd.Timestamp(break_open).tz_localize("Asia/Shanghai") + (ENTRY_FRESH_BARS + 2) * BAR_15
        valid_until = vu.strftime("%Y-%m-%d %H:%M")
    h_time = _idx_time(df, row.get("H"))
    status = row.get("status")
    sig_id = "|".join(["ihs-long", exchange, symbol, "15m", str(h_time or ""), str(status or "")])
    gate = row.get("notify_structure_gate") or {}
    out = {
        "signal_id": sig_id,
        "side": "long",
        "side_cn": SIDE_CN,
        "pattern": "ihs",
        "pattern_cn": PATTERN_CN,
        "tier": TIER_IHS_LONG,
        "tier_cn": TIER_CN,
        "timeframe": "15m",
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
        "chart": None,
        "chart_note": None,  # filled after plot_ihs_long; None means not yet drawn
        # T-45/T-46 2026-12-17：倒头肩峰谷 K 线形态标注带进通知（只展示）
        "candle_pattern_labels": row.get("candle_pattern_labels"),
        "p0": row.get("p0"),
    }
    out["notify_title"] = f"【{SIDE_CN}·倒头肩】{EXCHANGE_CN.get(exchange, exchange)} {symbol} 15m {status}"
    out["notify_line"] = format_notify_line(out)
    out["notify_body"] = out["notify_line"]
    return out


def format_notify_line(s: dict) -> str:
    parts = [
        f"【{SIDE_CN}·倒头肩】{s.get('exchange_cn')} {s.get('symbol')} 15m {s.get('status')}",
        f"入场(破位颈线) {_fmt(s.get('entry'))}",
        f"止损 {_fmt(s.get('stop'))}（{s.get('stop_rule_cn')}）",
        f"TP1 {_fmt(s.get('target_1h'))}",
        f"RR {_fmt(s.get('rr'), 3)}",
        f"破位棒 {s.get('break_bar_shanghai') or '—'}",
        f"五浪 {s.get('wave_case') or '—'}",
        "未回踩不追多（入场纪律，不扣发）",
        "未验证，建议风险 0.5%，只通知不下单",
    ]
    return "概要：大周期首次突破颈线，已开始用小周期跟踪。先等待，暂不入场。\n" + "｜".join(parts)


def eligible_ihs_rows(rows: list[dict]) -> list[dict]:
    kept = IG.filter_ihs_neck_break_notify_rows(rows)
    return [r for r in kept
            if r.get("status") in IHS_NOTIFY_STATUSES
            and IG.may_enter_ihs_neck_break_notify_review(r)]


# --------------------------------------------------------------------------- scan
def scan_pool(fetch_fn=None, pools: dict | None = None, log=_noop_log) -> tuple[list[dict], dict]:
    cycle_cache: dict = {}
    if fetch_fn is None:
        _cpath = OUT_DIR / "_cycle_bars_cache.pkl"
        if _cpath.exists():
            try:
                import pickle
                _raw = pickle.loads(_cpath.read_bytes())
                if isinstance(_raw, dict) and time.time() - float(_raw.get("ts") or 0) <= 600.0:
                    cycle_cache = _raw.get("bars") or {}
            except Exception:
                cycle_cache = {}
    use_default_fetch = fetch_fn is None
    fetch_fn = fetch_fn or fetch_closed_15m
    pools = pools or load_pools()
    signals: list[dict] = []
    stats = {"scanned": 0, "failed": 0, "detected": 0, "eligible": 0, "cache_hits": 0, "by_exchange": {}}
    newest = None
    for exchange in ("binance", "okx"):
        consec = 0
        ex_stat = {"scanned": 0, "failed": 0}
        for sym in pools.get(exchange) or []:
            if exchange == "okx" and consec >= OKX_MAX_CONSEC_FAIL:
                log(f"ihs-long okx: stopped after {OKX_MAX_CONSEC_FAIL} consecutive failures")
                break
            try:
                cached_15 = cycle_cache.get((exchange, sym, "15m")) if use_default_fetch else None
                if cached_15 is not None and len(cached_15):
                    df = cached_15.copy()
                    if "dt" not in df.columns and "open_time" in df.columns:
                        df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
                    if "atr" not in df.columns:
                        df["atr"] = _atr14(
                            df["high"].to_numpy(float),
                            df["low"].to_numpy(float),
                            df["close"].to_numpy(float),
                            14,
                        )
                    stats["cache_hits"] += 1
                else:
                    df = fetch_fn(exchange, sym)
                    if df is not None and len(df) and "atr" not in df.columns:
                        df = df.copy()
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
                log(f"ihs-long FAIL fetch {exchange}:{sym}: {type(e).__name__} {e}")
                continue
            if df is None or len(df) < 120:
                continue
            try:
                rows = SIL.detect(df)
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                ex_stat["failed"] += 1
                log(f"ihs-long FAIL detect {exchange}:{sym}: {type(e).__name__} {e}")
                continue
            stats["scanned"] += 1
            ex_stat["scanned"] += 1
            stats["detected"] += len(rows)
            if "dt" in df.columns and len(df):
                last = pd.Timestamp(df["dt"].iloc[-1])
                newest = last if newest is None or last > newest else newest
            try:
                import scan_ihs_long as _SILw
                import intrabar_touch_runner as ITR
                import intrabar_watchlist_export as IWE
                snaps = list(getattr(_SILw, "IHS_WATCH_BUF", []) or [])
                _SILw.IHS_WATCH_BUF.clear()
                ents = []
                for w in snaps:
                    ents.append(ITR.build_watchlist_entry(
                        exchange=exchange, symbol=sym, side="long", pattern="ihs",
                        L_ms=w["L_ms"], H_ms=w["H_ms"], R_ms=w["R_ms"],
                        lt_ms=w["lt_ms"], rt_ms=w["rt_ms"], y1=w["y1"], y2=w["y2"],
                        p0_ms=w.get("p0_ms"),
                        close_break_delivered=False,
                    ))
                if ents:
                    IWE.merge_write(ents)
            except Exception:
                pass
            # t543：通知前接高周期支持做多门（15m→1H 已收盘）；缺失不放行
            df_htf = None
            htf_ts = None
            try:
                cached_1h = cycle_cache.get((exchange, sym, "1h")) if use_default_fetch else None
                if cached_1h is not None and len(cached_1h):
                    df_htf = cached_1h.copy()
                    if "dt" not in df_htf.columns and "open_time" in df_htf.columns:
                        df_htf["dt"] = pd.to_datetime(df_htf["open_time"], unit="ms", utc=True)
                else:
                    import htf_board_fill_candidate as HBF
                    df_htf = HBF.fetch_up_frame_cached(exchange, sym, "15m")
                if "dt" in df.columns and len(df):
                    htf_ts = pd.Timestamp(df["dt"].iloc[-1]) + BAR_15  # last 15m close
            except Exception as e:  # noqa: BLE001
                log(f"ihs-long HTF fetch skip {exchange}:{sym}: {type(e).__name__}: {e}")
                df_htf = None
            for r in rows:
                try:
                    IG.attach_ihs_structure_gate(
                        r, df, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=BAR_1H,
                        require_htf=True,
                    )
                    r["may_enter_notify_review"] = IG.may_enter_ihs_neck_break_notify_review(r)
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
                    r.setdefault("timeframe", "15m")
                    PCS.attach_cull_and_score100(r, df, htf_fetch=True)
                    if r.get("notify_blocked_by_cull"):
                        log(f"ihs-long cull {sym} {r.get('sym_preferred_L_time')} {r.get('pattern_cull_reasons')}")
                        continue
                except Exception as e:  # noqa: BLE001
                    log(f"ihs-long score/cull skip {sym}: {type(e).__name__}: {e}")
                sig = ihs_row_to_signal(r, df, exchange=exchange, symbol=sym)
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
                    cpath = plot_ihs_long(df, plot_row, chart_dir / f"{exchange}_{sym}_15m_ihs.png")
                    # 图上标注在 plot_row 上算出；同步回通知信号
                    if plot_row.get("candle_pattern_labels"):
                        sig["candle_pattern_labels"] = plot_row.get("candle_pattern_labels")
                    sig["chart"] = str(cpath)
                    sig["chart_note"] = "倒头肩做多图（左肩/头/右肩/颈线）"
                    if sig.get("score100_summary_line"):
                        sig["notify_line"] = (sig.get("notify_line") or "") + "｜" + sig["score100_summary_line"]
                        sig["notify_body"] = sig["notify_line"]
                    elif sig.get("four_layer_summary_line"):
                        sig["notify_line"] = (sig.get("notify_line") or "") + "｜" + sig["four_layer_summary_line"]
                        sig["notify_body"] = sig["notify_line"]
                except Exception as e:  # noqa: BLE001
                    sig["chart"] = None
                    sig["chart_note"] = f"出图失败 {type(e).__name__}: {e}"
                    log(f"ihs-long annotate/chart skip {sym}: {type(e).__name__}: {e}")
                try:
                    import candle_pattern_labels as _CPL
                    if not sig.get("candle_pattern_labels"):
                        _CPL.annotate_row_candle_patterns(sig, df)
                    _CPL.append_candle_pattern_notify_text(sig, fields=("notify_body", "notify_line"))
                except Exception as e:  # noqa: BLE001  annotation only
                    log(f"ihs-long candle text skip {sym}: {type(e).__name__}: {e}")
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


def _fresh(signals: list[dict], state: dict, now: datetime) -> list[dict]:
    out = []
    for s in signals:
        if s["signal_id"] in state["pushed"]:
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
                           quiet: bool, stats: dict | None = None) -> dict:
    import hashlib as _hl
    _sids = ",".join(sorted(str(s.get("signal_id") or "") for s in rows))
    _nid = "notification-" + _hl.sha256(f"ihs-long|{last_bar}|{_sids}".encode("utf-8")).hexdigest()[:32]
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
        "tier_cn": TIER_CN,
        "timeframe": "15m",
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
                "TP1=颈+1H；RR_MIN=1.0；夹角[-9,+6]（做空[-6,+9]镜像）；高周期支持做多（缺失不放行）；下降五浪；远离/超24根不发；情形甲错套拦（完整改写后补）",
        "disclaimer": "倒头肩做多（未验证）：建议风险 0.5%，独立去重账本 ihs_long_notify_state，"
                      "不计入也不受 15m 熔断影响。只通知，不下单。测试通过不是盈利验证。",
    }


# --------------------------------------------------------------------------- entry point
def run_ihs_long_notify(*, dry_run: bool = False, log=None, post_fn=None,
                        quiet_fn=None, fetch_fn=None, pools: dict | None = None,
                        out_dir: Path | None = None, now: datetime | None = None) -> dict:
    """One IHS-long notify pass. Returns a summary dict; never raises to the caller.

    dry_run=True: no POST, no production scan_out write, no ledger write; the would-send
    payload is written under out_dir (temp dir if None).
    """
    log = log or _noop_log
    now = now or _now_sh()
    summary = {"enabled": enabled(), "dry_run": bool(dry_run), "n_eligible": 0,
               "n_fresh": 0, "posted": False, "rc": 0}
    if not summary["enabled"]:
        log("ihs-long: disabled (ihs_long_notify_disabled / IHS_LONG_NOTIFY=0); skip")
        return summary
    t0 = time.monotonic()
    try:
        signals, stats = scan_pool(fetch_fn=fetch_fn, pools=pools, log=log)
        quiet = bool(quiet_fn(now)) if quiet_fn else (now.astimezone(TZ).hour < 9)
        scan_time = now.strftime("%Y-%m-%d %H:%M")
        if dry_run:
            fresh = list(signals)   # ledger is not consulted/written in dry-run
            payload = build_ihs_long_payload(fresh, scan_time=scan_time,
                                             last_bar=stats.get("last_bar_shanghai", ""),
                                             quiet=quiet, stats=stats)
            od = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="ihs_long_dry_"))
            _write_json(od / "ihs_long_dry_run_payload.json", payload)
            summary.update(n_eligible=len(signals), n_fresh=len(fresh),
                           dry_run_payload=str(od / "ihs_long_dry_run_payload.json"))
            log(f"DRY-RUN no webhook: ihs-long (做多·倒头肩) eligible={len(signals)} "
                f"would_send={len(fresh)} quiet={quiet} payload={summary['dry_run_payload']}")
            for line in payload["notify_lines"]:
                log("DRY-RUN ihs-long line: " + str(line))
            return summary

        _write_json(SIGNALS_OUT, {"asof_shanghai": scan_time, "stats": stats, "signals": signals})
        state = _load_state(STATE_PATH)
        fresh = _fresh(signals, state, now)
        summary.update(n_eligible=len(signals), n_fresh=len(fresh))
        log(f"ihs-long (做多·倒头肩) eligible={len(signals)} fresh={len(fresh)} quiet={quiet} "
            f"scanned={stats.get('scanned')} failed={stats.get('failed')} "
            f"secs={time.monotonic() - t0:.1f}")
        if not fresh:
            return summary
        if post_fn is None:
            log("ihs-long: no post_fn supplied; not sending")
            return summary
        payload = build_ihs_long_payload(fresh, scan_time=scan_time,
                                         last_bar=stats.get("last_bar_shanghai", ""),
                                         quiet=quiet, stats=stats)
        # T-57：倒头肩做多破颈通知附三档综合加仓核算（短超时，失败降级跳过，不阻塞通知）
        try:
            import break_sizing_notify as _BSN
            _BSN.attach_to_payload(payload, log=log)
        except Exception as _e:  # noqa: BLE001
            log(f"t57 break sizing skip (ihs-long): {type(_e).__name__}: {_e}")
        status, style, _ = post_fn(payload)
        if 200 <= int(status) < 300:
            _mark(fresh, state, now)
            _write_json(STATE_PATH, state)
            try:
                import stage_tracking_followup as _STF
                _STF.register_delivered_tickets(fresh, source="ihs_long_scan", notification_id=payload.get("notification_id"), log=log)
            except Exception as _e:  # noqa: BLE001
                log(f"stage-tracking register skip (ihs-long): {type(_e).__name__}: {_e}")
            summary["posted"] = True
            log(f"accepted_not_delivered {len(fresh)} new ihs-long (做多·倒头肩) signal(s) style={style}")
        else:
            log(f"ihs-long webhook failed HTTP {status}; not marked, will retry next run")
            summary["rc"] = 3
        return summary
    except Exception:
        log("ihs-long notify path error (short path unaffected):\n" + traceback.format_exc())
        summary["rc"] = 1
        return summary
