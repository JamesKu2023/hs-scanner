"""1H/4H pre-break watch pool + 60s LTF early-bird window.

Scan-chain 15m rounds refresh the pool from already-closed 1H/4H bars.
hs-stage-watch-fast evaluates the pool every ~60s. Watch registration itself
never pushes. Early-bird / 1H-4H first_break_prep reuse existing notify cards.
Does not change frozen gates. Notify-only.
"""
from __future__ import annotations

import time
import traceback

import numpy as np
from typing import Any, Callable

POOL_KEY = "prebreak_watch_pool"
EARLY_KIND = "stage_ltf_preentry_window"
CANCEL_KIND = "stage_ltf_preentry_cancel"
EARLY_MARK = "小周期 2 根早鸟确认（大周期 3 根未满）"
FAKE_MARK = "防假破"
HTF_TFS = ("1h", "4h")
LTF_OF = {"1h": "15m", "4h": "1h"}
STEP_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _log(log, msg: str) -> None:
    if log:
        log(msg)


def pool_key(item: dict) -> str:
    return "|".join([
        str(item.get("exchange") or "binance"),
        str(item.get("symbol") or ""),
        str(item.get("tf") or item.get("timeframe") or ""),
        str(item.get("side") or "short"),
        str(item.get("H_time") or item.get("H_ms") or ""),
        str(item.get("R_time") or item.get("R_ms") or item.get("rs_t") or ""),
    ])


def legacy_pool_key(item: dict) -> str:
    return "|".join([
        str(item.get("exchange") or "binance"),
        str(item.get("symbol") or ""),
        str(item.get("tf") or item.get("timeframe") or ""),
        str(item.get("side") or "short"),
        str(item.get("H_time") or item.get("H_ms") or ""),
    ])


def _item_rs(item: dict) -> str:
    return str(item.get("R_time") or item.get("R_ms") or item.get("rs_t") or item.get("rs_ms") or "")


def _same_rs(a: dict, b: dict) -> bool:
    ra, rb = _item_rs(a), _item_rs(b)
    if ra and rb:
        return ra == rb
    return True


def migrate_pool_keys(pool: dict) -> dict:
    """Rewrite legacy per-head keys onto (H, RS) keys when the value stores RS."""
    if not isinstance(pool, dict):
        return {}
    out = {}
    for key, item in pool.items():
        if not isinstance(item, dict):
            continue
        new_key = pool_key(item) if _item_rs(item) else str(key)
        prev = out.get(new_key) if isinstance(out.get(new_key), dict) else {}
        merged = dict(prev)
        merged.update(item)
        merged["pool_key"] = new_key
        out[new_key] = merged
    return out


def lookup_pool_item(pool: dict, item: dict) -> tuple[str, dict]:
    """Return (key, prev) matching new key or a same-RS legacy key."""
    key = pool_key(item)
    prev = pool.get(key) if isinstance(pool.get(key), dict) else {}
    if prev:
        return key, prev
    legacy = legacy_pool_key(item)
    old = pool.get(legacy) if isinstance(pool.get(legacy), dict) else {}
    if old and _same_rs(old, item):
        return legacy, old
    return key, {}


def prune_missing_rs_ms(pool: dict, *, log=None) -> int:
    """Evict legacy watch-pool rows that cannot be evaluated without rs_ms.

    PR #37 fail-closed skip remains in evaluate_pool if such a row is ever
    evaluated before this prune runs. Does not change frozen gates.
    """
    if not isinstance(pool, dict):
        return 0
    dropped = 0
    for key, item in list(pool.items()):
        if not isinstance(item, dict):
            pool.pop(key, None)
            dropped += 1
            continue
        if resolve_rs_ms(item) is None:
            pool.pop(key, None)
            dropped += 1
            _log(
                log,
                f"prebreak prune missing rs_ms {item.get('exchange') or '-'} "
                f"{item.get('symbol') or '-'} {item.get('tf') or item.get('timeframe') or '-'}",
            )
    return dropped


def load_pool(state: dict | None, *, log=None) -> dict:
    st = state if isinstance(state, dict) else {}
    pool = st.get(POOL_KEY)
    raw = dict(pool) if isinstance(pool, dict) else {}
    migrated = migrate_pool_keys(raw)
    prune_missing_rs_ms(migrated, log=log)
    return migrated


def save_pool(state: dict, pool: dict) -> None:
    if isinstance(state, dict):
        state[POOL_KEY] = pool


def pool_nonempty(state: dict | None = None) -> bool:
    if state is None:
        try:
            import stage_tracking_followup as STF
            state = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        except Exception:
            return False
    return bool(load_pool(state))


def _side_of(row: dict) -> str:
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    if str(row.get("pattern") or "").lower() in ("ihs", "ihs_long"):
        return "long"
    return "short"


def _ihs_pool_angle(row: dict):
    """T-133: 倒头肩做多标准夹角（公式优先；公式算不出时才用票据已存 neck_standard_angle_deg）。"""
    import math
    import ihs_notify_gate as IG

    theta = None
    if all(row.get(k) is not None for k in ("lt", "y1", "rt", "y2", "head_low")):
        theta = IG.rounded_standard_neck_angle_deg_ihs(
            row.get("lt"), row.get("y1"), row.get("rt"), row.get("y2"), row.get("head_low")
        )
    if theta is None and row.get("neck_standard_angle_deg") is not None:
        try:
            v = float(row.get("neck_standard_angle_deg"))
            theta = v if math.isfinite(v) else None
        except (TypeError, ValueError):
            theta = None
    return None if theta is None else IG.NSP.round_to_tenth_deg(theta)


def _ihs_angle_block_reason(row: dict) -> str:
    """T-133: 倒头肩做多夹角门 [-9.0°, +6.0°]（含边界）。算不出角度时 Fail-Closed 拦截。"""
    import ihs_notify_gate as IG

    theta = _ihs_pool_angle(row)
    if theta is None:
        return "angle_missing"
    if not IG.standard_angle_in_band(theta):
        lo, hi = IG.NECK_STANDARD_ANGLE_BAND
        return f"angle_out_of_band theta={float(theta):+.1f} band=[{lo:+.1f},{hi:+.1f}]"
    return ""


def _passes_frozen_gates(row: dict, *, log=None) -> bool:
    """Reuse existing frozen gates. Does not retune any threshold."""
    try:
        import same_hr_ls as SHLS
        import neck_slope_priority as NSP
        import pattern_quality as PQ
    except Exception as ex:
        _log(log, f"[ERROR] prebreak gate import failed err={type(ex).__name__}: {ex}")
        return False
    rr = row.get("rr")
    try:
        if rr is None or float(rr) + 1e-12 < float(SHLS.RR_MIN):
            return False
    except (TypeError, ValueError):
        return False
    try:
        bad, _why = PQ.is_hard_structure_unqualified(row)
        if bad:
            return False
    except Exception:
        pass
    if _side_of(row) == "long":
        # T-133：倒头肩做多按镜像夹角门 [-9.0°, +6.0°]；缺坐标算不出角度时 Fail-Closed。
        try:
            _why = _ihs_angle_block_reason(row)
        except Exception as ex:
            _log(log, f"[ERROR] prebreak ihs angle gate failed {row.get('symbol')} err={type(ex).__name__}: {ex}")
            return False
        if _why:
            _log(log, f"[angle-gate] prebreak ingest skip ihs {row.get('exchange')} {row.get('symbol')} {row.get('tf') or row.get('timeframe')} reason={_why}")
            return False
    else:
        theta = None
        try:
            theta = NSP.rounded_standard_angle_from_row(row)
            if theta is not None:
                lo, hi = NSP.standard_angle_band()
                if not (lo <= float(theta) <= hi):
                    return False
        except Exception as ex:
            _log(log, f"[ERROR] prebreak angle gate failed {row.get('symbol')} err={type(ex).__name__}: {ex}")
            return False
    if row.get("htf_strict_blocked") is True:
        return False
    if row.get("notify_blocked_by_cull") or str(row.get("pattern_cull_status") or "").startswith("淘汰"):
        return False
    if row.get("pattern_cull") is True or "淘汰" in str(row.get("status") or ""):
        return False
    return True


def _cull_reason_on_frame(row: dict, df, df_up=None) -> str:
    """T-132：入池前在本轮 K 线上跑既有形态淘汰判定（不改任何门槛）。

    只在副本上计算，不改入池票据字段。计算异常时不据此拒入池，发送前仍有兜底。
    """
    try:
        import first_break_prep as FBP
        import pattern_cull_and_score100 as PCS
        probe = dict(row)
        if df is not None:
            FBP.align_prep_row_to_df(probe, df)
        PCS.attach_cull_and_score100(probe, df, df_htf=df_up, htf_fetch=False)
        return FBP.prep_row_cull_reason(probe) or PCS.row_pattern_cull_reason(probe, df=df)
    except Exception:
        # Fail-closed: an unevaluable candidate must not enter the pool.
        return "pattern_cull_recheck_error"


def _watch_row_from_htf(exchange: str, symbol: str, tf: str, df, df_up=None) -> list[dict]:
    import scan_htf as HTF
    from hs_backtest import add_indicators

    if df is None or len(df) < 60:
        return []
    dfi = df if "atr" in getattr(df, "columns", []) else add_indicators(df)
    dupi = None
    if df_up is not None and len(df_up):
        dupi = df_up if "atr" in getattr(df_up, "columns", []) else add_indicators(df_up)
    rows = HTF.live_rows(symbol, tf, dfi, dupi, nested=False)
    out = []
    for r in rows:
        if str(r.get("status") or "") != HTF.STATUS_WATCH:
            continue
        item = dict(r)
        item["exchange"] = exchange
        item["symbol"] = symbol
        item["tf"] = tf
        item["timeframe"] = tf
        item["side"] = "short"
        item["pattern"] = "hs"
        neck = item.get("break_level") or item.get("neck")
        item["official_entry"] = item.get("official_entry") or neck
        item["entry"] = item.get("entry") or neck
        try:
            import first_break_prep as _FBP
            _FBP.stamp_prep_bar_times(item, dfi)
        except Exception:
            pass
        _stamp_watch_anchors(item, dfi)
        if item.get("rr") is None and neck and item.get("stop") and item.get("target_1h"):
            try:
                brk, stop, t1 = float(neck), float(item["stop"]), float(item["target_1h"])
                if stop > brk:
                    item["rr"] = (brk - t1) / (stop - brk)
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        out.append(item)
    return out


def _watch_row_from_ihs(exchange: str, symbol: str, tf: str, df) -> list[dict]:
    import scan_ihs_long as SIL
    from hs_backtest import add_indicators

    if df is None or len(df) < 60:
        return []
    dfi = df if "atr" in getattr(df, "columns", []) else add_indicators(df)
    SIL.detect(dfi)
    buf = list(getattr(SIL, "IHS_WATCH_BUF", []) or [])
    out = []
    n = len(dfi)
    last = n - 1
    high = dfi["high"].to_numpy(float)
    low = dfi["low"].to_numpy(float)
    close = float(dfi["close"].iloc[-1])
    atr = float(dfi["atr"].iloc[-1]) if "atr" in dfi.columns else None
    for w in buf:
        try:
            lt, rt = int(w["lt"]), int(w["rt"])
            y1, y2 = float(w["y1"]), float(w["y2"])
            t1 = int(dfi["open_time"].iloc[lt]) if "open_time" in dfi.columns else lt
            t2 = int(dfi["open_time"].iloc[rt]) if "open_time" in dfi.columns else rt
            t_last = int(dfi["open_time"].iloc[last]) if "open_time" in dfi.columns else last
            neck = y1 + (y2 - y1) * ((t_last - t1) / (t2 - t1) if t2 != t1 else 0.0)
            rs = int(w["R"])
            rs_low = float(low[rs])
            head_low = float(low[int(w["H"])])
            hgt = float(neck - head_low)
            if hgt <= 0 or atr is None:
                continue
            stop = rs_low - 0.5 * atr
            tp1 = neck + hgt
            if not (stop < neck < tp1):
                continue
            rr = (tp1 - neck) / (neck - stop) if neck != stop else 0.0
            item = {
                "exchange": exchange,
                "symbol": symbol,
                "tf": tf,
                "timeframe": tf,
                "side": "long",
                "pattern": "ihs",
                "status": "观望",
                "L": w.get("L"), "H": w.get("H"), "R": w.get("R"),
                "lt": lt, "rt": rt, "y1": y1, "y2": y2,
                "H_time": None,
                "neck": neck,
                "break_level": neck,
                "official_entry": neck,
                "entry": neck,
                "stop": stop,
                "target_1h": tp1,
                "rs_low": rs_low,
                "head_low": head_low,
                "head_height": hgt,
                "current": close,
                "rr": rr,
            }
            try:
                import scan_15m as SC
                item["H_time"] = SC.to_shanghai(dfi["dt"].iloc[int(w["H"])])
                item["L_time"] = SC.to_shanghai(dfi["dt"].iloc[int(w["L"])])
                item["R_time"] = SC.to_shanghai(dfi["dt"].iloc[int(w["R"])])
            except Exception:
                item["H_time"] = str(w.get("H_ms") or w.get("H"))
            try:
                import first_break_prep as _FBP
                _FBP.stamp_prep_bar_times(item, dfi)
            except Exception:
                pass
            _stamp_watch_anchors(item, dfi)
            out.append(item)
        except Exception:
            continue
    try:
        SIL.IHS_WATCH_BUF.clear()
    except Exception:
        pass
    return out


def _stamp_watch_anchors(item: dict, df) -> dict:
    """Record RS/H/registered bar timestamps used to reject pre-RS false breaks."""
    if not isinstance(item, dict) or df is None or not len(df):
        return item
    n = len(df)
    last = n - 1
    try:
        if "open_time" in df.columns:
            item["registered_bar_ms"] = int(df["open_time"].iloc[last])
    except Exception:
        pass
    try:
        r_i = int(item["R"]) if item.get("R") is not None else None
    except (TypeError, ValueError):
        r_i = None
    try:
        h_i = int(item["H"]) if item.get("H") is not None else None
    except (TypeError, ValueError):
        h_i = None
    if r_i is not None and 0 <= r_i < n and "open_time" in df.columns:
        rs_ms = int(df["open_time"].iloc[r_i])
        item["R_ms"] = rs_ms
        item["rs_ms"] = rs_ms
    if h_i is not None and 0 <= h_i < n and "open_time" in df.columns:
        h_ms = int(df["open_time"].iloc[h_i])
        item["H_ms"] = h_ms
        item["h_ms"] = h_ms
    for idx_key, ms_key in (("lt", "lt_ms"), ("rt", "rt_ms")):
        try:
            i = int(item[idx_key])
        except (TypeError, ValueError, KeyError):
            continue
        if 0 <= i < n and "open_time" in df.columns:
            item[ms_key] = int(df["open_time"].iloc[i])
    return item


def resolve_rs_ms(item: dict) -> int | None:
    if not isinstance(item, dict):
        return None
    for key in ("rs_ms", "R_ms"):
        try:
            if item.get(key) is not None:
                return int(item.get(key))
        except (TypeError, ValueError):
            continue
    return None


def _neck_fn_from_item(item: dict):
    import ltf_preentry_split as LPS

    t1 = item.get("lt_ms")
    t2 = item.get("rt_ms")
    y1 = item.get("y1")
    y2 = item.get("y2")
    flat = item.get("neck") or item.get("break_level") or item.get("official_entry") or item.get("entry")

    def neck_fn(t, _t1=t1, _t2=t2, _y1=y1, _y2=y2, _flat=flat):
        nk = LPS.neck_at_time(_t1, _y1, _t2, _y2, t)
        if nk is not None:
            return float(nk)
        return float(_flat)

    return neck_fn


def _last_close_outside(bars: list, *, side: str, neck_fn) -> bool:
    import ltf_preentry_split as LPS

    if not bars:
        return False
    ordered = sorted(bars, key=lambda r: int(r[0]))
    last = ordered[-1]
    try:
        t = int(last[0])
        close = float(last[4])
        neck = float(neck_fn(t))
    except (TypeError, ValueError, IndexError):
        return False
    return bool(LPS.htf_first_close_outside(side=side, close=close, neck=neck))


def _htf_trigger_is_fresh(htf_first: dict | None, htf_bars: list, rs_ms: int) -> bool:
    """htf_first_close must be one of the most recent 1-2 closed HTF bars after RS."""
    if not htf_first or not htf_bars:
        return False
    try:
        trigger_t = int(htf_first.get("t"))
    except (TypeError, ValueError):
        return False
    if trigger_t <= int(rs_ms):
        return False
    after = []
    for b in htf_bars:
        try:
            t = int(b[0])
        except (TypeError, ValueError, IndexError):
            continue
        if t > int(rs_ms):
            after.append(t)
    after = sorted(set(after))
    recent = set(after[-2:])
    return trigger_t in recent


def _watch_still_unbroken(row: dict, df) -> bool:
    """Ingest only right-shoulder-formed structures whose last close is still inside the neck."""
    if df is None or not len(df):
        return False
    if row.get("R") is None or row.get("H") is None or row.get("L") is None:
        return False
    try:
        close = float(df["close"].iloc[-1])
        neck = float(row.get("neck") or row.get("break_level") or row.get("official_entry"))
    except (TypeError, ValueError):
        return False
    side = _side_of(row)
    if side == "long":
        return close <= neck
    return close >= neck


INGEST_MARKS_KEY = "prebreak_ingest_marks"
# Bump when ingest_frame detection / frozen-gate inputs change so stored marks stop skipping.
INGEST_MARKS_VERSION = 1


def last_closed_bar_ts(df) -> int | None:
    """Open time (ms) of the last bar in an already-closed frame, or None if unknown."""
    try:
        if df is None or not len(df) or "open_time" not in df.columns:
            return None
        return int(df["open_time"].iloc[-1])
    except Exception:  # noqa: BLE001
        return None


def _marks_bucket(state: dict | None) -> dict | None:
    if not isinstance(state, dict):
        return None
    blob = state.get(INGEST_MARKS_KEY)
    if not isinstance(blob, dict) or blob.get("v") != INGEST_MARKS_VERSION:
        return None
    marks = blob.get("marks")
    return marks if isinstance(marks, dict) else None


def ingest_mark_key(exchange: str, symbol: str, tf: str) -> str:
    return f"{exchange}|{symbol}|{str(tf).lower()}"


def ingest_unchanged(state: dict | None, *, exchange: str, symbol: str, tf: str, df) -> bool:
    """True when this 1H/4H frame's last closed bar was already ingested under the same rules version.

    Never skips 15m or any non-HTF timeframe, and never skips when the bar timestamp is unknown.
    """
    tf_l = str(tf).lower()
    if tf_l not in HTF_TFS:
        return False
    ts = last_closed_bar_ts(df)
    if ts is None:
        return False
    marks = _marks_bucket(state)
    if marks is None:
        return False
    prev = marks.get(ingest_mark_key(exchange, symbol, tf_l))
    try:
        return prev is not None and int(prev) == ts
    except (TypeError, ValueError):
        return False


def record_ingest_mark(state: dict | None, *, exchange: str, symbol: str, tf: str, df) -> None:
    """Remember the last closed 1H/4H bar that was ingested for (exchange, symbol, tf)."""
    tf_l = str(tf).lower()
    if not isinstance(state, dict) or tf_l not in HTF_TFS:
        return
    ts = last_closed_bar_ts(df)
    if ts is None:
        return
    blob = state.get(INGEST_MARKS_KEY)
    if not isinstance(blob, dict) or blob.get("v") != INGEST_MARKS_VERSION or not isinstance(blob.get("marks"), dict):
        blob = {"v": INGEST_MARKS_VERSION, "marks": {}}
        state[INGEST_MARKS_KEY] = blob
    blob["marks"][ingest_mark_key(exchange, symbol, tf_l)] = ts


def ingest_frame(pool: dict, *, exchange: str, symbol: str, tf: str, df, df_up=None, log=None) -> int:
    added = 0
    tf = str(tf).lower()
    if tf not in HTF_TFS:
        return 0
    rows = []
    try:
        rows.extend(_watch_row_from_htf(exchange, symbol, tf, df, df_up=df_up))
    except Exception as ex:
        _log(log, f"[ERROR] prebreak short watch detect {exchange} {symbol} {tf} err={type(ex).__name__}: {ex}\n{traceback.format_exc()}")
    try:
        rows.extend(_watch_row_from_ihs(exchange, symbol, tf, df))
    except Exception as ex:
        _log(log, f"[ERROR] prebreak long watch detect {exchange} {symbol} {tf} err={type(ex).__name__}: {ex}\n{traceback.format_exc()}")
    for row in rows:
        if str(row.get("status") or "") not in ("观望", "watch", ""):
            continue
        if not _watch_still_unbroken(row, df):
            continue
        if resolve_rs_ms(row) is None:
            _stamp_watch_anchors(row, df)
        if resolve_rs_ms(row) is None:
            _log(log, f"prebreak ingest skip missing rs_ms {exchange} {symbol} {tf}")
            continue
        if not _passes_frozen_gates(row, log=log):
            continue
        _cull_why = _cull_reason_on_frame(row, df, df_up=df_up)
        if _cull_why:
            _log(log, f"[tg-cull-guard] prebreak ingest skip culled {exchange} {symbol} {tf} reason={_cull_why}")
            continue
        key, prev = lookup_pool_item(pool, row)
        if key != pool_key(row) and key in pool:
            pool.pop(key, None)
        key = pool_key(row)
        item = dict(prev)
        item.update(row)
        item["pool_key"] = key
        item["updated_ms"] = int(time.time() * 1000)
        item.setdefault("early_bird_sent", bool(prev.get("early_bird_sent")))
        item.setdefault("first_break_prep_sent", bool(prev.get("first_break_prep_sent")))
        item.setdefault("cancelled", False)
        if _side_of(item) == "long":
            # T-133：审计用，写入倒头肩标准夹角（不参与其它判定）。
            try:
                _ang = _ihs_pool_angle(item)
                if _ang is not None:
                    item["neck_standard_angle_deg"] = _ang
            except Exception:
                pass
        pool[key] = item
        added += 1
    return added


def _state_differs_from_disk(STF, state: dict) -> bool:
    """True when writing ``state`` would change the on-disk stage state (or the file is absent/unreadable)."""
    import json
    from pathlib import Path

    try:
        path = Path(STF.STATE_PATH)
        if not path.exists():
            return True
        disk = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return True
    return disk != state


def refresh_from_scan(*, bars_cache: dict | None = None, log=None) -> int:
    """Refresh pool from already-closed 1H frames and cached 4H frames. No notify."""
    import stage_tracking_followup as STF

    state = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    pool = load_pool(state, log=log)
    prune_missing_rs_ms(pool, log=log)
    added = 0
    cache = bars_cache or {}
    seen = set()
    for key, df in list(cache.items()):
        if not isinstance(key, tuple) or len(key) < 3:
            continue
        exchange, symbol, tf = key[0], key[1], str(key[2]).lower()
        if tf != "1h":
            continue
        seen.add((exchange, symbol))
        added += ingest_frame(pool, exchange=exchange, symbol=symbol, tf="1h", df=df, log=log)
        try:
            import kline_cache as KC
            df4 = KC.load_cached(exchange, symbol, "4h")
        except Exception:
            df4 = None
        if df4 is not None and len(df4):
            added += ingest_frame(pool, exchange=exchange, symbol=symbol, tf="4h", df=df4, log=log)
    # Drop pool items whose HTF close already reclaimed inside the neck, or that broke and registered.
    save_pool(state, pool)
    # T-131: scan_runner calls this with bars_cache=None after the 15m scan, which ingests nothing.
    # Skip the multi-MB rewrite when the resulting state equals what is already on disk; any
    # prune / migrate / ingest change (or twin-ticket merge done by _load_stage_state) still writes.
    if _state_differs_from_disk(STF, state):
        STF._atomic_write(STF.STATE_PATH, state)
    _log(log, f"prebreak watch pool refresh added={added} size={len(pool)}")
    return added


def freshness_ok(row: dict) -> tuple[bool, str]:
    """Retry/send only inside the live window: no fib 1.0, RR>=1.0, deviation<=15% stop-dist."""
    import first_break_prep as FBP
    import same_hr_ls as SHLS
    import ltf_preentry_split as LPS

    hit, why = FBP.prep_reached_fib10(row)
    if hit:
        return False, why or "fib10"
    try:
        rr = float(row.get("rr")) if row.get("rr") is not None else None
    except (TypeError, ValueError):
        rr = None
    if rr is None:
        rr_s = FBP._rr(row.get("official_entry") or row.get("entry") or row.get("neck"), row.get("stop"), row.get("target_1h") or row.get("tp1"))
        try:
            rr = float(rr_s)
        except (TypeError, ValueError):
            rr = None
    if rr is None or rr + 1e-12 < float(SHLS.RR_MIN):
        return False, f"rr_below_min rr={rr}"
    side = _side_of(row)
    px = row.get("current") if row.get("current") is not None else row.get("price") or row.get("close")
    neck = row.get("official_entry") or row.get("entry") or row.get("neck")
    dev = LPS.deviation_frac_from_neck(side=side, price=px, neck=neck, stop=row.get("stop"), entry=neck)
    if dev is not None and dev > LPS.NO_CHASE_DEV_FRAC + 1e-12:
        return False, f"deviation_gt_15pct dev={dev}"
    return True, ""


def _fake_break_note(ltf_bars: list, side: str, neck: float) -> str:
    import ltf_preentry_split as LPS
    if not ltf_bars:
        return ""
    ordered = sorted(ltf_bars, key=lambda r: int(r[0]))
    last_i = len(ordered) - 1
    ma = LPS.vol_ma(ordered, last_i)
    info = LPS.classify_ltf_bar(ordered[last_i], side=side, neck=neck, vol_ma20=ma)
    if (not info.get("high_vol")) or (info.get("rev_wick") or 0) > LPS.LTF_REV_WICK_MAX or info.get("wick_only"):
        return FAKE_MARK
    return ""


def _bars_from_df(df) -> list:
    if df is None or not len(df):
        return []
    out = []
    for i in range(len(df)):
        t = int(df["open_time"].iloc[i]) if "open_time" in df.columns else i
        out.append([
            t,
            float(df["open"].iloc[i]),
            float(df["high"].iloc[i]),
            float(df["low"].iloc[i]),
            float(df["close"].iloc[i]),
            float(df["volume"].iloc[i]) if "volume" in df.columns else 0.0,
        ])
    return out



def post_rs_extreme_broken(item: dict, df, *, side: str) -> bool:
    """Reuse the scan's own watch invalidation on a pooled item (no new threshold).

    scan_v6.py:305 / scan_htf.py:238 (short): max(high[R:t+1]) > high[R] -> structure dropped.
    scan_ihs_long.py:136 (long mirror): min(low[R:t+1]) < low[R] -> structure dropped.
    The pool kept items the scan had already dropped; this re-applies that same rule.
    """
    if df is None or not len(df) or not isinstance(item, dict):
        return False
    try:
        R = int(item["R"])
    except (TypeError, ValueError, KeyError):
        return False
    n = len(df)
    if not (0 <= R < n):
        return False
    if side == "long":
        low = df["low"].to_numpy(dtype=float)
        return bool(float(np.min(low[R:n])) < float(low[R]) - 1e-15)
    high = df["high"].to_numpy(dtype=float)
    return bool(float(np.max(high[R:n])) > float(high[R]) + 1e-15)


def evaluate_pool(
    *,
    state: dict | None = None,
    now_ms: int | None = None,
    fetch_ltf: Callable | None = None,
    fetch_htf: Callable | None = None,
    post_fn: Callable | None = None,
    log=None,
    injected: dict | None = None,
) -> dict:
    """Evaluate pool items. injected maps pool_key -> {ltf_bars, htf_bars} for tests."""
    import first_break_prep as FBP
    import ltf_preentry_split as LPS
    import stage_tracking_followup as STF

    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    own_state = state is None
    if state is None:
        state = STF._load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    pool = load_pool(state, log=log)
    prune_missing_rs_ms(pool, log=log)
    report = {"evaluated": 0, "early_bird": 0, "cancelled": 0, "voided": 0, "errors": []}
    injected = injected or {}
    for key, item in list(pool.items()):
        if not isinstance(item, dict) or item.get("cancelled") or item.get("voided"):
            continue
        report["evaluated"] += 1
        tf = str(item.get("tf") or item.get("timeframe") or "").lower()
        side = _side_of(item)
        symbol = item.get("symbol")
        exchange = item.get("exchange") or "binance"
        try:
            inj = injected.get(key) or {}
            ltf_tf = LTF_OF.get(tf)
            ltf_bars = inj.get("ltf_bars")
            htf_bars = inj.get("htf_bars")
            if ltf_bars is None and ltf_tf:
                if fetch_ltf:
                    ltf_bars = fetch_ltf(exchange, symbol, ltf_tf, now_ms)
                elif not injected:
                    try:
                        import ltf_retest_confirm as LTF
                        ltf_bars = LTF.fetch_ltf_bars(exchange, symbol, ltf_tf, now_ms, limit=80, timeout_s=5.0)
                    except Exception as _fe:
                        _log(log, f"[ERROR] prebreak LTF fetch {exchange} {symbol} {ltf_tf} err={type(_fe).__name__}: {_fe}")
                        ltf_bars = []
            if htf_bars is None:
                if fetch_htf:
                    htf_bars = fetch_htf(exchange, symbol, tf, now_ms)
                elif not injected:
                    try:
                        import ltf_retest_confirm as LTF
                        htf_bars = LTF.fetch_ltf_bars(exchange, symbol, tf, now_ms, limit=40, timeout_s=5.0)
                    except Exception as _fe:
                        _log(log, f"[ERROR] prebreak HTF fetch {exchange} {symbol} {tf} err={type(_fe).__name__}: {_fe}")
                        htf_bars = []
            ltf_bars = list(ltf_bars or [])
            htf_bars = list(htf_bars or [])
            # T-133：池内既有倒头肩票发送/撤销/错失提示前复查镜像夹角门，出带或算不出角度一律不发、不画图。
            # 缺 rs_ms 的旧票仍走下方既有 missing rs_ms Fail-Closed 跳过（不发任何渠道）。
            if side == "long" and resolve_rs_ms(item) is not None:
                try:
                    _ang_why = _ihs_angle_block_reason(item)
                except Exception as _ang_ex:
                    _ang_why = f"angle_gate_error {type(_ang_ex).__name__}: {_ang_ex}"
                if _ang_why:
                    if not item.get("blocked_angle"):
                        item["blocked_angle"] = True
                        item["blocked_angle_reason"] = _ang_why
                        pool[key] = item
                    report["blocked_angle"] = int(report.get("blocked_angle") or 0) + 1
                    _log(log, f"[angle-gate] prebreak skip ihs {exchange} {symbol} {tf} reason={_ang_why} (no chart, no notify)")
                    continue
            neck = float(item.get("neck") or item.get("break_level") or item.get("official_entry"))
            neck_fn = _neck_fn_from_item(item)
            rs_ms = resolve_rs_ms(item)
            # 池内续评：扫描识别本身已在右肩后出现更高高点（做多镜像：更低低点）时丢弃该结构
            # （scan_v6.py:305 / scan_htf.py:238 / scan_ihs_long.py:136）。池子此前不复查，
            # 导致扫描已丢弃的旧结构仍存活并触发预备/小周期前置回踩窗口推送（DOT 1H 12-25）。
            if rs_ms is not None:
                try:
                    import first_break_prep as _FBP2
                    _pdf = inj.get("htf_df")
                    if _pdf is None:
                        _pdf = _FBP2.fetch_prep_klines(dict(item, timeframe=tf))
                    if _pdf is not None and len(_pdf):
                        _probe = dict(item)
                        _probe["timeframe"] = tf
                        _FBP2.align_prep_row_to_df(_probe, _pdf)
                        if post_rs_extreme_broken(_probe, _pdf, side=side):
                            item["voided"] = True
                            item["void_reason"] = "post_rs_extreme_broken_scan_rule"
                            pool[key] = item
                            report["voided"] += 1
                            _log(log, f"[scan-rule] prebreak void {exchange} {symbol} {tf} post-RS extreme broken (no chart, no notify)")
                            continue
                except Exception as _pp_ex:
                    _log(log, f"[WARN] prebreak post-RS scan-rule check {exchange} {symbol} {tf} err={type(_pp_ex).__name__}: {_pp_ex}")
            fib_row = dict(item)
            if ltf_bars:
                last = ltf_bars[-1]
                fib_row["high"] = last[2]
                fib_row["low"] = last[3]
                fib_row["close"] = last[4]
                fib_row["current"] = last[4]
            hit, why = FBP.prep_reached_fib10(fib_row)
            if hit and side == "long" and resolve_rs_ms(item) is None:
                # T-133：缺 rs_ms 的倒头肩旧票若夹角出带/算不出，也不发 missed_fib10 提示。
                try:
                    _ang_why0 = _ihs_angle_block_reason(item)
                except Exception as _ang_ex0:
                    _ang_why0 = f"angle_gate_error {type(_ang_ex0).__name__}: {_ang_ex0}"
                if _ang_why0:
                    hit = False
                    _log(log, f"[angle-gate] prebreak skip missed_fib10 ihs {exchange} {symbol} {tf} reason={_ang_why0}")
            if hit:
                # T-132：已在池内的淘汰票据不发 missed_fib10 提示。
                _mc = ""
                try:
                    _probe = dict(item)
                    _probe = FBP.enrich_prep_row(_probe, df=inj.get("htf_df"), render_chart=False)
                    _mc = FBP.prep_row_cull_reason(_probe) or FBP.prep_row_cull_reason(item)
                except Exception:
                    _mc = FBP.prep_row_cull_reason(item)
                if _mc:
                    item["voided"] = True
                    item["void_reason"] = why
                    item["culled_pattern"] = True
                    item["culled_reason"] = _mc
                    pool[key] = item
                    report["voided"] += 1
                    _log(log, f"[tg-cull-guard] prebreak skip missed_fib10 for culled {exchange} {symbol} {tf} reason={_mc}")
                    continue
                if item.get("pattern_cull") is True or item.get("notify_blocked_by_cull") is True:
                    item["voided"] = True
                    item["void_reason"] = why
                    pool[key] = item
                    report["voided"] += 1
                    continue
                item["voided"] = True
                item["void_reason"] = why
                pool[key] = item
                report["voided"] += 1
                _log(log, f"prebreak missed fib10 {exchange} {symbol} {tf} {why}")
                if post_fn and not item.get("missed_fib10_notice_emitted"):
                    try:
                        payload = FBP.build_missed_fib10_payload(item)
                        status, style, _ex = post_fn(payload)
                        sent = (200 <= int(status or 0) < 300) or style in ("idempotent_skip", "ledger")
                        if sent:
                            item["missed_fib10_notice_emitted"] = True
                            pool[key] = item
                    except Exception as _me:
                        _log(log, f"[ERROR] prebreak missed_fib10_notice {exchange} {symbol} {tf} err={type(_me).__name__}: {_me}")
                continue
            if rs_ms is None:
                _log(log, f"prebreak skip missing rs_ms {exchange} {symbol} {tf}")
                continue
            start_ms = int(rs_ms) + 1
            ltf_hit = LPS.find_ltf_two_bar_trigger(ltf_bars, side=side, neck_fn=neck_fn, start_ms=start_ms)
            htf_first = LPS.find_htf_first_close(htf_bars, side=side, neck_fn=neck_fn, tb_ms=start_ms)
            if htf_first and not _htf_trigger_is_fresh(htf_first, htf_bars, rs_ms):
                htf_first = None
            if htf_first and not _last_close_outside(htf_bars, side=side, neck_fn=neck_fn):
                htf_first = None
            if ltf_hit and not _last_close_outside(ltf_bars, side=side, neck_fn=neck_fn):
                ltf_hit = None
            # HTF close back inside neck after an early-bird window → cancel.
            if item.get("early_bird_sent") and htf_bars:
                last_h = htf_bars[-1]
                cl = float(last_h[4])
                inside = cl >= neck if side == "short" else cl <= neck
                if inside:
                    item["cancelled"] = True
                    item["cancel_reason"] = "htf_close_reclaim"
                    pool[key] = item
                    report["cancelled"] += 1
                    if post_fn and not item.get("cancel_sent"):
                        reason = "htf_close_reclaim"
                        reason_cn = "大周期收盘收回颈内，未能站稳颈外"
                        direction = "倒头肩做多" if side == "long" else "头肩顶做空"
                        text = (
                            f"{exchange} {symbol} {tf} {direction}\n"
                            f"回踩窗口撤销，拆单作废\n"
                            f"原因：{reason_cn}\n"
                            f"只通知不下单"
                        )
                        payload = FBP.json_safe({
                            "kind": CANCEL_KIND,
                            "cancel_reason": reason,
                            "signals": [dict(
                                item,
                                kind=CANCEL_KIND,
                                text=text,
                                timeframe=tf,
                                side=side,
                                cancel_reason=reason,
                                ltf_preentry_cancel_reason=reason,
                            )],
                            "text": text,
                            "push": True,
                        })
                        post_fn(payload)
                        item["cancel_sent"] = True
                        pool[key] = item
                    _log(log, f"prebreak cancel htf reclaim {exchange} {symbol} {tf}")
                    continue
            # T-132：池内既有淘汰票据（入池时未判定）在触发前先剔除，不绘图、不发任何渠道。
            if item.get("culled_pattern") is True:
                continue
            trigger = None
            if ltf_hit:
                trigger = "ltf_two_bar_body"
            elif htf_first:
                trigger = "htf_first_close"
            if not trigger:
                continue
            send_row = dict(item)
            send_row["timeframe"] = tf
            send_row["tf"] = tf
            send_row["side"] = side
            send_row["early_bird"] = trigger == "ltf_two_bar_body"
            send_row["ltf_preentry_trigger"] = trigger
            try:
                prep_df = inj.get("htf_df")
                send_row = FBP.enrich_prep_row(send_row, df=prep_df)
            except Exception as _en_ex:
                _log(log, f"[WARN] prebreak prep enrich {exchange} {symbol} {tf} err={type(_en_ex).__name__}: {_en_ex}")
            _cull_why = FBP.prep_row_cull_reason(send_row)
            if _cull_why:
                item["culled_pattern"] = True
                item["culled_reason"] = _cull_why
                pool[key] = item
                report["culled"] = int(report.get("culled") or 0) + 1
                _log(log, f"[tg-cull-guard] prebreak skip culled {exchange} {symbol} {tf} trigger={trigger} reason={_cull_why} (no chart, no notify)")
                continue
            fake = _fake_break_note(ltf_bars, side, neck) if ltf_bars else ""
            if fake:
                send_row["fake_break_caution"] = fake
            ok, fresh_why = freshness_ok(send_row)
            if not ok:
                item["abandoned"] = True
                item["abandon_reason"] = fresh_why
                pool[key] = item
                _log(log, f"prebreak abandon stale {exchange} {symbol} {tf} {fresh_why}")
                continue
            already = item.get("early_bird_sent") if trigger == "ltf_two_bar_body" else item.get("first_break_prep_sent")
            if already:
                continue
            text = FBP.build_prep_text(send_row)
            extra = []
            if trigger == "ltf_two_bar_body":
                extra.append(EARLY_MARK)
            if fake:
                extra.append(fake)
            try:
                LPS.attach_to_row(send_row, htf_bars=htf_bars, ltf_bars=ltf_bars, now_ms=now_ms)
                for ln in send_row.get("ltf_preentry_lines") or []:
                    extra.append(str(ln))
            except Exception as ex:
                _log(log, f"[ERROR] prebreak scheme-A attach {exchange} {symbol} {tf} err={type(ex).__name__}: {ex}\n{traceback.format_exc()}")
            if extra:
                text = text + "\n" + "\n".join(extra)
            kind = EARLY_KIND if trigger == "ltf_two_bar_body" else FBP.PREP_KIND
            sig = dict(send_row, kind=kind, text=text, push=True)
            payload = {
                "kind": kind,
                "signals": [sig],
                "text": text,
                "notify_lines": [text],
                "push": True,
            }
            chart = sig.get("chart_path") or sig.get("chart")
            if chart:
                payload["chart"] = chart
                payload["chart_path"] = chart
            if isinstance(sig.get("chart_spec"), dict):
                payload["chart_spec"] = sig.get("chart_spec")
            payload = FBP.json_safe(payload)
            sent = False
            if post_fn:
                try:
                    status, style, _ex = post_fn(payload)
                    sent = (200 <= int(status or 0) < 300) or style in ("idempotent_skip", "ledger")
                except Exception as ex:
                    report["errors"].append(str(ex))
                    _log(log, f"[ERROR] prebreak notify send failed {exchange} {symbol} {tf} err={type(ex).__name__}: {ex}\n{traceback.format_exc()}")
                    sent = False
            if sent:
                if trigger == "ltf_two_bar_body":
                    item["early_bird_sent"] = True
                    report["early_bird"] += 1
                else:
                    item["first_break_prep_sent"] = True
                pool[key] = item
            else:
                # Stay unmarked so the next 60s round can retry while freshness holds.
                pool[key] = item
                _log(log, f"prebreak notify retry later {exchange} {symbol} {tf} trigger={trigger}")
        except Exception as ex:
            report["errors"].append(f"{key}:{type(ex).__name__}:{ex}")
            _log(
                log,
                f"[ERROR] prebreak scheme-A evaluate failed {exchange} {symbol} {tf} "
                f"err={type(ex).__name__}: {ex}\n{traceback.format_exc()}",
            )
    save_pool(state, pool)
    if own_state:
        STF._atomic_write(STF.STATE_PATH, state)
    return report
