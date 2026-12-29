"""PR-4: 1H-only dual early-exit warnings E1 / E2 with shadow comparison bookkeeping.

Frozen spec: SYSTEM_REVISION_FINAL.md section 3.3 and PR-4 row (SanDong 2026-12-28 approved).

- Only tf == "1h" tickets (15m / 4H untouched). Short and long are exact mirrors.
- E1 (main promotion candidate): before TP1, any closed 1H bar whose reverse body
  >= 1.5 x ATR14. Short reverse body = close - open; long reverse body = open - close.
- E2 (independent observation): before TP1, >= 4 closed 1H bars since window start,
  4 consecutive closed bars without a new favourable extreme, price never reached
  0.5 x TP1 (halfway entry -> TP1), and close back on the unfavourable side of the
  neckline (short: close > neck; long: close < neck).
- Pure warning + comparison bookkeeping. Never closes a ticket, never changes the official
  stop (RS +/- 0.5 x ATR14), TP ladder, or any frozen gate. Nothing here sends a message.
- Shadow exit accounting for the warning group: 1H close +/- 0.05% slippage, 0.15% round-trip fee.
- Switch HS_1H_EARLY_EXIT_WARN default 1; set 0 for instant rollback (no evaluation, no writes).

Definitions follow the locked counterfactual (counterfactual.py sim_multi_tp):
window starts at the bar after the neck-break bar tb; on each bar SL is checked before TP,
and early exits are only evaluated while TP1 has not been hit and the stop has not been hit.
ATR14 = production hs_backtest.atr (rolling mean of 14 TR), falling back to the ticket's
stored atr14 when history is short.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
from zoneinfo import ZoneInfo

ENV = "HS_1H_EARLY_EXIT_WARN"
TF_ONLY = "1h"
STEP_1H = 3_600_000
E1_BODY_ATR_MULT = 1.5
E2_BARS = 4
E2_HALF_TP_FRAC = 0.5
SHADOW_SLIPPAGE = 0.0005
SHADOW_FEE_RT = 0.0015
RECORD_KEY = "early_exit_1h"
BJ = ZoneInfo("Asia/Shanghai")

_OFF = {"0", "false", "no", "off"}


def enabled(env: dict | None = None) -> bool:
    src = env if env is not None else os.environ
    return str(src.get(ENV, "1")).strip().lower() not in _OFF


def _f(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        if not math.isfinite(x):
            return None
        return x
    except (TypeError, ValueError):
        return None


def _bj(ms) -> str | None:
    try:
        if ms is None:
            return None
        return _dt.datetime.fromtimestamp(int(ms) / 1000, BJ).strftime("%Y-%m-%d %H:%M")
    except Exception:  # noqa: BLE001
        return None


def ticket_side(x: dict) -> str:
    side = str(x.get("side") or (x.get("row") or {}).get("side") or "").lower()
    if side == "long" or str(x.get("signal_id") or "").startswith("ihs-long"):
        return "long"
    return "short"


def canonical_sid(x: dict) -> str:
    try:
        import notify_router as _NR
        sid = _NR.canonical_signal_id(x, x.get("row") if isinstance(x.get("row"), dict) else None)
        if sid:
            return str(sid)
    except Exception:  # noqa: BLE001
        pass
    return str(x.get("signal_id") or x.get("event_id") or "")


def _atr_series(bars: list) -> list:
    n = len(bars)
    out: list = [None] * n
    if n < 15:
        return out
    try:
        import numpy as np
        from hs_backtest import atr as _atr14
        h = np.array([float(b[2]) for b in bars])
        l = np.array([float(b[3]) for b in bars])
        c = np.array([float(b[4]) for b in bars])
        arr = _atr14(h, l, c, 14)
        for i in range(n):
            v = _f(arr[i])
            out[i] = v if (v is not None and v > 0) else None
    except Exception:  # noqa: BLE001
        return [None] * n
    return out


def _neck_at(x: dict, t: int):
    t1, y1, t2, y2 = _f(x.get("t1")), _f(x.get("y1")), _f(x.get("t2")), _f(x.get("y2"))
    if None in (t1, y1, t2, y2) or t2 == t1:
        return None
    return y1 + (y2 - y1) * (t - t1) / (t2 - t1)


def _shadow_exit(side: str, close_px: float, entry: float, risk: float) -> tuple[float, float]:
    if side == "short":
        px = close_px * (1.0 + SHADOW_SLIPPAGE)
        r = (entry - px) / risk
    else:
        px = close_px * (1.0 - SHADOW_SLIPPAGE)
        r = (px - entry) / risk
    r -= SHADOW_FEE_RT * entry / risk
    return px, r


def _rr_at(side: str, px: float, stop: float, tp1: float) -> float | None:
    risk = (stop - px) if side == "short" else (px - stop)
    reward = (px - tp1) if side == "short" else (tp1 - px)
    if risk <= 0:
        return None
    return reward / risk


def _warn_text(tag: str, x: dict, side: str, detail: str, close_px: float, shadow_px: float, shadow_r: float,
               rr_now: float | None = None) -> str:
    side_cn = "做多" if side == "long" else "做空"
    rr_s = f"当前收盘至TP1盈亏比 {rr_now:.2f}。" if rr_now is not None else "当前收盘至TP1盈亏比 0.00（已越过止损侧）。"
    return (
        f"{x.get('exchange')} {x.get('symbol')} 1h {side_cn} 1H专属早退预警 {tag}：{detail}。"
        f"1H收盘 {close_px:.8g}，影子对照离场价 {shadow_px:.8g}（含0.05%滑点），"
        f"影子对照 {shadow_r:+.2f}R（扣0.15%往返费）。" + rr_s +
        f"仅预警与对照记账，不自动平仓，不改官方止损与分批止盈，主周期破站回线不关票。"
    )


def evaluate(x: dict, bars: list, ticket_state: dict | None = None, *, env: dict | None = None) -> dict | None:
    """Return the E1/E2 shadow record for a 1H ticket, or None when not applicable."""
    if not enabled(env):
        return None
    if not isinstance(x, dict) or str(x.get("tf") or "").lower() != TF_ONLY:
        return None
    if x.get("nested_signal") or (isinstance(x.get("row"), dict) and x["row"].get("nested_signal")):
        return None
    ts = ticket_state if isinstance(ticket_state, dict) else {}
    side = ticket_side(x)
    short = side == "short"
    rec: dict = {
        "signal_id": canonical_sid(x),
        "source_signal_id": str(x.get("signal_id") or ""),
        "event_id": str(x.get("event_id") or ""),
        "exchange": x.get("exchange"),
        "symbol": x.get("symbol"),
        "tf": TF_ONLY,
        "side": side,
        "mode": "warn_and_shadow_only",
        "auto_close": False,
        "switch": ENV,
        "shadow_slippage_pct": SHADOW_SLIPPAGE * 100,
        "shadow_fee_rt_pct": SHADOW_FEE_RT * 100,
        "e1_triggered": False,
        "e2_triggered": False,
    }
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    entry = _f(x.get("entry"))
    if entry is None:
        entry = _f(row.get("official_entry")) or _f(row.get("entry"))
    stop = _f(x.get("stop"))
    if stop is None:
        stop = _f(row.get("stop"))
    tp1 = _f(x.get("tp1"))
    if tp1 is None:
        tp1 = _f(row.get("target_1h"))
    tb = _f(x.get("tb"))
    if entry is None or stop is None or tp1 is None or tb is None:
        rec["status"] = "missing_levels"
        return rec
    risk = (stop - entry) if short else (entry - stop)
    tp_dist = (entry - tp1) if short else (tp1 - entry)
    if risk <= 0 or tp_dist <= 0 or entry <= 0:
        rec["status"] = "invalid_levels"
        return rec
    rec.update(entry_px=entry, stop_px=stop, tp1_px=tp1, risk=risk)
    if not bars:
        rec["status"] = "missing_bars"
        return rec

    clean = []
    for b in bars:
        try:
            t, o, h, l, c = int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        except Exception:  # noqa: BLE001
            continue
        if not all(math.isfinite(v) for v in (o, h, l, c)):
            continue
        clean.append((t, o, h, l, c))
    clean.sort(key=lambda b: b[0])
    if not clean:
        rec["status"] = "missing_bars"
        return rec

    tb = int(tb)
    idx_tb = None
    for i, b in enumerate(clean):
        if b[0] == tb:
            idx_tb = i
            break
    if idx_tb is not None:
        i0 = idx_tb + 1
        pre_i = idx_tb
    else:
        i0 = next((i for i, b in enumerate(clean) if b[0] > tb), len(clean))
        pre_i = i0 - 1
    rec["window_start_ms"] = clean[i0][0] if i0 < len(clean) else None
    if i0 >= len(clean):
        rec["status"] = "no_post_break_bars"
        rec["original_status"] = "open"
        return rec

    atrs = _atr_series([list(b) for b in clean])
    fallback_atr = _f(x.get("atr14")) or _f(row.get("atr14"))

    if pre_i >= 0:
        ext_val = clean[pre_i][3] if short else clean[pre_i][2]
    else:
        ext_val = math.inf if short else -math.inf
    last_new = -1
    reached_half = False
    half_tp = entry - E2_HALF_TP_FRAC * tp_dist if short else entry + E2_HALF_TP_FRAC * tp_dist
    rec["half_tp_px"] = half_tp

    original = {"original_status": "open", "original_exit_reason": None, "original_exit_px": None,
                "original_exit_ms": None, "original_R": None}
    window_end_reason = None
    last_close = None
    last_close_ms = None
    n_eval = 0

    for j, i in enumerate(range(i0, len(clean))):
        t, o, h, l, c = clean[i]
        cms = t + STEP_1H
        if (h >= stop) if short else (l <= stop):
            original.update(original_status="closed", original_exit_reason="stop_hit", original_exit_px=stop,
                            original_exit_ms=cms, original_R=-1.0 - SHADOW_FEE_RT * entry / risk)
            window_end_reason = "stop_hit"
            break
        if (l <= tp1) if short else (h >= tp1):
            original.update(original_status="tp1_reached", original_exit_reason="tp1_hit", original_exit_px=tp1,
                            original_exit_ms=cms, original_R=tp_dist / risk - SHADOW_FEE_RT * entry / risk)
            window_end_reason = "tp1_hit"
            break
        n_eval += 1
        last_close, last_close_ms = c, cms

        if short:
            if l < ext_val:
                ext_val, last_new = l, j
            if l <= half_tp:
                reached_half = True
        else:
            if h > ext_val:
                ext_val, last_new = h, j
            if h >= half_tp:
                reached_half = True

        if not rec["e2_triggered"] and (j + 1) >= E2_BARS and (j - last_new) >= E2_BARS and not reached_half:
            nl = _neck_at(x, t)
            if nl is not None and ((c > nl) if short else (c < nl)):
                px, r = _shadow_exit(side, c, entry, risk)
                detail = (
                    f"连续 {E2_BARS} 根已收盘1H未创新{'低' if short else '高'}、未达0.5×TP1，"
                    f"且收盘站回颈线{'上方' if short else '下方'}（颈线 {nl:.8g}）"
                )
                rec.update(
                    e2_triggered=True, e2_bar_open_ms=t, e2_close_ms=cms, e2_close_bj=_bj(cms),
                    e2_close_px=c, e2_neck_px=nl, e2_bars_since_new_extreme=j - last_new,
                    e2_reached_half_tp=False, e2_shadow_exit_px=px, e2_shadow_R=r,
                    e2_warning_text=_warn_text("E2", x, side, detail, c, px, r, _rr_at(side, c, stop, tp1)),
                )

        if not rec["e1_triggered"]:
            atr_i = atrs[i] if i < len(atrs) else None
            atr_src = "rolling14"
            if atr_i is None and fallback_atr and fallback_atr > 0:
                atr_i, atr_src = fallback_atr, "ticket_atr14"
            if atr_i is not None and atr_i > 0:
                body = (c - o) if short else (o - c)
                if body >= E1_BODY_ATR_MULT * atr_i:
                    px, r = _shadow_exit(side, c, entry, risk)
                    detail = (
                        f"未达TP1前出现已收盘1H反向{'阳' if short else '阴'}实体 {body:.8g}"
                        f" ≥ 1.5×ATR14（ATR14 {atr_i:.8g}，实体/ATR {body / atr_i:.2f}）"
                    )
                    rec.update(
                        e1_triggered=True, e1_bar_open_ms=t, e1_close_ms=cms, e1_close_bj=_bj(cms),
                        e1_open_px=o, e1_close_px=c, e1_body=body, e1_atr14=atr_i, e1_atr_source=atr_src,
                        e1_body_atr_mult=body / atr_i, e1_shadow_exit_px=px, e1_shadow_R=r,
                        e1_warning_text=_warn_text("E1", x, side, detail, c, px, r, _rr_at(side, c, stop, tp1)),
                    )

    if original["original_status"] == "open" and last_close is not None:
        mtm = ((entry - last_close) if short else (last_close - entry)) / risk
        original.update(original_exit_reason="open_mark_to_market", original_exit_px=last_close,
                        original_exit_ms=last_close_ms, original_R=mtm - SHADOW_FEE_RT * entry / risk)
    original["original_exit_bj"] = _bj(original["original_exit_ms"])
    term = ts.get("terminal_reason")
    if term:
        original["ticket_terminal_reason"] = str(term)
    rec.update(original)
    rec["window_end_reason"] = window_end_reason
    rec["bars_evaluated"] = n_eval
    rec["status"] = "ok"
    if rec["e1_triggered"] and original["original_R"] is not None:
        rec["e1_minus_original_R"] = rec["e1_shadow_R"] - original["original_R"]
    if rec["e2_triggered"] and original["original_R"] is not None:
        rec["e2_minus_original_R"] = rec["e2_shadow_R"] - original["original_R"]
    return rec


def merge_record(prev: dict | None, new: dict | None) -> dict | None:
    """Idempotent merge: a recorded first E1/E2 trigger is never rewritten by a later run."""
    if new is None:
        return prev
    if not isinstance(prev, dict) or not prev:
        return new
    out = dict(new)
    for tag in ("e1", "e2"):
        if prev.get(f"{tag}_triggered") is True:
            for k, v in prev.items():
                if k.startswith(f"{tag}_") and "_minus_" not in k:
                    out[k] = v
    if prev.get("original_status") in ("closed", "tp1_reached") and new.get("original_status") == "open":
        for k, v in prev.items():
            if k.startswith("original_") or k == "window_end_reason":
                out[k] = v
    for tag in ("e1", "e2"):
        if out.get(f"{tag}_triggered") and out.get("original_R") is not None and out.get(f"{tag}_shadow_R") is not None:
            out[f"{tag}_minus_original_R"] = out[f"{tag}_shadow_R"] - out["original_R"]
    if prev.get("first_recorded_bj") or prev.get("updated_bj"):
        out["first_recorded_bj"] = prev.get("first_recorded_bj") or prev.get("updated_bj")
    return out


def apply_to_ticket(x: dict, bars: list, ticket_state: dict, *, env: dict | None = None,
                    now_ms: int | None = None) -> dict | None:
    """Evaluate and persist onto ticket_state[RECORD_KEY]. No-op when disabled or not 1H."""
    if not enabled(env) or not isinstance(ticket_state, dict):
        return None
    rec = evaluate(x, bars, ticket_state, env=env)
    if rec is None:
        return None
    merged = merge_record(ticket_state.get(RECORD_KEY), rec)
    if now_ms is not None:
        merged["updated_bj"] = _bj(now_ms)
        merged.setdefault("first_recorded_bj", merged["updated_bj"])
    ticket_state[RECORD_KEY] = merged
    return merged


# ---------------------------------------------------------------- paper journal sync
_PAPER_PREFIX = "early_exit_1h_"
PAPER_FIELDS = (
    "signal_id", "status", "side", "e1_triggered", "e1_close_bj", "e1_close_px", "e1_shadow_exit_px",
    "e1_shadow_R", "e2_triggered", "e2_close_bj", "e2_close_px", "e2_shadow_exit_px", "e2_shadow_R",
    "original_status", "original_exit_reason", "original_exit_px", "original_exit_bj", "original_R",
    "e1_minus_original_R", "e2_minus_original_R", "updated_bj",
)


def _stage_state_candidates():
    from pathlib import Path
    here = Path(__file__).resolve().parent
    return [
        here / "notify_runtime" / "stage_tracking_followup_state.json",
        here.parent / "state" / "stage_tracking" / "stage_tracking_followup_state.json",
    ]


def load_stage_records(state: dict | None = None) -> list[dict]:
    import json
    if state is None:
        for p in _stage_state_candidates():
            try:
                if p.exists():
                    state = json.loads(p.read_text(encoding="utf-8"))
                    break
            except Exception:  # noqa: BLE001
                continue
    if not isinstance(state, dict):
        return []
    out = []
    delivered = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    for tid, ts in (state.get("tickets") or {}).items():
        if not isinstance(ts, dict):
            continue
        rec = ts.get(RECORD_KEY)
        if isinstance(rec, dict) and rec:
            snap = delivered.get(tid) if isinstance(delivered.get(tid), dict) else {}
            out.append({"tid": tid, "rec": rec, "snap": snap})
    return out


def _norm_side(v) -> str | None:
    s = str(v or "").strip().lower()
    if s in ("long", "buy", "ihs", "ihs_long", "多", "做多"):
        return "long"
    if s in ("short", "sell", "hs", "空", "做空"):
        return "short"
    return None


def _trade_side(trade: dict) -> str | None:
    """Paper htf_1h trades carry no side field; infer it from stop vs entry when absent."""
    for k in ("side", "direction"):
        s = _norm_side(trade.get(k))
        if s:
            return s
    pid = str(trade.get("pattern_id") or trade.get("id") or "")
    if "ihs" in pid.lower() or "|long|" in pid.lower():
        return "long"
    try:
        stop = float(trade.get("stop"))
        ref = trade.get("official_entry")
        if ref is None:
            ref = trade.get("fill_entry")
        ref = float(ref)
    except (TypeError, ValueError):
        return None
    if stop > ref:
        return "short"
    if stop < ref:
        return "long"
    return None


def _rec_side(rec: dict) -> str | None:
    s = _norm_side(rec.get("side"))
    if s:
        return s
    sid = (str(rec.get("signal_id") or "") + "|" + str(rec.get("source_signal_id") or "")).lower()
    if "|long|" in sid or sid.startswith("ihs-long") or "|ihs-long" in sid:
        return "long"
    if "|short|" in sid:
        return "short"
    return None


def _trade_matches(trade: dict, item: dict) -> bool:
    rec = item["rec"]
    if str(trade.get("symbol") or "") != str(rec.get("symbol") or ""):
        return False
    if trade.get("exchange") and rec.get("exchange") and str(trade.get("exchange")) != str(rec.get("exchange")):
        return False
    if str(trade.get("timeframe") or "1h").lower() != TF_ONLY:
        return False
    # HS-P1-4: never pair a long record with a short paper trade (or vice versa) on the same symbol.
    rs, ts_ = _rec_side(rec), _trade_side(trade)
    if rs is not None and ts_ is not None and rs != ts_:
        return False
    sid = str(rec.get("source_signal_id") or "") + "|" + str(rec.get("signal_id") or "")
    h_time = str(trade.get("H_time") or "")
    r_time = str(trade.get("R_time") or "")
    if h_time and h_time not in sid:
        return False
    if r_time and r_time not in sid:
        return False
    return True


def sync_paper_journal(journal: dict, *, state: dict | None = None, env: dict | None = None) -> int:
    """Copy 1H E1/E2 shadow records onto matching htf_1h paper trades (additive fields only)."""
    if not enabled(env) or not isinstance(journal, dict):
        return 0
    if str(journal.get("book") or "") != "htf1h":
        return 0
    items = load_stage_records(state)
    if not items:
        return 0
    n = 0
    for trade in journal.get("trades") or []:
        if not isinstance(trade, dict):
            continue
        for item in items:
            try:
                if not _trade_matches(trade, item):
                    continue
            except Exception:  # noqa: BLE001
                continue
            rec = item["rec"]
            for k in PAPER_FIELDS:
                if k in rec:
                    trade[_PAPER_PREFIX + k] = rec.get(k)
            trade[_PAPER_PREFIX + "mode"] = "warn_and_shadow_only"
            n += 1
            break
    return n
