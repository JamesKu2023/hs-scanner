"""T-57: attach the cumulative 15/30/50 target-total-loss sizing block to first break notices.

Used by scan_runner.post_webhook (做空收盘破颈 / 盘中触线, via delivery ledger) and
ihs_long_notify_path (倒头肩做多). Display only:
- never changes gates, stops, RR_MIN, entry discipline; never places orders;
- bounded by a short timeout (default 6 s per contract); retries once on transient error if
  budget allows; if sizing still fails, records the real failure reason on the signal
  (t57_sizing_status="failed", t57_sizing_error=...) instead of leaving it blank so
  downstream notification audit never mislabels it as webhook truncation;
- stage-tracking follow-up payloads (kind stage_*) are skipped (they carry their own block).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

def _resolve_three_stage_py() -> Path:
    """Repo-relative position_calc first (GitHub Actions checkout), then box production path."""
    _repo = Path(__file__).resolve().parent.parent / "position_calc" / "three_stage.py"
    if _repo.exists():
        return _repo
    return Path("/workspace/trading/position_calc/three_stage.py")


THREE_STAGE_PY = _resolve_three_stage_py()
VENV_PY = Path("/workspace/venv/bin/python")
TIMEOUT_S = float(os.environ.get("T57_BREAK_SIZING_TIMEOUT_S", "6"))
MARK = "四档综合加仓核算"
MARKS = ("四档综合加仓核算", "三档综合加仓核算")
_CACHE: dict = {}
_PLAN_CACHE: dict = {}
_CACHE_TTL_S = 600

ENTRY_SIZING_KINDS = frozenset({
    "signals",
    "ihs_long",
    "first_break_prep",
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_ltf_preentry_window",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
    "stage_retest_fail_nonideal",
    "stage_retest_fail_after_fib",
    "stage_retest_fail_after_second",
})
TIER_INDEX_BY_KIND = {
    "signals": 1,
    "ihs_long": 1,
    "first_break_prep": 1,
    "valid_break_confirm": 1,
    "stage_first_entry_hint": 1,
    "stage_three_close_left": 1,
    "stage_first_retest_entry": 1,
    "stage_ltf_preentry_window": 1,
    "stage_second_entry_hint": 2,
    "stage_retest_fail_nonideal": 2,
    "stage_rebreak_third_entry": 2,
    "stage_retest_fail_after_fib": 2,
    "stage_third_entry_hint": 3,
    "stage_rs_reject_third_entry": 3,
    "stage_retest_fail_after_second": 3,
    "stage_fourth_entry_hint": 4,
    "stage_rs_reject_second_entry": 2,
}
_LEV_RE = re.compile(
    r"(?:最高安全整数杠杆(?:（锁定）)?|锁定安全杠杆|最高安全杠杆)[：:\s]*([0-9]+)\s*[×xX]"
)
_SIZE_RE = re.compile(
    r"(?:单开|建议数量|开仓数量)[：:\s]+([^\s，,；;]+(?:\s+[^\s，,；;]+)?)"
)
_SKIP_MARKS = ("不足最小下单张数", "建议跳过")


def _noop(msg: str) -> None:
    pass


def _side(sig: dict) -> str:
    side = str(sig.get("side") or "").lower()
    sid = str(sig.get("signal_id") or "")
    if side == "long" or sid.startswith("ihs-long") or "|ihs-long|" in sid:
        return "long"
    return "short"


def _exchange(sig: dict) -> str:
    ex = str(sig.get("exchange") or "").lower()
    if ex in ("okx", "okex"):
        return "okx"
    if ex == "binance":
        return "binance"
    sym = str(sig.get("symbol") or "")
    return "okx" if sym.upper().endswith("-SWAP") else "binance"


def _to_float(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt_px(v: float) -> str:
    a = abs(v)
    d = 2 if a >= 1000 else 5 if a >= 1 else 6 if a >= 0.01 else 8
    s = f"{v:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def wave1_fib618_entry(sig: dict) -> tuple[float | None, dict | None]:
    """Wave-1 Fibonacci 0.618 retracement suggested entry (short & long mirrored).

    Long: wave 1 from right-shoulder low (rs_low) to highest price so far -> H - 0.618*(H - L).
    Short: wave 1 from right-shoulder high (rs_high) to lowest price so far -> L + 0.618*(H - L).
    """
    side = _side(sig)
    cs = sig.get("chart_spec") if isinstance(sig.get("chart_spec"), dict) else {}
    cs_row = cs.get("row") if isinstance(cs.get("row"), dict) else {}
    stop = _to_float(sig.get("stop") if sig.get("stop") is not None else sig.get("official_stop"))
    if side == "long":
        rs_low = None
        for k in ("rs_low", "right_shoulder_low", "R_low"):
            rs_low = _to_float(sig.get(k))
            if rs_low is not None:
                break
        if rs_low is None:
            for k in ("rs_low", "low_R", "R_px"):
                rs_low = _to_float(cs_row.get(k))
                if rs_low is not None:
                    break
        highs = [
            _to_float(sig.get(k))
            for k in ("wave1_high", "high", "close", "official_entry", "entry", "neck")
        ]
        highs = [h for h in highs if h is not None]
        if rs_low is None or not highs:
            return None, None
        curr_high = max(highs)
        if curr_high <= rs_low:
            return None, None
        entry_618 = curr_high - 0.618 * (curr_high - rs_low)
        entry_50 = curr_high - 0.50 * (curr_high - rs_low)
        entry_382 = curr_high - 0.382 * (curr_high - rs_low)
        if stop is not None and entry_618 <= stop:
            return None, None
        return entry_618, {
            "side": "long",
            "rs_extreme": rs_low,
            "wave1_extreme": curr_high,
            "entry_618": entry_618,
            "entry_50": entry_50,
            "entry_382": entry_382,
        }
    else:
        rs_high = None
        for k in ("rs_high", "right_shoulder_high", "R_high"):
            rs_high = _to_float(sig.get(k))
            if rs_high is not None:
                break
        if rs_high is None:
            for k in ("rs_high", "high_R", "R_px"):
                rs_high = _to_float(cs_row.get(k))
                if rs_high is not None:
                    break
        lows = [
            _to_float(sig.get(k))
            for k in ("wave1_low", "low", "close", "official_entry", "entry", "neck")
        ]
        lows = [lo for lo in lows if lo is not None]
        if rs_high is None or not lows:
            return None, None
        curr_low = min(lows)
        if curr_low >= rs_high:
            return None, None
        entry_618 = curr_low + 0.618 * (rs_high - curr_low)
        entry_50 = curr_low + 0.50 * (rs_high - curr_low)
        entry_382 = curr_low + 0.382 * (rs_high - curr_low)
        if stop is not None and entry_618 >= stop:
            return None, None
        return entry_618, {
            "side": "short",
            "rs_extreme": rs_high,
            "wave1_extreme": curr_low,
            "entry_618": entry_618,
            "entry_50": entry_50,
            "entry_382": entry_382,
        }


def _prices(sig: dict):
    e618, meta = wave1_fib618_entry(sig)
    if e618 is not None:
        sig["wave1_fib618_entry"] = e618
        sig["wave1_fib50_entry"] = meta.get("entry_50") if isinstance(meta, dict) else None
        sig["wave1_fib382_entry"] = meta.get("entry_382") if isinstance(meta, dict) else None
        sig["wave1_fib618_meta"] = meta
    # 盈亏比仍以官方入场为准；最高安全整数杠杆覆盖官方入场与 0.382/0.50/0.618 回踩档。
    entry = sig.get("official_entry")
    if entry is None:
        entry = sig.get("entry")
    if entry is None:
        entry = sig.get("neck")
    if entry is None:
        entry = e618
    stop = sig.get("stop")
    if stop is None:
        stop = sig.get("official_stop")  # 盘中触线通知（T-57 附带）
    return entry, stop


def _short_err(stderr: str, rc: int) -> str:
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    tail = lines[-1] if lines else f"rc={rc}"
    if len(tail) > 120:
        tail = tail[-120:]
    return tail


def _sig_tf(sig: dict) -> str:
    raw = str(sig.get("tf") or sig.get("timeframe") or "").strip().lower()
    if raw in ("4h", "240", "240m", "h4"):
        return "4h"
    if raw in ("1h", "60", "60m", "h1"):
        return "1h"
    if raw in ("15m", "15", "15min", "m15"):
        return "15m"
    sid = str(sig.get("signal_id") or "").lower()
    if "|4h|" in sid or "_4h_" in sid or "4h" in raw:
        return "4h"
    if "|1h|" in sid or "_1h_" in sid or "1h" in raw:
        return "1h"
    return "15m"


def _sig_score100(sig: dict) -> float | None:
    for k in ("score100", "score_100", "total_score"):
        v = _to_float(sig.get(k))
        if v is not None:
            return v
    return None


def _sig_rr(sig: dict, side: str, entry, stop) -> float | None:
    e = _to_float(entry)
    s = _to_float(stop)
    t = _to_float(sig.get("target_1h") if sig.get("target_1h") is not None else sig.get("tp1"))
    if e is None or s is None or t is None:
        return None
    risk = (e - s) if side == "long" else (s - e)
    rew = (t - e) if side == "long" else (e - t)
    if risk <= 0:
        return None
    return rew / risk


def fetch_block_with_reason(
    exchange: str, symbol: str, side: str, entry, stop, log=_noop, timeout: float | None = None,
    *, tf: str | None = None, score100: float | None = None, rr: float | None = None,
) -> tuple[str | None, str | None]:
    """Return (text_block, error_reason). Never raises."""
    timeout = TIMEOUT_S if timeout is None else timeout
    tf_s = (tf or "15m").lower()
    sc_s = f"{score100:.2f}" if score100 is not None else ""
    rr_s = f"{rr:.4f}" if rr is not None else ""
    key = (exchange, symbol, side, str(entry), str(stop), tf_s, sc_s, rr_s)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL_S:
        return hit[1], None
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    last_err = None
    attempts = 2 if timeout >= 2.0 else 1
    cmd = [py, str(THREE_STAGE_PY), "--exchange", exchange, "--symbol", symbol, "--side", side,
           "--entry", str(entry), "--stop", str(stop), "--tf", tf_s, "--json"]
    if score100 is not None:
        cmd += ["--score100", str(score100)]
    if rr is not None:
        cmd += ["--rr", str(rr)]
    for attempt in range(attempts):
        per_try = timeout
        try:
            env = dict(os.environ)
            env.setdefault("CALC_HTTP_TIMEOUT_S", str(max(2.5, min(per_try - 1.0, 4.5))))
            p = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=per_try, env=env,
            )
            out = (p.stdout or "").strip()
            data = json.loads(out) if out.startswith("{") else None
            if not data or not data.get("cumulative_plan"):
                last_err = _short_err(p.stderr or "", p.returncode)
                log(f"t57 break sizing skip {exchange} {symbol} (try {attempt + 1}/{attempts}): 核算未通过 rc={p.returncode} {(p.stderr or '')[-200:]}")
                continue
            import runpy
            text = runpy.run_path(str(THREE_STAGE_PY))["format_cumulative_text"](
                data, include_formula=False, include_margin=False
            )
            text = text.rstrip() + "\n（按建议入场价与官方止损估算；未回踩不追，这不是入场通知。）" \
                + "\n后续若触发正式仓/第一加仓/第二次重仓节点，将按届时真实触发价分别重算“已入场需加多少”与“未入场单开多少”。" \
                + "\n纪律：逐仓同向合并持仓不拆分布止损，统一守同一止损线以锁死总可亏上限。"
            _CACHE[key] = (time.time(), text)
            return text, None
        except subprocess.TimeoutExpired:
            last_err = f"取合约规格超时 {per_try:.1f}s"
            log(f"t57 break sizing skip {exchange} {symbol} (try {attempt + 1}/{attempts}): {last_err}")
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            log(f"t57 break sizing skip {exchange} {symbol} (try {attempt + 1}/{attempts}): {last_err}")
    return None, (last_err or "unknown sizing error")


def fetch_block(exchange: str, symbol: str, side: str, entry, stop, log=_noop, timeout: float | None = None):
    """Return text block or None. Never raises."""
    text, _err = fetch_block_with_reason(exchange, symbol, side, entry, stop, log=log, timeout=timeout)
    return text


def fetch_plan_with_reason(
    exchange: str, symbol: str, side: str, entry, stop, log=_noop, timeout: float | None = None,
    *, tf: str | None = None, score100: float | None = None, rr: float | None = None,
) -> tuple[dict | None, str | None]:
    """Return (three_stage JSON plan, error_reason). Never raises."""
    timeout = TIMEOUT_S if timeout is None else timeout
    tf_s = (tf or "15m").lower()
    sc_s = f"{score100:.2f}" if score100 is not None else ""
    rr_s = f"{rr:.4f}" if rr is not None else ""
    key = (exchange, symbol, side, str(entry), str(stop), tf_s, sc_s, rr_s)
    hit = _PLAN_CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL_S:
        return hit[1], None
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    last_err = None
    attempts = 2 if timeout >= 2.0 else 1
    cmd = [py, str(THREE_STAGE_PY), "--exchange", exchange, "--symbol", symbol, "--side", side,
           "--entry", str(entry), "--stop", str(stop), "--tf", tf_s, "--json"]
    if score100 is not None:
        cmd += ["--score100", str(score100)]
    if rr is not None:
        cmd += ["--rr", str(rr)]
    for attempt in range(attempts):
        per_try = timeout
        try:
            env = dict(os.environ)
            env.setdefault("CALC_HTTP_TIMEOUT_S", str(max(2.5, min(per_try - 1.0, 4.5))))
            p = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=per_try, env=env,
            )
            out = (p.stdout or "").strip()
            data = json.loads(out) if out.startswith("{") else None
            if not data or not data.get("cumulative_plan"):
                last_err = _short_err(p.stderr or "", p.returncode)
                log(f"t57 break sizing plan skip {exchange} {symbol} (try {attempt + 1}/{attempts}): 核算未通过 rc={p.returncode}")
                continue
            _PLAN_CACHE[key] = (time.time(), data)
            return data, None
        except subprocess.TimeoutExpired:
            last_err = f"取合约规格超时 {per_try:.1f}s"
            log(f"t57 break sizing plan skip {exchange} {symbol} (try {attempt + 1}/{attempts}): {last_err}")
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            log(f"t57 break sizing plan skip {exchange} {symbol} (try {attempt + 1}/{attempts}): {last_err}")
    return None, (last_err or "unknown sizing error")


def kind_needs_entry_sizing(kind: str | None) -> bool:
    k = str(kind or "").strip()
    if not k:
        return False
    # Cancel alerts are not entry orders: never attach leverage / quantity / 轻仓 sizing.
    if k.endswith("_cancel"):
        return False
    if k in ENTRY_SIZING_KINDS:
        return True
    return k.startswith("stage_") and any(tok in k for tok in ("entry", "retest", "rebreak", "preentry"))


def tier_index_for_kind(kind: str | None) -> int:
    return int(TIER_INDEX_BY_KIND.get(str(kind or "").strip(), 1))


def parse_sizing_from_text(blob: str) -> dict:
    """Extract locked leverage and first standalone size from an existing sizing block."""
    text = str(blob or "")
    out: dict = {}
    m = _LEV_RE.search(text)
    if m:
        out["locked_leverage"] = int(m.group(1))
    m2 = _SIZE_RE.search(text)
    if m2:
        out["size_display"] = m2.group(1).strip()
    if any(mark in text for mark in _SKIP_MARKS) and not out.get("size_display"):
        out["skip_recommended"] = True
        out["skip_reason"] = "不足最小下单张数，建议跳过"
    if "风险偏差" in text or "取整" in text:
        for ln in text.splitlines():
            if "风险偏差" in ln or ("取整" in ln and "单开" in ln):
                out["rounding_note"] = ln.strip()[:80]
                break
    return out


def compact_sizing_from_plan(data: dict | None, *, tier_index: int = 1) -> dict:
    """Pick locked leverage + this-tier open size from a three_stage JSON plan."""
    out: dict = {"tier_index": int(tier_index or 1)}
    if not isinstance(data, dict):
        return out
    locked = data.get("locked_leverage")
    try:
        if locked is not None:
            out["locked_leverage"] = int(locked)
    except (TypeError, ValueError):
        pass
    plan = data.get("cumulative_plan") or []
    chosen = None
    for idx, item in enumerate(plan):
        t_idx = int(item.get("tier_index") or (idx + 1))
        if t_idx == int(tier_index or 1):
            chosen = item
            break
    if chosen is None and plan:
        chosen = plan[0]
    if not isinstance(chosen, dict):
        return out
    out["tier_label"] = chosen.get("stage") or ""
    out["target_total_loss"] = chosen.get("target_total_loss")
    st = chosen.get("standalone") if isinstance(chosen.get("standalone"), dict) else {}
    if st.get("ok") and st.get("size_display"):
        out["size_display"] = st.get("size_display")
    elif st.get("below_min_size") or st.get("skip_recommended"):
        out["skip_recommended"] = True
        out["skip_reason"] = "不足最小下单张数，建议跳过"
    elif st.get("error"):
        out["error"] = str(st.get("error"))
    if st.get("loss_deviation_warn") and st.get("rounding_note"):
        out["rounding_note"] = str(st.get("rounding_note"))
    prior = chosen.get("if_prior_filled") if isinstance(chosen.get("if_prior_filled"), dict) else {}
    if prior.get("need_add") and prior.get("add_size_display"):
        out["add_size_display"] = prior.get("add_size_display")
    elif prior.get("below_min_size"):
        out["add_skip"] = True
    return out


def _row_text_blob(sig: dict) -> str:
    parts = []
    for k in ("t57_sizing_text", "notify_body", "notify_line", "text", "note", "body"):
        v = sig.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    return "\n".join(parts)


def ensure_row_sizing(sig: dict, payload: dict | None = None, *, log=_noop, allow_fetch: bool | None = None) -> dict:
    """Fill telegram_sizing_* on an entry-stage row. Never raises. Never writes 保证金."""
    if not isinstance(sig, dict):
        return {}
    payload = payload if isinstance(payload, dict) else {}
    kind = str(sig.get("kind") or payload.get("kind") or "")
    if not kind_needs_entry_sizing(kind):
        return {}
    blob = _row_text_blob(sig)
    parsed = parse_sizing_from_text(blob)
    if sig.get("locked_leverage") is not None and parsed.get("locked_leverage") is None:
        try:
            parsed["locked_leverage"] = int(sig.get("locked_leverage"))
        except (TypeError, ValueError):
            pass
    if sig.get("telegram_size_display") and not parsed.get("size_display"):
        parsed["size_display"] = sig.get("telegram_size_display")
    have_lev = parsed.get("locked_leverage") is not None or sig.get("telegram_locked_leverage") is not None
    have_qty = bool(parsed.get("size_display") or parsed.get("skip_recommended") or sig.get("telegram_size_display"))
    if have_lev and have_qty:
        lev = parsed.get("locked_leverage")
        if lev is None:
            lev = sig.get("telegram_locked_leverage")
        stop_px = sig.get("stop") if sig.get("stop") is not None else sig.get("official_stop")
        cons = conservative_safe_leverage(sig, stop_px)
        if lev is not None and cons is not None:
            lev = min(int(lev), int(cons))
        elif cons is not None:
            lev = int(cons)
        if lev is not None:
            sig["telegram_locked_leverage"] = int(lev)
        entry_px = sig.get("official_entry") or sig.get("entry")
        loss_lines = allowed_loss_size_lines(sig, entry_px, stop_px)
        if loss_lines:
            sig["telegram_loss_size_lines"] = loss_lines
            sig["telegram_size_display"] = loss_lines[0].split("开仓数量 ", 1)[-1]
        elif parsed.get("size_display"):
            sig["telegram_size_display"] = parsed["size_display"]
        if parsed.get("skip_recommended"):
            sig["telegram_size_skip"] = parsed.get("skip_reason") or "不足最小下单张数，建议跳过"
        if parsed.get("rounding_note"):
            sig["telegram_rounding_note"] = parsed["rounding_note"]
        sig["telegram_sizing_status"] = "ok"
        return parsed

    if allow_fetch is None:
        allow_fetch = not bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if os.environ.get("HS_TELEGRAM_FILL_SIZING") == "1":
            allow_fetch = True
        if os.environ.get("HS_TELEGRAM_FILL_SIZING") == "0":
            allow_fetch = False

    entry, stop = _prices(sig)
    if entry is None:
        entry = payload.get("official_entry") or payload.get("entry") or payload.get("neck")
    if stop is None:
        stop = payload.get("stop") or payload.get("official_stop")
    if entry is None or stop is None:
        reason = "缺入场或止损"
        sig["telegram_sizing_status"] = "failed"
        sig["telegram_sizing_error"] = reason
        return {"error": reason}

    if not allow_fetch:
        reason = parsed.get("error") or "未取到合约规格"
        if not have_lev and not have_qty:
            sig["telegram_sizing_status"] = "failed"
            sig["telegram_sizing_error"] = reason
            return {"error": reason, **parsed}
        if have_lev:
            sig["telegram_locked_leverage"] = parsed["locked_leverage"]
        if have_qty:
            if parsed.get("size_display"):
                sig["telegram_size_display"] = parsed["size_display"]
            if parsed.get("skip_recommended"):
                sig["telegram_size_skip"] = parsed.get("skip_reason")
        sig["telegram_sizing_status"] = "partial"
        sig["telegram_sizing_error"] = reason
        return parsed

    side = _side(sig if sig.get("side") or sig.get("signal_id") else payload)
    data, err = fetch_plan_with_reason(
        _exchange(sig if sig.get("exchange") or sig.get("symbol") else payload),
        str(sig.get("symbol") or payload.get("symbol") or ""),
        side, entry, stop, log=log,
        tf=_sig_tf(sig if sig.get("tf") or sig.get("timeframe") else payload),
        score100=_sig_score100(sig) if _sig_score100(sig) is not None else _sig_score100(payload),
        rr=_sig_rr(sig, side, entry, stop),
    )
    if not data:
        # Last-resort 1.25× leverage estimate; quantity still needs contract specs.
        lev = None
        try:
            import notify_rr_text as _RRT
            lev = _RRT._safe_int_lev(entry, stop)
        except Exception:  # noqa: BLE001
            lev = None
        reason = err or "核算未通过"
        cons = conservative_safe_leverage(sig, stop)
        if cons is not None:
            lev = int(cons) if lev is None else min(int(lev), int(cons))
        if lev is not None:
            sig["telegram_locked_leverage"] = int(lev)
            parsed["locked_leverage"] = int(lev)
        loss_lines = allowed_loss_size_lines(sig, entry, stop)
        if loss_lines:
            sig["telegram_loss_size_lines"] = loss_lines
            sig["telegram_size_display"] = loss_lines[0].split("开仓数量 ", 1)[-1]
        sig["telegram_sizing_status"] = "failed"
        sig["telegram_sizing_error"] = reason
        parsed["error"] = reason
        return parsed

    compact = compact_sizing_from_plan(data, tier_index=tier_index_for_kind(kind))
    cons = conservative_safe_leverage(sig, stop)
    locked = compact.get("locked_leverage")
    if locked is not None and cons is not None:
        locked = min(int(locked), int(cons))
    elif cons is not None:
        locked = int(cons)
    if locked is not None:
        sig["telegram_locked_leverage"] = int(locked)
        sig["locked_leverage"] = int(locked)
        compact["locked_leverage"] = int(locked)
    loss_lines = allowed_loss_size_lines(sig, entry, stop)
    if loss_lines:
        sig["telegram_loss_size_lines"] = loss_lines
        compact["size_display"] = loss_lines[0].split("开仓数量 ", 1)[-1]
    if compact.get("size_display"):
        sig["telegram_size_display"] = compact["size_display"]
    if compact.get("skip_recommended"):
        sig["telegram_size_skip"] = compact.get("skip_reason") or "不足最小下单张数，建议跳过"
    if compact.get("rounding_note"):
        sig["telegram_rounding_note"] = compact["rounding_note"]
    if compact.get("add_size_display"):
        sig["telegram_add_size_display"] = compact["add_size_display"]
    if compact.get("tier_label"):
        sig["telegram_tier_label"] = compact["tier_label"]
    if compact.get("target_total_loss") is not None:
        sig["telegram_tier_cap_u"] = compact["target_total_loss"]
    ok = compact.get("locked_leverage") is not None and (
        compact.get("size_display") or compact.get("skip_recommended")
    )
    sig["telegram_sizing_status"] = "ok" if ok else "failed"
    if not ok:
        sig["telegram_sizing_error"] = compact.get("error") or "核算未给出数量"
    return compact


def ensure_payload_sizing(payload: dict, *, log=_noop, allow_fetch: bool | None = None) -> int:
    """Ensure every entry-stage row has leverage + size for Telegram. Never raises."""
    n = 0
    try:
        if not isinstance(payload, dict):
            return 0
        rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
        if not rows:
            rows = [payload]
        for sig in rows:
            before = (sig.get("telegram_locked_leverage"), sig.get("telegram_size_display"), sig.get("telegram_size_skip"))
            ensure_row_sizing(sig, payload, log=log, allow_fetch=allow_fetch)
            after = (sig.get("telegram_locked_leverage"), sig.get("telegram_size_display"), sig.get("telegram_size_skip"))
            if after != before and (after[0] is not None or after[1] or after[2]):
                n += 1
        if rows and rows[0] is not payload:
            top = rows[0]
            for k in (
                "telegram_locked_leverage", "telegram_size_display", "telegram_size_skip",
                "telegram_rounding_note", "telegram_add_size_display", "telegram_tier_label",
                "telegram_tier_cap_u", "telegram_sizing_status", "telegram_sizing_error",
            ):
                if top.get(k) is not None and payload.get(k) is None:
                    payload[k] = top.get(k)
    except Exception as e:  # noqa: BLE001
        log(f"telegram sizing ensure error: {type(e).__name__}: {e}")
    return n


def _is_stage_payload(payload: dict) -> bool:
    k = str(payload.get("kind") or "")
    return k.startswith("stage")


def attach_to_signal(sig: dict, log=_noop, deadline: float | None = None) -> bool:
    """Append block to sig notify_body/notify_line if applicable. Returns True if sizing succeeded."""
    try:
        sid = str(sig.get("signal_id") or "")
        if sid.startswith("stage"):
            return False
        entry, stop = _prices(sig)
        if entry is None or stop is None:
            return False
        fields = [f for f in ("notify_body", "notify_line") if isinstance(sig.get(f), str)]
        if not fields:
            fields = ["notify_body"]
            sig["notify_body"] = sig.get("note") or ""
        missing_fields = [f for f in fields if not any(m in (sig.get(f) or "") for m in MARKS)]
        if not missing_fields:
            sig.setdefault("t57_sizing_status", "ok")
            return False
        block = sig.get("t57_sizing_text")
        err = None
        if not block:
            timeout = TIMEOUT_S
            if deadline is not None:
                timeout = min(timeout, max(0.5, deadline - time.monotonic()))
            _s_side = _side(sig)
            try:
                block, err = fetch_block_with_reason(
                    _exchange(sig), str(sig.get("symbol") or ""), _s_side, entry, stop,
                    log=log, timeout=timeout,
                    tf=_sig_tf(sig), score100=_sig_score100(sig), rr=_sig_rr(sig, _s_side, entry, stop),
                )
            except TypeError:
                block, err = fetch_block_with_reason(
                    _exchange(sig), str(sig.get("symbol") or ""), _s_side, entry, stop,
                    log=log, timeout=timeout,
                )
        if not block:
            reason = err or "未知原因"
            sig["t57_sizing_status"] = "failed"
            sig["t57_sizing_error"] = reason
            sig["t57_sizing_note"] = f"核算失败（{reason}；非报文截断）"
            sig["t57_cumulative_sizing"] = False
            return False
        prefix_line = ""
        meta618 = sig.get("wave1_fib618_meta")
        if isinstance(meta618, dict) and meta618.get("entry_618") is not None and meta618.get("extreme_confirmed") is not True:
            prefix_line = "建议入场价（1浪回调0.618）：待形成有效极值｜分批限价参考 0.50/0.618：待形成有效极值\n"
        elif isinstance(meta618, dict) and meta618.get("entry_618") is not None:
            e618_s = _fmt_px(float(meta618["entry_618"]))
            rs_s = _fmt_px(float(meta618["rs_extreme"]))
            w1_s = _fmt_px(float(meta618["wave1_extreme"]))
            st_s = _fmt_px(float(stop))
            e50_val = meta618.get("entry_50")
            split_seg = f"｜分批限价参考 0.50：{_fmt_px(float(e50_val))} / 0.618：{e618_s}" if e50_val is not None else ""
            prefix_line = (
                f"建议入场价（1浪回调0.618）：{e618_s}（1浪 {rs_s}→{w1_s}）{split_seg}"
                f"｜官方止损：{st_s}｜已开启小周期跟踪\n"
            )
        cap_line = ""
        if sig.get("daily_headwind_yellow") or sig.get("yellow_risk_cap_u") is not None:
            cap_u = sig.get("suggested_risk_u") or sig.get("yellow_risk_cap_u") or 5.0
            cap_line = "日线逆风·黄牌：建议风险减半，仓位参考逆风黄牌 4%（双所账户总净值），勿按满档数量开仓。\n"
        full_block = prefix_line + cap_line + block
        for f in missing_fields:
            sig[f] = (sig.get(f) or "").rstrip() + "\n" + full_block
        sig["t57_sizing_text"] = block
        sig["t57_sizing_status"] = "ok"
        sig.pop("t57_sizing_error", None)
        sig["t57_cumulative_sizing"] = True
        return True
    except Exception as e:  # noqa: BLE001
        log(f"t57 break sizing attach error: {type(e).__name__}: {e}")
        return False


def attach_to_payload(payload: dict, log=_noop, total_budget_s: float = 20.0) -> int:
    """Attach to every eligible signal in an outgoing payload. Never raises."""
    n = 0
    try:
        if not isinstance(payload, dict) or _is_stage_payload(payload):
            return 0
        deadline = time.monotonic() + total_budget_s
        sigs = payload.get("signals") or []
        for sig in sigs:
            if isinstance(sig, dict) and attach_to_signal(sig, log=log, deadline=deadline):
                n += 1
        # 三栋 2026-12-19 09:57：首次通知（收盘破颈 / 盘中触线 / 倒头肩）一律带具体盈亏比数值。只展示。
        try:
            import notify_rr_text as _RRT
            for sig in sigs:
                if isinstance(sig, dict) and not str(sig.get("signal_id") or "").startswith("stage"):
                    _RRT.append_first_notice_rr(sig)
        except Exception as e:  # noqa: BLE001
            log(f"notify rr attach error: {type(e).__name__}: {e}")
        # Keep top-level notify_lines in sync with updated signal notify_line (fixes ihs-long)
        if isinstance(payload.get("notify_lines"), list) and len(payload["notify_lines"]) == len(sigs):
            payload["notify_lines"] = [
                (s.get("notify_line") if isinstance(s, dict) else old)
                for s, old in zip(sigs, payload["notify_lines"])
            ]
    except Exception as e:  # noqa: BLE001
        log(f"t57 break sizing payload error: {type(e).__name__}: {e}")
    return n


ROUND_TRIP_FEE = 0.0015  # 0.15% 双边费用
ALLOWED_LOSS_TIERS_U = (30, 50, 100)


def _fmt_qty(qty: float, symbol: str = "") -> str:
    if qty <= 0:
        return "—"
    if qty >= 1000:
        s = f"{qty:.1f}"
    elif qty >= 100:
        s = f"{qty:.2f}"
    elif qty >= 1:
        s = f"{qty:.3f}"
    elif qty >= 0.01:
        s = f"{qty:.4f}"
    else:
        s = f"{qty:.6f}"
    s = s.rstrip("0").rstrip(".")
    base = str(symbol or "").upper().replace("-USDT-SWAP", "").replace("USDT", "")
    for pre in ("1000000", "1000", "1M"):
        if base.startswith(pre) and len(base) > len(pre):
            base = base[len(pre):]
            break
    return f"{s} {base}".strip() if base else s


def retest_entry_levels(sig: dict | None, official_entry=None) -> list[float]:
    """Official entry plus 0.382 / 0.50 / 0.618 retrace references when available."""
    sig = sig if isinstance(sig, dict) else {}
    out: list[float] = []
    seen: set[float] = set()

    def _add(v) -> None:
        x = _to_float(v)
        if x is None or x <= 0:
            return
        key = round(x, 12)
        if key in seen:
            return
        seen.add(key)
        out.append(x)

    _add(official_entry)
    _add(sig.get("official_entry"))
    _add(sig.get("entry"))
    meta = sig.get("wave1_fib618_meta") if isinstance(sig.get("wave1_fib618_meta"), dict) else {}
    _add(sig.get("wave1_fib382_entry") or meta.get("entry_382"))
    _add(sig.get("wave1_fib50_entry") or meta.get("entry_50"))
    _add(sig.get("wave1_fib618_entry") or meta.get("entry_618"))
    if not any(k in sig or k in meta for k in ("wave1_fib382_entry", "entry_382", "wave1_fib50_entry", "entry_50")):
        _e618, meta2 = wave1_fib618_entry(sig)
        if isinstance(meta2, dict):
            _add(meta2.get("entry_382"))
            _add(meta2.get("entry_50"))
            _add(meta2.get("entry_618"))
    return out


def conservative_safe_leverage(sig: dict | None, stop=None) -> int | None:
    """Highest integer leverage that keeps >=1.25x buffer on official and retrace entries."""
    sig = sig if isinstance(sig, dict) else {}
    st = _to_float(stop if stop is not None else (sig.get("stop") or sig.get("official_stop")))
    if st is None:
        return None
    try:
        import notify_rr_text as _RRT
    except Exception:  # noqa: BLE001
        return None
    levs = []
    for entry in retest_entry_levels(sig):
        lev = _RRT._safe_int_lev(entry, st)
        if lev is not None:
            levs.append(int(lev))
    return min(levs) if levs else None


def qty_for_allowed_loss(entry, stop, loss_u: float, *, fee: float = ROUND_TRIP_FEE) -> float | None:
    e, s = _to_float(entry), _to_float(stop)
    if e is None or s is None or e <= 0:
        return None
    unit = abs(e - s) + abs(e) * float(fee)
    if unit <= 0:
        return None
    qty = float(loss_u) / unit
    return qty if qty > 0 else None


def allowed_loss_size_lines(sig: dict | None, entry=None, stop=None) -> list[str]:
    sig = sig if isinstance(sig, dict) else {}
    e = entry if entry is not None else (sig.get("official_entry") or sig.get("entry"))
    st = stop if stop is not None else (sig.get("stop") or sig.get("official_stop"))
    symbol = str(sig.get("symbol") or "")
    lines = []
    for loss_u in ALLOWED_LOSS_TIERS_U:
        qty = qty_for_allowed_loss(e, st, loss_u)
        if qty is None:
            continue
        lines.append(f"允许亏损 {loss_u}U 开仓数量 {_fmt_qty(qty, symbol)}")
    return lines
