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
_CACHE_TTL_S = 600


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
        if stop is not None and entry_618 <= stop:
            return None, None
        return entry_618, {
            "side": "long",
            "rs_extreme": rs_low,
            "wave1_extreme": curr_high,
            "entry_618": entry_618,
            "entry_50": entry_50,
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
        if stop is not None and entry_618 >= stop:
            return None, None
        return entry_618, {
            "side": "short",
            "rs_extreme": rs_high,
            "wave1_extreme": curr_low,
            "entry_618": entry_618,
            "entry_50": entry_50,
        }


def _prices(sig: dict):
    e618, meta = wave1_fib618_entry(sig)
    if e618 is not None:
        sig["wave1_fib618_entry"] = e618
        sig["wave1_fib50_entry"] = meta.get("entry_50") if isinstance(meta, dict) else None
        sig["wave1_fib618_meta"] = meta
    # T-98 统一口径：主核算（盈亏比/最高安全整数杠杆）一律以官方入场参考价为准，0.618仅作括号参考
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
        if isinstance(meta618, dict) and meta618.get("entry_618") is not None:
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
        full_block = prefix_line + block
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
