"""15m first close beyond the neck: one lightweight pending-order prep alert.

1H/4H stay silent until the existing valid-break confirmation. This notice does
not start low-timeframe tracking spam. Copy is mirrored for short and long.
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

PREP_KIND = "first_break_prep"
MISSED_KIND = "missed_fib10_notice"
_MISSED_SENT_KEYS: set[str] = set()


def missed_notice_key(row: dict) -> str:
    return "|".join([
        str(row.get("exchange") or "binance"),
        str(row.get("symbol") or ""),
        str(row.get("timeframe") or row.get("tf") or "15m"),
        _side(row),
        str(row.get("H_time") or row.get("tb") or ""),
        MISSED_KIND,
    ])


def missed_notice_already_sent(row: dict) -> bool:
    key = missed_notice_key(row)
    if key in _MISSED_SENT_KEYS:
        return True
    try:
        import notify_idempotency as NI
        payload = build_missed_fib10_payload(row)
        return bool(NI.payload_already_sent(payload))
    except Exception:
        return False


def mark_missed_notice_sent(row: dict) -> None:
    _MISSED_SENT_KEYS.add(missed_notice_key(row))
    try:
        import notify_idempotency as NI
        NI.mark_payload_sent(build_missed_fib10_payload(row))
    except Exception:
        pass
PREP_MARK = "未满 3 根确认，仅备挂颈线/0.50/0.618 观察，不追市价"
MISSED_MARK = "未入场先触 fib 1.0 已错失不追单"
FIB10_FIELD_KEYS = (
    "fib_1.0", "fib_1_0", "fib_100", "fib10", "fib1.0", "fib_1",
    "target_1h", "tp1", "official_target", "t1",
)
HIGH_FIELD_KEYS = ("break_high", "high", "bar_high", "h", "last_high")
LOW_FIELD_KEYS = ("break_low", "low", "bar_low", "l", "last_low")
CLOSE_FIELD_KEYS = ("break_close", "close", "last_close", "c")
PRICE_FIELD_KEYS = ("current", "price", "last", "last_price", "mark_price")


def _num(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def json_safe_default(v):
    """JSON default hook: Timestamp/datetime → ISO, numpy/Decimal → native."""
    converted = json_safe(v)
    if converted is v:
        return str(v)
    return converted


def json_safe(v):
    """Recursively convert non-native JSON values without rewriting existing strings."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, dict):
        return {str(k) if not isinstance(k, str) else k: json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, set):
        return [json_safe(x) for x in v]
    try:
        import pandas as pd
        if isinstance(v, pd.Timestamp):
            if pd.isna(v):
                return None
            return v.isoformat()
        if isinstance(v, pd.Timedelta):
            return str(v)
    except Exception:
        pass
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return json_safe(v.item())
        if isinstance(v, np.ndarray):
            return json_safe(v.tolist())
    except Exception:
        pass
    if hasattr(v, "isoformat") and callable(v.isoformat):
        try:
            return v.isoformat()
        except Exception:
            pass
    if hasattr(v, "item") and callable(v.item):
        try:
            return json_safe(v.item())
        except Exception:
            pass
    return v


def stamp_bar_ohlc(row: dict, df, break_i=None) -> dict:
    """Copy latest closed and break-bar OHLC onto a scan row for later fib-1.0 checks."""
    if not isinstance(row, dict) or df is None:
        return row
    try:
        n = len(df)
    except Exception:
        return row
    if n <= 0:
        return row
    try:
        last = df.iloc[-1]
        row["high"] = float(last["high"])
        row["low"] = float(last["low"])
        row["close"] = float(last["close"])
        if "open" in getattr(df, "columns", []):
            row["open"] = float(last["open"])
    except Exception:
        pass
    bi = break_i if break_i is not None else row.get("break_i", row.get("t"))
    try:
        bi = int(bi)
    except (TypeError, ValueError):
        return row
    if bi < 0 or bi >= n:
        return row
    try:
        bar = df.iloc[bi]
        row["break_high"] = float(bar["high"])
        row["break_low"] = float(bar["low"])
        row["break_close"] = float(bar["close"])
        if "open" in getattr(df, "columns", []):
            row["break_open"] = float(bar["open"])
    except Exception:
        pass
    return row


def _iter_row_dicts(row: dict):
    if not isinstance(row, dict):
        return
    yield row
    nested = row.get("row")
    if isinstance(nested, dict):
        yield nested
    spec = row.get("chart_spec")
    if isinstance(spec, dict):
        yield spec
        disp = spec.get("display")
        if isinstance(disp, dict):
            yield disp
        spec_row = spec.get("row")
        if isinstance(spec_row, dict):
            yield spec_row
    fib = row.get("fib_ext")
    if isinstance(fib, dict):
        yield fib
    if isinstance(nested, dict) and isinstance(nested.get("fib_ext"), dict):
        yield nested.get("fib_ext")


def fib10_of(row: dict | None):
    """Resolve fib 1.0 from target_1h / tp1 / fib_100 / fib_ext aliases."""
    row = row or {}
    for src in _iter_row_dicts(row):
        if not isinstance(src, dict):
            continue
        for k in FIB10_FIELD_KEYS:
            n = _num(src.get(k))
            if n is not None:
                return n
        n = _num(src.get("1.0"))
        if n is not None:
            return n
    return None


def _all_nums(row: dict, keys) -> list[tuple[str, float]]:
    found = []
    seen = set()
    for src in _iter_row_dicts(row):
        if not isinstance(src, dict):
            continue
        for k in keys:
            n = _num(src.get(k))
            if n is None:
                continue
            token = (k, n)
            if token in seen:
                continue
            seen.add(token)
            found.append((k, n))
    return found


def prep_reached_fib10(row: dict | None) -> tuple[bool, str]:
    """True when the break bar / latest close / live price already tagged fib 1.0.

    Long: high/close/price >= fib 1.0. Short mirror: low/close/price <= fib 1.0.
    Missing fib or OHLC does not invent a hit.
    """
    row = row or {}
    fib = fib10_of(row)
    if fib is None:
        return False, ""
    side = _side(row)
    hits = []
    if side == "long":
        for key, high in _all_nums(row, HIGH_FIELD_KEYS):
            if high + 1e-15 >= fib:
                hits.append(f"{key} {high:.8g} >= fib_1.0 {fib:.8g}")
        for key, close in _all_nums(row, CLOSE_FIELD_KEYS):
            if close + 1e-15 >= fib:
                hits.append(f"{key} {close:.8g} >= fib_1.0 {fib:.8g}")
        for key, price in _all_nums(row, PRICE_FIELD_KEYS):
            if price + 1e-15 >= fib:
                hits.append(f"{key} {price:.8g} >= fib_1.0 {fib:.8g}")
    else:
        for key, low in _all_nums(row, LOW_FIELD_KEYS):
            if low - 1e-15 <= fib:
                hits.append(f"{key} {low:.8g} <= fib_1.0 {fib:.8g}")
        for key, close in _all_nums(row, CLOSE_FIELD_KEYS):
            if close - 1e-15 <= fib:
                hits.append(f"{key} {close:.8g} <= fib_1.0 {fib:.8g}")
        for key, price in _all_nums(row, PRICE_FIELD_KEYS):
            if price - 1e-15 <= fib:
                hits.append(f"{key} {price:.8g} <= fib_1.0 {fib:.8g}")
    if not hits:
        return False, ""
    return True, "已兑现放弃 already_realized_fib10 " + "；".join(hits)


def _fmt(v) -> str:
    n = _num(v)
    return "—" if n is None else f"{n:.8g}"


def _rr(entry, stop, tp1) -> str:
    en, st, tp = _num(entry), _num(stop), _num(tp1)
    if en is None or st is None or tp is None or st == en:
        return "—"
    return f"{abs(en - tp) / abs(st - en):.2f}"


def _side(row: dict) -> str:
    side = str(row.get("side") or "").lower()
    if side in ("long", "short"):
        return side
    if str(row.get("pattern") or "").lower() in ("ihs", "ihs_long") or str(row.get("signal_id") or "").startswith("ihs-long"):
        return "long"
    return "short"


def _fib_refs(row: dict) -> tuple[str, str]:
    f50 = row.get("fib_50") or row.get("entry_50")
    f618 = row.get("fib_618") or row.get("entry_618") or row.get("wave1_fib618")
    if isinstance(f618, dict):
        f50 = f50 or f618.get("entry_50")
        f618 = f618.get("entry_618")
    return _fmt(f50), _fmt(f618)


def wind_text(row: dict, side: str) -> str:
    try:
        import neck_proximity_action as npa
        return npa.wind_label(row, side)
    except Exception:
        return "顺逆风待核"


def five_wave_text(row: dict) -> str:
    for k in ("five_wave_note", "five_wave_label", "wave_note", "five_wave_annotate"):
        v = row.get(k)
        if v:
            return str(v)
    return "五浪：纯标注，不作为放行条件"


def build_prep_text(row: dict) -> str:
    side = _side(row)
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    chase = "不追多" if side == "long" else "不追空"
    neck = row.get("neck") or row.get("break_level") or row.get("official_entry") or row.get("entry")
    entry = row.get("official_entry") or row.get("entry") or neck
    stop = row.get("stop")
    tp1 = row.get("target_1h") or row.get("tp1")
    f50, f618 = _fib_refs(row)
    rr = row.get("rr")
    rr_s = f"{float(rr):.2f}" if _num(rr) is not None else _rr(entry, stop, tp1)
    tf_s = str(row.get("timeframe") or row.get("tf") or "15m")
    lines = [
        f"首根破颈预备预警｜{row.get('exchange') or ''} {row.get('symbol') or ''} {tf_s} {direction}",
        PREP_MARK + f"（{chase}）",
        f"颈线 {_fmt(neck)}｜0.50 {f50}｜0.618 {f618}",
        f"官方止损 {_fmt(stop)}｜TP1 {_fmt(tp1)}｜盈亏比 {rr_s}",
        f"顺逆风：{wind_text(row, side)}｜{five_wave_text(row)}",
        "只通知不下单。未满 3 根收盘站稳前，不启动小周期回攻跟踪。",
    ]
    if row.get("early_bird") or row.get("ltf_preentry_trigger") == "ltf_two_bar_body":
        lines.insert(1, "小周期 2 根早鸟确认（大周期 3 根未满）")
    if row.get("fake_break_caution"):
        lines.insert(2, str(row.get("fake_break_caution")))
    try:
        import ltf_preentry_split as LPS
        LPS.attach_to_row(row)
        for extra in row.get("ltf_preentry_lines") or []:
            if extra and extra not in lines:
                lines.append(str(extra))
    except Exception:
        pass
    try:
        import symmetry_select_and_score100 as S100
        score_s = S100.notification_score_line(row, prefix=True)
    except Exception:  # noqa: BLE001
        score_s = ""
    if not score_s:
        score = row.get("score100_summary_line")
        if score:
            score_s = str(score).strip()
            if score_s and not score_s.startswith("100分评分"):
                score_s = "100分评分：" + score_s
        else:
            score_s = "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
    if score_s and "/40" not in score_s:
        lines.insert(1, score_s)
    for extra in row.get("cross_exchange_lines") or []:
        lines.append(str(extra))
    if row.get("cluster_line") and str(row.get("cluster_line")) not in "\n".join(lines):
        lines.append(str(row.get("cluster_line")))
    if row.get("weak_pattern_caution") and "弱形慎试" not in "\n".join(lines):
        lines.append("⚠️ 弱形慎试：形态偏弱，即使贴颈也只宜谨慎试错，不改硬门放行结论。")
    try:
        import stage_tracking_followup as STF
        warn = STF.countertrend_warning_line(row)
        joined = "\n".join(lines)
        if warn and STF.COUNTERTREND_MARK not in joined:
            lines.append(warn)
    except Exception:
        pass
    return "\n".join(lines)


def build_prep_payload(row: dict) -> dict:
    text = build_prep_text(row)
    side = _side(row)
    sig = dict(row)
    sig["kind"] = PREP_KIND
    sig["text"] = text
    sig["side"] = side
    sig["timeframe"] = sig.get("timeframe") or sig.get("tf") or "15m"
    sig["push"] = True
    sig["first_break_prep"] = True
    try:
        import ltf_preentry_split as LPS
        for k in (
            "ltf_preentry", "ltf_preentry_split", "ltf_preentry_dynamic_neck", "ltf_preentry_concession",
            "ltf_preentry_rr_ceiling", "ltf_preentry_trigger", "ltf_preentry_window_open",
            "ltf_preentry_cancel_reason", "ltf_preentry_forbid_chase", "ltf_preentry_lines",
        ):
            if row.get(k) is not None:
                sig[k] = row.get(k)
        if isinstance(row.get(LPS.AUDIT_KEY), dict):
            sig[LPS.AUDIT_KEY] = row.get(LPS.AUDIT_KEY)
    except Exception:
        pass
    payload = {
        "kind": PREP_KIND,
        "signals": [sig],
        "text": text,
        "notify_lines": [text],
        "push": True,
        "first_break_prep": True,
    }
    return json_safe(payload)


def build_missed_fib10_text(row: dict) -> str:
    side = _side(row)
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    tf = row.get("timeframe") or row.get("tf") or "15m"
    return (
        f"{row.get('exchange') or ''} {row.get('symbol') or ''} {tf} {direction}\n"
        f"{MISSED_MARK}\n"
        f"只通知不下单。"
    )


def build_missed_fib10_payload(row: dict) -> dict:
    text = build_missed_fib10_text(row)
    side = _side(row)
    sig = dict(row)
    sig["kind"] = MISSED_KIND
    sig["text"] = text
    sig["side"] = side
    sig["timeframe"] = sig.get("timeframe") or sig.get("tf") or "15m"
    sig["push"] = True
    sig["missed_fib10_notice"] = True
    sig["first_break_prep"] = False
    return json_safe({
        "kind": MISSED_KIND,
        "signals": [sig],
        "text": text,
        "notify_lines": [text],
        "push": True,
        "missed_fib10_notice": True,
    })


def is_15m(row: dict) -> bool:
    tf = str(row.get("timeframe") or row.get("tf") or "15m").lower()
    return tf in ("15m", "15", "nested-15m", "v6-15m")


def is_prep_tf(row: dict) -> bool:
    tf = str(row.get("timeframe") or row.get("tf") or "15m").lower()
    if tf.startswith("nested-"):
        tf = tf[len("nested-"):]
    if tf.startswith("v6-"):
        tf = tf[len("v6-"):]
    return tf in ("15m", "15", "1h", "1H", "4h", "4H", "60m")
