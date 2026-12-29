"""15m first close beyond the neck: one lightweight pending-order prep alert.

1H/4H stay silent until the existing valid-break confirmation. This notice does
not start low-timeframe tracking spam. Copy is mirrored for short and long.
"""
from __future__ import annotations

import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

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
    "target_1h", "tp1", "official_target", "t1",
    "fib_1.0", "fib_1_0", "fib_100", "fib10", "fib1.0", "fib_1",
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
    # 首根破颈预备：破颈后尚无已收盘回头确认的波段极值时，不展示强算的 0.50/0.618。
    meta = row.get("wave1_fib618") if isinstance(row.get("wave1_fib618"), dict) else row.get("wave1_fib618_meta")
    confirmed = row.get("wave1_extreme_confirmed") is True or (
        isinstance(meta, dict) and meta.get("extreme_confirmed") is True
    )
    if not confirmed:
        return "待形成有效极值", "待形成有效极值"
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
        (f"颈线 {_fmt(neck)}｜0.50/0.618：待形成有效极值" if f50 == "待形成有效极值"
         else f"颈线 {_fmt(neck)}｜0.50 {f50}｜0.618 {f618}"),
        f"官方止损 {_fmt(stop)}｜TP1 {_fmt(tp1)}｜盈亏比 {rr_s}",
        f"高周期顺逆风：{wind_text(row, side)}｜{five_wave_text(row)}",
        "只通知不下单。未满 3 根收盘站稳前，不启动小周期回攻跟踪。",
    ]
    lines.append("仓位参考（双所账户总净值）：逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%")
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
    text = "\n".join(lines)
    try:  # PR-1: ext 1.0 / 0.8H 与形态 TP1 / TP2 分列标注（纯展示）
        import chart_payload_spec as _CPS_PR1
        text = _CPS_PR1.append_ext_split_text(text, row)
    except Exception:
        pass
    return text


_PREP_TF_LIMIT = {"15m": 800, "1h": 600, "4h": 500, "1d": 200}
_PREP_UP_TF = {"15m": "1h", "1h": "4h", "4h": "1d"}
_PREP_TF_LABEL = {"15m": "15m", "1h": "1小时", "4h": "4小时"}
_GATE_PRESERVE_KEYS = (
    "status",
    "may_enter_notify_review",
    "notify_blocked_by_cull",
    "stop",
    "official_entry",
    "entry",
    "target_1h",
    "rr",
    "neck",
    "break_level",
)


def _norm_tf(row: dict) -> str:
    tf = str(row.get("timeframe") or row.get("tf") or "15m").strip().lower()
    if tf.startswith("nested-"):
        tf = tf[len("nested-"):]
    if tf.startswith("v6-"):
        tf = tf[len("v6-"):]
    if tf in ("15", "15min"):
        return "15m"
    if tf in ("1h", "60m", "60", "1H"):
        return "1h"
    if tf in ("4h", "4H", "240m"):
        return "4h"
    return tf or "15m"


def _allow_live_kline_fetch() -> bool:
    if os.environ.get("HS_PREP_FETCH_KLINES", "").strip() in {"1", "true", "yes"}:
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return True


def _bar_index_for_stamp(df, stamp) -> int | None:
    if df is None or stamp in (None, ""):
        return None
    try:
        import pandas as pd
        if "open_time" in df.columns and str(stamp).isdigit():
            ms = int(stamp)
            ot = df["open_time"].astype("int64")
            hits = ot[ot == ms]
            if len(hits):
                return int(hits.index[0])
        target = pd.Timestamp(stamp)
        if target.tzinfo is None:
            # Scan rows store Beijing wall time without an offset.
            target = target.tz_localize("Asia/Shanghai")
        target_utc = target.tz_convert("UTC")
        if "dt" in df.columns:
            dts = pd.to_datetime(df["dt"], utc=True)
        elif "open_time" in df.columns:
            dts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        else:
            return None
        exact = dts[dts == target_utc]
        if len(exact):
            return int(exact.index[0])
        # Shanghai stamps are minute-resolution; match the same minute.
        minute = target_utc.floor("min")
        floored = dts.dt.floor("min")
        hits = floored[floored == minute]
        if len(hits):
            return int(hits.index[0])
    except Exception:
        return None
    return None


_STRUCT_TIME_KEYS = (
    ("L", "L_ms", "L_time"),
    ("H", "H_ms", "H_time"),
    ("R", "R_ms", "R_time"),
    ("lt", "lt_ms", "lt_time"),
    ("rt", "rt_ms", "rt_time"),
    ("break_i", "break_ms", "break_bar_shanghai"),
    ("p0", "p0_ms", "p0_time"),
    ("t", "t_ms", "t_time"),
)


def _align_structure_dict(st: dict, df, shift: int | None, n: int) -> None:
    """Remap one structure's bar indices onto df (by its own bar times, else by shift)."""
    if not isinstance(st, dict):
        return
    for idx_key, ms_key, time_key in _STRUCT_TIME_KEYS:
        if idx_key not in st and st.get(ms_key) is None and not st.get(time_key):
            continue
        mapped = None
        if st.get(ms_key) is not None:
            mapped = _bar_index_for_stamp(df, st.get(ms_key))
        if mapped is None and st.get(time_key):
            mapped = _bar_index_for_stamp(df, st.get(time_key))
        if mapped is None and shift:
            try:
                cur = int(st[idx_key]) if st.get(idx_key) is not None else None
            except (TypeError, ValueError):
                cur = None
            if cur is not None and 0 <= cur + shift < n:
                mapped = cur + shift
        if mapped is not None:
            st[idx_key] = mapped
            continue
        try:
            cur = int(st[idx_key]) if st.get(idx_key) is not None else None
        except (TypeError, ValueError):
            cur = None
        if cur is not None and not (0 <= cur < n):
            st[idx_key] = None
    obs = st.get("pattern_quality_observations")
    if isinstance(obs, dict) and obs is not st:
        _align_structure_dict(obs, df, shift, n)


def align_same_hr_ls_structures(row: dict, df, before: dict | None = None) -> dict:
    """T-82: keep same_hr_ls_structures indices on the same window as the aligned row.

    `before` holds the row-level L/H/R/lt/rt prior to alignment; the offset between
    an old row index and its aligned value gives the window shift for structures
    that carry no bar times of their own.
    """
    if not isinstance(row, dict) or df is None:
        return row
    n = len(df)
    shift = None
    if isinstance(before, dict):
        for k in ("L", "H", "R", "lt", "rt"):
            try:
                if before.get(k) is None or row.get(k) is None:
                    continue
                d = int(row[k]) - int(before[k])
            except (TypeError, ValueError):
                continue
            shift = d
            break
    structs = row.get("same_hr_ls_structures")
    if isinstance(structs, list):
        for st in structs:
            if not isinstance(st, dict):
                continue
            st_shift = shift
            # Prefer the structure's own L_time vs its stored L when available.
            if st.get("L_time") or st.get("L_ms") is not None:
                mapped = _bar_index_for_stamp(df, st.get("L_ms") if st.get("L_ms") is not None else st.get("L_time"))
                try:
                    if mapped is not None and st.get("L") is not None:
                        st_shift = int(mapped) - int(st["L"])
                except (TypeError, ValueError):
                    pass
            _align_structure_dict(st, df, st_shift, n)
    for key in ("sym_ls_candidates",):
        cands = row.get(key)
        if isinstance(cands, list):
            for st in cands:
                if isinstance(st, dict) and any(st.get(t) for _, _, t in _STRUCT_TIME_KEYS):
                    _align_structure_dict(st, df, shift, n)
    return row


def _drop_misaligned_p0_break(row: dict, df) -> None:
    """Drop row p0 / break_i that cannot belong to the aligned structure."""
    try:
        import volume_advance_observe as VAO
        L = row.get("L")
        if row.get("p0") is not None and not VAO.p0_in_bounds(row.get("p0"), L, row.get("lt"), row.get("rt"), len(df)):
            row["p0"] = None
        if row.get("break_i") is not None and row.get("rt") is not None and int(row["break_i"]) < int(row["rt"]):
            row["break_i"] = None
    except Exception:
        pass


def align_prep_row_to_df(row: dict, df) -> dict:
    """Remap L/H/R/lt/rt onto the live frame using chart_spec or stored bar times."""
    if not isinstance(row, dict) or df is None:
        return row
    before = {k: row.get(k) for k in ("L", "H", "R", "lt", "rt")}
    spec = row.get("chart_spec") if isinstance(row.get("chart_spec"), dict) else None
    if spec and spec.get("idx_ms"):
        try:
            import chart_payload_spec as CPS
            resolved = CPS.resolve_indices(spec, df)
            for k in ("L", "H", "R", "lt", "rt", "break_i", "p0", "y1", "y2"):
                if resolved.get(k) is not None:
                    row[k] = resolved.get(k)
            align_same_hr_ls_structures(row, df, before)
            _drop_misaligned_p0_break(row, df)
            return row
        except Exception:
            pass
    n = len(df)
    mapping = (
        ("L", "L_ms", "L_time"),
        ("H", "H_ms", "H_time"),
        ("R", "R_ms", "R_time"),
        ("lt", "lt_ms", "lt_time"),
        ("rt", "rt_ms", "rt_time"),
        ("break_i", "break_ms", "break_bar_shanghai"),
    )
    for idx_key, ms_key, time_key in mapping:
        mapped = None
        if row.get(ms_key) is not None:
            mapped = _bar_index_for_stamp(df, row.get(ms_key))
        if mapped is None and row.get(time_key):
            mapped = _bar_index_for_stamp(df, row.get(time_key))
        if mapped is not None:
            row[idx_key] = mapped
            continue
        try:
            cur = int(row[idx_key]) if row.get(idx_key) is not None else None
        except (TypeError, ValueError):
            cur = None
        if cur is not None and not (0 <= cur < n):
            row[idx_key] = None
    align_same_hr_ls_structures(row, df, before)
    _drop_misaligned_p0_break(row, df)
    return row


def stamp_prep_bar_times(row: dict, df) -> dict:
    if not isinstance(row, dict) or df is None or "open_time" not in getattr(df, "columns", []):
        return row
    n = len(df)
    for idx_key, ms_key in (("L", "L_ms"), ("H", "H_ms"), ("R", "R_ms"), ("lt", "lt_ms"), ("rt", "rt_ms")):
        try:
            i = int(row[idx_key])
        except (TypeError, ValueError, KeyError):
            continue
        if 0 <= i < n and row.get(ms_key) is None:
            try:
                row[ms_key] = int(df["open_time"].iloc[i])
            except Exception:
                pass
    return row


def _ensure_indicator_frame(df):
    if df is None:
        return None
    try:
        if len(df) == 0:
            return None
    except Exception:
        return None
    try:
        from hs_backtest import add_indicators
        need = [c for c in ("atr", "rsi", "macd") if c not in getattr(df, "columns", [])]
        if need:
            return add_indicators(df)
    except Exception:
        return df
    return df


def fetch_prep_klines(row: dict, *, tf: str | None = None):
    """Load the live K-line window used to score and redraw a prep chart."""
    if not isinstance(row, dict):
        return None
    symbol = row.get("symbol")
    if not symbol:
        return None
    tf = tf or _norm_tf(row)
    exchange = str(row.get("exchange") or "binance").strip().lower()
    limit = int(_PREP_TF_LIMIT.get(tf, 500))
    try:
        import kline_cache as KC
        cached = KC.load_cached(exchange if exchange in ("binance", "okx") else "binance", str(symbol), tf)
        if cached is not None and len(cached):
            return _ensure_indicator_frame(cached)
    except Exception:
        pass
    if not _allow_live_kline_fetch():
        return None
    try:
        import scan_15m as SC
        if exchange in ("okx", "okex", "欧易") or str(symbol).upper().endswith("-SWAP"):
            df = SC.fetch_okx(str(symbol), tf, limit)
        else:
            df = SC.fetch_klines(str(symbol), tf, limit)
        return _ensure_indicator_frame(df)
    except Exception:
        return None


def _restore_gate_fields(row: dict, snapshot: dict) -> None:
    for key, val in snapshot.items():
        row[key] = val


def attach_prep_scores(row: dict, df=None, df_htf=None) -> dict:
    """Fill the same 100-point 4-dimension scores used by entry notifications."""
    if not isinstance(row, dict):
        return row
    snapshot = {k: row.get(k) for k in _GATE_PRESERVE_KEYS}
    try:
        import notify_score_and_alt_stop as NSAS
        NSAS.attach_score_and_alt_stop(row, df, df_htf=df_htf)
    except Exception:
        pass
    try:
        import pattern_cull_and_score100 as PCS
        PCS.attach_cull_and_score100(row, df, df_htf=df_htf, htf_fetch=False)
    except Exception:
        pass
    try:
        import symmetry_select_and_score100 as S100
        S100.sanitize_score_fields(row)
        line = S100.notification_score_line(row, prefix=True)
        if line:
            row["score100_summary_line"] = row.get("score100_summary_line") or line
    except Exception:
        pass
    _restore_gate_fields(row, snapshot)
    # T-132：预备池票据 status 固定为「观望」，淘汰判定不会改写 status；而上面的还原会把
    # 本次打分刚算出的 notify_blocked_by_cull / may_enter_notify_review 覆盖回入池时的旧值。
    # 淘汰结论只允许收紧，不允许被还原抹掉。
    if row.get("pattern_cull") is True or str(row.get("pattern_cull_status") or "").startswith("淘汰"):
        row["notify_blocked_by_cull"] = True
        row["may_enter_notify_review"] = False
    return row


def prep_row_cull_reason(row: dict) -> str:
    """T-132：预备/早鸟票据是否形态淘汰（单源判定，见 notify_guard.cull_block_reason）。"""
    try:
        import notify_guard as NG
        return NG.cull_block_reason(row if isinstance(row, dict) else {})
    except Exception:
        if isinstance(row, dict) and (
            row.get("pattern_cull") is True
            or row.get("notify_blocked_by_cull") is True
            or "淘汰" in str(row.get("status") or "")
            or str(row.get("pattern_cull_status") or "").startswith("淘汰")
        ):
            return "pattern_cull"
        return ""


def attach_prep_wind(row: dict, df_htf=None) -> dict:
    """Populate 顺逆风 from existing HTF / BTC regime fields when context exists."""
    if not isinstance(row, dict):
        return row
    side = _side(row)
    flag_key = "htf_supports_long" if side == "long" else "htf_supports_short"
    if row.get(flag_key) is None and df_htf is not None:
        try:
            if side == "long":
                import htf_long_support as HLS
                HLS.attach_htf_long_support(row, df_htf)
            else:
                import htf_short_support as HSS
                HSS.attach_htf_support(row, df_htf)
        except Exception:
            pass
    try:
        if not row.get("btc_wind") and not row.get("btc_line") and row.get("t97_btc_context"):
            ctx = row.get("t97_btc_context")
            if isinstance(ctx, dict):
                rel = str(ctx.get("relation") or "")
                if rel == "with":
                    row["btc_wind"] = "顺风"
                elif rel == "counter":
                    row["btc_wind"] = "逆风"
    except Exception:
        pass
    try:
        row["prep_wind_label"] = wind_text(row, side)
    except Exception:
        pass
    return row


def _prep_chart_dir(chart_dir=None) -> Path:
    if chart_dir:
        out = Path(chart_dir)
    else:
        out = Path(__file__).resolve().parent / "scan_out" / "first_break_prep"
    out.mkdir(parents=True, exist_ok=True)
    return out


def render_prep_chart(row: dict, df, *, chart_dir=None) -> str | None:
    """Render the live main H&S / IHS chart from the latest K-line frame."""
    if not isinstance(row, dict) or df is None:
        return None
    if any(row.get(k) is None for k in ("L", "H", "R")):
        return None
    _cull_why = prep_row_cull_reason(row)
    if _cull_why:
        # T-132：淘汰票据不画入场/止损/TP1 执行图。
        print(f"[tg-cull-guard] skip prep chart {row.get('exchange')} {row.get('symbol')} "
              f"tf={row.get('timeframe') or row.get('tf')} reason={_cull_why}", flush=True)
        return None
    tf = _norm_tf(row)
    tf_label = _PREP_TF_LABEL.get(tf, tf)
    side = _side(row)
    exchange = str(row.get("exchange") or "binance")
    symbol = str(row.get("symbol") or "UNKNOWN")
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in f"{exchange}_{symbol}_{tf}_{side}")
    out_path = _prep_chart_dir(chart_dir) / f"{safe}_first_break_prep.png"
    plot_row = dict(row)
    try:
        if side == "long":
            from render_ihs_long_chart import plot_ihs_long
            plot_ihs_long(df, plot_row, out_path, tf_label=tf_label)
        else:
            import scan_15m as SC
            SC.plot_setup(df, plot_row, out_path, tf_label=tf_label)
    except Exception:
        return None
    if not out_path.is_file():
        return None
    row["chart"] = str(out_path)
    row["chart_path"] = str(out_path)
    if plot_row.get("candle_pattern_labels") and not row.get("candle_pattern_labels"):
        row["candle_pattern_labels"] = plot_row.get("candle_pattern_labels")
    try:
        import chart_payload_spec as CPS
        spec = CPS.build_compact_spec(df, plot_row, tf, side=side, tf_label=tf_label)
        CPS.attach_front(row, spec)
    except Exception:
        try:
            import scan_15m as SC
            row["chart_spec"] = SC.chart_spec(df, plot_row, tf, tf_label=tf_label)
        except Exception:
            pass
    return str(out_path)


def enrich_prep_row(row: dict, df=None, df_htf=None, *, chart_dir=None, render_chart: bool = True) -> dict:
    """Score, wind-label, and chart a first_break_prep row before notify."""
    if not isinstance(row, dict):
        return row
    if df is None:
        df = fetch_prep_klines(row)
    df = _ensure_indicator_frame(df)
    if df_htf is None and df is not None:
        up = _PREP_UP_TF.get(_norm_tf(row))
        if up:
            df_htf = fetch_prep_klines(row, tf=up)
            df_htf = _ensure_indicator_frame(df_htf)
    if df is not None:
        align_prep_row_to_df(row, df)
        stamp_prep_bar_times(row, df)
        attach_prep_scores(row, df, df_htf=df_htf)
        attach_prep_wind(row, df_htf=df_htf)
        if render_chart and not prep_row_cull_reason(row):
            render_prep_chart(row, df, chart_dir=chart_dir)
    else:
        attach_prep_wind(row, df_htf=df_htf)
        # Keep already-rendered charts if the PNG is still on disk.
        for key in ("chart_path", "chart"):
            p = row.get(key)
            if p and Path(str(p)).is_file():
                row["chart"] = str(p)
                row["chart_path"] = str(p)
                break
    return row


def build_prep_payload(row: dict) -> dict:
    row = enrich_prep_row(dict(row) if isinstance(row, dict) else {})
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
    try:
        import notify_router as _NR_SID
        _shared_sid = _NR_SID.canonical_signal_id({"kind": PREP_KIND, "signals": [sig]}, sig)
    except Exception:
        _shared_sid = str(sig.get("signal_id") or "")
    if _shared_sid:
        sig["canonical_signal_id"] = _shared_sid
        if not sig.get("signal_id"):
            sig["signal_id"] = _shared_sid
    payload = {
        "kind": PREP_KIND,
        "signal_id": _shared_sid or sig.get("signal_id"),
        "canonical_signal_id": _shared_sid or sig.get("signal_id"),
        "signals": [sig],
        "text": text,
        "notify_lines": [text],
        "push": True,
        "first_break_prep": True,
    }
    chart = sig.get("chart_path") or sig.get("chart")
    if chart:
        payload["chart"] = chart
        payload["chart_path"] = chart
        sig["chart"] = chart
        sig["chart_path"] = chart
    if isinstance(sig.get("chart_spec"), dict):
        payload["chart_spec"] = sig.get("chart_spec")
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
    try:
        import notify_router as _NR_SID
        _shared_sid = _NR_SID.canonical_signal_id({"kind": MISSED_KIND, "signals": [sig]}, sig)
    except Exception:
        _shared_sid = str(sig.get("signal_id") or "")
    if _shared_sid:
        sig["canonical_signal_id"] = _shared_sid
        if not sig.get("signal_id"):
            sig["signal_id"] = _shared_sid
    return json_safe({
        "kind": MISSED_KIND,
        "signal_id": _shared_sid or sig.get("signal_id"),
        "canonical_signal_id": _shared_sid or sig.get("signal_id"),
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
