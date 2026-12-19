"""档间盘中触线：读观察清单 → 检查 forming 棒 → 入通知账本（|touch 去重）。

Kill: backtest/intrabar_touch_disabled 或 INTRABAR_TOUCH=0。
不下单。触线 ≠ 可入场。未回踩不追。
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROD = Path("/workspace/trading/backtest")
for _p in (HERE, PROD, Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import forming_bar_neck_touch as FT  # noqa: E402
import intrabar_touch_runner as ITR  # noqa: E402
import notify_compose as NC  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
OUT_DIR = HERE / "scan_out"
WATCHLIST = OUT_DIR / "intrabar_watchlist.json"
LEDGER = OUT_DIR / "intrabar_touch_ledger.json"
KILL_FLAG = HERE / "intrabar_touch_disabled"
LAST_RUN = OUT_DIR / "intrabar_last_run.json"
INTERVAL_SEC = 90


def enabled() -> bool:
    if os.environ.get("INTRABAR_TOUCH", "1") in ("0", "false", "False"):
        return False
    return not KILL_FLAG.exists()


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def _read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _ev_tf(ev: dict) -> str:
    tf = str(ev.get("timeframe") or ev.get("tf") or "15m").strip().lower()
    return tf if tf in ("15m", "1h", "4h") else "15m"


def _tf_label(tf: str) -> str:
    return {"15m": "15m", "1h": "1H", "4h": "4H"}.get(tf, tf)


def signal_id_for_touch(ev: dict) -> str:
    return "|".join([
        "touch", ev.get("exchange") or "", ev.get("symbol") or "", _ev_tf(ev),
        ev.get("side") or "", str(ev.get("touch_bar_shanghai") or ""), "touch",
    ])


def compose_touch_payload(events: list[dict], *, quiet: bool = False) -> dict:
    import notify_status_line as NSL
    lines = []
    signals = []
    for ev in events:
        if ev.get("kind") != "touch":
            continue
        side = ev.get("side")
        is_long = (side == "long")
        tf = _ev_tf(ev)
        tf_lbl = _tf_label(tf)
        disc = "未回踩不追多" if is_long else "未回踩不追空"
        ang_txt = f"｜夹角 {float(ev.get('neck_standard_angle_deg')):+.1f}°" if ev.get("neck_standard_angle_deg") is not None else ""
        rr_txt = f"｜盈亏比 {float(ev.get('official_rr')):.2f}" if ev.get("official_rr") is not None else ""
        stop_txt = f"｜止损 {ev.get('official_stop')}" if ev.get("official_stop") is not None else ""
        span_txt = f"｜跨度 {ev.get('sym_span_label')}" if ev.get("sym_span_label") else ""
        body_core = (
            f"{'【夜间信号】' if quiet else ''}"
            f"{'【做多·倒头肩】' if is_long else '【做空·头肩顶】'}"
            f"{ev.get('exchange')} {ev.get('symbol')} {tf_lbl} 盘中触线·未收盘｜"
            f"触线棒 {ev.get('touch_bar_shanghai')}｜颈 {ev.get('neck')}{stop_txt}{rr_txt}{ang_txt}{span_txt}｜"
            f"O/H/L/C {ev.get('open')}/{ev.get('high')}/{ev.get('low')}/{ev.get('close')}｜"
            f"{disc}｜触线通知≠入场｜未验证建议风险0.5%｜只通知不下单"
        )
        if ev.get("score100_summary_line"):
            body_core = body_core + "\n" + str(ev["score100_summary_line"])
        touch_summary = (
            "概要：大周期首次突破颈线，观察预警、暂不入场、等待本周期站稳确认。"
            if is_long else
            "概要：大周期首次跌破颈线，观察预警、暂不入场、等待本周期站稳确认。"
        )
        try:  # T-87：无量突破醒目标注（仅参考，不扣发）
            import break_volume_note as _BVN
            if _BVN.row_is_low_volume(ev):
                touch_summary = _BVN.mark_summary(touch_summary)
        except Exception:
            pass
        line = NSL.prepend_status(
            body_core,
            stage="第一次通知（跌破颈线）",
            entry_hint=f"尚未提示第一次入场（盘中触线未收盘，已开启小周期跟踪，{disc}）",
            situation=f"盘中首次{'上破' if is_long else '跌破'}颈线（形成中未收盘），已开启小周期跟踪",
            summary=touch_summary,
        )
        lines.append(line)
        _sig = dict(
            signal_id=signal_id_for_touch(ev),
            status=FT.STATUS_TOUCH,
            exchange=ev.get("exchange"), symbol=ev.get("symbol"),
            side=side, pattern=ev.get("pattern") or ("ihs" if is_long else "hs"),
            timeframe=tf, tf=tf, kind="touch",
            notify_line=line, notify_body=line, note=line,
            **{k: ev.get(k) for k in (
                "touch_bar_shanghai", "neck", "open", "high", "low", "close", "structure_key",
                "official_entry", "official_stop", "official_rr",
                "rs_low", "rs_high", "right_shoulder_low", "right_shoulder_high",
                "neck_standard_angle_deg", "score100", "score100_total", "score100_summary_line", "sym_span_label",
            ) if ev.get(k) is not None}
        )
        if isinstance(ev.get("chart_spec"), dict):  # T-84：附图坐标放最前
            _sig = dict({"chart_spec": ev["chart_spec"]}, **_sig)
        signals.append(_sig)
    return dict(
        schema="intrabar_touch_v1",
        scan_time=_now(),
        quiet=quiet,
        n_entry=0, n_retest=0,
        signals=signals,
        notify_lines=lines,
        disclaimer="盘中触线·未收盘：形成中K线越过颈线即通知；若该根收盘收回则不是入场；未回踩不追；只通知不下单。",
    )


def attach_touch_sizing(payload: dict, log=None) -> int:
    """T-74: 盘中首次触线通知（做空/做多）附与收盘破颈首次通知相同的三档综合加仓核算。

    Uses break_sizing_notify.attach_to_payload (entry=触线当时颈线 official_entry/neck,
    stop=official_stop). On failure the real reason is written into the body as
    「三档综合加仓核算：核算失败（原因；非报文截断）」. `note` is kept equal to the final
    notify_body so scan_runner.apply_notify_presentation (notify_body = note) cannot drop it.
    Top-level notify_lines mirror signals[].notify_line. Never raises; never blocks the notice.
    """
    log = log or (lambda m: None)
    try:
        import break_sizing_notify as BSN
        sigs = [x for x in (payload.get("signals") or []) if isinstance(x, dict)]
        BSN.attach_to_payload(payload, log=log)
        for sig in sigs:
            body = sig.get("notify_body") or ""
            if BSN.MARK not in body:
                entry, stop = BSN._prices(sig)
                if sig.get("t57_sizing_error"):
                    reason = sig["t57_sizing_error"]
                elif entry is None or stop is None:
                    reason = "缺少" + "、".join(n for n, v in (("入场/颈线价", entry), ("官方止损", stop)) if v is None)
                else:
                    reason = "核算未返回结果"
                fail = f"{BSN.MARK}：核算失败（{reason}；非报文截断）"
                sig["t57_sizing_status"] = "failed"
                sig["t57_sizing_error"] = reason
                for f in ("notify_body", "notify_line"):
                    sig[f] = (sig.get(f) or body).rstrip() + "\n" + fail
                if sig.get("notify_line") != sig.get("notify_body") and BSN.MARK not in (sig.get("notify_line") or ""):
                    sig["notify_line"] = (sig.get("notify_line") or "").rstrip() + "\n" + fail
            sig["note"] = sig.get("notify_body")
        if isinstance(payload.get("notify_lines"), list):
            payload["notify_lines"] = [
                (x.get("notify_line") or x.get("notify_body") or "") if isinstance(x, dict) else ""
                for x in (payload.get("signals") or [])
            ]
        return sum(1 for x in sigs if x.get("t57_sizing_status") == "ok")
    except Exception as e:  # noqa: BLE001
        log(f"intrabar touch sizing error (notice still sent): {type(e).__name__}: {e}")
        return 0


def run_once(*, post_fn=None, log=None, quiet_fn=None, force: bool = False) -> dict:
    log = log or (lambda m: None)
    summary = dict(enabled=enabled(), posted=False, n_touch=0, n_events=0, skipped=False)
    if not summary["enabled"]:
        summary["skipped"] = True
        return summary
    # rate limit
    last = _read(LAST_RUN, {})
    now_ts = time.time()
    if not force and last.get("ts") and now_ts - float(last["ts"]) < INTERVAL_SEC - 5:
        summary["skipped"] = True
        summary["reason"] = "rate_limit"
        return summary
    watch = ITR.load_watchlist(WATCHLIST)
    if not watch:
        _write(LAST_RUN, dict(ts=now_ts, at=_now(), n=0, n_structures=0))
        return summary
    # Cap unique (exchange,symbol) pairs per tick so daemon sleep is not blocked for minutes
    seen=set(); capped=[]
    for e in watch:
        k=(e.get("exchange"), e.get("symbol"))
        if k in seen:
            # still keep structure but fetch cache is per pair; allow all structs for same pair
            capped.append(e)
            continue
        _max_pairs = int(os.environ.get("HS_INTRABAR_MAX_PAIRS", "250"))
        if _max_pairs > 0 and len(seen) >= _max_pairs:
            continue
        seen.add(k)
        capped.append(e)
    watch = capped
    _write(LAST_RUN, dict(ts=now_ts, at=_now(), n_structures=len(watch), phase="checking"))
    log(f"intrabar check start structures={len(watch)} pairs={len(seen)}")
    payload = ITR.run_intrabar_check(
        watchlist=watch, ledger_path=LEDGER,
        out_path=OUT_DIR / "intrabar_touch_dry_run_payload.json",
    )
    events = payload.get("events") or []
    # 防御：检查时已收盘的触线不得进入 POST（即使 runner 误标 kind=touch）
    touches = [e for e in events
               if e.get("kind") == "touch"
               and not e.get("touch_bar_closed_at_check")
               and not e.get("pattern_cull")]
    reclaimed = [e for e in events if e.get("kind") == "reclaimed"]
    summary.update(n_events=len(events), n_touch=len(touches), n_reclaimed=len(reclaimed),
                   errors=payload.get("errors") or [])
    for e in reclaimed:
        log(f"intrabar reclaimed {e.get('symbol')} {e.get('touch_bar_shanghai')} → 触线后收回")
    if touches and post_fn is not None:
        quiet = bool(quiet_fn(datetime.now(TZ))) if quiet_fn else False
        body = compose_touch_payload(touches, quiet=quiet)
        attach_touch_sizing(body, log=log)  # T-74：盘中首次触线也附三档综合加仓核算
        # delivery ledger via notify_delivery is owned by scan_runner; here we only POST
        # and record local touch ledger (already updated by run_intrabar_check).
        try:
            status, style, _ = post_fn(body)
            summary["http"] = status
            summary["style"] = style
            if 200 <= int(status) < 300:
                summary["posted"] = True
                log(f"intrabar touch posted n={len(touches)} style={style}")
            else:
                # allow retry: clear touch_sent for failed posts
                ledger = _read(LEDGER, {})
                for ev in touches:
                    k = ev.get("structure_key")
                    if k and k in ledger:
                        ledger[k]["touch_sent"] = False
                        ledger[k]["touch_post_failed"] = True
                _write(LEDGER, ledger)
                log(f"intrabar touch POST failed HTTP {status}; will retry")
        except Exception as e:  # noqa: BLE001
            log(f"intrabar touch post error: {type(e).__name__}: {e}")
    elif touches:
        log(f"intrabar touch dry n={len(touches)} (no post_fn)")
        for ev in touches:
            _dry = compose_touch_payload([ev])
            attach_touch_sizing(_dry, log=log)
            log("TOUCH " + (_dry["notify_lines"][0].splitlines()[0]))
    _write(LAST_RUN, dict(ts=now_ts, at=_now(), **{k: summary.get(k) for k in (
        "n_touch", "n_events", "posted")}))
    return summary