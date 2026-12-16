"""破颈后阶段跟踪（生产候选）。扫描之后独立步骤；不改扫描判定与认肩门。

跟踪已真正送达的头肩顶做空：
- 第一次通知状态头由 notify_compose 在破颈正文加；本模块继续跟踪其后阶段
- 连续 3 根收盘在颈下且收盘仍 >= 官方入场价（离颈线不远、还能按回踩附近看）：提示第一次入场（轻仓，可亏15）
- 三根成立但收盘已低于官方入场：只记录「已离开颈线，不追」，不提示追价
- 不把「整根最高价低于外延颈线」当成已经离开、不追；不新设百分比门槛
- 回攻失败（且已提示第一次入场）：第二次入场提示（加仓，可亏30）
- 回攻成功：已提示入场则建议离场；未入场则学习案例、不再入场
- 仅上影触及后回落：只记录，不算回攻失败
- 斐波那契 1.0/1.272/1.618：恭喜 / 再恭喜 / 宣告成功（不改官方 TP）
- 已到 fib 1.0 或处于 1.0～1.272 后再回攻：不再入场
- 入场阶段附带三档仓位表与锁定杠杆（尽力；失败不挡通知）

只走 review → send-intent → ack。HTTP 200 / accepted 不是送达。
不下单。未回踩不追空不变。淘汰/观望/过期旧信号不补发。
Spec: /workspace/trading/coordination/20261216_tracking_stages_after_break.md
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import neckline_retest as NRT

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from notify_status_line import prepend_status, status_header
except ImportError:  # pragma: no cover
    from coordination.notify_status_line import prepend_status, status_header  # type: ignore

PROD_DB = HERE / "notify_runtime" / "delivery.sqlite"
STATE_PATH = HERE / "notify_runtime" / "stage_tracking_followup_state.json"
# keep legacy retest state path readable for migration notes only
LEGACY_RETEST_STATE = HERE / "notify_runtime" / "neckline_retest_followup_state.json"
OUT_DIR = HERE / "notify_runtime" / "stage_tracking_candidates"
OVERRIDES_PATH = HERE / "neckline_retest_not_delivered_overrides.json"
CUTOVER_PATH = HERE / "notify_runtime" / "stage_tracking_cutover.json"
STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LOOKBACK_MS = 7 * 86_400_000
THREE_STAGE_PY = Path("/workspace/trading/position_calc/three_stage.py")
VENV_PY = Path("/workspace/venv/bin/python")


def _ro_db(path: Path = PROD_DB):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def ensure_cutover(now: dt.datetime | None = None) -> dict:
    """Record stage-tracking cutover once. Stages confirmed before this are not notified."""
    now = now or dt.datetime.now(NRT.CST)
    if CUTOVER_PATH.exists():
        return json.loads(CUTOVER_PATH.read_text(encoding="utf-8"))
    data = {
        "cutover_start_shanghai": now.astimezone(NRT.CST).isoformat(timespec="seconds"),
        "cutover_start_ms": int(now.timestamp() * 1000),
        "note": "接入后确认的阶段才通知；此前历史与离线账本不补发给三栋",
        "spec": "/workspace/trading/coordination/20261216_tracking_stages_after_break.md",
    }
    _atomic_write(CUTOVER_PATH, data)
    return data


def _neck_points(row: dict, idx: dict) -> tuple[int, float, int, float, str] | None:
    cs = row.get("chart_spec") or {}
    t1, t2, tb = idx.get("lt"), idx.get("rt"), idx.get("break_i")
    y1, y2 = cs.get("y1"), cs.get("y2")
    if None in (t1, t2, tb, y1, y2) or t2 == t1:
        return None
    slope = (float(y2) - float(y1)) / (t2 - t1)
    break_level = row.get("break_level")
    if break_level is None:
        break_level = row.get("neck")
    note = "chart_spec"
    if break_level is not None:
        bl = float(break_level)
        raw_at_break = float(y1) + slope * (tb - t1)
        if abs(raw_at_break - bl) > max(abs(bl) * 5e-4, 1e-12):
            y1 = bl - slope * (tb - t1)
            y2 = y1 + slope * (t2 - t1)
            note = f"break_level_anchor|raw={raw_at_break:.10g}|bl={bl:.10g}"
        else:
            note = "chart_spec_matches_break_level"
    return int(t1), float(y1), int(t2), float(y2), note


def load_tracked(now_ms: int):
    ov = _load_json(OVERRIDES_PATH, {"not_delivered_event_ids": [], "culled_event_ids": []})
    not_sent = set(ov.get("not_delivered_event_ids") or [])
    culled = set(ov.get("culled_event_ids") or [])
    out, skipped = [], []
    with _ro_db() as c:
        for (body,) in c.execute("select body from events"):
            e = json.loads(body)
            r = e.get("row") or {}
            sid = e.get("signal_id") or ""
            if e.get("state") != "delivered" or not e.get("receipt"):
                continue
            if sid.startswith("ihs-long") or r.get("pattern") == "ihs" or r.get("side") == "long":
                skipped.append((e["id"], "not_hs_top_short")); continue
            if e["id"] in not_sent:
                skipped.append((e["id"], "mixed_batch_not_actually_sent")); continue
            if e["id"] in culled or str(r.get("pattern_cull_status") or "").startswith("淘汰") or r.get("pattern_cull") is True:
                skipped.append((e["id"], "culled")); continue
            cs = r.get("chart_spec") or {}
            idx = cs.get("idx_ms") or {}
            tf = (r.get("timeframe") or "").lower()
            if tf not in STEP or "break_i" not in idx or "R" not in idx:
                skipped.append((e["id"], "missing_neckline_or_tf")); continue
            pts = _neck_points(r, idx)
            if pts is None:
                skipped.append((e["id"], "missing_neck_points")); continue
            t1, y1, t2, y2, neck_note = pts
            stop = r.get("stop")
            if stop is None:
                skipped.append((e["id"], "missing_stop")); continue
            try:
                delivered_ms = int(dt.datetime.fromisoformat(e["receipt"]["observed_at"]).timestamp() * 1000)
            except Exception:
                skipped.append((e["id"], "bad_receipt_time")); continue
            if now_ms - delivered_ms > LOOKBACK_MS:
                skipped.append((e["id"], "older_than_lookback")); continue
            fib = r.get("fib_ext") if isinstance(r.get("fib_ext"), dict) else None
            rs_px = r.get("rs_high") or r.get("right_shoulder_high") or r.get("R_high")
            if rs_px is None and isinstance(cs.get("row"), dict):
                rs_px = cs["row"].get("rs_high") or cs["row"].get("high_R") or cs["row"].get("R_px")
            out.append(dict(
                event_id=e["id"], signal_id=sid, exchange=r.get("exchange"), symbol=r.get("symbol"),
                tf=tf, step=STEP[tf], t1=t1, y1=y1, t2=t2, y2=y2, tb=idx["break_i"], rs_t=idx["R"],
                stop=float(stop), entry=r.get("official_entry"), tp1=r.get("target_1h"),
                rs=float(rs_px) if rs_px is not None else float(stop),
                delivered_ms=delivered_ms, notification_id=(e.get("receipt") or {}).get("notification_id"),
                neck_note=neck_note, fib_ext=fib, row=r,
            ))
    return out, skipped


def fetch_bars(x: dict, now_ms: int):
    st = x["step"]
    start = min(x["tb"], x["rs_t"]) - st
    end = x["tb"] + (NRT.HORIZON_BARS + 2) * st
    rows = []
    if x["exchange"] == "binance":
        u = (f"https://fapi.binance.com/fapi/v1/klines?symbol={x['symbol']}"
             f"&interval={x['tf']}&startTime={start}&endTime={end}&limit=500")
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        data = json.load(urllib.request.urlopen(req, timeout=20))
        for k in data:
            if int(k[6]) < now_ms:
                rows.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])])
    else:
        after = end + st
        while True:
            u = (f"https://www.okx.com/api/v5/market/history-candles?instId={x['symbol']}"
                 f"&bar={x['tf']}&after={after}&limit=100")
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            data = json.load(urllib.request.urlopen(req, timeout=20)).get("data") or []
            if not data:
                break
            for k in data:
                if k[8] == "1":
                    rows.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])])
            after = int(data[-1][0])
            if after < start:
                break
            time.sleep(0.15)
        rows = [k for k in rows if start <= k[0] <= end]
    rows.sort()
    return rows


def neck_at(x: dict, t: int) -> float:
    slope = (x["y2"] - x["y1"]) / (x["t2"] - x["t1"])
    return x["y1"] + slope * (t - x["t1"])


def find_three_close_below(x: dict, bars: list) -> dict | None:
    """First time after break bar with 3 consecutive closes < neck.

    Near-neck (tip first entry): completing close >= official_entry (still can wait retest near entry).
    Left (record only): completing close < official_entry. No new percentage gate.
    Does NOT use 'whole bar high < neck' as left-and-don't-chase.
    """
    if not bars:
        return None
    try:
        bi = [b[0] for b in bars].index(x["tb"])
    except ValueError:
        return None
    entry = x.get("entry")
    if entry is None:
        entry = neck_at(x, x["tb"])
    entry = float(entry)
    run = []
    for i in range(bi + 1, len(bars)):
        t, o, h, l, cl = bars[i]
        nk = neck_at(x, t)
        if cl < nk:
            run.append(i)
            if len(run) >= 3:
                j = run[-1]
                t3, _, h3, l3, c3 = bars[j]
                nk3 = neck_at(x, t3)
                dist_pct = abs(nk3 - c3) / nk3 * 100.0 if nk3 else None
                near = c3 >= entry
                return dict(
                    complete_i=j,
                    complete_bar=NRT.fmt(t3),
                    complete_close_ms=t3 + x["step"],
                    close=c3, neck=nk3, entry=entry, high=h3, low=l3,
                    dist_pct=None if dist_pct is None else round(dist_pct, 6),
                    near=near,
                    stage=("提示第一次入场（轻仓，可亏15）" if near
                           else "第一次入场条件成立但已离开颈线，不追"),
                )
        else:
            run = []
    return None


def fib_hits(x: dict, bars: list) -> list[dict]:
    """First touch of fib 1.0 / 1.272 / 1.618 by bar low after break (short)."""
    fib = x.get("fib_ext") or {}
    levels = []
    for name, word, stage in (
        ("1.0", "恭喜", "第一指引位（斐波那契1.0）"),
        ("1.272", "再恭喜", "第二指引位（斐波那契1.272）"),
        ("1.618", "宣告成功", "第三指引位（斐波那契1.618）"),
    ):
        px = fib.get(name)
        if px is None:
            continue
        levels.append((name, float(px), word, stage))
    if not levels or not bars:
        return []
    try:
        bi = [b[0] for b in bars].index(x["tb"])
    except ValueError:
        return []
    out = []
    hit_names = set()
    for i in range(bi + 1, len(bars)):
        t, o, h, l, cl = bars[i]
        for name, px, word, stage in levels:
            if name in hit_names:
                continue
            if l <= px:
                hit_names.add(name)
                out.append(dict(
                    name=name, level=px, word=word, stage=stage,
                    bar=NRT.fmt(t), low=l,
                    confirm_close_ms=t + x["step"],
                ))
    return out


def path_reached_fib10(x: dict, bars: list, before_ms: int | None = None) -> bool:
    fib = (x.get("fib_ext") or {}).get("1.0")
    if fib is None or not bars:
        return False
    fib = float(fib)
    try:
        bi = [b[0] for b in bars].index(x["tb"])
    except ValueError:
        return False
    for i in range(bi + 1, len(bars)):
        t, o, h, l, cl = bars[i]
        if before_ms is not None and t + x["step"] > before_ms:
            break
        if l <= fib:
            return True
    return False


def between_fib10_1272(x: dict, bars: list) -> bool:
    """True if path reached fib1.0 and last close sits between 1.0 and 1.272 (inclusive band)."""
    fib = x.get("fib_ext") or {}
    f1, f1272 = fib.get("1.0"), fib.get("1.272")
    if f1 is None or f1272 is None or not bars:
        return False
    f1, f1272 = float(f1), float(f1272)
    # for short: 1.272 < 1.0; between means f1272 <= close <= f1 after having touched f1
    if not path_reached_fib10(x, bars):
        return False
    cl = bars[-1][4]
    lo, hi = min(f1, f1272), max(f1, f1272)
    return lo <= cl <= hi


def format_size_block(x: dict, stage_cash: str) -> str:
    """Best-effort three_stage table. Failure returns a short note, never raises to caller path."""
    entry = x.get("entry")
    stop = x.get("stop")
    if entry is None or stop is None:
        return "仓位表：缺入场或止损，未核算。"
    ex = "okx" if (x.get("exchange") or "").lower() in ("okx", "okex") else "binance"
    sym = x.get("symbol") or ""
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    try:
        p = subprocess.run(
            [py, str(THREE_STAGE_PY), "--exchange", ex, "--symbol", sym,
             "--side", "short", "--entry", str(entry), "--stop", str(stop), "--json"],
            capture_output=True, text=True, timeout=25,
        )
        if p.returncode != 0:
            return f"仓位表：核算失败（{stage_cash} USDT 档），入场前再核。"
        data = json.loads(p.stdout)
        locked = data.get("locked_leverage") or "—"
        lines = [f"锁定杠杆：{locked}×（三档建议中的较低者；后面不改杠杆，用数量控该档可亏）"]
        for row in data.get("stages") or []:
            if not row.get("ok"):
                lines.append(f"- {row.get('stage')} 可亏{row.get('cash_loss')}：核算未通过")
                continue
            size = row.get("size")
            unit = row.get("size_unit") or ""
            lev = row.get("leverage")
            contracts = row.get("okx_contracts")
            extra = f"，张数 {contracts}" if contracts not in (None, "") else ""
            mark = " ← 本阶段" if str(row.get("cash_loss")) == str(stage_cash) else ""
            lines.append(f"- {row.get('stage')} 可亏{row.get('cash_loss')}：数量 {size} {unit}{extra}，建议杠杆 {lev}×{mark}")
            liq_vs = row.get("liq_vs_stop_distance")
            if liq_vs is not None:
                try:
                    if float(liq_vs) < 2.0 and str(row.get("cash_loss")) == str(stage_cash):
                        lines.append("  提示：合并/本档强平距离不足止损距离 2 倍，考虑追加逐仓保证金。")
                except (TypeError, ValueError):
                    pass
        lines.append("只通知不下单。未回踩不追空。")
        return "\n".join(lines)
    except Exception as ex:
        return f"仓位表：暂未取到（{type(ex).__name__}），入场前再核。"


def _night(confirm_close_ms: int) -> bool:
    if hasattr(NRT, "is_night"):
        try:
            return bool(NRT.is_night(confirm_close_ms))
        except Exception:
            pass
    return 0 <= dt.datetime.fromtimestamp(confirm_close_ms / 1000, NRT.CST).hour < 9


def stage_key(kind: str, event_id: str, extra: str = "") -> str:
    raw = f"{kind}|{event_id}|{extra}"
    return f"stage|{kind}|" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def build_stage_candidate(
    *, kind: str, x: dict, stage: str, entry_hint: str, situation: str,
    body: str, confirm_close_ms: int, extra_key: str = "",
    push: bool = True, stage_cash: str | None = None,
) -> dict:
    night = _night(confirm_close_ms)
    key = stage_key(kind, x["event_id"], extra_key)
    prefix = "【夜间信号】" if night else ""
    text_body = prefix + body
    if stage_cash:
        text_body = text_body.rstrip() + "\n" + format_size_block(x, stage_cash)
    text = prepend_status(text_body, stage=stage, entry_hint=entry_hint, situation=situation)
    sig = dict(
        kind=kind, status=stage, signal_id=f"{kind}|{x['signal_id']}|{extra_key}",
        source_event_id=x["event_id"], source_notification_id=x.get("notification_id"),
        event_id=key, exchange=x["exchange"], symbol=x["symbol"], timeframe=x["tf"],
        night_signal=night, text=text, push=False, new_entry=False, chase_allowed=False,
        not_a_break_neck_reissue=True, unverified=True,
        confirm_close_ms=confirm_close_ms,
    )
    return dict(
        kind=kind, signals=[sig], text=text,
        delivery_ack_required=True, delivery_status="candidate_review_not_delivery",
        push=False, send_performed=False, transport="none", night_signal=night,
        receipt_protocol="local_operator_v2; review -> send-intent -> actual SendToUser -> ack",
        notification_id="notification-" + hashlib.sha256(key.encode()).hexdigest()[:32],
        _key=key, _push=push,
    )


def _default_post_fn():
    import sys as _sys
    for name in ("__main__", "scan_runner"):
        m = _sys.modules.get(name)
        fn = getattr(m, "_post_webhook_http", None)
        if fn is not None and hasattr(m, "delivery_store"):
            return fn
    import scan_runner
    return scan_runner._post_webhook_http


def wake_candidate(key: str, entry: dict, post_fn, log=None) -> dict:
    if entry.get("wake_attempted"):
        return {"key": key, "skipped": "already_attempted"}
    path = Path(entry.get("path") or "")
    if not path.exists():
        entry.update(wake_attempted=True, wake_status="candidate_file_missing")
        return {"key": key, "status": "candidate_file_missing"}
    cand = json.loads(path.read_text(encoding="utf-8"))
    payload = json.loads(json.dumps(cand, ensure_ascii=False))
    payload.pop("_key", None)
    payload.pop("_push", None)
    if entry.get("notification_id"):
        payload["notification_id"] = entry["notification_id"]
    payload.update(
        wake_reason="stage_tracking_candidate_registered",
        delivery_status="candidate_review_not_delivery",
        delivery_ack_required=True,
        http_accepted_is_not_delivery=True,
        review_required=True,
    )
    entry["wake_attempted"] = True
    entry["wake_attempt_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
    try:
        status, style, _ = post_fn(payload)
    except Exception as ex:
        status, style = 0, f"exception:{type(ex).__name__}"
    entry["wake_http_status"] = status
    entry["wake_style"] = style
    entry["wake_status"] = "accepted_not_delivered" if 200 <= int(status or 0) < 300 else "wake_failed"
    if log:
        log(f"stage-track wake key={key} notification_id={payload.get('notification_id')} "
            f"HTTP {status} -> {entry['wake_status']} (accepted is NOT delivered) night={bool(payload.get('night_signal'))}")
    return {"key": key, "status": entry["wake_status"], "http": status,
            "notification_id": payload.get("notification_id")}


def _emit(store, state, report, wake_queue, cand: dict, meta_extra: dict | None = None):
    key = cand.pop("_key")
    do_push = cand.pop("_push", True)
    if key in state["emitted"]:
        return None
    out_path = OUT_DIR / (key.replace("|", "_") + ".json")
    _atomic_write(out_path, cand)
    meta = {
        "key": key, "kind": cand.get("kind"), "path": str(out_path),
        "night": cand.get("night_signal"), "push": do_push,
        **(meta_extra or {}),
    }
    state["emitted"][key] = {
        "at": report["run_at"], "path": str(out_path), "kind": cand.get("kind"),
        "push": do_push,
    }
    report["new_candidates"].append(meta)
    if do_push and store is not None:
        try:
            batch = store.enqueue_candidate(cand)
            if batch:
                meta["notification_id"] = batch["id"]
                report["enqueued"].append(batch["id"])
                state["emitted"][key]["notification_id"] = batch["id"]
                wake_queue.append(key)
        except Exception as ex:
            report["errors"].append({"key": key, "error": f"enqueue:{type(ex).__name__}:{ex}"[:160]})
    elif not do_push:
        report["recorded_only"].append(meta)
    return meta


def evaluate_ticket(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    """Return stage candidate dicts (may include push=False record-only)."""
    # resolve RS high from bars at rs_t if needed
    rs = x.get("rs")
    if bars:
        for b in bars:
            if b[0] == x["rs_t"]:
                rs = b[2]  # high
                break
    x = dict(x, rs=float(rs if rs is not None else x["stop"]))

    out = []
    three = find_three_close_below(x, bars)
    first_hinted = bool(ticket_state.get("first_entry_hinted"))
    no_more_entry = bool(ticket_state.get("no_more_entry"))
    fib_done = set(ticket_state.get("fib_emitted") or [])

    # --- three close ---
    if three and three["complete_close_ms"] > cut_ms:
        if three["near"] and not first_hinted and not no_more_entry and not path_reached_fib10(x, bars, three["complete_close_ms"]):
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空。"
                f"破颈后连续 3 根收盘在颈下，完成于 {three['complete_bar']}，"
                f"收盘 {three['close']}，外延颈 {three['neck']:.8g}，距颈约 {three['dist_pct']}%。"
                f"收盘仍不低于官方入场 {three['entry']}，属离颈线不远。"
                f"提示第一次入场：轻仓，可亏 15 USDT。仍优先等回踩，未回踩不追空。只通知不下单。"
            )
            out.append(build_stage_candidate(
                kind="stage_first_entry_hint", x=x,
                stage="提示第一次入场（轻仓，可亏15）",
                entry_hint="第一次入场（轻仓，可亏15）",
                situation="连续3根收盘在颈下，离颈线不远",
                body=body, confirm_close_ms=three["complete_close_ms"],
                extra_key=three["complete_bar"], push=True, stage_cash="15",
            ))
            first_hinted = True
            ticket_state["first_entry_hinted"] = True
            ticket_state["first_entry_bar"] = three["complete_bar"]
        elif not three["near"] and not ticket_state.get("left_recorded"):
            # record only
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']}："
                f"连续3根收盘在颈下完成于 {three['complete_bar']}，收盘 {three['close']} < 官方入场 {three['entry']}，"
                f"已离开颈线，不提示追价。未回踩不追空。只记录不推送。"
            )
            out.append(build_stage_candidate(
                kind="stage_three_close_left", x=x,
                stage="第一次入场条件成立但已离开颈线，不追",
                entry_hint="尚未提示第一次入场",
                situation="连续3根收盘在颈下，但已离开颈线，不追",
                body=body, confirm_close_ms=three["complete_close_ms"],
                extra_key=three["complete_bar"], push=False,
            ))
            ticket_state["left_recorded"] = True

    # --- fib guides ---
    for hit in fib_hits(x, bars):
        if hit["name"] in fib_done:
            continue
        if hit["confirm_close_ms"] <= cut_ms:
            continue
        body = (
            f"{x['exchange']} {x['symbol']} {x['tf']} 斐波那契 {hit['name']}："
            f"{hit['word']}。{hit['bar']} 最低 {hit['low']} 触及指引位 {hit['level']}。"
            f"官方 TP1/TP2 不动。只通知不下单。"
        )
        out.append(build_stage_candidate(
            kind=f"stage_fib_{hit['name']}", x=x,
            stage=hit["stage"],
            entry_hint=("第一次入场（轻仓，可亏15）" if first_hinted else "尚未提示第一次入场"),
            situation=f"已到斐波那契{hit['name']}指引位",
            body=body, confirm_close_ms=hit["confirm_close_ms"],
            extra_key=hit["bar"], push=True,
        ))
        fib_done.add(hit["name"])
        ticket_state["fib_emitted"] = sorted(fib_done)
        if hit["name"] == "1.0":
            ticket_state["reached_fib10"] = True

    # --- retest episodes ---
    r = NRT.classify(bars, dict(
        id=x["event_id"], step=x["step"], t1=x["t1"], y1=x["y1"], t2=x["t2"], y2=x["y2"],
        tb=x["tb"], rs=x["rs"], stop=x["stop"], tp1=x.get("tp1"),
    ))
    ticket_state["retest_final"] = r.get("final")
    for ep in r.get("episodes") or []:
        conf_bars = [b for b in bars if NRT.fmt(b[0]) == ep["result_bar"]]
        if not conf_bars:
            continue
        confirm_close_ms = conf_bars[0][0] + x["step"]
        if confirm_close_ms <= cut_ms:
            continue
        result = ep.get("result") or ""

        # wick-only touch then back: record only
        if result.startswith("回攻触及后回落"):
            out.append(build_stage_candidate(
                kind="stage_retest_wick_only", x=x,
                stage="回攻颈线",
                entry_hint=("第一次入场（轻仓，可亏15）" if first_hinted else "尚未提示第一次入场"),
                situation="回攻触及后回落（仅影线，不算回攻失败）",
                body=(f"{x['exchange']} {x['symbol']} {x['tf']} 回攻触及后回落：{ep.get('detail')}。"
                      f"不算回攻失败，不发第二次入场。只记录。"),
                confirm_close_ms=confirm_close_ms,
                extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=False,
            ))
            continue

        if result == "回攻失败" and ep.get("push_candidate"):
            # after fib1.0: no more entry on retest
            if ticket_state.get("reached_fib10") or path_reached_fib10(x, bars, confirm_close_ms):
                no_more_entry = True
                ticket_state["no_more_entry"] = True
                out.append(build_stage_candidate(
                    kind="stage_retest_fail_after_fib", x=x,
                    stage="回攻颈线失败（提示第二次入场，加仓，可亏30）",
                    entry_hint="不再入场",
                    situation="已到斐波那契1.0之后回攻，不再入场",
                    body=(f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线失败，但破位后已到斐波那契1.0（或1.0～1.272），"
                          f"不再入场。{ep.get('detail')}。只通知不下单。"),
                    confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ))
                # fix stage label — use 回攻颈线失败 wording but entry 不再入场
                continue
            if first_hinted and not no_more_entry:
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线失败："
                    f"回攻 {ep.get('start_bar')} 起，{ep.get('result_bar')} 确认整根回到颈下。{ep.get('detail')}。"
                    f"这是第二次入场提示：加仓，可亏 30 USDT。仍优先等回踩，未回踩不追空。只通知不下单。"
                )
                out.append(build_stage_candidate(
                    kind="stage_second_entry_hint", x=x,
                    stage="回攻颈线失败（提示第二次入场，加仓，可亏30）",
                    entry_hint="第二次入场（加仓，可亏30）",
                    situation="回攻颈线失败",
                    body=body, confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True, stage_cash="30",
                ))
                ticket_state["second_entry_hinted"] = True
            else:
                # failure before first entry hint: still notify as retest failure (existing behavior), not second entry
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线失败："
                    f"回攻 {ep.get('start_bar')} 起，{ep.get('result_bar')} 确认整根回到颈下。{ep.get('detail')}。"
                    f"回攻失败不是追空许可，未回踩不追空。只通知不下单。"
                )
                out.append(build_stage_candidate(
                    kind="neckline_retest_failure", x=x,
                    stage="回攻颈线失败（提示第二次入场，加仓，可亏30）" if False else "回攻颈线",
                    entry_hint="尚未提示第一次入场",
                    situation="回攻颈线失败（尚未第一次入场提示，不加仓提示）",
                    body=body, confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ))
            continue

        if result == "回攻成功":
            if first_hinted or ticket_state.get("second_entry_hinted"):
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功：{ep.get('detail')}。"
                    f"已提示过入场或加仓，这笔不利，建议离场。不必等到官方止损。只通知，不替他平仓。"
                )
                out.append(build_stage_candidate(
                    kind="stage_retest_success_exit", x=x,
                    stage="建议离场",
                    entry_hint=("第二次入场（加仓，可亏30）" if ticket_state.get("second_entry_hinted")
                                else "第一次入场（轻仓，可亏15）"),
                    situation="回攻颈线成功，建议离场",
                    body=body, confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ))
            else:
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功（学习案例）：{ep.get('detail')}。"
                    f"此前未提示入场，不再入场。只通知不下单。"
                )
                out.append(build_stage_candidate(
                    kind="stage_retest_success_learn", x=x,
                    stage="回攻颈线成功",
                    entry_hint="不再入场",
                    situation="回攻成功，学习案例，不再入场",
                    body=body, confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ))
            no_more_entry = True
            ticket_state["no_more_entry"] = True
            continue

        if "右肩" in result or result.startswith("回攻后越过右肩"):
            pass  # covered by 回攻成功 when close>=rs

    # RS reclaim after entry tip (classify already marks 回攻成功)
    # If classify final is 破位失效 — no notify (existing rule)
    if r.get("final") and str(r["final"]).startswith("破位失效"):
        ticket_state["invalidated"] = True

    return out


def run_followup(*, log=None, enqueue: bool = True, dry_report_only: bool = False,
                 wake: bool = True, post_fn=None) -> dict:
    def _log(msg: str):
        if log:
            log(msg)
        else:
            print(msg, flush=True)

    cut = ensure_cutover()
    cut_ms = int(cut["cutover_start_ms"])
    now_ms = int(time.time() * 1000)
    state = _load_json(STATE_PATH, {"emitted": {}, "tickets": {}})
    state.setdefault("emitted", {})
    state.setdefault("tickets", {})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracked, skipped = load_tracked(now_ms)
    report = {
        "run_at": dt.datetime.now(NRT.CST).isoformat(timespec="seconds"),
        "cutover_start_shanghai": cut["cutover_start_shanghai"],
        "tracked": len(tracked), "skipped": len(skipped),
        "new_candidates": [], "recorded_only": [], "enqueued": [], "errors": [], "wakes": [],
        "results": [],
    }
    wake_queue = []
    store = None
    if enqueue and not dry_report_only:
        import notify_delivery as notify
        store = notify.Store(HERE / "notify_runtime")

    for x in tracked:
        try:
            bars = fetch_bars(x, now_ms)
        except Exception as ex:
            report["errors"].append({"event_id": x["event_id"], "error": f"fetch:{type(ex).__name__}:{ex}"[:160]})
            continue
        tid = x["event_id"]
        ticket_state = dict(state["tickets"].get(tid) or {})
        try:
            cands = evaluate_ticket(x, bars, cut_ms, ticket_state)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"eval:{type(ex).__name__}:{ex}"[:160]})
            report["errors"].append({"event_id": tid, "trace": traceback.format_exc()[-300:]})
            continue
        state["tickets"][tid] = ticket_state
        item = {"event_id": tid, "symbol": x["symbol"], "tf": x["tf"], "exchange": x["exchange"],
                "ticket": ticket_state, "candidates": []}
        for cand in cands:
            meta = _emit(store, state, report, wake_queue, cand,
                         meta_extra={"symbol": x["symbol"], "exchange": x["exchange"], "tf": x["tf"]})
            if meta:
                item["candidates"].append(meta)
        report["results"].append(item)

    if wake and store is not None:
        for k, ent in state["emitted"].items():
            if ent.get("notification_id") and not ent.get("wake_attempted") and ent.get("push", True) and k not in wake_queue:
                wake_queue.append(k)
        if wake_queue:
            try:
                fn = post_fn or _default_post_fn()
            except Exception as ex:
                fn = None
                report["errors"].append({"error": f"post_fn:{type(ex).__name__}:{ex}"[:160]})
            for k in wake_queue:
                ent = state["emitted"].get(k) or {}
                if not ent.get("notification_id") or not ent.get("push", True):
                    continue
                if fn is None:
                    continue
                _atomic_write(STATE_PATH, state)
                res = wake_candidate(k, ent, fn, _log)
                report["wakes"].append(res)
                _atomic_write(STATE_PATH, state)

    _atomic_write(STATE_PATH, state)
    _atomic_write(OUT_DIR / "last_report.json", {
        **{k: report[k] for k in report if k != "results"},
        "n_results": len(report["results"]),
        "skipped_sample": skipped[:20],
        "results": report["results"],
    })
    _log(
        f"stage-tracking followup tracked={report['tracked']} skipped={len(skipped)} "
        f"new={len(report['new_candidates'])} enqueued={len(report['enqueued'])} "
        f"recorded_only={len(report['recorded_only'])} errors={len(report['errors'])} "
        f"wakes={len(report['wakes'])} cutover={cut['cutover_start_shanghai']}"
    )
    return report


# Backward-compatible alias: scan_runner may still import neckline_retest_followup.run_followup
# After cutover, neckline_retest_followup.py becomes a thin wrapper calling this module.


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--dry-report-only", action="store_true")
    a.add_argument("--no-enqueue", action="store_true")
    a.add_argument("--no-wake", action="store_true")
    args = a.parse_args()
    rep = run_followup(enqueue=not args.no_enqueue and not args.dry_report_only,
                       dry_report_only=args.dry_report_only, wake=not args.no_wake)
    print(json.dumps({k: rep[k] for k in rep if k != "results"}, ensure_ascii=False, indent=2))
