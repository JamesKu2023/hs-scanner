"""回攻颈线失败跟踪（生产）。扫描之后独立步骤；不改扫描判定。

只跟踪已真正送达的头肩顶做空；回攻失败候选走 review → send-intent → ack。
不自己发消息、不下单。未回踩不追空不变。回攻成功只记录不推送。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import time
import traceback
import urllib.request
from pathlib import Path

import neckline_retest as NRT

HERE = Path(__file__).resolve().parent
PROD_DB = HERE / "notify_runtime" / "delivery.sqlite"
STATE_PATH = HERE / "notify_runtime" / "neckline_retest_followup_state.json"
OUT_DIR = HERE / "notify_runtime" / "neckline_retest_candidates"
OVERRIDES_PATH = HERE / "neckline_retest_not_delivered_overrides.json"
CUTOVER_PATH = HERE / "notify_runtime" / "neckline_retest_cutover.json"
STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LOOKBACK_MS = 7 * 86_400_000  # only keep tracking tickets delivered within 7 days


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
    """Record cutover start once. Failures confirmed before this are not candidates."""
    now = now or dt.datetime.now(NRT.CST)
    if CUTOVER_PATH.exists():
        return json.loads(CUTOVER_PATH.read_text(encoding="utf-8"))
    data = {
        "cutover_start_shanghai": now.astimezone(NRT.CST).isoformat(timespec="seconds"),
        "cutover_start_ms": int(now.timestamp() * 1000),
        "note": "接入后确认的回攻失败才生成候选；此前历史不补发",
        "spec": "/workspace/trading/coordination/20261215_neckline_retest_success_failure_spec.md",
    }
    _atomic_write(CUTOVER_PATH, data)
    return data


def _neck_points(row: dict, idx: dict) -> tuple[int, float, int, float, str] | None:
    """Return (t1,y1,t2,y2,note). Prefer official break_level/neck at break bar + chart_spec slope.

    AVAAIUSDT 等个别旧事件 chart_spec 的 y1/y2 外延后与 row.break_level 对不上；
    以官方破位颈为锚、保留图上斜率，避免用错颈线。
    """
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
        # relative drift: if > 0.05% of price (or absolute > tiny), re-anchor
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
            out.append(dict(
                event_id=e["id"], signal_id=sid, exchange=r.get("exchange"), symbol=r.get("symbol"),
                tf=tf, step=STEP[tf], t1=t1, y1=y1, t2=t2, y2=y2, tb=idx["break_i"], rs_t=idx["R"],
                stop=float(stop), entry=r.get("official_entry"), tp1=r.get("target_1h"),
                delivered_ms=delivered_ms, notification_id=(e.get("receipt") or {}).get("notification_id"),
                neck_note=neck_note,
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
            # k[6]=close_time; only fully closed bars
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


def dedupe_key(event_id: str, ep: dict) -> str:
    raw = f"{event_id}|{ep['n']}|{ep['start_bar']}"
    return "retest-fail|" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def build_candidate(x: dict, ep: dict, confirm_close_ms: int) -> dict:
    night = NRT.is_night(confirm_close_ms) if hasattr(NRT, "is_night") else (0 <= dt.datetime.fromtimestamp(confirm_close_ms/1000, NRT.CST).hour < 9)
    key = dedupe_key(x["event_id"], ep)
    prefix = "【夜间信号】" if night else ""
    text = (f"{prefix}回攻颈线失败：{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空。"
            f"回攻 {ep['start_bar']} 起，{ep['result_bar']} 确认整根回到颈下。{ep['detail']}。"
            "回攻失败不是追空许可，未回踩不追空。只通知不下单。")
    sig = dict(
        kind="neckline_retest_failure", status="回攻颈线失败",
        signal_id=f"retest-fail|{x['signal_id']}|{ep['n']}",
        source_event_id=x["event_id"], source_notification_id=x["notification_id"],
        event_id=key, exchange=x["exchange"], symbol=x["symbol"], timeframe=x["tf"],
        episode=ep["n"], night_signal=night, text=text,
        push=False, new_entry=False, chase_allowed=False,
        not_a_break_neck_reissue=True, unverified=True,
        confirm_bar=ep["result_bar"], confirm_close_ms=confirm_close_ms,
    )
    return dict(
        kind="neckline_retest_failure", signals=[sig], text=text,
        delivery_ack_required=True, delivery_status="candidate_review_not_delivery",
        push=False, send_performed=False, transport="none", night_signal=night,
        receipt_protocol="local_operator_v2; review -> send-intent -> actual SendToUser -> ack",
        notification_id="notification-" + hashlib.sha256(key.encode()).hexdigest()[:32],
    )


def _default_post_fn():
    """Existing webhook transport used by formal break notices (scan_runner._post_webhook_http).

    Imported lazily from the running module: the daemon runs scan_runner as __main__, so reuse that
    instance instead of importing a second copy. Only the HTTP transport is used; the ledger batch
    created by enqueue_candidate stays the one reviewed -> send-intent -> acked.
    """
    import sys
    for name in ("__main__", "scan_runner"):
        m = sys.modules.get(name)
        fn = getattr(m, "_post_webhook_http", None)
        if fn is not None and hasattr(m, "delivery_store"):
            return fn
    import scan_runner
    return scan_runner._post_webhook_http


def wake_candidate(key: str, entry: dict, post_fn, log=None) -> dict:
    """Wake the webhook routine once for a registered candidate.

    At most one wake attempt per candidate (wake_attempted). A failed attempt is recorded, not retried,
    so the same candidate never wakes twice. HTTP 2xx is only 'accepted', never delivery.
    """
    if entry.get("wake_attempted"):
        return {"key": key, "skipped": "already_attempted"}
    path = Path(entry.get("path") or "")
    if not path.exists():
        entry.update(wake_attempted=True, wake_status="candidate_file_missing")
        return {"key": key, "status": "candidate_file_missing"}
    cand = json.loads(path.read_text(encoding="utf-8"))
    payload = json.loads(json.dumps(cand, ensure_ascii=False))
    if entry.get("notification_id"):
        payload["notification_id"] = entry["notification_id"]
    payload.update(
        wake_reason="neckline_retest_failure_candidate_registered",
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
        log(f"neckline-retest wake key={key} notification_id={payload.get('notification_id')} "
            f"HTTP {status} -> {entry['wake_status']} (accepted is NOT delivered) night={bool(payload.get('night_signal'))}")
    return {"key": key, "status": entry["wake_status"], "http": status,
            "notification_id": payload.get("notification_id")}


def run_followup(*, log=None, enqueue: bool = True, dry_report_only: bool = False, wake: bool = True, post_fn=None) -> dict:
    """Scan delivered H&S-top shorts for neckline-retest failure after cutover.

    enqueue=True registers candidates via notify_delivery.Store.enqueue_candidate (no send).
    dry_report_only=True writes candidate JSON but does not enqueue.
    """
    def _log(msg: str):
        if log:
            log(msg)
        else:
            print(msg, flush=True)

    cut = ensure_cutover()
    cut_ms = int(cut["cutover_start_ms"])
    now_ms = int(time.time() * 1000)
    state = _load_json(STATE_PATH, {"emitted": {}})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracked, skipped = load_tracked(now_ms)
    report = {
        "run_at": dt.datetime.now(NRT.CST).isoformat(timespec="seconds"),
        "cutover_start_shanghai": cut["cutover_start_shanghai"],
        "tracked": len(tracked), "skipped": len(skipped),
        "new_candidates": [], "results": [], "enqueued": [], "errors": [], "wakes": [],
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
        by_t = {b[0]: b for b in bars}
        if x["tb"] not in by_t or x["rs_t"] not in by_t:
            report["errors"].append({"event_id": x["event_id"], "error": "bars_missing_break_or_rs",
                                     "neck_note": x.get("neck_note")})
            continue
        x["rs"] = by_t[x["rs_t"]][2]
        r = NRT.classify(bars, dict(x, id=x["event_id"]))
        item = {"event_id": x["event_id"], "symbol": x["symbol"], "tf": x["tf"],
                "exchange": x["exchange"], "final": r["final"], "neck_note": x.get("neck_note"),
                "candidates": []}
        for ep in r["episodes"]:
            if not ep.get("push_candidate"):
                continue
            # confirmation close time = open + step
            conf_bars = [b for b in bars if NRT.fmt(b[0]) == ep["result_bar"]]
            if not conf_bars:
                continue
            confirm_close_ms = conf_bars[0][0] + x["step"]
            if confirm_close_ms <= cut_ms:
                # historical: before cutover, do not emit
                continue
            key = dedupe_key(x["event_id"], ep)
            if key in state["emitted"]:
                continue
            cand = build_candidate(x, ep, confirm_close_ms)
            out_path = OUT_DIR / (key.replace("|", "_") + ".json")
            _atomic_write(out_path, cand)
            meta = {
                "key": key, "symbol": x["symbol"], "exchange": x["exchange"], "tf": x["tf"],
                "confirm_bar": ep["result_bar"],
                "confirm_close_shanghai": dt.datetime.fromtimestamp(confirm_close_ms/1000, NRT.CST).isoformat(timespec="seconds"),
                "path": str(out_path), "night": cand["night_signal"],
                "source_event_id": x["event_id"],
            }
            item["candidates"].append(meta)
            report["new_candidates"].append(meta)
            state["emitted"][key] = {
                "event_id": x["event_id"], "at": report["run_at"],
                "confirm_close_ms": confirm_close_ms, "path": str(out_path),
            }
            if store is not None:
                try:
                    batch = store.enqueue_candidate(cand)
                    if batch:
                        meta["notification_id"] = batch["id"]
                        report["enqueued"].append(batch["id"])
                        state["emitted"][key]["notification_id"] = batch["id"]
                        wake_queue.append(key)
                except Exception as ex:
                    report["errors"].append({"event_id": x["event_id"], "error": f"enqueue:{type(ex).__name__}:{ex}"[:160]})
        report["results"].append(item)

    if wake and store is not None:
        # also pick up registered-but-never-woken candidates from earlier rounds (e.g. before this fix)
        for k, ent in state["emitted"].items():
            if ent.get("notification_id") and not ent.get("wake_attempted") and k not in wake_queue:
                if int(ent.get("confirm_close_ms") or 0) > cut_ms:
                    wake_queue.append(k)
        if wake_queue:
            try:
                fn = post_fn or _default_post_fn()
            except Exception as ex:
                fn = None
                report["errors"].append({"error": f"post_fn:{type(ex).__name__}:{ex}"[:160]})
            for k in wake_queue:
                ent = state["emitted"].get(k) or {}
                if not ent.get("notification_id"):
                    continue  # not registered; do not wake
                if fn is None:
                    continue
                _atomic_write(STATE_PATH, state)  # persist registration before waking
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
    # 回攻成功、仅影线触及等结论只记录，不推送。
    _atomic_write(OUT_DIR / "last_results.json", {
        "run_at": report["run_at"],
        "results": [
            {"event_id": it.get("event_id"), "symbol": it.get("symbol"),
             "exchange": it.get("exchange"), "tf": it.get("tf"),
             "final": it.get("final")}
            for it in report["results"]
        ],
    })
    _log(
        f"neckline-retest followup tracked={report['tracked']} skipped={report['skipped']} "
        f"new_candidates={len(report['new_candidates'])} enqueued={len(report['enqueued'])} "
        f"errors={len(report['errors'])} wakes={len(report['wakes'])} cutover={cut['cutover_start_shanghai']}"
    )
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dry-report-only", action="store_true", help="write candidates, do not enqueue")
    p.add_argument("--no-enqueue", action="store_true")
    a = p.parse_args()
    rep = run_followup(enqueue=not a.no_enqueue and not a.dry_report_only,
                       dry_report_only=a.dry_report_only)
    print(json.dumps({
        "tracked": rep["tracked"], "skipped": rep["skipped"],
        "new_candidates": len(rep["new_candidates"]),
        "enqueued": len(rep["enqueued"]), "errors": len(rep["errors"]),
        "cutover": rep["cutover_start_shanghai"],
        "candidates": rep["new_candidates"],
    }, ensure_ascii=False, indent=1))
