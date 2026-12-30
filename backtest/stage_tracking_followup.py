"""破颈后阶段跟踪（生产候选）。扫描之后独立步骤；不改扫描判定与认肩门。

跟踪已真正送达的头肩顶做空（规格 20261216_retest_cases_after_entry.md）：
- 连续 3 根收盘在颈下且收盘仍 >= 官方入场、且完成时未到 fib1.0/不在 1.0～1.272：第一次入场（轻仓，可亏15）
- 三根成立但已离开官方入场，或不满足 3 根：不提示追价入场
- 三根完成时已到 fib1.0 或落在 1.0～1.272：不入场（来不及）
- 理想回攻失败（量比较小，未到颈或到颈但薄弱）：第二次入场（加仓，可亏30）
- T-60：回攻失败三类节点须低周期（15m→5m+3m / 1H→15m+5m / 4H→1H+15m）K线+量能+MACD/RSI 至少二维共振才推送；节点1（不到颈线）更严须有反转K线；假回落拦截为只记录不推送
- T-61 五步实战状态机（做空；倒头肩做多镜像）：
  1) 首次跌破颈线→介入跟踪（破颈通知本身）
  2) 连续3根收盘在颈下→第一次入场（15U）
  3) 反攻颈线失败（不到颈线+低周期看跌共振）→第二次入场（30U）
  4) 反攻颈线成功（连续3根收盘站稳颈线上方）→持仓风险警告 push=True（不作新开单）
  5) 反攻颈线成功后反攻右肩失败（未收盘站上右肩/未触止损+低周期看跌共振）→第三次入场（50U）
- 非理想回攻失败：仍通知；量特别大则重视；不加理想加仓措辞
- 收盘站上右肩/触及官方止损/回攻成功后持续抬高不回落→建议离场
- 第二次入场后二次破颈或确认往目标走→仍可作为第三次入场备选路径（可亏50）；建议止损写本轮回攻高点上方（官方止损公式不改）
- 既有时间托底（入场起 15m8/1H4/4H3）与形态跨度滞留（破位后根数≥L到R跨度且不上不下）并用
- 斐波那契 1.0/1.272/1.618：恭喜/再恭喜/宣告成功（不改官方 TP）
- 量能对照近20根均量：≥1.5×特别大，≤0.8×比较小；非硬门，不扣破颈通知

只走 review → send-intent → ack。HTTP 200 / accepted 不是送达。
不下单。未回踩不追空不变。淘汰/观望/过期旧信号不补发。
Spec: /workspace/trading/coordination/20261216_retest_cases_after_entry.md
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import sqlite3
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import neckline_retest as NRT
import ltf_retest_confirm as LTF

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from notify_status_line import prepend_status, status_header
except ImportError:  # pragma: no cover
    from coordination.notify_status_line import prepend_status, status_header  # type: ignore

PROD_DB = HERE / "notify_runtime" / "delivery.sqlite"
INTRABAR_WATCH_TICKETS_PATH = HERE / "scan_out" / "intrabar_watch_tickets.json"
STATE_PATH = HERE / "notify_runtime" / "stage_tracking_followup_state.json"
# keep legacy retest state path readable for migration notes only
LEGACY_RETEST_STATE = HERE / "notify_runtime" / "neckline_retest_followup_state.json"
OUT_DIR = HERE / "notify_runtime" / "stage_tracking_candidates"
OVERRIDES_PATH = HERE / "neckline_retest_not_delivered_overrides.json"
CUTOVER_PATH = HERE / "notify_runtime" / "stage_tracking_cutover.json"
STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
TIME_FLOOR_BARS = {"15m": 8, "1h": 4, "4h": 3}  # from entry, existing rule
VOL_BASE_N = 20
VOL_HIGH_MULT = 1.5   # 特别大；工程对照，非文献
VOL_LOW_MULT = 0.8    # 比较小；工程对照，非文献
LOOKBACK_MS = 7 * 24 * 3600 * 1000

def _resolve_three_stage_py() -> Path:
    """Repo-relative position_calc first (GitHub Actions checkout), then box production path."""
    _repo = Path(__file__).resolve().parent.parent / "position_calc" / "three_stage.py"
    if _repo.exists():
        return _repo
    return Path("/workspace/trading/position_calc/three_stage.py")


THREE_STAGE_PY = _resolve_three_stage_py()
VENV_PY = Path("/workspace/venv/bin/python")


def _ro_db(path: Path | None = None):
    p = PROD_DB if path is None else path
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # T-76：notify_runtime 必须 0700（notify_delivery 校验）；parents 创建默认 0755，这里收紧。
    for _anc in (path.parent, path.parent.parent):
        if _anc.name == "notify_runtime":
            try:
                os.chmod(_anc, 0o700)
            except OSError:
                pass
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def physical_ticket_key(tk: dict | None) -> str:
    """Physical pattern key used to collapse twin tickets that only differ by status."""
    if not isinstance(tk, dict):
        return ""
    try:
        import notify_delivery as _nd
        key = _nd.physical_pattern_key(tk)
        if key:
            return key
    except Exception:
        pass
    exch = str(tk.get("exchange") or "binance")
    sym = str(tk.get("symbol") or "")
    tf = str(tk.get("tf") or tk.get("timeframe") or "15m")
    side = str(tk.get("side") or ("long" if str(tk.get("signal_id") or "").startswith("ihs-long") else "short"))
    h_time = str(tk.get("H_time") or "")
    if not h_time:
        parts = str(tk.get("signal_id") or "").split("|")
        for p in parts:
            if len(p) >= 16 and p[4] == "-" and p[10] == " ":
                h_time = p
                break
    return "|".join([exch, sym, tf, side, h_time, str(tk.get("tb") or ""), str(tk.get("rs_t") or "")])


def _ticket_rank(tk: dict) -> tuple:
    status = ""
    sid = str(tk.get("signal_id") or "")
    if sid:
        status = sid.split("|")[-1]
    status = str((tk.get("row") or {}).get("status") or tk.get("status") or status)
    advanced = 1 if status == "可入场" else 0
    return (int(tk.get("delivered_ms") or 0), advanced)


def merge_twin_tickets_in_state(state: dict) -> dict:
    """Collapse already-persisted twin tickets that share one physical pattern.

    Keeps the latest valid snapshot, unions emitted / sent_dedup history, and
    rewrites ticket-state onto the surviving event_id. Safe to run on every load.
    """
    if not isinstance(state, dict):
        return state
    deliv = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    tickets = state.get("tickets") if isinstance(state.get("tickets"), dict) else {}
    groups: dict[str, list[tuple[str, dict]]] = {}
    for eid, snap in list(deliv.items()):
        if not isinstance(snap, dict):
            continue
        key = physical_ticket_key(snap)
        if not key or key.endswith("||||") or not snap.get("symbol"):
            continue
        groups.setdefault(key, []).append((str(eid), snap))
    alias_to_canon: dict[str, str] = {}
    for key, items in groups.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda it: _ticket_rank(it[1]))
        canon_eid, canon_snap = items_sorted[0][0], dict(items_sorted[0][1])
        latest_snap = dict(items_sorted[-1][1])
        merged_snap = dict(canon_snap)
        for _, snap in items_sorted:
            for k, v in snap.items():
                if v is not None:
                    merged_snap[k] = v
        merged_snap["event_id"] = canon_eid
        aliases = [eid for eid, _ in items_sorted if eid != canon_eid]
        merged_snap["alias_event_ids"] = sorted(set(list(merged_snap.get("alias_event_ids") or []) + aliases))
        try:
            import notify_delivery as _nd
            merged_snap["signal_id"] = _nd.physical_pattern_key(merged_snap) or merged_snap.get("signal_id")
        except Exception:
            pass
        deliv[canon_eid] = merged_snap
        merged_ticket_state = {}
        for eid, _snap in items_sorted:
            rec = tickets.get(eid)
            if isinstance(rec, dict):
                merged_ticket_state.update(rec)
        if merged_ticket_state:
            tickets[canon_eid] = merged_ticket_state
        for eid in aliases:
            alias_to_canon[eid] = canon_eid
            deliv.pop(eid, None)
            tickets.pop(eid, None)
        _ = latest_snap
    if alias_to_canon:
        emitted = state.get("emitted") if isinstance(state.get("emitted"), dict) else {}
        for ek, ev in list(emitted.items()):
            if not isinstance(ev, dict):
                continue
            src = str(ev.get("source_event_id") or "")
            if src in alias_to_canon:
                ev = dict(ev)
                ev["source_event_id"] = alias_to_canon[src]
                ev["alias_source_event_id"] = src
                emitted[ek] = ev
        state["emitted"] = emitted
        sent = state.get("sent_dedup_keys") if isinstance(state.get("sent_dedup_keys"), dict) else {}
        extra = {}
        for dk, dv in list(sent.items()):
            for alias, canon in alias_to_canon.items():
                if str(dk).startswith(alias + "|"):
                    extra[canon + str(dk)[len(alias):]] = dv
        sent.update(extra)
        state["sent_dedup_keys"] = sent
        state["twin_ticket_aliases"] = {**(state.get("twin_ticket_aliases") or {}), **alias_to_canon}
    state["delivered_tickets"] = deliv
    state["tickets"] = tickets
    return state


def _load_stage_state(default=None):
    state = _load_json(STATE_PATH, default or {"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    if not isinstance(state, dict):
        state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}}
    return merge_twin_tickets_in_state(state)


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



def _sh_ms(s) -> int | None:
    if not s:
        return None
    try:
        d = dt.datetime.fromisoformat(str(s).strip())
        if d.tzinfo is None:
            d = d.replace(tzinfo=NRT.CST)
        return int(d.timestamp() * 1000)
    except Exception:
        return None


def _load_ihs_ticket(e: dict, r: dict, sid: str, now_ms: int, skipped: list):
    """Build a tracked 倒头肩做多 ticket from a delivered notify row (T-53)."""
    tf = (r.get("timeframe") or "").lower()
    if tf not in STEP:
        skipped.append((e["id"], "ihs_missing_tf")); return None
    st = STEP[tf]
    if r.get("kind") == "touch":
        skipped.append((e["id"], "ihs_touch_not_close_break")); return None
    tb = _sh_ms(r.get("break_bar_shanghai"))
    if tb is None or r.get("break_i") is None:
        skipped.append((e["id"], "ihs_missing_break_bar")); return None
    bi = int(r["break_i"])

    def at(idx):
        return None if idx is None else tb - (bi - int(idx)) * st

    lt, rt = r.get("lt"), r.get("rt")
    if lt is None or rt is None:
        idx = (r.get("notify_structure_gate") or {}).get("indices") or {}
        lt = lt if lt is not None else idx.get("lt")
        rt = rt if rt is not None else idx.get("rt")
    y1, y2 = r.get("y1"), r.get("y2")
    if None in (lt, rt, y1, y2):
        skipped.append((e["id"], "ihs_missing_neck_points")); return None
    t1, t2 = at(lt), at(rt)
    if t2 == t1:
        skipped.append((e["id"], "ihs_missing_neck_points")); return None
    y1, y2 = float(y1), float(y2)
    slope = (y2 - y1) / (t2 - t1)
    bl = r.get("break_level", r.get("neck"))
    neck_note = "ihs_row"
    if bl is not None:
        bl = float(bl)
        raw = y1 + slope * (tb - t1)
        if abs(raw - bl) > max(abs(bl) * 5e-4, 1e-12):
            y1 = bl - slope * (tb - t1)
            y2 = y1 + slope * (t2 - t1)
            neck_note = f"ihs_break_level_anchor|raw={raw:.10g}|bl={bl:.10g}"
    stop = r.get("stop")
    if stop is None:
        skipped.append((e["id"], "missing_stop")); return None
    try:
        delivered_ms = int(dt.datetime.fromisoformat(e["receipt"]["observed_at"]).timestamp() * 1000)
    except Exception:
        skipped.append((e["id"], "bad_receipt_time")); return None
    if now_ms - delivered_ms > LOOKBACK_MS:
        skipped.append((e["id"], "older_than_lookback")); return None
    rs_t = at(r.get("R")) if r.get("R") is not None else _sh_ms(r.get("R_time"))
    L_ms = at(r.get("L")) if r.get("L") is not None else _sh_ms(r.get("L_time"))
    if rs_t is None:
        skipped.append((e["id"], "ihs_missing_rs_time")); return None
    fib = r.get("fib_ext") if isinstance(r.get("fib_ext"), dict) else None
    fib_src = "row" if fib else None
    if not fib:
        fib = ihs_fib_ext(r)
        fib_src = "computed_mirror" if fib else None
    rs_low = r.get("rs_low")
    return dict(
        event_id=e["id"], signal_id=sid, exchange=r.get("exchange"), symbol=r.get("symbol"),
        tf=tf, step=st, t1=int(t1), y1=y1, t2=int(t2), y2=y2, tb=int(tb), rs_t=int(rs_t),
        L_ms=int(L_ms) if L_ms is not None else None,
        stop=float(stop), entry=r.get("official_entry", r.get("entry")), tp1=r.get("target_1h"),
        tp2=r.get("target_15h"),
        rs=float(rs_low) if rs_low is not None else float(stop),
        rs_low=float(rs_low) if rs_low is not None else None,
        delivered_ms=delivered_ms, notification_id=(e.get("receipt") or {}).get("notification_id"),
        neck_note=neck_note, fib_ext=fib, fib_ext_source=fib_src, row=r,
        side="long", pattern="ihs",
    )


def _is_contract_tradable(exchange: str | None, symbol: str | None) -> bool:
    """Return False when contract_trading_filter marks the contract non-TRADING / non-live."""
    if not symbol:
        return True
    try:
        import contract_trading_filter as _ctf
        return bool(_ctf.is_tradable(str(exchange or "binance"), str(symbol)))
    except Exception:
        return True


def load_tracked(now_ms: int):
    ov = _load_json(OVERRIDES_PATH, {"not_delivered_event_ids": [], "culled_event_ids": []})
    not_sent = set(ov.get("not_delivered_event_ids") or [])
    culled = set(ov.get("culled_event_ids") or [])
    out, skipped = [], []
    if PROD_DB.exists():
      with _ro_db() as c:
        for (body,) in c.execute("select body from events"):
            e = json.loads(body)
            r = e.get("row") or {}
            sid = e.get("signal_id") or ""
            if e.get("state") != "delivered" or not e.get("receipt"):
                continue
            if sid.startswith("ihs-long") or r.get("pattern") == "ihs" or r.get("side") == "long":
                # T-53: 倒头肩做多镜像跟踪
                tk = _load_ihs_ticket(e, r, sid, now_ms, skipped)
                if tk is not None:
                    if e["id"] in not_sent:
                        skipped.append((e["id"], "mixed_batch_not_actually_sent")); continue
                    if e["id"] in culled or str(r.get("pattern_cull_status") or "").startswith("淘汰") or r.get("pattern_cull") is True or _ticket_pattern_culled(tk) or _ticket_pattern_culled(r):
                        skipped.append((e["id"], "culled")); continue
                    if not _is_contract_tradable(tk.get("exchange"), tk.get("symbol")):
                        skipped.append((e["id"], "contract_not_tradable")); continue
                    out.append(tk)
                continue
            if e["id"] in not_sent:
                skipped.append((e["id"], "mixed_batch_not_actually_sent")); continue
            if e["id"] in culled or str(r.get("pattern_cull_status") or "").startswith("淘汰") or r.get("pattern_cull") is True or _ticket_pattern_culled(r):
                skipped.append((e["id"], "culled")); continue
            if not _is_contract_tradable(r.get("exchange"), r.get("symbol")):
                skipped.append((e["id"], "contract_not_tradable")); continue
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
            L_ms = idx.get("L")
            out.append(dict(
                event_id=e["id"], signal_id=sid, exchange=r.get("exchange"), symbol=r.get("symbol"),
                tf=tf, step=STEP[tf], t1=t1, y1=y1, t2=t2, y2=y2, tb=idx["break_i"], rs_t=idx["R"],
                L_ms=int(L_ms) if L_ms is not None else None,
                stop=float(stop), entry=r.get("official_entry"), tp1=r.get("target_1h"),
                tp2=r.get("target_15h"),
                rs=float(rs_px) if rs_px is not None else float(stop),
                delivered_ms=delivered_ms, notification_id=(e.get("receipt") or {}).get("notification_id"),
                neck_note=neck_note, fib_ext=fib, row=r,
            ))
    # T-89：盘中首次触颈不推送也不入小级别跟踪池（已删除 intrabar_watch_tickets 读取）
    return out, skipped


# OKX history-candles 小时及以上周期必须大写（1H/4H），小写 1h/4h 返回 51000 空数据，
# 导致欧易 1H/4H 票（如 DGAI 4H）阶段跟踪每轮 eval 失败、从未进入跟踪。
_OKX_BAR = {"15m": "15m", "1h": "1H", "4h": "4H"}


def fetch_bars(x: dict, now_ms: int):
    st = x["step"]
    start = min(x["tb"], x["rs_t"]) - st
    end = x["tb"] + (NRT.HORIZON_BARS + 2) * st
    rows = []
    if x["exchange"] == "binance":
        import binance_data
        df = binance_data.fetch(
            x["symbol"], x["tf"], 500,
            start_ms=start, end_ms=end, allow_okx_in_pool=True,
        )
        if df is not None and len(df):
            for rec in df.itertuples(index=False):
                if int(rec.close_time) < now_ms:
                    rows.append([int(rec.open_time), float(rec.open), float(rec.high), float(rec.low), float(rec.close), float(rec.volume)])
    else:
        after = end + st
        while True:
            u = (f"https://www.okx.com/api/v5/market/history-candles?instId={x['symbol']}"
                 f"&bar={_OKX_BAR.get(str(x['tf']).lower(), x['tf'])}&after={after}&limit=100")
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            data = json.load(urllib.request.urlopen(req, timeout=20)).get("data") or []
            if not data:
                break
            for k in data:
                if k[8] == "1":
                    # OKX: [ts,o,h,l,c,vol,volCcy,volCcyQuote,confirm]
                    rows.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])])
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



def _ohlc(bar):
    return bar[0], bar[1], bar[2], bar[3], bar[4]


def _vol(bar):
    return float(bar[5]) if len(bar) > 5 and bar[5] is not None else None


def vol_baseline(bars, break_i: int) -> float | None:
    """Mean volume of up to VOL_BASE_N bars before break bar. Engineering contrast, not a gate."""
    vols = []
    for b in bars[max(0, break_i - VOL_BASE_N):break_i]:
        v = _vol(b)
        if v is not None and v >= 0:
            vols.append(v)
    if not vols:
        return None
    return sum(vols) / len(vols)


def vol_label(vol: float | None, base: float | None) -> str:
    if vol is None or base is None or base <= 0:
        return "量能未知"
    r = vol / base
    if r >= VOL_HIGH_MULT:
        return f"特别大（{r:.2f}×近{VOL_BASE_N}根均量，对照非硬门）"
    if r <= VOL_LOW_MULT:
        return f"比较小（{r:.2f}×近{VOL_BASE_N}根均量，对照非硬门）"
    return f"中等（{r:.2f}×近{VOL_BASE_N}根均量，对照非硬门）"


def episode_vol_stats(bars, ep: dict, base: float | None) -> dict:
    """Average volume over episode bars from start to result (inclusive when possible)."""
    si = ep.get("start")
    if si is None or not bars:
        return {"avg": None, "label": vol_label(None, base), "ratio": None}
    # result bar index approx: find by result_bar fmt match or use high_i
    end_i = ep.get("high_i", si)
    for i, b in enumerate(bars):
        if NRT.fmt(b[0]) == ep.get("result_bar"):
            end_i = i
            break
    vols = []
    for b in bars[si: end_i + 1]:
        v = _vol(b)
        if v is not None:
            vols.append(v)
    avg = (sum(vols) / len(vols)) if vols else None
    ratio = (avg / base) if (avg is not None and base and base > 0) else None
    return {"avg": avg, "label": vol_label(avg, base), "ratio": ratio, "is_low": (ratio is not None and ratio <= VOL_LOW_MULT),
            "is_high": (ratio is not None and ratio >= VOL_HIGH_MULT)}


def pattern_span_bars(x: dict) -> int | None:
    L = x.get("L_ms")
    R = x.get("rs_t")
    step = x.get("step")
    if L is None or R is None or not step:
        return None
    n = int(round((int(R) - int(L)) / int(step)))
    return max(1, n)


def sideways_near_neck(x: dict, bars: list, look: int) -> bool:
    """Recent closes hug the neckline (不上不下). Engineering band."""
    if not bars or look <= 0:
        return False
    recent = bars[-look:]
    rs = float(x.get("rs") or 0)
    widths = []
    for b in recent:
        t, o, h, l, cl = _ohlc(b)
        nk = neck_at(x, t)
        band = max(abs(rs - nk) * 0.5, nk * 0.003)
        widths.append(abs(cl - nk) <= band)
    return all(widths) and len(widths) >= max(2, look)


def try_upward_impulse(bars: list, start_i: int, end_i: int) -> dict:
    """Reuse five_wave_points when possible. No new wave rules. Failure → not_judged."""
    out = {"judged": False, "impulse": False, "note": "五浪未判定"}
    try:
        import numpy as np
        import five_wave_notify_gate as FW
    except Exception as ex:
        out["note"] = f"五浪模块不可用:{type(ex).__name__}"
        return out
    if end_i - start_i < 8 or start_i < 0:
        return out
    seg = bars[start_i: end_i + 1]
    high = np.array([b[2] for b in seg], dtype=float)
    low = np.array([b[3] for b in seg], dtype=float)
    close = np.array([b[4] for b in seg], dtype=float)
    # simple ATR14 unit
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    if len(tr) < 5:
        return out
    atr = np.zeros(len(seg))
    atr[0] = tr[0]
    for i in range(1, len(seg)):
        atr[i] = atr[i - 1]
        if i - 1 < len(tr):
            window = tr[max(0, i - 14):i]
            atr[i] = float(np.mean(window)) if len(window) else atr[i - 1]
    unit = np.maximum(atr, 1e-12)
    p0 = int(np.argmin(low[: max(2, len(low) // 3) + 1]))
    try:
        waves = FW.five_wave_points(high, low, unit, p0, end=len(seg) - 1)
    except Exception as ex:
        out["note"] = f"五浪调用失败:{type(ex).__name__}"
        return out
    out["judged"] = True
    status = str((waves or {}).get("status") or (waves or {}).get("note") or "")
    # completed / valid rising five-wave markers used elsewhere
    ok = bool((waves or {}).get("complete") or (waves or {}).get("ok") or "完成" in status)
    if not ok:
        # also accept explicit w5 present
        ok = (waves or {}).get("w5") is not None and (waves or {}).get("invalid") is not True
    out["impulse"] = bool(ok)
    out["note"] = "上升推动浪（既有五浪判定）" if ok else f"五浪未成推动（{status[:40]}）"
    out["raw_keys"] = sorted((waves or {}).keys())[:12]
    return out


def bar_atr(bars: list, end_i: int | None = None, period: int = 14) -> float | None:
    """Simple ATR from OHLCV bars (engineering buffer for suggested stop)."""
    if not bars:
        return None
    end = len(bars) - 1 if end_i is None else int(end_i)
    if end < 1:
        return None
    trs = []
    for i in range(1, end + 1):
        _t, _o, h, l, cl = bars[i][:5]
        pc = bars[i - 1][4]
        tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)
    if not trs:
        return None
    window = trs[-period:]
    return sum(window) / len(window)


def third_entry_suggested_stop(ep: dict, official_stop: float, atr: float | None = None) -> dict:
    """Research suggestion only; does not change official stop formula.
    Stop slightly ABOVE pullback high by 0.5×ATR (spec). Fall back to official RS stop.
    """
    hi = ep.get("high") if isinstance(ep, dict) else None
    if hi is None:
        return {"suggested": float(official_stop), "basis": "回退官方止损（缺回攻最高价）", "official": float(official_stop)}
    hi = float(hi)
    buf = 0.5 * float(atr) if atr is not None and atr > 0 else 0.0
    sug = hi + buf
    if sug >= float(official_stop) or hi >= float(official_stop):
        return {
            "suggested": float(official_stop),
            "basis": "回退官方止损（回攻高点+缓冲不低于右肩止损）",
            "official": float(official_stop),
            "retest_high": hi,
            "buffer": buf,
        }
    return {
        "suggested": sug,
        "basis": "本轮回攻最高价上方 0.5×ATR（建议；官方止损公式未改）",
        "official": float(official_stop),
        "retest_high": hi,
        "buffer": buf,
    }


def has_pullback_confirm(bars: list, conf_i: int) -> dict:
    """Confirm bar shows pullback (not still rising). Candle patterns annotate; absence is not veto.
    No tip if confirm bar itself still going up without pullback confirm.
    """
    if conf_i < 0 or conf_i >= len(bars):
        return {"ok": False, "reason": "无确认棒"}
    t, o, h, l, cl = bars[conf_i][:5]
    candles = bearish_candle_confirm(bars, conf_i)
    if candles:
        return {"ok": True, "reason": "K线:" + "、".join(candles), "candles": candles}
    if cl < o:
        return {"ok": True, "reason": "确认棒收阴", "candles": []}
    if conf_i > 0 and cl < bars[conf_i - 1][4]:
        return {"ok": True, "reason": "确认棒收盘低于前收", "candles": []}
    return {"ok": False, "reason": "确认棒仍向上/无回落确认", "candles": []}




def bearish_candle_confirm(bars: list, i: int) -> list[str]:
    """Reuse candle_pattern_labels at bar i. Annotation only, not a gate."""
    names = []
    if i < 1 or not bars:
        return names
    try:
        import candle_pattern_labels as CPL
    except Exception:
        return names
    o = [float(b[1]) for b in bars]
    h = [float(b[2]) for b in bars]
    l = [float(b[3]) for b in bars]
    c = [float(b[4]) for b in bars]
    checks = [
        ("看跌吞没", lambda: CPL.engulfing_bear(o, c, i)),
        ("乌云盖顶", lambda: CPL.CDLDARKCLOUDCOVER(o, h, l, c, i) < 0),
    ]
    # optional stronger patterns if functions exist
    for cn, attr, need_neg in (
        ("黄昏星", "CDLEVENINGSTAR", True),
        ("十字黄昏星", "CDLEVENINGDOJISTAR", True),
        ("射击之星", "CDLSHOOTINGSTAR", True),
        ("三只乌鸦", "CDL3BLACKCROWS", True),
    ):
        fn = getattr(CPL, attr, None)
        if fn is None:
            continue
        def _run(fn=fn, need_neg=need_neg):
            try:
                v = fn(o, h, l, c, i)
            except TypeError:
                try:
                    v = fn(o, h, l, c, i)
                except Exception:
                    return False
            except Exception:
                return False
            return (v < 0) if need_neg else bool(v)
        checks.append((cn, _run))
    for cn, fn in checks:
        try:
            if fn():
                names.append(cn)
        except Exception:
            pass
    return names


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
        t, o, h, l, cl = _ohlc(bars[i])
        nk = neck_at(x, t)
        if cl < nk:
            run.append(i)
            if len(run) >= 3:
                j = run[-1]
                t3, _, h3, l3, c3 = _ohlc(bars[j])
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



PENDING_EXTREME_TEXT = "待形成有效极值"
# 沿用既有已确认 swing 的右侧根数（hs_shoulder_v3_core.SW_RIGHT=2），仅用于展示是否可标回撤价。
EXTREME_CONFIRM_RIGHT_BARS = 2


def wave1_extreme_confirmed(x: dict, bars: list, end_ms: int | None = None, *, ltf_bars: list | None = None) -> bool:
    """Short-canon display check: the post-break wave-1 low is confirmed only when
    it lies on/after the break bar and at least EXTREME_CONFIRM_RIGHT_BARS later closed
    bars have bounced above it. Long tickets run in mirrored short coordinates, so the
    same test is the mirrored "real pullback confirms the swing high".
    Display only; never gates a notice.
    """
    try:
        src = ltf_bars if ltf_bars else bars
        if not src:
            return False
        step_ms = int(x.get("step") or 0)
        if ltf_bars:
            pair = EXTREME_LTF_MAP.get(str(x.get("tf") or "").lower())
            if pair:
                step_ms = int(pair[1])
        start_ms = int(x.get("rs_t") or x.get("tb") or 0)
        tb = x.get("tb")

        def _collect(seq, step):
            out = []
            for b in seq or []:
                t, _o, _h, l, _cl = _ohlc(b)
                if t < start_ms:
                    continue
                if end_ms is not None and (t + step) > int(end_ms):
                    continue
                out.append((int(t), float(l)))
            return out

        seq = _collect(src, step_ms)
        if not seq and ltf_bars and bars:
            step_ms = int(x.get("step") or 0)
            seq = _collect(bars, step_ms)
        if len(seq) <= EXTREME_CONFIRM_RIGHT_BARS:
            return False
        low_i = min(range(len(seq)), key=lambda i: (seq[i][1], -i))
        # 同一最低价多次出现时取最后一次
        m = seq[low_i][1]
        low_i = max(i for i in range(len(seq)) if seq[i][1] == m)
        if tb is not None and seq[low_i][0] < int(tb):
            return False
        after = seq[low_i + 1:]
        if len(after) < EXTREME_CONFIRM_RIGHT_BARS:
            return False
        return all(l > m for _t, l in after[:EXTREME_CONFIRM_RIGHT_BARS]) and all(l > m for _t, l in after)
    except Exception:
        return False


def wave1_display_confirmed(w1) -> bool:
    return isinstance(w1, dict) and w1.get("extreme_confirmed") is True


def compute_wave1_fib618(
    x: dict,
    bars: list,
    end_ms: int | None = None,
    *,
    ltf_bars: list | None = None,
) -> dict | None:
    """Wave-1 Fibonacci 0.618 retracement entry in canonical short coordinates.

    Short: wave 1 runs from right-shoulder high (rs) to lowest low so far -> low + 0.618*(rs - low).
    Mirror reflection P - y maps this identically to long (rs_low to highest high -> high - 0.618*(high - rs_low)).
    """
    try:
        rs = float(x["rs"])
        stop = float(x["stop"])
    except (TypeError, ValueError, KeyError):
        return None
    start_ms = int(x.get("rs_t") or x.get("tb") or 0)
    src = ltf_bars if ltf_bars else bars
    if not src:
        return None
    step_ms = int(x.get("step") or 0)
    if ltf_bars:
        tf_s = str(x.get("tf") or "").lower()
        pair = EXTREME_LTF_MAP.get(tf_s)
        if pair:
            step_ms = int(pair[1])
    lows = []
    for b in src:
        t, _o, _h, l, _cl = _ohlc(b)
        if t < start_ms:
            continue
        if end_ms is not None and (t + step_ms) > int(end_ms):
            continue
        lows.append(float(l))
    if not lows and bars:
        for b in bars:
            t, _o, _h, l, _cl = _ohlc(b)
            if t < start_ms:
                continue
            if end_ms is not None and (t + int(x.get("step") or 0)) > int(end_ms):
                continue
            lows.append(float(l))
    if not lows:
        return None
    w1_low = min(lows)
    if w1_low >= rs:
        return None
    entry_618 = w1_low + 0.618 * (rs - w1_low)
    entry_50 = w1_low + 0.50 * (rs - w1_low)
    entry_382 = w1_low + 0.382 * (rs - w1_low)
    if entry_618 >= stop:
        return None
    return {
        "rs_extreme": rs,
        "wave1_extreme": w1_low,
        "entry_618": entry_618,
        "entry_50": entry_50,
        "entry_382": entry_382,
        # 展示口径：破颈后波段极值是否已被随后已收盘 K 线回头确认。不参与任何硬门。
        "extreme_confirmed": wave1_extreme_confirmed(x, bars, end_ms=end_ms, ltf_bars=ltf_bars),
    }


def find_three_close_below_ltf(x: dict, bars: list) -> dict | None:
    """Prefer small-timeframe (15m->5m, 1h->15m, 4h->1h) 3 consecutive closes beyond neckline.

    Falls back cleanly to HTF find_three_close_below(x, bars) when small-TF bars are unavailable.
    """
    ltf_tf, ltf_step, ltf_bars = _resolve_extreme_ltf_bars(x, bars)
    if ltf_tf and ltf_step and ltf_bars:
        tb = int(x.get("tb") or 0)
        entry = x.get("entry")
        if entry is None:
            entry = neck_at(x, tb)
        entry = float(entry)
        run = []
        for i, b in enumerate(ltf_bars):
            t, _o, h, l, cl = _ohlc(b)
            if t < tb:
                continue
            nk = neck_at(x, t)
            if cl < nk:
                run.append(i)
                if len(run) >= 3:
                    j = run[-1]
                    t3, _, h3, l3, c3 = _ohlc(ltf_bars[j])
                    nk3 = neck_at(x, t3)
                    dist_pct = abs(nk3 - c3) / nk3 * 100.0 if nk3 else None
                    near = c3 >= entry
                    return dict(
                        complete_i=j,
                        complete_bar=NRT.fmt(t3),
                        complete_close_ms=t3 + int(ltf_step),
                        close=c3, neck=nk3, entry=entry, high=h3, low=l3,
                        dist_pct=None if dist_pct is None else round(dist_pct, 6),
                        near=near,
                        tf_used=ltf_tf,
                        is_ltf=True,
                        _ltf_bars=ltf_bars,
                        stage=("提示第一次入场（轻仓，可亏15）" if near
                               else "第一次入场条件成立但已离开颈线，不追"),
                    )
            else:
                run = []
        # Small-TF bars were present; if no 3 consecutive closes on LTF yet, check HTF fallback only if LTF data didn't cover post-break
        post_ltf = [b for b in ltf_bars if int(b[0]) >= tb]
        if len(post_ltf) >= 3:
            return None
    res = find_three_close_below(x, bars)
    if res is not None:
        res.setdefault("tf_used", str(x.get("tf") or ""))
        res.setdefault("is_ltf", False)
    return res



# ---------------------------------------------------------------------------
# T-87（三栋 2026-12-19 16:11 拍板）：首次轻仓入场改由「本周期」收盘站稳确认（多空镜像，short canon）
#   15m / 1H：本周期连续 3 根收盘在颈线外侧（自破位棒起计，破位棒收盘在外侧即算第 1 根）
#   4H 折中：A) 4H 连续 2 根收盘在颈线外侧；或
#            B) 4H 1 根放量实体突破（量比 ≥1.5×近20根均量、阴线实体、实体≥50%整棒、反向影线≤40%）
#               且 小周期 1H 连续 3 根收盘在颈线外侧
#   小周期 3 根不再单独触发首次轻仓入场；小周期只用于确认后的择时与回攻跟踪（T-85/T-86 不变）。
# ---------------------------------------------------------------------------
T87_HTF_CONFIRM_N = {"15m": 3, "1h": 3}
T87_4H_CONFIRM_N = 2
T87_4H_VOL_MULT = 1.5
T87_4H_BODY_MIN = 0.50
T87_4H_REV_WICK_MAX = 0.40
T87_LTF_TIMING = {"15m": "5m", "1h": "15m", "4h": "1h"}


def _t87_result(x, bars, j, entry, *, basis, n_need, tf_used):
    t3, _, h3, l3, c3 = _ohlc(bars[j])
    nk3 = neck_at(x, t3)
    dist_pct = abs(nk3 - c3) / nk3 * 100.0 if nk3 else None
    near = c3 >= entry
    return dict(
        complete_i=j,
        complete_bar=NRT.fmt(t3),
        complete_close_ms=t3 + int(x["step"]),
        close=c3, neck=nk3, entry=entry, high=h3, low=l3,
        dist_pct=None if dist_pct is None else round(dist_pct, 6),
        near=near,
        tf_used=tf_used,
        is_ltf=False,
        t87_basis=basis,
        t87_n=n_need,
        stage=("提示第一次入场（轻仓，可亏15）" if near
               else "第一次入场条件成立但已离开颈线，不追"),
    )


def _t87_first_run(x: dict, bars: list, bi: int, n_need: int):
    """Index of the bar completing the first run of n_need consecutive closes < neck, from bi inclusive."""
    run = 0
    for i in range(bi, len(bars)):
        t, _o, _h, _l, cl = _ohlc(bars[i])
        if cl < neck_at(x, t):
            run += 1
            if run >= n_need:
                return i
        else:
            run = 0
    return None


def _t87_4h_volume_body_break(bars: list, i: int, neck: float) -> dict:
    t, o, h, l, cl = _ohlc(bars[i])
    rng = h - l
    body = o - cl  # short canon: bearish body
    body_ratio = (body / rng) if rng > 0 else 0.0
    rev_wick = ((cl - l) / rng) if rng > 0 else 1.0
    vol = _vol(bars[i])
    ma20 = _bar_vol_ma20(bars, i)
    vr = (vol / ma20) if (vol is not None and ma20 is not None and ma20 > 0) else None
    ok = (
        cl < neck and cl < o and rng > 0
        and body_ratio + 1e-12 >= T87_4H_BODY_MIN
        and rev_wick <= T87_4H_REV_WICK_MAX + 1e-12
        and vr is not None and vr + 1e-12 >= T87_4H_VOL_MULT
    )
    return {"ok": bool(ok), "vol_ratio": vr, "body_ratio": body_ratio, "rev_wick": rev_wick}


def _t87_1h_three_close_ms(x: dict, bars: list, ltf_bars: list | None):
    """Close time (ms) of the 3rd consecutive 1H close < neck at/after the 4H break bar open."""
    if not ltf_bars:
        return None
    tb = int(x["tb"])
    step_1h = 3_600_000
    run = 0
    for b in sorted(ltf_bars, key=lambda r: int(r[0])):
        t, _o, _h, _l, cl = _ohlc(b)
        if t < tb:
            continue
        if cl < neck_at(x, t):
            run += 1
            if run >= 3:
                return t + step_1h
        else:
            run = 0
    return None


def find_htf_confirm_first_entry(x: dict, bars: list) -> dict | None:
    """T-87 first light-entry confirmation on the ticket's own timeframe (short canon)."""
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
    tf = str(x.get("tf") or "").lower()
    if tf != "4h":
        n_need = T87_HTF_CONFIRM_N.get(tf, 3)
        j = _t87_first_run(x, bars, bi, n_need)
        if j is None:
            return None
        return _t87_result(x, bars, j, entry, basis=f"htf_{n_need}_close", n_need=n_need, tf_used=tf)
    # 4H condition A
    ja = _t87_first_run(x, bars, bi, T87_4H_CONFIRM_N)
    ta = (int(bars[ja][0]) + int(x["step"])) if ja is not None else None
    # 4H condition B
    jb = tb_ms = None
    vb = None
    for i in range(bi, len(bars)):
        t = int(bars[i][0])
        chk = _t87_4h_volume_body_break(bars, i, neck_at(x, t))
        if chk["ok"]:
            jb, vb = i, chk
            break
    tb_ms = None
    if jb is not None:
        _ltf_tf, _ltf_step, ltf_bars = _resolve_extreme_ltf_bars(x, bars)
        t1h = _t87_1h_three_close_ms(x, bars, ltf_bars)
        if t1h is not None:
            tb_ms = max(int(bars[jb][0]) + int(x["step"]), int(t1h))
    if ta is None and tb_ms is None:
        return None
    if tb_ms is not None and (ta is None or tb_ms < ta):
        # completion bar = last closed 4H bar at tb_ms
        j = jb
        for i in range(bi, len(bars)):
            if int(bars[i][0]) + int(x["step"]) <= tb_ms:
                j = i
        res = _t87_result(x, bars, j, entry, basis="4h_vol_body_plus_1h_3close", n_need=1, tf_used="4h")
        res["complete_close_ms"] = int(tb_ms)
        res["vol_ratio"] = vb.get("vol_ratio") if vb else None
        # near/left judged on the latest close known at confirmation
        res["near"] = float(res["close"]) >= entry
        return res
    return _t87_result(x, bars, ja, entry, basis="4h_2_close", n_need=T87_4H_CONFIRM_N, tf_used="4h")


def t87_confirm_label(x: dict, three: dict) -> str:
    tf = str(x.get("tf") or "").lower()
    basis = three.get("t87_basis")
    if basis == "4h_vol_body_plus_1h_3close":
        return "4H放量实体突破且小周期(1h)连续3根收盘"
    if basis == "4h_2_close":
        return "4H连续2根收盘"
    return f"{tf or '本周期'}连续3根收盘"


def find_three_close_above(x: dict, bars: list) -> dict | None:
    """First time after break bar with 3 consecutive closes >= neck (short reclaim warn / T-61 step 4)."""
    if not bars:
        return None
    try:
        bi = [b[0] for b in bars].index(x["tb"])
    except ValueError:
        return None
    run = []
    for i in range(bi + 1, len(bars)):
        t, o, h, l, cl = _ohlc(bars[i])
        nk = neck_at(x, t)
        if cl >= nk:
            run.append(i)
            if len(run) >= 3:
                j = run[-1]
                t3, _, h3, l3, c3 = _ohlc(bars[j])
                nk3 = neck_at(x, t3)
                return dict(
                    complete_i=j,
                    complete_bar=NRT.fmt(t3),
                    complete_close_ms=t3 + x["step"],
                    close=c3, neck=nk3, high=h3, low=l3,
                    bars_above=3,
                )
        else:
            run = []
    return None


def find_rs_reject_after_reclaim(
    x: dict, bars: list, reclaim_complete_i: int, cut_ms: int,
) -> dict | None:
    """T-61 step 5: after ≥3 closes above neck, first HTF bar attacking RS then rejecting
    without closing above RS / hitting official stop.
    """
    if not bars or reclaim_complete_i is None:
        return None
    try:
        rs = float(x["rs"])
        stop = float(x["stop"])
    except (TypeError, ValueError, KeyError):
        return None
    start = max(int(reclaim_complete_i) + 1, 0)
    for i in range(start, len(bars)):
        t, o, h, l, cl = _ohlc(bars[i])
        cms = t + x["step"]
        if cms <= cut_ms:
            continue
        # hard exit — not a reject tip
        if h >= stop or cl >= rs:
            continue
        _piv = x.get("_ltf_mirror_pivot")
        note = LTF.rs_micro_touch_note(h, rs, stop, mirror_pivot=_piv)
        if not note:
            # attack zone: within ~0.3% below RS, measured on the REAL RS price
            # (long mirror: real RS = P - rs'). Short side (no pivot) unchanged.
            rs_real = rs if _piv is None else float(_piv) - rs
            if rs <= 0 or rs_real <= 0 or (rs - h) > 0.003 * rs_real:
                continue
            note = "接近右肩区域受阻（最高贴近右肩，收盘未站上右肩且未触止损）"
        body = abs(cl - o)
        upper = h - max(o, cl)
        rng = max(h - l, 1e-12)
        rejectish = (cl < o) or (upper >= max(body, rng * 0.4))
        if not rejectish:
            continue
        return dict(
            complete_i=i,
            complete_bar=NRT.fmt(t),
            confirm_close_ms=cms,
            high=h, close=cl, open=o, low=l,
            rs=rs, stop=stop, rs_note=note,
        )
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
        t, o, h, l, cl = _ohlc(bars[i])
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


def _missed_fib10_candidates(x: dict, ticket_state: dict, bars: list | None = None) -> list[dict]:
    """One compact missed notice; ticket stays closed and never enters LTF tracking."""
    if ticket_state.get("missed_fib10_notice_emitted"):
        return []
    ticket_state["missed_fib10_notice_emitted"] = True
    try:
        import first_break_prep as FBP
        row = dict(x.get("row") or {})
        row.update({
            "exchange": x.get("exchange"),
            "symbol": x.get("symbol"),
            "timeframe": x.get("tf"),
            "tf": x.get("tf"),
            "side": "long" if is_ihs_long(x) else (x.get("side") or "short"),
            "pattern": x.get("pattern"),
        })
        text = FBP.build_missed_fib10_text(row)
    except Exception:
        text = (
            f"{x.get('exchange') or ''} {x.get('symbol') or ''} {x.get('tf') or ''} "
            f"未入场先触 fib 1.0 已错失不追单"
        )
    cms = int(x.get("tb") or 0) + int(x.get("step") or 0)
    step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    bar_open_ms = int(x["tb"]) if x.get("tb") is not None else max(0, cms - step)
    night = _night(cms) if cms else False
    # Canonical emit key: one notice per ticket/event, independent of later bars.
    key = stage_key("missed_fib10_notice", str(x.get("event_id") or ""), "")
    side = "long" if is_ihs_long(x) else (x.get("side") or "short")
    source_event_id = str(x.get("event_id") or "")
    source_notification_id = (
        x.get("notification_id") or x.get("source_notification_id")
        or ("notification-" + hashlib.sha256(source_event_id.encode()).hexdigest()[:32])
    )
    sig = {
        "kind": "missed_fib10_notice",
        "signal_id": f"missed_fib10_notice|{x.get('signal_id') or x.get('event_id')}",
        "event_id": key,
        "source_event_id": source_event_id,
        "source_notification_id": source_notification_id,
        "exchange": x.get("exchange"),
        "symbol": x.get("symbol"),
        "timeframe": x.get("tf"),
        "tf": x.get("tf"),
        "side": side,
        "text": text,
        "push": True,
        "confirm_close_ms": cms,
        "bar_open_ms": bar_open_ms,
        "night_signal": night,
        "missed_fib10_notice": True,
        "new_entry": False,
        "chase_allowed": False,
        "not_a_break_neck_reissue": True,
    }
    cand = {
        "kind": "missed_fib10_notice",
        "event_id": key,
        "source_event_id": source_event_id,
        "exchange": x.get("exchange"),
        "symbol": x.get("symbol"),
        "tf": x.get("tf"),
        "side": side,
        "text": text,
        "push": True,
        "_push": True,
        "confirm_close_ms": cms,
        "bar_open_ms": bar_open_ms,
        "night_signal": night,
        "delivery_ack_required": True,
        "delivery_status": "candidate_review_not_delivery",
        "send_performed": False,
        "transport": "none",
        "receipt_protocol": "local_operator_v2; review -> send-intent -> actual SendToUser -> ack",
        "notification_id": "notification-" + hashlib.sha256(key.encode()).hexdigest()[:32],
        "signals": [sig],
        "notify_lines": [text],
        "missed_fib10_notice": True,
        "_key": key,
    }
    return [cand]


def _core_fib10_level(x: dict) -> float | None:
    """Canonical 1.0H / TP1 target for stage-tracking fib 1.0 gates.

    Display-only fib_ext["1.0"] (anchored at right shoulder) can diverge from
    core neckline-measured tp1 / target_1h. Prefer tp1 / target_1h on the
    ticket (already mirrored inside _mirror_x for IHS long), falling back to
    row only when unmirrored, and to fib_ext["1.0"] only for legacy tickets
    missing tp1 / target_1h.
    """
    for k in ("tp1", "target_1h"):
        v = x.get(k)
        if v is not None:
            try:
                fv = float(v)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                pass
    if not x.get("_mirrored"):
        row = x.get("row")
        if isinstance(row, dict):
            for k in ("target_1h", "tp1"):
                v = row.get(k)
                if v is not None:
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            return fv
                    except (TypeError, ValueError):
                        pass
    fib = (x.get("fib_ext") or {}).get("1.0")
    if fib is not None:
        try:
            fv = float(fib)
            if math.isfinite(fv):
                return fv
        except (TypeError, ValueError):
            pass
    return None


def _core_fib1272_level(x: dict, f1: float | None = None) -> float | None:
    """Canonical 1.272 band outer edge aligned with _core_fib10_level."""
    if f1 is None:
        f1 = _core_fib10_level(x)
    if f1 is None:
        return None
    ent = x.get("entry")
    if ent is not None:
        try:
            ent_f = float(ent)
            hgt = abs(float(f1) - ent_f)
            if math.isfinite(ent_f) and math.isfinite(hgt) and hgt > 0:
                sgn = 1.0 if float(f1) > ent_f else -1.0
                return ent_f + sgn * 1.272 * hgt
        except (TypeError, ValueError):
            pass
    f1272 = (x.get("fib_ext") or {}).get("1.272")
    if f1272 is not None:
        try:
            fv = float(f1272)
            if math.isfinite(fv):
                return fv
        except (TypeError, ValueError):
            pass
    return None


def path_reached_fib10(x: dict, bars: list, before_ms: int | None = None, *, include_break_bar: bool = False) -> bool:
    fib = _core_fib10_level(x)
    if fib is None or not bars:
        return False
    try:
        bi = [b[0] for b in bars].index(x["tb"])
    except ValueError:
        return False
    start = bi if include_break_bar else bi + 1
    for i in range(start, len(bars)):
        t, o, h, l, cl = _ohlc(bars[i])
        if before_ms is not None and t + x["step"] > before_ms:
            break
        if l <= fib:
            return True
    return False


def between_fib10_1272(x: dict, bars: list) -> bool:
    """True if path reached core fib1.0 (TP1) and last close sits between 1.0 and 1.272."""
    f1 = _core_fib10_level(x)
    f1272 = _core_fib1272_level(x, f1)
    if f1 is None or f1272 is None or not bars:
        return False
    # for short: 1.272 < 1.0; between means f1272 <= close <= f1 after having touched f1
    if not path_reached_fib10(x, bars):
        return False
    cl = bars[-1][4]
    lo, hi = min(f1, f1272), max(f1, f1272)
    return lo <= cl <= hi


SIZE_FETCH_TIMEOUT_S = 12  # T-51: bounded live fetch; on timeout degrade to a note
_SIZE_CACHE: dict = {}
_SIZE_CACHE_TTL_S = 600
STAGE_LABEL = {
    "15": "轻仓（第一档）",
    "30": "正式仓（第二档）",
    "50": "第一加仓（第三档）",
    "35": "观察阶段（暂不加仓）",
    "20": "第二次重仓（第四档）",
}
_STAGE_ADD_NOTE = {
    "stage_first_entry_hint": "第1档轻仓（按周期累计总可亏上限控制）",
    "stage_second_entry_hint": "第2档正式仓（按周期累计总可亏上限控制）",
    "stage_third_entry_hint": "第3档第一加仓（按周期累计总可亏上限控制）",
    "stage_rs_reject_second_entry": "观察阶段，暂不加仓",
    "stage_rebreak_third_entry": "分支B二次破颈加仓至正式仓（按周期累计总可亏上限控制，锁死官方止损）",
    "stage_fourth_entry_hint": "第4档第二次重仓（按周期累计总可亏上限控制，锁死官方止损）",
}


def _ticket_side(x: dict) -> str:
    side = str(x.get("side") or (x.get("row") or {}).get("side") or "").lower()
    if side == "long" or str(x.get("signal_id") or "").startswith("ihs-long"):
        return "long"
    return "short"


def _f(v, digits=2):
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _fp(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    a = abs(x)
    d = 2 if a >= 1000 else 5 if a >= 1 else 6 if a >= 0.01 else 8
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _ticket_tf_score_rr(x: dict, entry_override=None) -> tuple[str, float | None, float | None]:
    tf = str(x.get("tf") or "15m").strip().lower()
    if tf not in ("15m", "1h", "4h"):
        tf = "15m"
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    sc = None
    for k in ("score100", "score_100", "total_score"):
        v = x.get(k) if x.get(k) is not None else row.get(k)
        if v is not None:
            try:
                sc = float(v)
                break
            except (TypeError, ValueError):
                pass
    rr = None
    try:
        e = float(entry_override if entry_override is not None else (x.get("entry") or row.get("official_entry")))
        s = float(x.get("stop") if x.get("stop") is not None else row.get("stop"))
        t = float(x.get("tp1") if x.get("tp1") is not None else row.get("target_1h"))
        side = _ticket_side(x)
        risk = (e - s) if side == "long" else (s - e)
        rew = (t - e) if side == "long" else (e - t)
        if risk > 0:
            rr = rew / risk
    except Exception:
        rr = None
    return tf, sc, rr


def run_three_stage(x: dict) -> tuple[dict | None, str | None]:
    """Live four-tier timeframe sizing. Returns (data, None) or (None, reason). Never raises."""
    entry = x.get("entry")
    stop = x.get("stop")
    if entry is None or stop is None:
        return None, "缺入场或止损"
    ex = "okx" if (x.get("exchange") or "").lower() in ("okx", "okex") else "binance"
    sym = x.get("symbol") or ""
    side = _ticket_side(x)
    tf, sc, rr = _ticket_tf_score_rr(x, entry_override=entry)
    key = (ex, sym, side, str(entry), str(stop), tf, f"{sc:.2f}" if sc is not None else "", f"{rr:.4f}" if rr is not None else "")
    hit = _SIZE_CACHE.get(key)
    if hit and time.time() - hit[0] < _SIZE_CACHE_TTL_S:
        return hit[1], None
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    cmd = [py, str(THREE_STAGE_PY), "--exchange", ex, "--symbol", sym,
           "--side", side, "--entry", str(entry), "--stop", str(stop), "--tf", tf, "--json"]
    if sc is not None:
        cmd += ["--score100", str(sc)]
    if rr is not None:
        cmd += ["--rr", str(rr)]
    try:
        p = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=SIZE_FETCH_TIMEOUT_S,
        )
        out = (p.stdout or "").strip()
        data = json.loads(out) if out.startswith("{") else None
        if not data or not any(r.get("ok") for r in data.get("stages") or []):
            return None, "核算未通过"
        _SIZE_CACHE[key] = (time.time(), data)
        return data, None
    except subprocess.TimeoutExpired:
        return None, f"取数超时{SIZE_FETCH_TIMEOUT_S}秒"
    except Exception as exn:
        return None, type(exn).__name__


_TS_NS: dict | None = None


def _three_stage_ns() -> dict:
    global _TS_NS
    if _TS_NS is None:
        import runpy
        _TS_NS = runpy.run_path(str(THREE_STAGE_PY))
    return _TS_NS


def format_size_block(x: dict, stage_cash: str) -> str:
    """T-57 cumulative target-loss sizing block for entry-stage tracking notices.

    stage 15: first stage single size, locked leverage, margin, liq.
    stage 30/50: (1) single size if prior stages not filled; (2) if prior filled, whether to add
    and how much to top total stop-loss up to the target total loss, combined liq, multiple,
    extra isolated margin hint. Plus the manual formula.
    Legacy T-51 rendering is kept only if the JSON lacks cumulative_plan.
    Any failure degrades to a short note; never raises, never blocks the notice."""
    label = STAGE_LABEL.get(str(stage_cash), f"可亏{stage_cash}")
    try:
        data, why = run_three_stage(x)
        if data is None:
            return f"仓位核算（{label}）：暂未取到（{why}），入场前再核。只通知不下单。"
        if data.get("cumulative_plan"):
            try:
                return _three_stage_ns()["format_cumulative_text"](data, stage_cash=str(stage_cash), include_margin=False)
            except Exception as exn:
                return f"仓位核算（{label}）：暂未取到（{type(exn).__name__}），入场前再核。只通知不下单。"
        return _format_size_block_legacy(x, stage_cash, data)
    except Exception as exn:
        return f"仓位核算（{label}）：暂未取到（{type(exn).__name__}），入场前再核。只通知不下单。"


def _format_size_block_legacy(x: dict, stage_cash: str, data: dict, include_margin: bool = False) -> str:
    label = STAGE_LABEL.get(str(stage_cash), f"可亏{stage_cash}")
    try:
        locked = data.get("locked_leverage")
        rows = data.get("stages") or []
        cur = next((r for r in rows if str(r.get("cash_loss")) == str(stage_cash)), None)
        lines = [f"仓位核算 · {label}"]
        if cur and cur.get("ok"):
            size = cur.get("size_display") or f"{cur.get('size')} {cur.get('size_unit') or ''}".strip()
            margin = cur.get("margin_at_locked", cur.get("initial_margin"))
            liq = cur.get("liq_at_locked", cur.get("estimated_liq_price"))
            mult = cur.get("liq_mult_at_locked")
            lines.append(f"建议数量：{size}")
            lines.append(f"锁定安全杠杆：{locked or '—'}×（三档安全杠杆中的较低者；后面不改杠杆，用数量控该档可亏）")
            if include_margin:
                lines.append(f"所需保证金：约 {_f(margin)} USDT")
            tail = f"预估强平价：{_fp(liq)}"
            if mult is not None:
                tail += f"（强平距离为止损距离 {_f(mult)} 倍）"
            lines.append(tail)
        else:
            err = (cur or {}).get("error") or "核算未通过"
            lines.append(f"本档未算出：{err}")
            lines.append(f"锁定安全杠杆：{locked or '—'}×")
        others = []
        for r in rows:
            if str(r.get("cash_loss")) == str(stage_cash):
                continue
            if r.get("ok"):
                others.append(f"{r.get('stage')}{r.get('cash_loss')}：{r.get('size_display') or r.get('size')}，该档安全 {r.get('leverage')}×")
            else:
                others.append(f"{r.get('stage')}{r.get('cash_loss')}：未算出")
        if others:
            lines.append("三档对照：" + "；".join(others))
        comb = data.get("combined") or []
        order = ["15", "30", "50"]
        upto = order.index(str(stage_cash)) if str(stage_cash) in order else len(order) - 1
        crow = None
        for c in comb:
            idx = next((i for i, r in enumerate(rows) if r.get("stage") == c.get("after_stage")), None)
            if idx is not None and idx <= upto:
                crow = c
        if crow is not None and str(stage_cash) != "15":
            unit = "张" if (data.get("exchange") == "okx") else "币"
            cm_seg = f"保证金约 {_f(crow.get('cum_margin'))} USDT，" if include_margin else ""
            lines.append(
                f"合并仓（{crow.get('label')}，按前序均已在同一入场价成交估算）：累计 {crow.get('cum_size')} {unit}，"
                f"{cm_seg}预估强平价 {_fp(crow.get('estimated_liq_price'))}，"
                f"强平距离为止损距离 {_f(crow.get('liq_mult'))} 倍"
            )
            if crow.get("need_add_margin"):
                if include_margin:
                    lines.append(f"提示：合并仓强平距离不足止损距离 2 倍，建议追加逐仓保证金约 {_f(crow.get('suggested_add_margin'))} USDT（不替你操作）。")
                else:
                    lines.append("提示：合并仓强平距离不足止损距离 2 倍，请注意强平风险（不替你操作）。")
            else:
                lines.append("合并仓强平距离达到止损距离 2 倍，暂不需要追加逐仓保证金。" if include_margin else "合并仓强平距离达到止损距离 2 倍。")
        elif crow is not None and crow.get("need_add_margin"):
            if include_margin:
                lines.append(f"提示：强平距离不足止损距离 2 倍，建议追加逐仓保证金约 {_f(crow.get('suggested_add_margin'))} USDT（不替你操作）。")
            else:
                lines.append("提示：强平距离不足止损距离 2 倍，请注意强平风险（不替你操作）。")
        if include_margin:
            lines.append("估算，实时维持保证金档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
        else:
            lines.append("估算，实时档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
        return "\n".join(lines)
    except Exception as exn:
        return f"仓位核算（{label}）：暂未取到（{type(exn).__name__}），入场前再核。只通知不下单。"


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


def _tier_caps_for_ticket(x: dict | None) -> tuple[str, str, str, str]:
    """Return 4-tier cumulative total-loss caps (轻仓, 正式仓, 第一加仓, 第二次重仓) for ticket x."""
    if not isinstance(x, dict):
        return ("10", "20", "35", "50")
    try:
        tf, sc, rr = _ticket_tf_score_rr(x)
        prof = _three_stage_ns()["resolve_tier_profile"](tf=tf, score100=sc, rr=rr)
        if isinstance(prof, dict) and len(prof.get("targets") or ()) == 4:
            t = prof["targets"]
            return (str(t[0]), str(t[1]), str(t[2]), str(t[3]))
    except Exception:
        pass
    tf_k = str(x.get("tf") or "15m").strip().lower()
    if tf_k == "4h":
        return ("50", "70", "90", "110")
    if tf_k == "1h":
        return ("30", "50", "70", "90")
    return ("10", "20", "35", "50")


_STAGE_SUMMARY_BY_KIND = {
    # T-87（三栋 2026-12-19 16:11）：首次轻仓入场改由本周期收盘站稳确认
    "stage_first_entry_hint": "概要：本周期收盘站稳颈线外侧，确认有效跌破，建议第一次入场，轻仓（累计可亏上限 {t1}U），可切小周期择时入场，入场价参考 1 浪回调的 0.618。",
    "stage_three_close_left": "概要：本周期收盘站稳颈线外侧，确认有效跌破，建议第一次入场，轻仓（累计可亏上限 {t1}U），入场价参考 1 浪回调的 0.618。",
    "stage_first_retest_entry": "概要：首次回踩入场时机。价格回到官方入场至 0.618 区间，小周期止跌确认，轻仓（累计可亏上限 {t1}U）。",
    "stage_second_entry_hint": "概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 {t2}U），在颈线价挂限价。",
    "neckline_retest_failure": "概要：回攻颈线失败，尚未提示第一次入场，暂不加仓，继续观察。",
    "stage_retest_wick_only": "概要：影线回攻颈线失败，尚未提示第一次入场，暂不加仓，继续观察。",
    "stage_retest_fail_nonideal": "概要：回攻颈线失败，提示加仓至正式仓（累计可亏上限 {t2}U），在颈线价挂限价。",
    "stage_third_entry_hint": "概要：已跌破前低，确认往目标走，提示第一加仓（累计可亏上限 {t3}U）。",
    "stage_neck_reclaim_warn": "概要：连续三根收盘回到颈线内侧，回攻颈线成功，警示，暂不加仓，继续观察右肩。",
    "stage_retest_success_exit": "概要：回攻右肩成功，本笔持仓失败，建议止损离场。",
    "stage_rs_stop_exit": "概要：回攻右肩成功，本笔持仓失败，建议止损离场。",
    "stage_rs_reject_second_entry": "概要：回攻颈线成功，但回攻右肩失败，处于观察阶段，暂不加仓。",
    "stage_rebreak_third_entry": "概要：回攻右肩失败后，第二次跌破颈线，提示加仓至正式仓（累计可亏上限 {t2}U），可市价加仓或在颈线挂限价。",
    "stage_fourth_entry_hint": "概要：已跌破前低，提示第二次重仓加仓（累计可亏上限 {t4}U）。",
    "stage_ltf_neck_retest_start": "概要：小周期已开始回攻颈线，正在观察是回攻成功还是失败，暂不加仓。",
    "stage_ltf_neck_reclaim_success": "概要：小周期连续3根收盘站回颈线内侧，回攻颈线成功。持仓预警、不加仓，开始紧盯右肩。",
    "stage_rs_intrabar_pierce_alert": "概要：盘中影线/现价已打穿右肩防线（未收盘即时预警），紧盯官方止损与本根小周期收盘。",
    "stage_ltf_preentry_window": "概要：主周期首根收盘破颈或小周期连续两根放量实体站稳颈外，启动小周期前置回踩窗口，按微让价限价与 40/60 拆单参考，未回踩不追。",
    "stage_ltf_preentry_cancel": "概要：小周期前置回踩窗口撤销，剩余未成交拆单作废，继续只通知不下单。",
    "stage_reverse_incubating": "概要：旧票已触 fib 1.0，反向头肩正在孕育、尚未破颈，仅反向孕育观察，不是入场信号。",
    "stage_reverse_handover": "概要：反向形态已确认破颈，关旧开新，单向主权交接。",
    "stage_old_runner_force_exit": "概要：旧票 20% 底仓强制离场提醒，反向接力已确认。",
    "stage_fib_1.0": "概要：已到斐波那契 1.0，可作为止盈参考。",
    "stage_fib_1.272": "概要：已到斐波那契 1.272，可作为止盈参考。",
    "stage_fib_1.618": "概要：已到斐波那契 1.618，可作为止盈参考。",
}


def _summary_for_stage(kind: str, stage: str, situation: str, x: dict | None = None) -> str:
    if str(stage or "") == "已兑现放弃" or "已兑现放弃" in str(situation or ""):
        return "概要：距 fib 1.0 剩余空间不足 20%，已兑现放弃，降级不主推，仅记账复盘。"
    s = _STAGE_SUMMARY_BY_KIND.get(kind)
    if s:
        if "{" in s:
            t1, t2, t3, t4 = _tier_caps_for_ticket(x)
            return s.format(t1=t1, t2=t2, t3=t3, t4=t4)
        return s
    return f"概要：{stage}，{situation}。"



_EXIT_SEVERITY = {
    "stage_rs_reclaim_exit": 100,
    "stage_retest_success_exit": 80,
    "stage_reclaim_early_exit": 70,
    "stage_time_floor_exit": 50,
    "stage_span_stall_exit": 50,
}

_ENTRY_CONFIRM_KINDS = frozenset({
    "stage_first_entry_hint",
    "stage_three_close_left",
})

_SAME_BAR_RECLAIM_FAMILY = {
    "stage_ltf_neck_retest_start": 40,
    "stage_ltf_rs_retest_start": 41,
    "stage_reclaim_warn_no_add": 50,
    "stage_high_vol_up_warn": 51,
    "stage_neck_reclaim_warn": 52,
    "stage_ltf_rs_strong_vol_warn": 53,
    "stage_ltf_neck_reclaim_success": 54,
    "stage_ltf_rs_reclaim_success": 55,
    "stage_reclaim_early_exit": 70,
}

_STAGE_PHASE_RANK = {
    "stage_first_entry_hint": 10,
    "stage_three_close_left": 11,
    "stage_first_retest_entry": 12,
    "stage_second_entry_hint": 20,
    "stage_retest_fail_nonideal": 21,
    "stage_rebreak_third_entry": 22,
    "stage_third_entry_hint": 23,
    "stage_rs_reject_third_entry": 24,
    "stage_fourth_entry_hint": 25,
    "stage_fib_1.0": 30,
    "stage_fib_1.272": 31,
    "stage_fib_1.618": 32,
    "stage_ltf_neck_retest_start": 40,
    "stage_reclaim_warn_no_add": 41,
    "stage_ltf_neck_reclaim_success": 42,
    "stage_neck_reclaim_warn": 43,
    "stage_ltf_rs_strong_vol_warn": 44,
    "stage_rs_reject_second_entry": 45,
    "stage_retest_success_watch": 46,
    "stage_retest_wick_only": 47,
    "neckline_retest_failure": 48,
    "stage_high_vol_up_warn": 49,
    "stage_intrabar_rs_pierce_warn": 55,
    "stage_time_floor_exit": 60,
    "stage_span_stall_exit": 61,
    "stage_reclaim_early_exit": 62,
    "stage_retest_success_exit": 63,
    "stage_rs_reclaim_exit": 64,
}


def _is_ticket_closed(ticket_state: dict | None) -> bool:
    if not isinstance(ticket_state, dict):
        return False
    return bool(ticket_state.get("closed")) or _is_terminal_reason(ticket_state.get("terminal_reason"))


def _mark_ticket_closed(
    ticket_state: dict,
    reason: str,
    *,
    closed_at_ms: int | None = None,
) -> None:
    ticket_state["closed"] = True
    ticket_state["closed_reason"] = str(reason)
    ticket_state["terminal_reason"] = str(reason)
    ticket_state["no_more_entry"] = True
    if closed_at_ms is not None:
        prev = ticket_state.get("closed_at_ms")
        ticket_state["closed_at_ms"] = int(closed_at_ms) if prev is None else min(int(prev), int(closed_at_ms))


def compute_rs_ltf_vol_baseline(
    x: dict,
    htf_bars: list | None,
    ltf_bars: list | None,
    ltf_step: int,
) -> float | None:
    """Compute average LTF bar volume across the right-shoulder formation leg (t2 -> rs_t)."""
    t2 = x.get("t2")
    rs_t = x.get("rs_t")
    if t2 is None or rs_t is None or not ltf_step:
        return None
    htf_step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    lo_t = min(int(t2), int(rs_t))
    hi_t = max(int(t2), int(rs_t)) + htf_step
    vols: list[float] = []
    for b in ltf_bars or []:
        if len(b) >= 9 and (str(b[8]) == "0" or b[8] is False):
            continue
        bt = int(b[0])
        if lo_t <= bt < hi_t:
            v = _vol(b)
            if v is not None and v > 0:
                vols.append(float(v))
    if vols:
        return sum(vols) / len(vols)
    htf_vols: list[float] = []
    for b in htf_bars or []:
        bt = int(b[0])
        if lo_t <= bt <= max(int(t2), int(rs_t)):
            v = _vol(b)
            if v is not None and v > 0:
                htf_vols.append(float(v))
    if htf_vols:
        ratio = max(1.0, float(htf_step) / float(ltf_step))
        return (sum(htf_vols) / len(htf_vols)) / ratio
    return None


def analyze_ltf_retest_vol_and_body(
    o: float,
    h: float,
    l: float,
    cl: float,
    vol: float | None,
    rs_avg_vol: float | None,
) -> dict:
    """Evaluate LTF counter-attack volume ratio vs right-shoulder avg and candle body (short coords)."""
    vol_ratio_rs = (
        float(vol) / float(rs_avg_vol)
        if (vol is not None and rs_avg_vol is not None and float(rs_avg_vol) > 0)
        else None
    )
    rng = max(float(h) - float(l), 0.0)
    body = float(cl) - float(o)  # positive = counter-attack direction in short coords
    upper_wick = max(0.0, float(h) - max(float(o), float(cl)))
    body_ratio = (body / rng) if rng > 0 else 0.0
    body_holds = bool(body > 0 and body_ratio >= 0.4 and upper_wick <= body)
    strong_vol_attack = bool(vol_ratio_rs is not None and vol_ratio_rs >= 1.5 and body_holds)
    shrinking_rejected = bool(vol_ratio_rs is not None and vol_ratio_rs < 1.0 and not body_holds)
    return {
        "vol": float(vol) if vol is not None else None,
        "rs_avg_vol": float(rs_avg_vol) if rs_avg_vol is not None else None,
        "vol_ratio_rs": round(vol_ratio_rs, 4) if vol_ratio_rs is not None else None,
        "body_ratio": round(body_ratio, 4),
        "body_holds": body_holds,
        "strong_vol_attack": strong_vol_attack,
        "shrinking_rejected": shrinking_rejected,
    }


def _cand_confirm_ms(cand: dict) -> int:
    for sg in cand.get("signals") or []:
        if isinstance(sg, dict) and sg.get("confirm_close_ms") is not None:
            try:
                return int(sg["confirm_close_ms"])
            except (TypeError, ValueError):
                pass
    if cand.get("confirm_close_ms") is not None:
        try:
            return int(cand["confirm_close_ms"])
        except (TypeError, ValueError):
            pass
    return 0


def _cand_bar_open_ms(cand: dict, *, fallback_step_ms: int | None = None) -> int:
    if cand.get("bar_open_ms") is not None:
        try:
            return int(cand["bar_open_ms"])
        except (TypeError, ValueError):
            pass
    for sg in cand.get("signals") or []:
        if isinstance(sg, dict) and sg.get("bar_open_ms") is not None:
            try:
                return int(sg["bar_open_ms"])
            except (TypeError, ValueError):
                pass
    cms = _cand_confirm_ms(cand)
    step = fallback_step_ms
    if step is None:
        for sg in cand.get("signals") or []:
            if isinstance(sg, dict) and sg.get("timeframe"):
                step = STEP.get(str(sg["timeframe"]).lower())
                if step:
                    break
    step = int(step or 900_000)
    return max(0, cms - step) if cms > 0 else 0


def stage_dedup_key(cand: dict, *, fallback_step_ms: int | None = None) -> str | None:
    """Stable sender-side idempotency key: (physical_pattern_key, kind, bar_open_ms)."""
    if not isinstance(cand, dict):
        return None
    sigs = cand.get("signals") or []
    sig = sigs[0] if sigs and isinstance(sigs[0], dict) else {}
    kind = str(cand.get("kind") or sig.get("kind") or "").strip()
    phys = physical_ticket_key(sig) or physical_ticket_key(cand)
    ticket_id = str(sig.get("source_event_id") or cand.get("source_event_id") or "").strip()
    ident = phys or ticket_id
    if not ident or not kind:
        return None
    bar_open_ms = _cand_bar_open_ms(cand, fallback_step_ms=fallback_step_ms)
    return f"{ident}|{kind}|{bar_open_ms}"


def order_and_dedup_stage_candidates(
    cands: list[dict],
    *,
    ticket_id: str | None = None,
    step_ms: int | None = None,
) -> list[dict]:
    """T-93: Same-round serial ordering, (ticket_id, kind, bar_open_ms) dedup, and same-bar exit mutex."""
    if not cands:
        return []
    deduped: list[dict] = []
    seen_dkeys: set[str] = set()
    for c in cands:
        if not isinstance(c, dict):
            continue
        dk = stage_dedup_key(c, fallback_step_ms=step_ms)
        if dk:
            if dk in seen_dkeys:
                continue
            seen_dkeys.add(dk)
        deduped.append(c)

    exits_by_bar: dict[int, dict] = {}
    non_exits: list[dict] = []
    for c in deduped:
        kind = str(c.get("kind") or "")
        sev = _EXIT_SEVERITY.get(kind)
        if sev is not None:
            cms = _cand_confirm_ms(c)
            b_key = cms if cms > 0 else _cand_bar_open_ms(c, fallback_step_ms=step_ms)
            prev = exits_by_bar.get(b_key)
            if prev is None or sev > _EXIT_SEVERITY.get(str(prev.get("kind") or ""), 0):
                exits_by_bar[b_key] = c
        else:
            non_exits.append(c)

    exits = sorted(
        exits_by_bar.values(),
        key=lambda c: (_cand_confirm_ms(c), -_EXIT_SEVERITY.get(str(c.get("kind") or ""), 0)),
    )
    earliest_terminal_exit = None
    for ex in exits:
        ek = str(ex.get("kind") or "")
        if ek in ("stage_rs_reclaim_exit", "stage_retest_success_exit"):
            earliest_terminal_exit = ex
            break
        if ek == "stage_reclaim_early_exit":
            layer = ex.get("t90_reclaim_layer") if isinstance(ex.get("t90_reclaim_layer"), dict) else {}
            # T-98（三栋 2026-12-20 17:00 t662s3242）：主周期破站回线只提醒持仓减仓/离场，不置整票终态；
            # 仅真正破右肩（htf_close_beyond_rs / ltf_vol_body_beyond_rs）才属终态关闭。
            if layer.get("rule") in ("htf_close_beyond_rs", "ltf_vol_body_beyond_rs"):
                earliest_terminal_exit = ex
                break

    if earliest_terminal_exit is not None:
        exit_cms = _cand_confirm_ms(earliest_terminal_exit)
        if exit_cms > 0:
            non_exits = [
                c for c in non_exits
                if str(c.get("kind") or "") in _ENTRY_CONFIRM_KINDS or _cand_confirm_ms(c) < exit_cms
            ]
            exits = [ex for ex in exits if ex is earliest_terminal_exit or _cand_confirm_ms(ex) < exit_cms]

    combined = _merge_same_bar_reclaim_family(non_exits + exits, step_ms=step_ms)

    def _sort_key(c: dict):
        kind = str(c.get("kind") or "")
        cms = _cand_confirm_ms(c)
        rank = _STAGE_PHASE_RANK.get(kind, 50)
        if kind == T86_INTRABAR_RS_KIND:
            grp = -1
        elif kind in _ENTRY_CONFIRM_KINDS:
            grp = 0
        elif kind in _EXIT_SEVERITY:
            grp = 2
        else:
            grp = 1
        return (grp, cms, rank)

    combined.sort(key=_sort_key)
    return combined


def _cand_bar_key(cand: dict, step_ms: int | None = None) -> int:
    bar = _cand_bar_open_ms(cand, fallback_step_ms=step_ms)
    if bar:
        return int(bar)
    return int(_cand_confirm_ms(cand) or 0)


def _merge_same_bar_reclaim_family(cands: list[dict], *, step_ms: int | None = None) -> list[dict]:
    """Same ticket + same bar: keep one highest-priority reclaim/warn/early-exit card."""
    if not cands:
        return []
    families: dict[int, list[dict]] = {}
    passthrough: list[dict] = []
    for c in cands:
        kind = str(c.get("kind") or "")
        # Record-only notices stay visible to evaluators; only outbound pushes merge.
        do_push = bool(c.get("_push", c.get("push", True)))
        if kind in _SAME_BAR_RECLAIM_FAMILY and do_push:
            families.setdefault(_cand_bar_key(c, step_ms), []).append(c)
        else:
            passthrough.append(c)
    merged: list[dict] = []
    for _bar, items in families.items():
        if len(items) == 1:
            merged.append(items[0])
            continue
        items_sorted = sorted(
            items,
            key=lambda c: _SAME_BAR_RECLAIM_FAMILY.get(str(c.get("kind") or ""), 0),
            reverse=True,
        )
        primary = dict(items_sorted[0])
        extras = []
        for other in items_sorted[1:]:
            sig0 = ((other.get("signals") or [{}])[0] if other.get("signals") else {}) or {}
            bit = str(
                other.get("situation")
                or sig0.get("situation")
                or other.get("stage")
                or ""
            ).strip()
            if not bit:
                for ln in str(other.get("text") or "").splitlines():
                    if ln.startswith("当前："):
                        bit = ln.split("：", 1)[-1].strip()
                        break
            if not bit:
                bit = str(other.get("kind") or "").strip()
            if bit:
                extras.append(bit)
        if extras:
            note = "同根合并：" + "；".join(extras)
            text = str(primary.get("text") or "").rstrip()
            if note not in text:
                primary["text"] = (text + "\n" + note).strip()
            sigs = primary.get("signals") if isinstance(primary.get("signals"), list) else []
            if sigs and isinstance(sigs[0], dict):
                sigs[0]["text"] = primary["text"]
                if isinstance(sigs[0].get("notify_body"), str):
                    sigs[0]["notify_body"] = primary["text"]
        primary["same_bar_merged_kinds"] = [str(c.get("kind") or "") for c in items_sorted]
        merged.append(primary)
    return passthrough + merged



EQUITY_PCT_REFERENCE = "仓位参考（双所账户总净值）：逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%"

def build_stage_candidate(
    *, kind: str, x: dict, stage: str, entry_hint: str, situation: str,
    body: str, confirm_close_ms: int, extra_key: str = "",
    push: bool = True, stage_cash: str | None = None,
    bar_open_ms: int | None = None,
) -> dict:
    night = _night(confirm_close_ms)
    key = stage_key(kind, x["event_id"], extra_key)
    prefix = "【夜间信号】" if night else ""
    text_body = prefix + body
    if stage_cash:
        if x.get("_skip_initial_sizing"):
            text_body = text_body.rstrip() + "\n仓位核算（待按真实价格核算）"
        else:
            text_body = text_body.rstrip() + "\n" + format_size_block(x, stage_cash)
    summary = _summary_for_stage(kind, stage, situation, x=x)
    text = prepend_status(text_body, stage=stage, entry_hint=entry_hint, situation=situation, summary=summary)
    text = append_countertrend_warning(text, x)
    try:  # PR-1: ext 1.0 / 0.8H 与形态 TP1 / TP2 分列标注（纯展示）
        import chart_payload_spec as _CPS_PR1
        _pr1_row = dict(x.get("row") or {}) if isinstance(x.get("row"), dict) else {}
        for _k, _v in x.items():
            if _k != "row":
                _pr1_row[_k] = _v
        text = _CPS_PR1.append_ext_split_text(text, _pr1_row)
    except Exception:  # noqa: BLE001
        pass
    if EQUITY_PCT_REFERENCE not in text:
        text = text.rstrip() + "\n" + EQUITY_PCT_REFERENCE
    try:
        import notify_router as _NR_STF
        _canonical_sid = _NR_STF.canonical_signal_id(x, x.get("row") if isinstance(x.get("row"), dict) else None) or str(x.get("signal_id") or "")
    except Exception:
        _canonical_sid = str(x.get("signal_id") or "")
    sig = dict(
        kind=kind, status=stage, signal_id=f"{kind}|{x['signal_id']}|{extra_key}",
        source_signal_id=str(x.get("signal_id") or ""),
        canonical_signal_id=_canonical_sid,
        source_event_id=x["event_id"],
        source_notification_id=(x.get("notification_id") or x.get("source_notification_id")
                                or ("notification-" + hashlib.sha256(str(x["event_id"]).encode()).hexdigest()[:32])),
        event_id=key, exchange=x["exchange"], symbol=x["symbol"], timeframe=x["tf"],
        night_signal=night, text=text, push=False, new_entry=False, chase_allowed=False,
        not_a_break_neck_reissue=True, unverified=True,
        confirm_close_ms=confirm_close_ms,
        bar_open_ms=(
            int(bar_open_ms)
            if bar_open_ms is not None
            else max(0, int(confirm_close_ms) - int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000)))
        ),
        side=_ticket_side(x),
        official_entry=x.get("entry"),
        entry=x.get("entry"),
        stop=x.get("stop"),
        official_stop=x.get("stop"),
        target_1h=x.get("tp1"),
        tp1=x.get("tp1"),
        target_15h=x.get("tp2"),
        tp2=x.get("tp2"),
        neck=x.get("neck") if x.get("neck") is not None else x.get("entry"),
        tf=x.get("tf"),
    )
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    for _k in (
        "score100", "score100_total", "score100_pattern", "score100_volume",
        "score100_rsi", "score100_macd", "score100_summary_line",
        "wave1_fib618_entry", "wave1_fib50_entry", "wave1_fib382_entry", "wave1_fib618_meta",
        "rs_high", "rs_low", "pattern", "market_regime_state", "plan_b_regime",
        "btc_line", "htf_strict_yellow_text",
        "neck_standard_angle_deg", "wave_case", "rr", "official_entry",
        "head_high", "head_low", "five_wave_note", "wave_status_line",
        "volume_ratio_brief", "reclaim_line",
        "pattern_quality_tier", "pattern_quality_label", "t97_weak_structure", "weak_structure",
        "htf_strict_blocked", "htf_strict_gate", "market_regime_blocked", "red_card",
        "rr_tp1", "atr14", "extreme_b_atr_mult", "valid_extreme_b", "two_bar_vol_break",
        "ltf_preentry_trigger", "ltf_preentry_window_open", "ltf_preentry_snapshot",
        "reclaimed_inside", "ltf_two_bar", "extreme_b_price",
    ):
        if sig.get(_k) is None:
            sig[_k] = x.get(_k) if x.get(_k) is not None else row.get(_k)
    return dict(
        kind=kind, signal_id=_canonical_sid, canonical_signal_id=_canonical_sid,
        signals=[sig], text=text,
        bar_open_ms=sig["bar_open_ms"],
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


def _t95_finalize_xex_merge(entry: dict, *, success: bool) -> None:
    """Write merged-peer dedup keys only after the primary notice was actually sent."""
    if not isinstance(entry, dict):
        return
    peer_keys = list(entry.get("xex_merged_peer_keys") or [])
    if not peer_keys:
        return
    if success:
        try:
            import notify_idempotency as NI
            NI.mark_sent(peer_keys, extra={"merged": True})
        except Exception:
            pass
        entry["xex_merged_peer_keys_written"] = True
        return
    # Send failed: do not leave a placeholder; allow the merged notice to be retried.
    entry["wake_attempted"] = False
    entry["xex_merge_retry_pending"] = True


def _attach_original_entry_window(cand: dict, entry: dict, state: dict,
                                  tracked: dict | None = None, log=None) -> dict:
    try:
        import expired_signal_room_filter as _ESF
        return _ESF.attach(cand, entry, state, tracked=tracked, horizon_bars=NRT.HORIZON_BARS)
    except Exception as ex:
        msg = f"[notify-filter] context skip err={type(ex).__name__}"
        try:
            if log:
                log(msg)
            else:
                print(msg, flush=True)
        except Exception:
            pass
        return cand


def wake_candidate(key: str, entry: dict, post_fn, log=None) -> dict:
    if entry.get("wake_attempted"):
        return {"key": key, "skipped": "already_attempted"}
    path = Path(entry.get("path") or "")
    if not path.exists():
        entry.update(wake_attempted=True, wake_status="candidate_file_missing")
        return {"key": key, "status": "candidate_file_missing"}
    cand = json.loads(path.read_text(encoding="utf-8"))
    payload = json.loads(json.dumps(cand, ensure_ascii=False, default=str))
    payload.pop("_key", None)
    _had_push = "_push" in payload
    _inner_push = payload.pop("_push", None)
    # T-72: older candidate files were written with push=False even when _push was true.
    # The emitted meta records the real decision; fall back to a leftover _push.
    if "push" in entry:
        _stamp_push(payload, bool(entry.get("push")))
    elif _had_push:
        _stamp_push(payload, bool(_inner_push))
    if entry.get("notification_id"):
        payload["notification_id"] = entry["notification_id"]
    payload.update(
        wake_reason="stage_tracking_candidate_registered",
        delivery_status="candidate_review_not_delivery",
        delivery_ack_required=True,
        http_accepted_is_not_delivery=True,
        review_required=True,
    )
    stamp_payload_valid_break_flags(payload, entry)
    if emitted_ticket_culled(entry):
        entry["wake_attempted"] = True
        entry["wake_attempt_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
        entry["wake_status"] = "culled_pattern_skip"
        if log:
            log(f"stage-track wake key={key} skipped; culled or hard-ruler ticket sends no webhook/backfill")
        return {"key": key, "status": "culled_pattern_skip", "skipped": "culled_pattern"}
    try:
        status, style, _ = post_fn(payload)
    except Exception as ex:
        status, style = 0, f"exception:{type(ex).__name__}"
    if style == "idempotent_skip":
        # Already sent by this or the other workflow. Consume the wake so it is not retried.
        entry["wake_attempted"] = True
        entry["wake_attempt_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
        entry["wake_http_status"] = status
        entry["wake_style"] = style
        entry["wake_status"] = "idempotent_skip"
        _t95_finalize_xex_merge(entry, success=True)
        if log:
            log(f"stage-track wake key={key} skipped; idempotency ledger already has this event")
        return {"key": key, "status": "idempotent_skip", "http": status, "style": style}
    if style in ("disabled", "no-key", "no-url", "no-telegram"):
        # Push is disabled in this process (standby hs-scan, HS_PUSH_DISABLED=1) or webhook
        # config is missing: nothing was sent. Do NOT consume the single wake attempt, so the
        # live chain can still wake this required stage notice.
        entry["wake_skipped_disabled_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
        entry["wake_skipped_disabled_style"] = style
        if log:
            log(f"stage-track wake key={key} not sent (style={style}); wake attempt not consumed")
        return {"key": key, "status": "not_sent_push_disabled", "http": status, "style": style}
    entry["wake_attempted"] = True
    entry["wake_attempt_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
    entry["wake_http_status"] = status
    entry["wake_style"] = style
    entry["wake_status"] = "accepted_not_delivered" if 200 <= int(status or 0) < 300 else "wake_failed"
    _t95_finalize_xex_merge(entry, success=entry["wake_status"] == "accepted_not_delivered")
    if log:
        log(f"stage-track wake key={key} notification_id={payload.get('notification_id')} "
            f"HTTP {status} -> {entry['wake_status']} (accepted is NOT delivered) night={bool(payload.get('night_signal'))}")
    return {"key": key, "status": entry["wake_status"], "http": status,
            "notification_id": payload.get("notification_id")}


def _stamp_push(cand: dict, do_push: bool) -> dict:
    """Mirror the internal _push decision onto top-level push and signals[].push."""
    cand["push"] = bool(do_push)
    for s in cand.get("signals") or []:
        if isinstance(s, dict):
            s["push"] = bool(do_push)
    return cand


def _label_promoted_backfill(cand: dict) -> None:
    """Mark a record-only -> push promotion as 【补发】 (it was delayed by definition)."""
    text = str(cand.get("text") or "")
    if "【补发】" not in text:
        lines = text.splitlines()
        if lines and lines[0].startswith("概要："):
            lines[0] = "概要：【补发】" + lines[0][len("概要："):]
        else:
            lines.insert(0, "概要：【补发】此前只记录未推送的阶段通知。")
        if not any("【补发说明】" in ln for ln in lines):
            lines.insert(1, "【补发说明】本条此前只记录、未推送，现按现行规则补发一次，非刚刚发生。只通知不下单。")
        text = "\n".join(lines)
    cand["text"] = text
    cand["is_backfill"] = True
    sigs = cand.get("signals") or []
    if sigs and isinstance(sigs[0], dict):
        sigs[0]["text"] = text
        sigs[0]["is_backfill"] = True


# MORPHO 15m long second notice (stage_three_close_left, 18:47 record-only) was manually
# backfilled in the main chat at about 23:03 on 2026-12-18. Never promote it automatically.
MANUALLY_BACKFILLED_STAGE_KEYS = frozenset({
    "stage|stage_three_close_left|92cc514e92c2fdde97fff903",
})


def _record_only_left_keys_for_ticket(state: dict, event_id: str) -> list[str]:
    """Record-only stage_three_close_left keys that belong to THIS ticket (hash includes event_id)."""
    out = []
    for k, v in (state.get("emitted") or {}).items():
        if not (
            isinstance(v, dict)
            and v.get("kind") == "stage_three_close_left"
            and not v.get("push")
            and not v.get("notification_id")
            and not v.get("promoted_from_record_only")
        ):
            continue
        if k in MANUALLY_BACKFILLED_STAGE_KEYS:
            continue
        if v.get("already_realized_skip") or v.get("downgrade_reason") == "already_realized_skip":
            continue
        owner = v.get("source_event_id")
        if owner is not None:
            if str(owner) == str(event_id):
                out.append(k)
            continue
        # Legacy entries carry no event id: key = sha256(kind|event_id|extra)[:24],
        # extra is a bar label "MM-DD HH:MM". Try labels within +/- 3 days of record time.
        try:
            at = dt.datetime.fromisoformat(str(v.get("at")))
        except ValueError:
            continue
        base = at.replace(second=0, microsecond=0)
        for m in range(-3 * 24 * 60, 3 * 24 * 60 + 1):
            label = (base + dt.timedelta(minutes=m)).strftime("%m-%d %H:%M")
            if stage_key("stage_three_close_left", str(event_id), label) == k:
                out.append(k)
                break
    return out


def _reopen_record_only_left(state: dict, ticket_state: dict, event_id: str) -> None:
    """Let this ticket's three-close-left event that was only recorded (push=False) be regenerated once."""
    if not ticket_state.get("left_recorded") or ticket_state.get("left_record_only_reopened"):
        return
    if _record_only_left_keys_for_ticket(state, event_id):
        ticket_state["left_recorded"] = False
        ticket_state["left_record_only_reopened"] = True


def _fallback_emit_key(cand: dict) -> str:
    """Deterministic stage key when a candidate is missing `_key`.

    A missing `_key` must never crash the followup loop. Rebuild from kind /
    event_id / bar_open_ms / signal_id so emit stays idempotent.
    """
    if not isinstance(cand, dict):
        return stage_key("unknown", "", "")
    sigs = cand.get("signals") or []
    sig = sigs[0] if sigs and isinstance(sigs[0], dict) else {}
    kind = str(cand.get("kind") or sig.get("kind") or cand.get("stage") or "unknown")
    event_id = str(
        sig.get("source_event_id")
        or cand.get("source_event_id")
        or cand.get("event_id")
        or sig.get("event_id")
        or sig.get("signal_id")
        or cand.get("signal_id")
        or ""
    )
    extra = ""
    bar = cand.get("bar_open_ms")
    if bar is None:
        bar = sig.get("bar_open_ms")
    if bar is not None and str(bar) != "":
        extra = str(bar)
    elif cand.get("stage") or sig.get("status"):
        extra = str(cand.get("stage") or sig.get("status") or "")
    return stage_key(kind, event_id, extra)


def _emit(store, state, report, wake_queue, cand: dict, meta_extra: dict | None = None):
    key = cand.pop("_key", None) or _fallback_emit_key(cand)
    do_push = bool(cand.pop("_push", True))
    promote_record_only = False
    sent_dedup = state.setdefault("sent_dedup_keys", {})
    if not isinstance(sent_dedup, dict):
        sent_dedup = {}
        state["sent_dedup_keys"] = sent_dedup
    dkey = stage_dedup_key(cand)
    if key in state["emitted"]:
        prev = state["emitted"].get(key) or {}
        # A key first written as record-only (push=False, never enqueued) must not permanently
        # block the same required stage event after the rules changed it to push=True.
        # Promote it once, within validity (expired / stale volume warnings arrive here with
        # do_push=False from apply_stale_backfill_guard and stay blocked). Short & long alike.
        if (
            do_push
            and not prev.get("push")
            and not prev.get("notification_id")
            and not prev.get("promoted_from_record_only")
            and str(cand.get("kind") or prev.get("kind") or "") not in STALE_RECORD_ONLY_KINDS
            and key not in MANUALLY_BACKFILLED_STAGE_KEYS
            and not prev.get("already_realized_skip")
            and prev.get("downgrade_reason") != "already_realized_skip"
            and not cand.get("already_realized_skip")
        ):
            promote_record_only = True
        else:
            return None
    elif do_push and dkey and dkey in sent_dedup:
        return None
    # T-72: the written/woken candidate must carry the real push decision. It used to keep the
    # hard-coded push=False from build_stage_candidate, so the notify routine silently dropped
    # delivered-ticket stage notices (e.g. KAITO stage_neck_reclaim_warn 12-18 13:32).
    _stamp_push(cand, do_push)
    if promote_record_only and not cand.get("is_backfill"):
        _label_promoted_backfill(cand)
    out_path = OUT_DIR / (key.replace("|", "_") + ".json")
    _atomic_write(out_path, cand)
    meta = {
        "key": key, "kind": cand.get("kind"), "path": str(out_path),
        "night": cand.get("night_signal"), "push": do_push,
        **(meta_extra or {}),
    }
    if cand.get("already_realized_skip"):
        meta["already_realized_skip"] = True
        meta["downgrade_reason"] = cand.get("downgrade_reason") or "already_realized_skip"
        meta["downgrade_reason_cn"] = cand.get("downgrade_reason_cn") or "已兑现放弃"
    state["emitted"][key] = {
        "at": report["run_at"], "path": str(out_path), "kind": cand.get("kind"),
        "push": do_push,
    }
    if cand.get("already_realized_skip"):
        state["emitted"][key]["already_realized_skip"] = True
        state["emitted"][key]["downgrade_reason"] = cand.get("downgrade_reason") or "already_realized_skip"
        state["emitted"][key]["downgrade_reason_cn"] = cand.get("downgrade_reason_cn") or "已兑现放弃"
    if do_push and dkey:
        sent_dedup[dkey] = {
            "at": report["run_at"], "key": key, "kind": cand.get("kind"), "push": True,
        }
    _owner = next((sg.get("source_event_id") for sg in (cand.get("signals") or [])
                   if isinstance(sg, dict) and sg.get("source_event_id")), None)
    if _owner:
        state["emitted"][key]["source_event_id"] = _owner
    if promote_record_only:
        meta["promoted_from_record_only"] = True
        state["emitted"][key]["promoted_from_record_only"] = True
        state["emitted"][key]["record_only_at"] = prev.get("at")
        meta["is_backfill"] = True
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
            if promote_record_only:
                # enqueue failed: keep it eligible for the one promotion on a later run
                state["emitted"][key]["push"] = False
                state["emitted"][key].pop("promoted_from_record_only", None)
    elif not do_push:
        report["recorded_only"].append(meta)
    return meta




def _first_entry_quant_gate(x: dict, bars: list, three: dict) -> dict:
    """T-62 first-entry quant. Returns dict with ok/reason_text compatible with _apply_ltf_to_candidate."""
    import os
    if x.get("_first_quant_result") is not None:
        return dict(x["_first_quant_result"])
    if os.environ.get("HS_LTF_GATE", "1") == "0" or (
        os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("HS_LTF_GATE_IN_PYTEST", "0") != "1"
        and x.get("_ltf_force") is not True
        and x.get("_first_quant_force") is not True
    ):
        return {
            "ok": True,
            "total": 80,
            "threshold": 55,
            "reason_text": "入场量化依据（测试旁路：单测未注入首次量化，默认通过）。",
            "gate_note": "pytest bypass",
        }
    try:
        q_bars = three.get("_ltf_bars") if (three.get("is_ltf") and three.get("_ltf_bars")) else bars
        q_ci = int(three["complete_i"])
        if q_bars and not (0 <= q_ci < len(q_bars)):
            target_close = int(three.get("complete_close_ms") or 0)
            q_ci = len(q_bars) - 1
            if target_close > 0:
                for _idx, _b in enumerate(q_bars):
                    if int(_b[0]) <= target_close:
                        q_ci = _idx
        return LTF.confirm_first_entry(
            htf_bars=q_bars,
            complete_i=q_ci,
            neck=float(three["neck"]),
            entry=float(three.get("entry") or x.get("entry") or three["neck"]),
            stop=float(x["stop"]) if x.get("stop") is not None else None,
            tp1=float(x["tp1"]) if x.get("tp1") is not None else None,
            exchange=x.get("exchange") or "",
            symbol=x.get("symbol") or "",
            tf=x.get("tf") or "",
            confirm_close_ms=int(three["complete_close_ms"]),
            mirror_pivot=x.get("_ltf_mirror_pivot"),
            prefetched=x.get("_ltf_prefetched"),
        )
    except Exception as ex:
        return {
            "ok": True,
            "degraded": True,
            "reference_only": True,
            "reason_text": f"第一次入场量化异常（仅参考，不拦截）：{type(ex).__name__}:{ex}"[:160],
            "total": 0,
            "threshold": 55,
        }


def _ltf_gate_retest(
    x: dict,
    *,
    node: str,
    confirm_close_ms: int,
    ep: dict | None = None,
    is_second_break: bool = False,
) -> dict:
    """T-60 low-TF multi-factor gate. Never raises; fail-closed on degrade."""
    import os
    # Offline unit tests of HTF stage logic: bypass unless test injects _ltf_force / disables.
    if x.get("_ltf_result") is not None:
        return dict(x["_ltf_result"])
    if os.environ.get("HS_LTF_GATE", "1") == "0" or (
        os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("HS_LTF_GATE_IN_PYTEST", "0") != "1"
        and x.get("_ltf_force") is not True
    ):
        use_node = LTF.NODE_SECOND_BREAK if is_second_break else node
        return {
            "ok": True,
            "node": use_node,
            "degraded": False,
            "reason_text": "低周期共振理由（测试旁路：单测未注入LTF，默认通过）。",
            "gate_note": "pytest bypass",
            "merged": {"candle_ok": True, "volume_ok": True, "indicator_ok": True},
        }
    try:
        rs = x.get("rs")
        ep_high = (ep or {}).get("high")
        stop = x.get("stop")
        rs_note = LTF.rs_micro_touch_note(
            ep_high if ep_high is not None else None,
            float(rs) if rs is not None else None,
            float(stop) if stop is not None else None,
            mirror_pivot=x.get("_ltf_mirror_pivot"),
        )
        use_node = LTF.NODE_SECOND_BREAK if is_second_break else node
        tier = "third" if (is_second_break or use_node == LTF.NODE_SECOND_BREAK) else "second"
        # T-61 step5 RS-reject third entry also uses third tier via x._entry_tier
        if x.get("_entry_tier") in ("second", "third"):
            tier = x["_entry_tier"]
        neck_v = x.get("neck")
        try:
            neck_f = float(neck_v) if neck_v is not None else None
        except Exception:
            neck_f = None
        return LTF.confirm_retest_fail(
            exchange=x.get("exchange") or "",
            symbol=x.get("symbol") or "",
            tf=x.get("tf") or "",
            node=use_node,
            confirm_close_ms=int(confirm_close_ms),
            mirror_pivot=x.get("_ltf_mirror_pivot"),
            rs_note=rs_note,
            entry_tier=tier,
            neck=neck_f,
        )
    except Exception as ex:
        return {
            "ok": False,
            "degraded": True,
            "degrade_reason": f"{type(ex).__name__}:{ex}"[:120],
            "reason_text": f"低周期未共振（拦截不推送）：确认异常 {type(ex).__name__}。",
            "node": node,
        }


def _apply_ltf_to_candidate(cand: dict, ltf: dict) -> dict:
    """Append LTF reason as reference only.

    三栋 2026-12-18：阶段通知不得漏发，技术/低周期佐证仅作参考，不得把 _push 置 False。
    """
    note = (ltf or {}).get("reason_text") or ""
    note = note.replace("（拦截不推送）", "（仅作参考，不扣发）")
    if not (ltf or {}).get("ok", True) and note and "仅作参考，不扣发" not in note:
        note = note.rstrip() + "（仅作参考，不扣发）"
    nl = chr(10)
    if note:
        if cand.get("text"):
            cand["text"] = cand["text"].rstrip() + nl + note
        for s in cand.get("signals") or []:
            if s.get("text"):
                s["text"] = s["text"].rstrip() + nl + note
    cand["ltf_reference_ok"] = bool((ltf or {}).get("ok", True))
    return cand


def _ensure_fib_ext(x: dict) -> dict:
    """T-66 Item 5: 缺 fib_ext 时优先用 ihs_fib_ext(row)，否则按 entry/neck 与 tp1 现算，绝不因缺字段跳过迟到拦截。"""
    fib = x.get("fib_ext")
    if isinstance(fib, dict) and fib.get("1.0") is not None and fib.get("1.272") is not None:
        return x
    if is_ihs_long(x):
        f_ihs = ihs_fib_ext(x.get("row") or x)
        if isinstance(f_ihs, dict) and f_ihs.get("1.0") is not None:
            x = dict(x)
            x["fib_ext"] = f_ihs
            return x
    tp1 = x.get("tp1")
    ent = x.get("entry")
    if ent is None and x.get("tb") is not None:
        try:
            ent = neck_at(x, int(x["tb"]))
        except Exception:
            ent = None
    if tp1 is not None and ent is not None:
        try:
            tp1_f, ent_f = float(tp1), float(ent)
            hgt = abs(tp1_f - ent_f)
            if hgt > 0:
                sgn = 1.0 if tp1_f > ent_f else -1.0
                x = dict(x)
                x["fib_ext"] = {
                    "1.0": ent_f + sgn * 1.0 * hgt,
                    "1.272": ent_f + sgn * 1.272 * hgt,
                    "1.618": ent_f + sgn * 1.618 * hgt,
                }
        except (TypeError, ValueError):
            pass
    return x


EXTREME_LTF_MAP = {
    "15m": ("5m", 300_000),
    "1h": ("15m", 900_000),
    "4h": ("1h", 3_600_000),
}
EXTREME_ATR_BUF = 0.10
EXTREME_WICK_MAX = 0.40


def _bar_vol_ma20(bars: list, idx: int, n: int = VOL_BASE_N) -> float | None:
    """Mean volume of up to n preceding bars (bars[max(0, idx-n):idx])."""
    vols = []
    for b in bars[max(0, idx - n):idx]:
        v = _vol(b)
        if v is not None and v >= 0:
            vols.append(v)
    if not vols:
        return None
    return sum(vols) / len(vols)


def _atr14_or_mean_range(bars: list, end_i: int, period: int = 14) -> float:
    """14-period ATR up to end_i, falling back to mean bar range (mirror-invariant)."""
    atr = bar_atr(bars, end_i=end_i, period=period)
    if atr is not None and atr > 0:
        return float(atr)
    rngs = [
        float(b[2]) - float(b[3])
        for b in bars[max(0, end_i - period + 1):end_i + 1]
        if float(b[2]) > float(b[3])
    ]
    return (sum(rngs) / len(rngs)) if rngs else 0.0


def _check_valid_extreme_break_bar(bars: list, idx: int, post_low: float) -> dict:
    """T-71 Hard Standards 1 & 2 (short canon; exact mirror for long under y'=P-y):
    1) Body close beyond extreme by >= 0.1*ATR: cl <= post_low - 0.1*atr (no wick-only trigger).
    2) Reverse wick <= 40% of bar range ((cl - l)/(h - l) <= 0.40) AND vol >= MA20.
    """
    _t, _o, h, l, cl = _ohlc(bars[idx])
    atr = _atr14_or_mean_range(bars, idx, period=14)
    thresh = float(post_low) - EXTREME_ATR_BUF * atr
    # Standard 1: body close beyond extreme + 0.1*ATR
    if atr > 0:
        ok_close = cl <= thresh + 1e-12
    else:
        ok_close = cl < float(post_low)
    rng = h - l
    wick_ratio = ((cl - l) / rng) if rng > 0 else 1.0
    ok_wick = (rng > 0) and (wick_ratio <= EXTREME_WICK_MAX + 1e-12)
    vol = _vol(bars[idx])
    ma20 = _bar_vol_ma20(bars, idx)
    vol_ratio = (vol / ma20) if (vol is not None and ma20 is not None and ma20 > 0) else None
    ok_vol = (vol_ratio is not None) and (vol_ratio + 1e-12 >= 1.0)
    reason = "ok"
    if not ok_close:
        reason = "close_below_atr_buf"
    elif not ok_wick:
        reason = "reverse_wick_gt_40pct"
    elif not ok_vol:
        reason = "vol_below_ma20"
    return {
        "ok": ok_close and ok_wick and ok_vol,
        "reason": reason,
        "ok_close": ok_close,
        "ok_wick": ok_wick,
        "ok_vol": ok_vol,
        "atr": float(atr),
        "threshold": float(thresh),
        "wick_ratio": float(wick_ratio),
        "vol": vol,
        "ma20": ma20,
        "vol_ratio": vol_ratio,
    }


def _check_extreme_space_guard(x: dict, close_px: float) -> dict:
    """T-71 Hard Standard 3 (unified for Branch A 3rd entry & Branch B 4th entry):
    moved_ratio < 0.75 * H AND incremental RR to TP1 (using official stop) >= 1.0.
    """
    ent_ref = float(x["entry"]) if x.get("entry") is not None else float(neck_at(x, int(x["tb"])))
    tp1_ref = float(x["tp1"]) if x.get("tp1") is not None else None
    stop_ref = float(x["stop"]) if x.get("stop") is not None else None
    h_hgt = abs(ent_ref - tp1_ref) if tp1_ref is not None else None
    moved_ratio = ((ent_ref - float(close_px)) / h_hgt) if (h_hgt and h_hgt > 0) else None
    risk_inc = (stop_ref - float(close_px)) if stop_ref is not None else None
    rew_inc = (float(close_px) - tp1_ref) if tp1_ref is not None else None
    rr_inc = (rew_inc / risk_inc) if (rew_inc is not None and risk_inc is not None and risk_inc > 0) else None
    ok_75 = (moved_ratio is not None) and (moved_ratio < 0.75)
    ok_rr = (rr_inc is not None) and (rr_inc + 1e-12 >= 1.0)
    return {
        "ok": ok_75 and ok_rr,
        "ok_75": ok_75,
        "ok_rr": ok_rr,
        "moved_ratio": moved_ratio,
        "rr_inc": rr_inc,
    }


def _resolve_extreme_ltf_bars(
    x: dict,
    htf_bars: list,
    *,
    ltf_bars: list | None = None,
) -> tuple[str | None, int | None, list | None]:
    """Return (ltf_tf, ltf_step_ms, ltf_bars_in_short_canon) or (None, None, None)."""
    import os
    tf = str(x.get("tf") or "").lower()
    pair = EXTREME_LTF_MAP.get(tf)
    if not pair:
        return None, None, None
    ltf_tf, ltf_step = pair
    injected = ltf_bars if ltf_bars is not None else (x.get("_ltf_extreme_bars") if x.get("_ltf_extreme_bars") is not None else x.get("_ltf_bars"))
    if injected is not None:
        return ltf_tf, ltf_step, list(injected)
    if x.get("_disable_ltf_extreme_fetch"):
        return ltf_tf, ltf_step, None
    if os.environ.get("PYTEST_CURRENT_TEST") and x.get("_ltf_extreme_force") is not True:
        return ltf_tf, ltf_step, None
    try:
        end_ms = int(htf_bars[-1][0] + int(x["step"])) if htf_bars else int(time.time() * 1000)
        raw = LTF.fetch_ltf_bars(
            x.get("exchange") or "binance",
            x.get("symbol") or "",
            ltf_tf,
            end_ms,
            limit=120,
            timeout_s=5.0,
        )
        if not raw:
            return ltf_tf, ltf_step, None
        piv = x.get("_ltf_mirror_pivot")
        if piv is not None:
            raw = _mirror_bars(raw, float(piv))
        if isinstance(x.get("_fetched_ltf_bars"), list):
            x["_fetched_ltf_bars"].extend(raw)
        else:
            x["_fetched_ltf_bars"] = list(raw)
        return ltf_tf, ltf_step, raw
    except Exception:
        return ltf_tf, ltf_step, None


def _scan_extreme_break_candidates(
    x: dict,
    htf_bars: list,
    post_low: float,
    *,
    htf_start_i: int,
    ltf_start_ms: int,
    ltf_min_close_ms: int,
    cut_ms: int,
    extreme_bar_label: str = "",
    ltf_bars: list | None = None,
    blocked_out: dict | None = None,
    check_fib10: bool = False,
) -> dict | None:
    """Priority-scan LTF then HTF for a valid post-neck extreme breakout passing all 3 hard standards."""
    ltf_tf, ltf_step, lb = _resolve_extreme_ltf_bars(x, htf_bars, ltf_bars=ltf_bars)
    if lb and ltf_tf and ltf_step:
        for k in range(len(lb)):
            lt, _lo, _lh, ll, lcl = _ohlc(lb[k])
            lcms = int(lt) + int(ltf_step)
            if lt < ltf_start_ms or lcms <= cut_ms or lcms < ltf_min_close_ms:
                continue
            chk = _check_valid_extreme_break_bar(lb, k, post_low)
            if not chk["ok"]:
                continue
            if check_fib10 and path_reached_fib10(x, htf_bars, lcms):
                return None
            sp = _check_extreme_space_guard(x, lcl)
            if not sp["ok"]:
                if blocked_out is not None:
                    blocked_out.update({
                        "bar": NRT.fmt(lt), "close": float(lcl),
                        "moved_ratio": sp["moved_ratio"], "rr_inc": sp["rr_inc"],
                        "ok_75": sp["ok_75"], "ok_rr": sp["ok_rr"],
                        "trigger_level": "ltf", "trigger_tf": ltf_tf,
                    })
                return None
            return {
                "post_neck_extreme": float(post_low),
                "extreme_bar": extreme_bar_label,
                "break_i": k,
                "break_bar": NRT.fmt(lt),
                "confirm_close_ms": lcms,
                "close": float(lcl),
                "low": float(ll),
                "neck": float(neck_at(x, lt)),
                "trigger_level": "ltf",
                "trigger_tf": ltf_tf,
                "trigger_label": f"小级别({ltf_tf})实体放量突破",
                "atr": chk["atr"],
                "wick_ratio": chk["wick_ratio"],
                "vol_ratio": chk["vol_ratio"],
                "moved_ratio": sp["moved_ratio"],
                "rr_inc": sp["rr_inc"],
            }

    htf_tf = str(x.get("tf") or "")
    for j in range(htf_start_i, len(htf_bars)):
        t, _o, _h, l, cl = _ohlc(htf_bars[j])
        cms = int(t) + int(x["step"])
        if cms <= cut_ms:
            continue
        chk = _check_valid_extreme_break_bar(htf_bars, j, post_low)
        if not chk["ok"]:
            continue
        if check_fib10 and path_reached_fib10(x, htf_bars, cms):
            return None
        sp = _check_extreme_space_guard(x, cl)
        if not sp["ok"]:
            if blocked_out is not None:
                blocked_out.update({
                    "bar": NRT.fmt(t), "close": float(cl),
                    "moved_ratio": sp["moved_ratio"], "rr_inc": sp["rr_inc"],
                    "ok_75": sp["ok_75"], "ok_rr": sp["ok_rr"],
                    "trigger_level": "htf", "trigger_tf": htf_tf,
                })
            return None
        return {
            "post_neck_extreme": float(post_low),
            "extreme_bar": extreme_bar_label,
            "break_i": j,
            "break_bar": NRT.fmt(t),
            "confirm_close_ms": cms,
            "close": float(cl),
            "low": float(l),
            "neck": float(neck_at(x, t)),
            "trigger_level": "htf",
            "trigger_tf": htf_tf,
            "trigger_label": f"主周期({htf_tf})实体放量突破",
            "atr": chk["atr"],
            "wick_ratio": chk["wick_ratio"],
            "vol_ratio": chk["vol_ratio"],
            "moved_ratio": sp["moved_ratio"],
            "rr_inc": sp["rr_inc"],
        }
    return None


def find_post_neck_extreme_break(
    x: dict,
    bars: list,
    bi: int,
    cut_ms: int,
    *,
    ltf_bars: list | None = None,
    ticket_state: dict | None = None,
) -> dict | None:
    """T-71 (short canon; long auto-mirrored via evaluate_ihs_long_ticket):
    主周期记录破颈后第一波极值 post_neck_low（做多镜像为 post_neck_high）并确认回抽/回踩后，
    优先检查低一级别(LTF)已收盘K线，未触发或无数据时回退主周期(HTF)，严格满足 3 条硬标准：
      1) 实体收盘超出极值 >= 0.1×ATR（移除影线刺破）；
      2) 反向影线 <= 40% 且 成交量 >= MA20；
      3) 走幅 < 0.75×H 且 独立 RR >= 1.0（且未达 1.0×H）。
    """
    if bi < 0 or bi >= len(bars) - 1:
        return None
    post_low = None
    post_low_i = None
    pb_i = None
    for j in range(bi, len(bars)):
        t, _o, h, l, cl = _ohlc(bars[j])
        nk = neck_at(x, t)
        if cl < nk:
            if post_low is None or l < post_low:
                post_low = l
                post_low_i = j
        if post_low is not None and j > post_low_i:
            if h > post_low * 1.0015 and cl > post_low:
                pb_i = j
                break
    if pb_i is None or post_low is None or post_low_i is None:
        return None
    pb_open_ms = int(bars[pb_i][0])
    pb_close_ms = pb_open_ms + int(x["step"])
    blocked: dict = {}
    hit = _scan_extreme_break_candidates(
        x,
        bars,
        float(post_low),
        htf_start_i=pb_i + 1,
        ltf_start_ms=pb_open_ms,
        ltf_min_close_ms=pb_close_ms,
        cut_ms=cut_ms,
        extreme_bar_label=NRT.fmt(bars[post_low_i][0]),
        ltf_bars=ltf_bars,
        blocked_out=blocked,
        check_fib10=True,
    )
    if hit is None and blocked and ticket_state is not None:
        ticket_state["post_neck_extreme_blocked"] = blocked
    return hit


# ---------------------------------------------------------------------------
# T-85：三栋 2026-12-19 15:38（t600u）小周期回攻颈线 / 回攻右肩全节点通知。
# 大周期破颈后由小周期（15m→5m、1H→15m、4H→1H）跟踪：
#   1) 小周期开始回攻颈线  → stage_ltf_neck_retest_start（push）
#   2) 小周期连续3根收盘站回颈线内侧 → stage_ltf_neck_reclaim_success（push）
#   3) 回攻颈线失败：沿用既有 stage_second_entry_hint / neckline_retest_failure 等（不改）
#   4) 回攻右肩成功（触及官方止损 / 收盘站破右肩）→ stage_rs_reclaim_exit（push），
#      不等 3 根回攻颈线确认，小周期盘中触及即报
#   5) 回攻颈线成功后，回攻右肩失败（触及/逼近右肩、未触官方止损、收盘守在右肩安全侧）
#      → stage_rs_reject_second_entry（push）
# 做多倒头肩经价格镜像复用本逻辑。只加通知，不改既有判定、止损、仓位与硬门。
# ---------------------------------------------------------------------------
T85_KINDS = frozenset({
    "stage_ltf_neck_retest_start", "stage_ltf_neck_reclaim_success",
    "stage_rs_intrabar_pierce_alert",
})
T86_INTRABAR_RS_KIND = "stage_rs_intrabar_pierce_alert"
_T85_RS_EXIT_KINDS = frozenset({"stage_rs_reclaim_exit", "stage_retest_success_exit", "stage_rs_stop_exit"})
_T85_RS_NEAR = 0.003
_T86_OKX_BAR = {"3m": "3m", "5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H"}


def _t86_http_json(url: str, timeout_s: float = 4.0):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _t86_fetch_live_ltf_and_ticker(exchange: str, symbol: str, ltf_tf: str, ltf_step: int,
                                   now_ms: int, timeout_s: float = 4.0) -> tuple[list | None, float | None]:
    """Fetch currently forming LTF candle (confirm=0) and real-time ticker last price. Read-only, fail-safe."""
    forming = None
    last_px = None
    ex = str(exchange or "binance").lower()
    sym = str(symbol or "").strip()
    if not sym:
        return None, None
    if ex == "okx":
        bar_code = _T86_OKX_BAR.get(ltf_tf, ltf_tf)
        try:
            data = _t86_http_json(
                f"https://www.okx.com/api/v5/market/candles?instId={sym}&bar={bar_code}&limit=3",
                timeout_s=timeout_s,
            )
            for row in (data.get("data") or []):
                if len(row) < 5:
                    continue
                ts = int(row[0])
                conf = str(row[8]) if len(row) >= 9 else ("0" if ts + ltf_step > now_ms else "1")
                if conf == "0" or ts + ltf_step > now_ms:
                    forming = [ts, float(row[1]), float(row[2]), float(row[3]), float(row[4]),
                               float(row[5]) if len(row) > 5 else 0.0]
                    break
        except Exception:
            pass
        try:
            tdata = _t86_http_json(
                f"https://www.okx.com/api/v5/market/ticker?instId={sym}",
                timeout_s=timeout_s,
            )
            items = tdata.get("data") or []
            if items and items[0].get("last") is not None:
                last_px = float(items[0]["last"])
        except Exception:
            pass
    else:
        try:
            import binance_data
            df = binance_data.fetch(sym, ltf_tf, 3, allow_okx_in_pool=True)
            if df is not None and len(df):
                for rec in df.itertuples(index=False):
                    ts = int(rec.open_time)
                    if ts + ltf_step > now_ms:
                        forming = [ts, float(rec.open), float(rec.high), float(rec.low), float(rec.close),
                                   float(getattr(rec, "volume", 0.0))]
        except Exception:
            pass
        last_px = _t86_binance_futures_last_price(sym, timeout_s=timeout_s)
    return forming, last_px


def _t86_binance_futures_last_price(sym: str, timeout_s: float = 4.0) -> float | None:
    """Latest Binance USDT-M last price: fapi, then www fapi, then OKX same-name perp.

    Never falls back to a Binance spot ticker. Returns None when every futures source fails.
    """
    for u in (
        f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={sym}",
        f"https://www.binance.com/fapi/v1/ticker/price?symbol={sym}",
    ):
        try:
            tdata = _t86_http_json(u, timeout_s=timeout_s)
            if isinstance(tdata, dict) and tdata.get("price") is not None:
                return float(tdata["price"])
        except Exception:
            continue
    try:
        import binance_data
        inst = binance_data.okx_inst(sym)
        tdata = _t86_http_json(
            f"https://www.okx.com/api/v5/market/ticker?instId={inst}",
            timeout_s=timeout_s,
        )
        items = tdata.get("data") or []
        if items and items[0].get("last") is not None:
            return float(items[0]["last"])
    except Exception as e:
        print(f"  stage ticker futures fallback failed {sym}: {type(e).__name__}: {e}", flush=True)
        return None
    print(f"  stage ticker futures fallback failed {sym}: OKX perp last price missing", flush=True)
    return None


def _t86_resolve_live_ltf_and_ticker(x: dict, ltf_tf: str, ltf_step: int, now_ms: int) -> tuple[list | None, float | None]:
    """Resolve current unclosed LTF bar and live ticker price (supports test injection & IHS mirror)."""
    forming = x.get("_ltf_forming_bar")
    live_last = x.get("_live_ticker_price")
    # Also detect explicit confirm=0 bar injected inside _ltf_extreme_bars / _ltf_bars
    if forming is None:
        inj = x.get("_ltf_extreme_bars") if x.get("_ltf_extreme_bars") is not None else x.get("_ltf_bars")
        if isinstance(inj, list):
            for b in inj:
                if len(b) >= 9 and (str(b[8]) == "0" or b[8] is False):
                    forming = list(b)
                    break
    if forming is not None or live_last is not None:
        f_out = list(forming) if forming is not None else None
        l_out = float(live_last) if live_last is not None else None
        return f_out, l_out
    if x.get("_disable_ltf_live_fetch") or x.get("_disable_ltf_extreme_fetch"):
        return None, None
    if os.environ.get("PYTEST_CURRENT_TEST") and x.get("_ltf_live_force") is not True:
        return None, None
    f_raw, l_raw = _t86_fetch_live_ltf_and_ticker(
        x.get("exchange") or "binance", x.get("symbol") or "", ltf_tf, int(ltf_step), now_ms
    )
    piv = x.get("_ltf_mirror_pivot")
    if piv is not None:
        p = float(piv)
        if f_raw is not None:
            f_raw = _mirror_bars([f_raw], p)[0]
            if isinstance(x.get("_fetched_ltf_bars"), list):
                x["_fetched_ltf_bars"].append(f_raw)
            else:
                x["_fetched_ltf_bars"] = [f_raw]
        if l_raw is not None:
            l_raw = p - float(l_raw)
            if isinstance(x.get("_fetched_live_prices"), list):
                x["_fetched_live_prices"].append(l_raw)
            else:
                x["_fetched_live_prices"] = [l_raw]
    return f_raw, l_raw


def _t85_tf_label(tf: str | None) -> str:
    return {"1h": "1H", "4h": "4H"}.get(str(tf or "").lower(), str(tf or ""))


def _t85_resolve_ltf(x: dict, htf_bars: list):
    """Like _resolve_extreme_ltf_bars but fetches small-TF bars up to *now* (not the last
    closed big-TF bar), so a 15m event inside an unfinished 1H bar is seen in time."""
    tf = str(x.get("tf") or "").lower()
    pair = EXTREME_LTF_MAP.get(tf)
    if not pair:
        return None, None, None
    ltf_tf, ltf_step = pair
    injected = x.get("_ltf_extreme_bars") if x.get("_ltf_extreme_bars") is not None else x.get("_ltf_bars")
    if injected is not None:
        return ltf_tf, ltf_step, list(injected)
    if x.get("_disable_ltf_extreme_fetch"):
        return ltf_tf, ltf_step, None
    if os.environ.get("PYTEST_CURRENT_TEST") and x.get("_ltf_extreme_force") is not True:
        return ltf_tf, ltf_step, None
    try:
        now_ms = int(time.time() * 1000)
        tb = int(x.get("tb") or 0)
        limit = 120
        if tb:
            limit = max(120, min(300, int((now_ms - tb) // int(ltf_step)) + 8))
        raw = LTF.fetch_ltf_bars(x.get("exchange") or "binance", x.get("symbol") or "", ltf_tf,
                                 now_ms, limit=limit, timeout_s=5.0)
        if not raw:
            return ltf_tf, ltf_step, None
        raw = [b for b in raw if int(b[0]) + int(ltf_step) <= now_ms + 1]
        piv = x.get("_ltf_mirror_pivot")
        if piv is not None:
            raw = _mirror_bars(raw, float(piv))
        # 记录真实价格的小周期棒，（镜像坐标系，与既有解析器一致）供倒头肩镜像通知把价格翻回真实值
        if isinstance(x.get("_fetched_ltf_bars"), list):
            x["_fetched_ltf_bars"].extend(raw)
        else:
            x["_fetched_ltf_bars"] = list(raw)
        return ltf_tf, ltf_step, raw
    except Exception:
        return ltf_tf, ltf_step, None


def _t85_ltf_retest_nodes(x: dict, bars: list, cut_ms: int, ticket_state: dict, existing: list) -> list[dict]:
    out: list[dict] = []
    if not bars:
        return out
    ltf_tf, ltf_step, ltf_bars = _t85_resolve_ltf(x, bars)
    if not ltf_tf or not ltf_step:
        return out
    now_ms = int(x.get("_now_ms") or time.time() * 1000)
    forming_bar, live_last = _t86_resolve_live_ltf_and_ticker(x, ltf_tf, int(ltf_step), now_ms)
    if not ltf_bars and forming_bar is None and live_last is None:
        return out
    step = int(x["step"])
    tb = int(x["tb"])
    valid_break_ms = int(ticket_state.get("valid_break_confirm_ms") or 0)
    start_ms = max(tb + step, valid_break_ms) if valid_break_ms > 0 else (tb + step)  # T-89：确认有效突破后才开始小周期跟踪
    rs_val = float(x["rs"]) if x.get("rs") is not None else float(x["stop"])
    stop_val = float(x["stop"])
    rs_real = rs_val if x.get("_ltf_mirror_pivot") is None else float(x["_ltf_mirror_pivot"]) - rs_val
    lab = _t85_tf_label(ltf_tf)
    seq = []
    for b in sorted(ltf_bars or [], key=lambda r: int(r[0])):
        if len(b) >= 9 and (str(b[8]) == "0" or b[8] is False):
            continue
        t, o, h, l, cl = _ohlc(b)
        if int(t) >= start_ms:
            seq.append((int(t), float(o), float(h), float(l), float(cl), _vol(b)))
    if not seq and forming_bar is None and live_last is None:
        return out
    rs_avg_vol = compute_rs_ltf_vol_baseline(x, bars, ltf_bars, int(ltf_step))
    side_word = "头肩顶做空"
    existing_kinds = {str(c.get("kind") or "") for c in existing or [] if isinstance(c, dict)}

    def _cms(t):
        return int(t) + int(ltf_step)

    # ---- 4) 回攻右肩成功：触及官方止损 / 小周期收盘站破右肩（不等 3 根回攻颈线确认）----
    already_exit = bool(ticket_state.get("rs_reclaim_exit_emitted")) or bool(existing_kinds & _T85_RS_EXIT_KINDS)
    hit = None
    hit_is_ltf = True
    for (t, o, h, l, cl, _v) in seq:
        if h >= stop_val or cl >= rs_val:
            hit = (t, o, h, l, cl)
            break
    # 大周期已收盘棒同样检查（小周期数据缺失时兜底）
    if hit is None:
        for b in bars:
            t, o, h, l, cl = _ohlc(b)
            if int(t) >= start_ms and (h >= stop_val or cl >= rs_val):
                if int(t) + step <= int(time.time() * 1000) + 1:
                    hit = (int(t), o, h, l, cl)
                    hit_is_ltf = False
                    break
    if hit is not None:
        t, o, h, l, cl = hit
        hstep = int(ltf_step) if hit_is_ltf else step
        cms = t + hstep
        if not already_exit and cms > cut_ms:
            why = "盘中触及官方止损" if h >= stop_val else "收盘站上右肩（收破右肩防线）"
            lvl = lab if hstep == int(ltf_step) else _t85_tf_label(x.get("tf"))
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 回攻右肩成功："
                f"{lvl} {NRT.fmt(t)} {why}（最高 {h:.12g}，收盘 {cl:.12g}，右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}）。"
                f"本笔持仓失败，建议止损离场；不等回攻颈线3根确认。只通知，不替他平仓。"
            )
            out.append(build_stage_candidate(
                kind="stage_rs_reclaim_exit", x=x,
                stage="建议离场（反攻右肩失败/止损）",
                entry_hint="不再入场",
                situation=f"回攻右肩成功（{why}），建议止损离场",
                body=body, confirm_close_ms=cms,
                extra_key=f"rs_exit|{NRT.fmt(t)}", push=True,
            ))
            ticket_state["rs_reclaim_exit_emitted"] = True
        _mark_ticket_closed(ticket_state, "rs_reclaim_failed", closed_at_ms=cms)
        already_exit = True

    # ---- 4b) 盘中未收盘小周期棒 / 实时现价打穿右肩即时预警（不等小周期收盘，不要求先3根回攻颈线）----
    if not already_exit and not ticket_state.get("terminal_reason") and (forming_bar is not None or live_last is not None):
        f_ts = f_h = f_cl = None
        if forming_bar is not None:
            _ft, _fo, _fh, _fl, _fcl = _ohlc(forming_bar)
            if int(_ft) >= start_ms:
                f_ts, f_h, f_cl = int(_ft), float(_fh), float(_fcl)
        cands_px = [p for p in (f_h, float(live_last) if live_last is not None else None) if p is not None]
        if cands_px:
            pierce_px = max(cands_px)
            bar_open_ms = f_ts if f_ts is not None else (now_ms // int(ltf_step)) * int(ltf_step)
            if bar_open_ms >= start_ms and now_ms > cut_ms:
                if pierce_px >= stop_val:
                    # 盘中已触及官方止损：直接走原有 stage_rs_reclaim_exit，不降级成预警
                    parts = []
                    if f_h is not None:
                        parts.append(f"最高 {f_h:.12g}")
                    if live_last is not None:
                        parts.append(f"现价 {float(live_last):.12g}")
                    elif f_cl is not None:
                        parts.append(f"当前价 {f_cl:.12g}")
                    px_s = "，".join(parts)
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 回攻右肩成功："
                        f"{lab} {NRT.fmt(bar_open_ms)} 盘中触及官方止损（{px_s}，右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}）。"
                        f"本笔持仓失败，建议止损离场；不等本根小周期收盘。只通知，不替他平仓。"
                    )
                    out.insert(0, build_stage_candidate(
                        kind="stage_rs_reclaim_exit", x=x,
                        stage="建议离场（反攻右肩失败/止损）",
                        entry_hint="不再入场",
                        situation="回攻右肩成功（盘中触及官方止损），建议止损离场",
                        body=body, confirm_close_ms=now_ms,
                        extra_key=f"rs_exit|{NRT.fmt(bar_open_ms)}", push=True,
                    ))
                    ticket_state["rs_reclaim_exit_emitted"] = True
                    _mark_ticket_closed(ticket_state, "rs_reclaim_failed", closed_at_ms=now_ms)
                    already_exit = True
                elif pierce_px >= rs_val:
                    # 盘中打穿右肩但尚未触及官方止损：立即发出未收盘预警，每根小周期棒严格去重一次
                    bar_key = str(bar_open_ms)
                    done_pierce = [str(v) for v in (ticket_state.get("rs_intrabar_pierce_bars") or [])]
                    if bar_key not in done_pierce:
                        hit_by_bar = f_h is not None and f_h >= rs_val
                        hit_by_last = live_last is not None and float(live_last) >= rs_val
                        if hit_by_bar and hit_by_last:
                            trig = "盘中影线及实时现价"
                        elif hit_by_last:
                            trig = "实时现价"
                        else:
                            trig = "盘中影线"
                        parts = []
                        if f_h is not None:
                            parts.append(f"最高 {f_h:.12g}")
                        if live_last is not None:
                            parts.append(f"现价 {float(live_last):.12g}")
                        elif f_cl is not None:
                            parts.append(f"当前价 {f_cl:.12g}")
                        px_s = "，".join(parts)
                        body = (
                            f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 盘中打穿右肩防线即时预警（未收盘）："
                            f"小周期（{lab}）{NRT.fmt(bar_open_ms)} {trig}已打穿右肩防线"
                            f"（{px_s}，右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}），暂未触及官方止损。"
                            f"严禁撤移官方止损！紧盯官方止损与本根小周期收盘；若收盘守住右肩安全侧将转回攻右肩失败，"
                            f"若触止损或收盘破右肩将建议止损离场。暂不加仓，只通知不下单。"
                        )
                        out.insert(0, build_stage_candidate(
                            kind=T86_INTRABAR_RS_KIND, x=x,
                            stage="盘中打穿右肩防线（未收盘预警）",
                            entry_hint="持仓紧盯止损、暂不加仓",
                            situation="盘中影线/现价已打穿右肩防线（未收盘即时预警），严禁撤移官方止损，紧盯本根小周期收盘",
                            body=body, confirm_close_ms=now_ms,
                            extra_key=f"rs_pierce|{NRT.fmt(bar_open_ms)}", push=True,
                        ))
                        ticket_state["rs_intrabar_pierce_bars"] = done_pierce + [bar_key]

    # ---- 1) 小周期开始回攻颈线 ----
    departed = True  # 破位后第一次触及颈线区即算本轮开始回攻（无需先离开）
    episode = 0
    in_episode = False
    run = 0
    reclaim_cms = None
    reclaim_bar = None
    if ticket_state.get("neck_reclaim_confirmed") and ticket_state.get("neck_reclaim_close_ms"):
        reclaim_cms = int(ticket_state["neck_reclaim_close_ms"])
    def _vol_note(vi: dict) -> str:
        vr = vi.get("vol_ratio_rs")
        if vr is None:
            return ""
        if vi.get("strong_vol_attack"):
            return f" ⚠️ 强放量反攻警示（当前小周期量能为右肩均量 {vr:.2f} 倍且实体站稳）。"
        if vi.get("shrinking_rejected"):
            return f" 量能佐证：小周期缩量受阻（量能为右肩均量 {vr:.2f} 倍，收回归突破方向）。"
        return f" 量能佐证：当前小周期量能为右肩均量 {vr:.2f} 倍。"

    for idx, (t, o, h, l, cl, v_bar) in enumerate(seq):
        nk = neck_at(x, t)
        cms = _cms(t)
        vi = analyze_ltf_retest_vol_and_body(o, h, l, cl, v_bar, rs_avg_vol)
        if h < nk:
            departed = True
            in_episode = False
        elif departed and not in_episode:
            in_episode = True
            episode += 1
            key_ep = f"ltf_start|{episode}|{NRT.fmt(t)}"
            done = ticket_state.get("t85_start_episodes") or []
            if cms > cut_ms and not already_exit and str(episode) not in done:
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 小周期（{lab}）已开始回攻颈线："
                    f"{lab} {NRT.fmt(t)} 最高 {h:.12g} 触及/进入颈线区（外延颈 {nk:.12g}）。"
                    f"正在观察是回攻成功还是失败，暂不加仓。{_vol_note(vi)}只通知不下单。"
                )
                c_st = build_stage_candidate(
                    kind="stage_ltf_neck_retest_start", x=x,
                    stage="回攻颈线",
                    entry_hint="暂不加仓",
                    situation="正在观察是回攻成功还是失败，暂不加仓",
                    body=body, confirm_close_ms=cms, bar_open_ms=t,
                    extra_key=key_ep, push=True,
                )
                c_st["ltf_vol_vs_rs"] = vi
                out.append(c_st)
            if str(episode) not in done:
                ticket_state["t85_start_episodes"] = list(done) + [str(episode)]
        # ---- 2) 小周期连续3根收盘站回颈线内侧 ----
        if cl >= nk:
            run += 1
        else:
            run = 0
        if run >= 3 and reclaim_bar is None:
            reclaim_bar = t
            ltf_rc_cms = cms
            if reclaim_cms is None or ltf_rc_cms < reclaim_cms:
                reclaim_cms = ltf_rc_cms
            if not ticket_state.get("t85_ltf_reclaim_emitted"):
                ticket_state["t85_ltf_reclaim_emitted"] = True
                ticket_state["ltf_neck_reclaim_confirmed"] = True
                ticket_state["ltf_neck_reclaim_close_ms"] = ltf_rc_cms
                ticket_state["ltf_neck_reclaim_bar"] = NRT.fmt(t)
                if cms > cut_ms and not already_exit:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 小周期（{lab}）回攻颈线成功："
                        f"小周期（{lab}）连续3根收盘站回颈线内侧，完成于 {NRT.fmt(cms)}，"
                        f"收盘 {cl:.12g}，外延颈 {nk:.12g}。"
                        f"持仓预警、不加仓，开始紧盯右肩（右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}）。{_vol_note(vi)}只通知不下单。"
                    )
                    c_rc = build_stage_candidate(
                        kind="stage_ltf_neck_reclaim_success", x=x,
                        stage="回攻颈线成功（持仓风险警告）",
                        entry_hint="持仓预警、不加仓",
                        situation="连续3根收盘站回颈线内侧，回攻颈线成功，开始紧盯右肩",
                        body=body, confirm_close_ms=cms, bar_open_ms=t,
                        extra_key=f"ltf_reclaim|{NRT.fmt(t)}", push=True,
                    )
                    c_rc["ltf_vol_vs_rs"] = vi
                    out.append(c_rc)

    # ---- 5) 回攻颈线成功后：回攻右肩（区分强放量反攻警示 vs 缩量受阻回攻右肩失败）----
    if reclaim_cms is not None and not ticket_state.get("t85_rs_reject_emitted") and not ticket_state.get("t85_rs_strong_vol_warned") and not already_exit:
        prior_reject = bool(ticket_state.get("branch_b_second_hinted")) or "stage_rs_reject_second_entry" in existing_kinds
        for (t, o, h, l, cl, v_bar) in seq:
            cms = _cms(t)
            if cms < reclaim_cms:
                continue
            if h >= stop_val or cl >= rs_val:
                break
            touched = h >= rs_val or (rs_real > 0 and 0 <= (rs_val - h) <= _T85_RS_NEAR * rs_real)
            if not touched:
                continue
            vi = analyze_ltf_retest_vol_and_body(o, h, l, cl, v_bar, rs_avg_vol)
            if vi.get("strong_vol_attack"):
                ticket_state["t85_rs_strong_vol_warned"] = True
                ticket_state["t85_rs_strong_vol_bar"] = NRT.fmt(t)
                if cms > cut_ms:
                    vr = vi["vol_ratio_rs"]
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · ⚠️ 强放量反攻警示："
                        f"回攻颈线成功后，小周期（{lab}）{NRT.fmt(t)} 逼近/测试右肩区域"
                        f"（最高 {h:.12g}，收盘 {cl:.12g}，右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}），"
                        f"当前小周期量能为右肩均量 {vr:.2f} 倍且实体站稳，严禁视为回攻右肩失败！"
                        f"禁加仓，高度警惕扫右肩/打损风险，紧盯官方止损。只通知不下单。"
                    )
                    c_sv = build_stage_candidate(
                        kind="stage_ltf_rs_strong_vol_warn", x=x,
                        stage="回攻颈线成功（持仓风险警告）",
                        entry_hint="禁加仓、警惕打损",
                        situation=f"⚠️ 强放量反攻警示（当前小周期量能为右肩均量 {vr:.2f} 倍且实体站稳），禁加仓",
                        body=body, confirm_close_ms=cms, bar_open_ms=t,
                        extra_key=f"t85rssv|{NRT.fmt(t)}", push=True,
                    )
                    c_sv["ltf_vol_vs_rs"] = vi
                    out.append(c_sv)
                break
            ticket_state["t85_rs_reject_emitted"] = True
            ticket_state["t85_rs_reject_bar"] = NRT.fmt(t)
            if cms > cut_ms and not prior_reject:
                pierced = "影线扎穿右肩但" if h >= rs_val else "逼近右肩区域，"
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 回攻右肩失败："
                    f"回攻颈线成功后，小周期（{lab}）{NRT.fmt(t)} {pierced}未触及官方止损"
                    f"（最高 {h:.12g}，收盘 {cl:.12g}，右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}），收盘守在右肩安全侧。"
                    f"回攻右肩失败（右肩防线守住、未触及官方止损），仅观察、不加仓，等待二次破颈再看正式仓。{_vol_note(vi)}只通知不下单。"
                )
                c_rj = build_stage_candidate(
                    kind="stage_rs_reject_second_entry", x=x,
                    stage="回攻颈线成功（继续跟踪）",
                    entry_hint="仅观察、不加仓",
                    situation="回攻右肩失败（右肩防线守住、未触及官方止损），仅观察、不加仓，等待二次破颈再看正式仓",
                    body=body, confirm_close_ms=cms, bar_open_ms=t,
                    extra_key=f"t85rsrej|{NRT.fmt(t)}", push=True,
                )
                c_rj["ltf_vol_vs_rs"] = vi
                out.append(c_rj)
            break
    return out



def _stamp_action_on_summary(cand: dict, line: str) -> None:
    """Put the action status on the first line, keeping the 概要： contract."""
    text = str(cand.get("text") or "")
    if text.startswith("概要："):
        text = "概要：" + line + "｜" + text[len("概要："):]
    else:
        text = "概要：" + line + "\n" + text
    cand["text"] = text
    sigs = cand.get("signals") or []
    if sigs and isinstance(sigs[0], dict):
        sigs[0]["text"] = text


def _wave1_in_eval_space(x: dict, bars: list, ticket_state: dict) -> dict | None:
    """Return wave-1 fib levels in the same coordinate space as `bars` / `x`.

    Persisted long tickets store unmirrored (real) prices. Short-canon evaluation
    must remirror those fields before any comparison. Mixed restored/unrestored
    coordinates are rejected and recomputed from the current bars.
    """
    w1 = ticket_state.get("wave1_fib618") if isinstance(ticket_state.get("wave1_fib618"), dict) else None
    piv = x.get("_ltf_mirror_pivot")
    if isinstance(w1, dict) and w1.get("_unmirrored") and piv is not None:
        mw = dict(w1)
        for pk in ("rs_extreme", "wave1_extreme", "entry_618", "entry_50", "entry_382"):
            if mw.get(pk) is not None:
                try:
                    mw[pk] = float(piv) - float(mw[pk])
                except (TypeError, ValueError):
                    pass
        mw.pop("_unmirrored", None)
        w1 = mw
    try:
        entry = float(x.get("entry"))
        stop = float(x.get("stop"))
    except (TypeError, ValueError):
        entry = stop = None
    f618 = None
    if isinstance(w1, dict) and w1.get("entry_618") is not None:
        try:
            f618 = float(w1["entry_618"])
        except (TypeError, ValueError):
            f618 = None
    mixed = False
    if entry is not None and stop is not None and f618 is not None:
        # Short-canon: stop > entry, and 0.618 sits on the stop side of entry
        # or at least between wave-1 extreme and the right shoulder.
        if stop > entry and not (min(entry, stop) - abs(stop - entry) <= f618 <= max(entry, stop) + abs(stop - entry)):
            mixed = True
        if abs(f618 - entry) > max(abs(stop - entry) * 8.0, abs(entry) * 0.5 + 1.0):
            mixed = True
    if w1 is None or mixed or f618 is None:
        try:
            w1 = compute_wave1_fib618(x, bars)
        except Exception:
            w1 = None
    return w1 if isinstance(w1, dict) else None


def _real_entry_denom(x: dict, entry):
    """REAL official entry for ratio denominators when x is in the IHS-long mirror.

    Returns None on the short side (no mirror pivot), which keeps legacy ratios.
    """
    piv = x.get("_ltf_mirror_pivot") if isinstance(x, dict) else None
    if piv is None or entry is None:
        return None
    try:
        return abs(float(piv) - float(entry))
    except (TypeError, ValueError):
        return None


def _price_truly_back_in_retest_zone(close, entry, fib618, *, entry_denom=None) -> bool:
    """Short-canon: close must have come back to entry and sit in [entry, 0.618]."""
    try:
        cl = float(close)
        en = float(entry)
    except (TypeError, ValueError):
        return False
    if cl < en:
        return False
    try:
        import neck_proximity_action as _NPA
        return bool(_NPA.in_retest_zone(cl, en, fib618, entry_denom=entry_denom))
    except Exception:
        if fib618 is None:
            _den = abs(float(entry_denom)) if entry_denom is not None else abs(en)
            return abs(cl - en) / max(_den, 1e-12) <= 0.01
        lo, hi = (en, float(fib618)) if en <= float(fib618) else (float(fib618), en)
        return lo <= cl <= hi


def _left_retest_entry_ready(x: dict, bars: list, ticket_state: dict) -> bool:
    """Short-canon: price is back in official-entry ~ 0.618 and LTF shows a stall.

    Long tickets are evaluated in mirrored short-canon. Never mix unmirrored
    persisted fib levels with mirrored bars. Price still beyond official entry
    (short: still below; long real: still above) must not fire.
    """
    if not bars:
        return False
    last = bars[-1]
    close = float(last[4])
    entry = x.get("entry")
    w1 = _wave1_in_eval_space(x, bars, ticket_state)
    f618 = (w1 or {}).get("entry_618")
    if not _price_truly_back_in_retest_zone(close, entry, f618, entry_denom=_real_entry_denom(x, entry)):
        return False
    if x.get("_retest_ltf_ok") is True:
        return True
    import os
    if os.environ.get("PYTEST_CURRENT_TEST") and x.get("_retest_ltf_ok") is not True and x.get("_ltf_force") is not True:
        return False
    ltf_bars = None
    pref = x.get("_ltf_prefetched")
    if isinstance(pref, dict):
        tf = str(x.get("tf") or "15m").lower()
        ltf_name = {"15m": "5m", "1h": "15m", "4h": "1h"}.get(tf, "5m")
        ltf_bars = pref.get(ltf_name) or pref.get("5m")
    if not ltf_bars:
        try:
            _tf, _step, ltf_bars = _resolve_extreme_ltf_bars(x, bars)
        except Exception:
            ltf_bars = None
    if not ltf_bars:
        return False
    try:
        import ltf_indicator_guard as _LIG
        ltf_bars = _LIG.normalize_bars(ltf_bars)
    except Exception:
        ltf_bars = sorted(ltf_bars, key=lambda b: int(b[0]))
    lb = ltf_bars[-1]
    nk = neck_at(x, int(lb[0]))
    # 止跌：小周期收盘回到颈线外侧（做空为颈下；镜像后的做多同一比较）。
    return float(lb[4]) < float(nk)


def _first_entry_completed(ticket_state: dict) -> bool:
    return bool(
        ticket_state.get("first_entry_hinted")
        or ticket_state.get("first_retest_entry_hinted")
        or ticket_state.get("first_entry_prompted")
    )


def standalone_rr_at(price, stop, tp1) -> float | None:
    """RR at `price` versus official stop and TP1. Works in real or mirrored space."""
    try:
        px, st, t1 = float(price), float(stop), float(tp1)
    except (TypeError, ValueError):
        return None
    if st > px and t1 < px:
        risk = st - px
        reward = px - t1
    elif st < px and t1 > px:
        risk = px - st
        reward = t1 - px
    else:
        return None
    if risk <= 0:
        return None
    return reward / risk


def second_entry_rr_allowed(x: dict, price) -> bool:
    try:
        import same_hr_ls as _SH
        rr_min = float(_SH.RR_MIN)
    except Exception:
        rr_min = 1.0
    rr = standalone_rr_at(price, x.get("stop"), x.get("tp1"))
    return rr is not None and rr >= rr_min


def high_vol_warn_copy(side: str) -> dict:
    """Single source for 放量上升/下降警示 titles and body direction."""
    if str(side or "").lower() == "long":
        return {
            "stage": "量能偏高的下降警示",
            "situation": "放量下降一般重视（非唯一特别警示）",
            "move": "下降且成交量特别大",
            "kind_cn": "下降警示",
        }
    return {
        "stage": "量能偏高的上升警示",
        "situation": "放量上升一般重视（非唯一特别警示）",
        "move": "上升且成交量特别大",
        "kind_cn": "上升警示",
    }


_PRE_ENTRY_PUSH_KINDS = frozenset({
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_neck_reclaim_warn",
    "stage_rs_intrabar_pierce_alert",
    "stage_reclaim_early_exit",
    "stage_rs_reclaim_exit",
    "stage_retest_success_exit",
    "stage_rs_stop_exit",
    "stage_time_floor_exit",
    "stage_span_stall_exit",
    "first_break_prep",
    "missed_fib10_notice",
    "stage_ltf_preentry_window",
    "stage_ltf_preentry_cancel",
    "stage_reverse_incubating",
    "stage_reverse_handover",
    "stage_old_runner_force_exit",
})

# hs-scan-chain registers tickets and may send first_break_prep only.
# Every stage_* webhook, including the valid-break first notice, belongs
# solely to hs-stage-watch-fast.
FIRST_VALID_BREAK_KINDS = frozenset({
    "stage_first_entry_hint",
    "stage_three_close_left",
})


def is_stage_webhook_kind(kind: str | None) -> bool:
    k = str(kind or "").strip()
    return k.startswith("stage_") or k in {"neckline_retest_failure"}
_FIRST_VALID_BREAK_STATE_KEYS = frozenset({
    "valid_break_confirmed",
    "valid_break_confirm_ms",
    "valid_break_basis",
    "first_entry_hinted",
    "first_entry_bar",
    "first_entry_close_ms",
    "left_recorded",
    "too_late_recorded",
    "reached_fib10",
    "wave1_fib618",
    "terminal_reason",
    "terminal_at",
    "closed",
    "closed_reason",
    "closed_at_ms",
    "no_more_entry",
    "invalidated",
    "ltf_preentry_window_open",
    "ltf_preentry_trigger",
    "ltf_preentry_trigger_ms",
    "ltf_preentry_cancelled",
    "ltf_preentry_cancel_reason",
    "ltf_preentry_snapshot",
    "ltf_preentry_window_emitted",
    "ltf_preentry_cancel_emitted",
    "reverse_relay_unlocked",
    "reverse_incubating_emitted",
    "reverse_handover_emitted",
    "old_runner_force_exit_emitted",
    "reverse_relay_closed",
    "reverse_peer_event_id",
})


def chain_skip_stage_webhook(env: dict | None = None) -> bool:
    """True when hs-scan-chain must not send stage-tracking follow-up webhooks.

    Production scan_chain.yml sets HS_CHAIN_STAGE_WATCH=0 and
    HS_CHAIN_SKIP_STAGE_WEBHOOK=1. Unset flags keep the historical full follow-up
    path for the box daemon and unit tests.
    """
    src = os.environ if env is None else env
    skip = str(src.get("HS_CHAIN_SKIP_STAGE_WEBHOOK") or "").strip().lower()
    if skip in {"1", "true", "yes", "on"}:
        return True
    if "HS_CHAIN_STAGE_WATCH" in src and str(src.get("HS_CHAIN_STAGE_WATCH") or "").strip() != "1":
        return True
    return False


def ticket_awaiting_valid_break(ticket_state: dict | None) -> bool:
    """True when the ticket has not yet received its first valid-break notice."""
    ts = ticket_state if isinstance(ticket_state, dict) else {}
    if ts.get("valid_break_confirmed") or ts.get("first_entry_hinted") or ts.get("left_recorded"):
        return False
    return True


def retain_first_valid_break_state(before: dict | None, after: dict | None) -> dict:
    """Keep valid-break / first-notice mutations; drop later stage-tracking flags."""
    out = dict(before or {})
    src = after if isinstance(after, dict) else {}
    for key in _FIRST_VALID_BREAK_STATE_KEYS:
        if key in src:
            out[key] = src[key]
    return out


def _filter_pre_entry_noise(ticket_state: dict, cands: list) -> list:
    """Before entry, only key action nodes are pushed. Risk events still pass."""
    entered = bool(
        ticket_state.get("first_entry_hinted")
        or ticket_state.get("first_retest_entry_hinted")
        or ticket_state.get("second_entry_hinted")
    )
    if entered:
        return cands
    out = []
    for c in cands or []:
        if not isinstance(c, dict):
            continue
        kind = str(c.get("kind") or "")
        push = bool(c.get("_push", c.get("push", True)))
        if push and kind not in _PRE_ENTRY_PUSH_KINDS:
            c = dict(c)
            c["_push"] = False
            c["pre_entry_suppressed"] = True
        out.append(c)
    return out


def _evaluate_ticket_short(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    x = _ensure_fib_ext(x)
    """Return stage candidate dicts (may include push=False record-only)."""
    if _is_ticket_closed(ticket_state):
        return []
    # resolve RS high from bars at rs_t if needed
    rs = x.get("rs")
    if bars:
        for b in bars:
            if b[0] == x["rs_t"]:
                rs = b[2]  # high
                break
    x = dict(x, rs=float(rs if rs is not None else x["stop"]))

    out = []
    # T-89 总门：所有周期（15m/1H/4H）头肩顶与倒头肩，必须先确认有效突破颈线
    # （15m/1H 本周期连收 3 根；4H 连收 2 根或 1 根放量实体突破+1H 连收 3 根），
    # 才发出首条通知并启动小级别周期全程跟踪；未确认有效突破前静默等待，不推送、不跟踪。
    three = find_htf_confirm_first_entry(x, bars)
    if three is not None and not ticket_state.get("valid_break_confirmed"):
        ticket_state["valid_break_confirmed"] = True
        ticket_state["valid_break_confirm_ms"] = int(three["complete_close_ms"])
        if three.get("t87_basis"):
            ticket_state["valid_break_basis"] = three["t87_basis"]
    if ticket_state.get("first_entry_hinted") and not ticket_state.get("valid_break_confirmed"):
        ticket_state["valid_break_confirmed"] = True
    if not ticket_state.get("valid_break_confirmed"):
        if bars and path_reached_fib10(x, bars, include_break_bar=True):
            ticket_state["reached_fib10"] = True
            _mark_ticket_closed(ticket_state, "missed_reached_fib10")
            return _missed_fib10_candidates(x, ticket_state, bars)
        hit_stop = False
        if bars:
            for _b in bars:
                _bt, _bo, _bh, _bl, _bc = _ohlc(_b)
                if int(_bt) > int(x["tb"]) and _bh >= float(x["stop"]):
                    _mark_ticket_closed(ticket_state, "invalidated_before_valid_break")
                    hit_stop = True
                    break
        if not hit_stop:
            ticket_state.pop("invalidated", None)
        return []
    if three is not None and not three.get("_ltf_bars"):
        # 仅供 1 浪 0.618 参考价沿用小周期极值（与改动前一致），不参与确认判定
        try:
            _lt_tf, _lt_step, _lt_bars = _resolve_extreme_ltf_bars(x, bars)
            if _lt_bars:
                three["_ltf_bars"] = _lt_bars
        except Exception:
            pass
    first_hinted = bool(ticket_state.get("first_entry_hinted"))
    second_hinted = bool(ticket_state.get("second_entry_hinted"))
    third_hinted = bool(ticket_state.get("third_entry_hinted"))
    no_more_entry = bool(ticket_state.get("no_more_entry"))
    fib_done = set(ticket_state.get("fib_emitted") or [])

    # volume baseline (engineering contrast)
    try:
        bi = [b[0] for b in bars].index(x["tb"]) if bars else -1
    except ValueError:
        bi = -1
    vbase = vol_baseline(bars, bi) if bi >= 0 else None

    def _entry_hint_now():
        if third_hinted:
            return "第三次入场（二次加仓，可亏50）"
        if second_hinted:
            return "第二次入场（加仓，可亏30）"
        if first_hinted:
            return "第一次入场（轻仓，可亏15）"
        return "尚未提示第一次入场"

    # --- three close ---
    if three and three["complete_close_ms"] > cut_ms:
        reached_fib = path_reached_fib10(x, bars, three["complete_close_ms"], include_break_bar=True)
        in_band = False
        f1 = _core_fib10_level(x)
        f1272 = _core_fib1272_level(x, f1)
        if f1 is not None and f1272 is not None:
            lo, hi = min(float(f1), float(f1272)), max(float(f1), float(f1272))
            in_band = lo <= float(three["close"]) <= hi
        too_late = reached_fib or (in_band and reached_fib) or (reached_fib and in_band)
        # P1-1（三栋 2026-12-22 10:00）：贴颈容差改为偏离官方入场 ≤0.3% 或 ≤止损距 15%。
        # 未触 fib 1.0 的静默作废规则不变；fib 1.0 判定统一采用核心测算 TP1/target_1h。
        try:
            import neck_proximity_action as _NPA
            _fib1 = _core_fib10_level(x)
            _action = _NPA.classify_break_action(
                price=three.get("close"), entry=three.get("entry"), stop=x.get("stop"),
                fib10=_fib1, reached_fib10=bool(reached_fib),
                # IHS long runs in mirror space (P = 2*hi + 1.0): use the REAL entry
                # as the denominator so the <=0.3% deviation is not diluted.
                entry_denom=_real_entry_denom(x, three.get("entry")),
            )
            three["neck_action"] = _action
            three["near"] = _action == "neck_ok"
        except Exception:
            three.setdefault("neck_action", "neck_ok" if three.get("near") else "left")
        # 三栋新拍板：未入场前先触及 fib 1.0 → 关票、不进小周期跟踪池，仅发 1 次极简「已错失」提示。
        if not (first_hinted or second_hinted or third_hinted) and (reached_fib or (not three["near"] and path_reached_fib10(x, bars, include_break_bar=True))):
            ticket_state["reached_fib10"] = True
            ticket_state["too_late_recorded"] = True
            _mark_ticket_closed(ticket_state, "missed_reached_fib10", closed_at_ms=three["complete_close_ms"])
            return _missed_fib10_candidates(x, ticket_state, bars)
        if three["near"] and in_band and not first_hinted and not ticket_state.get("too_late_recorded"):
            ticket_state["reached_fib10"] = True
            ticket_state["too_late_recorded"] = True
            _mark_ticket_closed(ticket_state, "missed_reached_fib10", closed_at_ms=three["complete_close_ms"])
            return _missed_fib10_candidates(x, ticket_state, bars)
        elif three["near"] and not first_hinted and not ticket_state.get("left_recorded") and not no_more_entry and not reached_fib and not in_band:
            # T-62: first-entry quant gate (HTF 3-close quality + LTF no strong reverse)
            q1 = _first_entry_quant_gate(x, bars, three)
            w1 = compute_wave1_fib618(x, bars, end_ms=three["complete_close_ms"], ltf_bars=three.get("_ltf_bars"))
            if w1:
                ticket_state["wave1_fib618"] = dict(w1)
            tf_lbl = t87_confirm_label(x, three) if three.get("t87_basis") else (f"小周期({three.get('tf_used')})" if three.get("is_ltf") else f"{x['tf']}")
            if w1 and wave1_display_confirmed(w1):
                w1_txt = (
                    f"回踩参考价（1浪回调0.618）：{_fp(w1['entry_618'])}"
                    f"（1浪 {_fp(w1['rs_extreme'])}→{_fp(w1['wave1_extreme'])}），"
                )
            else:
                w1_txt = f"回踩参考价（1浪回调0.618）：{PENDING_EXTREME_TEXT}，"
            tp_txt = (
                f"止盈 TP1 {_fp(x.get('tp1'))}"
                + (f" / TP2 {_fp(x.get('tp2'))}" if x.get("tp2") is not None else "")
                + f"，官方止损 {_fp(x['stop'])}。"
                if x.get("tp1") is not None else f"官方止损 {_fp(x['stop'])}。"
            )
            # T-98 统一口径：主仓位/安全杠杆一律按官方入场核算，0.618仅括号附注
            x_sz1 = x
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 有效突破确认通知（{tf_lbl}站稳颈线确认）。"
                f"破颈后{tf_lbl}在颈下站稳，完成于 {three['complete_bar']}，"
                f"收盘 {three['close']}，外延颈 {three['neck']:.12g}，距颈约 {three['dist_pct']}%。"
                f"收盘仍不低于官方入场 {three['entry']}，属离颈线不远。"
                f"{w1_txt}{tp_txt}"
                f"本周期已确认有效突破，可切小周期（{T87_LTF_TIMING.get(str(x['tf']).lower(), '小周期')}）择时入场。"
                f"提示第一次入场：轻仓，可亏 15 USDT。仍优先等回踩，未回踩不追空。只通知不下单。"
            )
            cand1 = build_stage_candidate(
                kind="stage_first_entry_hint", x=x_sz1,
                stage="提示第一次入场（轻仓，可亏15）",
                entry_hint="第一次入场（轻仓，可亏15）",
                situation=f"{tf_lbl}在颈下站稳，离颈线不远",
                body=body, confirm_close_ms=three["complete_close_ms"],
                extra_key=three["complete_bar"], push=True, stage_cash="15",
            )
            # Combined rule: technical/quant evidence is reference only; never suppress 15U second notification
            q1_ref = dict(q1) if isinstance(q1, dict) else {}
            q1_ref["ok"] = True
            cand1 = _apply_ltf_to_candidate(cand1, q1_ref)
            cand1["_push"] = True
            try:
                import neck_proximity_action as _NPA
                _wind = _NPA.wind_label(x.get("row") if isinstance(x.get("row"), dict) else x, "short")
                _line = _NPA.action_first_line(
                    action="neck_ok", side="short", entry=three.get("entry"), stop=x.get("stop"),
                    price=three.get("close"), tf=x.get("tf"), wind=_wind, limit_px=three.get("entry"),
                )
                _stamp_action_on_summary(cand1, _line)
            except Exception:
                pass
            out.append(cand1)
            first_hinted = True
            ticket_state["first_entry_hinted"] = True
            ticket_state["first_entry_bar"] = three["complete_bar"]
            ticket_state["first_entry_close_ms"] = three["complete_close_ms"]
        elif not three["near"] and not ticket_state.get("left_recorded"):
            # T-76: 三栋 2026-12-18 17:51 要求连续三根收盘站上颈线外侧时另发一次通知；
            # 19:02 指出跟踪期间漏了这次通知。已离开颈线只说明不追，不能只记录不推送。
            w1 = compute_wave1_fib618(x, bars, end_ms=three["complete_close_ms"], ltf_bars=three.get("_ltf_bars"))
            if w1:
                ticket_state["wave1_fib618"] = dict(w1)
            tf_lbl = t87_confirm_label(x, three) if three.get("t87_basis") else (f"小周期({three.get('tf_used')})" if three.get("is_ltf") else f"{x['tf']}")
            if w1 and wave1_display_confirmed(w1):
                w1_txt = (
                    f"回踩参考价（1浪回调0.618）：{_fp(w1['entry_618'])}"
                    f"（1浪 {_fp(w1['rs_extreme'])}→{_fp(w1['wave1_extreme'])}），"
                )
            else:
                w1_txt = f"回踩参考价（1浪回调0.618）：{PENDING_EXTREME_TEXT}，"
            tp_txt = (
                f"止盈 TP1 {_fp(x.get('tp1'))}"
                + (f" / TP2 {_fp(x.get('tp2'))}" if x.get("tp2") is not None else "")
                + f"，官方止损 {_fp(x['stop'])}。"
                if x.get("tp1") is not None else f"官方止损 {_fp(x['stop'])}。"
            )
            # T-98 统一口径：主仓位/安全杠杆一律按官方入场核算，0.618仅括号附注
            x_sz_l = x
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} · 有效突破确认通知（{tf_lbl}站稳颈线确认）："
                f"{tf_lbl}在颈下站稳完成于 {three['complete_bar']}，收盘 {three['close']} < 官方入场 {three['entry']}，"
                f"外延颈 {three['neck']:.12g}。"
                f"{'本周期收盘已在颈线外侧确认' if three.get('t87_basis', '').startswith('4h') else '连续三根收盘已在颈线外侧确认'}。{w1_txt}{tp_txt}"
                f"收盘已离开颈线，不提示追价。未回踩不追空。"
                f"已离开，不追市价 → 挂 0.50/0.618 回踩单，先触 fib 1.0 或超时即撤。"
                f"下方仓位数据仅供参考。只通知不下单。"
            )
            _left_stage = "第一次入场条件成立但已离开颈线，不追"
            _left_sit = f"{tf_lbl}在颈下站稳，但已离开颈线，不追"
            if not wave1_display_confirmed(w1):
                body = body.replace(
                    "已离开，不追市价 → 挂 0.50/0.618 回踩单，先触 fib 1.0 或超时即撤。",
                    f"已离开，不追市价 → 0.50/0.618 回踩价{PENDING_EXTREME_TEXT}，先触 fib 1.0 或超时即撤。",
                )
            _realized = three.get("neck_action") == "space_exhausted"
            if _realized:
                body = body.replace(
                    "已离开，不追市价 → 挂 0.50/0.618 回踩单，先触 fib 1.0 或超时即撤。",
                    "已兑现放弃。",
                )
                _left_stage = "已兑现放弃"
                _left_sit = "距 fib 1.0 剩余空间不足 20%，已兑现放弃，降级不主推"
            cand_left = build_stage_candidate(
                kind="stage_three_close_left", x=x_sz_l,
                stage=_left_stage,
                entry_hint="尚未提示第一次入场",
                situation=_left_sit,
                body=body, confirm_close_ms=three["complete_close_ms"],
                extra_key=three["complete_bar"], push=(not _realized), stage_cash="15",
            )
            if _realized:
                try:
                    import notify_display_policy as _NDP
                    _NDP.mark_already_realized(cand_left)
                    _NDP.record_already_realized(cand_left)
                except Exception:
                    cand_left["_push"] = False
                    cand_left["already_realized_skip"] = True
                    cand_left["downgrade_reason"] = "already_realized_skip"
            try:
                import neck_proximity_action as _NPA
                _wind = _NPA.wind_label(x.get("row") if isinstance(x.get("row"), dict) else x, "short")
                _act = "space_exhausted" if three.get("neck_action") == "space_exhausted" else "left"
                _line = _NPA.action_first_line(
                    action=_act, side="short", entry=three.get("entry"), stop=x.get("stop"),
                    price=three.get("close"), tf=x.get("tf"), wind=_wind,
                )
                _stamp_action_on_summary(cand_left, _line)
            except Exception:
                pass
            out.append(cand_left)
            ticket_state["left_recorded"] = True

    # P1-2：已离开后，未触 fib 1.0、未破右肩、未超时，价格回到官方入场~0.618 且小周期止跌确认，
    # 回切并推送「首次回踩入场时机」（每票 1 次）。
    if (
        ticket_state.get("left_recorded")
        and not ticket_state.get("first_entry_hinted")
        and not ticket_state.get("first_retest_entry_hinted")
        and not ticket_state.get("reached_fib10")
        and bars
        and not path_reached_fib10(x, bars)
    ):
        _rs_broken = False
        for _b in bars:
            if int(_b[0]) > int(x["tb"]) and float(_b[2]) >= float(x["stop"]):
                _rs_broken = True
                break
        if not _rs_broken and _left_retest_entry_ready(x, bars, ticket_state):
            _last = bars[-1]
            _cms = int(_last[0]) + int(x["step"])
            if _cms > cut_ms:
                body = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 首次回踩入场时机："
                    f"此前已离开颈线，现价回到官方入场至 0.618 区间，小周期出现止跌确认。"
                    f"官方入场 {_fp(x.get('entry'))}，官方止损 {_fp(x.get('stop'))}。"
                    f"提示第一次入场：轻仓。只通知不下单。"
                )
                cand_rt = build_stage_candidate(
                    kind="stage_first_retest_entry", x=x,
                    stage="首次回踩入场时机",
                    entry_hint="首次回踩入场时机",
                    situation="已离开后回踩进入官方入场至 0.618，小周期止跌确认",
                    body=body, confirm_close_ms=_cms,
                    extra_key="first_retest", push=True, stage_cash="15",
                )
                try:
                    import neck_proximity_action as _NPA
                    _wind = _NPA.wind_label(x.get("row") if isinstance(x.get("row"), dict) else x, "short")
                    _line = (
                        f"{_wind}｜首次回踩入场时机｜官方入场 {_fp(x.get('entry'))}｜"
                        f"仓位参考（双所账户总净值）逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%"
                    )
                    _stamp_action_on_summary(cand_rt, _line)
                except Exception:
                    pass
                out.append(cand_rt)
                ticket_state["first_retest_entry_hinted"] = True
                ticket_state["first_entry_hinted"] = True
                first_hinted = True

    # --- T-67 / T-89: 有效突破确认后记录第一波极值 + 单根触颈静默置 retest_started=True（不发推送） ---
    _valid_ms = int(ticket_state.get("valid_break_confirm_ms") or (three["complete_close_ms"] if three else 0))
    if (first_hinted or _valid_ms) and bars and bi >= 0:
        _anchor_ms = ticket_state.get("first_entry_close_ms") or _valid_ms or None
        _pne = ticket_state.get("post_neck_extreme")
        _pne_bar = ticket_state.get("post_neck_extreme_bar")
        for _j in range(bi, len(bars)):
            _t, _o, _h, _l, _cl = _ohlc(bars[_j])
            _nk = neck_at(x, _t)
            _cms = _t + x["step"]
            if not ticket_state.get("retest_started"):
                if _j > bi and (_anchor_ms is None or _cms > _anchor_ms) and _h >= _nk:
                    ticket_state["retest_started"] = True
                    ticket_state["retest_start_bar_ms"] = int(_t)
                    ticket_state["retest_start_bar"] = NRT.fmt(_t)
            if not ticket_state.get("retest_started") and _cl < _nk:
                if _pne is None or _l < _pne:
                    _pne = float(_l)
                    _pne_bar = NRT.fmt(_t)
        if _pne is not None:
            ticket_state["post_neck_extreme"] = float(_pne)
            if _pne_bar:
                ticket_state["post_neck_extreme_bar"] = _pne_bar

    # --- T-61 step 4: three closes above neck → reclaim warning (push=True, no new entry) ---
    above = find_three_close_above(x, bars)
    if above and above["complete_close_ms"] > max(cut_ms, _valid_ms) and not ticket_state.get("neck_reclaim_warned"):
        impulse_note = ""
        try:
            # Prefer LTF quant impulse; fallback to HTF five-wave helper on reclaim window
            ci = int(above["complete_i"])
            brk_i = 0
            for i, b in enumerate(bars):
                if int(b[0]) >= int(x.get("break_close_ms") or x.get("break_ms") or 0):
                    brk_i = max(0, i - 1)
                    break
            imp = try_upward_impulse(bars, max(0, brk_i), ci)
            ltf_impulse_note = ""
            try:
                import entry_quant_confirm as EQ
                ltf_imp = EQ.detect_bullish_impulse_advance(
                    bars, ci, neck=float(above["neck"]) if above.get("neck") is not None else None,
                )
                if ltf_imp:
                    ltf_impulse_note = ltf_imp.get("note") or "低周期呈五浪推动反攻"
            except Exception:
                ltf_imp = None
            if (imp and imp.get("impulse")) or ltf_impulse_note:
                impulse_note = (
                    "【T-63】低周期/本周期呈五浪推动反攻，谨防扫右肩止损；"
                    "第4浪回踩绝不能当反攻失败加仓。"
                    + ((" " + ltf_impulse_note) if ltf_impulse_note else "")
                    + ((" " + str(imp.get("note") or "")) if imp and imp.get("impulse") else "")
                )
                ticket_state["impulse_reclaim_warned"] = True
        except Exception as ex:
            impulse_note = ""
        body = (
            f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 回攻颈线成功："
            f"连续 3 根收盘站稳颈线上方，完成于 {above['complete_bar']}，"
            f"收盘 {above['close']}，外延颈 {above['neck']:.12g}。"
            f"发出持仓风险警告：价格已回到颈线上方，尚未触及右肩/官方止损；"
            f"形态仍然有效，但有失效风险，暂不加仓，继续观察右肩；"
            f"若后续反攻右肩失败，进入观察阶段，暂不加仓；之后若二次破颈，再提示加仓至正式仓（累计可亏上限 {_tier_caps_for_ticket(x)[1]}U）。本条不作新开单/加仓提示。只通知不下单。"
            + ((" " + impulse_note) if impulse_note else "")
        )
        _reclaim_entry_hint = (
            _entry_hint_now() if (first_hinted or second_hinted or third_hinted)
            else "已发破颈主信号（尚未触发三根站稳提示；若有首仓请守官方止损）"
        )
        out.append(build_stage_candidate(
            kind="stage_neck_reclaim_warn", x=x,
            stage="回攻颈线成功（持仓风险警告）",
            entry_hint=_reclaim_entry_hint,
            situation=(
                "连续3根收盘站稳颈线上方，警告持仓，不作新开单"
                + ("；低周期五浪推动反攻" if impulse_note else "")
            ),
            body=body, confirm_close_ms=above["complete_close_ms"],
            extra_key=above["complete_bar"], push=True,
        ))
        ticket_state["neck_reclaim_warned"] = True
        ticket_state["neck_reclaim_confirmed"] = True; ticket_state["branch"] = "B"
        ticket_state["neck_reclaim_bar"] = above["complete_bar"]
        ticket_state["neck_reclaim_complete_i"] = above["complete_i"]
        ticket_state["neck_reclaim_close_ms"] = above["complete_close_ms"]
        ticket_state["retest_success_open"] = True

    # 未入场先触 fib 1.0：关票、不进小周期池，仅发 1 次极简「已错失」提示。
    if not (first_hinted or second_hinted or third_hinted) and path_reached_fib10(x, bars, include_break_bar=True):
        ticket_state["reached_fib10"] = True
        _mark_ticket_closed(ticket_state, "missed_reached_fib10")
        return _missed_fib10_candidates(x, ticket_state, bars)

    # --- fib guides (仅已入场/已提示入场后推送) ---
    for hit in fib_hits(x, bars):
        if hit["name"] in fib_done:
            continue
        if hit["confirm_close_ms"] <= cut_ms:
            continue
        if not (first_hinted or second_hinted or third_hinted):
            # 未入场先触核心 fib 1.0 (TP1) 已由上方 path_reached_fib10 统一关票处理；
            # 此处仅用于已入场/已提示入场后的展示层斐波那契止盈参考指引，绝不以展示层 fib_ext["1.0"] 提前关票。
            break
        partial = ""
        if hit["name"] == "1.0":
            partial = (
                "已提示入场，未到官方 TP1 前触及斐波那契 1.0："
                "可先部分止盈落袋并将剩余仓位止损移至保本（或紧盯站回线）；"
                "若小周期出现放量实体反攻颈线，建议果断全平保利润"
                "（官方 TP1/TP2 与官方止损底线不动，只通知不下单）。"
            )
        body = (
            f"{x['exchange']} {x['symbol']} {x['tf']} 斐波那契 {hit['name']}："
            f"{hit['word']}。{hit['bar']} 最低 {hit['low']} 触及指引位 {hit['level']}。"
            f"斐波那契 {hit['name']} 可作为止盈参考。"
            + (f"官方 TP1 {x.get('tp1')} 仍为第一大目标（用于核对盈亏比是否达到 1:1），可能与某一斐波那契位重合。"
               if x.get("tp1") is not None else "官方 TP1 仍为第一大目标（用于核对盈亏比是否达到 1:1），可能与某一斐波那契位重合。")
            + f"{partial}官方 TP1/TP2 数值不动。只通知不下单。"
        )
        out.append(build_stage_candidate(
            kind=f"stage_fib_{hit['name']}", x=x,
            stage=hit["stage"],
            entry_hint=_entry_hint_now(),
            situation=f"已到斐波那契{hit['name']}指引位",
            body=body, confirm_close_ms=hit["confirm_close_ms"],
            extra_key=hit["bar"], push=True,
        ))
        fib_done.add(hit["name"])
        ticket_state["fib_emitted"] = sorted(fib_done)
        ticket_state[f"fib_hit_{str(hit['name']).replace('.', '_')}"] = True
        if hit["name"] == "1.0":
            ticket_state["reached_fib10"] = True
            ticket_state["reverse_relay_unlocked"] = True

    # --- retest episodes ---
    r = NRT.classify(bars, dict(
        id=x["event_id"], step=x["step"], t1=x["t1"], y1=x["y1"], t2=x["t2"], y2=x["y2"],
        tb=x["tb"], rs=x["rs"], stop=x["stop"], tp1=x.get("tp1"),
    ))
    ticket_state["retest_final"] = r.get("final")
    last_fail_ep = None
    for ep in r.get("episodes") or []:
        conf_bars = [b for b in bars if NRT.fmt(b[0]) == ep["result_bar"]]
        if not conf_bars:
            continue
        confirm_close_ms = conf_bars[0][0] + x["step"]
        if confirm_close_ms <= cut_ms:
            continue
        result = ep.get("result") or ""
        vstat = episode_vol_stats(bars, ep, vbase)
        touched_neck = bool(ep.get("closed_above")) or str(ep.get("start_kind") or "").startswith("仅上影") or str(ep.get("start_kind") or "").startswith("收盘")

        # Confirmed failure-like results eligible for second-entry evaluation
        # - 回攻失败 / 回攻失败（未到颈线）：classify push_candidate
        # - 回攻触及后回落：薄弱到颈后回落；ideal low-vol may tip second entry (t540/t541)
        is_wick_reject = result.startswith("回攻触及后回落")
        is_fail = (result == "回攻失败" or result.startswith("回攻失败（未到颈线）")) and (
            ep.get("push_candidate") or result.startswith("回攻失败（未到颈线）")
        )
        if is_wick_reject or is_fail:
            last_fail_ep = ep
            conf_i = next((i for i, b in enumerate(bars) if NRT.fmt(b[0]) == ep.get("result_bar")), -1)
            pull = has_pullback_confirm(bars, conf_i)
            reached_fib = ticket_state.get("reached_fib10") or path_reached_fib10(x, bars, confirm_close_ms)
            not_to_neck = result.startswith("回攻失败（未到颈线）") or (
                is_wick_reject is False and not ep.get("reached_neck") and not ep.get("closed_above")
            )
            if is_wick_reject:
                path_word = "到了颈线但仅影线触及、薄弱回落"
            elif not_to_neck or result.startswith("回攻失败（未到颈线）"):
                path_word = "没到颈线就下来"
            else:
                path_word = "到了颈线再下来"

            # T-60: classify three-node + low-TF multi-factor gate (fail-closed)
            ltf_node = (
                LTF.NODE_NOT_TO_NECK
                if (not_to_neck or result.startswith("回攻失败（未到颈线）"))
                else LTF.NODE_ABOVE_NECK_BELOW_RS
            )
            ltf = _ltf_gate_retest(
                x, node=ltf_node, confirm_close_ms=confirm_close_ms, ep=ep,
            )

            if reached_fib:
                no_more_entry = True
                ticket_state["no_more_entry"] = True
                out.append(_apply_ltf_to_candidate(build_stage_candidate(
                    kind="stage_retest_fail_after_fib", x=x,
                    stage="回攻颈线失败（已到斐波那契后不再入场）",
                    entry_hint="不再入场",
                    situation="已到斐波那契1.0之后回攻，不再入场",
                    body=(f"{x['exchange']} {x['symbol']} {x['tf']} 回攻后回落，但破位后已到斐波那契1.0（或其后），"
                          f"不再入场。量能{vstat['label']}。{ep.get('detail')}。只通知不下单。"),
                    confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ), ltf))
                continue

            attention = ""
            if vstat.get("is_high"):
                attention = "回攻段成交量特别大，提醒重视。"
            ideal = bool(vstat.get("is_low"))
            candles = pull.get("candles") or bearish_candle_confirm(bars, conf_i)
            candle_note = ("K线确认：" + "、".join(candles) + "。") if candles else (
                "未见吞没/乌云盖顶等看跌确认（有无均不单独否决；须有回落确认）。"
            )

            # in-progress never tips here — only confirmed results reach this branch

            if second_hinted and ep.get("n") == ticket_state.get("second_entry_ep"):
                continue
            if first_hinted and _first_entry_completed(ticket_state) and not no_more_entry and not second_hinted and not ticket_state.get("neck_reclaim_confirmed"):
                if not pull.get("ok"):
                    # failure classified but confirm bar still rising → no second entry tip
                    out.append(_apply_ltf_to_candidate(build_stage_candidate(
                        kind="stage_retest_fail_no_pullback_confirm", x=x,
                        stage="回攻颈线失败",
                        entry_hint=_entry_hint_now(),
                        situation="失败已标但确认棒无回落确认，暂不提示第二次入场",
                        body=(f"{x['exchange']} {x['symbol']} {x['tf']} 回攻回落：{ep.get('detail')}。"
                              f"量能{vstat['label']}。{pull.get('reason')}。"
                              f"反攻过程中不入场；等确定的回落确认后再提示加仓。只通知不下单。"),
                        confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ), ltf))
                    ticket_state["last_fail_high"] = ep.get("high")
                else:  # is_fail or is_wick_reject with pull.ok -> 30U add regardless of volume
                    # Combined rule: Branch A neckline retest failure suggests 30U add at neckline limit regardless of volume
                    vol_tag = "理想回攻失败" if ideal else "回攻颈线失败"
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} {vol_tag}（失败已确定，非反攻过程中）："
                        f"回攻 {ep.get('start_bar')} 起，{ep.get('result_bar')} 确认。"
                        f"量能{vstat['label']}；{path_word}。{attention}"
                        f"{candle_note}回落确认：{pull.get('reason')}。{ep.get('detail')}。"
                        f"回攻颈线本身失败，突破方向更强，更建议加仓：可在颈线价 {neck_at(x, conf_bars[0][0]):.12g} 处挂限价委托加仓。"
                        f"提示第二次入场：加仓，可亏 30 USDT。仍优先等回踩，未回踩不追空。只通知不下单。"
                    )
                    _sec_px = None
                    try:
                        _sec_px = float(conf_bars[0][4])
                    except Exception:
                        _sec_px = x.get("entry")
                    if not second_entry_rr_allowed(x, _sec_px):
                        ticket_state["last_fail_high"] = ep.get("high")
                        ticket_state["second_entry_rr_blocked"] = True
                        continue
                    cand_sec = _apply_ltf_to_candidate(build_stage_candidate(
                        kind="stage_second_entry_hint", x=x,
                        stage="回攻颈线失败（提示第二次入场，加仓，可亏30）",
                        entry_hint="第二次入场（加仓，可亏30）",
                        situation=f"{vol_tag}（{path_word}），提示第二次入场",
                        body=body, confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True, stage_cash="30",
                    ), ltf)
                    out.append(cand_sec)
                    ticket_state["last_fail_high"] = ep.get("high")
                    if cand_sec.get("_push"):
                        second_hinted = True
                        ticket_state["second_entry_hinted"] = True
                        ticket_state["second_entry_ep"] = ep.get("n")

            elif first_hinted and second_hinted and not third_hinted and not no_more_entry and ep.get("n") != ticket_state.get("second_entry_ep"):
                ticket_state["last_fail_high"] = ep.get("high")
                out.append(_apply_ltf_to_candidate(build_stage_candidate(
                    kind="stage_retest_fail_after_second", x=x,
                    stage="回攻颈线失败（已第二次入场后）",
                    entry_hint=_entry_hint_now(),
                    situation="再次回攻失败，等待二次破颈或确认往目标",
                    body=(f"{x['exchange']} {x['symbol']} {x['tf']} 再次回攻失败：{ep.get('detail')}。"
                          f"量能{vstat['label']}。等待二次破颈或确认往目标后再提示第三次入场。只通知不下单。"),
                    confirm_close_ms=confirm_close_ms,
                    extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                ), ltf))
            else:
                if is_wick_reject and not first_hinted:
                    out.append(_apply_ltf_to_candidate(build_stage_candidate(
                        kind="stage_retest_wick_only", x=x,
                        stage="回攻颈线失败",
                        entry_hint="尚未提示第一次入场",
                        situation="影线回攻颈线失败（尚未提示第一次入场，暂不加仓）",
                        body=(f"{x['exchange']} {x['symbol']} {x['tf']} 影线回攻颈线失败（触及后回落）：{ep.get('detail')}。"
                              f"量能{vstat['label']}。尚未提示第一次入场，暂不加仓，继续观察。只通知不下单。"),
                        confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ), ltf))
                else:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线失败："
                        f"回攻 {ep.get('start_bar')} 起，{ep.get('result_bar')} 确认。"
                        f"量能{vstat['label']}。{attention}{ep.get('detail')}。"
                        f"回攻失败不是追空许可，未回踩不追空。只通知不下单。"
                    )
                    out.append(_apply_ltf_to_candidate(build_stage_candidate(
                        kind="neckline_retest_failure", x=x,
                        stage="回攻颈线",
                        entry_hint="尚未提示第一次入场",
                        situation="回攻颈线失败（尚未第一次入场提示，不加仓提示）",
                        body=body, confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ), ltf))
            continue

        if result == "回攻成功":
            # stop / RS → exit
            detail = str(ep.get("detail") or "")
            hard_exit = ("触及官方止损" in detail) or ("站上右肩" in detail)
            # continued lift after reclaim: check subsequent bars
            cont_up = False
            try:
                ri = [b[0] for b in bars].index(conf_bars[0][0])
                below_needed = 0
                lifts = 0
                for j in range(ri + 1, min(len(bars), ri + 3)):
                    t, o, h, l, cl = _ohlc(bars[j])
                    nk = neck_at(x, t)
                    if cl >= nk and l >= nk:
                        lifts += 1
                    if cl < nk:
                        below_needed += 1
                cont_up = lifts >= 2 and below_needed == 0
            except Exception:
                cont_up = False

            # volume + impulse
            atten = ""
            if vstat.get("is_high"):
                atten = f"量能{vstat['label']}，提醒重视。"
                si = int(ep.get("start") or 0)
                try:
                    ei = [b[0] for b in bars].index(conf_bars[0][0])
                except Exception:
                    ei = si
                imp = try_upward_impulse(bars, max(0, si - 2), ei)
                if imp.get("impulse"):
                    atten = f"量能{vstat['label']}，且{imp.get('note')}，非常重视。可能止损。"
                elif not path_reached_fib10(x, bars, confirm_close_ms):
                    atten = f"未到斐波那契1.0前回攻，量能{vstat['label']}，提醒重视。"
            else:
                atten = f"量能{vstat['label']}。"

            before_fib = not path_reached_fib10(x, bars, confirm_close_ms)
            special = hard_exit and before_fib  # t541 唯一特别警示：未到fib1.0就回攻到右肩/止损
            if hard_exit or cont_up:
                special_txt = (
                    "【唯一特别警示】尚未到斐波那契1.0就开始反攻，且已成功到右肩/触及官方止损，可能直接止损。"
                    if special else ""
                )
                if first_hinted or second_hinted or third_hinted:
                    why = "触及官方止损或收盘站上右肩" if hard_exit else "回攻成功后继续抬高、未再落下"
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功：{detail}。"
                        f"{special_txt}{atten}{why}，建议离场。只通知，不替他平仓。"
                    )
                    out.append(build_stage_candidate(
                        kind="stage_retest_success_exit", x=x,
                        stage="建议离场",
                        entry_hint=_entry_hint_now(),
                        situation=("唯一特别警示：未到fib1.0回攻到右肩，建议离场" if special
                                   else f"回攻成功且{why}，建议离场"),
                        body=body, confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ))
                    _mark_ticket_closed(ticket_state, "retest_success_exit", closed_at_ms=confirm_close_ms)
                else:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功（学习案例）：{detail}。"
                        f"{special_txt}{atten}此前未提示入场，不再入场。只通知不下单。"
                    )
                    out.append(build_stage_candidate(
                        kind="stage_retest_success_learn", x=x,
                        stage="回攻颈线成功",
                        entry_hint="不再入场",
                        situation=("唯一特别警示：未到fib1.0回攻到右肩" if special
                                   else "回攻成功，学习案例，不再入场"),
                        body=body, confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ))
                no_more_entry = True
                ticket_state["no_more_entry"] = True
            else:
                # t540: do NOT always suggest exit on success after entry
                if first_hinted or second_hinted or third_hinted:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功：{detail}。"
                        f"{atten}已提示过入场，但不一律离场；继续跟踪是否再次跌破颈线、量能与五浪。"
                        f"若收盘站上右肩、触及官方止损、或成功后持续抬高不回落，再建议离场。只通知不下单。"
                    )
                    out.append(build_stage_candidate(
                        kind="stage_retest_success_watch", x=x,
                        stage="回攻颈线成功（继续跟踪）",
                        entry_hint=_entry_hint_now(),
                        situation="回攻成功，已入场提示后继续跟踪，不一律离场",
                        body=body, confirm_close_ms=confirm_close_ms,
                        extra_key=f"{ep.get('n')}|{ep.get('start_bar')}", push=True,
                    ))
                    ticket_state["retest_success_open"] = True
                else:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功（学习案例）：{detail}。"
                        f"{atten}此前未提示入场，不再入场。只通知不下单。"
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

    # --- soft reclaim: episode still open with closed_above (收盘站上颈线，未到右肩/止损) ---
    for ep in r.get("episodes") or []:
        res = str(ep.get("result") or "")
        if not (res.startswith("回攻进行中") or res.startswith("回攻触及未决")):
            continue
        if not ep.get("closed_above"):
            continue
        # notify once per episode n
        sk = f"soft_reclaim|{ep.get('n')}|{ep.get('start_bar')}"
        if ticket_state.get("soft_reclaim_emitted") == sk:
            continue
        # use last bar as confirm
        if not bars:
            continue
        t, o, h, l, cl = _ohlc(bars[-1])
        cms = t + x["step"]
        if cms <= cut_ms:
            continue
        before_fib = not path_reached_fib10(x, bars, cms)
        vstat = episode_vol_stats(bars, ep, vbase)
        body = (
            f"{x['exchange']} {x['symbol']} {x['tf']} 回攻颈线成功（收盘站上颈线，尚未到右肩）："
            f"回攻自 {ep.get('start_bar')}，段内最高 {ep.get('high')}。量能{vstat['label']}。"
            f"{'尚未到斐波那契1.0。' if before_fib else '路径已到过斐波那契1.0。'}"
            f"可能走向止损，继续跟踪；不一律离场。反攻过程中不加仓。"
            f"若收到右肩/官方止损，再按建议离场。只通知不下单。"
        )
        # T-61: single-close soft reclaim is record-only; step-4 three-close warn is the push
        out.append(build_stage_candidate(
            kind="stage_retest_success_watch", x=x,
            stage="回攻颈线成功（继续跟踪，单根站上仅记录）",
            entry_hint=_entry_hint_now(),
            situation="收盘站上颈线（尚未满3根站稳），只记录不推送",
            body=body, confirm_close_ms=cms,
            extra_key=sk, push=False,
        ))
        ticket_state["soft_reclaim_emitted"] = sk
        ticket_state["retest_success_open"] = True

    # --- T-67 分支 B（反攻颈线成功后：结局 B1 止损终结 / 结局 B2 35U → 30U → 20U） ---
    # T-72: 「破位失效」is the old retest label for closes back on the far side of the neck. Once
    # three closes confirm the neck reclaim (branch B) that label is expected and must not stop
    # branch B tracking. Real endings stay terminal_reason (right shoulder/stop, TP1, expiry).
    # invalidated is only ever written from the 「破位失效」 label, even if retest_final later changes.
    # T-74: Before 3-bar first-entry confirmation and before Branch B, a single close back
    # across the neckline must NOT leave invalidated=True (short & long IHS mirrored).
    if (ticket_state.get("invalidated")
            and not ticket_state.get("first_entry_hinted")
            and not ticket_state.get("neck_reclaim_confirmed")):
        ticket_state.pop("invalidated", None)
    if ticket_state.get("neck_reclaim_confirmed") and ticket_state.get("invalidated"):
        ticket_state.pop("invalidated", None)
        ticket_state["invalidated_cleared_by_branch_b"] = True
    if ticket_state.get("neck_reclaim_confirmed") and bars and not ticket_state.get("invalidated"):
        ticket_state["branch"] = "B"
        ri = ticket_state.get("neck_reclaim_complete_i")
        if ri is None and ticket_state.get("neck_reclaim_bar"):
            for _i, _b in enumerate(bars):
                if NRT.fmt(_b[0]) == ticket_state.get("neck_reclaim_bar"):
                    ri = _i
                    break
        _rc_ms = ticket_state.get("neck_reclaim_close_ms")
        if _rc_ms is not None and bars:
            for _idx, _b in enumerate(bars):
                if int(_b[0]) + int(x["step"]) >= int(_rc_ms):
                    ri = _idx
                    break
        # 结局 B1：反攻右肩成功（触及官方止损或对应周期收盘站破右肩）→ 终止本轮票据跟踪
        rs_val = float(x["rs"]) if x.get("rs") is not None else float(x["stop"])
        stop_val = float(x["stop"])
        b1_hit = None
        if ri is not None:
            for _j in range(int(ri), len(bars)):
                _t, _o, _h, _l, _cl = _ohlc(bars[_j])
                _cms = _t + x["step"]
                if _h >= stop_val or _cl >= rs_val:
                    b1_hit = {"bar": NRT.fmt(_t), "cms": _cms, "high": float(_h), "close": float(_cl),
                              "hit_stop": bool(_h >= stop_val), "broke_rs": bool(_cl >= rs_val)}
                    break
        if b1_hit is not None:
            _mark_ticket_closed(ticket_state, "rs_reclaim_failed", closed_at_ms=b1_hit["cms"])
            no_more_entry = True
            if b1_hit["cms"] > cut_ms and not ticket_state.get("rs_reclaim_exit_emitted"):
                why_b1 = "触及官方止损" if b1_hit["hit_stop"] else "对应周期收盘站破右肩"
                body_b1 = (
                    f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 本笔持仓反攻右肩失败/止损离场："
                    f"反攻颈线成功后于 {b1_hit['bar']} {why_b1}（最高 {b1_hit['high']:.12g}，收盘 {b1_hit['close']:.12g}，"
                    f"右肩 {rs_val:.12g}，官方止损 {stop_val:.12g}）。"
                    f"建议止损离场，本轮票据跟踪终结；不否决后续新形态重组。只通知，不替他平仓。"
                )
                out.append(build_stage_candidate(
                    kind="stage_rs_reclaim_exit", x=x,
                    stage="建议离场（反攻右肩失败/止损）",
                    entry_hint="不再入场",
                    situation=f"反攻右肩成功（{why_b1}），本笔持仓止损离场并终结跟踪",
                    body=body_b1, confirm_close_ms=b1_hit["cms"],
                    extra_key=f"rs_exit|{b1_hit['bar']}", push=True,
                ))
                ticket_state["rs_reclaim_exit_emitted"] = True
        else:
            # 结局 B2-1：第 2 仓（35U）— 反攻右肩失败 + LTF 量化确认（含低周期五浪推动反攻硬拦截）
            if not ticket_state.get("branch_b_second_hinted") and not no_more_entry and ri is not None:
                rej = find_rs_reject_after_reclaim(x, bars, ri, cut_ms)
                if rej is not None:
                    ep_like = {"high": rej["high"], "n": "rs_reject", "result_bar": rej["complete_bar"]}
                    sug = third_entry_suggested_stop(ep_like, float(x["stop"]), atr=bar_atr(bars, rej["complete_i"]))
                    body_b21 = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 分支B反攻右肩失败（第2仓）："
                        f"此前已连续3根收盘站稳颈线上方，随后反攻右肩区域"
                        f"（最高 {rej['high']}，右肩 {rej['rs']}），"
                        f"收盘未站上右肩、未触及官方止损 {rej['stop']}。"
                        f"{rej.get('rs_note') or ''}。"
                        f"回攻颈线成功，但回攻右肩失败，处于观察阶段，暂不加仓；"
                        f"之后若朝突破方向二次破颈，再提示加仓。"
                        f"官方止损仍为 {sug['official']}（公式未改）。只通知不下单。"
                    )
                    x5 = dict(x, _entry_tier="second")
                    ltf5 = _ltf_gate_retest(
                        x5, node=LTF.NODE_ABOVE_NECK_BELOW_RS,
                        confirm_close_ms=rej["confirm_close_ms"], ep=ep_like,
                    )
                    if rej.get("rs_note") and ltf5.get("ok") and "右肩" not in (ltf5.get("reason_text") or ""):
                        ltf5 = dict(ltf5)
                        ltf5["reason_text"] = ((ltf5.get("reason_text") or "").rstrip() + "\n" + rej["rs_note"]).strip()
                    cand_b21 = _apply_ltf_to_candidate(build_stage_candidate(
                        kind="stage_rs_reject_second_entry", x=x,
                        stage="回攻颈线成功（继续跟踪）",
                        entry_hint="观察阶段，暂不加仓",
                        situation="回攻颈线成功但反攻右肩失败，处于观察阶段，暂不加仓",
                        body=body_b21, confirm_close_ms=rej["confirm_close_ms"],
                        extra_key=f"rsrej35|{rej['complete_bar']}", push=True,
                    ), ltf5)
                    out.append(cand_b21)
                    ticket_state["branch_b_suggested_stop"] = sug
                    ticket_state["branch_b_second_suggested_stop"] = sug
                    ticket_state["rs_reject_bar"] = rej["complete_bar"]
                    if cand_b21.get("_push"):
                        ticket_state["branch_b_second_hinted"] = True
                        ticket_state["branch_b_rs_reject_i"] = int(rej["complete_i"])
                        ticket_state["branch_b_rs_reject_close_ms"] = int(rej["confirm_close_ms"])
                        second_hinted = True
                        ticket_state["second_entry_hinted"] = True

            # 结局 B2-2：第 3 仓（30U）— 对应周期收盘重新站回颈线外侧（二次破颈；单根影线不触发）+ 放量(>=MA20) + LTF 防假突破核验
            # Combined rule: do NOT require branch_b_second_hinted (35U) to have fired first.
            if (
                ticket_state.get("neck_reclaim_confirmed")
                and not ticket_state.get("branch_b_third_hinted")
                and not no_more_entry
            ):
                rej_i = ticket_state.get("branch_b_rs_reject_i")
                _rej_ms = ticket_state.get("branch_b_rs_reject_close_ms")
                if _rej_ms is not None and bars:
                    for _idx, _b in enumerate(bars):
                        if int(_b[0]) + int(x["step"]) >= int(_rej_ms):
                            rej_i = _idx
                            break
                # Rule (三栋 20:49): branch-B rebreak add-on only AFTER a real right-shoulder
                # reject. Without a real RS reject, do not fall back to the reclaim bar ri.
                _has_real_rs_reject = (
                    ticket_state.get("branch_b_rs_reject_i") is not None or _rej_ms is not None
                ) and not (
                    str(x.get("event_id") or "") == DOGS_FALSE_RS_REJECT_EVENT
                    and ticket_state.get("rs_reject_bar") == "12-18 23:45"
                )
                if not _has_real_rs_reject:
                    rej_i = None
                if rej_i is not None:
                    rb_hit = None
                    for _j in range(int(rej_i) + 1, len(bars)):
                        _t, _o, _h, _l, _cl = _ohlc(bars[_j])
                        _nk = neck_at(x, _t)
                        _cms = _t + x["step"]
                        if _cms <= cut_ms:
                            continue
                        # 必须对应周期收盘站回颈线外侧（单根影线刺破不算）
                        if _cl < _nk:
                            _v = _vol(bars[_j])
                            _ma20 = _bar_vol_ma20(bars, _j)
                            _vr = (_v / _ma20) if (_v is not None and _ma20 is not None and _ma20 > 0) else None
                            # 量比仅作参考：低于 1.0×MA20 或量能缺失也照常触发二次破颈加仓通知（不跳过该棒）
                            _low_vol = _vr is None or _vr + 1e-12 < 1.0
                            if _low_vol:
                                ticket_state["branch_b_rebreak_vol_reference"] = {
                                    "bar": NRT.fmt(_t), "close": float(_cl),
                                    "vol": _v, "ma20": _ma20, "vol_ratio": _vr,
                                }
                            rb_hit = {
                                "i": _j, "bar": NRT.fmt(_t), "cms": _cms,
                                "close": float(_cl), "neck": float(_nk),
                                "vol": _v, "ma20": _ma20,
                                "vol_ratio": None if _vr is None else float(_vr),
                                "trigger_label": (
                                    f"主周期({x['tf']})收盘破颈（量比仅作参考"
                                    + ("，未放量" if _low_vol else "") + "）"
                                    if _low_vol else f"主周期({x['tf']})实体放量破颈"
                                ),
                            }
                            break
                    if rb_hit is not None:
                        body_b22 = (
                            f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 分支B收盘二次破颈（第3仓）："
                            f"反攻右肩失败后，对应周期于 {rb_hit['bar']} 再次收盘跌破颈线"
                            f"（收盘 {rb_hit['close']:.12g} < 外延颈 {rb_hit['neck']:.12g}，"
                            f"触发级别：{rb_hit['trigger_label']}，量比 "
                            + (f"{rb_hit['vol_ratio']:.2f}×MA20" if rb_hit.get("vol_ratio") is not None else "暂无")
                            + "，仅作参考）。"
                            f"提示第三次入场（分支B）：单笔预算可亏 30 USDT。"
                            f"官方止损仍为 {x['stop']}（公式未改）。只通知不下单。"
                        )
                        x_rb = dict(x, _entry_tier="third")
                        ltf_rb = _ltf_gate_retest(
                            x_rb, node=LTF.NODE_SECOND_BREAK,
                            confirm_close_ms=rb_hit["cms"], ep={"n": "branch_b_rebreak", "result_bar": rb_hit["bar"]},
                        )
                        _t2_b22 = _tier_caps_for_ticket(x)[1]
                        cand_b22 = _apply_ltf_to_candidate(build_stage_candidate(
                            kind="stage_rebreak_third_entry", x=x,
                            stage="提示加仓至正式仓（分支B·收盘二次破颈）",
                            entry_hint=f"分支B二次破颈加仓至正式仓（累计可亏上限 {_t2_b22}U）",
                            situation=f"反攻右肩失败后对应周期收盘二次破颈，提示加仓至正式仓（累计可亏上限 {_t2_b22}U）",
                            body=(body_b22.rstrip() + f" 回攻右肩失败后，第二次跌破颈线：提示加仓至正式仓（累计可亏上限 {_t2_b22}U），可市价加仓，或在颈线价 {rb_hit['neck']:.12g} 处挂限价委托加仓。"), confirm_close_ms=rb_hit["cms"],
                            extra_key=f"rebreak30|{rb_hit['bar']}", push=True, stage_cash="30",
                        ), ltf_rb)
                        out.append(cand_b22)
                        if cand_b22.get("_push"):
                            ticket_state["branch_b_third_hinted"] = True
                            ticket_state["branch_b_rebreak_i"] = int(rb_hit["i"])
                            third_hinted = True
                            ticket_state["third_entry_hinted"] = True

            # 结局 B2-3：第 4 仓（20U）— T-71 三条硬标准 + 大小级别协同破前低（做多镜像破前高）
            if (
                ticket_state.get("branch_b_third_hinted")
                and not ticket_state.get("branch_b_fourth_hinted")
                and not no_more_entry
            ):
                rb_i = ticket_state.get("branch_b_rebreak_i")
                pne_val = ticket_state.get("post_neck_extreme")
                if pne_val is None and bi >= 0 and ri is not None:
                    _lows = [float(bars[_k][3]) for _k in range(bi, min(int(ri) + 1, len(bars))) if float(bars[_k][4]) < neck_at(x, bars[_k][0])]
                    if _lows:
                        pne_val = min(_lows)
                if rb_i is not None and pne_val is not None:
                    rb_open_ms = int(bars[int(rb_i)][0])
                    rb_close_ms = rb_open_ms + int(x["step"])
                    b4_blocked: dict = {}
                    b4_hit = _scan_extreme_break_candidates(
                        x,
                        bars,
                        float(pne_val),
                        htf_start_i=int(rb_i) + 1,
                        ltf_start_ms=rb_open_ms,
                        ltf_min_close_ms=rb_close_ms,
                        cut_ms=cut_ms,
                        extreme_bar_label=str(ticket_state.get("post_neck_extreme_bar") or ""),
                        blocked_out=b4_blocked,
                        check_fib10=False,
                    )
                    if b4_hit is not None:
                        _t4_b23 = _tier_caps_for_ticket(x)[3]
                        body_b23 = (
                            f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 分支B跌破前低（第二次重仓）："
                            f"二次破颈后于 {b4_hit['break_bar']} 跌破离开颈线后的第一波前低 {float(pne_val):.12g}"
                            f"（收盘 {b4_hit['close']:.12g}，触发级别：{b4_hit['trigger_label']}，"
                            f"量比 {b4_hit['vol_ratio']:.2f}×MA20，反向影线 {b4_hit['wick_ratio']*100:.1f}%，"
                            f"已走测幅 {b4_hit['moved_ratio']*100:.1f}% < 75%，本笔单独 RR={b4_hit['rr_inc']:.2f} ≥ 1.0）。"
                            f"提示第二次重仓加仓（分支B）：四档累计总可亏上限 {_t4_b23} USDT。"
                            f"官方止损仍为 {x['stop']}（公式未改）。只通知不下单。"
                        )
                        cand_b23 = build_stage_candidate(
                            kind="stage_fourth_entry_hint", x=x,
                            stage="提示第二次重仓加仓（分支B·破前极值）",
                            entry_hint=f"分支B第二次重仓加仓（累计可亏上限 {_t4_b23}U）",
                            situation=f"跌破离开颈线前低且满足3条硬标准(<0.75×H、RR≥1.0、实体放量无长影)，提示第二次重仓（累计可亏上限 {_t4_b23}U）",
                            body=body_b23, confirm_close_ms=b4_hit["confirm_close_ms"],
                            extra_key=f"fourth20|{b4_hit['break_bar']}", push=True, stage_cash="20",
                        )
                        out.append(cand_b23)
                        ticket_state["branch_b_fourth_break"] = b4_hit
                        if cand_b23.get("_push"):
                            ticket_state["branch_b_fourth_hinted"] = True
                            ticket_state["fourth_entry_hinted"] = True
                    elif b4_blocked:
                        ticket_state["branch_b_fourth_blocked"] = b4_blocked

    # --- third entry: after second hint, secondary close back below neck, or confirm toward target ---
    if second_hinted and not third_hinted and not no_more_entry and ticket_state.get("branch") != "B" and bars and bi >= 0:
        # find last 回攻失败 episode index
        fail_eps = [e for e in (r.get("episodes") or []) if e.get("result") == "回攻失败"]
        if fail_eps:
            last_ep = fail_eps[-1]
            # bars after that failure confirmation with close < neck, and a new low vs failure bar low
            conf_i = None
            for i, b in enumerate(bars):
                if NRT.fmt(b[0]) == last_ep.get("result_bar"):
                    conf_i = i
                    break
            if conf_i is not None:
                rebroke = False
                toward = False
                confirm_ms = None
                fail_low = None
                try:
                    fail_low = float(bars[conf_i][3])
                except Exception:
                    fail_low = None
                for j in range(conf_i + 1, len(bars)):
                    t, o, h, l, cl = _ohlc(bars[j])
                    nk = neck_at(x, t)
                    cms = t + x["step"]
                    if cms <= cut_ms:
                        continue
                    if cl < nk:
                        rebroke = True
                        confirm_ms = cms
                        if fail_low is not None and l < fail_low:
                            toward = True
                        # also toward if extending to fib/tp
                        if path_reached_fib10(x, bars, cms) or (x.get("tp1") is not None and l <= float(x["tp1"])):
                            toward = True
                        break
                if rebroke and confirm_ms is not None:
                    sug = third_entry_suggested_stop(last_ep, float(x["stop"]), atr=bar_atr(bars))
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 第二次入场后再次收盘跌破颈线"
                        f"{'，并确认往目标位走' if toward else ''}。"
                        f"提示第三次入场：二次加仓，可亏 50 USDT。"
                        f"官方止损仍为 {sug['official']}（公式未改）。"
                        f"第三次建议止损：{sug['suggested']}（{sug['basis']}）。"
                        f"仍优先等回踩，未回踩不追空。只通知不下单。"
                    )
                    ltf3 = _ltf_gate_retest(
                        x, node=LTF.NODE_SECOND_BREAK, confirm_close_ms=confirm_ms,
                        ep=last_ep, is_second_break=True,
                    )
                    cand3 = _apply_ltf_to_candidate(build_stage_candidate(
                        kind="stage_third_entry_hint", x=x,
                        stage="提示第三次入场（二次加仓，可亏50）",
                        entry_hint="第三次入场（二次加仓，可亏50）",
                        situation="反攻失败后二次破颈，提示第三次入场",
                        body=body, confirm_close_ms=confirm_ms,
                        extra_key=f"third|{last_ep.get('n')}|{last_ep.get('result_bar')}", push=True, stage_cash="50",
                    ), ltf3)
                    out.append(cand3)
                    ticket_state["third_suggested_stop"] = sug
                    if cand3.get("_push"):
                        third_hinted = True
                        ticket_state["third_entry_hinted"] = True


    # --- T-66 Item 4 / T-71: third entry via valid post-neck extreme break (3 hard standards + HTF/LTF) ---
    if (first_hinted or second_hinted) and not third_hinted and not no_more_entry and ticket_state.get("branch") != "B" and bars and bi >= 0:
        pnb = find_post_neck_extreme_break(x, bars, bi, cut_ms, ticket_state=ticket_state)
        _vbc_ms = int(ticket_state.get("valid_break_confirm_ms") or 0)
        if pnb is not None and (_vbc_ms <= 0 or int(pnb["confirm_close_ms"]) >= _vbc_ms):
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} 头肩顶做空 · 跌破离开颈线后的第一波前低："
                f"此前离开颈线创前低 {pnb['post_neck_extreme']:.12g}（{pnb['extreme_bar']}），"
                f"回抽后于 {pnb['break_bar']} 跌破该前低（收盘 {pnb['close']:.12g}，外延颈 {pnb['neck']:.12g}，"
                f"触发级别：{pnb['trigger_label']}，量比 {pnb['vol_ratio']:.2f}×MA20，"
                f"反向影线 {pnb['wick_ratio']*100:.1f}%，已走测幅 {pnb['moved_ratio']*100:.1f}% < 75%，"
                f"本笔单独 RR={pnb['rr_inc']:.2f} ≥ 1.0）。"
                f"提示第三次入场：二次加仓，可亏 50 USDT。官方止损仍为 {x['stop']}（公式未改）。"
                f"仍优先控制风险，未回踩不盲追。只通知不下单。"
            )
            cand_pnb = build_stage_candidate(
                kind="stage_third_entry_hint", x=x,
                stage="提示第三次入场（二次加仓，可亏50）",
                entry_hint="第三次入场（二次加仓，可亏50）",
                situation="跌破离开颈线后的第一波前低且满足3条硬标准(<0.75×H、RR≥1.0、实体放量无长影)，提示第三次入场",
                body=body, confirm_close_ms=pnb["confirm_close_ms"],
                extra_key=f"pnb|{pnb['break_bar']}", push=True, stage_cash="50",
            )
            out.append(cand_pnb)
            ticket_state["post_neck_extreme_break"] = pnb
            if cand_pnb.get("_push"):
                third_hinted = True
                ticket_state["third_entry_hinted"] = True

    # --- high-volume rising warning (any bar after break toward/above neck) ---
    if bars and bi >= 0 and vbase and not ticket_state.get("invalidated"):
        warned = set(ticket_state.get("hv_warn_bars") or [])
        for i in range(bi + 1, len(bars)):
            t, o, h, l, cl = _ohlc(bars[i])
            v = _vol(bars[i])
            if v is None or vbase <= 0:
                continue
            if v / vbase < VOL_HIGH_MULT:
                continue
            nk = neck_at(x, t)
            rising = cl > o and (h >= nk or cl > bars[i - 1][4])
            if not rising:
                continue
            bar_k = NRT.fmt(t)
            if bar_k in warned:
                continue
            cms = t + x["step"]
            if cms <= cut_ms:
                continue
            # t541: 一般重视；唯一特别警示留给「未到fib1.0且到右肩」
            _hv = high_vol_warn_copy("short")
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} 一般重视：{bar_k} {_hv['move']}"
                f"（{v/vbase:.2f}×近{VOL_BASE_N}根均量，对照非硬门）。"
                f"收盘 {cl}，外延颈 {nk:.12g}。这不是「未到fib1.0就打到右肩」那种唯一特别警示。"
                f"继续跟踪，反攻过程中不加仓。只通知不下单。"
            )
            out.append(build_stage_candidate(
                kind="stage_high_vol_up_warn", x=x,
                stage=_hv["stage"],
                entry_hint=_entry_hint_now(),
                situation=_hv["situation"],
                body=body, confirm_close_ms=cms,
                extra_key=bar_k, push=True,
            ))
            warned.add(bar_k)
            # only one new warn per run to avoid spam
            break
        ticket_state["hv_warn_bars"] = sorted(warned)[-30:]

    # --- time floor (from live entry) + pattern-span stall ---
    # 三栋 2026-12-03 & 2026-12-19 09:14 (t583u) & 12:11 (t591u):
    # 时间托底（15m8/1H4/4H3）与跨度滞留离场仅适用于用户已实际开仓并申报实盘仓位后（时钟从真实入场起算）；
    # 未申报实盘持仓的阶段跟踪绝不主动推送这两类建议离场通知。
    _has_live_pos = bool(ticket_state.get("has_live_position") or x.get("has_live_position"))
    if _has_live_pos and (first_hinted or second_hinted or third_hinted) and not ticket_state.get("time_exit_emitted") and bars:
        # time floor from real entry time (strictly subsequent closed bars only; cms <= entry_ms excluded)
        entry_ms = ticket_state.get("live_entry_ms") or ticket_state.get("first_entry_close_ms")
        n_need = TIME_FLOOR_BARS.get(x["tf"])
        if entry_ms and n_need:
            counted = 0
            last_cms = None
            for b in bars:
                t = b[0]
                cms = t + x["step"]
                if cms <= entry_ms:
                    continue
                counted += 1
                last_cms = cms
                if counted >= n_need and cms > cut_ms:
                    body = (
                        f"{x['exchange']} {x['symbol']} {x['tf']} 时间托底："
                        f"自第一次入场提示起已满 {n_need} 根，建议离场。"
                        f"既有规则：15m8/1H4/4H3。只通知，不替他平仓。"
                    )
                    out.append(build_stage_candidate(
                        kind="stage_time_floor_exit", x=x,
                        stage="建议离场（时间托底）",
                        entry_hint=_entry_hint_now(),
                        situation=f"时间托底到{n_need}根，建议离场",
                        body=body, confirm_close_ms=cms,
                        extra_key=f"tfloor|{n_need}|{NRT.fmt(t)}", push=True,
                    ))
                    ticket_state["time_exit_emitted"] = True
                    break

        if not ticket_state.get("time_exit_emitted"):
            span = pattern_span_bars(x)
            if span and bi >= 0:
                after = len(bars) - (bi + 1)
                look = min(5, span)
                if after >= span and sideways_near_neck(x, bars, look):
                    t, o, h, l, cl = _ohlc(bars[-1])
                    cms = t + x["step"]
                    if cms > cut_ms:
                        reached = bool(ticket_state.get("reached_fib10"))
                        stage = "部分止盈并建议离场（跨度滞留）" if reached else "建议离场（跨度滞留）"
                        body = (
                            f"{x['exchange']} {x['symbol']} {x['tf']} 形态跨度滞留："
                            f"破位后已走 {after} 根，头肩跨度约 {span} 根，近 {look} 根在颈线附近不上不下。"
                            f"{'已到过斐波那契1.0，建议部分止盈并离场。' if reached else '建议离场，不浪费时间。'}"
                            f"既有时间托底仍保留。只通知，不替他平仓。"
                        )
                        out.append(build_stage_candidate(
                            kind="stage_span_stall_exit", x=x,
                            stage=stage,
                            entry_hint=_entry_hint_now(),
                            situation=stage,
                            body=body, confirm_close_ms=cms,
                            extra_key=f"span|{span}|{NRT.fmt(t)}", push=True,
                        ))
                        ticket_state["time_exit_emitted"] = True

    if (r.get("final") and str(r["final"]).startswith("破位失效")
            and ticket_state.get("first_entry_hinted")
            and not ticket_state.get("neck_reclaim_confirmed")):
        # T-74: ignore an earlier pre-confirm single-bar dip when 3-bar confirmation
        # happened later and no subsequent bar closed back across the neckline.
        _fe_ms = ticket_state.get("first_entry_close_ms")
        _dip_after_fe = True
        if _fe_ms is not None and bars:
            _dip_after_fe = any(
                (int(b[0]) + int(x["step"]) > int(_fe_ms)) and (float(b[4]) >= neck_at(x, int(b[0])))
                for b in bars
            )
        if _dip_after_fe:
            # Rule 7: already-tracking tickets must not be arbitrarily cancelled/suppressed by invalidated
            ticket_state["retest_dip_observed"] = True

    # T-83 第二道防线：时间托底/跨度滞留离场只在已申报实盘时生成；在候选上标注实盘标记，
    # 供推送出口 notify_guard 识别（未带标记的离场候选在出口被拦截）。只加标注，不改触发条件。
    if _has_live_pos:
        for _c in out:
            if isinstance(_c, dict) and _c.get("kind") in ("stage_time_floor_exit", "stage_span_stall_exit"):
                _c["has_live_position"] = True
                for _s in _c.get("signals") or []:
                    if isinstance(_s, dict):
                        _s["has_live_position"] = True

    try:  # T-85/T-86：小周期回攻颈线/右肩全节点 + 盘中打穿右肩即时预警（只加通知，不改既有判定）
        _t85_nodes = _t85_ltf_retest_nodes(x, bars, cut_ms, ticket_state, out)
        _urgent = [c for c in _t85_nodes if isinstance(c, dict) and c.get("kind") == T86_INTRABAR_RS_KIND]
        _rest = [c for c in _t85_nodes if not (isinstance(c, dict) and c.get("kind") == T86_INTRABAR_RS_KIND)]
        if _urgent:
            out = _urgent + out
        out.extend(_rest)
    except Exception:
        pass
    if not x.get("_skip_initial_sizing"):
        return enrich_stage_candidates(x, bars, out)
    return out




# ---------------------------------------------------------------------------
# T-53: 倒头肩（做多）破颈后细分跟踪镜像。
# 把倒头肩价格上下翻转（pivot 反射），完整复用上面的做空头肩阶段判定，再把
# 结果翻回真实价格并把措辞镜像成做多。官方止损/TP/RR_MIN/未回踩不追/只通知不下单均不改。
# ---------------------------------------------------------------------------
import re as _re


def is_ihs_long(x: dict) -> bool:
    return _ticket_side(x) == "long" or str((x.get("row") or {}).get("pattern") or "") == "ihs"



# DOGS 15m IHS long: 12-18 23:45 was falsely marked as right-shoulder reject because the
# near-RS ratio used mirrored prices (~1). Clear only those false flags so a real later
# RS reject can still notify. The false notice key stays in emitted, so it is not re-sent.
DOGS_FALSE_RS_REJECT_EVENT = "intrabar|binance|DOGSUSDT|15m|long|1797588000000"


def _clear_false_dogs_rs_reject(x: dict, ticket_state: dict) -> None:
    eid = str(x.get("event_id") or x.get("source_event_id") or "")
    if eid != DOGS_FALSE_RS_REJECT_EVENT:
        return
    if ticket_state.get("false_rs_reject_cleared"):
        # 00:45 false rebreak (23:45 bar) was written after the first clear, without any real RS reject.
        if (
            not ticket_state.get("false_rebreak_cleared_v2")
            and not ticket_state.get("branch_b_rs_reject_i")
            and (ticket_state.get("branch_b_rebreak_vol_reference") or {}).get("bar") == "12-18 23:45"
        ):
            for f in ("branch_b_third_hinted", "third_entry_hinted", "branch_b_rebreak_i",
                      "branch_b_rebreak_vol_reference"):
                ticket_state.pop(f, None)
            ticket_state["false_rebreak_cleared"] = True
            ticket_state["false_rebreak_cleared_v2"] = True
        return
    if ticket_state.get("rs_reject_bar") != "12-18 23:45":
        return
    for f in ("rs_reject_bar", "branch_b_second_hinted", "branch_b_rs_reject_i",
              "branch_b_rs_reject_close_ms", "second_entry_hinted",
              "branch_b_suggested_stop", "branch_b_second_suggested_stop"):
        ticket_state.pop(f, None)
    # The 00:18 rebreak (12-19 00:00) was judged from the false reject index; clear it too so a
    # real later rebreak can still notify. Emitted keys stay, so neither false notice is re-sent.
    if (ticket_state.get("branch_b_rebreak_vol_reference") or {}).get("bar") == "12-19 00:00" \
            or ticket_state.get("branch_b_rebreak_i") is not None:
        for f in ("branch_b_third_hinted", "third_entry_hinted", "branch_b_rebreak_i",
                  "branch_b_rebreak_vol_reference"):
            ticket_state.pop(f, None)
        ticket_state["false_rebreak_cleared"] = True
    ticket_state["false_rs_reject_cleared"] = True


def _mirror_bars(bars: list, P: float) -> list:
    out = []
    for b in bars or []:
        nb = [b[0], P - float(b[1]), P - float(b[3]), P - float(b[2]), P - float(b[4])]
        if len(b) > 5:
            nb.extend(b[5:])
        out.append(nb)
    return out


def _mirror_x(x: dict, P: float) -> dict:
    m = dict(x)
    m["_mirrored"] = True
    for k in ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs"):
        if m.get(k) is not None:
            m[k] = P - float(m[k])
    fib = m.get("fib_ext")
    if isinstance(fib, dict):
        m["fib_ext"] = {k: (P - float(v) if v is not None else None) for k, v in fib.items()}
    for lk in ("_ltf_bars", "_ltf_extreme_bars"):
        if isinstance(m.get(lk), list):
            m[lk] = _mirror_bars(m[lk], P)
    if isinstance(m.get("_ltf_forming_bar"), (list, tuple)) and len(m["_ltf_forming_bar"]) >= 5:
        m["_ltf_forming_bar"] = _mirror_bars([m["_ltf_forming_bar"]], P)[0]
    if m.get("_live_ticker_price") is not None:
        m["_live_ticker_price"] = P - float(m["_live_ticker_price"])
    return m


def _pivot_for(x: dict, bars: list) -> float:
    vals = []
    for b in bars or []:
        vals.extend(float(v) for v in b[1:5])
    for k in ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs", "_live_ticker_price"):
        if x.get(k) is not None:
            vals.append(float(x[k]))
    if isinstance(x.get("_ltf_forming_bar"), (list, tuple)) and len(x["_ltf_forming_bar"]) >= 5:
        vals.extend(float(v) for v in x["_ltf_forming_bar"][1:5])
    hi = max(vals) if vals else 1.0
    return 2.0 * hi + 1.0


_LONG_PHRASES = [
    # candle annotations (mirror of bearish patterns)
    ("看跌吞没", "看涨吞没"),
    ("乌云盖顶", "曙光初现"),
    ("十字黄昏星", "十字启明星"),
    ("黄昏星", "启明星"),
    ("射击之星", "倒锤头"),
    ("三只乌鸦", "红三兵"),
    ("看跌确认", "看涨确认"),
    # classify detail strings (mirrored geometry)
    ("离开颈线后反弹最高", "离开颈线后回落最低"),
    ("仍低于外延颈", "仍高于外延颈"),
    ("从反高点回落", "从回落低点拉起"),
    ("先在", "先在"),
    ("整根回到颈下", "整根回到颈上"),
    ("收盘回到颈下", "收盘回到颈上"),
    ("（高 ", "（低 "),
    (" < 外延颈", " > 外延颈"),
    ("回攻段最高", "回攻段最低"),
    ("触及段最高", "触及段最低"),
    ("距回攻最高", "距回攻最低"),
    ("距触及最高", "距触及最低"),
    ("仅上影触及", "仅下影触及"),
    ("最高 ", "最低 "),
    ("触及官方止损", "触及官方止损"),
    ("站上右肩高", "跌破右肩低"),
    ("影线到过右肩但未收盘站上", "影线到过右肩但未收盘跌破"),
    ("随后整根回到颈下", "随后整根回到颈上"),
    ("回到外延颈上方", "回到外延颈下方"),
    # pattern / direction
    ("头肩顶做空", "倒头肩做多"),
    ("追空", "追多"),
    ("连续 3 根收盘在颈下", "连续 3 根收盘在颈上"),
    ("连续3根收盘在颈下", "连续3根收盘在颈上"),
    ("收盘仍不低于官方入场", "收盘仍不高于官方入场"),
    (" < 官方入场 ", " > 官方入场 "),
    ("收盘在颈下", "收盘在颈上"),
    ("在颈下站稳", "在颈上站稳"),  # T-87
    ("确认有效跌破", "确认有效突破"),  # T-87
    ("站上右肩", "跌破右肩"),
    ("右肩高", "右肩低"),
    ("收到右肩", "跌到右肩"),
    ("回到颈下", "回到颈上"),
    ("站上颈线", "跌破颈线"),
    ("收盘站上", "收盘跌破"),
    ("没到颈线就下来", "没到颈线就上去"),
    ("到了颈线再下来", "到了颈线再上去"),
    ("薄弱回落", "薄弱拉起"),
    ("触及后回落", "触及后拉起"),
    ("回攻后回落", "回攻后拉起"),
    ("回攻回落", "回攻拉起"),
    ("无回落确认", "无拉起确认"),
    ("回落确认", "拉起确认"),
    ("继续抬高、未再落下", "持续走低、未再回升"),
    ("持续抬高不回落", "持续走低不回升"),
    ("上升且成交量特别大", "下降且成交量特别大"),
    ("量能偏高的上升警示", "量能偏高的下降警示"),
    ("放量上升", "放量下降"),
    ("上升推动浪", "下降推动浪"),
    ("反弹", "回落"),
    ("确认棒收阴", "确认棒收阳"),
    ("确认棒收盘低于前收", "确认棒收盘高于前收"),
    ("确认棒仍向上", "确认棒仍向下"),
    ("低周期共振理由", "低周期共振理由"),
    ("低周期未共振（拦截不推送）", "低周期未共振（拦截不推送）"),
    ("长上影受阻", "长下影受阻"),
    ("顶分型跌破前低", "底分型突破前高"),
    ("连续实体阴线压制", "连续实体阳线拉升"),
    ("MACD柱翻绿/死叉（柱由正转负）", "MACD柱翻红/金叉（柱由负转正）"),
    ("MACD柱翻绿/死叉", "MACD柱翻红/金叉"),
    ("MACD柱连续缩短", "MACD柱连续伸长"),
    ("不追空", "不追多"),
    ("已离开，不追市价", "已离开，不追市价"),
    ("贴颈可入", "贴颈可入"),
    ("空间近尽，慎挂/放弃", "空间近尽，慎挂/放弃"),
    ("已兑现放弃", "已兑现放弃"),
    ("弱形慎试", "弱形慎试"),
    ("同批相关簇", "同批相关簇"),
    ("首次回踩入场时机", "首次回踩入场时机"),
    ("RSI高位回落", "RSI低位回升"),
    ("RSI显著回落", "RSI显著回升"),
    ("RSI顶背离迹象", "RSI底背离迹象"),
    ("触及/微刺右肩边受阻", "触及/微刺右肩边受阻"),
    ("最低 ", "最高 "),
    ("段内最高", "段内最低"),
    ("上方 0.5×ATR", "下方 0.5×ATR"),
    ("回攻最高价上方", "回攻最低价下方"),
    ("回攻高点+缓冲不低于右肩止损", "回攻低点−缓冲不高于右肩止损"),
    ("连续 3 根收盘站稳颈线上方", "连续 3 根收盘站稳颈线下方"),
    ("价格已回到颈线上方", "价格已回到颈线下方"),
    ("连续3根收盘站稳颈线上方", "连续3根收盘站稳颈线下方"),
    ("发出持仓风险警告", "发出持仓风险警告"),
    ("反攻右肩失败", "回探右肩失败"),
    ("反攻右肩区域", "回探右肩区域"),
    ("收盘未站上右肩、未触及官方止损", "收盘未跌破右肩、未触及官方止损"),
    ("本条不作新开单/加仓提示", "本条不作新开单/加仓提示"),
    ("接近右肩区域受阻", "接近右肩区域受阻"),
    ("持仓风险警告", "持仓风险警告"),
    ("单根站上仅记录", "单根跌破仅记录"),
    ("再次收盘跌破颈线", "再次收盘站上颈线"),
    # T-62 / T-63 quant & five-wave impulse mirror phrases
    ("小级别头肩顶", "小级别倒头肩"),
    ("小级别五浪顶", "小级别五浪底"),
    ("五浪冲高动能衰减", "五浪杀跌动能衰减"),
    ("已跌破W4低", "已突破W4高"),
    ("低周期五浪上涨推动", "低周期五浪下跌推动"),
    ("小双顶破颈 跌破两顶间低点", "小双底破颈 突破两底间高点"),
    ("跌破反攻段前低", "突破回探段前高"),
    ("RSI超买回落", "RSI超卖回升"),
    ("RSI顶背离", "RSI底背离"),
    ("跌破EMA9", "站上EMA9"),
    ("跌破EMA21", "站上EMA21"),
    ("本周期MACD柱空头", "本周期MACD柱多头"),
    ("未在空头区", "未在多头区"),
    ("MACD空头延续", "MACD多头延续"),
    ("反攻缩量", "回探缩量"),
    ("转弱放量", "转强放量"),
    ("空头动能", "多头动能"),
    ("向下跌破", "向上突破"),
    ("反攻右肩失败后二次破颈", "回探右肩失败后二次突破颈线"),
    ("回攻右肩失败后，第二次跌破颈线", "回攻右肩失败后，第二次突破颈线"),
    ("第二次跌破颈线", "第二次突破颈线"),
    ("小周期连续三根收盘跌破颈线", "小周期连续三根收盘突破颈线"),
    ("大周期首次跌破颈线", "大周期首次突破颈线"),
    ("已跌破前低", "已突破前高"),
    ("并二次破颈", "并二次突破颈线"),
    ("二次破颈", "二次突破颈线"),
    ("影线回攻颈线失败（触及后回落）", "影线回攻颈线失败（触及后回升）"),
    ("影线触及回落", "影线触及回升"),
]

_NUM_RE = _re.compile(r"(?<![\d.:\-])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\d:])")


def _unmirror_numbers(text: str, P: float, known: list[float]) -> str:
    """Replace mirrored prices in text with real prices (real = P - mirrored)."""
    if not text:
        return text

    def rep(mo):
        tok = mo.group(0)
        try:
            v = float(tok)
        except ValueError:
            return tok
        # tolerance from printed precision
        mant, _, exp = tok.lower().partition("e")
        if "." in mant:
            dec = len(mant.split(".")[1])
            tol = 0.5 * 10 ** (-dec) + 1e-12
        else:
            tol = 0.5 + 1e-12 if exp else 1e-9
        if exp:
            # scientific notation (tiny prices like 2.139e-05): scale tolerance by exponent,
            # otherwise tol (~5e-4) swallows every known price and the first one wins.
            tol = 0.5 * 10 ** (-dec if "." in mant else 0) * 10 ** int(exp) + 1e-18
        for kv in known:
            # Relative tolerance on the REAL price |P-kv|: mirrored kv is about 1,
            # so abs(kv)*1e-7 (~1e-7) spans many ticks of tiny prices (DOGS ~2e-5).
            if abs(v - kv) <= max(tol, abs(P - kv) * 1e-7):
                return f"{float(f'{P - v:.10g}'):.10g}"
        return tok
    return _NUM_RE.sub(rep, text)


def _known_mirror_prices(mx: dict, mbars: list, ticket_state_m: dict) -> list[float]:
    ks = set()
    for b in mbars or []:
        ks.update(float(v) for v in b[1:5])
    for k in ("y1", "y2", "stop", "entry", "tp1", "tp2", "rs"):
        if mx.get(k) is not None:
            ks.add(float(mx[k]))
    for b in mbars or []:
        ks.add(neck_at(mx, b[0]))
    fib = mx.get("fib_ext") or {}
    for v in fib.values():
        if v is not None:
            ks.add(float(v))
    for _sk in ("third_suggested_stop", "branch_b_suggested_stop", "branch_b_second_suggested_stop"):
        sug = ticket_state_m.get(_sk)
        if isinstance(sug, dict):
            for k in ("suggested", "official", "retest_high"):
                if sug.get(k) is not None:
                    ks.add(float(sug[k]))
    if ticket_state_m.get("last_fail_high") is not None:
        try:
            ks.add(float(ticket_state_m["last_fail_high"]))
        except (TypeError, ValueError):
            pass
    if ticket_state_m.get("post_neck_extreme") is not None:
        try:
            ks.add(float(ticket_state_m["post_neck_extreme"]))
        except (TypeError, ValueError):
            pass
    for lk in ("_ltf_bars", "_ltf_extreme_bars", "_fetched_ltf_bars"):
        if isinstance(mx.get(lk), list):
            for b in mx[lk]:
                ks.update(float(v) for v in b[1:5])
                ks.add(neck_at(mx, b[0]))
    if isinstance(mx.get("_ltf_forming_bar"), (list, tuple)) and len(mx["_ltf_forming_bar"]) >= 5:
        ks.update(float(v) for v in mx["_ltf_forming_bar"][1:5])
    if mx.get("_live_ticker_price") is not None:
        try:
            ks.add(float(mx["_live_ticker_price"]))
        except (TypeError, ValueError):
            pass
    for pv in (mx.get("_fetched_live_prices") or []):
        try:
            ks.add(float(pv))
        except (TypeError, ValueError):
            pass
    for bk in ("post_neck_extreme_break", "branch_b_fourth_break"):
        bd = ticket_state_m.get(bk)
        if isinstance(bd, dict):
            for pk in ("post_neck_extreme", "close", "low", "neck"):
                if bd.get(pk) is not None:
                    try:
                        ks.add(float(bd[pk]))
                    except (TypeError, ValueError):
                        pass
    w1m = ticket_state_m.get("wave1_fib618")
    if isinstance(w1m, dict):
        for pk in ("rs_extreme", "wave1_extreme", "entry_618", "entry_50", "entry_382"):
            if w1m.get(pk) is not None:
                try:
                    ks.add(float(w1m[pk]))
                except (TypeError, ValueError):
                    pass
    return sorted(ks)


_LONG_MAP = {a: b for a, b in _LONG_PHRASES if a}
_LONG_RE = _re.compile("|".join(_re.escape(a) for a in sorted(_LONG_MAP, key=len, reverse=True)))


_T66_LONG_PHRASES = (
    ("跌破离开颈线后的第一波前低", "突破离开颈线后的第一波前高"),
    ("跌破离开颈线前低", "突破离开颈线前高"),
    ("此前离开颈线创前低", "此前离开颈线创前高"),
    ("跌破该前低", "突破该前高"),
    ("回抽后于", "回踩后于"),
    ("分支B跌破前低", "分支B突破前高"),
    ("跌破离开颈线前低", "突破离开颈线前高"),
    ("对应周期收盘站破右肩", "对应周期收盘跌破右肩"),
    ("反攻颈线成功", "回探颈线成功"),
    ("反攻颈线失败", "回探颈线失败"),
)

def _long_text(text: str) -> str:
    for a, b in _T66_LONG_PHRASES:
        text = text.replace(a, b)
    """Single left-to-right pass so mirrored words are not flipped back."""
    return _LONG_RE.sub(lambda m: _LONG_MAP[m.group(0)], text)


def ihs_fib_ext(x_or_row: dict) -> dict | None:
    """Mirror fib extension for 倒头肩: RS_low + k*(right_neck_high - head_low)."""
    r = x_or_row.get("row") if isinstance(x_or_row.get("row"), dict) else x_or_row
    head = r.get("head_low")
    rn = r.get("y2")
    rs = r.get("rs_low")
    try:
        head, rn, rs = float(head), float(rn), float(rs)
    except (TypeError, ValueError):
        return None
    span = rn - head
    if not span > 0:
        return None
    return {name: rs + k * span for name, k in (("1.0", 1.0), ("1.272", 1.272), ("1.618", 1.618), ("2.0", 2.0))}


def _align_candidate_prices_to_ticket(cand: dict, x: dict, ticket_state: dict | None = None) -> dict:
    """Force candidate and signal price fields to match the unmirrored ticket single source of truth.

    Prevents mirrored IHS-long prices (P - v, e.g. 1.06987/1.0728/1.0652 for STRK)
    from leaking out of _evaluate_ticket_short(mx, ...) into webhook/Telegram payloads.
    """
    if not isinstance(cand, dict) or not isinstance(x, dict):
        return cand
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    entry = x.get("entry")
    if entry is None:
        entry = row.get("official_entry") if row.get("official_entry") is not None else row.get("entry")
    stop = x.get("stop")
    if stop is None:
        stop = row.get("stop") if row.get("stop") is not None else row.get("official_stop")
    tp1 = x.get("tp1")
    if tp1 is None:
        tp1 = x.get("target_1h") if x.get("target_1h") is not None else (row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
    tp2 = x.get("tp2")
    if tp2 is None:
        tp2 = x.get("target_15h") if x.get("target_15h") is not None else (row.get("target_15h") if row.get("target_15h") is not None else row.get("tp2"))
    neck = x.get("neck") if x.get("neck") is not None else entry
    w1 = ticket_state.get("wave1_fib618") if isinstance(ticket_state, dict) else None
    w1_ok = isinstance(w1, dict) and (not is_ihs_long(x) or bool(w1.get("_unmirrored")))

    def _patch_top(d: dict) -> None:
        if entry is not None:
            for k in ("official_entry", "entry"):
                if k in d:
                    d[k] = entry
        if stop is not None:
            for k in ("stop", "official_stop"):
                if k in d:
                    d[k] = stop
        if tp1 is not None:
            for k in ("target_1h", "tp1", "official_tp"):
                if k in d:
                    d[k] = tp1
        if tp2 is not None:
            for k in ("target_15h", "tp2"):
                if k in d:
                    d[k] = tp2
        if neck is not None and "neck" in d:
            d["neck"] = neck

    _patch_top(cand)
    for s in cand.get("signals") or []:
        if not isinstance(s, dict):
            continue
        if entry is not None:
            s["official_entry"] = entry
            s["entry"] = entry
        if stop is not None:
            s["stop"] = stop
            s["official_stop"] = stop
        if tp1 is not None:
            s["target_1h"] = tp1
            s["tp1"] = tp1
            if "official_tp" in s:
                s["official_tp"] = tp1
        if tp2 is not None:
            s["target_15h"] = tp2
            s["tp2"] = tp2
        if neck is not None:
            s["neck"] = neck
        if w1_ok:
            if w1.get("entry_618") is not None:
                s["wave1_fib618_entry"] = w1.get("entry_618")
            if w1.get("entry_50") is not None:
                s["wave1_fib50_entry"] = w1.get("entry_50")
            if w1.get("entry_382") is not None:
                s["wave1_fib382_entry"] = w1.get("entry_382")
            s["wave1_fib618_meta"] = {k: v for k, v in w1.items() if k != "_unmirrored"}
    return cand


def evaluate_ihs_long_ticket(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    x = _ensure_fib_ext(x)
    """Mirror-evaluate a 倒头肩做多 ticket with the short-side stage logic."""
    x = dict(x)
    if x.get("tp1") is None:
        _r = x.get("row") if isinstance(x.get("row"), dict) else {}
        _tp1 = x.get("target_1h") if x.get("target_1h") is not None else (_r.get("target_1h") if _r.get("target_1h") is not None else _r.get("tp1"))
        if _tp1 is not None:
            x["tp1"] = _tp1
    if not x.get("fib_ext"):
        fib = ihs_fib_ext(x)
        if fib:
            x["fib_ext"] = fib
            x["fib_ext_source"] = "computed_mirror"
    if x.get("rs_low") is not None:
        x["rs"] = float(x["rs_low"])
    elif bars:
        for b in bars:
            if b[0] == x["rs_t"]:
                x["rs"] = float(b[3])
                break
    if x.get("rs") is None:
        x["rs"] = float(x["stop"])
    _clear_false_dogs_rs_reject(x, ticket_state)
    P = _pivot_for(x, bars)
    mbars = _mirror_bars(bars, P)
    mx = _mirror_x(x, P)
    # mirrored ticket uses mirrored rs (right shoulder LOW reflected = high in mirror)
    mx = dict(mx)
    mx["_ltf_mirror_pivot"] = P
    mx["_skip_initial_sizing"] = True
    mx["_fetched_ltf_bars"] = []
    if ticket_state.get("last_fail_low") is not None and ticket_state.get("last_fail_high") is None:
        try:
            ticket_state["last_fail_high"] = P - float(ticket_state["last_fail_low"])
        except (TypeError, ValueError):
            pass
    if ticket_state.get("post_neck_extreme") is not None:
        try:
            ticket_state["post_neck_extreme"] = P - float(ticket_state["post_neck_extreme"])
        except (TypeError, ValueError):
            pass
    _w1_in = ticket_state.get("wave1_fib618")
    if isinstance(_w1_in, dict) and _w1_in.get("_unmirrored"):
        _mw1 = dict(_w1_in)
        for _pk in ("rs_extreme", "wave1_extreme", "entry_618", "entry_50", "entry_382"):
            if _mw1.get(_pk) is not None:
                try:
                    _mw1[_pk] = P - float(_mw1[_pk])
                except (TypeError, ValueError):
                    pass
        _mw1.pop("_unmirrored", None)
        ticket_state["wave1_fib618"] = _mw1
    _pre_dicts = {
        k: ticket_state.get(k)
        for k in ("post_neck_extreme_break", "branch_b_fourth_break",
                  "third_suggested_stop", "branch_b_suggested_stop", "branch_b_second_suggested_stop")
    }
    cands = _evaluate_ticket_short(mx, mbars, cut_ms, ticket_state)
    known = _known_mirror_prices(mx, mbars, ticket_state)
    # unmirror persisted price fields (idempotent across repeated evaluations)
    if ticket_state.get("last_fail_high") is not None:
        try:
            ticket_state["last_fail_low"] = P - float(ticket_state.pop("last_fail_high"))
        except (TypeError, ValueError):
            pass
    if ticket_state.get("post_neck_extreme") is not None:
        try:
            ticket_state["post_neck_extreme"] = P - float(ticket_state["post_neck_extreme"])
        except (TypeError, ValueError):
            pass
    _w1 = ticket_state.get("wave1_fib618")
    if isinstance(_w1, dict) and not _w1.get("_unmirrored"):
        _uw1 = dict(_w1)
        for _pk in ("rs_extreme", "wave1_extreme", "entry_618", "entry_50", "entry_382"):
            if _uw1.get(_pk) is not None:
                try:
                    _uw1[_pk] = P - float(_uw1[_pk])
                except (TypeError, ValueError):
                    pass
        _uw1["_unmirrored"] = True
        ticket_state["wave1_fib618"] = _uw1
    for _bk in ("post_neck_extreme_break", "branch_b_fourth_break"):
        _bd = ticket_state.get(_bk)
        if isinstance(_bd, dict) and _bd is not _pre_dicts.get(_bk):
            _ubd = dict(_bd)
            for _pk in ("post_neck_extreme", "close", "low", "neck"):
                if _ubd.get(_pk) is not None:
                    try:
                        _ubd[_pk] = P - float(_ubd[_pk])
                    except (TypeError, ValueError):
                        pass
            ticket_state[_bk] = _ubd
    for _sk in ("third_suggested_stop", "branch_b_suggested_stop", "branch_b_second_suggested_stop"):
        sug = ticket_state.get(_sk)
        if isinstance(sug, dict) and sug is not _pre_dicts.get(_sk):
            _usug = {
                k: (P - float(v) if k in ("suggested", "official", "retest_high") and v is not None else v)
                for k, v in sug.items()
            }
            if "retest_high" in _usug:
                _usug["retest_low"] = _usug.pop("retest_high")
            ticket_state[_sk] = _usug
    out = []
    for c in cands:
        c = dict(c)
        sigs = []
        for s in c.get("signals") or []:
            s = dict(s)
            t = _long_text(_unmirror_numbers(s.get("text") or "", P, known))
            s["text"] = t
            s["side"] = "long"
            s["pattern"] = "ihs"
            for _fk in ("status", "stage", "situation", "entry_hint"):
                if s.get(_fk):
                    s[_fk] = _long_text(str(s.get(_fk)))
            sigs.append(s)
        c["signals"] = sigs
        c["text"] = _long_text(_unmirror_numbers(c.get("text") or "", P, known))
        if c.get("kind") == "stage_high_vol_up_warn":
            _hv_long = high_vol_warn_copy("long")
            for _blob in [c] + [s for s in (c.get("signals") or []) if isinstance(s, dict)]:
                _txt = str(_blob.get("text") or "")
                if "上升警示" in _txt or "放量上升" in _txt or "上升且成交量特别大" in _txt:
                    _txt = (
                        _txt.replace("量能偏高的上升警示", _hv_long["stage"])
                        .replace("放量上升", "放量下降")
                        .replace("上升且成交量特别大", _hv_long["move"])
                    )
                    _blob["text"] = _txt
                if _blob.get("status") and "上升警示" in str(_blob.get("status")):
                    _blob["status"] = _hv_long["stage"]
        _align_candidate_prices_to_ticket(c, x, ticket_state)
        cash = _STAGE_CASH_BY_KIND.get(c.get("kind"))
        if cash:
            # T-98 统一口径（多空镜像）：主仓位/安全杠杆一律按官方入场核算，0.618仅括号附注
            c = _replace_size_block(c, x, cash)
        out.append(c)
    return enrich_stage_candidates(x, bars, out)


_TRAILING_SECTION_MARKS = (
    "\n低周期共振理由",
    "\n低周期未共振",
    "\n入场量化依据",
    "\n第一次入场量化",
    "\n【T-62",
    "\n【T-63",
    "\n四价位参考",
    "\n小级别(",
)


def _replace_sizing_preserving_tail(text: str, block: str, marks: tuple[str, ...]) -> str:
    """Replace only the sizing block, preserving any trailing LTF/quant evidence appended after it."""
    idx = -1
    for m in marks:
        i = text.find(m)
        if i >= 0 and (idx < 0 or i < idx):
            idx = i
    if idx < 0:
        return text.rstrip() + "\n" + block
    tail_idx = -1
    for tm in _TRAILING_SECTION_MARKS:
        j = text.find(tm, idx + 1)
        if j >= 0 and (tail_idx < 0 or j < tail_idx):
            tail_idx = j
    tail = text[tail_idx:] if tail_idx >= 0 else ""
    return text[:idx].rstrip() + "\n" + block.rstrip() + tail


def _replace_size_block(c: dict, x_real: dict, cash: str) -> dict:
    """Sizing must use real long prices/side, not mirrored ones."""
    block = format_size_block(dict(x_real, side="long"), cash)

    def fix(t: str) -> str:
        if not any(m in t for m in _BLOCK_MARKS):
            return t
        return _replace_sizing_preserving_tail(t, block, _BLOCK_MARKS)
    c["text"] = fix(c.get("text") or "")
    for s in c.get("signals") or []:
        s["text"] = fix(s.get("text") or "")
    return c


# --------------------------------------------------------------------------- T-70
MA_LTF_MAP = {"15m": "5m", "1h": "15m", "4h": "1h"}


def _ema_series(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = v * k + ema * (1.0 - k)
    return ema


def compute_ma_indicators(bars: list) -> dict | None:
    """Compute BB20 (20-SMA), EMA10, EMA5 from completed OHLCV bars [ts,o,h,l,c,vol]."""
    if not bars or len(bars) < 5:
        return None
    try:
        import ltf_indicator_guard as _LIG
        bars = _LIG.normalize_bars(bars)
    except Exception:
        bars = sorted((b for b in bars if b), key=lambda r: int(r[0]))
    closes: list[float] = []
    for b in bars:
        try:
            closes.append(float(b[4]))
        except (TypeError, ValueError, IndexError):
            continue
    if len(closes) < 5:
        return None
    price = closes[-1]
    ema5 = _ema_series(closes, 5)
    ema10 = _ema_series(closes, 10) if len(closes) >= 10 else None
    bb20 = (sum(closes[-20:]) / 20.0) if len(closes) >= 20 else None
    try:
        import ltf_indicator_guard as _LIG
        ema5 = _LIG.guard_ema(ema5, price, name="EMA5")
        ema10 = _LIG.guard_ema(ema10, price, name="EMA10")
        bb20 = _LIG.guard_ema(bb20, price, name="BB20")
    except Exception:
        pass
    return {"price": price, "ema5": ema5, "ema10": ema10, "bb20": bb20, "n_bars": len(closes)}


def format_ltf_ma_evidence(
    x: dict,
    *,
    ltf_bars: list | None = None,
    end_ms: int | None = None,
    side: str | None = None,
    fetch_fn=None,
) -> str:
    """Build one-line small-timeframe BB20/EMA10/EMA5 text evidence (no chart lines, no hard gate)."""
    import os
    tf = str(x.get("tf") or "15m").lower()
    ltf = MA_LTF_MAP.get(tf, "5m")
    sd = side or _ticket_side(x)
    bars_use = ltf_bars if ltf_bars is not None else x.get("_ltf_ma_bars")
    if bars_use is None:
        if x.get("_disable_ltf_ma_fetch"):
            return ""
        if os.environ.get("PYTEST_CURRENT_TEST") and x.get("_ltf_ma_force") is not True and fetch_fn is None:
            return ""
        try:
            fn = fetch_fn or LTF.fetch_ltf_bars
            bars_use = fn(
                x.get("exchange") or "binance",
                x.get("symbol") or "",
                ltf,
                int(end_ms or time.time() * 1000),
                limit=40,
                timeout_s=4.0,
            )
        except Exception:
            return ""
    ind = compute_ma_indicators(bars_use or [])
    if not ind:
        return ""
    px = ind["price"]
    e5, e10, b20 = ind["ema5"], ind["ema10"], ind["bb20"]
    vals = [v for v in (e5, e10, b20) if v is not None]
    if sd == "long":
        if vals and all(px >= v for v in vals):
            note = "站上EMA5/EMA10/BB20均线共振"
        elif vals and all(px < v for v in vals):
            note = "位于均线下方（回踩/反攻承压测试中）"
        else:
            note = "测试EMA10/BB20中轨附近"
    else:
        if vals and all(px <= v for v in vals):
            note = "位于EMA5/EMA10/BB20均线下方共振"
        elif vals and all(px > v for v in vals):
            note = "站上均线上方（反攻承压测试中）"
        else:
            note = "测试EMA10/BB20中轨附近"
    candle_tag = ""
    try:
        if bars_use and len(bars_use) >= 2:
            _t, _o, _h, _l, _cl = _ohlc(bars_use[-1])
            _rng = max(_h - _l, 1e-12)
            _body = abs(_cl - _o)
            _upper = _h - max(_o, _cl)
            _lower = min(_o, _cl) - _l
            if side == "long":
                if _cl > _o and _body >= _rng * 0.5:
                    candle_tag = "｜小级别K线：实体阳线走强"
                elif _lower >= _rng * 0.45:
                    candle_tag = "｜小级别K线：下影承接"
                elif _upper >= _rng * 0.45:
                    candle_tag = "｜小级别K线：上影承压"
            else:
                if _cl < _o and _body >= _rng * 0.5:
                    candle_tag = "｜小级别K线：实体阴线走弱"
                elif _upper >= _rng * 0.45:
                    candle_tag = "｜小级别K线：上影受阻"
                elif _lower >= _rng * 0.45:
                    candle_tag = "｜小级别K线：下影承接"
    except Exception:
        candle_tag = ""
    return (
        f"小级别({ltf})均线佐证：现价 {_fp(px)}｜EMA5 {_fp(e5)} / EMA10 {_fp(e10)} / "
        f"BB20中轨 {_fp(b20)}（{note}{candle_tag}，仅作入场/加仓/止盈止损参考，不改官方硬门）"
    )


def score100_webhook_line(x: dict) -> str:
    """Canonical stage score line. Missing components print as em-dash, never omit."""
    try:
        import symmetry_select_and_score100 as S100
        S100.apply_recovered_scores(x)
        row = x.get("row") if isinstance(x.get("row"), dict) else {}
        if row:
            S100.apply_recovered_scores(row)
        line = S100.notification_score_line(x, prefix=True) or S100.notification_score_line(row, prefix=True)
        if line and "/40" not in str(line).replace("40/100", "").replace("40/60", ""):
            return line
    except Exception:  # noqa: BLE001
        pass
    return "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"


def insert_score100_line(text: str, score_line: str) -> str:
    """Keep the 100-score line near the front so a tail truncation cannot drop it."""
    text = text or ""
    score_line = (score_line or "").strip()
    if not score_line:
        return text
    try:
        import symmetry_select_and_score100 as _S100
        if _S100.text_has_canonical_score(text):
            return text
    except Exception:  # noqa: BLE001
        if score_line in text or "100分评分" in text:
            return text
    if score_line in text:
        return text
    lines = text.split("\n")
    if lines:
        lines.insert(1 if lines[0].startswith("概要：") else 0, score_line)
        return "\n".join(lines)
    return score_line


def format_four_prices_block(
    x: dict,
    *,
    ref_price: float | None = None,
    kind: str = "",
    side: str | None = None,
) -> str:
    """Ensure every stage notification explicitly lists 入场价 / 离场价 / 止损价 / 止盈价 (+加仓档位说明)."""
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    entry = x.get("entry") if x.get("entry") is not None else row.get("official_entry", row.get("entry"))
    stop = x.get("stop") if x.get("stop") is not None else row.get("stop")
    tp1 = x.get("tp1") if x.get("tp1") is not None else row.get("target_1h")
    tp2 = x.get("tp2") if x.get("tp2") is not None else row.get("target_15h")
    if tp2 is None and entry is not None and tp1 is not None:
        try:
            tp2 = float(entry) + 1.5 * (float(tp1) - float(entry))
        except (TypeError, ValueError):
            tp2 = None
    rs = x.get("rs")
    if rs is None:
        rs = row.get("rs_low") if (side or _ticket_side(x)) == "long" else row.get("rs_high")
    if ref_price is not None and entry is not None and abs(float(ref_price) - float(entry)) > max(abs(float(entry)) * 1e-5, 1e-9):
        entry_s = f"官方 {_fp(entry)} / 当前参考 {_fp(ref_price)}"
    else:
        entry_s = _fp(entry if entry is not None else ref_price)
    if kind.endswith("_exit"):
        exit_s = f"建议离场参考 {_fp(ref_price if ref_price is not None else rs)}（右肩防线 {_fp(rs)}）"
    else:
        exit_s = f"失效离场参考 右肩防线 {_fp(rs)} / 官方止损 {_fp(stop)}"
    tp_s = f"TP1 {_fp(tp1)} / TP2 {_fp(tp2)}" if tp2 is not None else f"TP1 {_fp(tp1)}"
    line = (
        f"四价位参考：入场价 {entry_s}｜离场价 {exit_s}｜"
        f"止损价 {_fp(stop)}（官方止损，不拆止损）｜止盈价 {tp_s}"
    )
    _w1_meta = x.get("wave1_fib618") if isinstance(x.get("wave1_fib618"), dict) else (
        row.get("wave1_fib618_meta") if isinstance(row.get("wave1_fib618_meta"), dict) else None
    )
    _e382 = (_w1_meta.get("entry_382") if _w1_meta else None) or x.get("wave1_fib382_entry") or row.get("wave1_fib382_entry")
    _e50 = (_w1_meta.get("entry_50") if _w1_meta else None) or x.get("wave1_fib50_entry") or row.get("wave1_fib50_entry")
    _e618 = (_w1_meta.get("entry_618") if _w1_meta else None) or x.get("wave1_fib618_entry") or row.get("wave1_fib618_entry")
    if _e50 is not None and _e618 is not None and wave1_display_confirmed(_w1_meta):
        fib_bits = []
        if _e382 is not None:
            fib_bits.append(f"0.382={_fp(_e382)}")
        fib_bits.append(f"0.50={_fp(_e50)}")
        fib_bits.append(f"0.618={_fp(_e618)}")
        line += "｜分批限价参考 " + " / ".join(fib_bits)
    elif _e50 is not None or _e618 is not None or _w1_meta is not None:
        line += f"｜分批限价参考 0.50/0.618：{PENDING_EXTREME_TEXT}"
    add_note = _STAGE_ADD_NOTE.get(kind)
    if add_note:
        line += f"｜仓位档位：{add_note}"
    return line


def enrich_stage_candidates(
    x: dict,
    bars: list,
    cands: list[dict],
    *,
    fetch_ltf_fn=None,
) -> list[dict]:
    """Attach real-price 四价位参考 and 小级别(BB20/EMA10/EMA5) 佐证 to every stage candidate."""
    if not cands:
        return cands
    side = _ticket_side(x)
    step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    ma_cache: dict[int, str] = {}
    for c in cands:
        _align_candidate_prices_to_ticket(c, x)
        kind = str(c.get("kind") or "")
        sig = (c.get("signals") or [{}])[0]
        cms = sig.get("confirm_close_ms")
        ref_px = _bar_close_at(bars, cms, step) if (bars and cms is not None) else None
        if ref_px is None and bars:
            try:
                ref_px = float(bars[-1][4])
            except Exception:
                ref_px = None
        four_line = format_four_prices_block(x, ref_price=ref_px, kind=kind, side=side)
        try:
            import symmetry_select_and_score100 as _S100
            c["text"] = _S100.strip_legacy_score_text(c.get("text") or "")
            for s in c.get("signals") or []:
                if isinstance(s, dict) and isinstance(s.get("text"), str):
                    s["text"] = _S100.strip_legacy_score_text(s.get("text") or "")
        except Exception:  # noqa: BLE001
            pass
        score_line = score100_webhook_line(x)
        cms_key = int(cms) if cms is not None else 0
        if cms_key not in ma_cache:
            ma_cache[cms_key] = format_ltf_ma_evidence(
                x, end_ms=cms_key or None, side=side, fetch_fn=fetch_ltf_fn,
            )
        ma_line = ma_cache[cms_key]
        extra_lines = [ln for ln in (four_line, ma_line) if ln]
        if extra_lines:
            suffix = "\n" + "\n".join(extra_lines)
            if "四价位参考：" not in (c.get("text") or ""):
                c["text"] = (c.get("text") or "").rstrip() + suffix
            for s in c.get("signals") or []:
                if "四价位参考：" not in (s.get("text") or ""):
                    s["text"] = (s.get("text") or "").rstrip() + suffix
        if not score_line:
            score_line = "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
        c["text"] = insert_score100_line(c.get("text") or "", score_line)
        row = x.get("row") if isinstance(x.get("row"), dict) else {}
        _score_keys = (
            "score100", "score100_total", "score100_summary_line",
            "score100_pattern", "score100_volume", "score100_rsi", "score100_macd",
            "score100_passed", "pattern_quality_tier",
        )
        for _sk in _score_keys:
            if c.get(_sk) is None:
                c[_sk] = x.get(_sk) if x.get(_sk) is not None else row.get(_sk)
        for s in c.get("signals") or []:
            if isinstance(s, dict):
                s["text"] = insert_score100_line(s.get("text") or "", score_line)
                for _sk in _score_keys:
                    if s.get(_sk) is None:
                        s[_sk] = (
                            c.get(_sk) if c.get(_sk) is not None
                            else (x.get(_sk) if x.get(_sk) is not None else row.get(_sk))
                        )
    return cands


# C: read-only HTF / EMA / BTC display context persisted on tickets.
HTF_TICKET_DISPLAY_KEYS = (
    "htf_supports_short", "htf_supports_long",
    "htf_mode", "htf_reason",
    "htf_support_mode", "htf_support_reason",
    "htf_ema_bias", "htf_align_state", "htf_align_text", "htf_align_tf",
    "btc_wind", "btc_line",
    "htf_trend_bullish", "htf_trend_note",
    "htf_strict_yellow", "htf_strict_yellow_text",
    "strict_gate", "strict_mode",
    "plan_b_regime", "market_regime_state", "plan_b_yellow_cap_u",
    "reverse_relay_label", "reverse_relay_unlocked",
)
COUNTERTREND_MARK = "逆势警示"


def _display_get(src: dict | None, *keys):
    if not isinstance(src, dict):
        return None
    for k in keys:
        if k in src and src.get(k) is not None:
            return src.get(k)
    return None


def ticket_display_context(row: dict | None) -> dict:
    """Copy HTF / EMA / BTC read-only fields with .get(); missing keys stay absent."""
    row = row if isinstance(row, dict) else {}
    nested = row.get("row") if isinstance(row.get("row"), dict) else {}
    out = {}
    for k in HTF_TICKET_DISPLAY_KEYS:
        v = _display_get(row, k)
        if v is None:
            v = _display_get(nested, k)
        if v is not None:
            out[k] = v
    if "htf_mode" not in out:
        mode = _display_get(row, "htf_support_mode") or _display_get(nested, "htf_support_mode")
        if mode is not None:
            out["htf_mode"] = mode
    if "htf_reason" not in out:
        reason = _display_get(row, "htf_support_reason") or _display_get(nested, "htf_support_reason")
        if reason is not None:
            out["htf_reason"] = reason
    if "htf_ema_bias" not in out:
        bias = (
            _display_get(row, "htf_align_state", "htf_align_text")
            or _display_get(nested, "htf_align_state", "htf_align_text")
        )
        if bias is not None:
            out["htf_ema_bias"] = bias
    return out


def _ticket_lookup(x: dict | None, *keys):
    x = x if isinstance(x, dict) else {}
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    for k in keys:
        if k in x and x.get(k) is not None:
            return x.get(k)
        if k in row and row.get(k) is not None:
            return row.get(k)
    return None


def countertrend_warning_line(x: dict | None) -> str | None:
    """One counter-trend caution line from persisted ticket/row fields. Display only."""
    try:
        x = x if isinstance(x, dict) else {}
        side = _ticket_side(x)
        bits = []
        if side == "long":
            flag = _ticket_lookup(x, "htf_supports_long")
            if flag is False:
                reason = _ticket_lookup(x, "htf_reason", "htf_support_reason")
                bits.append("高周期不支持做多" + (f"（{reason}）" if reason else ""))
        else:
            flag = _ticket_lookup(x, "htf_supports_short")
            if flag is False:
                reason = _ticket_lookup(x, "htf_reason", "htf_support_reason")
                bits.append("高周期不支持做空" + (f"（{reason}）" if reason else ""))
        btc = str(_ticket_lookup(x, "btc_line", "btc_wind") or "")
        if btc and ("逆" in btc or "counter" in btc.lower()):
            bits.append(btc)
        ema = _ticket_lookup(x, "htf_ema_bias", "htf_align_text", "htf_align_state")
        if ema and any(tok in str(ema) for tok in ("逆", "偏多", "多头排列", "偏空", "空头排列")):
            # Only mention EMA when it disagrees with the trade side.
            ema_s = str(ema)
            if side == "long" and any(tok in ema_s for tok in ("空头", "偏空", "逆")):
                bits.append(f"高周期EMA {ema_s}")
            elif side == "short" and any(tok in ema_s for tok in ("多头", "偏多", "逆")):
                bits.append(f"高周期EMA {ema_s}")
        wind = None
        try:
            import neck_proximity_action as npa
            src = dict(x.get("row") or {})
            src.update({k: x.get(k) for k in HTF_TICKET_DISPLAY_KEYS if x.get(k) is not None})
            wind = npa.wind_label(src, side)
        except Exception:
            wind = None
        if wind == "逆风" and not bits:
            bits.append("大盘/高周期逆风")
        if not bits:
            try:
                import notify_display_policy as ndp
                regime = ndp.market_wind_label(x)
            except Exception:
                regime = None
            if regime == "逆大盘":
                bits.append("逆大盘")
        yellow = _ticket_lookup(x, "htf_strict_yellow_text")
        if yellow:
            bits.append(str(yellow))
        elif _ticket_lookup(x, "htf_strict_yellow") is True:
            bits.append("黄牌强警示（≤50% 减半档 / 同源批簇最多 1 笔）")
        if not bits:
            return None
        return f"⚠️ {COUNTERTREND_MARK}：" + "；".join(bits) + "（只提醒，不拦单）"
    except Exception:
        return None


def append_countertrend_warning(text: str, x: dict | None) -> str:
    line = countertrend_warning_line(x)
    body = text or ""
    if not line:
        return body
    if COUNTERTREND_MARK in body or line in body:
        return body
    return body.rstrip() + "\n" + line


def ticket_from_signal_row(
    row: dict,
    *,
    event_id: str | None = None,
    signal_id: str | None = None,
    delivered_ms: int | None = None,
    source: str = "main_scan",
    notification_id: str | None = None,
) -> dict | None:
    """Convert any pushed main-scan break-neck signal row (short H&S or long IHS) into a
    persistent delivered_tickets snapshot so cloud/GHA never loses track between runs."""
    if not isinstance(row, dict):
        return None
    kind = str(row.get("kind") or "")
    if kind == "touch" or kind.startswith("stage_"):
        return None
    if str(row.get("pattern_cull_status") or "").startswith("淘汰") or row.get("pattern_cull") is True:
        return None
    if row.get("culled_pattern") is True:
        return None
    if _hard_structure_unqualified(row):
        return None
    try:
        import pattern_cull_and_score100 as _PCS
        if _PCS.ticket_pattern_cull_reason(row):
            return None
    except Exception:
        if row.get("pattern_cull") is True or row.get("culled_pattern") is True:
            return None
    tf = str(row.get("timeframe") or row.get("tf") or "").lower()
    if tf not in STEP:
        return None
    st = STEP[tf]
    sid = str(signal_id or row.get("signal_id") or "")
    is_long = sid.startswith("ihs-long") or row.get("pattern") == "ihs" or str(row.get("side") or "").lower() == "long"
    d_ms = int(delivered_ms if delivered_ms is not None else time.time() * 1000)
    exch = row.get("exchange") or "binance"
    sym = row.get("symbol") or ""
    if not sym:
        return None

    if is_long:
        tb = _sh_ms(row.get("break_bar_shanghai"))
        bi = row.get("break_i")
        if tb is None or bi is None:
            return None
        bi = int(bi)

        def _at(idx_v):
            return None if idx_v is None else tb - (bi - int(idx_v)) * st

        lt, rt = row.get("lt"), row.get("rt")
        if lt is None or rt is None:
            idx_g = (row.get("notify_structure_gate") or {}).get("indices") or {}
            lt = lt if lt is not None else idx_g.get("lt")
            rt = rt if rt is not None else idx_g.get("rt")
        y1, y2 = row.get("y1"), row.get("y2")
        if None in (lt, rt, y1, y2):
            return None
        t1, t2 = _at(lt), _at(rt)
        if t1 is None or t2 is None or t2 == t1:
            return None
        y1, y2 = float(y1), float(y2)
        slope = (y2 - y1) / (t2 - t1)
        bl = row.get("break_level", row.get("neck"))
        neck_note = "ihs_row"
        if bl is not None:
            bl = float(bl)
            raw = y1 + slope * (tb - t1)
            if abs(raw - bl) > max(abs(bl) * 5e-4, 1e-12):
                y1 = bl - slope * (tb - t1)
                y2 = y1 + slope * (t2 - t1)
                neck_note = f"ihs_break_level_anchor|raw={raw:.10g}|bl={bl:.10g}"
        stop = row.get("stop")
        if stop is None:
            return None
        rs_t = _at(row.get("R")) if row.get("R") is not None else _sh_ms(row.get("R_time"))
        L_ms = _at(row.get("L")) if row.get("L") is not None else _sh_ms(row.get("L_time"))
        if rs_t is None:
            return None
        fib = row.get("fib_ext") if isinstance(row.get("fib_ext"), dict) else ihs_fib_ext(row)
        rs_low = row.get("rs_low")
        eid = event_id
        if not eid:
            try:
                import notify_delivery as _nd
                eid = _nd.eid(row)
            except Exception:
                eid = "ev-" + hashlib.sha256(f"{sid}|{exch}|{sym}|{tf}|{tb}".encode()).hexdigest()[:24]
        nid = (notification_id or row.get("notification_id") or row.get("source_notification_id")
               or ("notification-" + hashlib.sha256(str(eid).encode()).hexdigest()[:32]))
        tk = {
            "event_id": str(eid), "signal_id": sid, "notification_id": str(nid),
            "exchange": exch, "symbol": sym,
            "tf": tf, "step": st, "side": "long", "pattern": "ihs", "source": source,
            "t1": int(t1), "y1": y1, "t2": int(t2), "y2": y2, "tb": int(tb),
            "rs_t": int(rs_t), "L_ms": int(L_ms) if L_ms is not None else None,
            "stop": float(stop), "entry": row.get("official_entry", row.get("entry", bl)),
            "tp1": row.get("target_1h"), "tp2": row.get("target_15h"),
            "rs": float(rs_low) if rs_low is not None else float(stop),
            "rs_low": float(rs_low) if rs_low is not None else None,
            "head_low": row.get("head_low"),
            "valid_until_shanghai": row.get("valid_until_shanghai"),
            "delivered_ms": d_ms, "neck_note": neck_note, "fib_ext": fib,
            "row": {
                k: row.get(k) for k in (
                    "exchange", "symbol", "side", "pattern", "direction", "stop",
                    "official_entry", "entry", "target_1h", "target_15h", "fib_ext",
                    "rs_low", "head_low", "head_high", "y1", "y2", "valid_until_shanghai",
                    "neck_standard_angle_deg", "wave_case", "rr", "score100_pattern",
                    "score100_volume", "score100_rsi", "score100_macd",
                    "score100_summary_line", "five_wave_note", "wave_status_line",
                    "volume_ratio_brief", "reclaim_line",
                ) if row.get(k) is not None
            },
        }
        _persist_ticket_cull_geometry(tk, row)
        return _attach_ticket_display_context(tk, row)

    # Short H&S
    cs = row.get("chart_spec") or {}
    idx = cs.get("idx_ms") or {}
    if "break_i" not in idx or "R" not in idx:
        return None
    pts = _neck_points(row, idx)
    if pts is None:
        return None
    t1, y1, t2, y2, neck_note = pts
    stop = row.get("stop")
    if stop is None:
        return None
    rs_px = row.get("rs_high") or row.get("right_shoulder_high") or row.get("R_high")
    if rs_px is None and isinstance(cs.get("row"), dict):
        rs_px = cs["row"].get("rs_high") or cs["row"].get("high_R") or cs["row"].get("R_px")
    L_ms = idx.get("L")
    tb = int(idx["break_i"])
    eid = event_id
    if not eid:
        try:
            import notify_delivery as _nd
            eid = _nd.eid(row)
        except Exception:
            eid = "ev-" + hashlib.sha256(f"{sid}|{exch}|{sym}|{tf}|{tb}".encode()).hexdigest()[:24]
    nid = (notification_id or row.get("notification_id") or row.get("source_notification_id")
           or ("notification-" + hashlib.sha256(str(eid).encode()).hexdigest()[:32]))
    tk = {
        "event_id": str(eid), "signal_id": sid, "notification_id": str(nid),
        "exchange": exch, "symbol": sym,
        "tf": tf, "step": st, "side": "short", "pattern": "hs", "source": source,
        "t1": int(t1), "y1": float(y1), "t2": int(t2), "y2": float(y2), "tb": tb,
        "rs_t": int(idx["R"]), "L_ms": int(L_ms) if L_ms is not None else None,
        "stop": float(stop), "entry": row.get("official_entry", row.get("entry")),
        "tp1": row.get("target_1h"), "tp2": row.get("target_15h"),
        "rs": float(rs_px) if rs_px is not None else float(stop),
        "rs_high": float(rs_px) if rs_px is not None else None,
        "valid_until_shanghai": row.get("valid_until_shanghai"),
        "delivered_ms": d_ms, "neck_note": neck_note,
        "fib_ext": row.get("fib_ext") if isinstance(row.get("fib_ext"), dict) else None,
        "row": {
            k: row.get(k) for k in (
                "exchange", "symbol", "side", "pattern", "direction", "stop",
                "official_entry", "entry", "target_1h", "target_15h", "fib_ext",
                "rs_high", "head_high", "valid_until_shanghai",
                "neck_standard_angle_deg", "wave_case", "rr", "score100_pattern",
                "score100_volume", "score100_rsi", "score100_macd",
                "score100_summary_line", "five_wave_note", "wave_status_line",
                "volume_ratio_brief", "reclaim_line",
            ) if row.get(k) is not None
        },
    }
    _persist_ticket_cull_geometry(tk, row)
    return _attach_ticket_display_context(tk, row)


def _attach_ticket_display_context(tk: dict, row: dict | None) -> dict:
    ctx = ticket_display_context(row)
    if ctx:
        tk.update(ctx)
        nested = tk.get("row")
        if isinstance(nested, dict):
            nested.update(ctx)
    try:
        import symmetry_select_and_score100 as _S100
        src = row if isinstance(row, dict) else {}
        recovered = _S100.recover_score_fields(src)
        recovered.update({k: v for k, v in _S100.recover_score_fields(tk).items() if k not in recovered})
        for k, v in recovered.items():
            if tk.get(k) is None:
                tk[k] = v
        nested = tk.get("row")
        if isinstance(nested, dict):
            for k, v in recovered.items():
                if nested.get(k) is None:
                    nested[k] = v
    except Exception:
        pass
    try:
        import ltf_preentry_split as _LPS
        _LPS.attach_to_row(tk)
        if isinstance(tk.get("row"), dict):
            _LPS.attach_to_row(tk["row"])
    except Exception:
        pass
    return tk


def attach_stage_chart_spec(x: dict, cands: list, bars: list | None = None) -> None:
    """T-84/T-93: attach compact chart_spec (front key) with dynamically refreshed last_open_ms."""
    import chart_payload_spec as _CPS
    spec = x.get("chart_spec") if isinstance(x.get("chart_spec"), dict) else None
    if spec is None:
        spec = _CPS.spec_from_ticket(x)
    if not isinstance(spec, dict):
        return
    tf = str(spec.get("tf") or x.get("tf") or "15m").lower()
    step = int(x.get("step") or STEP.get(tf, 900_000))
    if bars is None and isinstance(x.get("_eval_bars"), list):
        bars = x.get("_eval_bars")
    base_last = int(spec.get("last_open_ms") or 0)
    bars_last = int(bars[-1][0]) if bars else 0
    for c in cands or []:
        if not isinstance(c, dict):
            continue
        c_spec = dict(spec)
        cms = _cand_confirm_ms(c)
        trig_last = (((cms - 1) // step) * step) if (cms > 0 and step > 0) else 0
        c_spec["last_open_ms"] = max(base_last, bars_last, trig_last)
        c_spec["live_refresh"] = True
        try:
            _side = _ticket_side(x)
            _nk_now = neck_at(x, int(c_spec["last_open_ms"])) if (x.get("t1") and x.get("t2")) else None
            _ent = x.get("entry") if x.get("entry") is not None else (x.get("row") or {}).get("official_entry")
            _disp = dict(c_spec.get("display") or {}) if isinstance(c_spec.get("display"), dict) else {}
            if _nk_now is not None:
                _rl = reclaim_line_for(_side, _nk_now, _ent)
                _disp["reclaim_line"] = float(_rl)
            for _dk in (
                "neck_standard_angle_deg", "wave_case", "rr",
                "score100_pattern", "score100_volume", "score100_rsi", "score100_macd",
                "score100_summary_line", "five_wave_note", "wave_status_line",
                "volume_ratio_brief", "head_high", "head_low", "official_entry",
            ):
                if _disp.get(_dk) is None:
                    _dv = x.get(_dk)
                    if _dv is None and isinstance(x.get("row"), dict):
                        _dv = x["row"].get(_dk)
                    if _dv is not None:
                        _disp[_dk] = _dv
            c_spec["display"] = _disp
        except Exception:
            pass
        _CPS.put_front(c, "chart_spec", c_spec)
        for sg in c.get("signals") or []:
            if isinstance(sg, dict):
                _CPS.attach_front(sg, dict(c_spec))


def register_delivered_tickets(
    rows: list[dict],
    *,
    delivered_ms: int | None = None,
    source: str = "main_scan",
    notification_id: str | None = None,
    log=None,
) -> int:
    """Immediately persist pushed main-scan break-neck signals into STATE_PATH['delivered_tickets']."""
    if not rows:
        return 0
    try:
        state = _load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        state.setdefault("emitted", {})
        state.setdefault("tickets", {})
        deliv = state.setdefault("delivered_tickets", {})
        if not isinstance(deliv, dict):
            deliv = {}
            state["delivered_tickets"] = deliv
        added = 0
        for r in rows:
            tk = ticket_from_signal_row(r, delivered_ms=delivered_ms, source=source, notification_id=notification_id)
            if tk is None:
                continue
            if isinstance(r.get("chart_spec"), dict) and r["chart_spec"].get("compact"):
                tk["chart_spec"] = r["chart_spec"]  # T-84：阶段通知据此带附图坐标
            eid = str(tk["event_id"])
            phys = physical_ticket_key(tk)
            existing_eid = None
            if eid in deliv:
                existing_eid = eid
            elif phys:
                for old_eid, snap in deliv.items():
                    if isinstance(snap, dict) and physical_ticket_key(snap) == phys:
                        existing_eid = str(old_eid)
                        break
            if existing_eid is None:
                deliv[eid] = tk
                added += 1
            else:
                # Merge any newly populated non-null fields without clobbering existing delivered_ms
                cur = dict(deliv[existing_eid])
                for k, v in tk.items():
                    if k == "event_id":
                        continue
                    if v is not None:
                        cur[k] = v
                cur["event_id"] = existing_eid
                deliv[existing_eid] = cur
        if added or rows:
            _atomic_write(STATE_PATH, state)
        if log and added:
            log(f"stage-tracking registered {added} delivered ticket(s) from {source}")
        return added
    except Exception as ex:
        if log:
            log(f"stage-tracking register_delivered_tickets skip: {type(ex).__name__}: {ex}")
        return 0


def _hard_structure_unqualified(obj) -> bool:
    """Skip pool entry / active tracking / stage_* send for 不合格 or same-bar left structure."""
    try:
        import pattern_quality as _PQ
        bad, _why = _PQ.is_hard_structure_unqualified(obj)
        return bool(bad)
    except Exception:
        return False


def _persist_ticket_cull_geometry(tk: dict, row: dict | None) -> dict:
    """Keep issued LS/H/RS + span on the ticket so later rechecks stay ticket-scoped."""
    if not isinstance(tk, dict):
        return tk
    src = row if isinstance(row, dict) else {}
    try:
        import pattern_cull_and_score100 as _PCS
        keys = _PCS.TICKET_CULL_PERSIST_KEYS
    except Exception:
        keys = (
            "L", "H", "R", "lt", "rt", "break_i", "L_ms", "H_ms", "R_ms",
            "span_left", "span_head", "span_right", "sym_span_left", "sym_span_head",
            "sym_span_right", "pattern_cull", "pattern_cull_scope", "culled_pattern",
        )
    nested = tk.get("row") if isinstance(tk.get("row"), dict) else {}
    for k in keys:
        v = src.get(k)
        if v is None:
            continue
        if tk.get(k) is None:
            tk[k] = v
        if nested.get(k) is None:
            nested[k] = v
    if nested:
        tk["row"] = nested
    return tk


def _ticket_pattern_culled(obj, bars=None) -> bool:
    """Ticket-scoped cull. A failed RS never bans the same head's later RS."""
    if not isinstance(obj, dict):
        return False
    if obj.get("culled_pattern") is True or obj.get("pattern_cull") is True:
        return True
    if str(obj.get("pattern_cull_status") or "").startswith("淘汰"):
        return True
    nested = obj.get("row") if isinstance(obj.get("row"), dict) else {}
    if nested.get("culled_pattern") is True or nested.get("pattern_cull") is True:
        return True
    try:
        import pattern_cull_and_score100 as _PCS
        return bool(_PCS.ticket_pattern_cull_reason(obj, bars=bars))
    except Exception:
        return False


def list_active_tickets(now_ms: int | None = None) -> list[dict]:
    """Return non-terminal, non-expired tickets across load_tracked() and persisted delivered_tickets."""
    now_t = int(now_ms if now_ms is not None else time.time() * 1000)
    state = _load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    tickets_st = state.get("tickets") if isinstance(state.get("tickets"), dict) else {}
    tracked, _skipped = load_tracked(now_t)
    seen = {str(x.get("event_id")) for x in tracked}
    saved = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    for eid, snap in saved.items():
        if not isinstance(snap, dict):
            continue
        d_ms = int(snap.get("delivered_ms") or 0)
        if d_ms <= 0 or now_t - d_ms > LOOKBACK_MS:
            continue
        if str(eid) not in seen and snap.get("tf") in STEP:
            if _hard_structure_unqualified(snap) or _ticket_pattern_culled(snap):
                continue
            tracked.append(dict(snap))
            seen.add(str(eid))
    active = []
    for x in tracked:
        tid = str(x.get("event_id") or "")
        st_rec = tickets_st.get(tid) or {}
        if _hard_structure_unqualified(x) or _ticket_pattern_culled(x):
            continue
        if _is_ticket_closed(st_rec):
            continue
        if not _is_contract_tradable(x.get("exchange"), x.get("symbol")):
            continue
        step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
        tb = int(x.get("tb") or 0)
        if tb > 0 and now_t > tb + (NRT.HORIZON_BARS + 8) * step:
            continue
        active.append(x)
    return active


_NON_TERMINAL_REASONS = frozenset()

# 迟发阶段通知：不因延迟扣下三栋要求发送的阶段通知。仍在有效期内、尚未发出过的阶段通知，
# 延迟时照发，并在概要标明【补发】、实际触发棒与确认时间，以及当前是否已远离颈线、不追。
# 仅超过时效的 stage_high_vol_up_warn（一般重视的放量上升警示）延迟后不再补推，只记录。
# 已发出或已记录的事件由 _emit 按 state["emitted"] 去重，不会重复发。做空做多一致。
STALE_STAGE_MAX_AGE_MS = {
    "15m": 45 * 60 * 1000,   # 3 bars (45m)
    "1h":  2 * 3600 * 1000,  # 2 bars (2h)
    "4h":  4 * 3600 * 1000,  # 1 bar (4h)
}
STALE_RECORD_ONLY_KINDS = frozenset({"stage_high_vol_up_warn"})
_LTF_STEP_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _is_terminal_reason(reason) -> bool:
    return bool(reason) and str(reason) not in _NON_TERMINAL_REASONS


def _ticket_valid_until_ms(x: dict) -> int | None:
    vu = x.get("valid_until_shanghai")
    if isinstance(vu, str) and vu.strip():
        try:
            d = dt.datetime.strptime(vu.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=NRT.CST)
            return int(d.timestamp() * 1000)
        except ValueError:
            pass
    tb = x.get("tb")
    step = x.get("step")
    if tb is not None and step is not None:
        try:
            return int(tb) + (NRT.HORIZON_BARS + 2) * int(step)
        except (TypeError, ValueError):
            pass
    return None


def _distance_note(x: dict, bars: list | None) -> str:
    """Current distance from neckline on the latest closed bar (real prices, long already unmirrored)."""
    if not bars:
        return "当前是否已远离颈线：以现价为准"
    try:
        b = bars[-1]
        t = int(b[0])
        cl = float(b[4])
        nk = float(neck_at(x, t))
    except Exception:
        return "当前是否已远离颈线：以现价为准"
    long_side = is_ihs_long(x)
    beyond = (cl > nk) if long_side else (cl < nk)
    away_word = "上方" if long_side else "下方"
    chase = "不追多" if long_side else "不追空"
    base = f"最新收盘 {cl:.12g}，外延颈 {nk:.12g}"
    if beyond:
        return f"当前已在颈线{away_word}（{base}），已破位、{chase}，入场仍等回踩"
    return f"当前已回到颈线内侧（{base}），不按本条追价"


def _tag_stage_backfill_text(text: str, *, trigger_bar: str, confirm_bar: str,
                             age_min: float, dist_note: str) -> str:
    lines = (text or "").splitlines()
    if lines and lines[0].startswith("概要："):
        if "【补发】" not in lines[0]:
            lines[0] = "概要：【补发】" + lines[0][len("概要："):]
    else:
        lines.insert(0, "概要：【补发】延迟的阶段通知。")
    note_bf = (
        f"【补发说明】本条为延迟补发，非刚刚发生；实际触发棒 {trigger_bar}，确认时间 {confirm_bar}"
        f"（距今约 {age_min:.0f} 分钟），仍在有效期内；{dist_note}。只通知不下单。"
    )
    if "【补发说明】" not in (text or ""):
        lines.insert(1, note_bf)
    return "\n".join(lines)


def apply_stale_backfill_guard(cands: list[dict], x: dict, now_ms: int,
                               bars: list | None = None) -> list[dict]:
    """Label delayed stage notifications as 【补发】 instead of withholding them (short & long).

    - Delayed required stage notifications within ticket validity keep their push decision and
      get 【补发】 plus actual trigger bar, confirmation time and distance-from-neckline note.
    - Past ticket validity: recorded only (not pushed).
    - stage_high_vol_up_warn older than the age threshold: recorded only.
    - Duplicate prevention stays in _emit (state["emitted"]).
    """
    tf_k = str(x.get("tf") or "").lower()
    step_ms = int(x.get("step") or STEP.get(tf_k, 900_000))
    max_age_ms = STALE_STAGE_MAX_AGE_MS.get(tf_k, 2 * step_ms)
    vu_ms = _ticket_valid_until_ms(x)
    dist_note = None
    out = []
    for cand in cands or []:
        c = dict(cand)
        if not c.get("_push", True):
            out.append(c)
            continue
        sigs = c.get("signals") or []
        sig0 = dict(sigs[0]) if sigs and isinstance(sigs[0], dict) else None
        cms = sig0.get("confirm_close_ms") if sig0 else None
        if cms is None:
            out.append(c)
            continue
        age_ms = int(now_ms) - int(cms)
        if age_ms <= max_age_ms:
            out.append(c)
            continue
        age_min = round(age_ms / 60_000.0, 1)
        kind = str(c.get("kind") or "")
        expired = vu_ms is not None and int(now_ms) > vu_ms
        if expired or kind in STALE_RECORD_ONLY_KINDS:
            c["_push"] = False
            c["stale_suppressed"] = True
            c["stale_age_min"] = age_min
            c["stale_reason"] = "expired_validity" if expired else "stale_volume_warning_record_only"
            if sig0 is not None:
                sig0["stale_suppressed"] = True
                sig0["stale_reason"] = c["stale_reason"]
                c["signals"] = [sig0] + list(sigs[1:])
            out.append(c)
            continue
        ev_step = step_ms
        m = _re.search(r"小周期\((5m|15m|1h|4h)\)", str(c.get("text") or ""))
        if m:
            ev_step = _LTF_STEP_MS.get(m.group(1), step_ms)
        trigger_bar = NRT.fmt(int(cms) - ev_step)
        confirm_bar = NRT.fmt(int(cms))
        if dist_note is None:
            dist_note = _distance_note(x, bars)
        c["is_backfill"] = True
        c["stale_age_min"] = age_min
        c["actual_trigger_bar"] = trigger_bar
        c["actual_confirm_bar"] = confirm_bar
        c["text"] = _tag_stage_backfill_text(
            str(c.get("text") or ""), trigger_bar=trigger_bar, confirm_bar=confirm_bar,
            age_min=age_min, dist_note=dist_note,
        )
        if sig0 is not None:
            sig0["is_backfill"] = True
            sig0["actual_trigger_bar"] = trigger_bar
            sig0["actual_confirm_bar"] = confirm_bar
            sig0["text"] = c["text"]
            c["signals"] = [sig0] + list(sigs[1:])
        out.append(c)
    return out


def t87_annotate_low_volume_break(x: dict, bars: list, cands: list) -> list:
    """T-87: mark 「⚠️ 无量突破、谨防假破」 on first light-entry summaries only (reference, never suppresses)."""
    try:
        import break_volume_note as BVN
        kinds = {"stage_first_entry_hint", "stage_three_close_left"}
        if not any(isinstance(c, dict) and c.get("kind") in kinds for c in cands or []):
            return cands
        bi = None
        try:
            bi = [b[0] for b in bars].index(x["tb"]) if bars else None
        except ValueError:
            bi = None
        low = BVN.row_is_low_volume(x, bars=bars, bi=bi)
        if not low:
            for c in cands:
                for sg in (c.get("signals") or []) if isinstance(c, dict) else []:
                    if BVN.volume_score_of(sg) == 0:
                        low = True
        if not low:
            return cands
        for c in cands:
            if not isinstance(c, dict) or c.get("kind") not in kinds:
                continue
            c["text"] = BVN.mark_summary(c.get("text") or "")
            c["t87_low_volume_break"] = True
            for sg in c.get("signals") or []:
                if isinstance(sg, dict):
                    sg["text"] = BVN.mark_summary(sg.get("text") or "")
    except Exception:
        pass
    return cands




# --------------------------------------------------------------------------- T-90: Post-entry reclaim layers & Tier 3/4 add-on hard gate
def reclaim_line_for(side: str, neck: float, entry_price: float | None = None) -> float:
    """Anchor reclaim line: short -> max(neck, entry), long -> min(neck, entry)."""
    nk = float(neck)
    if entry_price is None:
        return nk
    ep = float(entry_price)
    return max(nk, ep) if str(side).lower() != "long" else min(nk, ep)


def _rsi14(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    gains = []
    losses = []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l <= 0:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def _ema_full_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(float(v) * k + out[-1] * (1.0 - k))
    return out


def _macd_hist_pair(closes: list[float]) -> tuple[float | None, float | None]:
    if len(closes) < 35:
        return None, None
    ema12 = _ema_full_series(closes, 12)
    ema26 = _ema_full_series(closes, 26)
    dif = [a - b for a, b in zip(ema12, ema26)]
    dea = _ema_full_series(dif, 9)
    hist = [d - s for d, s in zip(dif, dea)]
    return hist[-2], hist[-1]


def _is_reverse_engulfing(prev_bar, bar, side: str) -> bool:
    _, po, _ph, _pl, pcl = _ohlc(prev_bar)
    _, o, _h, _l, cl = _ohlc(bar)
    prev_hi = max(po, pcl)
    prev_lo = min(po, pcl)
    prev_body = abs(pcl - po)
    if str(side).lower() == "long":
        return (cl < o) and (o >= prev_hi) and (cl <= prev_lo) and ((o - cl) > prev_body)
    return (cl > o) and (cl >= prev_hi) and (o <= prev_lo) and ((cl - o) > prev_body)


def evaluate_post_entry_reclaim_layers(
    x: dict,
    htf_bars: list,
    ltf_bars: list | None,
    *,
    side: str | None = None,
    entry_price: float | None = None,
    start_ms: int | None = None,
    skip_exit_keys: set[str] | None = None,
) -> dict:
    """Layered post-entry reclaim risk warning & decisive early-exit hard boundaries (short & long mirrored).

    Never alters official stop (RS ± 0.5*ATR). Price takes priority over lagging indicators.
    """
    sd = (side or _ticket_side(x)).lower()
    is_long = (sd == "long")
    rs_val = float(x["rs"]) if x.get("rs") is not None else (
        float(x["rs_low"]) if (is_long and x.get("rs_low") is not None) else float(x["stop"])
    )
    step = int(x.get("step") or STEP.get(x.get("tf"), 900_000))
    if start_ms is None:
        start_ms = int(x.get("tb") or 0) + step

    def _beyond(px: float, level: float) -> bool:
        return (px <= level) if is_long else (px >= level)

    def _strict_beyond(px: float, level: float) -> bool:
        return (px < level) if is_long else (px > level)

    htf_seq = [b for b in sorted(htf_bars or [], key=lambda r: int(r[0])) if int(b[0]) >= start_ms]
    ltf_all = [
        b for b in sorted(ltf_bars or [], key=lambda r: int(r[0]))
        if not (len(b) >= 9 and (str(b[8]) == "0" or b[8] is False))
    ]
    ltf_seq_idx = [i for i, b in enumerate(ltf_all) if int(b[0]) >= start_ms]

    # Priority 1: 主周期收盘越过右肩 -> 全平离场
    for b in htf_seq:
        t, o, h, l, cl = _ohlc(b)
        if _beyond(cl, rs_val):
            nk = neck_at(x, int(t))
            rl = reclaim_line_for(sd, nk, entry_price)
            return {
                "level": "early_exit",
                "action": "full_exit",
                "rule": "htf_close_beyond_rs",
                "bar_ms": int(t),
                "is_htf": True,
                "close": cl,
                "reclaim_line": rl,
                "rs": rs_val,
                "reason": f"主周期收盘（{cl:.12g}）越过右肩（{rs_val:.12g}），价格失效直接建议全平离场，不看指标",
                "evidence": {},
            }

    # Priority 2: 小周期放量实体越过右肩 -> 全平离场
    for i in ltf_seq_idx:
        b = ltf_all[i]
        t, o, h, l, cl = _ohlc(b)
        adverse_body = (cl < o) if is_long else (cl > o)
        if _beyond(cl, rs_val) and adverse_body:
            v = _vol(b)
            vma = _bar_vol_ma20(ltf_all, i)
            vratio = (v / vma) if (v is not None and vma and vma > 0) else None
            if vratio is not None and vratio >= 1.5:
                nk = neck_at(x, int(t))
                rl = reclaim_line_for(sd, nk, entry_price)
                return {
                    "level": "early_exit",
                    "action": "full_exit",
                    "rule": "ltf_vol_body_beyond_rs",
                    "bar_ms": int(t),
                    "is_htf": False,
                    "close": cl,
                    "reclaim_line": rl,
                    "rs": rs_val,
                    "reason": f"小周期放量实体（量比 {vratio:.2f}×，收盘 {cl:.12g}）越过右肩（{rs_val:.12g}），建议全平离场",
                    "evidence": {"vol_ratio": round(vratio, 2)},
                }

    # Priority 3: 主周期收盘越过站回线（含边界，影线不算）-> 回攻颈线成功提醒（已入场减仓/离场，空仓保留跟踪右肩，不置终态）
    _skip = skip_exit_keys or set()
    _reclaim_once = "htf_close_beyond_reclaim_line|once" in _skip
    for b in htf_seq:
        if _reclaim_once:
            break
        t, o, h, l, cl = _ohlc(b)
        nk = neck_at(x, int(t))
        rl = reclaim_line_for(sd, nk, entry_price)
        if _beyond(cl, rl):
            if f"htf_close_beyond_reclaim_line|{int(t)}" in _skip:
                continue
            return {
                "level": "early_exit",
                "action": "full_exit",
                "rule": "htf_close_beyond_reclaim_line",
                "bar_ms": int(t),
                "is_htf": True,
                "close": cl,
                "reclaim_line": rl,
                "rs": rs_val,
                "reason": f"主周期收盘（{_fp(cl)}）越过站回线（{_fp(rl)}），回攻颈线成功：已入场仓位建议减仓或全平离场避险，空仓继续紧盯回攻右肩",
                "evidence": {},
            }

    # Priority 4 & 5: 小周期站回线分层判断
    if ltf_seq_idx:
        closes_all = [float(_ohlc(b)[4]) for b in ltf_all]
        run = 0
        warn_hit = None
        for i in ltf_seq_idx:
            b = ltf_all[i]
            t, o, h, l, cl = _ohlc(b)
            nk = neck_at(x, int(t))
            rl = reclaim_line_for(sd, nk, entry_price)
            beyond_cl = _beyond(cl, rl)
            wick_pierce = ((l <= rl) and (cl > rl)) if is_long else ((h >= rl) and (cl < rl))

            v = _vol(b)
            vma = _bar_vol_ma20(ltf_all, i)
            vratio = (v / vma) if (v is not None and vma and vma > 0) else None
            sub_closes = closes_all[: i + 1]
            ema20 = _ema_series(sub_closes, 20)
            rsi14 = _rsi14(sub_closes, 14)
            mh_prev, mh_now = _macd_hist_pair(sub_closes)
            macd_adv = (
                (mh_prev is not None and mh_now is not None)
                and ((mh_now < mh_prev and mh_now < 0) if is_long else (mh_now > mh_prev and mh_now > 0))
            )
            vol_exp = (vratio is not None and vratio >= 1.5)
            rsi_50 = (rsi14 is not None and ((rsi14 < 50.0) if is_long else (rsi14 > 50.0)))
            ev_dict = {
                "vol_ratio": round(vratio, 2) if vratio is not None else None,
                "vol_expand": vol_exp,
                "ema20": round(ema20, 8) if ema20 is not None else None,
                "rsi14": round(rsi14, 1) if rsi14 is not None else None,
                "rsi_cross_50": rsi_50,
                "macd_hist_expanding": macd_adv,
            }

            if beyond_cl:
                run += 1
            else:
                run = 0

            if run >= 2:
                cond1 = False
                if i >= 1 and vol_exp and _is_reverse_engulfing(ltf_all[i - 1], b, sd):
                    cond1 = True
                anchor = float(entry_price) if entry_price is not None else nk
                span_to_rs = (anchor - rs_val) if is_long else (rs_val - anchor)
                pushed = (anchor - cl) if is_long else (cl - anchor)
                half_pushed = (span_to_rs > 0) and (pushed >= 0.5 * span_to_rs)
                ema_out = (ema20 is not None) and _strict_beyond(cl, ema20)
                rsi_strong = (rsi14 is not None) and ((rsi14 < 45.0) if is_long else (rsi14 > 55.0))
                cond2 = bool(half_pushed and ema_out and rsi_strong)
                if cond1 or cond2:
                    triggers = []
                    if cond1:
                        triggers.append(f"放量（{vratio:.2f}×≥1.5×）反向实体吞没")
                    if cond2:
                        triggers.append(
                            f"反推过半（已推进 {pushed / span_to_rs * 100:.0f}%≥50%）且站稳EMA20外侧（EMA20={ema20:.12g}）、RSI={rsi14:.1f}"
                        )
                    return {
                        "level": "early_exit",
                        "action": "reduce_or_exit",
                        "rule": "ltf_two_close_reclaim_confirm",
                        "bar_ms": int(t),
                        "is_htf": False,
                        "close": cl,
                        "reclaim_line": rl,
                        "rs": rs_val,
                        "cond1_vol_engulf": cond1,
                        "cond2_half_ema_rsi": cond2,
                        "reason": f"小周期连收2根越过站回线（{rl:.12g}）且满足{' + '.join(triggers)}，建议果断减仓≥50%或全平",
                        "evidence": ev_dict,
                    }

            if (run == 1) or wick_pierce:
                warn_hit = {
                    "level": "warn",
                    "action": "warn_no_add",
                    "rule": "ltf_single_close_beyond_reclaim" if run == 1 else "ltf_wick_pierce_reclaim",
                    "bar_ms": int(t),
                    "is_htf": False,
                    "close": cl,
                    "reclaim_line": rl,
                    "rs": rs_val,
                    "reason": (
                        f"仅1根小周期收盘（{cl:.12g}）越过站回线（{rl:.12g}）"
                        if run == 1 else
                        f"小周期反抽刺入站回线（{rl:.12g}）内侧未站稳（收盘 {cl:.12g}）"
                    ),
                    "evidence": ev_dict,
                }
        if warn_hit is not None:
            return warn_hit

    return {"level": "none", "action": "hold", "rule": None, "reason": "", "evidence": {}}


def _format_reclaim_evidence(ev: dict) -> str:
    if not isinstance(ev, dict):
        return ""
    parts = []
    if ev.get("vol_ratio") is not None:
        tag = "（放量≥1.5×）" if ev.get("vol_expand") else ""
        parts.append(f"反攻量比 {ev['vol_ratio']}×{tag}")
    if ev.get("rsi14") is not None:
        tag = "（破50轴）" if ev.get("rsi_cross_50") else ""
        parts.append(f"RSI14={ev['rsi14']}{tag}")
    if ev.get("macd_hist_expanding"):
        parts.append("MACD柱反向扩张")
    return "；".join(parts)


def _append_post_entry_reclaim_candidates(
    x: dict,
    bars: list,
    cut_ms: int,
    ticket_state: dict,
    cands: list[dict],
) -> list[dict]:
    """Emit T-90 layered reclaim warning / decisive early-exit candidates after valid break confirmation."""
    valid_ms = int(ticket_state.get("valid_break_confirm_ms") or 0)
    if valid_ms <= 0:
        return cands
    if ticket_state.get("closed_reason") == "missed_reached_fib10":
        return cands
    existing_kinds = {str(c.get("kind") or "") for c in cands or [] if isinstance(c, dict)}
    _rs_exit_cms = [
        _cand_confirm_ms(c) for c in (cands or [])
        if isinstance(c, dict) and str(c.get("kind") or "") in _T85_RS_EXIT_KINDS
    ]
    _earliest_rs_exit = min(_rs_exit_cms) if _rs_exit_cms else None
    if _is_ticket_closed(ticket_state) and _earliest_rs_exit is None:
        return cands

    side = _ticket_side(x)
    ltf_tf, ltf_step, ltf_bars = _t85_resolve_ltf(x, bars)
    step = int(x.get("step") or STEP.get(x.get("tf"), 900_000))
    rec = ticket_state.get("t57b_stages") if isinstance(ticket_state.get("t57b_stages"), dict) else {}
    r1 = rec.get("1") or rec.get("15") or {}
    entry_px = r1.get("price") if isinstance(r1, dict) and r1.get("price") is not None else x.get("entry")
    done_exit_keys = set(ticket_state.get("t90_reclaim_exit_keys") or [])
    res = evaluate_post_entry_reclaim_layers(
        x, bars, ltf_bars, side=side, entry_price=entry_px, start_ms=valid_ms,
        skip_exit_keys=done_exit_keys,
    )
    lvl = res.get("level")
    if lvl not in ("early_exit", "warn"):
        return cands

    bar_ms = int(res["bar_ms"])
    bar_step = step if res.get("is_htf") else int(ltf_step or step)
    cms = bar_ms + bar_step
    if cms <= cut_ms:
        return cands
    if _earliest_rs_exit is not None and cms >= _earliest_rs_exit:
        return cands

    side_word = "倒头肩做多" if side == "long" else "头肩顶做空"
    ev_txt = _format_reclaim_evidence(res.get("evidence") or {})
    ev_seg = f" 量化辅证：{ev_txt}。" if ev_txt else ""
    dedup_key = f"{res.get('rule')}|{bar_ms}"

    if lvl == "early_exit":
        rule = str(res.get("rule") or "")
        once_key = f"{rule}|once"
        if dedup_key in done_exit_keys or once_key in done_exit_keys:
            return cands
        is_rs_break = rule in ("htf_close_beyond_rs", "ltf_vol_body_beyond_rs")
        if rule == "htf_close_beyond_reclaim_line":
            # T-98（三栋 2026-12-20 17:00 t662s3242）：主周期破站回线只提醒已入场减仓/离场，不置整票终态，
            # 保留跟踪以捕捉后续「回攻右肩→回攻右肩失败」入场机会。
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 【回攻颈线成功·持仓避险提醒（不关票）】："
                f"{res['reason']}。{ev_seg}"
                f"已入场仓位建议果断减仓或全平离场避险（禁加仓，严禁撤移交易所预挂官方止损 {_fp(x.get('stop'))}）；"
                f"空仓/待回踩者不关单，继续紧盯后续回攻右肩及回攻右肩失败入场机会（仅破右肩/官方止损/到达TP1/超时效才终态关闭）。只通知不下单。"
            )
            stage_cn = "回攻颈线成功（继续跟踪）"
            entry_hint_cn = "已入场减仓或离场；空仓保留跟踪右肩机会"
        else:
            act_cn = "建议果断全平离场" if res.get("action") == "full_exit" else "建议果断减仓≥50%或全平"
            body = (
                f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 【{act_cn}】："
                f"{res['reason']}。{ev_seg}"
                f"严禁撤移交易所预挂官方止损（{_fp(x.get('stop'))}），只通知不下单。"
            )
            stage_cn = "建议离场"
            entry_hint_cn = "禁加仓、按规则减仓或离场"
        cand = build_stage_candidate(
            kind="stage_reclaim_early_exit", x=x,
            stage=stage_cn,
            entry_hint=entry_hint_cn,
            situation=res["reason"],
            body=body, confirm_close_ms=cms,
            extra_key=f"reclaim_exit|{rule}|{NRT.fmt(bar_ms)}", push=True,
        )
        cand["t90_reclaim_layer"] = res
        cand["reclaim_rule"] = rule
        cand["bar_open_ms"] = bar_ms
        for _sg in cand.get("signals") or []:
            if isinstance(_sg, dict):
                _sg["bar_open_ms"] = bar_ms
                _sg["t90_reclaim_layer"] = res
                _sg["reclaim_rule"] = rule
        ticket_state["t90_reclaim_exit_keys"] = list(done_exit_keys | {dedup_key, once_key})
        # 仅真正破右肩防线时置终态关闭；主周期破站回线不再关闭整张票据
        if is_rs_break:
            _mark_ticket_closed(ticket_state, "htf_reclaim_early_exit", closed_at_ms=cms)
        cands = list(cands) + [cand]
    elif lvl == "warn":
        done = set(ticket_state.get("t90_reclaim_warn_keys") or [])
        if dedup_key in done:
            return cands
        # 同类风险警示只推一次；仅当严重级别实质升级时再推。
        ev = res.get("evidence") if isinstance(res.get("evidence"), dict) else {}
        vol_exp = bool(ev.get("vol_expand"))
        is_close = (res.get("rule") == "ltf_single_close_beyond_reclaim")
        if is_close and vol_exp:
            sev = 3
        elif is_close or vol_exp:
            sev = 2
        else:
            sev = 1
        warn_st = ticket_state.get("t90_reclaim_warn_state")
        if isinstance(warn_st, dict):
            last_sev = int(warn_st.get("last_severity") or 0)
            if last_sev > 0 and sev <= last_sev:
                ticket_state["t90_reclaim_warn_keys"] = list(done | {dedup_key, f"{res.get('rule')}|once"})
                return cands
        body = (
            f"{x['exchange']} {x['symbol']} {x['tf']} {side_word} · 【风险警示·只预警不离场、禁加仓】："
            f"{res['reason']}。{ev_seg}"
            f"继续紧盯站回线（{_fp(res.get('reclaim_line'))}）与官方止损（{_fp(x.get('stop'))}），暂不加仓，只通知不下单。"
        )
        cand = build_stage_candidate(
            kind="stage_reclaim_warn_no_add", x=x,
            stage="回攻颈线成功（持仓风险警告）",
            entry_hint="禁加仓、继续观察",
            situation=res["reason"],
            body=body, confirm_close_ms=cms,
            extra_key=f"reclaim_warn|{res.get('rule')}|{NRT.fmt(bar_ms)}", push=True,
        )
        cand["t90_reclaim_layer"] = res
        cand["reclaim_rule"] = str(res.get("rule") or "")
        cand["bar_open_ms"] = bar_ms
        for _sg in cand.get("signals") or []:
            if isinstance(_sg, dict):
                _sg["bar_open_ms"] = bar_ms
                _sg["t90_reclaim_layer"] = res
                _sg["reclaim_rule"] = str(res.get("rule") or "")
        ticket_state["t90_reclaim_warn_keys"] = list(done | {dedup_key, f"{res.get('rule')}|once"})
        ticket_state["t90_reclaim_warn_state"] = {
            "last_bar_ms": bar_ms,
            "last_severity": sev,
            "last_rule": str(res.get("rule") or ""),
            "last_vol_expand": vol_exp,
        }
        cands = list(cands) + [cand]
    return cands


def evaluate_tier34_add_gate(
    *,
    side: str,
    tier_index: int | None,
    trigger_price: float | None,
    stop_price: float | None,
    tp1_price: float | None,
    prior_avg_price: float | None,
    min_rr: float = 1.0,
) -> dict:
    """Hard gate for 3rd/4th tier add-ons (short & long mirrored).

    Requires BOTH:
      (a) standalone RR of this tier >= min_rr (1.0), AND
      (b) prior combined average has positive breakeven buffer
          (short: trigger_price < prior_avg_price; long: trigger_price > prior_avg_price).
    """
    if tier_index not in (3, 4):
        return {"gated": False, "allowed": True, "reasons": [], "standalone_rr": None, "prior_buffer_ok": True}
    is_long = str(side).lower() == "long"
    reasons = []
    standalone_rr = None
    if trigger_price is not None and stop_price is not None and tp1_price is not None:
        tp = float(trigger_price); st = float(stop_price); t1 = float(tp1_price)
        risk = (tp - st) if is_long else (st - tp)
        reward = (t1 - tp) if is_long else (tp - t1)
        if risk > 0:
            standalone_rr = reward / risk
    rr_ok = (standalone_rr is not None) and (standalone_rr >= min_rr)
    if not rr_ok:
        rr_s = f"{standalone_rr:.2f}" if standalone_rr is not None else "无法计算"
        reasons.append(f"本档独立盈亏比不足 {min_rr:.1f}（当前 {rr_s}）")

    prior_buffer_ok = False
    if trigger_price is not None and prior_avg_price is not None:
        tp = float(trigger_price); pa = float(prior_avg_price)
        prior_buffer_ok = (tp > pa) if is_long else (tp < pa)
    if not prior_buffer_ok:
        if prior_avg_price is None:
            reasons.append("前档无保本缓冲（未记录前档合并均价）")
        else:
            reasons.append(
                f"前档无保本缓冲（本次价 {_fp(trigger_price)} 未优于前档均价 {_fp(prior_avg_price)}）"
            )

    return {
        "gated": True,
        "allowed": bool(rr_ok and prior_buffer_ok),
        "reasons": reasons,
        "standalone_rr": round(standalone_rr, 4) if standalone_rr is not None else None,
        "rr_ok": rr_ok,
        "prior_buffer_ok": prior_buffer_ok,
    }


def _t112_reverse_relay_nodes(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    """Package 4: fib 1.0 unlocks reverse observation; neckline break hands over 关旧开新."""
    out: list[dict] = []
    try:
        import reverse_relay as RR
    except Exception:
        return out
    if not RR.reached_fib10(x, ticket_state):
        return out
    ticket_state["reverse_relay_unlocked"] = True
    peer = x.get("reverse_peer") if isinstance(x.get("reverse_peer"), dict) else None
    if peer is None:
        return out
    decision = RR.classify_reverse_relay(x, peer, ticket_state=ticket_state)
    confirm_ms = int(cut_ms or 0)
    if bars:
        try:
            confirm_ms = int(bars[-1][0]) + int(x.get("step") or 0)
        except Exception:
            pass
    if decision.get("incubating") and not ticket_state.get("reverse_incubating_emitted"):
        body = RR.format_incubating_text(x, peer)
        cand = build_stage_candidate(
            kind=RR.KIND_INCUBATING, x=x,
            stage=RR.LABEL_INCUBATING,
            entry_hint="观察-only，不是入场信号",
            situation="反向形态尚未破颈",
            body=body, confirm_close_ms=confirm_ms,
            extra_key=str(peer.get("H_ms") or peer.get("event_id") or "incubating"),
            push=True,
        )
        cand[RR.AUDIT_KEY] = decision
        cand["plan_b_regime"] = x.get("plan_b_regime") or (x.get("row") or {}).get("plan_b_regime")
        for s in cand.get("signals") or []:
            if isinstance(s, dict):
                s[RR.AUDIT_KEY] = decision
                s["observation_only"] = True
                s["entry_signal"] = False
                if cand.get("plan_b_regime"):
                    s["plan_b_regime"] = cand.get("plan_b_regime")
                    s["market_regime_state"] = cand.get("plan_b_regime")
        out.append(cand)
        ticket_state["reverse_incubating_emitted"] = True
        return out
    if decision.get("handover"):
        plan = RR.handover_plan(x, peer, ticket_state=ticket_state)
        if plan.get("emit_runner_exit"):
            body = RR.format_runner_exit_text(x)
            cand = build_stage_candidate(
                kind=RR.KIND_RUNNER_EXIT, x=x,
                stage=RR.LABEL_RUNNER_EXIT,
                entry_hint="旧票底仓强制离场，不再加仓",
                situation="反向破颈已确认",
                body=body, confirm_close_ms=confirm_ms,
                extra_key="runner20",
                push=True,
            )
            cand[RR.AUDIT_KEY] = plan
            out.append(cand)
        if plan.get("emit_handover"):
            body = RR.format_handover_text(x, peer)
            cand = build_stage_candidate(
                kind=RR.KIND_HANDOVER, x=x,
                stage=RR.LABEL_HANDOVER,
                entry_hint="关闭旧票，开启反向新票",
                situation="单向主权交接",
                body=body, confirm_close_ms=confirm_ms,
                extra_key=str(peer.get("event_id") or "handover"),
                push=True,
            )
            cand[RR.AUDIT_KEY] = plan
            out.append(cand)
        if plan.get("close_old") or plan.get("handover"):
            RR.apply_handover_to_old_state(ticket_state, plan, closed_at_ms=confirm_ms)
    return out


def _t111_ltf_preentry_nodes(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    """Package 3: open LTF pullback window after first HTF close or 2 LTF body bars.

    Does not replace T-87 first-entry confirmation. Notify-only. Plan B red card blocks.
    """
    out: list[dict] = []
    try:
        import ltf_preentry_split as LPS
    except Exception as _lps_ex:
        print(
            f"[ERROR] scheme-A import failed {x.get('symbol') if isinstance(x, dict) else '-'} "
            f"err={type(_lps_ex).__name__}: {_lps_ex}\n"
            + __import__("traceback").format_exc(),
            flush=True,
        )
        return out
    if not isinstance(x, dict) or not isinstance(ticket_state, dict):
        return out
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    if LPS.plan_b_blocked(x) or LPS.plan_b_blocked(row):
        ticket_state["ltf_preentry_window_open"] = False
        ticket_state["ltf_preentry_cancel_reason"] = "plan_b_red"
        return out
    ltf_bars = None
    try:
        _ltf_tf, _ltf_step, ltf_bars = _t85_resolve_ltf(x, bars)
    except Exception as _ltf_ex:
        ltf_bars = x.get("_ltf_bars") or x.get("_ltf_extreme_bars")
        print(
            f"[ERROR] scheme-A LTF resolve failed {x.get('exchange')} {x.get('symbol')} "
            f"tf={x.get('tf')} err={type(_ltf_ex).__name__}: {_ltf_ex}\n"
            + __import__("traceback").format_exc(),
            flush=True,
        )
    now_ms = x.get("_now_ms")
    if now_ms is None and bars:
        try:
            now_ms = int(bars[-1][0]) + int(x.get("step") or 0)
        except Exception:
            now_ms = None
    snap = LPS.evaluate_ticket_preentry(x, bars, ltf_bars, ticket_state, now_ms=now_ms)
    LPS.persist_snapshot(ticket_state, snap)
    try:
        x[LPS.AUDIT_KEY] = snap
        x["ltf_preentry_dynamic_neck"] = snap.get("dynamic_neck")
        x["ltf_preentry_concession"] = snap.get("micro_concession")
        x["ltf_preentry_rr_ceiling"] = snap.get("rr_ceiling")
        x["ltf_preentry_split"] = snap.get("split")
        x["ltf_preentry_trigger"] = snap.get("trigger")
        x["ltf_preentry_window_open"] = snap.get("window_open")
        x["ltf_preentry_cancel_reason"] = snap.get("cancel_reason")
        x["ltf_preentry_forbid_chase"] = snap.get("forbid_chase")
    except Exception:
        pass
    side = "long" if is_ihs_long(x) else "short"
    direction = "倒头肩做多" if side == "long" else "头肩顶做空"
    lines = LPS.format_notify_lines(snap, side=side)
    body_core = "\n".join(lines)
    trigger_ms = int(snap.get("trigger_ms") or 0)
    # Window open: key-action node only, once.
    if snap.get("allow_open") and trigger_ms > int(cut_ms or 0) and not ticket_state.get("ltf_preentry_window_emitted"):
        if snap.get("window_open") or snap.get("cancel_reason") in (None,):
            body = (
                f"{x.get('exchange')} {x.get('symbol')} {x.get('tf')} {direction} · "
                f"小周期前置回踩窗口。触发={snap.get('trigger')}。"
                f"{body_core}"
            )
            cand = build_stage_candidate(
                kind=LPS.KIND_WINDOW, x=x,
                stage="小周期前置回踩窗口",
                entry_hint="尚未提示第一次入场",
                situation="大周期定骨架，小周期紧盯回踩，40/60 拆单仅作参考",
                body=body, confirm_close_ms=trigger_ms or int(now_ms or 0),
                extra_key=str(snap.get("trigger") or "window"),
                push=True, stage_cash="15",
            )
            cand[LPS.AUDIT_KEY] = snap
            for s in cand.get("signals") or []:
                if isinstance(s, dict):
                    s[LPS.AUDIT_KEY] = snap
                    s["ltf_preentry_dynamic_neck"] = snap.get("dynamic_neck")
                    s["ltf_preentry_concession"] = snap.get("micro_concession")
                    s["ltf_preentry_rr_ceiling"] = snap.get("rr_ceiling")
                    s["ltf_preentry_split"] = snap.get("split")
                    s["ltf_preentry_trigger"] = snap.get("trigger")
                    s["ltf_preentry_window_open"] = snap.get("window_open")
            out.append(cand)
            ticket_state["ltf_preentry_window_emitted"] = True
    # Cancel / invalidation: once.
    # 未入场触及 fib 1.0：不另推窗口撤销；关票后由 missed_fib10_notice 发 1 次已错失提示。
    silent_fib_void = (
        snap.get("cancel_reason") == "fib10"
        and not ticket_state.get("first_entry_hinted")
    )
    if silent_fib_void:
        ticket_state["ltf_preentry_cancelled"] = True
        ticket_state["ltf_preentry_cancel_reason"] = "fib10"
        ticket_state["ltf_preentry_window_open"] = False
    if (
        snap.get("cancel_reason")
        and not silent_fib_void
        and ticket_state.get("ltf_preentry_window_emitted")
        and not ticket_state.get("ltf_preentry_cancel_emitted")
    ):
        cms = int(now_ms or trigger_ms or 0)
        if cms > int(cut_ms or 0):
            body = (
                f"{x.get('exchange')} {x.get('symbol')} {x.get('tf')} {direction} · "
                f"小周期前置回踩窗口撤销（{snap.get('cancel_reason')}）。"
                f"{body_core}"
            )
            cand = build_stage_candidate(
                kind=LPS.KIND_CANCEL, x=x,
                stage="小周期前置回踩窗口撤销",
                entry_hint="尚未提示第一次入场",
                situation=f"拆单作废：{snap.get('cancel_reason')}",
                body=body, confirm_close_ms=cms,
                extra_key=str(snap.get("cancel_reason") or "cancel"),
                push=True,
            )
            cand[LPS.AUDIT_KEY] = snap
            for s in cand.get("signals") or []:
                if isinstance(s, dict):
                    s[LPS.AUDIT_KEY] = snap
                    s["ltf_preentry_cancel_reason"] = snap.get("cancel_reason")
            out.append(cand)
            ticket_state["ltf_preentry_cancel_emitted"] = True
    return out


# ---------------------------------------------------------------------------
# 右肩防线破颈后被有效击穿 → 终结该版右肩票据（三栋 2026-12-28 拍板，ask-zkksav 第 2 项）
# 头肩顶做空：破颈棒之后任一已收盘 K 线 high > 右肩高点；倒头肩做多镜像：low < 右肩低点。
# 只终结「该版右肩」票据（按 event_id 存于 state["tickets"]），不拉黑同一头部后续新右肩。
# 一键回退：HS_RS_BREACH_INVALIDATE_GATE=0 关闭（默认 1 开启）。
RS_BREACH_INVALIDATE_ENV = "HS_RS_BREACH_INVALIDATE_GATE"
RS_BREACH_TERMINAL_REASON = "rs_breached_after_neck_break"


def _rsb_pre_state_nme(ticket_state: dict) -> bool:
    return bool(ticket_state.pop("rs_breach_prev_no_more_entry", False))


def _rs_breach_gate_rollback(ticket_state: dict) -> None:
    """Gate switched off: undo only the termination marks this gate wrote."""
    if not isinstance(ticket_state, dict):
        return
    if ticket_state.get("closed_reason") == RS_BREACH_TERMINAL_REASON:
        ticket_state.pop("closed", None)
        ticket_state.pop("closed_reason", None)
        ticket_state.pop("closed_at_ms", None)
        if ticket_state.get("terminal_reason") == RS_BREACH_TERMINAL_REASON:
            ticket_state.pop("terminal_reason", None)
        ticket_state.pop("no_more_entry", None)
        if _rsb_pre_state_nme(ticket_state):
            ticket_state["no_more_entry"] = True


def rs_breach_invalidate_gate_enabled(env: dict | None = None) -> bool:
    src = os.environ if env is None else env
    raw = str(src.get(RS_BREACH_INVALIDATE_ENV, "1")).strip().lower()
    return raw not in ("0", "false", "off", "no")


def _rs_defense_price(x: dict, bars: list) -> float | None:
    """Right-shoulder defense price of this RS version.

    Prefer the recorded right-shoulder price (rs_low for 倒头肩做多, rs / rs_high for 头肩顶做空).
    Fall back to the rs_t bar extreme, then to the stored rs. Never treat the official stop
    (RS ± 0.5×ATR) as the RS defense when a real RS price is available.
    """
    def _num(v):
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None

    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    stop = _num(x.get("stop"))

    def _bar_extreme(idx):
        for b in bars or []:
            if b[0] == x.get("rs_t"):
                return float(b[idx])
        return None

    if is_ihs_long(x):
        for v in (x.get("rs_low"), row.get("rs_low")):
            n = _num(v)
            if n is not None:
                return n
        b = _bar_extreme(3)
        if b is not None:
            return b
        n = _num(x.get("rs"))
        return n if n is not None else stop
    for v in (x.get("rs_high"), row.get("rs_high"), x.get("right_shoulder_high"), row.get("right_shoulder_high")):
        n = _num(v)
        if n is not None:
            return n
    rs = _num(x.get("rs"))
    if rs is not None and (stop is None or abs(rs - stop) > 1e-12):
        return rs
    b = _bar_extreme(2)
    if b is not None:
        return b
    return rs if rs is not None else stop


def find_rs_breach_after_neck_break(x: dict, bars: list) -> dict | None:
    """First closed bar strictly after the neck-break bar whose wick pierces the RS defense."""
    if not bars or x.get("tb") is None:
        return None
    rs = _rs_defense_price(x, bars)
    if rs is None:
        return None
    is_long = is_ihs_long(x)
    tb = int(x["tb"])
    step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    for b in sorted(bars, key=lambda r: int(r[0])):
        t, _o, h, l, _c = _ohlc(b)
        if int(t) <= tb:
            continue
        pierced = (float(l) < rs) if is_long else (float(h) > rs)
        if pierced:
            return {
                "bar_ms": int(t),
                "bar_close_ms": int(t) + step,
                "extreme": float(l) if is_long else float(h),
                "rs": rs,
                "side": "long" if is_long else "short",
            }
    return None


def _rs_breach_version(x: dict, rs: float | None) -> dict:
    return {"rs_t": x.get("rs_t"), "rs": rs}


def apply_rs_breach_invalidate_gate(
    x: dict, bars: list, ticket_state: dict, cands: list[dict],
) -> list[dict]:
    """Terminate this RS-version ticket once its RS defense is pierced after the neck break.

    Opportunity / stage pushes confirmed on or after the breach bar are dropped. Protective
    exit notices are kept only when an entry hint had already fired before the breach bar.
    """
    if not rs_breach_invalidate_gate_enabled():
        return cands
    if not isinstance(ticket_state, dict):
        return cands
    breach = None
    if ticket_state.get("rs_breach_invalidated"):
        breach = {
            "bar_ms": int(ticket_state.get("rs_breach_bar_ms") or 0),
            "bar_close_ms": int(ticket_state.get("rs_breach_bar_close_ms") or 0),
            "rs": ticket_state.get("rs_breach_rs_price"),
        }
    else:
        breach = find_rs_breach_after_neck_break(x, bars)
        if breach is None:
            return cands
        entry_ms = [
            int(ticket_state[k]) for k in ("first_entry_close_ms", "first_retest_entry_close_ms")
            if ticket_state.get(k) is not None
        ]
        hinted_before = bool(entry_ms) and min(entry_ms) < int(breach["bar_close_ms"])
        if not entry_ms and _first_entry_completed(ticket_state):
            # hinted earlier but without a stored time: keep protective exits rather than silence them
            hinted_before = True
        step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
        ticket_state["rs_breach_invalidated"] = True
        ticket_state["rs_breach_version"] = _rs_breach_version(x, breach["rs"])
        ticket_state["rs_breach_rs_price"] = breach["rs"]
        ticket_state["rs_breach_bar_ms"] = breach["bar_ms"]
        ticket_state["rs_breach_bar_close_ms"] = breach["bar_close_ms"]
        ticket_state["rs_breach_extreme"] = breach["extreme"]
        ticket_state["rs_breach_entry_hinted_before"] = hinted_before
        ticket_state["rs_breach_locks_head"] = False
        ticket_state["no_more_entry"] = True
        if not hinted_before and not _is_ticket_closed(ticket_state):
            _mark_ticket_closed(ticket_state, RS_BREACH_TERMINAL_REASON, closed_at_ms=breach["bar_close_ms"])
        elif not hinted_before:
            ticket_state["no_more_entry"] = True
        try:
            print(
                f"stage-tracking rs_breach_invalidated {x.get('exchange')} {x.get('symbol')} "
                f"{x.get('tf')} {x.get('event_id')} rs_t={x.get('rs_t')} rs={breach['rs']} "
                f"bar={breach['bar_ms']} extreme={breach['extreme']} side={breach['side']} "
                f"entry_hinted_before={hinted_before}",
                flush=True,
            )
        except Exception:
            pass
    breach_close = int(breach["bar_close_ms"])
    keep_exits = bool(ticket_state.get("rs_breach_entry_hinted_before"))
    # 击穿棒本根收盘时产生的非入场类阶段（如回攻右肩学习案例、右肩受阻观察）属于击穿当根，
    # 不算「后续」；入场 / fib / 回踩类机会提示在击穿棒收盘时也一律拦截。
    opportunity = {
        "stage_first_entry_hint", "stage_three_close_left", "stage_first_retest_entry",
        "stage_second_entry_hint", "stage_third_entry_hint", "stage_fourth_entry_hint",
        "stage_rebreak_third_entry", "stage_rs_reject_third_entry", "stage_ltf_preentry_window",
        "stage_pullback",
    }
    protective = set(_T85_RS_EXIT_KINDS) | {
        "stage_reclaim_early_exit", "stage_time_floor_exit", "stage_span_stall_exit",
        "stage_old_runner_force_exit", "stage_reverse_handover",
    }
    out = []
    for c in cands or []:
        if not isinstance(c, dict):
            continue
        cms = _cand_confirm_ms(c)
        kind = str(c.get("kind") or "")
        if cms and cms < breach_close:
            out.append(c)
            continue
        if (
            cms and cms == breach_close
            and kind not in opportunity
            and not kind.startswith("stage_fib_")
        ):
            out.append(c)
            continue
        if keep_exits and str(c.get("kind") or "") in protective:
            out.append(c)
            continue
        ticket_state.setdefault("rs_breach_suppressed_kinds", [])
        k = str(c.get("kind") or "")
        if k not in ticket_state["rs_breach_suppressed_kinds"]:
            ticket_state["rs_breach_suppressed_kinds"].append(k)
    return out



# --------------------------------------------------------------------------- T-95 Bug A
# 双通道生产数据接通：阶段候选此前从未携带 extreme_b_atr_mult / valid_extreme_b /
# two_bar_vol_break，导致内部信号台把真实满足 ≥1.5×ATR 极值 B 或连续 2 根放量实体突破的
# 候选误判为 dual_channel_unmet。这里只补「事实字段」，不改 50 分 / RR / 夹角 / 红牌 / 同簇门槛。
_T95_DUAL_FIELDS = (
    "atr14", "extreme_b_atr_mult", "valid_extreme_b", "two_bar_vol_break", "reclaimed_inside",
)


def _t95_fnum(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _t95_dynamic_neck(x: dict, ticket_state: dict | None, t_ms) -> float | None:
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    t1 = x.get("t1") if x.get("t1") is not None else row.get("t1")
    y1 = x.get("y1") if x.get("y1") is not None else row.get("y1")
    t2 = x.get("t2") if x.get("t2") is not None else row.get("t2")
    y2 = x.get("y2") if x.get("y2") is not None else row.get("y2")
    try:
        import ltf_preentry_split as _LPS
        nk = _LPS.neck_at_time(t1, y1, t2, y2, t_ms)
        if nk is not None:
            return float(nk)
    except Exception:
        pass
    snap = (ticket_state or {}).get("ltf_preentry_snapshot") if isinstance(ticket_state, dict) else None
    if isinstance(snap, dict) and _t95_fnum(snap.get("dynamic_neck")) is not None:
        return float(snap["dynamic_neck"])
    for v in (x.get("neck"), x.get("entry"), row.get("neck"), row.get("official_entry")):
        if _t95_fnum(v) is not None:
            return float(v)
    return None


def _t95_ltf_two_bar_seen(x: dict, ticket_state: dict | None, cands: list) -> bool:
    """Independent read of ltf_two_bar (not only the earliest-trigger label)."""
    srcs = []
    if isinstance(x, dict):
        srcs.append(x.get("ltf_preentry"))
        srcs.append(x)
    if isinstance(ticket_state, dict):
        srcs.append(ticket_state.get("ltf_preentry_snapshot"))
        srcs.append(ticket_state)
    for c in cands or []:
        if isinstance(c, dict):
            srcs.append(c.get("ltf_preentry"))
            for s in c.get("signals") or []:
                if isinstance(s, dict):
                    srcs.append(s.get("ltf_preentry"))
                    srcs.append(s)
    for s in srcs:
        if not isinstance(s, dict):
            continue
        v = s.get("ltf_two_bar")
        if v is True or (isinstance(v, dict) and v):
            return True
        if s.get("ltf_two_bar_seen") is True:
            return True
        if str(s.get("ltf_preentry_trigger") or "").strip() == "ltf_two_bar_body":
            return True
        if str(s.get("trigger") or "").strip() == "ltf_two_bar_body":
            return True
    return False


def compute_dual_channel_facts(x: dict, bars: list, ticket_state: dict | None, cands: list | None = None) -> dict:
    """Real-price, closed-bar dual-channel facts for one ticket (short and long mirror)."""
    import notify_router as _NR
    side = "long" if is_ihs_long(x) else "short"
    step = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    tb = _t95_fnum(x.get("tb"))
    htf = [b for b in (bars or []) if b and len(b) >= 5]
    htf.sort(key=lambda b: int(b[0]))
    post = [b for b in htf if tb is None or int(b[0]) >= int(tb)]
    ltf = None
    ltf_step = None
    try:
        _ltf_tf, ltf_step, ltf = _t85_resolve_ltf(x, bars)
    except Exception:
        ltf = x.get("_ltf_bars") or x.get("_ltf_extreme_bars")
    ltf = [b for b in (ltf or []) if b and len(b) >= 5]
    ltf.sort(key=lambda b: int(b[0]))
    ltf_post = [b for b in ltf if tb is None or int(b[0]) >= int(tb)]
    atr_bars = htf
    atr = bar_atr(atr_bars) if len(atr_bars) >= 2 else None
    if atr is None:
        atr = _t95_fnum(x.get("atr14"))
    last_t = int(post[-1][0]) if post else (int(htf[-1][0]) if htf else None)
    neck = _t95_dynamic_neck(x, ticket_state, last_t)
    facts = {
        "atr14": atr,
        "extreme_b_atr_mult": None,
        "valid_extreme_b": False,
        "two_bar_vol_break": False,
        "reclaimed_inside": None,
        "dual_channel_neck": neck,
        "dual_channel_side": side,
    }
    ext_bars = ltf_post if ltf_post else post
    if ext_bars and neck is not None and atr is not None and atr > 0:
        res = _NR.detect_extreme_b_pullback(ext_bars, side=side, neck=neck, atr14=atr)
        facts["extreme_b_atr_mult"] = res.get("atr_mult")
        facts["valid_extreme_b"] = bool(res.get("ok"))
        facts["reclaimed_inside"] = bool(res.get("reclaimed"))
        facts["extreme_b_price"] = res.get("extreme_b")
    tb_hit = False
    for series in (ltf_post, post):
        if series and neck is not None:
            v = _NR.detect_two_bar_vol_break(series, side=side, neck=neck, start_ms=int(tb) if tb is not None else None)
            if v.get("ok"):
                tb_hit = True
                break
    if not tb_hit and _t95_ltf_two_bar_seen(x, ticket_state, cands or []):
        tb_hit = True
    facts["two_bar_vol_break"] = bool(tb_hit)
    return facts


def attach_dual_channel_facts(x: dict, bars: list, ticket_state: dict | None, cands: list) -> list:
    if not cands:
        return cands
    try:
        import notify_router as _NR
        curated = _NR.NEW_ENTRY_CURATED_KINDS
    except Exception:
        return cands
    targets = [c for c in cands if isinstance(c, dict) and str(c.get("kind") or "") in curated]
    if not targets:
        return cands
    try:
        facts = compute_dual_channel_facts(x, bars, ticket_state, cands)
    except Exception as ex:
        print(f"[WARN] dual-channel facts skip {x.get('event_id')} err={type(ex).__name__}: {ex}", flush=True)
        return cands
    try:
        pullback_kinds = _NR.PULLBACK_WINDOW_STAGE_KINDS
    except Exception:
        pullback_kinds = frozenset()
    for c in targets:
        sigs = [s for s in (c.get("signals") or []) if isinstance(s, dict)]
        for dst in [c] + sigs:
            for k in _T95_DUAL_FIELDS:
                if facts.get(k) is None:
                    continue
                if (
                    k == "valid_extreme_b"
                    and facts.get(k) is False
                    and str(c.get("kind") or "") in pullback_kinds
                ):
                    # 已确认回踩/回测入场阶段原本按种类通过双通道；不写 False 以免改变既有放行。
                    continue
                dst[k] = facts[k]
            if facts.get("extreme_b_price") is not None and dst.get("extreme_b_price") is None:
                dst["extreme_b_price"] = facts["extreme_b_price"]
            dst["dual_channel_facts_wired"] = True
    return cands


def stamp_valid_break_flags(cands: list, ticket_state: dict | None) -> list:
    """Stamp pending / confirmed flags so the webhook router can suppress premature Grok wakes."""
    awaiting = ticket_awaiting_valid_break(ticket_state)
    confirmed = not awaiting
    for c in cands or []:
        if not isinstance(c, dict):
            continue
        c["pending_valid_break"] = bool(awaiting)
        c["valid_break_confirmed"] = bool(confirmed)
        for s in c.get("signals") or []:
            if isinstance(s, dict):
                s["pending_valid_break"] = bool(awaiting)
                s["valid_break_confirmed"] = bool(confirmed)
    return cands


def stamp_payload_valid_break_flags(payload: dict, entry: dict | None = None) -> dict:
    """Fill missing valid-break flags on a wake payload from current ticket state."""
    if not isinstance(payload, dict):
        return payload
    if payload.get("valid_break_confirmed") is True or payload.get("pending_valid_break") is True:
        return payload
    sigs = payload.get("signals") if isinstance(payload.get("signals"), list) else []
    if any(isinstance(s, dict) and (s.get("valid_break_confirmed") is True or s.get("pending_valid_break") is True) for s in sigs):
        return payload
    eid = ""
    for src in [payload, entry or {}] + [s for s in sigs if isinstance(s, dict)]:
        if isinstance(src, dict) and src.get("source_event_id"):
            eid = str(src.get("source_event_id"))
            break
    if not eid:
        return payload
    try:
        state = _load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
        ts = (state.get("tickets") or {}).get(eid)
        snap = (state.get("delivered_tickets") or {}).get(eid)
        awaiting = None
        if isinstance(ts, dict):
            awaiting = ticket_awaiting_valid_break(ts)
        elif isinstance(snap, dict) and "pending_valid_break" in str(snap.get("source") or ""):
            awaiting = True
        if awaiting is None:
            return payload
        payload["pending_valid_break"] = bool(awaiting)
        payload["valid_break_confirmed"] = not bool(awaiting)
        for s in sigs:
            if isinstance(s, dict):
                s["pending_valid_break"] = bool(awaiting)
                s["valid_break_confirmed"] = not bool(awaiting)
    except Exception:
        return payload
    return payload


def emitted_ticket_culled(entry: dict | None, state: dict | None = None, tracked: dict | None = None) -> bool:
    """True when a delayed/follow-up wake belongs to a culled or hard-ruler-failed ticket."""
    ent = entry if isinstance(entry, dict) else {}
    eid = str(ent.get("source_event_id") or "")
    ticket = None
    if eid and isinstance(tracked, dict):
        ticket = tracked.get(eid)
    st = state if isinstance(state, dict) else {}
    if ticket is None and eid:
        saved = st.get("delivered_tickets") if isinstance(st.get("delivered_tickets"), dict) else {}
        ticket = saved.get(eid)
    if isinstance(ticket, dict) and (_ticket_pattern_culled(ticket) or _hard_structure_unqualified(ticket)):
        return True
    path = Path(ent.get("path") or "")
    if path.exists():
        try:
            cand = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cand = None
        if isinstance(cand, dict) and (_ticket_pattern_culled(cand) or _hard_structure_unqualified(cand)):
            return True
        for s in (cand.get("signals") or []) if isinstance(cand, dict) else []:
            if isinstance(s, dict) and (_ticket_pattern_culled(s) or _hard_structure_unqualified(s)):
                return True
    return False


def evaluate_ticket(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    cands = _evaluate_ticket_dispatch(x, bars, cut_ms, ticket_state)
    try:
        cands = attach_dual_channel_facts(x, bars, ticket_state, cands)
    except Exception:
        pass
    try:
        cands = stamp_valid_break_flags(cands, ticket_state)
    except Exception:
        pass
    return cands


def _evaluate_ticket_dispatch(x: dict, bars: list, cut_ms: int, ticket_state: dict) -> list[dict]:
    """Dispatch: 头肩顶做空 uses the original logic; 倒头肩做多 uses the T-53 price mirror."""
    if isinstance(ticket_state, dict) and not rs_breach_invalidate_gate_enabled():
        _rs_breach_gate_rollback(ticket_state)
    _rsb_pre_state = (
        copy.deepcopy(ticket_state)
        if isinstance(ticket_state, dict) and rs_breach_invalidate_gate_enabled()
        and not ticket_state.get("rs_breach_invalidated")
        else None
    )
    if _is_ticket_closed(ticket_state):
        if not (
            isinstance(ticket_state, dict)
            and ticket_state.get("rs_breach_invalidated")
            and ticket_state.get("rs_breach_entry_hinted_before")
            and rs_breach_invalidate_gate_enabled()
        ):
            return []
    pre_nodes = []
    try:
        pre_nodes = _t111_ltf_preentry_nodes(x, bars, cut_ms, ticket_state)
    except Exception as _pre_ex:
        pre_nodes = []
        try:
            print(
                f"[ERROR] scheme-A evaluate failed {x.get('exchange')} {x.get('symbol')} "
                f"tf={x.get('tf')} err={type(_pre_ex).__name__}: {_pre_ex}\n"
                + __import__("traceback").format_exc(),
                flush=True,
            )
        except Exception:
            pass
    relay_nodes = []
    try:
        relay_nodes = _t112_reverse_relay_nodes(x, bars, cut_ms, ticket_state)
    except Exception:
        relay_nodes = []
    if relay_nodes and _is_ticket_closed(ticket_state):
        # 关旧开新：本轮只发交接与底仓离场提醒，不再继续旧票阶段节点。
        cands = list(pre_nodes) + list(relay_nodes)
        return enrich_stage_candidates(x, bars, cands)
    cands = (
        evaluate_ihs_long_ticket(x, bars, cut_ms, ticket_state)
        if is_ihs_long(x)
        else _evaluate_ticket_short(x, bars, cut_ms, ticket_state)
    )
    if pre_nodes:
        cands = list(pre_nodes) + list(cands or [])
    if relay_nodes:
        cands = list(relay_nodes) + list(cands or [])
    cands = t87_annotate_low_volume_break(x, bars, cands)
    cands = _append_post_entry_reclaim_candidates(x, bars, cut_ms, ticket_state, cands)
    # T-93 大小周期分工去重：已由小周期覆盖的回攻颈线/右肩观察，大周期不再重复发同类观察通知
    _has_ltf_reclaim = bool(
        ticket_state.get("t85_ltf_reclaim_emitted")
        or ticket_state.get("ltf_neck_reclaim_confirmed")
        or any(isinstance(c, dict) and c.get("kind") == "stage_ltf_neck_reclaim_success" for c in cands)
    )
    _has_ltf_strong_vol = bool(
        ticket_state.get("t85_rs_strong_vol_warned")
        or any(isinstance(c, dict) and c.get("kind") == "stage_ltf_rs_strong_vol_warn" for c in cands)
    )
    _has_ltf_rs_reject = bool(ticket_state.get("t85_rs_reject_emitted"))
    filtered = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        k = str(c.get("kind") or "")
        if _has_ltf_reclaim and k == "stage_neck_reclaim_warn":
            continue
        if _has_ltf_strong_vol and k == "stage_rs_reject_second_entry":
            continue
        if _has_ltf_rs_reject and k == "stage_rs_reject_second_entry":
            _key_s = str(c.get("_key") or "")
            _sid_s = str(((c.get("signals") or [{}])[0]).get("signal_id") or "")
            if "rsrej35|" in _key_s or "rsrej35|" in _sid_s:
                continue
        filtered.append(c)
    filtered = _filter_pre_entry_noise(ticket_state, filtered)
    try:
        import notify_display_policy as _NDP
        _row = x.get("row") if isinstance(x.get("row"), dict) else {}
        for _c in filtered:
            if not isinstance(_c, dict):
                continue
            for _k in (
                "pattern_quality_tier", "score100_pattern", "score100_volume",
                "score100_rsi", "score100_macd", "score100", "score100_total",
                "score100_summary_line", "score100_passed",
            ):
                if _c.get(_k) is None:
                    _c[_k] = x.get(_k) if x.get(_k) is not None else _row.get(_k)
            _NDP.apply_weak_label(_c)
    except Exception:
        pass
    step_ms = int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000))
    try:
        filtered = apply_rs_breach_invalidate_gate(x, bars, ticket_state, filtered)
        if (
            _rsb_pre_state is not None
            and ticket_state.get("rs_breach_invalidated")
            and not ticket_state.get("rs_breach_entry_hinted_before")
            and ticket_state.get("closed_reason") in (None, RS_BREACH_TERMINAL_REASON)
        ):
            # 评估过程可能已写入 first_entry_hinted / fib_emitted 等阶段标记；终结时回滚到评估前快照，
            # 仅保留本门写入的 rs_breach_* 与终结标记，保证开关关闭后能完整恢复旧行为。
            _keep = {k: v for k, v in ticket_state.items()
                     if k.startswith("rs_breach_") or k in ("closed", "closed_reason", "terminal_reason",
                                                          "closed_at_ms", "no_more_entry")}
            ticket_state.clear()
            ticket_state.update(copy.deepcopy(_rsb_pre_state))
            if _rsb_pre_state.get("no_more_entry"):
                _keep["rs_breach_prev_no_more_entry"] = True
            ticket_state.update(_keep)
    except Exception as _rsb_ex:
        print(f"[ERROR] rs breach gate failed {x.get('event_id')} err={type(_rsb_ex).__name__}: {_rsb_ex}", flush=True)
    cands = order_and_dedup_stage_candidates(filtered, ticket_id=str(x.get("event_id") or ""), step_ms=step_ms)
    _extra_annotate = [
        c for c in cands
        if isinstance(c, dict) and c.get("kind") in (
            T86_INTRABAR_RS_KIND, "stage_reclaim_warn_no_add", "stage_reclaim_early_exit",
            "stage_ltf_rs_strong_vol_warn",
            "stage_ltf_preentry_window",
            "stage_ltf_preentry_cancel",
            "stage_reverse_incubating",
            "stage_reverse_handover",
            "stage_old_runner_force_exit",
        )
    ]
    if _extra_annotate:
        try:
            import notify_rr_text as _RRT
            _RRT.annotate_stage_candidates(x, bars, ticket_state, _extra_annotate)
        except Exception:
            pass
    try:
        attach_stage_chart_spec(x, cands, bars=bars)
    except Exception:
        pass
    return cands

_PX_RE_ENTRY = __import__("re").compile(r"官方入场\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)")
_PX_RE_STOP = __import__("re").compile(r"官方止损\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)")
_PX_RE_TP1 = __import__("re").compile(r"TP1\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)")


def _parse_stage_prices_from_text(text: str) -> dict:
    out = {}
    blob = str(text or "")
    m = _PX_RE_ENTRY.search(blob)
    if m:
        out["entry"] = m.group(1)
    m = _PX_RE_STOP.search(blob)
    if m:
        out["stop"] = m.group(1)
    m = _PX_RE_TP1.search(blob)
    if m:
        out["tp1"] = m.group(1)
    return out


def _fill_stage_merge_prices(row: dict, cand: dict, sig: dict, state: dict) -> dict:
    """Fill official entry/stop/TP1 from ticket snapshots when stage signals omit prices."""
    sources = [row, sig, cand]
    eid = str(row.get("_source_event_id") or sig.get("source_event_id") or "")
    delivered = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    if eid and isinstance(delivered.get(eid), dict):
        sources.append(delivered[eid])
        nested = delivered[eid].get("row")
        if isinstance(nested, dict):
            sources.append(nested)
    else:
        ex = str(row.get("exchange") or "").lower()
        sym = str(row.get("symbol") or "").upper()
        tf = str(row.get("tf") or "").lower()
        for snap in delivered.values():
            if not isinstance(snap, dict):
                continue
            if str(snap.get("exchange") or "").lower() == ex and str(snap.get("symbol") or "").upper() == sym:
                if not tf or str(snap.get("tf") or snap.get("timeframe") or "").lower() in ("", tf):
                    sources.append(snap)
                    if isinstance(snap.get("row"), dict):
                        sources.append(snap["row"])
                    break
    def _pick(*keys):
        for src in sources:
            if not isinstance(src, dict):
                continue
            for k in keys:
                if src.get(k) is not None:
                    return src.get(k)
        return None
    if row.get("entry") is None:
        row["entry"] = _pick("official_entry", "entry")
    if row.get("stop") is None:
        row["stop"] = _pick("stop")
    if row.get("tp1") is None:
        row["tp1"] = _pick("tp1", "target_1h")
    parsed = _parse_stage_prices_from_text(str(cand.get("text") or sig.get("text") or ""))
    if row.get("entry") is None and parsed.get("entry") is not None:
        row["entry"] = parsed["entry"]
    if row.get("stop") is None and parsed.get("stop") is not None:
        row["stop"] = parsed["stop"]
    if row.get("tp1") is None and parsed.get("tp1") is not None:
        row["tp1"] = parsed["tp1"]
    row["official_entry"] = row.get("official_entry") or row.get("entry")
    row["target_1h"] = row.get("target_1h") or row.get("tp1")
    return row


def _merge_cross_exchange_wakes(state: dict, wake_queue: list, log=None) -> list:
    """Same coin / tf / side / kind across Binance and OKX: wake only the primary card."""
    if len(wake_queue) < 2:
        return wake_queue
    try:
        import cross_exchange_merge as CEM
        import notify_idempotency as NI
    except Exception:
        return wake_queue
    loaded = []
    for k in wake_queue:
        ent = state.get("emitted", {}).get(k) or {}
        path = Path(ent.get("path") or "")
        if not path.exists():
            loaded.append((k, None, ent))
            continue
        try:
            cand = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cand = None
        loaded.append((k, cand, ent))
    groups: dict[tuple, list] = {}
    passthrough = []
    for k, cand, ent in loaded:
        if not isinstance(cand, dict):
            passthrough.append(k)
            continue
        sig = (cand.get("signals") or [{}])[0] if cand.get("signals") else cand
        if not isinstance(sig, dict):
            passthrough.append(k)
            continue
        row = {
            "exchange": sig.get("exchange") or ent.get("exchange"),
            "symbol": sig.get("symbol") or ent.get("symbol"),
            "tf": sig.get("timeframe") or ent.get("tf"),
            "side": sig.get("side") or cand.get("side"),
            "pattern": sig.get("pattern") or cand.get("pattern"),
            "signal_id": sig.get("signal_id") or cand.get("signal_id"),
            "kind": cand.get("kind") or ent.get("kind"),
            "break_vol_ratio": sig.get("break_vol_ratio") or cand.get("break_vol_ratio"),
            "current": sig.get("current") or sig.get("close"),
            "entry": sig.get("entry") or sig.get("official_entry"),
            "stop": sig.get("stop"),
            "tp1": sig.get("tp1") or sig.get("target_1h"),
            "text": cand.get("text") or sig.get("text"),
            "signals": cand.get("signals"),
            "_wake_key": k,
            "_cand": cand,
            "_source_event_id": sig.get("source_event_id") or cand.get("source_event_id"),
        }
        _fill_stage_merge_prices(row, cand, sig, state)
        kind_s = str(row.get("kind") or "")
        family = "reclaim" if kind_s in {
            "stage_ltf_neck_retest_start", "stage_ltf_rs_retest_start",
            "stage_reclaim_warn_no_add", "stage_high_vol_up_warn",
            "stage_ltf_rs_strong_vol_warn", "stage_neck_reclaim_warn",
            "stage_ltf_neck_reclaim_success", "stage_ltf_rs_reclaim_success",
            "stage_reclaim_early_exit",
        } else kind_s
        gk = CEM.group_key(row) + (family,)
        groups.setdefault(gk, []).append(row)
    keep = list(passthrough)
    for _gk, items in groups.items():
        exchanges = {str(r.get("exchange") or "").lower() for r in items}
        if len(items) < 2 or len(exchanges) < 2:
            keep.extend(r["_wake_key"] for r in items)
            continue
        primary = CEM.pick_primary(items)
        others = [r for r in items if r.get("_wake_key") != primary.get("_wake_key")]
        cand = primary["_cand"]
        unit_lines = []
        try:
            unit_lines = CEM.unit_diff_lines(primary, others)
        except Exception:
            unit_lines = []
        lines = unit_lines or [CEM.comparison_line(r) for r in others]
        if lines:
            cand["text"] = str(cand.get("text") or "").rstrip() + "\n" + "\n".join(lines)
            if cand.get("signals"):
                cand["signals"][0]["text"] = cand["text"]
            path = Path((state["emitted"].get(primary["_wake_key"]) or {}).get("path") or "")
            if path:
                _atomic_write(path, cand)
        keep.append(primary["_wake_key"])
        # Mark the suppressed venue so the other workflow does not send it later.
        # T-95 Bug B：绝不在主通知发送之前写入 xex|... 共享键（否则主通知会被自己预写的
        # 记录判为重复而两个渠道都不发）。被合并方的去重键先附着在主通知上，
        # 等主通知实际发送成功后再统一落盘；发送失败则不写，并恢复可重试状态。
        peer_keys = []
        peer_wake_keys = []
        already_real = False
        try:
            already_real = bool(NI.payload_already_sent(cand))
        except Exception:
            already_real = False
        for r in others:
            ok = r["_wake_key"]
            ent = state["emitted"].get(ok) or {}
            ent["push"] = False
            ent["cross_exchange_merged_into"] = primary["_wake_key"]
            ent["wake_attempted"] = True
            ent["wake_status"] = "cross_exchange_merged"
            state["emitted"][ok] = ent
            peer_wake_keys.append(ok)
            peer_keys.extend(NI.keys_from_payload(r.get("_cand")))
            try:
                if NI.payload_already_sent(r.get("_cand")):
                    already_real = True
            except Exception:
                pass
        p_ent = state["emitted"].get(primary["_wake_key"]) or {}
        if peer_keys:
            prev = list(p_ent.get("xex_merged_peer_keys") or [])
            for kk in peer_keys:
                if kk and kk not in prev:
                    prev.append(kk)
            p_ent["xex_merged_peer_keys"] = prev
            prevw = list(p_ent.get("xex_merged_peer_wake_keys") or [])
            for kk in peer_wake_keys:
                if kk not in prevw:
                    prevw.append(kk)
            p_ent["xex_merged_peer_wake_keys"] = prevw
        if already_real:
            # 另一边此前已真实发送：按原规则保留去重，主通知不再重复发。
            p_ent["xex_merge_peer_already_sent"] = True
        state["emitted"][primary["_wake_key"]] = p_ent
        if log:
            log(f"cross-exchange merge kind={primary.get('kind')} primary={primary.get('exchange')} peers={len(others)}")
    # Preserve original order.
    keep_set = set(keep)
    return [k for k in wake_queue if k in keep_set]


def _prepare_wake_batch(state: dict, wake_queue: list, log=None) -> list:
    """Label clusters / weak patterns and sort the pending webhook batch.

    Quality ranks above neck proximity. Does not change hard-gate pass/fail.
    """
    if not wake_queue:
        return wake_queue
    try:
        import notify_display_policy as NDP
    except Exception:
        return wake_queue
    loaded = []
    passthrough = []
    for k in wake_queue:
        ent = state.get("emitted", {}).get(k) or {}
        path = Path(ent.get("path") or "")
        if not path.exists():
            passthrough.append(k)
            continue
        try:
            cand = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            passthrough.append(k)
            continue
        if not isinstance(cand, dict):
            passthrough.append(k)
            continue
        cand["_wake_key"] = k
        loaded.append(cand)
    if not loaded:
        return wake_queue
    prepared = NDP.prepare_push_batch(loaded, record=True, state=state)
    try:
        import notify_router as _NR_BATCH
        if _NR_BATCH.signal_room_curated_gate_enabled():
            prepared = _NR_BATCH.select_signal_room_cluster_leaders(prepared)
    except Exception:
        pass
    key_order = [c.get("_wake_key") for c in prepared if c.get("_wake_key")]
    for cand in prepared:
        k = cand.get("_wake_key")
        cand.pop("_wake_key", None)
        path = Path((state.get("emitted", {}).get(k) or {}).get("path") or "")
        if path:
            _atomic_write(path, cand)
    if log:
        log(f"display-policy batch n={len(prepared)} cluster={sum(1 for c in prepared if c.get('cluster_related'))}")
    return passthrough + [k for k in key_order if k]


def run_followup(*, log=None, enqueue: bool = True, dry_report_only: bool = False,
                 wake: bool = True, post_fn=None, first_valid_break_only: bool | None = None) -> dict:
    def _log(msg: str):
        if log:
            log(msg)
        else:
            print(msg, flush=True)

    cut = ensure_cutover()
    cut_ms = int(cut["cutover_start_ms"])
    now_ms = int(time.time() * 1000)
    state = _load_stage_state({"emitted": {}, "tickets": {}, "delivered_tickets": {}})
    state.setdefault("emitted", {})
    state.setdefault("tickets", {})
    state.setdefault("delivered_tickets", {})
    try:
        import notify_display_policy as _NDP
        _NDP.bind_stage_state(state)
    except Exception:
        pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DIR.parent.name == "notify_runtime":  # T-76：保持 notify_runtime 为 0700
        try:
            os.chmod(OUT_DIR.parent, 0o700)
        except OSError:
            pass
    tracked, skipped = load_tracked(now_ms)
    # T-68: 合并持久化在 state["delivered_tickets"] 中的主扫已送达票，防止云端无 delivery.sqlite 时跨轮丢失跟踪
    seen_eids = {str(x.get("event_id")) for x in tracked}
    saved_deliv = state.get("delivered_tickets") if isinstance(state.get("delivered_tickets"), dict) else {}
    for eid, snap in list(saved_deliv.items()):
        if not isinstance(snap, dict):
            continue
        d_ms = int(snap.get("delivered_ms") or 0)
        if d_ms <= 0 or now_ms - d_ms > LOOKBACK_MS:
            saved_deliv.pop(eid, None)
            continue
        if str(eid) not in seen_eids and snap.get("tf") in STEP:
            if _hard_structure_unqualified(snap):
                _log(
                    f"stage-tracking skip hard_structure_unqualified "
                    f"{snap.get('exchange')} {snap.get('symbol')} {eid}"
                )
                continue
            tracked.append(dict(snap))
            seen_eids.add(str(eid))
    for x in tracked:
        if x.get("source") != "intrabar_touch":
            eid = str(x["event_id"])
            saved_deliv[eid] = {
                k: x.get(k) for k in (
                    "event_id", "signal_id", "exchange", "symbol", "tf", "step",
                    "side", "pattern", "source", "t1", "y1", "t2", "y2", "tb", "rs_t", "L_ms",
                    "stop", "entry", "tp1", "tp2", "rs", "rs_low", "rs_high", "head_low",
                    "valid_until_shanghai", "delivered_ms", "notification_id",
                    "neck_note", "fib_ext",
                    "L", "H", "R", "lt", "rt", "break_i", "H_ms", "R_ms",
                    "span_left", "span_head", "span_right",
                    "sym_span_left", "sym_span_head", "sym_span_right",
                    "pattern_cull", "pattern_cull_scope", "culled_pattern",
                    "pattern_cull_status", "H_time", "R_time", "L_time",
                ) if x.get(k) is not None
            }
            saved_deliv[eid].update(ticket_display_context(x))
            saved_deliv[eid]["row"] = {
                k: (x.get("row") or {}).get(k) for k in (
                    "exchange", "symbol", "side", "pattern", "direction", "stop",
                    "official_entry", "entry", "target_1h", "target_15h", "fib_ext",
                    "rs_high", "rs_low", "head_low", "y1", "y2", "valid_until_shanghai",
                ) if isinstance(x.get("row"), dict) and (x.get("row") or {}).get(k) is not None
            }
            saved_deliv[eid]["row"].update(ticket_display_context(x))
    state["delivered_tickets"] = saved_deliv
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

    def _detect_terminal_reason(x_item: dict, b_list: list, now_t: int) -> str | None:
        side_t = _ticket_side(x_item)
        stop_v = x_item.get("stop")
        tb_ms = int(x_item["tb"])
        for b in b_list or []:
            if int(b[0]) <= tb_ms:
                continue
            hi_v, lo_v = float(b[2]), float(b[3])
            if stop_v is not None:
                if (side_t == "short" and hi_v >= float(stop_v)) or (side_t == "long" and lo_v <= float(stop_v)):
                    return "stop_hit"
            tp1_v = x_item.get("tp1")
            if tp1_v is None and isinstance(x_item.get("row"), dict):
                tp1_v = (x_item.get("row") or {}).get("target_1h")
            if tp1_v is not None:
                if (side_t == "short" and lo_v <= float(tp1_v)) or (side_t == "long" and hi_v >= float(tp1_v)):
                    return "tp1_hit"
        if now_t > tb_ms + (NRT.HORIZON_BARS + 2) * int(x_item["step"]):
            return "horizon_expired"
        return None

    # Retire any stale non-tradable intrabar/delivered tickets persisted in state["tickets"]
    for _st_tid, _st_rec in list(state["tickets"].items()):
        if not isinstance(_st_rec, dict) or _is_terminal_reason(_st_rec.get("terminal_reason")):
            continue
        if isinstance(_st_tid, str) and _st_tid.startswith("intrabar|"):
            _parts = _st_tid.split("|")
            if len(_parts) >= 3 and not _is_contract_tradable(_parts[1], _parts[2]):
                _st_rec["terminal_reason"] = "contract_not_tradable"
                _st_rec["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
                state["tickets"][_st_tid] = _st_rec

    skipped_terminal = 0
    # first_valid_break_only=False is the unique-sender override used by
    # hs-stage-watch-fast. Any other skip-mode call must neither generate nor
    # wake stage_* webhooks.
    skip_stage_send = False
    if first_valid_break_only is False:
        skip_stage_send = False
    elif first_valid_break_only is True or chain_skip_stage_webhook():
        skip_stage_send = True
    if skip_stage_send:
        _atomic_write(STATE_PATH, state)
        report["skipped_stage_send"] = True
        _log(
            f"stage-tracking followup skipped on hs-scan-chain "
            f"tracked={report['tracked']} delivered={len(saved_deliv)}; "
            f"hs-stage-watch-fast is the unique stage_* sender"
        )
        return report
    try:
        import prebreak_watch_pool as PWP
        _pool_rep = PWP.evaluate_pool(
            state=state,
            post_fn=(post_fn if (wake and post_fn and not dry_report_only) else None),
            log=_log,
        )
        report["prebreak_watch"] = _pool_rep
        if _pool_rep.get("errors"):
            report.setdefault("errors", []).extend(_pool_rep.get("errors") or [])
    except Exception as _pwp_ex:
        report.setdefault("errors", []).append(f"prebreak:{type(_pwp_ex).__name__}:{_pwp_ex}")
        _log(
            f"[ERROR] prebreak watch pool evaluate failed err={type(_pwp_ex).__name__}: {_pwp_ex}\n"
            + __import__("traceback").format_exc()
        )
    for x in tracked:
        tid = x["event_id"]
        ticket_state = dict(state["tickets"].get(tid) or {})
        if _hard_structure_unqualified(x):
            _log(
                f"stage-tracking skip hard_structure_unqualified "
                f"{x.get('exchange')} {x.get('symbol')} {tid}"
            )
            continue
        if _ticket_pattern_culled(x):
            if not _is_terminal_reason(ticket_state.get("terminal_reason")):
                ticket_state["terminal_reason"] = "culled_pattern"
                ticket_state["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
                ticket_state["cull_locks_head"] = False
                state["tickets"][tid] = ticket_state
            saved_deliv.pop(str(tid), None)
            skipped_terminal += 1
            _log(
                f"stage-tracking skip culled_pattern "
                f"{x.get('exchange')} {x.get('symbol')} {tid} "
                f"scope={x.get('pattern_cull_scope') or (x.get('row') or {}).get('pattern_cull_scope')}"
            )
            continue
        if not _is_contract_tradable(x.get("exchange"), x.get("symbol")):
            if not _is_terminal_reason(ticket_state.get("terminal_reason")):
                ticket_state["terminal_reason"] = "contract_not_tradable"
                ticket_state["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
                state["tickets"][tid] = ticket_state
            saved_deliv.pop(str(tid), None)
            skipped_terminal += 1
            continue
        _reopen_record_only_left(state, ticket_state, tid)
        if not rs_breach_invalidate_gate_enabled():
            _rs_breach_gate_rollback(ticket_state)
        if _is_ticket_closed(ticket_state) and not (
            rs_breach_invalidate_gate_enabled()
            and ticket_state.get("rs_breach_invalidated")
            and ticket_state.get("rs_breach_entry_hinted_before")
        ):
            skipped_terminal += 1
            continue
        if now_ms > int(x["tb"]) + (NRT.HORIZON_BARS + 8) * int(x["step"]):
            ticket_state["terminal_reason"] = "horizon_expired_stale"
            ticket_state["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
            state["tickets"][tid] = ticket_state
            skipped_terminal += 1
            continue
        try:
            import reverse_relay as _RR
            _RR.attach_peer_onto_ticket(x, state)
        except Exception:
            pass
        try:
            bars = fetch_bars(x, now_ms)
        except Exception as ex:
            report["errors"].append({"event_id": x["event_id"], "error": f"fetch:{type(ex).__name__}:{ex}"[:160]})
            continue
        if _ticket_pattern_culled(x, bars=bars):
            if not _is_terminal_reason(ticket_state.get("terminal_reason")):
                ticket_state["terminal_reason"] = "culled_pattern"
                ticket_state["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
                ticket_state["cull_locks_head"] = False
                state["tickets"][tid] = ticket_state
            saved_deliv.pop(str(tid), None)
            skipped_terminal += 1
            _log(
                f"stage-tracking skip culled_pattern after bar recheck "
                f"{x.get('exchange')} {x.get('symbol')} {tid}"
            )
            continue
        try:
            cands = evaluate_ticket(x, bars, cut_ms, ticket_state)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"eval:{type(ex).__name__}:{ex}"[:160]})
            report["errors"].append({"event_id": tid, "trace": traceback.format_exc()[-300:]})
            continue
        try:
            cands = t57b_apply(x, bars, ticket_state, cands)  # T-57b：记录各档参考价并按真实触发价双情景核算
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"t57b:{type(ex).__name__}:{ex}"[:160]})
        try:  # 三栋 2026-12-19 09:57：每条阶段通知带具体盈亏比；加仓节点带加仓后合并盈亏比。只展示。
            import notify_rr_text as _RRT
            cands = _RRT.annotate_stage_candidates(x, bars, ticket_state, cands)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"rr_text:{type(ex).__name__}:{ex}"[:160]})
        cands = t87_annotate_low_volume_break(x, bars, cands)  # T-87：评分行补齐后再核一次量能分（幂等，只标注）
        try:  # T-97：封版前轻量标注（弱结构黄灯/分阶段量能/BTC 大盘/夜盘免盯盘），只标注不拦单
            import freeze_annotations as _FZA
            cands = _FZA.annotate_candidates(x, bars, cands)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"freeze_annotations:{type(ex).__name__}:{ex}"[:160]})
        try:  # PR17：弱形态即使贴颈可入也强制标「弱形慎试」，只改展示不改硬门
            import notify_display_policy as _NDP
            _row = x.get("row") if isinstance(x.get("row"), dict) else {}
            for _c in cands:
                if not isinstance(_c, dict):
                    continue
                for _k in (
                    "pattern_quality_tier", "score100_pattern", "score100_volume",
                    "score100_rsi", "score100_macd", "score100", "score100_total",
                    "score100_summary_line", "score100_passed",
                    "htf_supports_short", "htf_supports_long", "btc_wind", "btc_line",
                ):
                    if _c.get(_k) is None:
                        _c[_k] = x.get(_k) if x.get(_k) is not None else _row.get(_k)
                _NDP.apply_weak_label(_c)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"weak_label:{type(ex).__name__}:{ex}"[:160]})
        try:  # T-84/T-93：阶段通知附图——精简 chart_spec 放 signal 最前并动态刷新 last_open_ms
            x["_eval_bars"] = bars
            attach_stage_chart_spec(x, cands)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"chart_spec:{type(ex).__name__}:{ex}"[:160]})
        finally:
            x.pop("_eval_bars", None)
        cands = apply_stale_backfill_guard(cands, x, now_ms, bars=bars)
        cands = order_and_dedup_stage_candidates(
            cands,
            ticket_id=str(tid),
            step_ms=int(x.get("step") or STEP.get(str(x.get("tf") or "").lower(), 900_000)),
        )
        cur_term = ticket_state.get("terminal_reason")
        term = cur_term if _is_terminal_reason(cur_term) else _detect_terminal_reason(x, bars, now_ms)
        if term:
            ticket_state["terminal_reason"] = term
            ticket_state["terminal_at"] = dt.datetime.now(NRT.CST).isoformat(timespec="seconds")
        try:  # PR-4: 1H 专属 E1/E2 早退预警与对照记账（只记录，不发通知、不平仓、不改任何硬门）
            if str(x.get("tf") or "").lower() == "1h":
                import early_exit_1h as _EE1H
                _EE1H.apply_to_ticket(x, bars, ticket_state, now_ms=now_ms)
        except Exception as ex:
            report["errors"].append({"event_id": tid, "error": f"early_exit_1h:{type(ex).__name__}:{ex}"[:160]})
        state["tickets"][tid] = ticket_state
        item = {"event_id": tid, "symbol": x["symbol"], "tf": x["tf"], "exchange": x["exchange"],
                "ticket": ticket_state, "candidates": []}
        for cand in cands:
            _attach_original_entry_window(
                cand, {"source_event_id": str(tid)}, state,
                tracked={str(tid): x}, log=_log,
            )
            meta = _emit(store, state, report, wake_queue, cand,
                         meta_extra={"symbol": x["symbol"], "exchange": x["exchange"], "tf": x["tf"]})
            if meta:
                item["candidates"].append(meta)
        report["results"].append(item)

    if wake and store is not None:
        _wake_tracked = {str(t.get("event_id")): t for t in tracked if isinstance(t, dict)}
        for k, ent in state["emitted"].items():
            if ent.get("notification_id") and not ent.get("wake_attempted") and ent.get("push", True) and k not in wake_queue:
                if skip_stage_send and is_stage_webhook_kind(ent.get("kind")):
                    continue
                if emitted_ticket_culled(ent, state=state, tracked=_wake_tracked):
                    ent["wake_attempted"] = True
                    ent["wake_status"] = "culled_pattern_skip"
                    state["emitted"][k] = ent
                    _log(f"stage-track skip delayed wake key={k}; culled or hard-ruler ticket")
                    continue
                wake_queue.append(k)
        wake_queue = _merge_cross_exchange_wakes(state, wake_queue, _log)
        try:
            import expired_signal_room_filter as _ESF
            if _ESF.enabled():
                _filter_tracked = {str(t.get("event_id")): t for t in tracked if isinstance(t, dict)}
                for _fk in wake_queue:
                    _fe = state["emitted"].get(_fk) or {}
                    if _fe.get("path"):
                        _fp = Path(_fe["path"])
                        if _fp.exists():
                            _fc = json.loads(_fp.read_text(encoding="utf-8"))
                            if isinstance(_fc, dict):
                                _attach_original_entry_window(_fc, _fe, state, tracked=_filter_tracked, log=_log)
                                _atomic_write(_fp, _fc)
        except Exception as _fe_ex:
            _log(f"[notify-filter] batch context skip err={type(_fe_ex).__name__}")
        wake_queue = _prepare_wake_batch(state, wake_queue, _log)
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
                import expired_signal_room_filter as _ESF_SEND
                if _ESF_SEND.enabled():
                    def _context_post(payload, *args, _fn=fn, _ent=ent, **kw):
                        _attach_original_entry_window(
                            payload, _ent, state,
                            tracked={str(t.get("event_id")): t for t in tracked if isinstance(t, dict)},
                            log=_log,
                        )
                        try:
                            if _ESF_SEND.evaluate(payload):
                                _ent["signal_room_filter_reason"] = _ESF_SEND.REASON
                            else:
                                _ent.pop("signal_room_filter_reason", None)
                        except Exception:
                            pass
                        return _fn(payload, *args, **kw)
                    res = wake_candidate(k, ent, _context_post, _log)
                else:
                    res = wake_candidate(k, ent, fn, _log)
                report["wakes"].append(res)
                _atomic_write(STATE_PATH, state)

    try:
        import notify_display_policy as _NDP
        _NDP.persist_review(_NDP.load_persisted_review(state=state), state=state)
        _NDP.bind_stage_state(None)
    except Exception:
        pass
    _atomic_write(STATE_PATH, state)
    _atomic_write(OUT_DIR / "last_report.json", {
        **{k: report[k] for k in report if k != "results"},
        "n_results": len(report["results"]),
        "skipped_sample": skipped[:20],
        "results": report["results"],
    })
    report["skipped_terminal"] = skipped_terminal
    _log(
        f"stage-tracking followup tracked={report['tracked']} skipped={len(skipped)} skipped_terminal={skipped_terminal} "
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
    print(json.dumps({k: rep[k] for k in rep if k != "results"}, ensure_ascii=False, indent=2, default=str))


# --------------------------------------------------------------------------- T-57b
_STAGE_CASH_BY_KIND = {
    "stage_first_entry_hint": "15",
    "stage_three_close_left": "15",
    "stage_first_retest_entry": "15",
    "stage_ltf_preentry_window": "15",
    "stage_second_entry_hint": "30",
    "stage_retest_fail_nonideal": "30",
    "stage_third_entry_hint": "50",
    "stage_rebreak_third_entry": "30",
    "stage_fourth_entry_hint": "20",
    "stage_rs_reject_third_entry": "50",
}
_BLOCK_MARKS = ("\n四档综合加仓核算", "\n三档综合加仓核算", "\n仓位核算")
_TIER_INDEX_BY_KIND = {
    "stage_first_entry_hint": 1,
    "stage_three_close_left": 1,
    "stage_first_retest_entry": 1,
    "stage_ltf_preentry_window": 1,
    "stage_second_entry_hint": 2,
    "stage_retest_fail_nonideal": 2,
    "stage_rebreak_third_entry": 2,
    "stage_third_entry_hint": 3,
    "stage_rs_reject_third_entry": 3,
    "stage_fourth_entry_hint": 4,
}


def _bar_close_at(bars: list, close_ms: int, step: int):
    for b in bars or []:
        if int(b[0]) + int(step) == int(close_ms):
            return float(b[4])
    return None


def _run_scenario(x: dict, cash: str, price, prior: dict | None, locked, p1, tight, tier_index: int | None = None) -> tuple[dict | None, str | None]:
    if price is None or x.get("stop") is None:
        return None, "缺触发价或止损"
    ex = "okx" if (x.get("exchange") or "").lower() in ("okx", "okex") else "binance"
    side = _ticket_side(x)
    tf, sc, rr = _ticket_tf_score_rr(x, entry_override=price)
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    cmd = [py, str(THREE_STAGE_PY), "--exchange", ex, "--symbol", x.get("symbol") or "", "--side", side,
           "--entry", str(price), "--stop", str(x.get("stop")), "--tf", tf, "--scenario", str(cash), "--json"]
    if tier_index is not None:
        cmd += ["--tier-index", str(tier_index)]
    if sc is not None:
        cmd += ["--score100", str(sc)]
    if rr is not None:
        cmd += ["--rr", str(rr)]
    if prior and prior.get("size") is not None and prior.get("avg") is not None:
        cmd += ["--prior-size", str(prior["size"]), "--prior-avg", str(prior["avg"])]
        if prior.get("basis"):
            cmd += ["--prior-basis", str(prior["basis"])]
    if locked not in (None, ""):
        cmd += ["--locked", str(locked)]
    if p1 not in (None, ""):
        cmd += ["--p1", str(p1)]
    if tight not in (None, ""):
        cmd += ["--tight-stop", str(tight)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=SIZE_FETCH_TIMEOUT_S)
        out = (p.stdout or "").strip()
        data = json.loads(out) if out.startswith("{") else None
        if not data or "official" not in data:
            return None, "核算未通过"
        data["_exchange"] = ex
        return data, None
    except subprocess.TimeoutExpired:
        return None, f"取数超时{SIZE_FETCH_TIMEOUT_S}秒"
    except Exception as exn:
        return None, type(exn).__name__


def tight_protection_stop(x: dict, bars: list, ticket_state: dict, p3, side: str):
    """T-57b read-only tightened protection stop for stage 3 (never looser than official).
    short: min(official, retest high + 0.5×ATR); long: max(official, retest low − 0.5×ATR)."""
    try:
        official = float(x["stop"])
        atr = bar_atr(bars)
        if atr is None or atr <= 0 or p3 is None:
            return None
        if side == "short":
            ext = ticket_state.get("last_fail_high")
            if ext is None:
                return None
            cand = float(ext) + 0.5 * float(atr)
            return cand if (cand < official and cand > float(p3)) else None
        ext = ticket_state.get("last_fail_low")
        if ext is None:
            return None
        cand = float(ext) - 0.5 * float(atr)
        return cand if (cand > official and cand < float(p3)) else None
    except Exception:
        return None


def _swap_block(text: str, block: str) -> str:
    return _replace_sizing_preserving_tail(text, block, _BLOCK_MARKS)


def t57b_apply(x: dict, bars: list, ticket_state: dict, cands: list[dict]) -> list[dict]:
    """Persist per-stage reference prices / planned sizes and rewrite stage 30/50 sizing blocks
    with the two-scenario calculation at the real trigger price. Never raises."""
    try:
        side = _ticket_side(x)
        rec = ticket_state.setdefault("t57b_stages", {})
        step = int(x.get("step") or STEP.get(x.get("tf"), 900_000))
        for c in cands or []:
            cash = _STAGE_CASH_BY_KIND.get(c.get("kind"))
            if not cash:
                continue
            sig = (c.get("signals") or [{}])[0]
            cms = sig.get("confirm_close_ms")
            price = _bar_close_at(bars, cms, step) if cms is not None else None
            if price is None:
                price = x.get("entry")
            xx = dict(x, side=side)
            t_idx = _TIER_INDEX_BY_KIND.get(c.get("kind"))
            if cash == "15" or t_idx == 1:
                data, _why = run_three_stage(dict(xx, entry=price))
                ent = {"price": price, "confirm_close_ms": cms, "stop": x.get("stop")}
                if data:
                    ent["locked"] = data.get("locked_leverage")
                    plan0 = (data.get("cumulative_plan") or [None])[0]
                    if plan0 and (plan0.get("standalone") or {}).get("ok"):
                        ent["size"] = plan0["standalone"]["size"]
                rec["15"] = ent
                rec["1"] = ent
                continue
            if (t_idx == 2 or cash == "30") and not _first_entry_completed(ticket_state):
                c["_push"] = False
                c["second_entry_blocked_unentered"] = True
                continue
            if (t_idx == 2 or cash == "30") and not second_entry_rr_allowed(x, price):
                c["_push"] = False
                c["second_entry_rr_blocked"] = True
                continue
            r1 = rec.get("1") or rec.get("15") or {}
            r2 = rec.get("2") or rec.get("30") or {}
            r3 = rec.get("3") or rec.get("50") or {}
            locked = r1.get("locked")
            p1 = r1.get("price")
            prior = None
            if t_idx == 2 or cash == "30":
                if r1.get("size") is not None:
                    prior = {"size": r1["size"], "avg": r1["price"],
                             "basis": f"第一档轻仓记录：参考价 P1 {_fp(r1['price'])}，计划 {r1['size']}"}
            elif t_idx == 4 or cash == "20":
                if r3.get("combined_size") is not None:
                    prior = {"size": r3["combined_size"], "avg": r3["combined_avg"],
                             "basis": f"按已记录前三档合并：均价 {_fp(float(r3['combined_avg']))}，合计 {r3['combined_size']}"}
                elif r2.get("combined_size") is not None:
                    prior = {"size": r2["combined_size"], "avg": r2["combined_avg"],
                             "basis": f"按已记录前两档合并：均价 {_fp(float(r2['combined_avg']))}，合计 {r2['combined_size']}"}
                elif r1.get("size") is not None:
                    prior = {"size": r1["size"], "avg": r1["price"],
                             "basis": f"仅第一档轻仓有记录：参考价 P1 {_fp(r1['price'])}，计划 {r1['size']}"}
            else:
                if r2.get("combined_size") is not None:
                    prior = {"size": r2["combined_size"], "avg": r2["combined_avg"],
                             "basis": (f"按已记录第一、二档合并：均价 {_fp(float(r2['combined_avg']))}，"
                                        f"合计 {r2['combined_size']}（P1 {_fp(r1.get('price'))}，P2 {_fp(r2.get('price'))}）")}
                elif r2.get("standalone_size") is not None:
                    prior = {"size": r2["standalone_size"], "avg": r2["price"],
                             "basis": f"仅第二档正式仓有记录：按 P2 {_fp(r2['price'])} 单开计划数量"}
                elif r1.get("size") is not None:
                    prior = {"size": r1["size"], "avg": r1["price"],
                             "basis": f"仅第一档轻仓有记录：按第一档参考价 P1 {_fp(r1['price'])} 与第一档计划数量计"}
            tight = tight_protection_stop(xx, bars, ticket_state, price, side) if (t_idx in (3, 4) or cash == "50") else None
            sp, why = _run_scenario(xx, cash, price, prior, locked, p1, tight, tier_index=t_idx)
            label = STAGE_LABEL.get(cash, cash)
            if sp is None:
                block = f"仓位核算（{label}）：暂未取到（{why}），入场前再核。只通知不下单。"
            else:
                block = _three_stage_ns()["format_scenario_text"](sp, sp.get("_exchange"), x.get("symbol"), include_margin=False)
                off = sp.get("official") or {}
                ent = {"price": price, "confirm_close_ms": cms, "stop": x.get("stop"),
                       "locked": sp.get("locked_leverage")}
                c2 = off.get("case2_not_entered") or {}
                if c2.get("ok"):
                    ent["standalone_size"] = c2["size"]
                c1 = off.get("case1_entered") or {}
                comb = c1.get("combined") or {}
                if comb:
                    ent["combined_size"] = comb["size"]
                    ent["combined_avg"] = comb["avg_entry"]
                if tight is not None:
                    ent["tight_stop"] = tight
                rec[cash] = ent
                if t_idx:
                    rec[str(t_idx)] = ent
            # T-90: 三、四档加仓硬门（独立盈亏比 >= 1.0 且前档具备正向保本缓冲）
            if t_idx in (3, 4):
                _prior_avg = float(prior["avg"]) if (isinstance(prior, dict) and prior.get("avg") is not None) else None
                _tp1 = x.get("tp1") if x.get("tp1") is not None else (x.get("row") or {}).get("target_1h")
                _gate = evaluate_tier34_add_gate(
                    side=side, tier_index=t_idx, trigger_price=price,
                    stop_price=x.get("stop"), tp1_price=_tp1, prior_avg_price=_prior_avg,
                )
                c["tier34_add_gate"] = _gate
                if not _gate["allowed"]:
                    c["tier34_add_blocked"] = True
                    _why_gate = "；".join(_gate["reasons"])
                    _gate_banner = (
                        f"【三/四档加仓硬门】仅持仓观察、不建议本档加仓（原因：{_why_gate}）。"
                        f"以下测算仅作持仓参考，不建议追加仓位。"
                    )
                    block = _gate_banner + "\n" + block
            c["text"] = _swap_block(c.get("text") or "", block)
            for s in c.get("signals") or []:
                s["text"] = _swap_block(s.get("text") or "", block)
    except Exception:
        pass
    return cands
