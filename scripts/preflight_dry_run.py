#!/usr/bin/env python3
"""T-83 第三道防线：切产前真实行情干跑校验（只读）。

- 绝不修改生产 state/，绝不发送 webhook（scan_runner._post_webhook_http 被替换为只记录的假出口）。
- 覆盖：15m/1H/4H × 做空/做多 阶段跟踪评估、首破文案、三连收/首次入场、反攻失败加仓、
  未持仓不触发离场、已申报实盘触发离场；所有渲染文案过 notify_guard 严格模式体检。
- --offline：只用内置样本，不访问网络（供 GitHub Actions）。
- 默认：另拉取 OKX 公开 K 线 DGAI-USDT-SWAP 1H/4H 做只读核验；网络失败优雅降级并标注。
- 读取当前活跃跟踪队列（只读），逐票用样本/真实 K 线评估并体检。

退出码 0 = 全部通过；非 0 = 有红线失败。
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest"
for _p in (str(BT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def info(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


CST = dt.timezone(dt.timedelta(hours=8))


def _ms(y, mo, d, h, m=0):
    return int(dt.datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
EXIT = {"stage_time_floor_exit", "stage_span_stall_exit"}


def _dgai_ticket(tf="4h", side="short", **extra):
    step = STEP[tf]
    tb = _ms(2026, 12, 19, 0)
    tk = dict(event_id=f"preflight-{tf}-{side}", signal_id=f"okx|DGAI-USDT-SWAP|{tf}|pf|可入场",
              exchange="okx", symbol="DGAI-USDT-SWAP", tf=tf, step=step, side=side,
              pattern="ihs" if side == "long" else "hs",
              t1=_ms(2026, 12, 11, 0) if tf == "4h" else tb - 8 * step,
              y1=0.7423, t2=_ms(2026, 12, 17, 0) if tf == "4h" else tb - 2 * step, y2=0.7714, tb=tb,
              rs_t=_ms(2026, 12, 18, 0) if tf == "4h" else tb - step,
              L_ms=_ms(2026, 12, 10, 20) if tf == "4h" else tb - 9 * step,
              delivered_ms=tb + step, row={})
    if side == "short":
        tk.update(stop=0.844918, entry=0.7787, tp1=0.64775, tp2=0.580267, rs=0.8355)
    else:
        # 价格围绕 1.56 上下镜像，构造倒头肩做多样本
        P = 1.56
        for k in ("y1", "y2"):
            tk[k] = P - tk[k]
        tk.update(stop=P - 0.844918, entry=P - 0.7787, tp1=P - 0.64775, rs=P - 0.8355)
    tk["row"] = {"exchange": "okx", "symbol": "DGAI-USDT-SWAP", "stop": tk["stop"],
                 "official_entry": tk["entry"], "target_1h": tk["tp1"]}
    tk.update(extra)
    return tk


def _dgai_bars(tf="4h", side="short", extra_n=0):
    step = STEP[tf]
    rows = [(0.81, 0.82, 0.785, 0.79, 1000.0), (0.79, 0.795, 0.7764, 0.7787, 1500.0),
            (0.7787, 0.782, 0.7729, 0.779, 1200.0), (0.779, 0.785, 0.777, 0.7807, 1100.0),
            (0.7807, 0.786, 0.778, 0.781, 1000.0)]
    if side == "long":
        P = 1.56
        rows = [(P - o, P - l, P - h, P - c, v) for (o, h, l, c, v) in rows]
    tb = _ms(2026, 12, 19, 0)
    bars = [[tb + (i - 1) * step, o, h, l, c, v] for i, (o, h, l, c, v) in enumerate(rows)]
    last = bars[-1][0]
    flat = bars[-1][4]
    for i in range(1, extra_n + 1):
        bars.append([last + i * step, flat, flat * 1.004, flat * 0.996, flat, 900.0])
    return bars


def _evaluate(STF, x, bars, ts):
    with mock.patch.object(STF, "format_ltf_ma_evidence", return_value=""):
        return STF.evaluate_ticket(copy.deepcopy(x), copy.deepcopy(bars), cut_ms=int(x["tb"]),
                                   ticket_state=ts)


def _audit_cands(NG, RRT, x, bars, ts, cands, label):
    try:
        cands = RRT.annotate_stage_candidates(x, bars, ts, cands)
    except Exception as e:  # noqa: BLE001
        record(f"{label} RR 标注", False, f"{type(e).__name__}: {e}")
        return
    bad = []
    for c in cands:
        text = c.get("text") or ""
        if not text:
            continue
        v = NG.audit_notification_text(text, c.get("kind"))
        if v:
            bad.append((c.get("kind"), v))
        payload = copy.deepcopy(c)
        g = NG.apply_runtime_guard(payload, log=lambda m: None, strict=True)
        if g.get("blocked"):
            bad.append((c.get("kind"), ["guard_blocked:" + g.get("reason", "")]))
    record(f"{label} 文案严格体检（{len(cands)} 条候选）", not bad, json.dumps(bad, ensure_ascii=False) if bad else "无违规")


def run_samples():
    import notify_guard as NG
    import notify_rr_text as RRT
    import stage_tracking_followup as STF

    for tf in ("15m", "1h", "4h"):
        for side in ("short", "long"):
            label = f"样本 {tf} {'做空' if side == 'short' else '做多'}"
            x = _dgai_ticket(tf, side)
            bars = _dgai_bars(tf, side)
            try:
                ts = {}
                cands = _evaluate(STF, x, bars, ts)
                record(f"{label} 阶段跟踪评估可运行", isinstance(cands, list),
                       "kinds=" + ",".join(str(c.get("kind")) for c in cands))
                _audit_cands(NG, RRT, x, bars, ts, cands, label)
            except Exception as e:  # noqa: BLE001
                record(f"{label} 阶段跟踪评估", False, f"{type(e).__name__}: {e}")

            # 未持仓：多走很多根也不触发时间托底/跨度滞留
            try:
                bad = []
                for n in (0, 5, 30, 80):
                    for flag in ({}, {"has_live_position": False}):
                        ts = dict(flag, first_entry_hinted=True, first_entry_close_ms=int(x["tb"]) + STEP[tf])
                        kinds = {c.get("kind") for c in _evaluate(STF, x, _dgai_bars(tf, side, n), ts)}
                        if kinds & EXIT:
                            bad.append((n, flag, sorted(kinds & EXIT)))
                record(f"{label} 未持仓不触发时间托底/跨度滞留离场", not bad, str(bad) if bad else "")
            except Exception as e:  # noqa: BLE001
                record(f"{label} 未持仓离场检查", False, f"{type(e).__name__}: {e}")

    # 已申报实盘：4H 做空第 3 根触发时间托底，且候选带实盘标记、出口放行
    try:
        x = _dgai_ticket("4h", "short")
        bars = _dgai_bars("4h", "short")
        ts = {"has_live_position": True, "first_entry_hinted": True, "first_entry_close_ms": _ms(2026, 12, 19, 4)}
        cands = _evaluate(STF, x, bars, ts)
        ex = [c for c in cands if c.get("kind") == "stage_time_floor_exit"]
        ok = len(ex) == 1 and ex[0].get("has_live_position") is True
        if ok:
            ok = not NG.apply_runtime_guard(copy.deepcopy(ex[0]), log=lambda m: None).get("blocked")
        record("样本 4h 做空 已申报实盘触发时间托底且出口放行", ok)
        _audit_cands(NG, RRT, x, bars, ts, cands, "样本 4h 做空 已持仓")
    except Exception as e:  # noqa: BLE001
        record("样本 已申报实盘时间托底", False, f"{type(e).__name__}: {e}")

    # 出口硬拦截：未带实盘标记的离场候选必须被拦
    g = NG.apply_runtime_guard({"kind": "stage_time_floor_exit", "signals": [
        {"kind": "stage_time_floor_exit", "exchange": "okx", "symbol": "DGAI-USDT-SWAP",
         "text": "时间托底：建议离场。盈亏比 1.98"}]}, log=lambda m: None)
    record("出口拦截 未申报实盘的时间托底离场", g.get("blocked") is True)
    g = NG.apply_runtime_guard({"kind": "signals", "signals": [
        {"kind": "signals", "exchange": "binance", "symbol": "MOVRUSDT", "notify_body": "破颈 盈亏比 1.50"}]},
        log=lambda m: None)
    record("出口拦截 快照明确下架合约 MOVRUSDT", g.get("blocked") is True)
    g = NG.apply_runtime_guard({"kind": "signals", "signals": [
        {"kind": "signals", "exchange": "okx", "symbol": "DGAI-USDT-SWAP", "status": "形态淘汰·纵横不对称",
         "notify_body": "盈亏比 1.50"}]}, log=lambda m: None)
    record("出口拦截 淘汰形态", g.get("blocked") is True)
    legit = {"kind": "signals", "signals": [
        {"kind": "signals", "exchange": "okx", "symbol": "DGAI-USDT-SWAP",
         "notify_body": "okx DGAI-USDT-SWAP 4h 收盘破颈\n盈亏比参考：盈亏比 1.98"}]}
    g = NG.apply_runtime_guard(copy.deepcopy(legit), log=lambda m: None, strict=True)
    record("出口放行 合法过门破颈信号", (not g.get("blocked")) and not g.get("strict_failed"),
           json.dumps(g.get("audit"), ensure_ascii=False) if g.get("audit") else "")

    # 首破文案（收盘破颈 / 倒头肩）
    try:
        import break_sizing_notify as BSN
        for side, base in (("short", dict(side="short", official_entry=0.7787, entry=0.7787,
                                          stop=0.8449178571428572, target_1h=0.64775)),
                           ("long", dict(side="long", pattern="ihs", official_entry=0.7813, entry=0.7813,
                                         stop=0.7151, target_1h=0.9123))):
            sig = dict(base, exchange="okx", symbol="DGAI-USDT-SWAP", kind="signals",
                       notify_body=f"okx DGAI-USDT-SWAP 4h {'头肩顶做空 收盘破颈' if side == 'short' else '倒头肩做多 收盘突破颈线'}")
            with mock.patch.object(BSN, "fetch_block_with_reason", return_value=(None, "preflight-offline")):
                BSN.attach_to_payload({"kind": "signals", "signals": [sig]})
            v = NG.audit_notification_text(sig.get("notify_body") or "", "signals")
            record(f"首破文案 {'做空' if side == 'short' else '做多'} 严格体检", not v,
                   json.dumps(v, ensure_ascii=False) if v else (sig.get("notify_body") or "").splitlines()[-1][:120])
    except Exception as e:  # noqa: BLE001
        record("首破文案体检", False, f"{type(e).__name__}: {e}")

    # 加仓节点：合并盈亏比
    try:
        x = dict(side="short", entry=0.7787, stop=0.8449178571428572, tp1=0.64775)
        line = RRT.stage_rr_line(x, "stage_rebreak_third_entry",
                                 {"t57b_stages": {"30": {"price": 0.785, "combined_avg": 0.80}}})
        v = NG.audit_notification_text("反攻失败加仓\n" + line, "stage_rebreak_third_entry")
        record("反攻失败加仓 含合并盈亏比", not v, line)
    except Exception as e:  # noqa: BLE001
        record("加仓节点体检", False, f"{type(e).__name__}: {e}")

    # 四档与杠杆
    try:
        import runpy
        TS = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))
        exp = {("15m", 1.5): ["10", "20", "35", "50"], ("15m", 2.5): ["10", "30", "50", "70"],
               ("1h", 1.5): ["30", "50", "70", "90"], ("4h", 1.5): ["50", "70", "90", "110"]}
        bad = {k: TS["resolve_tier_profile"](tf=k[0], rr=k[1])["targets"] for k, v in exp.items()
               if list(TS["resolve_tier_profile"](tf=k[0], rr=k[1])["targets"]) != v}
        record("四档累计上限 15m 稳健/高质、1H、4H", not bad, str(bad) if bad else "10/20/35/50, 10/30/50/70, 30/50/70/90, 50/70/90/110")
        record("防爆仓缓冲 1.25×", str(TS["DEFAULT_BUFFER_MULT"]) == "1.25", str(TS["DEFAULT_BUFFER_MULT"]))
    except Exception as e:  # noqa: BLE001
        record("四档与杠杆", False, f"{type(e).__name__}: {e}")


def _fetch_okx(symbol: str, bar: str, limit: int = 200) -> list:
    u = f"https://www.okx.com/api/v5/market/history-candles?instId={symbol}&bar={bar}&limit={limit}"
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    data = json.load(urllib.request.urlopen(req, timeout=15)).get("data") or []
    rows = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])]
            for k in data if len(k) > 8 and k[8] == "1"]
    rows.sort()
    return rows


def run_online_and_queue():
    import notify_guard as NG
    import notify_rr_text as RRT
    import stage_tracking_followup as STF

    real: dict = {}
    for bar, tf in (("1H", "1h"), ("4H", "4h")):
        try:
            rows = _fetch_okx("DGAI-USDT-SWAP", bar)
            real[tf] = rows
            if rows:
                t0 = dt.datetime.fromtimestamp(rows[0][0] / 1000, CST).strftime("%m-%d %H:%M")
                t1 = dt.datetime.fromtimestamp(rows[-1][0] / 1000, CST).strftime("%m-%d %H:%M")
                info(f"OKX DGAI-USDT-SWAP {bar} 真实已收盘 K 线 {len(rows)} 根（{t0} ~ {t1} 北京时间），最新收盘 {rows[-1][4]}")
                record(f"在线 OKX DGAI-USDT-SWAP {bar} 拉取", True)
            else:
                record(f"在线 OKX DGAI-USDT-SWAP {bar} 拉取", True, "返回空，降级为样本")
        except Exception as e:  # noqa: BLE001
            info(f"OKX DGAI-USDT-SWAP {bar} 拉取失败，已降级为离线样本：{type(e).__name__}: {e}")

    # 活跃跟踪队列（只读）
    try:
        active = STF.list_active_tickets()
    except Exception as e:  # noqa: BLE001
        active = []
        info(f"读取活跃跟踪队列失败：{type(e).__name__}: {e}")
    info("当前活跃跟踪队列：" + (", ".join(
        f"{x.get('exchange')}:{x.get('symbol')}:{x.get('tf')}:{x.get('side', 'short')}" for x in active) or "（空）"))
    for x in active:
        tf = str(x.get("tf") or "").lower()
        label = f"活跃票 {x.get('exchange')}:{x.get('symbol')}:{tf}:{x.get('side', 'short')}"
        if not all(k in x for k in ("tb", "rs_t", "step")):
            info(f"{label} 字段不全，跳过评估")
            continue
        bars = real.get(tf) if x.get("symbol") == "DGAI-USDT-SWAP" else None
        src = "OKX真实K线"
        if not bars:
            side = "long" if STF.is_ihs_long(x) else "short"
            bars = _dgai_bars(tf if tf in STEP else "4h", side)
            src = "内置样本K线"
        try:
            ts: dict = {}
            with mock.patch.object(STF, "format_ltf_ma_evidence", return_value=""):
                cands = STF.evaluate_ticket(copy.deepcopy(x), copy.deepcopy(bars), cut_ms=int(x["tb"]), ticket_state=ts)
            kinds = {c.get("kind") for c in cands}
            live = bool(x.get("has_live_position"))
            record(f"{label} 评估（{src}）", live or not (kinds & EXIT),
                   "kinds=" + ",".join(sorted(str(k) for k in kinds)))
            _audit_cands(NG, RRT, x, bars, ts, cands, label)
        except Exception as e:  # noqa: BLE001
            record(f"{label} 评估", False, f"{type(e).__name__}: {e}")

    # 真实 DGAI K 线套到 DGAI 4H 做空样本票上复核
    if real.get("4h"):
        x = _dgai_ticket("4h", "short")
        bars = [b for b in real["4h"] if b[0] >= int(x["tb"]) - 3 * STEP["4h"]]
        if len(bars) >= 3 and any(b[0] == int(x["tb"]) for b in bars):
            ts = {"first_entry_hinted": True, "first_entry_close_ms": int(x["tb"]) + STEP["4h"]}
            try:
                with mock.patch.object(STF, "format_ltf_ma_evidence", return_value=""):
                    cands = STF.evaluate_ticket(copy.deepcopy(x), copy.deepcopy(bars), cut_ms=int(x["tb"]), ticket_state=ts)
                kinds = {c.get("kind") for c in cands}
                record("真实 DGAI 4H K 线：未持仓不触发离场", not (kinds & EXIT),
                       "kinds=" + ",".join(sorted(str(k) for k in kinds)))
                _audit_cands(NG, RRT, x, bars, ts, cands, "真实 DGAI 4H")
            except Exception as e:  # noqa: BLE001
                record("真实 DGAI 4H 复核", False, f"{type(e).__name__}: {e}")
        else:
            info("真实 DGAI 4H K 线不含样本破位棒，跳过套用复核")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true", help="只用内置样本，不访问网络")
    args = ap.parse_args()

    # 防误发：任何路径都不得真正 POST webhook / Telegram
    os.environ["HS_TELEGRAM_ENABLED"] = "0"
    if args.offline:
        os.environ["HS_BIG_MONEY_OFFLINE"] = "1"
    try:
        import scan_runner as SR
        SR.requests.post = mock.Mock(side_effect=AssertionError("preflight must never POST webhook"))
    except Exception:  # noqa: BLE001
        pass
    try:
        import telegram_notifier as TN
        TN._default_http_post = mock.Mock(side_effect=AssertionError("preflight must never POST telegram"))
        TN.send_telegram_notification = mock.Mock(side_effect=AssertionError("preflight must never send telegram"))
    except Exception:  # noqa: BLE001
        pass

    state_dir = ROOT / "state"
    before = {p: p.stat().st_mtime_ns for p in state_dir.rglob("*") if p.is_file()} if state_dir.exists() else {}

    print(f"=== preflight_dry_run ({'offline' if args.offline else 'online'}) ===", flush=True)
    run_samples()
    if not args.offline:
        run_online_and_queue()

    after = {p: p.stat().st_mtime_ns for p in state_dir.rglob("*") if p.is_file()} if state_dir.exists() else {}
    record("state/ 未被修改（只读）", before == after)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"=== 结果：{len(RESULTS) - n_fail} 通过 / {n_fail} 失败 ===", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
