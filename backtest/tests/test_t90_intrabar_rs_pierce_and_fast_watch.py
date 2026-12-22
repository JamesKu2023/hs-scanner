"""T-86 / T-90（三栋 2026-12-19 16:05）：
1) 盘中未收盘小周期棒（confirm=0）/ 实时 ticker 现价打穿右肩防线不等收盘即时预警（stage_rs_intrabar_pierce_alert），
   做空与倒头肩做多镜像对称、覆盖 15m→5m / 1H→15m / 4H→1H；
2) 同根未收盘小周期棒高频轮询严格去重只发一次；
3) 触及官方止损直接走 stage_rs_reclaim_exit，不被预警降级吞掉；
4) 盘中预警发出后，后续收盘守住安全侧仍触发 stage_rs_reject_second_entry、收盘破右肩仍触发 stage_rs_reclaim_exit；
5) 多空价格反转准确、带精简 chart_spec 放最前、带具体数字盈亏比、无保证金/ABCD、通过 notify_guard；
6) merge_stage_state 并发合并 stage-watch-fast 与 hs-scan-chain 状态不丢票、不丢已发记录与去重列表；
7) stage-watch-fast.yml 并发/自接力/防冲突配置与 scan.yml HS_PUSH_DISABLED=1 红线校验。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
BT = ROOT / "backtest"
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import gha_self_chain as SC
import gha_stage_watch as GSW
import merge_stage_state as MSS
import notify_guard as NG
import stage_tracking_followup as STF

TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF = {"15m": ("5m", 300_000), "1h": ("15m", 900_000), "4h": ("1h", 3_600_000)}
T0 = 1797500000000
P = 200.0
TFS = ["15m", "1h", "4h"]
SIDES = ["short", "long"]


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    out = [b[0], P - b[1], P - b[3], P - b[2], P - b[4]]
    if len(b) > 5:
        out.extend(b[5:])
    return out


def _x(tf, side):
    step = TF_STEP[tf]
    base = dict(
        event_id=f"evt-t90-{tf}-{side}", signal_id=f"okx|TEST-USDT-SWAP|{tf}|t90|可入场",
        exchange="okx", symbol="TEST-USDT-SWAP", tf=tf, step=step,
        t1=T0 - 10 * step, y1=100.0, t2=T0 - 2 * step, y2=100.0,
        tb=T0, rs_t=T0 - step, entry=100.0, delivered_ms=T0,
        chart_spec={"compact": True, "v": 1, "tf": tf, "side": side, "symbol": "TEST-USDT-SWAP"},
    )
    if side == "short":
        base.update(side="short", pattern="hs", stop=102.5, rs=102.0, tp1=90.0,
                    fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82},
                    row={"exchange": "okx", "symbol": "TEST-USDT-SWAP", "stop": 102.5,
                         "official_entry": 100.0, "target_1h": 90.0})
    else:
        base.update(side="long", pattern="ihs", stop=97.5, rs=98.0, rs_low=98.0, tp1=110.0,
                    fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18},
                    row={"exchange": "okx", "symbol": "TEST-USDT-SWAP", "stop": 97.5,
                         "official_entry": 100.0, "target_1h": 110.0})
    return base


def _htf(tf):
    step = TF_STEP[tf]
    return [
        _bar(T0 - step, 100.4, 102.0, 100.2, 100.4),
        _bar(T0, 100.4, 100.5, 98.0, 98.5),
        _bar(T0 + step, 98.5, 98.8, 97.5, 98.0),
    ]


def _ltf_from(tf, rows):
    step = TF_STEP[tf]
    ls = LTF[tf][1]
    start = T0 + step
    return [_bar(start + i * ls, *r) for i, r in enumerate(rows)]


def _eval(tf, side, ltf_rows, *, forming_row=None, live_last_short=None, ts=None, forming_offset=None):
    x = _x(tf, side)
    htf = _htf(tf)
    ltf = _ltf_from(tf, ltf_rows)
    step = TF_STEP[tf]
    ls = LTF[tf][1]
    f_idx = len(ltf_rows) if forming_offset is None else forming_offset
    f_open = T0 + step + f_idx * ls
    x["_now_ms"] = f_open + ls // 2

    if forming_row is not None:
        fb = _bar(f_open, *forming_row)
        x["_ltf_forming_bar"] = _flip(fb) if side == "long" else fb
    if live_last_short is not None:
        x["_live_ticker_price"] = (P - float(live_last_short)) if side == "long" else float(live_last_short)

    if side == "long":
        htf = [_flip(b) for b in htf]
        ltf = [_flip(b) for b in ltf]
    x["_ltf_bars"] = ltf
    ts = {} if ts is None else ts
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        ts.setdefault("valid_break_confirmed", True)
        ts.setdefault("valid_break_confirm_ms", T0 + step)
        cs = STF.evaluate_ticket(x, htf, T0 - step, ts)
    return cs, ts


AWAY = [(98.5, 98.8, 97.5, 98.0), (98.0, 98.4, 97.4, 97.8)]
ABOVE = [(98.8, 100.6, 98.7, 100.3), (100.3, 100.8, 100.1, 100.5), (100.5, 100.9, 100.3, 100.7)]
# Short coords: neck=100, rs=102.0, stop=102.5 -> Long coords: neck=100, rs=98.0, stop=97.5
PIERCE_FORMING = (100.8, 102.2, 100.7, 101.6)     # 影线打穿右肩 102.0，未触止损 102.5
SAFE_FORMING = (100.8, 101.5, 100.7, 101.2)       # 未打穿右肩
STOP_FORMING = (100.8, 102.6, 100.7, 101.8)       # 盘中触及官方止损 102.5
CLOSE_SAFE = (100.8, 102.2, 100.7, 101.1)         # 收盘守在右肩安全侧
CLOSE_BREAK = (100.8, 102.3, 100.7, 102.15)       # 收盘破右肩


# ------------------------------------------------------------------ 1) 盘中影线打穿右肩立即预警（无需先3根回攻颈线）
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_intrabar_forming_wick_pierces_rs_alerts_immediately(tf, side):
    # 直接从 AWAY 急拉/急跌打穿右肩，没有3根回攻颈线确认，也必须立刻预警
    cs, ts = _eval(tf, side, AWAY, forming_row=PIERCE_FORMING)
    alerts = [c for c in cs if c["kind"] == "stage_rs_intrabar_pierce_alert"]
    assert len(alerts) == 1
    c = alerts[0]
    assert c["_push"] is True
    # 排在候选最前面
    assert cs[0]["kind"] == "stage_rs_intrabar_pierce_alert"
    # 不设置终态，不阻断后续收盘确认
    assert not ts.get("terminal_reason")
    assert not ts.get("rs_reclaim_exit_emitted")
    # 文案红线 + 数字盈亏比 + chart_spec + notify_guard
    txt = c["text"]
    assert txt.splitlines()[0].startswith("概要：盘中影线/现价已打穿右肩防线")
    assert re.search(r"盈亏比\s*[:：]?\s*\d+\.\d+", txt), txt
    assert "保证金" not in txt
    assert not re.search(r"(?<![A-Za-z0-9])[ABCD]\s*级", txt)
    assert list(c.keys())[0] == "chart_spec"
    assert list(c["signals"][0].keys())[0] == "chart_spec"
    assert NG.check_signal(c, c["signals"][0]) == []
    assert NG.audit_notification_text(txt, "stage_rs_intrabar_pierce_alert", require_rr=True) == []
    # 多空价格反转准确
    if side == "long":
        assert "倒头肩做多" in txt
        assert "最低 97.8" in txt and "右肩 98" in txt and "官方止损 97.5" in txt
        assert "102.2" not in txt and "102.5" not in txt
    else:
        assert "头肩顶做空" in txt
        assert "最高 102.2" in txt and "右肩 102" in txt and "官方止损 102.5" in txt


# ------------------------------------------------------------------ 2) 实时 ticker 现价打穿右肩立即预警
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_live_ticker_pierces_rs_alerts_immediately(tf, side):
    cs, ts = _eval(tf, side, AWAY, forming_row=SAFE_FORMING, live_last_short=102.15)
    alerts = [c for c in cs if c["kind"] == "stage_rs_intrabar_pierce_alert"]
    assert len(alerts) == 1 and alerts[0]["_push"] is True
    txt = alerts[0]["text"]
    assert "实时现价" in txt
    if side == "long":
        assert "现价 97.85" in txt
        assert "102.15" not in txt
    else:
        assert "现价 102.15" in txt


# ------------------------------------------------------------------ 3) 同一根未收盘小周期棒高频轮询多次严格去重
@pytest.mark.parametrize("side", SIDES)
def test_same_forming_bar_polled_repeatedly_emits_only_once(side):
    ts = {}
    cs1, ts = _eval("1h", side, AWAY, forming_row=PIERCE_FORMING, ts=ts)
    assert len([c for c in cs1 if c["kind"] == "stage_rs_intrabar_pierce_alert"]) == 1
    # 模拟 1 分钟级高频连续轮询 4 次（同一根未收盘 15m 棒）
    for last_px in (102.1, 102.25, 102.3, 102.05):
        cs_n, ts = _eval("1h", side, AWAY, forming_row=PIERCE_FORMING, live_last_short=last_px, ts=ts)
        assert [c for c in cs_n if c["kind"] == "stage_rs_intrabar_pierce_alert"] == []
    # 下一根新的未收盘小周期棒再次打穿右肩 → 允许发一次新的预警
    cs_next, ts = _eval("1h", side, AWAY + [SAFE_FORMING], forming_row=PIERCE_FORMING, ts=ts)
    assert len([c for c in cs_next if c["kind"] == "stage_rs_intrabar_pierce_alert"]) == 1


# ------------------------------------------------------------------ 4) 触及官方止损直接走 stage_rs_reclaim_exit 不降级
@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("side", SIDES)
def test_intrabar_stop_touch_goes_straight_to_reclaim_exit(tf, side):
    cs, ts = _eval(tf, side, AWAY, forming_row=STOP_FORMING)
    kinds = [c["kind"] for c in cs if c.get("_push")]
    assert "stage_rs_reclaim_exit" in kinds
    assert "stage_rs_intrabar_pierce_alert" not in kinds
    assert ts.get("terminal_reason") == "rs_reclaim_failed"
    assert ts.get("rs_reclaim_exit_emitted") is True


# ------------------------------------------------------------------ 5) 预警发出后不干扰后续收盘确认（守住→失败 / 收破→离场）
@pytest.mark.parametrize("side", SIDES)
def test_after_intrabar_alert_close_safe_still_emits_rs_reject(side):
    ts = {}
    # 先 3 根回攻颈线成功，并在第 4 根未收盘时影线打穿右肩 → 盘中预警
    cs1, ts = _eval("1h", side, AWAY + ABOVE, forming_row=PIERCE_FORMING, ts=ts)
    assert any(c["kind"] == "stage_rs_intrabar_pierce_alert" for c in cs1)
    assert not ts.get("terminal_reason")
    # 该根小周期棒收盘守住右肩安全侧 → 仍照常触发 stage_rs_reject_second_entry
    cs2, ts = _eval("1h", side, AWAY + ABOVE + [CLOSE_SAFE], ts=ts)
    # 2026-12-22 10:00：尚未入场时，回攻右肩失败不作为普通加仓提示推送。
    assert any(c["kind"] == "stage_rs_reject_second_entry" for c in cs2)
    assert not any(c["kind"] == "stage_rs_reject_second_entry" and c.get("_push") for c in cs2)


@pytest.mark.parametrize("side", SIDES)
def test_after_intrabar_alert_close_break_still_emits_rs_reclaim_exit(side):
    ts = {}
    cs1, ts = _eval("1h", side, AWAY + ABOVE, forming_row=PIERCE_FORMING, ts=ts)
    assert any(c["kind"] == "stage_rs_intrabar_pierce_alert" for c in cs1)
    # 该根小周期棒最终收盘破右肩 → 仍照常触发 stage_rs_reclaim_exit
    cs2, ts = _eval("1h", side, AWAY + ABOVE + [CLOSE_BREAK], ts=ts)
    assert any(c["kind"] == "stage_rs_reclaim_exit" and c.get("_push") for c in cs2)
    assert ts.get("terminal_reason") == "rs_reclaim_failed"


# ------------------------------------------------------------------ 6) 并发 JSON 状态合并（stage-watch-fast vs hs-scan-chain）
def test_merge_stage_state_preserves_both_fast_watch_and_scan_chain():
    fast_watch_local = {
        "emitted": {
            "stage_rs_intrabar_pierce_alert|evt-AKE|rs_pierce|12-19 16:00": {
                "at": "2026-12-19T16:01:00+08:00", "wake_attempted": True,
                "wake_status": "accepted_not_delivered", "push": True,
            },
        },
        "tickets": {
            "evt-AKE": {
                "rs_intrabar_pierce_bars": ["1797667200000"],
                "t85_start_episodes": ["1"],
            },
        },
        "delivered_tickets": {
            "evt-AKE": {"exchange": "okx", "symbol": "AKE-USDT-SWAP", "tf": "1h"},
        },
    }
    scan_chain_remote = {
        "emitted": {
            "stage_ltf_neck_retest_start|evt-NEW|ltf_start|1|12-19 16:00": {
                "at": "2026-12-19T16:02:00+08:00", "wake_attempted": True,
                "wake_status": "accepted_not_delivered", "push": True,
            },
        },
        "tickets": {
            "evt-AKE": {
                "rs_intrabar_pierce_bars": ["1797666300000"],
                "t85_start_episodes": ["2"],
                "t85_ltf_reclaim_emitted": True,
            },
            "evt-NEW": {"branch": "A"},
        },
        "delivered_tickets": {
            "evt-AKE": {"exchange": "okx", "symbol": "AKE-USDT-SWAP", "tf": "1h"},
            "evt-NEW": {"exchange": "okx", "symbol": "NEW-USDT-SWAP", "tf": "15m"},
        },
    }
    merged = MSS.merge(fast_watch_local, scan_chain_remote)
    assert set(merged["emitted"]) == {
        "stage_rs_intrabar_pierce_alert|evt-AKE|rs_pierce|12-19 16:00",
        "stage_ltf_neck_retest_start|evt-NEW|ltf_start|1|12-19 16:00",
    }
    assert set(merged["delivered_tickets"]) == {"evt-AKE", "evt-NEW"}
    assert set(merged["tickets"]) == {"evt-AKE", "evt-NEW"}
    assert set(merged["tickets"]["evt-AKE"]["rs_intrabar_pierce_bars"]) == {"1797666300000", "1797667200000"}
    assert set(merged["tickets"]["evt-AKE"]["t85_start_episodes"]) == {"1", "2"}
    assert merged["tickets"]["evt-AKE"]["t85_ltf_reclaim_emitted"] is True


# ------------------------------------------------------------------ 7) Workflow 红线与高频循环空转退避校验
def test_fast_watch_workflow_and_scan_yml_redlines():
    scan_yml = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml

    fast_yml = (ROOT / ".github" / "workflows" / "stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "group: hs-stage-watch-fast" in fast_yml
    assert "WF_FILE: stage-watch-fast.yml" in fast_yml
    assert "gha_stage_watch.py" in fast_yml and "--loop" in fast_yml and "--git-sync" in fast_yml

    # dispatch_once omits force_15m for stage-watch-fast.yml while keeping it for scan_chain.yml
    seen = []
    def fake_req(method, url, token, payload):
        seen.append((url, payload))
        return 204, ""
    SC.dispatch_once(fake_req, repo="a/b", token="t", workflow="stage-watch-fast.yml", ref="main")
    SC.dispatch_once(fake_req, repo="a/b", token="t", workflow="scan_chain.yml", ref="main")
    assert "force_15m" not in seen[0][1]["inputs"]
    assert seen[1][1]["inputs"]["force_15m"] == "0"

    # Idle loop exits early without sleeping when remaining < idle_interval_sec
    slept = []
    with mock.patch.object(GSW, "run_watch", return_value={"active": 0, "skipped_idle": True}):
        summary = GSW.run_watch_loop(
            duration_sec=120, interval_sec=60, idle_interval_sec=300,
            dry_run=True, git_sync=False, sleep_fn=slept.append,
        )
    assert summary["rounds"] == 1
    assert slept == []
