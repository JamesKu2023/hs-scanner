"""T-87（三栋 2026-12-19 16:11 拍板）：首次轻仓入场改由「本周期」收盘站稳确认 + 无量突破醒目标注。

- 15m / 1H：本周期连续 3 根收盘站稳颈线外侧才发首次轻仓入场；小周期 3 根不再单独触发。
- 4H 折中：4H 连续 2 根收盘站稳；或 4H 1 根放量实体突破（量比 ≥1.5×MA20）且 1H 连续 3 根收盘站稳。
- 首次破颈线照常通知，标注「观察预警、暂不入场、等待本周期站稳确认」。
- 突破量能不足时概要醒目标「⚠️ 无量突破、谨防假破」（仅参考，不扣发）。
- 多空镜像对称；T-85/T-86 小周期回攻跟踪不受影响。
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import pytest

BT = Path(__file__).resolve().parents[1]
ROOT = BT.parent
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stage_tracking_followup as STF  # noqa: E402
import break_volume_note as BVN  # noqa: E402
import notify_guard as NG  # noqa: E402

TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LTF_STEP = {"15m": 300_000, "1h": 900_000, "4h": 3_600_000}
T0 = 1_797_600_000_000
P = 200.0
FIRST = ("stage_first_entry_hint", "stage_three_close_left")


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip(b):
    return [b[0], P - b[1], P - b[3], P - b[2], P - b[4], b[5]]


def _x(tf, side, **over):
    step = TF_STEP[tf]
    base = dict(
        event_id=f"evt-t91-{tf}-{side}", signal_id=f"sig-t91-{tf}-{side}",
        exchange="okx", symbol="TEST-USDT-SWAP", tf=tf, step=step,
        t1=T0 - 10 * step, y1=100.0, t2=T0 - 2 * step, y2=100.0,
        tb=T0, rs_t=T0 - 2 * step, entry=99.0, delivered_ms=T0,
    )
    if side == "short":
        base.update(side="short", pattern="hs", stop=105.5, rs=104.0, tp1=90.0, tp2=86.0,
                    fib_ext={"1.0": 90.0, "1.272": 87.28, "1.618": 83.82})
    else:
        base.update(side="long", pattern="ihs", stop=94.5, rs=96.0, rs_low=96.0, tp1=110.0, tp2=114.0,
                    entry=101.0, fib_ext={"1.0": 110.0, "1.272": 112.72, "1.618": 116.18})
    base.update(over)
    return base


def _pre(tf, n=22):
    step = TF_STEP[tf]
    return [_bar(T0 - (n - i) * step, 101.0, 104.0 if i == n - 2 else 101.5, 100.5, 101.0) for i in range(n)]


def _eval(tf, side, post_short, ltf_short=None, ts=None, x=None):
    """post_short: short-canon bars from the break bar (T0) onward."""
    x = x or _x(tf, side)
    bars = _pre(tf) + [_bar(T0 + i * TF_STEP[tf], *r) for i, r in enumerate(post_short)]
    if ltf_short is not None:
        x["_ltf_extreme_bars"] = [_bar(T0 + i * LTF_STEP[tf], *r) for i, r in enumerate(ltf_short)]
        x["_ltf_bars"] = x["_ltf_extreme_bars"]
    if side == "long":
        bars = [_flip(b) for b in bars]
        for k in ("_ltf_extreme_bars", "_ltf_bars"):
            if k in x:
                x[k] = [_flip(b) for b in x[k]]
    ts = ts if ts is not None else {}
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    try:  # 生产顺序：run_followup 在评估后补具体盈亏比
        import notify_rr_text as RRT
        cands = RRT.annotate_stage_candidates(x, bars, ts, cands)
    except Exception:
        pass
    return cands


def _first(cands):
    return [c for c in cands if c.get("kind") in FIRST]


def _clean(c):
    t = c.get("text") or ""
    assert t.startswith("概要："), t[:80]
    assert re.search(r"盈亏比\s*[:：]?\s*\d+\.\d+", t), t
    assert not re.search(r"盈亏比\s*[:：]?\s*[ABCD]\b", t)
    assert "保证金" not in t
    sig = (c.get("signals") or [{}])[0]
    if "chart_spec" in sig:
        assert list(sig.keys())[0] == "chart_spec"
    assert NG.audit_notification_text(t, c.get("kind")) == []


LTF3_DOWN = [(99.8, 99.9, 98.5, 98.8), (98.8, 98.9, 98.2, 98.5), (98.5, 98.7, 98.1, 98.4)]


# ---------------------------------------------------------------- 15m / 1H
@pytest.mark.parametrize("tf", ["15m", "1h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_ltf_three_closes_alone_do_not_trigger_first_light_entry(tf, side):
    # 破位棒收盘在颈下（第1根），其后 1 根仍在颈下（第2根）；小周期已连续 3 根在颈下
    post = [(100.4, 100.5, 98.0, 98.6), (98.6, 98.9, 98.2, 98.5)]
    cands = _eval(tf, side, post, LTF3_DOWN)
    assert not _first(cands), [c["kind"] for c in cands]


@pytest.mark.parametrize("tf", ["15m", "1h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_htf_three_closes_trigger_first_light_entry(tf, side):
    post = [(100.4, 100.5, 98.0, 98.6), (98.6, 98.9, 98.2, 98.5), (98.5, 98.8, 98.1, 98.4)]
    cands = _eval(tf, side, post, LTF3_DOWN)
    f = _first(cands)
    assert f, [c["kind"] for c in cands]
    t = f[0]["text"]
    assert f"{tf}连续3根收盘" in t, t
    assert "小周期(" not in t.split("\n")[4] if len(t.split("\n")) > 4 else True
    if f[0]["kind"] == "stage_first_entry_hint":
        assert "本周期收盘站稳颈线外侧" in t.split("\n")[0]
        assert ("切小周期（5m）" if tf == "15m" else "切小周期（15m）") in t or f[0]["kind"] != "stage_first_entry_hint"
    _clean(f[0])


@pytest.mark.parametrize("tf", ["15m", "1h"])
def test_htf_run_resets_when_close_back_inside(tf):
    # 破位棒在颈下，第2根收回颈上，之后再 2 根在颈下 → 只有 2 根连续，不发
    post = [(100.4, 100.5, 98.0, 98.6), (98.6, 100.4, 98.5, 100.2), (100.2, 100.2, 98.3, 98.6), (98.6, 98.8, 98.2, 98.5)]
    assert not _first(_eval(tf, "short", post, LTF3_DOWN))


# ---------------------------------------------------------------- 4H
@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_two_closes_trigger(side):
    post = [(100.4, 100.5, 98.0, 98.6), (98.6, 98.9, 98.2, 98.5)]
    f = _first(_eval("4h", side, post, [(99, 99.2, 98.4, 98.6)] * 2))
    assert f, "4H 连续2根应收盘站稳触发"
    assert "4H连续2根收盘" in f[0]["text"]
    _clean(f[0])


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_one_close_only_does_not_trigger(side):
    post = [(100.4, 100.5, 98.0, 98.6), (98.6, 100.3, 98.5, 100.1)]
    assert not _first(_eval("4h", side, post, [(99, 99.2, 98.4, 98.6)] * 2))


LTF_1H_3 = [(99.6, 99.8, 99.0, 99.3), (99.3, 99.5, 98.9, 99.2), (99.2, 99.4, 98.8, 99.1),
            (99.1, 100.3, 99.0, 100.1)]


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_low_volume_body_plus_1h_three_does_not_trigger(side):
    # 4H 破位棒阴线实体但量比 1.0×（无量），下一根收回；1H 连续 3 根 → 不触发
    post = [(100.4, 100.5, 98.0, 98.3, 1000.0), (98.3, 100.3, 98.2, 100.1, 1000.0)]
    assert not _first(_eval("4h", side, post, LTF_1H_3))


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_volume_body_plus_1h_three_triggers(side):
    post = [(100.4, 100.5, 98.0, 98.3, 1800.0), (98.3, 100.3, 98.2, 100.1, 1000.0)]
    f = _first(_eval("4h", side, post, LTF_1H_3))
    assert f, "4H 放量实体 + 1H 连续3根应触发"
    assert "4H放量实体突破" in f[0]["text"]
    _clean(f[0])


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_volume_body_without_1h_three_does_not_trigger(side):
    post = [(100.4, 100.5, 98.0, 98.3, 1800.0), (98.3, 100.3, 98.2, 100.1, 1000.0)]
    ltf = [(99.6, 99.8, 99.0, 99.3), (99.3, 99.5, 98.9, 99.2), (99.2, 100.4, 99.1, 100.2)]
    assert not _first(_eval("4h", side, post, ltf))


@pytest.mark.parametrize("side", ["short", "long"])
def test_4h_long_wick_volume_bar_is_not_body_break(side):
    # 放量但长下影（反向影线 > 40%）→ 不算实体突破
    post = [(100.4, 100.5, 96.0, 98.3, 2000.0), (98.3, 100.3, 98.2, 100.1, 1000.0)]
    assert not _first(_eval("4h", side, post, LTF_1H_3))


# ---------------------------------------------------------------- 无量突破标注
def test_low_volume_break_marks_summary_and_normal_volume_does_not():
    post_low = [(100.4, 100.5, 98.0, 98.6, 500.0), (98.6, 98.9, 98.2, 98.5), (98.5, 98.8, 98.1, 98.4)]
    f = _first(_eval("1h", "short", post_low, LTF3_DOWN))
    assert f and BVN.MARK in f[0]["text"].split("\n")[0]
    assert BVN.MARK in (f[0]["signals"][0]["text"]).split("\n")[0]
    post_ok = [(100.4, 100.5, 98.0, 98.6, 1600.0), (98.6, 98.9, 98.2, 98.5), (98.5, 98.8, 98.1, 98.4)]
    f2 = _first(_eval("1h", "long", post_ok, LTF3_DOWN))
    assert f2 and BVN.MARK not in f2[0]["text"]


def test_volume_score_zero_marks_summary():
    assert BVN.is_low_volume(vol_ratio=1.4, volume_score=0)
    assert not BVN.is_low_volume(vol_ratio=1.4, volume_score=20)
    assert BVN.volume_score_of({"score100_summary_line": "100分评分：形态64/100｜量能0/100｜RSI 5/50｜MACD 30/50"}) == 0
    assert BVN.mark_summary("概要：【补发】abc").startswith("概要：【补发】" + BVN.MARK)
    assert BVN.mark_summary(BVN.mark_summary("概要：abc")).count(BVN.MARK) == 1


def test_first_break_summary_says_observation_only():
    import notify_compose as NC
    import ihs_long_notify_path as IHS
    src_touch = (BT / "intrabar_touch_notify.py").read_text(encoding="utf-8")
    assert "观察预警、暂不入场、等待本周期站稳确认" in src_touch
    assert "先等待，暂不入场" not in src_touch
    assert "观察预警、暂不入场、等待本周期站稳确认" in (BT / "notify_compose.py").read_text(encoding="utf-8")
    line = IHS.format_notify_line({"symbol": "X", "rr": 1.5})
    assert line.startswith("概要：大周期首次突破颈线，观察预警、暂不入场、等待本周期站稳确认。")
    out = NC.compose({"symbol": "X", "side": "short", "status": "可入场", "note": "测试正文 盈亏比 1.50", "vol_ratio": 0.6})
    body = out["candidate_notify_body"]
    if body.startswith("概要："):
        assert "观察预警、暂不入场、等待本周期站稳确认" in body.split("\n")[0]
        assert BVN.MARK in body.split("\n")[0]


def test_short_break_payload_presentation_gets_summary_and_low_volume_mark():
    import scan_runner as SR
    sig = {"symbol": "X", "exchange": "binance", "side": "short", "status": "可入场",
           "note": "正文 盈亏比 1.50", "vol_ratio": 0.7}
    out = SR.apply_notify_presentation(dict(sig))
    first = out["notify_body"].split("\n")[0]
    assert first.startswith("概要：" + BVN.MARK), first
    assert "观察预警、暂不入场、等待本周期站稳确认" in first
    out2 = SR.apply_notify_presentation(dict(sig, vol_ratio=1.8))
    assert BVN.MARK not in out2["notify_body"]
    st = SR.apply_notify_presentation({"kind": "stage_first_entry_hint", "note": "阶段正文", "symbol": "X"})
    assert not st["notify_body"].startswith("概要：大周期首次")


# ---------------------------------------------------------------- AKE 真实案例回归
def _load_csv(name):
    rows = []
    with open(BT / "tests" / "fixtures" / name, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append([int(r["open_time"]), float(r["open"]), float(r["high"]), float(r["low"]),
                         float(r["close"]), float(r["volume"])])
    return rows


def _ake_ticket():
    return {
        "event_id": "evt-c77e63e316617709ee141ead39d98c1d1afebe96c339340066fdc35b5c7f9710",
        "signal_id": "ihs-long|okx|AKE-USDT-SWAP|1h|2026-12-18 22:00|可入场",
        "exchange": "okx", "symbol": "AKE-USDT-SWAP", "tf": "1h", "step": 3_600_000,
        "side": "long", "pattern": "ihs",
        "t1": 1797588000000, "y1": 0.0006063, "t2": 1797616800000, "y2": 0.0005876,
        "tb": 1797656400000, "rs_t": 1797649200000,
        "stop": 0.0005408142857142858, "entry": 0.0005618874999999999,
        "tp1": 0.0006514374999999999, "tp2": 0.0006962124999999998,
        "rs": 0.0005477, "rs_low": 0.0005477, "head_low": 0.0005074,
        "fib_ext": {"1.0": 0.0006279, "1.272": 0.0006497144, "1.618": 0.0006774636},
    }


def test_ake_1h_real_case_no_false_light_entry_at_1411():
    h1 = _load_csv("ake_usdt_swap_1h_t87_20261219.csv")
    m15 = _load_csv("ake_usdt_swap_15m_t87_20261219.csv")
    x = _ake_ticket()
    x["_ltf_extreme_bars"] = m15
    x["_ltf_bars"] = m15
    # 旧口径：小周期 15m 连续 3 根 → 13:45 收盘（14:09 左右送达）触发首次轻仓入场
    P_ = STF._pivot_for(x, h1)
    mx = STF._mirror_x(dict(x, rs=x["rs_low"]), P_)
    mx["_ltf_mirror_pivot"] = P_
    mx["_ltf_extreme_bars"] = STF._mirror_bars(m15, P_)
    old = STF.find_three_close_below_ltf(mx, STF._mirror_bars(h1, P_))
    assert old is not None and old["is_ltf"] is True
    # 新口径：1H 只有 13:00 一根收在颈上，14:00 即收回颈下 → 不确认
    assert STF.find_htf_confirm_first_entry(mx, STF._mirror_bars(h1, P_)) is None
    ts = {}
    cands = STF.evaluate_ticket(dict(x), h1, 0, ts)
    assert not _first(cands), [c["kind"] for c in cands]
    # 14:11 时点之前（截至 14:00 1H 收盘）同样不发
    h1_cut = [b for b in h1 if b[0] + 3_600_000 <= 1797660000000]
    assert not _first(STF.evaluate_ticket(dict(x), h1_cut, 0, {}))


# ---------------------------------------------------------------- T-85 / T-86 不受影响
def test_t85_t86_stage_nodes_still_present():
    src = (BT / "stage_tracking_followup.py").read_text(encoding="utf-8")
    for k in ("stage_ltf_neck_retest_start", "stage_ltf_neck_reclaim_success",
              "stage_rs_intrabar_pierce_alert", "stage_rs_reclaim_exit", "stage_rs_reject_second_entry"):
        assert k in src
    assert "_t85_ltf_retest_nodes(x, bars, cut_ms, ticket_state, out)" in src
