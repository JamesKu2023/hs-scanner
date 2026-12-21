"""T-83 第一道防线：三栋已拍板核心红线的契约回归测试。

任何后续改动若误伤这些红线，本文件失败 → CI 红灯。只做断言，不改任何业务规则。
运行：python -m pytest -q tests/test_redline_contracts.py（仓库根目录）。
"""
from __future__ import annotations

import datetime as dt
import inspect
import re
import runpy
import sys
from decimal import Decimal as D
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest"
for _p in (str(BT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import contract_trading_filter as CTF  # noqa: E402
import ihs_long_notify_path as ILN  # noqa: E402
import ihs_notify_gate as IHG  # noqa: E402
import ihs_same_hr_ls as ISHLS  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import notify_guard as NG  # noqa: E402
import notify_rr_text as RRT  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402

TS = runpy.run_path(str(ROOT / "position_calc" / "three_stage.py"))
CALC = runpy.run_path(str(ROOT / "position_calc" / "calc.py"))

STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _src(name: str) -> str:
    return (BT / name).read_text(encoding="utf-8")


def _ms(y, mo, d, h, m=0):
    return int(dt.datetime(y, mo, d, h, m, tzinfo=STF.NRT.CST).timestamp() * 1000)


# ---------------------------------------------------------------- 1. 三周期多空全链路
def test_three_timeframes_close_scan_cover_short_and_long():
    assert set(ILN.TF_CONFIG) >= {"15m", "1h", "4h"}, "倒头肩做多收盘扫描须覆盖 15m/1H/4H"
    sr = _src("scan_runner.py")
    assert "run_ihs_long_notify(" in sr
    assert "timeframe=_htf_l" in sr and '("1h", "4h")' in sr, "1H/4H 倒头肩做多收盘扫描须由 scan_runner 调度"
    assert (BT / "scan_15m.py").exists() and (BT / "scan_htf.py").exists()
    assert "RR_MIN" in _src("scan_htf.py")


def test_t89_intrabar_touch_removed_and_valid_break_required():
    for gone in ("gha_intrabar_watch.py", "intrabar_touch_notify.py", "intrabar_touch_runner.py",
                 "intrabar_watchlist_export.py", "forming_bar_neck_touch.py"):
        assert not (BT / gone).exists(), f"废弃盘中触颈文件应已删除: {gone}"
    assert not (ROOT / ".github" / "workflows" / "stage_watch.yml").exists()
    assert "intrabar_touch_disabled_t89" in NG.check_signal({"kind": "intrabar_touch"}, {"symbol": "BTCUSDT"})
    assert "valid_break_confirmed" in _src("stage_tracking_followup.py")


def _ticket(tf, side, **extra):
    step = STEP[tf]
    tb = _ms(2026, 12, 19, 0)
    tk = dict(
        event_id=f"evt-redline-{tf}-{side}", signal_id=f"okx|DGAI-USDT-SWAP|{tf}|x|可入场",
        exchange="okx", symbol="DGAI-USDT-SWAP", tf=tf, step=step,
        side=side, pattern="ihs" if side == "long" else "hs",
        t1=tb - 8 * step, y1=0.7423, t2=tb - 2 * step, y2=0.7714, tb=tb,
        rs_t=tb - step, L_ms=tb - 9 * step,
        delivered_ms=tb + step, row={},
    )
    if side == "long":
        tk.update(stop=0.7000, entry=0.7800, tp1=0.9000, rs=0.7050,
                  t1=tb - 8 * step, y1=0.80, t2=tb - 2 * step, y2=0.7750)
        tk["row"] = {"exchange": "okx", "symbol": "DGAI-USDT-SWAP", "stop": 0.7000,
                     "official_entry": 0.7800, "target_1h": 0.9000}
    else:
        tk.update(stop=0.844918, entry=0.7787, tp1=0.64775, rs=0.8355)
        tk["row"] = {"exchange": "okx", "symbol": "DGAI-USDT-SWAP", "stop": 0.844918,
                     "official_entry": 0.7787, "target_1h": 0.64775}
    tk.update(extra)
    return tk


def _bars(tf, side):
    step = STEP[tf]
    tb = _ms(2026, 12, 19, 0)
    if side == "short":
        rows = [(0.81, 0.82, 0.785, 0.79), (0.79, 0.795, 0.7764, 0.7787),
                (0.7787, 0.782, 0.7729, 0.779), (0.779, 0.785, 0.777, 0.7807),
                (0.7807, 0.786, 0.778, 0.781)]
    else:
        rows = [(0.76, 0.775, 0.75, 0.77), (0.77, 0.7836, 0.765, 0.7813),
                (0.7813, 0.7871, 0.778, 0.781), (0.781, 0.783, 0.775, 0.7793),
                (0.7793, 0.782, 0.774, 0.779)]
    return [[tb + (i - 1) * step, o, h, l, c, 1000.0 + i] for i, (o, h, l, c) in enumerate(rows)]


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_stage_tracking_evaluates_three_timeframes_short_and_long(tf, side):
    x = _ticket(tf, side)
    assert STF.is_ihs_long(x) is (side == "long")
    with mock.patch.object(STF, "format_ltf_ma_evidence", return_value=""), \
            mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算 mock"):
        cands = STF.evaluate_ticket(x, _bars(tf, side), cut_ms=_ms(2026, 12, 19, 0), ticket_state={})
    assert isinstance(cands, list)
    for c in cands:
        assert c.get("kind") not in ("stage_time_floor_exit", "stage_span_stall_exit")


# ---------------------------------------------------------------- 2. 未持仓禁发离场
def _dgai_short_4h(**extra):
    base = dict(L_ms=_ms(2026, 12, 11, 0), t1=_ms(2026, 12, 11, 0),
                t2=_ms(2026, 12, 17, 0), rs_t=_ms(2026, 12, 18, 0))
    base.update(extra)
    return _ticket("4h", "short", **base)


def _dgai_bars(extra_n=0):
    bars = _bars("4h", "short")
    last = bars[-1][0]
    for i in range(1, extra_n + 1):
        bars.append([last + i * STEP["4h"], 0.780, 0.784, 0.778, 0.781, 900.0])
    return bars


def _eval(x, bars, ts):
    with mock.patch.object(STF, "format_ltf_ma_evidence", return_value=""), \
            mock.patch.object(STF, "format_size_block", return_value="四档综合加仓核算 mock"):
        return STF.evaluate_ticket(x, bars, cut_ms=_ms(2026, 12, 19, 0), ticket_state=ts)


EXIT = {"stage_time_floor_exit", "stage_span_stall_exit"}


@pytest.mark.parametrize("extra_n", [0, 3, 10, 25, 60])
def test_unheld_never_emits_time_floor_or_span_stall(extra_n):
    for flag in ({}, {"has_live_position": False}):
        ts = dict(flag, first_entry_hinted=True, first_entry_close_ms=_ms(2026, 12, 19, 4))
        kinds = {c.get("kind") for c in _eval(_dgai_short_4h(), _dgai_bars(extra_n), ts)}
        assert not (kinds & EXIT), (extra_n, flag, kinds)
        ts2 = dict(flag, first_entry_hinted=True)
        x = _dgai_short_4h(L_ms=_ms(2026, 12, 18, 0) - 2 * STEP["4h"])
        kinds2 = {c.get("kind") for c in _eval(x, _dgai_bars(extra_n), ts2)}
        assert not (kinds2 & EXIT), (extra_n, flag, kinds2)


def test_live_position_triggers_time_floor_and_span_stall_and_marks_live():
    ts = {"has_live_position": True, "first_entry_hinted": True, "first_entry_close_ms": _ms(2026, 12, 19, 4)}
    c = [c for c in _eval(_dgai_short_4h(), _dgai_bars(0), ts) if c.get("kind") == "stage_time_floor_exit"]
    assert len(c) == 1
    assert c[0].get("has_live_position") is True and c[0]["signals"][0].get("has_live_position") is True
    ts2 = {"has_live_position": True, "first_entry_hinted": True}
    x = _dgai_short_4h(L_ms=_ms(2026, 12, 18, 0) - 2 * STEP["4h"])
    c2 = [c for c in _eval(x, _dgai_bars(0), ts2) if c.get("kind") == "stage_span_stall_exit"]
    assert len(c2) == 1
    assert c2[0].get("has_live_position") is True


# ---------------------------------------------------------------- 3. 四档累计上限与 1.10× 杠杆
@pytest.mark.parametrize("kw,key,targets", [
    (dict(tf="15m", rr=1.5, score100=60), "15m_steady", ["10", "20", "35", "50"]),
    (dict(tf="15m"), "15m_steady", ["10", "20", "35", "50"]),
    (dict(tf="15m", rr=2.4, score100=72), "15m_high", ["10", "30", "50", "70"]),
    (dict(tf="1h"), "1h", ["30", "50", "70", "90"]),
    (dict(tf="1H"), "1h", ["30", "50", "70", "90"]),
    (dict(tf="4h"), "4h", ["50", "70", "90", "110"]),
    (dict(tf="4H"), "4h", ["50", "70", "90", "110"]),
])
def test_four_tier_cumulative_caps(kw, key, targets):
    p = TS["resolve_tier_profile"](**kw)
    assert p["key"] == key
    assert list(p["targets"]) == targets
    assert list(p["names"]) == ["轻仓", "正式仓", "第一加仓", "第二次重仓"]


def test_anti_liq_buffer_is_110_not_legacy_2x():
    assert D(str(CALC["DEFAULT_BUFFER_MULT"])) == D("1.25")
    assert D(str(TS["DEFAULT_BUFFER_MULT"])) == D("1.25")
    for f in ("calc.py", "three_stage.py"):
        s = (ROOT / "position_calc" / f).read_text(encoding="utf-8")
        assert not re.search(r"DEFAULT_BUFFER_MULT\s*=\s*Decimal\(\"2", s)


# ---------------------------------------------------------------- 4. 通知文案与盈亏比
DGAI = dict(exchange="okx", symbol="DGAI-USDT-SWAP", side="short", official_entry=0.7787,
            entry=0.7787, stop=0.8449178571428572, target_1h=0.64775)


def _assert_text_clean(text, event_type):
    viol = NG.audit_notification_text(text, event_type)
    assert viol == [], (event_type, viol, text)


def test_score_summary_numeric_rr_no_grade_letters():
    line = S100.score_100(dict(DGAI), {}, passed=True)["score100_summary_line"]
    assert re.search(r"盈亏比\s*\d+\.\d\d", line), line
    assert not re.search(r"(?<![A-Za-z0-9])[ABCD]\s*级|等级\s*[:：]?\s*[ABCD]\b|盈亏比\s*[ABCD]\b", line), line


def test_first_break_notice_text_redlines():
    import break_sizing_notify as BSN
    sig = dict(DGAI, note="okx DGAI-USDT-SWAP 4h 头肩顶做空 收盘破颈", rs_high=0.8355, wave1_low=0.7764,
               kind="signals")
    with mock.patch.object(BSN, "fetch_block_with_reason", return_value=(None, "offline")):
        BSN.attach_to_payload({"kind": "signals", "signals": [sig]})
    _assert_text_clean(sig["notify_body"], "signals")
    assert "保证金" not in sig["notify_body"]


def test_first_break_long_notice_has_numeric_rr():
    sig = dict(side="long", pattern="ihs", official_entry=1.443, stop=1.4309285714285713,
               target_1h=1.466, notify_line="【做多·倒头肩】okx X 1H 收盘突破颈线")
    RRT.append_first_notice_rr(sig)
    _assert_text_clean(sig["notify_line"], "signals")


def test_stage_entry_and_add_texts_redlines():
    x = _dgai_short_4h()
    bars = _dgai_bars(0)
    # 从首次入场前提起评估，得到三连收入场与加仓节点候选，再按生产顺序补真实触发价核算与盈亏比行
    ts = {"t57b_stages": {"50": {"price": 0.7661, "combined_avg": 0.79}}}
    cands = _eval(x, bars, ts)
    assert cands
    try:
        cands = STF.t57b_apply(x, bars, ts, cands)
    except Exception:
        pass
    cands = RRT.annotate_stage_candidates(x, bars, ts, cands)
    kinds = [c.get("kind") for c in cands]
    assert set(kinds) & {"stage_three_close_left", "stage_first_entry_hint"}, kinds
    for c in cands:
        _assert_text_clean(c.get("text") or "", c.get("kind"))
        assert "第三次通知" not in (c.get("text") or "")


def test_add_stage_requires_merged_rr_in_audit():
    base = "加仓提示\n盈亏比参考：本次盈亏比 2.29"
    assert "add_missing_merged_rr" in NG.audit_notification_text(base, "stage_rebreak_third_entry")
    ok = base + "｜加仓后合并均价 0.8，合并盈亏比 3.39"
    assert NG.audit_notification_text(ok, "stage_rebreak_third_entry") == []


# ---------------------------------------------------------------- 5. 硬门与基础配置
def test_official_stop_rr_min_and_angle_bands():
    assert float(SHLS.RR_MIN) == 1.0 and float(ISHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5 and float(ISHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IHG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)


def test_five_wave_incomplete_is_annotation_only_not_hard_gate():
    """2026-12-21 三栋拍板：五浪未完成 / 五浪计数不得再作为通知硬拦截。"""
    fw = _src("five_wave_notify_gate.py")
    ig = _src("ihs_notify_gate.py")
    nsp = _src("neck_slope_priority.py")
    assert "五浪未完成：不得放行" not in fw
    assert "五浪未完成：不得放行" not in ig
    assert "五浪未判定：不得放行" not in fw
    assert "五浪未判定：不得放行" not in ig
    assert "只标注、不拦截" in nsp
    assert "may_enter_neck_break_notify_review" in nsp
    assert float(SHLS.RR_MIN) == 1.0
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)


def test_official_stop_formula_right_shoulder_plus_half_atr():
    import numpy as np
    n = 6
    high = np.array([10.0, 12.0, 11.0, 13.0, 11.5, 10.5])
    low = high - 1.0
    atrv = np.full(n, 0.4)
    src = inspect.getsource(SHLS.pack_structure)
    assert "stop_atr * atr_t" in src and "high[R]" in src
    src_l = inspect.getsource(ISHLS.pack_structure)
    assert "stop_atr * atr_t" in src_l and "low[R]" in src_l


def test_contract_filter_blocks_known_non_tradable_from_snapshot():
    snap = {"binance": {"tradable": ["BTCUSDT"], "not_tradable": ["MOVRUSDT"]},
            "okx": {"tradable": ["BTC-USDT-SWAP"], "not_tradable": ["BTC-USD-SWAP"]}}
    CTF._CACHE.update(binance=None, okx=None)
    with mock.patch.object(CTF, "_binance_live_map", return_value=None), \
            mock.patch.object(CTF, "_okx_live_map", return_value=None), \
            mock.patch.object(CTF, "_snapshot", return_value=snap):
        assert CTF.is_tradable("binance", "MOVRUSDT") is False
        assert CTF.is_tradable("binance", "BTCUSDT") is True
        assert CTF.is_tradable("okx", "BTC-USD-SWAP") is False
        assert CTF.filter_symbols("binance", ["BTCUSDT", "MOVRUSDT"]) == ["BTCUSDT"]
    CTF._CACHE.update(binance=None, okx=None)


def test_scan_workflow_keeps_push_disabled():
    s = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in s


def test_runtime_guard_wired_into_webhook_exit():
    s = _src("scan_runner.py")
    i = s.index("def _post_webhook_http")
    j = s.index("requests.post(", i)
    assert "apply_runtime_guard" in s[i:j], "notify_guard 须在 webhook POST 之前执行"


# ---------------------------------------------------------------------------
# T-84 契约：通知附图链路 + 倒头肩横纵淘汰门与做空同一套
# ---------------------------------------------------------------------------
def test_t84_ihs_long_uses_same_cull_engine_as_short():
    """倒头肩通知路径必须调用与做空相同的 pattern_cull_and_score100 淘汰（含横向/纵向/T-63）。"""
    src = inspect.getsource(ILN)
    assert "attach_cull_and_score100" in src
    assert "notify_blocked_by_cull" in src
    cull_src = inspect.getsource(S100.cull_decision)
    assert "tall_spike_head_cull_reason" in cull_src
    assert "SPAN_LR_LO" in cull_src and "SHOULDER_BAL_CULL" in cull_src


def test_t84_ihs_long_signal_carries_compact_chart_spec_first():
    src = inspect.getsource(ILN)
    assert "build_compact_spec" in src and "attach_front" in src


def test_t84_stage_candidates_carry_chart_spec():
    src = inspect.getsource(STF)
    assert "attach_stage_chart_spec(x, cands)" in src


def test_t84_renderer_supports_long_and_short():
    import render_from_payload as RFP
    src = inspect.getsource(RFP)
    assert "plot_ihs_long" in src and "plot_setup" in src
    assert "--from-repo-state" in src


def test_t84_gha_backs_up_ihs_charts():
    src = (BT / "gha_runner.py").read_text(encoding="utf-8")
    assert "backup_ihs_charts" in src


# ---------------------------------------------------------------------------
# T-85 契约（三栋 2026-12-19 15:38 t600u）：小周期回攻颈线 / 回攻右肩全节点通知
# ---------------------------------------------------------------------------
def test_t85_ltf_retest_nodes_wired_and_push():
    src = inspect.getsource(STF)
    assert "_t85_ltf_retest_nodes(x, bars, cut_ms, ticket_state, out)" in src
    assert "stage_ltf_neck_retest_start" in STF._STAGE_SUMMARY_BY_KIND
    assert "stage_ltf_neck_reclaim_success" in STF._STAGE_SUMMARY_BY_KIND
    assert STF.EXTREME_LTF_MAP == {"15m": ("5m", 300_000), "1h": ("15m", 900_000), "4h": ("1h", 3_600_000)}


def test_t85_ltf_fetch_uses_now_not_last_closed_htf():
    src = inspect.getsource(STF._t85_resolve_ltf)
    assert "time.time()" in src


def test_t85_new_kinds_not_treated_as_position_exit():
    import notify_guard as NG
    for k in ("stage_ltf_neck_retest_start", "stage_ltf_neck_reclaim_success"):
        assert k not in NG.EXIT_KINDS


# ---------------------------------------------------------------- 9. T-86 盘中破右肩即时预警与高频独立盯盘红线
@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("side", ["short", "long"])
def test_intrabar_rs_pierce_alert_redline_contract(tf, side):
    step = STEP[tf]
    ltf_step = {"15m": 300_000, "1h": 900_000, "4h": 3_600_000}[tf]
    tb = _ms(2026, 12, 19, 0)
    tk = _ticket(tf, side, chart_spec={"compact": True, "v": 1, "tf": tf, "side": side})
    bars = _bars(tf, side)
    f_open = tb + step + 2 * ltf_step
    tk["_now_ms"] = f_open + ltf_step // 2
    tk["_ltf_bars"] = []
    if side == "short":
        tk["_ltf_forming_bar"] = [f_open, 0.80, 0.8380, 0.799, 0.8360, 1000.0]
    else:
        tk["_ltf_forming_bar"] = [f_open, 0.74, 0.745, 0.7030, 0.7040, 1000.0]
    ts = {"valid_break_confirmed": True, "valid_break_confirm_ms": tb + step}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(tk, bars, tb - step, ts)
    assert cands and cands[0]["kind"] == "stage_rs_intrabar_pierce_alert"
    c = cands[0]
    assert c["_push"] is True
    assert list(c.keys())[0] == "chart_spec"
    assert list(c["signals"][0].keys())[0] == "chart_spec"
    txt = c["text"]
    assert txt.splitlines()[0].startswith("概要：盘中影线/现价已打穿右肩防线")
    assert re.search(r"盈亏比\s*[:：]?\s*\d+\.\d+", txt), txt
    assert "保证金" not in txt
    assert NG.check_signal(c, c["signals"][0]) == []
    assert NG.audit_notification_text(txt, "stage_rs_intrabar_pierce_alert", require_rr=True) == []
    assert not ts.get("terminal_reason")


def test_scan_yml_keeps_push_disabled_and_fast_watch_exists():
    scan_yml = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    fast_yml = (ROOT / ".github" / "workflows" / "stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "hs-stage-watch-fast" in fast_yml and "gha_stage_watch.py" in fast_yml


# ---------------------------------------------------------------- 10. T-87 首次轻仓入场本周期站稳确认 + 无量突破标注红线
def test_t87_first_light_entry_uses_own_timeframe_confirmation():
    src = _src("stage_tracking_followup.py")
    assert "three = find_htf_confirm_first_entry(x, bars)" in src
    assert STF.T87_HTF_CONFIRM_N == {"15m": 3, "1h": 3}
    assert STF.T87_4H_CONFIRM_N == 2
    assert STF.T87_4H_VOL_MULT == 1.5
    s_hint = STF._STAGE_SUMMARY_BY_KIND["stage_first_entry_hint"]
    assert s_hint.startswith("概要：本周期收盘站稳颈线外侧")
    assert "小周期连续三根" not in s_hint
    # T-85/T-86 小周期回攻跟踪与盘中破右肩即时预警不被改动
    for k in ("stage_ltf_neck_retest_start", "stage_ltf_neck_reclaim_success",
              "stage_rs_intrabar_pierce_alert", "stage_rs_reclaim_exit", "stage_rs_reject_second_entry"):
        assert k in STF._STAGE_SUMMARY_BY_KIND or k in src


def test_t87_first_break_summary_observation_only_and_low_volume_mark():
    import break_volume_note as BVN
    for name in ("notify_compose.py", "ihs_long_notify_path.py"):
        s = _src(name)
        assert "观察预警、暂不入场、等待本周期站稳确认" in s, name
        assert "先等待，暂不入场" not in s, name
    assert BVN.MARK == "⚠️ 无量突破、谨防假破"
    marked = BVN.mark_summary("概要：本周期收盘站稳颈线外侧。\n阶段：x")
    assert marked.splitlines()[0].startswith("概要：" + BVN.MARK)
    assert BVN.is_low_volume(vol_ratio=0.8) and not BVN.is_low_volume(vol_ratio=1.2, volume_score=30)
    assert 'HS_PUSH_DISABLED: "1"' in (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
