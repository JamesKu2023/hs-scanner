"""三栋 2026-12-19 09:57：盈亏比显示具体数值（不写 A/B/C/D）；每次通知带盈亏比；加仓带合并盈亏比。
另：欧易 1H/4H 阶段跟踪取 K 线 bar 参数须大写。只测展示与取数参数，不改任何门槛。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import notify_rr_text as R  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402

DGAI = dict(exchange="okx", symbol="DGAI-USDT-SWAP", side="short", official_entry=0.7787,
            entry=0.7787, stop=0.8449178571428572, target_1h=0.64775)


def test_score_summary_shows_numeric_rr_not_letters():
    out = S100.score_100(dict(DGAI), {}, passed=True)
    line = out["score100_summary_line"]
    assert "盈亏比 1.98" in line
    for g in ("盈亏比 A", "盈亏比 B", "盈亏比 C", "盈亏比 D"):
        assert g not in line
    assert out["score100_rr_tier"] == "B"  # 内部字段保留兼容


def test_score_summary_rr_below_one_shows_value_and_missing_shows_dash():
    low = S100.score_100(dict(official_entry=0.80, stop=0.8449, target_1h=0.79), {}, passed=True)
    assert "盈亏比 0.22" in low["score100_summary_line"]
    miss = S100.score_100({}, {}, passed=True)
    assert "盈亏比 —" in miss["score100_summary_line"]


def test_first_notice_rr_line_uses_0618_and_official():
    import break_sizing_notify as B
    sig = dict(DGAI, note="x", rs_high=0.8355, wave1_low=0.7764)
    B.attach_to_payload({"signals": [sig]})
    body = sig["notify_body"]
    assert "盈亏比参考：盈亏比 1.98（入场参考 0.7787（官方入场）" in body
    assert "0.618回踩参考 0.812924：盈亏比 5.16" in body
    B.attach_to_payload({"signals": [sig]})
    assert sig["notify_body"].count(R.RR_MARK) == 1  # 幂等


def test_first_notice_long_rr():
    sig = dict(side="long", pattern="ihs", official_entry=1.443, stop=1.4309285714285713,
               target_1h=1.466, notify_line="L")
    R.append_first_notice_rr(sig)
    assert "盈亏比 1.91" in sig["notify_line"]


def test_stage_add_shows_single_and_merged_rr():
    x = dict(side="short", entry=0.7787, stop=0.8449178571428572, tp1=0.64775)
    ts = {"t57b_stages": {"30": {"price": 0.785, "combined_avg": 0.80}}}
    line = R.stage_rr_line(x, "stage_rebreak_third_entry", ts)
    assert "本次盈亏比 2.29" in line
    assert "加仓后合并均价 0.8，合并盈亏比 3.39" in line


def test_stage_add_with_tight_stop_and_long_mirror_side():
    x = dict(side="short", entry=0.7787, stop=0.8449178571428572, tp1=0.64775)
    ts = {"t57b_stages": {"50": {"price": 0.75, "combined_avg": 0.79, "tight_stop": 0.83}}}
    line = R.stage_rr_line(x, "stage_third_entry_hint", ts)
    assert "收紧保护止损 0.83" in line and "按官方止损 0.844918 合并盈亏比 2.59" in line
    xl = dict(side="long", pattern="ihs", entry=1.443, stop=1.4309285714285713, tp1=1.466)
    ll = R.stage_rr_line(xl, "stage_second_entry_hint", {"t57b_stages": {"30": {"price": 1.45, "combined_avg": 1.446}}})
    assert "本次盈亏比 0.84" in ll and "合并盈亏比 1.33" in ll


def test_stage_non_add_has_rr_and_unavailable_when_past_stop():
    x = dict(side="short", entry=0.7787, stop=0.8449178571428572, tp1=0.64775)
    assert "盈亏比 1.98" in R.stage_rr_line(x, "stage_neck_reclaim_warn", {})
    assert R.rr_value("short", 0.85, 0.64775, 0.8449) is None
    cands = [{"kind": "stage_fib_1.0", "text": "t", "signals": [{"text": "t"}]}]
    R.annotate_stage_candidates(x, [], {}, cands)
    assert R.RR_MARK in cands[0]["text"] and R.RR_MARK in cands[0]["signals"][0]["text"]


def test_okx_bar_param_uppercase_hours():
    import stage_tracking_followup as STF
    assert STF._OKX_BAR["4h"] == "4H" and STF._OKX_BAR["1h"] == "1H" and STF._OKX_BAR["15m"] == "15m"
    src = (HERE / "stage_tracking_followup.py").read_text(encoding="utf-8")
    assert "&bar={_OKX_BAR.get(" in src
