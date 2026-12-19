"""T-83 第二道防线：notify_guard 运行时硬拦截与文案审计单元测试。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest"
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import notify_guard as NG  # noqa: E402

RR = "\n盈亏比参考：盈亏比 1.98（入场参考 0.7787 → 官方 TP1 0.64775，官方止损 0.844918）"


def _sig(**kw):
    s = dict(exchange="okx", symbol="DGAI-USDT-SWAP", kind="signals", notify_body="okx DGAI 4h 收盘破颈" + RR)
    s.update(kw)
    return s


def test_blocks_exit_without_live_position():
    for extra in ({}, {"has_live_position": False}):
        p = {"kind": "stage_time_floor_exit", "signals": [_sig(kind="stage_time_floor_exit",
                                                              text="时间托底：已满 3 根，建议离场。" + RR, **extra)]}
        assert NG.apply_runtime_guard(p, log=lambda m: None)["blocked"] is True
        p2 = {"kind": "stage_span_stall_exit", "signals": [_sig(kind="stage_span_stall_exit",
                                                               text="形态跨度滞留：建议离场" + RR, **extra)]}
        assert NG.apply_runtime_guard(p2, log=lambda m: None)["blocked"] is True


def test_allows_exit_with_declared_live_position():
    p = {"kind": "stage_time_floor_exit", "signals": [_sig(kind="stage_time_floor_exit", has_live_position=True,
                                                          text="时间托底：已满 3 根，建议离场。" + RR)]}
    rep = NG.apply_runtime_guard(p, log=lambda m: None)
    assert rep["blocked"] is False and len(p["signals"]) == 1
    p2 = {"kind": "stage_span_stall_exit", "has_live_position": True,
          "signals": [_sig(kind="stage_span_stall_exit", text="形态跨度滞留：建议离场" + RR)]}
    assert NG.apply_runtime_guard(p2, log=lambda m: None)["blocked"] is False


def test_blocks_culled_pattern():
    p = {"kind": "signals", "signals": [_sig(status="形态淘汰·纵横不对称")]}
    assert NG.apply_runtime_guard(p, log=lambda m: None)["blocked"] is True


def test_blocks_snapshot_non_tradable_and_allows_unknown():
    NG._SNAP_CACHE.clear()
    p = {"kind": "signals", "signals": [_sig(exchange="binance", symbol="MOVRUSDT")]}
    rep = NG.apply_runtime_guard(p, log=lambda m: None)
    assert rep["blocked"] is True and "non_tradable_contract" in rep["reason"]
    p_ok = {"kind": "signals", "signals": [_sig(exchange="binance", symbol="BTCUSDT")]}
    assert NG.apply_runtime_guard(p_ok, log=lambda m: None)["blocked"] is False
    p_unknown = {"kind": "signals", "signals": [_sig(exchange="okx", symbol="NOT-IN-SNAPSHOT-USDT-SWAP")]}
    assert NG.apply_runtime_guard(p_unknown, log=lambda m: None)["blocked"] is False


def test_snapshot_unavailable_fails_open(tmp_path):
    NG._SNAP_CACHE.clear()
    with mock.patch.object(NG, "SNAPSHOT_PATH", tmp_path / "missing.json"):
        p = {"kind": "signals", "signals": [_sig(exchange="binance", symbol="MOVRUSDT")]}
        assert NG.apply_runtime_guard(p, log=lambda m: None)["blocked"] is False
    NG._SNAP_CACHE.clear()


def test_partial_block_keeps_legit_signals():
    p = {"kind": "signals", "signals": [_sig(), _sig(exchange="binance", symbol="MOVRUSDT")]}
    rep = NG.apply_runtime_guard(p, log=lambda m: None)
    assert rep["blocked"] is False
    assert [s["symbol"] for s in p["signals"]] == ["DGAI-USDT-SWAP"]


def test_text_violations_logged_but_not_blocked_in_production():
    logs = []
    bad = "形态等级: A｜第三次通知｜保证金约 3 USDT｜三档综合加仓核算（按目标总可亏 15/30/50 USDT"
    p = {"kind": "signals", "signals": [_sig(notify_body=bad)]}
    rep = NG.apply_runtime_guard(p, log=logs.append)
    assert rep["blocked"] is False and len(p["signals"]) == 1
    v = rep["audit"][0]["violations"]
    for code in ("missing_numeric_rr", "third_notice_wording", "first_break_contains_margin"):
        assert code in v, v
    assert any(x.startswith("grade_letter") for x in v)
    assert any(x.startswith("legacy_tier_text") for x in v)
    assert any("AUDIT" in m for m in logs)
    assert rep.get("strict_failed") is None
    assert NG.apply_runtime_guard(copy.deepcopy(p), log=logs.append, strict=True)["strict_failed"] is True


def test_audit_clean_texts_and_stage_margin_allowed():
    assert NG.audit_notification_text("收盘破颈" + RR, "signals") == []
    assert NG.audit_notification_text("阶段\n保证金说明" + RR, "stage_first_entry_hint") == []
    assert NG.audit_notification_text("第二次通知 三连收" + RR, "stage_three_close_left") == []
    assert NG.audit_notification_text("四档综合加仓核算（4H 档(50/70/90/110)）" + RR, "signals") == []
    assert NG.audit_notification_text("MACD 与 ATR" + RR, "signals") == []


def test_guard_internal_error_fails_open():
    with mock.patch.object(NG, "check_signal", side_effect=RuntimeError("boom")):
        p = {"kind": "signals", "signals": [_sig()]}
        assert NG.apply_runtime_guard(p, log=lambda m: None)["blocked"] is False


def test_webhook_exit_returns_guard_blocked_without_post():
    import scan_runner as SR
    p = {"kind": "stage_time_floor_exit", "signals": [_sig(kind="stage_time_floor_exit",
                                                          text="时间托底：建议离场" + RR)]}
    with mock.patch.object(SR.requests, "post", side_effect=AssertionError("must not post")):
        status, style, _ = SR._post_webhook_http(p)
    assert status == 0 and style == "guard_blocked"
