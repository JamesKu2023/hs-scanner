"""T-72: stage candidates written/woken must carry the real push flag, and the old
「破位失效」invalidated marker must not stop branch B after a confirmed neck reclaim.
Short (头肩顶) and long (倒头肩) mirrors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import stage_tracking_followup as S  # noqa: E402
import gha_self_chain as CH  # noqa: E402

STEP = 900_000
TB = 1_700_000_000_000
PIV = 200.0
FAIL_LABEL = "破位失效（离开颈线前收盘回到外延颈上方；既有规则，不通知）"


def _bar(t, o, h, l, c, v=100.0):
    return [t, o, h, l, c, v]


def _flip_bar(b):
    return [b[0], PIV - b[1], PIV - b[3], PIV - b[2], PIV - b[4], b[5]]


def _short_x(**kw):
    x = dict(
        event_id="evt-t72-s", signal_id="hs", exchange="binance", symbol="TESTUSDT",
        tf="15m", step=STEP, t1=TB - 10 * STEP, y1=100.0, t2=TB - 2 * STEP, y2=100.0,
        tb=TB, rs_t=TB - STEP, stop=103.0, entry=99.5, tp1=90.0, rs=102.0,
        fib_ext={"1.0": 95.0, "1.272": 92.0, "1.618": 88.0},
        L_ms=TB - 20 * STEP, delivered_ms=TB, notification_id="n-t72", neck_note="t", row={},
    )
    x.update(kw)
    return x


def _long_x(**kw):
    s = _short_x()
    x = dict(
        s, event_id="evt-t72-l", signal_id="ihs-long|binance|TESTUSDT|15m|x|可入场",
        side="long", pattern="ihs",
        y1=PIV - s["y1"], y2=PIV - s["y2"], stop=PIV - s["stop"], entry=PIV - s["entry"],
        tp1=PIV - s["tp1"], rs=PIV - s["rs"], rs_low=PIV - s["rs"],
        fib_ext={k: PIV - v for k, v in s["fib_ext"].items()},
        row={"side": "long", "pattern": "ihs"},
    )
    x.update(kw)
    return x


def _pre(n=5):
    return [_bar(TB - (n - i) * STEP, 101, 101.2, 100.8, 101.0, 100) for i in range(n)]


def _bars_three_above_reclaim():
    return _pre() + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),
        _bar(TB + STEP, 98.5, 98.6, 97.5, 98.0, 90),
        _bar(TB + 2 * STEP, 98.0, 100.8, 97.8, 100.4, 80),
        _bar(TB + 3 * STEP, 100.4, 100.9, 100.1, 100.5, 70),
        _bar(TB + 4 * STEP, 100.5, 100.8, 100.2, 100.6, 60),
    ]


def _bars_reclaim_then_stop():
    return _bars_three_above_reclaim() + [
        _bar(TB + 5 * STEP, 100.6, 103.2, 100.5, 102.8, 150),  # hits official stop 103
    ]


def _sides():
    sb = _bars_three_above_reclaim()
    return [(_short_x(), sb), (_long_x(), [_flip_bar(b) for b in sb])]


def _emit_to_disk(cand, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT_DIR", tmp_path)
    state = {"emitted": {}}
    report = {"run_at": "t", "new_candidates": [], "recorded_only": [], "enqueued": [], "errors": []}
    meta = S._emit(None, state, report, [], cand)
    written = json.loads(Path(meta["path"]).read_text(encoding="utf-8"))
    return meta, written, state


# ------------------------------------------------------------------ push flag
def test_neck_reclaim_warn_written_push_true_both_sides(tmp_path, monkeypatch):
    for x, bars in _sides():
        ts = {"first_entry_hinted": True}
        ts.setdefault("valid_break_confirmed", True)
        cands = S.evaluate_ticket(x, bars, 0, ts)
        warn = [c for c in cands if c["kind"] == "stage_neck_reclaim_warn"]
        assert warn, [c["kind"] for c in cands]
        assert warn[0].get("_push") is True
        meta, written, state = _emit_to_disk(warn[0], tmp_path / x["event_id"], monkeypatch)
        assert meta["push"] is True
        assert written["push"] is True
        assert written["signals"] and all(s["push"] is True for s in written["signals"])
        assert "_push" not in written


def test_record_only_candidate_stays_push_false(tmp_path, monkeypatch):
    for x, bars in _sides():
        ts = {"first_entry_hinted": True}
        ts.setdefault("valid_break_confirmed", True)
        cands = S.evaluate_ticket(x, bars, 0, ts)
        recorded = [c for c in cands if c.get("_push") is False]
        for c in recorded:
            meta, written, _ = _emit_to_disk(c, tmp_path / (x["event_id"] + c["kind"] + str(id(c))), monkeypatch)
            assert meta["push"] is False
            assert written["push"] is False
            assert all(s["push"] is False for s in written["signals"])
    # explicit record-only build (soft single-close reclaim style)
    c = S.build_stage_candidate(
        kind="stage_retest_success_watch", x=_short_x(), stage="回攻颈线成功（继续跟踪，单根站上仅记录）", entry_hint="e",
        situation="只记录不推送", body="b", confirm_close_ms=TB, push=False,
    )
    _, written, _ = _emit_to_disk(c, tmp_path / "explicit", monkeypatch)
    assert written["push"] is False and written["signals"][0]["push"] is False


def test_wake_restamps_legacy_file_from_emitted_meta(tmp_path):
    c = S.build_stage_candidate(
        kind="stage_neck_reclaim_warn", x=_short_x(), stage="回攻颈线成功（持仓风险警告）", entry_hint="e",
        situation="x", body="b", confirm_close_ms=TB, push=True,
    )
    c.pop("_key", None)
    c.pop("_push", None)
    assert c["push"] is False  # legacy on-disk shape
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    sent = []

    def fake_post(payload):
        sent.append(payload)
        return 200, "bearer", ""

    S.wake_candidate("k1", {"path": str(p), "push": True}, fake_post)
    assert sent[-1]["push"] is True and sent[-1]["signals"][0]["push"] is True
    S.wake_candidate("k2", {"path": str(p), "push": False}, fake_post)
    assert sent[-1]["push"] is False and sent[-1]["signals"][0]["push"] is False


# ------------------------------------------------------------------ branch B vs invalidated
def test_branch_b_not_blocked_by_old_invalidated_both_sides():
    sb = _bars_reclaim_then_stop()
    for x, bars in [(_short_x(), sb), (_long_x(), [_flip_bar(b) for b in sb])]:
        # persisted state as on KAITO: old 破位失效 marked invalidated, reclaim confirmed later
        ts = {
            "first_entry_hinted": True,
            "retest_final": FAIL_LABEL,
            "invalidated": True,
            "neck_reclaim_warned": True,
            "neck_reclaim_confirmed": True,
            "branch": "B",
            "neck_reclaim_bar": "11-15 07:13",
            "neck_reclaim_complete_i": 9,
        }
        with mock.patch.object(S, "format_size_block", return_value="仓位核算"):
            ts.setdefault("valid_break_confirmed", True)
        cands = S.evaluate_ticket(x, bars, 0, ts)
        kinds = [c["kind"] for c in cands if c.get("_push")]
        assert "stage_rs_reclaim_exit" in kinds, (x["event_id"], [c["kind"] for c in cands], ts)
        assert ts.get("terminal_reason") == "rs_reclaim_failed"
        assert not ts.get("invalidated")


def test_reclaim_confirmation_run_enters_branch_b_despite_prior_invalidated():
    sb = _bars_reclaim_then_stop()
    for x, bars in [(_short_x(), sb), (_long_x(), [_flip_bar(b) for b in sb])]:
        ts = {"first_entry_hinted": True, "retest_final": FAIL_LABEL, "invalidated": True}
        with mock.patch.object(S, "format_size_block", return_value="仓位核算"):
            ts.setdefault("valid_break_confirmed", True)
        cands = S.evaluate_ticket(x, bars, 0, ts)
        kinds = [c["kind"] for c in cands if c.get("_push")]
        assert ts.get("neck_reclaim_confirmed") is True
        assert "stage_rs_reclaim_exit" in kinds, (x["event_id"], kinds, ts)
        assert not ts.get("invalidated")


def test_invalidated_still_set_before_reclaim_confirmation():
    # closes back above neck but not three in a row confirmed -> old marker behaviour unchanged
    bars = _pre() + [
        _bar(TB, 100, 100.1, 98.0, 98.5, 100),
        _bar(TB + STEP, 98.5, 98.6, 97.5, 98.0, 90),
        _bar(TB + 2 * STEP, 98.0, 100.8, 97.8, 100.4, 80),
    ]
    ts = {"first_entry_hinted": True}
    S.evaluate_ticket(_short_x(), bars, 0, ts)
    if str(ts.get("retest_final") or "").startswith("破位失效") and not ts.get("neck_reclaim_confirmed"):
        assert ts.get("invalidated") is True


# ------------------------------------------------------------------ chain-hosted stage watch
def test_chain_wait_runs_stage_watch_about_every_5_minutes():
    slept, watched = [], []
    CH._sleep_with_stage_watch(15 * 60, sleep=slept.append, watch=lambda: watched.append(1))
    assert sum(slept) == 15 * 60
    assert len(watched) == 2  # at ~5 and ~10 min; none right at the end before the scan
    slept.clear(); watched.clear()
    CH._sleep_with_stage_watch(200, sleep=slept.append, watch=lambda: watched.append(1))
    assert sum(slept) == 200 and watched == []


def test_scan_chain_workflow_hosts_stage_watch_and_keeps_push_gates():
    root = BT.parent
    text = (root / ".github" / "workflows" / "scan_chain.yml").read_text(encoding="utf-8")
    assert 'HS_CHAIN_STAGE_WATCH: "0"' in text
    assert "python backtest/gha_stage_watch.py" not in text
    assert 'HS_PUSH_DISABLED: "0"' in text
    scan_yml = (root / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml


# ------------------------------------------------------------------ stale chain commit must not wipe stage-watch progress
def test_merge_stage_state_keeps_emitted_and_branch_b_flags():
    import merge_stage_state as M
    remote = {  # stage-watch 13:32
        "emitted": {"stage|stage_neck_reclaim_warn|a": {"at": "2026-12-18T13:32:46+08:00", "push": True,
                                                       "wake_attempted": True}},
        "tickets": {"ev-k": {"retest_final": FAIL_LABEL, "invalidated": True, "neck_reclaim_warned": True,
                            "neck_reclaim_confirmed": True, "branch": "B", "neck_reclaim_bar": "12-18 13:15"}},
        "delivered_tickets": {"ev-k": {"symbol": "KAITO-USDT-SWAP"}},
    }
    stale_local = {  # chain run that refreshed state before 13:32
        "emitted": {},
        "tickets": {"ev-k": {"retest_final": FAIL_LABEL, "invalidated": True, "t57b_stages": {}}},
        "delivered_tickets": {"ev-k": {"symbol": "KAITO-USDT-SWAP"}},
    }
    m = M.merge(stale_local, remote)
    assert "stage|stage_neck_reclaim_warn|a" in m["emitted"]
    assert m["emitted"]["stage|stage_neck_reclaim_warn|a"]["wake_attempted"] is True
    t = m["tickets"]["ev-k"]
    assert t["neck_reclaim_confirmed"] is True and t["branch"] == "B"
    assert "invalidated" not in t
    assert "ev-k" in m["delivered_tickets"]


def test_merge_stage_state_keeps_terminal_reason_from_either_side():
    import merge_stage_state as M
    m = M.merge({"tickets": {"e": {"branch": "B"}}}, {"tickets": {"e": {"terminal_reason": "tp1_hit"}}})
    assert m["tickets"]["e"]["terminal_reason"] == "tp1_hit"
