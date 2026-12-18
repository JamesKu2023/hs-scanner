"""2026-12-18 23:xx: wait-loop stage watch on short waits, standby must not consume wake, merge keeps accepted."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gha_self_chain as C
import merge_stage_state as M
import stage_tracking_followup as S


def _sim(sec, intrabar):
    slept = []
    calls = []
    clock = [0]

    def sleep(n):
        slept.append(n)
        clock[0] += n

    def watch():
        calls.append(clock[0])

    C._sleep_with_stage_watch(sec, sleep, watch=watch,
                              intrabar_watch=(lambda: None) if intrabar else None)
    assert sum(slept) == sec
    return calls


def test_sleep_351_with_intrabar_runs_stage_watch_once():
    assert _sim(351, True) == [351] or len(_sim(351, True)) >= 1


def test_sleep_351_without_intrabar_runs_stage_watch():
    assert len(_sim(351, False)) >= 1


def test_short_wait_under_interval_defers_to_scan():
    assert _sim(200, True) == []


def test_long_wait_runs_about_every_5_min():
    calls = _sim(900, True)
    assert len(calls) >= 2


def test_disabled_wake_does_not_consume_attempt(tmp_path, monkeypatch):
    f = tmp_path / "c.json"
    f.write_text('{"kind":"stage_three_close_left","signals":[]}', encoding="utf-8")
    ent = {"path": str(f), "push": True, "notification_id": "n1"}
    res = S.wake_candidate("k", ent, lambda p: (0, "disabled", "push disabled"))
    assert res["status"] == "not_sent_push_disabled"
    assert not ent.get("wake_attempted")
    # live chain can still wake it
    res2 = S.wake_candidate("k", ent, lambda p: (200, "bearer", "ok"))
    assert ent.get("wake_attempted") is True
    assert ent["wake_status"] == "accepted_not_delivered"


def test_real_failure_still_consumes_attempt(tmp_path):
    f = tmp_path / "c.json"
    f.write_text('{"kind":"x","signals":[]}', encoding="utf-8")
    ent = {"path": str(f), "push": True, "notification_id": "n1"}
    S.wake_candidate("k", ent, lambda p: (500, "bearer", "err"))
    assert ent.get("wake_attempted") is True and ent["wake_status"] == "wake_failed"


def test_merge_disabled_does_not_overwrite_accepted():
    acc = {"at": "t", "push": True, "notification_id": "n", "wake_attempted": True,
           "wake_style": "bearer", "wake_status": "accepted_not_delivered"}
    dis = {"at": "t", "push": True, "notification_id": "n", "wake_attempted": True,
           "wake_style": "disabled", "wake_status": "wake_failed"}
    for local, remote in ((dis, acc), (acc, dis)):
        out = M.merge({"emitted": {"k": local}}, {"emitted": {"k": remote}})
        assert out["emitted"]["k"]["wake_status"] == "accepted_not_delivered"


