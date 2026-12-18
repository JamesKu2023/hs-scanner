"""Record-only (push=False) emitted keys must not permanently block a now-required stage notice.

Short & long alike. Already push=True/enqueued keys stay deduplicated. Expired events and
stale volume warnings (which reach _emit with push=False) stay blocked.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stage_tracking_followup as S


class _Store:
    def __init__(self):
        self.calls = []

    def enqueue_candidate(self, cand):
        self.calls.append(cand)
        return {"id": "notification-promoted"}


def _cand(kind="stage_three_close_left", push=True, key="stage|stage_three_close_left|abc", side="long"):
    text = "概要：小周期连续三根收盘突破颈线，建议第一次入场。\n正文"
    return {
        "_key": key, "_push": push, "kind": kind, "text": text, "side": side,
        "signals": [{"kind": kind, "text": text, "side": side}],
    }


def _report():
    return {"run_at": "now", "new_candidates": [], "recorded_only": [], "enqueued": [], "errors": []}


def _run(store, state, cand, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT_DIR", tmp_path)
    report = _report()
    wake = []
    meta = S._emit(store, state, report, wake, cand)
    return meta, report, wake


def test_record_only_then_required_is_promoted_once_both_sides(tmp_path, monkeypatch):
    for side in ("short", "long"):
        key = f"stage|stage_three_close_left|{side}"
        state = {"emitted": {key: {"at": "18:47", "kind": "stage_three_close_left", "push": False}}}
        store = _Store()
        meta, report, wake = _run(store, state, _cand(key=key, side=side), tmp_path, monkeypatch)
        assert meta is not None and meta["push"] is True
        assert meta.get("promoted_from_record_only") is True
        assert len(store.calls) == 1 and wake == [key]
        written = json.loads(Path(meta["path"]).read_text(encoding="utf-8"))
        assert written["push"] is True
        assert "【补发】" in written["text"]
        assert state["emitted"][key]["push"] is True
        assert state["emitted"][key]["notification_id"] == "notification-promoted"
        # second time: already enqueued -> no repeat
        meta2, _, _ = _run(store, state, _cand(key=key, side=side), tmp_path, monkeypatch)
        assert meta2 is None
        assert len(store.calls) == 1


def test_already_pushed_is_not_repeated(tmp_path, monkeypatch):
    key = "stage|stage_first_entry_hint|x"
    state = {"emitted": {key: {"at": "t", "kind": "stage_first_entry_hint", "push": True,
                               "notification_id": "notification-old"}}}
    store = _Store()
    meta, _, _ = _run(store, state, _cand(kind="stage_first_entry_hint", key=key), tmp_path, monkeypatch)
    assert meta is None and store.calls == []


def test_record_only_candidate_stays_blocked(tmp_path, monkeypatch):
    # expired events / stale volume warnings arrive with push=False: never promoted
    for kind in ("stage_three_close_left", "stage_high_vol_up_warn", "stage_retest_success_watch"):
        key = f"stage|{kind}|ro"
        state = {"emitted": {key: {"at": "t", "kind": kind, "push": False}}}
        store = _Store()
        meta, _, _ = _run(store, state, _cand(kind=kind, key=key, push=False), tmp_path, monkeypatch)
        assert meta is None and store.calls == []
        assert state["emitted"][key]["push"] is False


def test_volume_warning_never_promoted_even_if_push_true(tmp_path, monkeypatch):
    key = "stage|stage_high_vol_up_warn|v"
    state = {"emitted": {key: {"at": "t", "kind": "stage_high_vol_up_warn", "push": False}}}
    store = _Store()
    meta, _, _ = _run(store, state, _cand(kind="stage_high_vol_up_warn", key=key), tmp_path, monkeypatch)
    assert meta is None and store.calls == []


def test_new_key_unchanged(tmp_path, monkeypatch):
    state = {"emitted": {}}
    store = _Store()
    meta, _, wake = _run(store, state, _cand(key="stage|new|1"), tmp_path, monkeypatch)
    assert meta is not None and len(store.calls) == 1 and wake == ["stage|new|1"]


MORPHO_KEY = "stage|stage_three_close_left|92cc514e92c2fdde97fff903"
MORPHO_EID = "evt-93859bd2ac7b04427d69936e6758cccb022948181ca1621b3bfbf5b49cf7b721"


def _left_key(eid, label):
    return S.stage_key("stage_three_close_left", eid, label)


def test_reopen_scoped_to_own_ticket_legacy_hash():
    other = "evt-other-ticket"
    k_other = _left_key(other, "12-18 20:30")
    state = {"emitted": {k_other: {"at": "2026-12-18T20:50:10+08:00", "kind": "stage_three_close_left",
                                  "push": False}}}
    mine = {"left_recorded": True}
    S._reopen_record_only_left(state, mine, "evt-unrelated-ticket")
    assert mine["left_recorded"] is True  # another ticket's record-only event must not reopen this one
    theirs = {"left_recorded": True}
    S._reopen_record_only_left(state, theirs, other)
    assert theirs["left_recorded"] is False


def test_reopen_scoped_by_source_event_id():
    state = {"emitted": {"stage|stage_three_close_left|zzz": {
        "at": "t", "kind": "stage_three_close_left", "push": False, "source_event_id": "evt-A"}}}
    b = {"left_recorded": True}
    S._reopen_record_only_left(state, b, "evt-B")
    assert b["left_recorded"] is True
    a = {"left_recorded": True}
    S._reopen_record_only_left(state, a, "evt-A")
    assert a["left_recorded"] is False


def test_reopen_not_for_pushed_left():
    k = _left_key("evt-P", "12-18 20:30")
    state = {"emitted": {k: {"at": "2026-12-18T20:50:10+08:00", "kind": "stage_three_close_left",
                             "push": True, "notification_id": "n"}}}
    st = {"left_recorded": True}
    S._reopen_record_only_left(state, st, "evt-P")
    assert st["left_recorded"] is True


def test_manually_backfilled_morpho_key_not_promoted_or_reopened(tmp_path, monkeypatch):
    state = {"emitted": {MORPHO_KEY: {"at": "2026-12-18T18:47:50+08:00",
                                      "kind": "stage_three_close_left", "push": False}}}
    st = {"left_recorded": True}
    S._reopen_record_only_left(state, st, MORPHO_EID)
    assert st["left_recorded"] is True
    store = _Store()
    meta, _, _ = _run(store, state, _cand(key=MORPHO_KEY), tmp_path, monkeypatch)
    assert meta is None and store.calls == []
    assert state["emitted"][MORPHO_KEY]["push"] is False


def test_other_ticket_record_only_left_still_promoted_once(tmp_path, monkeypatch):
    eid = "evt-other-long"
    key = _left_key(eid, "12-18 22:10")
    state = {"emitted": {key: {"at": "2026-12-18T22:20:00+08:00", "kind": "stage_three_close_left",
                               "push": False}}}
    st = {"left_recorded": True}
    S._reopen_record_only_left(state, st, eid)
    assert st["left_recorded"] is False
    store = _Store()
    meta, _, _ = _run(store, state, _cand(key=key), tmp_path, monkeypatch)
    assert meta is not None and meta["push"] is True and len(store.calls) == 1
    meta2, _, _ = _run(store, state, _cand(key=key), tmp_path, monkeypatch)
    assert meta2 is None and len(store.calls) == 1
