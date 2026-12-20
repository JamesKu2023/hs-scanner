"""T-100: a reopened ticket must not be re-closed by a stale run's sticky-close merge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import merge_stage_state as M  # noqa: E402

TID = "evt-frax"
REOPEN_MS = 1797760800000  # 12-20 18:00 Asia/Shanghai


def _closed_stale():
    return {"closed": True, "closed_reason": "htf_reclaim_early_exit",
            "terminal_reason": "htf_reclaim_early_exit", "no_more_entry": True,
            "closed_at_ms": 1797754500000, "terminal_at": "2026-12-20T16:17:47+08:00"}


def test_stale_close_does_not_undo_reopen_either_direction():
    stale = {"tickets": {TID: _closed_stale()}}
    reopened = {"tickets": {TID: {"reopened_at_ms": REOPEN_MS, "hv_warn_bars": ["12-20 17:15"]}}}
    for local, remote in ((stale, reopened), (reopened, stale)):
        t = M.merge(local, remote)["tickets"][TID]
        for f in ("closed", "closed_reason", "closed_at_ms", "terminal_reason", "terminal_at", "no_more_entry"):
            assert f not in t, f
        assert t["reopened_at_ms"] == REOPEN_MS
        assert t["hv_warn_bars"] == ["12-20 17:15"]


def test_new_close_after_reopen_is_kept():
    later = dict(_closed_stale(), closed_reason="rs_break", terminal_reason="rs_break",
                 closed_at_ms=REOPEN_MS + 600_000, terminal_at="2026-12-20T18:10:00+08:00")
    reopened = {"tickets": {TID: {"reopened_at_ms": REOPEN_MS}}}
    for local, remote in (({"tickets": {TID: later}}, reopened), (reopened, {"tickets": {TID: later}})):
        t = M.merge(local, remote)["tickets"][TID]
        assert t["closed"] is True and t["terminal_reason"] == "rs_break"


def test_without_reopen_marker_close_stays_sticky():
    t = M.merge({"tickets": {TID: _closed_stale()}}, {"tickets": {TID: {}}})["tickets"][TID]
    assert t["closed"] is True and t["terminal_reason"] == "htf_reclaim_early_exit"
