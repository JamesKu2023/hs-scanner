"""T-88: reverse_relay stage-state read cache and persist early-return.

Engineering I/O only. No strategy / risk / stop / TP1 / gate change.
Passing tests is not profitability proof.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import reverse_relay as RR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402


def _state(tag: str = "a") -> dict:
    return {
        "emitted": {},
        "tickets": {f"eid-{tag}": {"closed": False, "tag": tag}},
        "delivered_tickets": {},
        "reverse_incubating": {},
    }


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


class _Counter:
    def __init__(self, fn):
        self.fn = fn
        self.n = 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.fn(*a, **k)


@pytest.fixture
def stage_env(tmp_path, monkeypatch):
    path = tmp_path / "stage_tracking_followup_state.json"
    _write(path, _state("a"))
    monkeypatch.setattr(STF, "STATE_PATH", path)
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(path))
    RR.reset_stage_tracking_cache()
    yield path
    RR.reset_stage_tracking_cache()


def test_persist_empty_or_irrelevant_rows_do_not_load_state(stage_env, monkeypatch):
    loads = _Counter(STF._load_stage_state)
    monkeypatch.setattr(STF, "_load_stage_state", loads)
    before = stage_env.read_bytes()
    assert RR.persist_reverse_incubating([]) == 0
    assert RR.persist_reverse_incubating(None) == 0
    assert RR.persist_reverse_incubating([
        {"symbol": "BTCUSDT", "reverse_incubating": False},
        {"symbol": "ETHUSDT", "reverse_relay_label": "other"},
        "not-a-dict",
        None,
    ]) == 0
    assert loads.n == 0
    assert stage_env.read_bytes() == before


def test_readonly_100_calls_read_disk_once(stage_env, monkeypatch):
    loads = _Counter(STF._load_stage_state)
    monkeypatch.setattr(STF, "_load_stage_state", loads)
    reads = {"n": 0}
    orig_read_text = Path.read_text

    def counting_read_text(self, *a, **k):
        if Path(self).name == "stage_tracking_followup_state.json":
            reads["n"] += 1
        return orig_read_text(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    first = RR.load_stage_tracking_readonly()
    for _ in range(99):
        again = RR.load_stage_tracking_readonly()
        assert again == first
    assert reads["n"] == 1
    assert loads.n == 1


def test_cache_invalidates_on_content_change_path_switch_and_reset(stage_env, monkeypatch, tmp_path):
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-a" in states

    # content / size change
    _write(stage_env, _state("b-longer"))
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-b-longer" in states and "eid-a" not in states

    # same size rewrite with mtime change
    st = stage_env.stat()
    data = json.loads(stage_env.read_text(encoding="utf-8"))
    data["tickets"] = {"eid-c-longer": {"closed": False, "tag": "c"}}
    _write(stage_env, data)
    os.utime(stage_env, ns=(st.st_mtime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-c-longer" in states

    # path switch
    other = tmp_path / "other" / "stage_tracking_followup_state.json"
    other.parent.mkdir()
    _write(other, _state("d"))
    monkeypatch.setattr(STF, "STATE_PATH", other)
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-d" in states and "eid-c-longer" not in states

    # explicit reset forces reload even if fingerprint unchanged
    loads = _Counter(STF._load_stage_state)
    monkeypatch.setattr(STF, "_load_stage_state", loads)
    RR.load_stage_tracking_readonly()
    RR.load_stage_tracking_readonly()
    assert loads.n == 0  # warm cache: no parse
    RR.reset_stage_tracking_cache()
    RR.load_stage_tracking_readonly()
    assert loads.n == 1  # reset forces a fresh parse
    RR.load_stage_tracking_readonly()
    assert loads.n == 1


def test_missing_file_never_returns_stale_cache(stage_env):
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-a" in states
    stage_env.unlink()
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-a" not in states


def test_persist_write_invalidates_cache(stage_env):
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-a" in states
    row = {
        "exchange": "binance", "symbol": "BTCUSDT", "tf": "15m", "side": "short",
        "reverse_incubating": True, "H_ms": 1, "neck": 1.0,
    }
    assert RR.persist_reverse_incubating([row]) == 1
    saved = json.loads(stage_env.read_text(encoding="utf-8"))
    assert len(saved.get("reverse_incubating") or {}) == 1
    # mutate file externally after persist to a different ticket marker, keeping cache logic honest
    saved["tickets"]["eid-after"] = {"closed": False}
    _write(stage_env, saved)
    _, states = RR.load_stage_tracking_readonly()
    assert "eid-after" in states


def test_caller_mutation_does_not_pollute_cache(stage_env):
    tickets, states = RR.load_stage_tracking_readonly()
    states["injected"] = {"x": 1}
    states.pop("eid-a", None)
    tickets.append({"event_id": "injected"})
    if tickets and isinstance(tickets[0], dict):
        tickets[0]["injected"] = True
    tickets2, states2 = RR.load_stage_tracking_readonly()
    assert "injected" not in states2
    assert "eid-a" in states2
    assert all(t.get("event_id") != "injected" for t in tickets2 if isinstance(t, dict))
    assert all(not t.get("injected") for t in tickets2 if isinstance(t, dict))
