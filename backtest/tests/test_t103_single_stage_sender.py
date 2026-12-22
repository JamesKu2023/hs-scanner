"""T-103: hs-stage-watch-fast is the unique stage_* webhook sender.

hs-scan-chain keeps full-market scan, new-ticket registration, and
first_break_prep. It does not generate or wake any stage_* webhook, including
stage_first_entry_hint / stage_three_close_left. Frozen trading gates are
unchanged. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gha_stage_watch as GSW  # noqa: E402
import merge_stage_state as MSS  # noqa: E402
import notify_idempotency as NI  # noqa: E402
import scan_health as SH  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

STEP = 900_000
BASE = 1_800_000_000_000
STAGE_FOLLOWUP_KINDS = (
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_rs_intrabar_pierce_alert",
    "stage_neck_reclaim_warn",
    "stage_high_vol_up_warn",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_state_hashes() -> dict[str, str]:
    out = {}
    state_root = ROOT / "state"
    for p in sorted(state_root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(ROOT))] = _sha256(p)
    pool = ROOT / "okx_pool.json"
    if pool.exists():
        out["okx_pool.json"] = _sha256(pool)
    return out


def _ticket(eid: str = "evt-t103-s", symbol: str = "BTCUSDT") -> dict:
    return {
        "event_id": eid,
        "signal_id": f"hs|binance|{symbol}|15m|t103",
        "exchange": "binance",
        "symbol": symbol,
        "tf": "15m",
        "step": STEP,
        "side": "short",
        "pattern": "hs",
        "t1": BASE - 20 * STEP,
        "y1": 100.0,
        "t2": BASE - 10 * STEP,
        "y2": 100.0,
        "tb": BASE,
        "rs_t": BASE - STEP,
        "L_ms": BASE - 20 * STEP,
        "entry": 99.5,
        "stop": 103.0,
        "tp1": 90.0,
        "tp2": 85.0,
        "rs": 102.0,
        "delivered_ms": int(time.time() * 1000),
        "row": {"rs_high": 102.0, "official_entry": 99.5, "stop": 103.0, "target_1h": 90.0},
    }


def _cand(kind: str, x: dict, key: str) -> dict:
    return {
        "_key": key,
        "_push": True,
        "kind": kind,
        "push": True,
        "symbol": x["symbol"],
        "exchange": x["exchange"],
        "tf": x["tf"],
        "text": f"{kind} {x['symbol']}",
        "signals": [{
            "kind": kind,
            "symbol": x["symbol"],
            "exchange": x["exchange"],
            "timeframe": x["tf"],
            "side": x["side"],
            "signal_id": f"{kind}|{x['symbol']}",
            "source_event_id": x["event_id"],
        }],
    }


def _isolate_stage(tmp_path, monkeypatch):
    local_here = tmp_path / "backtest"
    runtime = local_here / "notify_runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    (local_here / "scan_out").mkdir(parents=True, exist_ok=True)
    st_path = runtime / "stage_tracking_followup_state.json"
    monkeypatch.setattr(STF, "HERE", local_here)
    monkeypatch.setattr(STF, "STATE_PATH", st_path)
    monkeypatch.setattr(STF, "CUTOVER_PATH", runtime / "stage_tracking_cutover.json")
    monkeypatch.setattr(STF, "OUT_DIR", runtime / "stage_tracking_candidates")
    monkeypatch.setattr(STF, "PROD_DB", runtime / "delivery.sqlite")
    STF.CUTOVER_PATH.write_text(json.dumps({
        "cutover_start_shanghai": "2026-12-01T00:00:00+08:00",
        "cutover_start_ms": BASE - 40 * STEP,
    }), encoding="utf-8")
    return st_path


def _prep_row() -> dict:
    now_ms = int(time.time() * 1000)
    return {
        "signal_id": "v6|binance|BTCUSDT|15m|2026-12-22 13:45",
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "tf": "15m",
        "side": "short",
        "pattern": "hs",
        "status": "可入场",
        "stop": 103.0,
        "official_entry": 99.5,
        "entry": 99.5,
        "target_1h": 90.0,
        "target_15h": 85.25,
        "rs_high": 102.0,
        "neck": 100.0,
        "chart_spec": {
            "y1": 100.0,
            "y2": 100.0,
            "idx_ms": {
                "L": now_ms - 12 * STEP,
                "lt": now_ms - 10 * STEP,
                "rt": now_ms - 4 * STEP,
                "R": now_ms - 2 * STEP,
                "break_i": now_ms - STEP,
            },
        },
    }


def test_frozen_redlines_untouched():
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert SH.SCAN_SEC_15M_MAX == 180.0
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert 'HS_CHAIN_STAGE_WATCH: "0"' in chain
    assert 'HS_CHAIN_SKIP_STAGE_WEBHOOK: "1"' in chain
    assert "python backtest/gha_stage_watch.py" not in chain
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    assert "gha_stage_watch.py" in fast
    tests_yml = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "tests/test_t103_single_stage_sender.py" in tests_yml
    runner_src = (HERE / "gha_runner.py").read_text(encoding="utf-8")
    assert "HS_CHAIN_SKIP_STAGE_WEBHOOK" in runner_src
    assert "HS_CHAIN_STAGE_WATCH" in runner_src
    sr_src = (HERE / "scan_runner.py").read_text(encoding="utf-8")
    assert "unique stage_* sender" in sr_src
    assert "skipped_single_sender" in sr_src
    watch_src = (HERE / "gha_stage_watch.py").read_text(encoding="utf-8")
    assert "first_valid_break_only=False" in watch_src
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    assert "HS_STAGE_MERGE_PREFER_REMOTE_TICKETS" in chain


def test_skip_flags_default_off_and_explicit_on(monkeypatch):
    monkeypatch.delenv("HS_CHAIN_STAGE_WATCH", raising=False)
    monkeypatch.delenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", raising=False)
    assert STF.chain_skip_stage_webhook() is False
    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    assert STF.chain_skip_stage_webhook() is True
    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "1")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    assert STF.chain_skip_stage_webhook() is True


def test_scan_chain_flush_does_not_run_stage_followup(monkeypatch):
    called = []

    def _fake_followup(**kwargs):
        called.append(kwargs)
        return {"errors": [], "new_candidates": [], "wakes": []}

    monkeypatch.setenv("HS_STAGE_FLUSH", "1")
    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    monkeypatch.setattr(STF, "run_followup", _fake_followup)
    SR._flush_stage_confirms("t103-skip")
    assert called == []


def test_scan_chain_skip_generates_zero_stage_webhooks(tmp_path, monkeypatch):
    before = _repo_state_hashes()
    st_path = _isolate_stage(tmp_path, monkeypatch)
    x_new = _ticket("evt-t103-new", "NEWUSDT")
    x_live = _ticket("evt-t103-live", "LIVEUSDT")
    st_path.write_text(json.dumps({
        "emitted": {},
        "tickets": {
            "evt-t103-live": {"valid_break_confirmed": True, "first_entry_hinted": True},
        },
        "delivered_tickets": {"evt-t103-new": x_new, "evt-t103-live": x_live},
    }), encoding="utf-8")

    def _eval(x, bars, cut_ms, ticket_state):
        ticket_state["valid_break_confirmed"] = True
        ticket_state["first_entry_hinted"] = True
        return [
            _cand("stage_first_entry_hint", x, "k-first"),
            _cand("stage_three_close_left", x, "k-left"),
            _cand("stage_first_retest_entry", x, "k-retest"),
            _cand("stage_second_entry_hint", x, "k-second"),
        ]

    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([x_new, x_live], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda x, now_ms: [[BASE, 100, 101, 99, 99.4, 1000]])
    monkeypatch.setattr(STF, "evaluate_ticket", _eval)
    posted = []
    rep = STF.run_followup(
        enqueue=True,
        dry_report_only=False,
        wake=True,
        post_fn=lambda p: posted.append(p) or (200, "bearer", ""),
        log=lambda m: None,
    )
    assert rep.get("skipped_stage_send") is True
    assert rep.get("new_candidates") == []
    assert posted == []
    saved = json.loads(st_path.read_text(encoding="utf-8"))
    assert "evt-t103-new" in saved["delivered_tickets"]
    assert "evt-t103-live" in saved["delivered_tickets"]
    assert saved["tickets"]["evt-t103-live"].get("first_entry_hinted") is True
    assert _repo_state_hashes() == before


def test_pending_wakeup_sweep_does_not_send_stage_webhooks(tmp_path, monkeypatch):
    before = _repo_state_hashes()
    st_path = _isolate_stage(tmp_path, monkeypatch)
    cand_path = STF.OUT_DIR / "pending_second.json"
    STF.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pending = {
        "kind": "stage_second_entry_hint",
        "push": True,
        "signals": [{"kind": "stage_second_entry_hint", "symbol": "BTCUSDT"}],
    }
    cand_path.write_text(json.dumps(pending), encoding="utf-8")
    emitted = {
        "stage|stage_second_entry_hint|pending": {
            "at": "2026-12-22T13:41:00+08:00",
            "kind": "stage_second_entry_hint",
            "push": True,
            "notification_id": "notification-pending-second",
            "path": str(cand_path),
        }
    }
    st_path.write_text(json.dumps({
        "emitted": emitted,
        "tickets": {},
        "delivered_tickets": {},
    }), encoding="utf-8")
    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    posted = []
    rep = STF.run_followup(
        enqueue=True,
        dry_report_only=False,
        wake=True,
        post_fn=lambda p: posted.append(p) or (200, "bearer", ""),
        log=lambda m: None,
    )
    assert posted == []
    assert rep.get("wakes") == []
    saved = json.loads(st_path.read_text(encoding="utf-8"))
    rec = saved["emitted"]["stage|stage_second_entry_hint|pending"]
    assert rec.get("notification_id") == "notification-pending-second"
    assert not rec.get("wake_attempted")
    assert rec.get("kind") == "stage_second_entry_hint"
    assert _repo_state_hashes() == before


def test_stage_sender_is_mutually_exclusive(tmp_path, monkeypatch):
    st_path = _isolate_stage(tmp_path, monkeypatch)
    x = _ticket("evt-t103-mutex", "MUTEXUSDT")
    st_path.write_text(json.dumps({
        "emitted": {},
        "tickets": {},
        "delivered_tickets": {"evt-t103-mutex": x},
    }), encoding="utf-8")

    def _eval(ticket, bars, cut_ms, ticket_state):
        ticket_state["valid_break_confirmed"] = True
        ticket_state["first_entry_hinted"] = True
        return [
            _cand("stage_first_entry_hint", ticket, "k-mutex-first"),
            _cand("stage_three_close_left", ticket, "k-mutex-left"),
            _cand("stage_second_entry_hint", ticket, "k-mutex-second"),
        ]

    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([x], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda ticket, now_ms: [[BASE, 100, 101, 99, 99.4, 1000]])
    monkeypatch.setattr(STF, "evaluate_ticket", _eval)
    monkeypatch.setattr(STF, "t57b_apply", lambda ticket, bars, ts, cands: cands)

    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    chain_posts = []
    chain_rep = STF.run_followup(
        enqueue=False, dry_report_only=True, wake=False,
        post_fn=lambda p: chain_posts.append(p) or (200, "bearer", ""),
        log=lambda m: None,
    )
    chain_kinds = [m.get("kind") for m in (chain_rep.get("new_candidates") or [])]
    assert chain_kinds == []
    assert chain_posts == []

    watch_posts = []
    watch_rep = STF.run_followup(
        enqueue=False, dry_report_only=True, wake=False,
        first_valid_break_only=False,
        post_fn=lambda p: watch_posts.append(p) or (200, "bearer", ""),
        log=lambda m: None,
    )
    watch_kinds = [m.get("kind") for m in (watch_rep.get("new_candidates") or [])]
    for kind in ("stage_first_entry_hint", "stage_three_close_left", "stage_second_entry_hint"):
        assert kind in watch_kinds, watch_kinds
    assert set(chain_kinds).isdisjoint(set(watch_kinds))


def test_scan_chain_merge_keeps_remote_ticket_progress(monkeypatch):
    before = _repo_state_hashes()
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    monkeypatch.setenv("HS_STAGE_MERGE_PREFER_REMOTE_TICKETS", "1")
    stale_local = {
        "emitted": {},
        "tickets": {
            "evt-live": {
                "valid_break_confirmed": True,
                "first_entry_hinted": True,
                "second_entry_ep": 1,
                "t90_reclaim_warn_state": {"bar": "old"},
                "soft_reclaim_emitted": "old-sk",
            },
            "evt-new": {"registered_by_chain": True},
        },
        "delivered_tickets": {
            "evt-live": {"symbol": "LIVEUSDT"},
            "evt-new": {"symbol": "NEWUSDT"},
        },
    }
    remote = {
        "emitted": {"stage|stage_second_entry_hint|live": {"at": "2026-12-22T13:50:00+08:00", "push": True}},
        "tickets": {
            "evt-live": {
                "valid_break_confirmed": True,
                "first_entry_hinted": True,
                "second_entry_hinted": True,
                "second_entry_ep": 4,
                "t90_reclaim_warn_state": {"bar": "12-22 13:50", "layer": "ltf"},
                "soft_reclaim_emitted": "new-sk",
            },
        },
        "delivered_tickets": {"evt-live": {"symbol": "LIVEUSDT"}},
    }
    merged = MSS.merge(stale_local, remote)
    live = merged["tickets"]["evt-live"]
    assert live["second_entry_ep"] == 4
    assert live["t90_reclaim_warn_state"] == {"bar": "12-22 13:50", "layer": "ltf"}
    assert live["soft_reclaim_emitted"] == "new-sk"
    assert live["second_entry_hinted"] is True
    assert "evt-new" in merged["tickets"]
    assert merged["tickets"]["evt-new"]["registered_by_chain"] is True
    assert "evt-new" in merged["delivered_tickets"]
    assert "evt-live" in merged["delivered_tickets"]
    assert _repo_state_hashes() == before


def test_register_and_first_break_prep_still_work_under_skip(tmp_path, monkeypatch):
    before = _repo_state_hashes()
    st_path = _isolate_stage(tmp_path, monkeypatch)
    st_path.write_text(json.dumps({"emitted": {}, "tickets": {}, "delivered_tickets": {}}), encoding="utf-8")
    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    row = _prep_row()
    added = STF.register_delivered_tickets([row], source="main_scan_pending_valid_break", log=lambda m: None)
    assert added == 1
    saved = json.loads(st_path.read_text(encoding="utf-8"))
    assert saved["delivered_tickets"]

    posts = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", ""))
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    assert SR._post_15m_first_break_prep([row], log=lambda m: None) is True
    assert posts and posts[0].get("kind") == "first_break_prep"
    assert _repo_state_hashes() == before


def test_stage_watch_still_sends_all_stage_tracking_webhooks(tmp_path, monkeypatch):
    before = _repo_state_hashes()
    state_dir = tmp_path / "state"
    st_dir = state_dir / "stage_tracking"
    st_dir.mkdir(parents=True)
    local_here = tmp_path / "backtest"
    (local_here / "notify_runtime").mkdir(parents=True)
    (local_here / "scan_out").mkdir(parents=True)
    monkeypatch.setattr(GSW, "STATE", state_dir)
    monkeypatch.setattr(GSW, "HERE", local_here)
    st_path = _isolate_stage(tmp_path, monkeypatch)
    x = _ticket("evt-t103-watch")
    payload_state = {
        "emitted": {},
        "tickets": {"evt-t103-watch": {"valid_break_confirmed": True, "first_entry_hinted": True}},
        "delivered_tickets": {"evt-t103-watch": x},
    }
    (st_dir / "stage_tracking_followup_state.json").write_text(json.dumps(payload_state), encoding="utf-8")
    (st_dir / "stage_tracking_cutover.json").write_text(STF.CUTOVER_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    st_path.write_text(json.dumps(payload_state), encoding="utf-8")

    def _eval(ticket, bars, cut_ms, ticket_state):
        ticket_state["first_retest_entry_hinted"] = True
        return [
            _cand("stage_first_retest_entry", ticket, "k-w-retest"),
            _cand("stage_second_entry_hint", ticket, "k-w-second"),
            _cand("stage_rs_intrabar_pierce_alert", ticket, "k-w-pierce"),
            _cand("stage_high_vol_up_warn", ticket, "k-w-vol"),
        ]

    monkeypatch.setenv("HS_CHAIN_STAGE_WATCH", "0")
    monkeypatch.setenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", "1")
    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([x], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda ticket, now_ms: [[BASE, 100, 101, 99, 99.4, 1000]])
    monkeypatch.setattr(STF, "evaluate_ticket", _eval)
    monkeypatch.setattr(STF, "t57b_apply", lambda ticket, bars, ts, cands: cands)
    posted = []
    rep = GSW.run_watch(dry_run=True, push_disabled=True, post_fn=lambda p: posted.append(p) or (200, "bearer", ""))
    kinds = [c.get("kind") for c in (rep.get("new_candidates") or [])]
    for kind in (
        "stage_first_retest_entry",
        "stage_second_entry_hint",
        "stage_rs_intrabar_pierce_alert",
        "stage_high_vol_up_warn",
    ):
        assert kind in kinds, kinds
    assert STF.chain_skip_stage_webhook() is True
    assert rep.get("skipped_idle") is False
    assert _repo_state_hashes() == before


def test_full_followup_still_emits_later_stage_candidates(tmp_path, monkeypatch):
    st_path = _isolate_stage(tmp_path, monkeypatch)
    x = _ticket("evt-t103-full")
    st_path.write_text(json.dumps({
        "emitted": {},
        "tickets": {"evt-t103-full": {"valid_break_confirmed": True, "first_entry_hinted": True}},
        "delivered_tickets": {"evt-t103-full": x},
    }), encoding="utf-8")
    monkeypatch.setattr(STF, "load_tracked", lambda now_ms: ([x], []))
    monkeypatch.setattr(STF, "fetch_bars", lambda ticket, now_ms: [[BASE, 100, 101, 99, 99.4, 1000]])
    monkeypatch.setattr(
        STF, "evaluate_ticket",
        lambda ticket, bars, cut_ms, ticket_state: [_cand("stage_first_retest_entry", ticket, "k-full-retest")],
    )
    monkeypatch.setattr(STF, "t57b_apply", lambda ticket, bars, ts, cands: cands)
    monkeypatch.delenv("HS_CHAIN_STAGE_WATCH", raising=False)
    monkeypatch.delenv("HS_CHAIN_SKIP_STAGE_WEBHOOK", raising=False)
    rep = STF.run_followup(enqueue=False, dry_report_only=True, wake=False, log=lambda m: None)
    kinds = [m.get("kind") for m in (rep.get("new_candidates") or [])]
    assert "stage_first_retest_entry" in kinds, kinds


def test_merge_stage_state_and_idempotency_keep_both_workflows(tmp_path):
    before = _repo_state_hashes()
    local = {
        "emitted": {"stage|stage_first_entry_hint|new": {"at": "2026-12-22T13:41:00+08:00", "push": True}},
        "tickets": {"evt-new": {"valid_break_confirmed": True, "first_entry_hinted": True}},
        "delivered_tickets": {"evt-new": {"symbol": "NEWUSDT"}},
    }
    remote = {
        "emitted": {"stage|stage_first_retest_entry|live": {"at": "2026-12-22T13:40:50+08:00", "push": True, "wake_attempted": True}},
        "tickets": {"evt-live": {"first_retest_entry_hinted": True}},
        "delivered_tickets": {"evt-live": {"symbol": "LIVEUSDT"}},
    }
    merged = MSS.merge(local, remote)
    assert "evt-new" in merged["delivered_tickets"]
    assert "evt-live" in merged["delivered_tickets"]
    assert "stage|stage_first_entry_hint|new" in merged["emitted"]
    assert "stage|stage_first_retest_entry|live" in merged["emitted"]
    assert merged["tickets"]["evt-new"]["first_entry_hinted"] is True
    assert merged["tickets"]["evt-live"]["first_retest_entry_hinted"] is True

    now_ms = int(time.time() * 1000)
    ledger_a = tmp_path / "a.json"
    ledger_b = tmp_path / "b.json"
    NI.save({"version": 1, "entries": {"phys|stage_first_retest_entry": {"at_ms": now_ms}}}, ledger_a)
    NI.save({"version": 1, "entries": {"phys|stage_second_entry_hint": {"at_ms": now_ms}}}, ledger_b)
    NI.merge_files(ledger_a, ledger_b)
    keys = NI.load(ledger_a).get("entries") or {}
    assert "phys|stage_first_retest_entry" in keys
    assert "phys|stage_second_entry_hint" in keys
    assert _repo_state_hashes() == before
