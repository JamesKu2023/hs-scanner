"""P0/P1/P2 notify, state-machine and 15m first-break prep coverage.

Basis: 三栋 2026-12-22 10:00. Short and long mirrors share the same helpers.
Frozen gates (stop, RR_MIN, angle, sizing) are not touched here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cross_exchange_merge as CEM  # noqa: E402
import first_break_prep as FBP  # noqa: E402
import ltf_indicator_guard as LIG  # noqa: E402
import neck_proximity_action as NPA  # noqa: E402
import notify_idempotency as NI  # noqa: E402
import okx_market  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402


def test_okx_native_5m_is_supported():
    assert okx_market.BAR_MS["5m"] == 300_000
    assert okx_market.BAR_MS["3m"] == 180_000


def test_idempotency_ledger_check_mark_prune_and_merge(tmp_path, monkeypatch):
    path = tmp_path / "notify_idempotency.json"
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(path))
    key = NI.make_key("binance|BTCUSDT|15m|short|H|tb|rs", "stage_first_entry_hint", 1000)
    assert NI.seen(key, path) is False
    NI.mark_sent([key], path=path)
    assert NI.seen(key, path) is True
    # TTL drop
    data = NI.load(path)
    data["entries"][key]["at_ms"] = 1
    NI.save(data, path)
    pruned = NI.prune(NI.load(path), now_ms=1 + NI.TTL_MS + 5, ttl_ms=NI.TTL_MS)
    assert key not in pruned["entries"]
    # merge unions keys
    now_ms = int(__import__("time").time() * 1000)
    a = {"entries": {"k1": {"at_ms": now_ms}}}
    b = {"entries": {"k2": {"at_ms": now_ms}}}
    merged = NI.merge_ledgers(a, b)
    assert set(merged["entries"]) == {"k1", "k2"}


def test_idempotency_key_ignores_dynamic_status():
    row = {
        "exchange": "binance", "symbol": "VVVUSDT", "timeframe": "15m", "side": "short",
        "H_time": "2026-12-22 09:00", "tb": "2026-12-22 09:30", "rs_t": "2026-12-22 09:15",
        "status": "可入场", "kind": "stage_three_close_left", "bar_open_ms": 123,
    }
    other = dict(row, status="已破位·等回踩")
    assert NI.keys_from_payload({"kind": "stage_three_close_left", "signals": [row]}) == NI.keys_from_payload(
        {"kind": "stage_three_close_left", "signals": [other]}
    )


def test_bars_sorted_and_deduped_before_indicators():
    bars = [
        [300, 1, 1, 1, 1, 1],
        [100, 1, 1, 1, 1, 1],
        [200, 1, 1, 1, 1, 1],
        [200, 2, 2, 2, 2, 2],
    ]
    out = LIG.normalize_bars(bars)
    assert [b[0] for b in out] == [100, 200, 300]
    assert out[1][4] == 2


def test_ema_deviation_guard_drops_dirty_average():
    assert LIG.guard_ema(5.62, 3.87, name="EMA9") is None
    assert LIG.guard_ema(3.90, 3.87, name="EMA9") == pytest.approx(3.90)


def test_macd_text_and_hist_share_one_source():
    bear = LIG.describe_macd(0.4, -0.1, dif=-0.2, dea=-0.05, side="short")
    assert "翻绿/死叉" in bear["text"] and "由正转负" in bear["text"]
    assert "翻红" not in bear["text"] and "由负转正" not in bear["text"]
    bull = LIG.describe_macd(-0.4, 0.1, dif=0.2, dea=0.05, side="long")
    assert "翻红/金叉" in bull["text"] and "由负转正" in bull["text"]
    assert "翻绿" not in bull["text"] and "由正转负" not in bull["text"]
    # The contradictory pair must be impossible from this function.
    assert not ("翻红" in bear["text"] and "由正转负" in bear["text"])
    assert not ("翻绿" in bull["text"] and "由负转正" in bull["text"])


def test_ihs_chart_right_edge_uses_latest_confirmed_bar():
    src = (HERE / "render_ihs_long_chart.py").read_text(encoding="utf-8")
    assert "max(R, break_i) + 2" not in src
    assert "right = n - 1" in src


def test_neck_proximity_and_space_and_mirror_lines():
    # 0.2% from entry -> 贴颈
    assert NPA.classify_break_action(price=99.8, entry=100.0, stop=104.0, fib10=90.0) == "neck_ok"
    # 15% of stop distance: stop dist=4, 15%=0.6; price 99.5 is 0.5 away
    assert NPA.near_official_entry(99.5, 100.0, 104.0) is True
    # far and plenty of room
    assert NPA.classify_break_action(price=96.0, entry=100.0, stop=104.0, fib10=90.0) == "left"
    # remaining to fib < 20% of entry-to-fib span
    assert NPA.classify_break_action(price=91.0, entry=100.0, stop=104.0, fib10=90.0) == "space_exhausted"
    short_line = NPA.action_first_line(
        action="left", side="short", entry=100, stop=104, price=96, tf="15m", wind="顺风",
    )
    long_line = NPA.action_first_line(
        action="left", side="long", entry=100, stop=96, price=104, tf="15m", wind="逆风",
    )
    assert "已离开，不追市价" in short_line and "不追空" in short_line
    assert "已离开，不追市价" in long_line and "不追多" in long_line
    near_line = NPA.action_first_line(
        action="neck_ok", side="short", entry=100, stop=104, price=99.9, tf="15m", wind="顺风",
    )
    assert near_line.startswith("顺风｜贴颈可入")
    assert "仓位参考（双所账户总净值）逆风黄牌 4% / 常规顺风 8% / 顶级共振 12%–15%" in near_line


def test_left_retest_returns_once_when_ltf_confirms():
    step = 900_000
    base = 1_800_000_000_000
    x = dict(
        event_id="evt-retest", signal_id="binance|TESTUSDT|15m|short",
        exchange="binance", symbol="TESTUSDT", tf="15m", step=step,
        side="short", pattern="hs",
        t1=base - 20 * step, y1=100.0, t2=base - 10 * step, y2=100.0,
        tb=base, rs_t=base - 5 * step,
        stop=106.0, entry=100.0, tp1=94.0, rs=103.0,
        fib_ext={"1.0": 90.0, "1.272": 88.0, "1.618": 86.0},
        _disable_ltf_extreme_fetch=True,
        _retest_ltf_ok=True,
    )
    # Valid break already recorded as left. Last bar high retests into entry~0.618.
    bars = []
    for i, (o, h, l, c) in enumerate([
        (100.2, 100.4, 99.4, 99.6),
        (99.6, 99.8, 98.0, 98.2),
        (98.2, 98.4, 97.5, 97.8),
        (97.8, 98.0, 97.0, 97.2),
        (97.2, 100.4, 97.1, 100.2),
    ]):
        bars.append([base + i * step, o, h, l, c, 1000.0])
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": base + 4 * step,
        "left_recorded": True,
        "wave1_fib618": {"entry_618": 100.8, "entry_50": 100.2, "rs_extreme": 103.0, "wave1_extreme": 97.0},
    }
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    kinds = [c.get("kind") for c in cands]
    assert "stage_first_retest_entry" in kinds, kinds
    assert ts.get("first_retest_entry_hinted") is True
    # second evaluation must not push again
    cands2 = STF.evaluate_ticket(x, bars, 0, ts)
    assert "stage_first_retest_entry" not in [c.get("kind") for c in cands2]


def test_left_retest_long_mirror():
    step = 900_000
    base = 1_800_000_000_000
    # Mirror pivot 200: short prices reflected.
    P = 200.0
    x = dict(
        event_id="evt-retest-long", signal_id="ihs-long|binance|TESTUSDT|15m",
        exchange="binance", symbol="TESTUSDT", tf="15m", step=step,
        side="long", pattern="ihs",
        t1=base - 20 * step, y1=P - 100.0, t2=base - 10 * step, y2=P - 100.0,
        tb=base, rs_t=base - 5 * step,
        stop=P - 106.0, entry=P - 100.0, tp1=P - 94.0, rs=P - 103.0, rs_low=P - 103.0,
        head_low=P - 108.0,
        fib_ext={"1.0": P - 90.0, "1.272": P - 88.0, "1.618": P - 86.0},
        _disable_ltf_extreme_fetch=True,
        _retest_ltf_ok=True,
    )
    bars = []
    for i, (o, h, l, c) in enumerate([
        (100.2, 100.4, 99.4, 99.6),
        (99.6, 99.8, 98.0, 98.2),
        (98.2, 98.4, 97.5, 97.8),
        (97.8, 98.0, 97.0, 97.2),
        (97.2, 100.4, 97.1, 100.2),
    ]):
        bars.append([base + i * step, P - o, P - l, P - h, P - c, 1000.0])
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": base + 4 * step,
        "left_recorded": True,
    }
    cands = STF.evaluate_ticket(x, bars, 0, ts)
    kinds = [c.get("kind") for c in cands]
    assert "stage_first_retest_entry" in kinds, kinds
    text = next(c["text"] for c in cands if c["kind"] == "stage_first_retest_entry")
    assert "首次回踩入场时机" in text
    assert "做多" in text or "倒头肩" in text


def test_cross_exchange_merge_prefers_better_volume_then_binance():
    bn = {"exchange": "binance", "symbol": "VVVUSDT", "timeframe": "15m", "side": "short",
          "break_vol_ratio": 1.2, "current": 3.8, "entry": 3.9, "stop": 4.1}
    ok = {"exchange": "okx", "symbol": "VVV-USDT-SWAP", "timeframe": "15m", "side": "short",
          "break_vol_ratio": 2.4, "current": 3.81, "entry": 3.91, "stop": 4.11}
    merged = CEM.merge_same_coin([bn, ok])
    assert len(merged) == 1
    assert merged[0]["exchange"] == "okx"
    assert merged[0]["cross_exchange_lines"]
    assert "binance" in merged[0]["cross_exchange_lines"][0]
    tie = CEM.merge_same_coin([
        dict(bn, break_vol_ratio=1.5),
        dict(ok, break_vol_ratio=1.5),
    ])
    assert tie[0]["exchange"] == "binance"


def test_pre_entry_suppresses_ordinary_ltf_noise():
    ts = {"valid_break_confirmed": True, "left_recorded": True}
    cands = [
        {"kind": "stage_three_close_left", "_push": True},
        {"kind": "stage_ltf_neck_retest_start", "_push": True},
        {"kind": "stage_rs_intrabar_pierce_alert", "_push": True},
        {"kind": "stage_neck_reclaim_warn", "_push": True},
    ]
    out = STF._filter_pre_entry_noise(ts, cands)
    by = {c["kind"]: c for c in out}
    assert by["stage_three_close_left"]["_push"] is True
    assert by["stage_ltf_neck_retest_start"]["_push"] is False
    assert by["stage_rs_intrabar_pierce_alert"]["_push"] is True
    assert by["stage_neck_reclaim_warn"]["_push"] is True
    ts2 = {"first_entry_hinted": True}
    out2 = STF._filter_pre_entry_noise(ts2, [{"kind": "stage_ltf_neck_retest_start", "_push": True}])
    assert out2[0]["_push"] is True


def test_15m_prep_text_short_and_long_and_htf_not_in_scope():
    short = {
        "exchange": "binance", "symbol": "AAAUSDT", "timeframe": "15m", "side": "short",
        "neck": 100, "official_entry": 100, "stop": 104, "target_1h": 94, "rr": 1.5,
    }
    text = FBP.build_prep_text(short)
    assert "未满 3 根确认，仅备挂颈线/0.50/0.618 观察，不追市价" in text
    assert "不追空" in text
    assert "盈亏比 1.50" in text
    assert "只通知不下单" in text
    long = dict(short, side="long", pattern="ihs", symbol="BBBUSDT")
    ltxt = FBP.build_prep_text(long)
    assert "倒头肩做多" in ltxt and "不追多" in ltxt
    assert FBP.is_15m({"timeframe": "15m"})
    assert not FBP.is_15m({"timeframe": "1h"})
    assert not FBP.is_15m({"timeframe": "4h"})


def test_workflows_share_idempotency_ledger_and_scan_yml_stays_disabled():
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    fast = (ROOT / "backtest/gha_stage_watch.py").read_text(encoding="utf-8")
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert "state/notify_idempotency.json" in chain
    assert "notify_idempotency.py merge" in chain
    assert "state/notify_idempotency.json" in fast
    assert 'HS_PUSH_DISABLED: "1"' in scan
    import scan_health as SH
    assert SH.SCAN_SEC_15M_MAX == 180.0


def test_watch_loop_commits_when_only_idempotency_ledger_changes(tmp_path, monkeypatch):
    import gha_stage_watch as GSW

    stage = tmp_path / GSW.STATE_REL
    stage.parent.mkdir(parents=True)
    stage.write_text('{"tickets":{}}\n', encoding="utf-8")
    idem = tmp_path / GSW.IDEM_REL
    idem.write_text('{"version":1,"entries":{}}\n', encoding="utf-8")
    monkeypatch.setattr(GSW, "ROOT", tmp_path)
    monkeypatch.setattr(GSW, "git_pull_latest_state", lambda branch="main": None)
    commits = []
    monkeypatch.setattr(GSW, "git_commit_and_push_state", lambda branch="main": commits.append(branch) or True)

    def fake_watch(dry_run=False):
        idem.write_text('{"version":1,"entries":{"local-key":{"at_ms":9}}}\n', encoding="utf-8")
        return {"active": 1, "skipped_idle": False, "new_candidates": [], "wakes": [{"key": "k"}], "errors": []}

    monkeypatch.setattr(GSW, "run_watch", fake_watch)
    GSW.run_watch_loop(duration_sec=1, interval_sec=1, git_sync=True, branch="main", sleep_fn=lambda _s: None)
    assert commits == ["main"]
    assert GSW.state_files_changed("same", "same", "old", "new") is True
    assert GSW.state_files_changed("same", "same", "same", "same") is False


def test_rebase_remerge_restores_local_idempotency_keys_dropped_by_theirs(tmp_path, monkeypatch):
    import subprocess
    import gha_stage_watch as GSW

    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    (repo / "state").mkdir()
    local = {
        "version": 1,
        "entries": {
            "local-only": {"at_ms": 2_000_000_000_000, "key": "local-only"},
            "shared": {"at_ms": 2_000_000_000_000, "key": "shared"},
        },
    }
    remote_ledger = {
        "version": 1,
        "entries": {
            "remote-only": {"at_ms": 2_000_000_000_000, "key": "remote-only"},
            "shared": {"at_ms": 2_000_000_000_000, "key": "shared"},
        },
    }
    ledger = repo / "state" / "notify_idempotency.json"
    ledger.write_text(json.dumps(remote_ledger), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "state/notify_idempotency.json"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "remote ledger"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "branch", "-M", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Simulate rebase -X theirs: working tree now holds only the remote ledger.
    snapshot = json.dumps(local)
    monkeypatch.setattr(GSW, "ROOT", repo)
    GSW._remerge_idempotency_after_rebase("main", snapshot)
    merged = json.loads(ledger.read_text(encoding="utf-8"))
    assert set(merged["entries"]) == {"local-only", "remote-only", "shared"}
    head = subprocess.run(
        ["git", "-C", str(repo), "show", "HEAD:state/notify_idempotency.json"],
        check=True, capture_output=True, text=True,
    )
    assert "local-only" in head.stdout


def test_first_break_prep_returns_false_on_http_failure_and_true_when_sent(monkeypatch):
    import scan_runner as SR

    row = {
        "exchange": "binance", "symbol": "AAAUSDT", "timeframe": "15m", "side": "short",
        "neck": 100, "official_entry": 100, "stop": 104, "target_1h": 94, "rr": 1.5,
        "H_time": "2026-12-22 09:00", "tb": int(__import__("time").time() * 1000) - 10 * 60 * 1000, "rs_t": "2026-12-22 09:15",
    }
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: (500, "bearer", "fail"))
    assert SR._post_15m_first_break_prep([row]) is False

    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: (0, "exception:Timeout", "timeout"))
    assert SR._post_15m_first_break_prep([row]) is False

    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: (200, "bearer", "ok"))
    assert SR._post_15m_first_break_prep([row]) is True

    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: (0, "idempotent_skip", "already recorded"))
    assert SR._post_15m_first_break_prep([row]) is True


def _git_init_repo(repo, remote):
    import subprocess

    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True)


def _write_stage_watch_state(repo, *, stage, idem, ledger_lines):
    stage_dir = repo / "state" / "stage_tracking"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "stage_tracking_followup_state.json").write_text(json.dumps(stage), encoding="utf-8")
    (repo / "state" / "notify_idempotency.json").write_text(json.dumps(idem), encoding="utf-8")
    ledger = repo / "state" / "review_ledger.jsonl"
    ledger.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ledger_lines), encoding="utf-8")


def test_review_ledger_jsonl_union_preserves_order_and_dedups():
    import gha_stage_watch as GSW

    remote = '{"notification_id":"n-remote","signal_id":"s1"}\n{"notification_id":"n-shared","signal_id":"s2"}\n'
    local = '{"notification_id":"n-shared","signal_id":"s2"}\n{"notification_id":"n-local","signal_id":"s3"}\n'
    merged = GSW.merge_review_ledger_jsonl(remote, local)
    rows = [json.loads(ln) for ln in merged.splitlines() if ln.strip()]
    assert [r["notification_id"] for r in rows] == ["n-remote", "n-shared", "n-local"]
    assert GSW.state_files_changed("same", "same", "same", "same", "old", "new") is True
    assert GSW.state_files_changed("same", "same", "same", "same", "same", "same") is False


def test_commit_push_unions_review_ledger_across_concurrent_origin_append(tmp_path, monkeypatch):
    import subprocess
    import gha_stage_watch as GSW

    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    other = tmp_path / "other"
    _git_init_repo(repo, remote)
    base_stage = {"tickets": {}, "emitted": {}}
    base_idem = {"version": 1, "entries": {"shared": {"at_ms": 2_000_000_000_000, "key": "shared"}}}
    base_ledger = [{"notification_id": "n-base", "signal_id": "s-base"}]
    _write_stage_watch_state(repo, stage=base_stage, idem=base_idem, ledger_lines=base_ledger)
    subprocess.run(["git", "-C", str(repo), "add", "state"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "base state"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "branch", "-M", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    subprocess.run(["git", "clone", "-b", "main", str(remote), str(other)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(other), "config", "user.name", "scan"], check=True)
    subprocess.run(["git", "-C", str(other), "config", "user.email", "scan@example.com"], check=True)
    subprocess.run(["git", "-C", str(other), "config", "commit.gpgsign", "false"], check=True)
    other_ledger = other / "state" / "review_ledger.jsonl"
    other_ledger.write_text(
        other_ledger.read_text(encoding="utf-8")
        + json.dumps({"notification_id": "n-remote", "signal_id": "s-remote"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(other), "add", "state/review_ledger.jsonl"], check=True)
    subprocess.run(["git", "-C", str(other), "commit", "-m", "scan-chain ledger"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(other), "push", "origin", "HEAD:main"], check=True, capture_output=True)

    local_stage = {"tickets": {"t-local": {"closed": False}}, "emitted": {"k-local": {"at": 1}}}
    local_idem = {
        "version": 1,
        "entries": {
            "shared": {"at_ms": 2_000_000_000_000, "key": "shared"},
            "local-only": {"at_ms": 2_000_000_000_000, "key": "local-only"},
        },
    }
    _write_stage_watch_state(
        repo,
        stage=local_stage,
        idem=local_idem,
        ledger_lines=base_ledger + [{"notification_id": "n-local", "signal_id": "s-local"}],
    )
    monkeypatch.setattr(GSW, "ROOT", repo)
    monkeypatch.setattr(GSW.time, "sleep", lambda _s: None)
    assert GSW.git_commit_and_push_state("main") is True
    subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin", "main"], check=True, capture_output=True)

    pushed = subprocess.run(
        ["git", "-C", str(repo), "show", "origin/main:state/review_ledger.jsonl"],
        check=True, capture_output=True, text=True,
    )
    ids = [json.loads(ln)["notification_id"] for ln in pushed.stdout.splitlines() if ln.strip()]
    assert ids.count("n-base") == 1
    assert ids.count("n-local") == 1
    assert ids.count("n-remote") == 1
    assert set(ids) == {"n-base", "n-local", "n-remote"}
    pushed_idem = json.loads(
        subprocess.run(
            ["git", "-C", str(repo), "show", "origin/main:state/notify_idempotency.json"],
            check=True, capture_output=True, text=True,
        ).stdout
    )
    assert "local-only" in pushed_idem["entries"]
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--short", "--untracked-files=no"],
        check=True, capture_output=True, text=True,
    )
    assert status.stdout.strip() == ""


def test_commit_push_rejects_disallowed_staged_paths(tmp_path, monkeypatch):
    import subprocess
    import gha_stage_watch as GSW

    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    _git_init_repo(repo, remote)
    _write_stage_watch_state(
        repo,
        stage={"tickets": {}, "emitted": {}},
        idem={"version": 1, "entries": {}},
        ledger_lines=[{"notification_id": "n-base", "signal_id": "s-base"}],
    )
    subprocess.run(["git", "-C", str(repo), "add", "state"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "base state"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "branch", "-M", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    (repo / "state" / "review_ledger.jsonl").write_text(
        (repo / "state" / "review_ledger.jsonl").read_text(encoding="utf-8")
        + json.dumps({"notification_id": "n-local", "signal_id": "s-local"})
        + "\n",
        encoding="utf-8",
    )
    secret = repo / "state" / "webhook_secret.env"
    secret.write_text("HS_WEBHOOK_KEY=should-not-commit\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-f", "state/webhook_secret.env"], check=True)
    monkeypatch.setattr(GSW, "ROOT", repo)
    monkeypatch.setattr(GSW.time, "sleep", lambda _s: None)
    assert GSW.git_commit_and_push_state("main") is False
    head_files = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    assert "state/webhook_secret.env" not in head_files
    remote_head = subprocess.run(
        ["git", "-C", str(remote), "ls-tree", "-r", "--name-only", "main"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    assert "state/webhook_secret.env" not in remote_head


def test_fetch_okx_5m_does_not_raise_unsupported(monkeypatch):
    calls = []

    def fake_get(path, params, limiter, retries=2):
        calls.append(params.get("bar"))
        return []

    monkeypatch.setattr(okx_market, "_get", fake_get)
    monkeypatch.setattr(okx_market, "CTF", None, raising=False)
    df = okx_market.fetch_okx_klines("BTC-USDT-SWAP", "5m", 5)
    assert isinstance(df, pd.DataFrame)
    assert calls and calls[0] == "5m"
