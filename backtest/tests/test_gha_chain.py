"""Self-chain timing and dispatch. No network, no webhook, no trading-rule changes."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gha_self_chain as CH  # noqa: E402
import scan_runner as SR  # noqa: E402

SH = ZoneInfo("Asia/Shanghai")
WF = ROOT / ".github" / "workflows" / "scan_chain.yml"


def _sh(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=SH)


def test_latest_closed_15m_matches_scan_runner():
    for text in ("2026-12-15 13:00:00", "2026-12-15 13:00:30", "2026-12-15 13:15:00",
                 "2026-12-15 13:15:44", "2026-12-15 13:15:45", "2026-12-15 00:00:01"):
        now = _sh(text)
        assert CH.latest_closed_15m(now) == SR.latest_closed_bar("15m", now)


def test_chained_run_waits_past_the_candidate_12_minute_cap():
    """30s after a boundary the next close is ~15m away. A 12-minute cap wakes early."""
    now = _sh("2026-12-15 13:00:30")
    sec = CH.chain_sleep_seconds(now, chained=True, unscanned=False)
    assert sec == 14 * 60 + 45  # until 13:15:15
    assert sec > 12 * 60


def test_unscanned_bar_scans_after_publish_lag_only():
    just_closed = _sh("2026-12-15 13:15:10")
    assert CH.chain_sleep_seconds(just_closed, chained=True, unscanned=True) == 5
    published = _sh("2026-12-15 13:15:50")
    assert CH.chain_sleep_seconds(published, chained=True, unscanned=True) == 0
    assert CH.chain_sleep_seconds(published, chained=False, unscanned=True) == 0


def test_already_scanned_chained_run_waits_for_the_next_close():
    now = _sh("2026-12-15 13:15:50")
    sec = CH.chain_sleep_seconds(now, chained=True, unscanned=False)
    assert sec == 14 * 60 + 25  # 13:30:15


def test_manual_run_does_not_wait_out_a_whole_slot():
    now = _sh("2026-12-15 13:10:00")
    assert CH.chain_sleep_seconds(now, chained=False, unscanned=True) == 0
    assert CH.chain_sleep_seconds(now, chained=False, unscanned=False) == 0


def test_fifteen_unscanned_compares_open_time():
    now = _sh("2026-12-15 13:10:00")  # latest closed open is 12:45
    assert CH.fifteen_unscanned(now, "2026-12-15 12:45") is False
    assert CH.fifteen_unscanned(now, "2026-12-15 12:30") is True
    assert CH.fifteen_unscanned(now, None) is True


def test_push_gate_refuses_webhook_env_even_when_disabled():
    CH.assert_push_disabled({"HS_PUSH_DISABLED": "1", "HS_WEBHOOK_URL": "", "HS_WEBHOOK_KEY": ""})
    with pytest.raises(SystemExit):
        CH.assert_push_disabled({"HS_PUSH_DISABLED": "0"})
    with pytest.raises(SystemExit):
        CH.assert_push_disabled({"HS_PUSH_DISABLED": "1", "HS_WEBHOOK_URL": "https://example.invalid/hook", "HS_WEBHOOK_KEY": ""})


class _Fake:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, token, payload=None):
        self.calls.append((method, url, token, payload))
        code, body = self.responses.pop(0)
        return code, body


def _env(**extra):
    base = {
        "GITHUB_TOKEN": "test-token",
        "GITHUB_REPOSITORY": "JamesKu2023/hs-scanner",
        "GITHUB_REF_NAME": "main",
        "GITHUB_RUN_ID": "100",
        "WF_FILE": "scan_chain.yml",
        "STOP_AFTER": "0",
        "HS_CHAIN_STOP": "",
    }
    base.update(extra)
    return base


def test_dispatch_posts_chain_input_and_no_webhook():
    responses = [(200, json.dumps({"workflow_runs": []}))] * len(CH.ACTIVE_STATUSES) + [(204, "")]
    fake = _Fake(responses)
    assert CH.cmd_dispatch(fake, env=_env(), sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    method, url, token, payload = posts[0]
    assert method == "POST" and token == "test-token"
    assert url == "https://api.github.com/repos/JamesKu2023/hs-scanner/actions/workflows/scan_chain.yml/dispatches"
    assert payload == {"ref": "main", "inputs": {"force_15m": "0", "chain": "1", "stop_after": "0"}}
    assert "webhook" not in json.dumps(payload).lower()


def test_dispatch_skips_when_another_run_is_queued():
    queued = json.dumps({"workflow_runs": [{"id": 200, "status": "queued"}]})
    responses = [(200, queued)] + [(200, json.dumps({"workflow_runs": []}))] * (len(CH.ACTIVE_STATUSES) - 1)
    fake = _Fake(responses)
    assert CH.cmd_dispatch(fake, env=_env(), sleep=lambda _s: None) == 0
    assert [c for c in fake.calls if c[0] == "POST"] == []


def test_dispatch_ignores_this_run_when_listing_in_progress():
    bodies = []
    for status in CH.ACTIVE_STATUSES:
        if status == "in_progress":
            bodies.append((200, json.dumps({"workflow_runs": [{"id": 100}]})))
        else:
            bodies.append((200, json.dumps({"workflow_runs": []})))
    bodies.append((204, ""))
    fake = _Fake(bodies)
    assert CH.cmd_dispatch(fake, env=_env(), sleep=lambda _s: None) == 0
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_dispatch_404_does_not_retry_forever():
    responses = [(200, json.dumps({"workflow_runs": []}))] * len(CH.ACTIVE_STATUSES) + [(404, "not found")]
    fake = _Fake(responses)
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 1
    assert slept == []
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def _list_ok():
    return [(200, json.dumps({"workflow_runs": []}))] * len(CH.ACTIVE_STATUSES)


def test_dispatch_200_with_run_id_posts_once():
    body = json.dumps({"workflow_run_id": 49560657071, "html_url": "https://github.com/JamesKu2023/hs-scanner/actions/runs/49560657071"})
    fake = _Fake(_list_ok() + [(200, body)])
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 0
    assert slept == []
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_dispatch_200_without_run_id_fails_without_retry():
    for body in ("{}", "[]", "not-json", json.dumps({"workflow_run_id": None}), json.dumps({"html_url": "https://github.com/example"})):
        fake = _Fake(_list_ok() + [(200, body), (200, body), (200, body), (200, body)])
        slept = []
        assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 1
        assert slept == []
        assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_dispatch_retries_then_succeeds():
    responses = [(200, json.dumps({"workflow_runs": []}))] * len(CH.ACTIVE_STATUSES)
    responses += [(503, "unavailable"), (204, "")]
    fake = _Fake(responses)
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 0
    assert slept == [1]
    assert len([c for c in fake.calls if c[0] == "POST"]) == 2


def test_stop_after_does_not_call_the_api(tmp_path):
    """HS_CHAIN_STOP=1 remains the global kill switch and does not call the API.

    stop_after=1 is no longer a silent chain break: it lists runs and re-links a
    normal successor when none is queued. See test_t115.
    """
    fake = _Fake([])
    halted = _env(HS_CHAIN_STOP="1", GITHUB_OUTPUT=str(tmp_path / "b"))
    assert CH.cmd_dispatch(fake, env=halted, sleep=lambda _s: None) == 0
    assert fake.calls == []
    assert (tmp_path / "b").read_text(encoding="utf-8").strip() == "scan=1"
    halted_after = _env(STOP_AFTER="1", HS_CHAIN_STOP="1", GITHUB_OUTPUT=str(tmp_path / "c"))
    fake2 = _Fake([])
    assert CH.cmd_dispatch(fake2, env=halted_after, sleep=lambda _s: None) == 0
    assert fake2.calls == []
    assert (tmp_path / "c").read_text(encoding="utf-8").strip() == "scan=1"


def test_stop_after_relists_and_relinks_when_no_normal_successor(tmp_path):
    fake = _Fake(_list_ok() + [(204, "")])
    env = _env(STOP_AFTER="1", GITHUB_OUTPUT=str(tmp_path / "a"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][3]["inputs"] == {"force_15m": "0", "chain": "1", "stop_after": "0"}
    assert (tmp_path / "a").read_text(encoding="utf-8").strip() == "scan=1"


def test_pending_schedule_does_not_block_the_successor(tmp_path):
    body = json.dumps({"workflow_runs": [{"id": 300, "event": "schedule", "status": "pending"}]})
    fake = _Fake([(200, body)] * len(CH.ACTIVE_STATUSES) + [(204, "")])
    env = _env(GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_heal_leaves_a_queued_successor_and_does_not_scan(tmp_path):
    body = json.dumps({"workflow_runs": [
        {"id": 300, "event": "schedule"},
        {"id": 200, "event": "workflow_dispatch"},
    ]})
    empty = json.dumps({"workflow_runs": []})
    fake = _Fake([(200, body)] + [(200, empty)] * (len(CH.ACTIVE_STATUSES) - 1))
    env = _env(CHAIN_HEAL="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    assert [c for c in fake.calls if c[0] == "POST"] == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=0"


def test_heal_dispatches_and_scans_when_the_chain_is_down(tmp_path):
    fake = _Fake(_list_ok() + [(204, "")])
    env = _env(CHAIN_HEAL="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][3]["inputs"] == {"force_15m": "0", "chain": "1", "stop_after": "0"}
    assert "webhook" not in json.dumps(posts[0][3]).lower()
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_heal_stop_does_not_dispatch_or_scan(tmp_path):
    fake = _Fake([])
    env = _env(CHAIN_HEAL="1", HS_CHAIN_STOP="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(fake, env=env, sleep=lambda _s: None) == 0
    assert fake.calls == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=0"


def test_heal_does_not_scan_when_the_queue_cannot_be_listed(tmp_path):
    fake = _Fake([(500, "unavailable")] * CH.LIST_ATTEMPTS)
    env = _env(CHAIN_HEAL="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    slept = []
    assert CH.cmd_dispatch(fake, env=env, sleep=slept.append) == 1
    assert slept == [1, 2, 4]
    assert [c for c in fake.calls if c[0] == "POST"] == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=0"


def test_chain_run_still_scans_when_listing_runs_fails(tmp_path):
    fake = _Fake([(500, "unavailable")] * CH.LIST_ATTEMPTS)
    env = _env(GITHUB_OUTPUT=str(tmp_path / "out"))
    slept = []
    assert CH.cmd_dispatch(fake, env=env, sleep=slept.append) == 1
    assert slept == [1, 2, 4]
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


class _NetFake:
    """Like _Fake, but a response item may be an exception to raise."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, token, payload=None):
        self.calls.append((method, url, token, payload))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def test_list_runs_retries_urlerror_then_dispatches():
    import urllib.error

    empty = (200, json.dumps({"workflow_runs": []}))
    fake = _NetFake(
        [urllib.error.URLError("timed out"), TimeoutError("timed out")]
        + [empty] * len(CH.ACTIVE_STATUSES)
        + [(204, "")]
    )
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 0
    assert slept == [1, 2]
    gets = [c for c in fake.calls if c[0] == "GET"]
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(gets) == 2 + len(CH.ACTIVE_STATUSES)
    assert len(posts) == 1


def test_list_runs_retries_timeout_then_dispatches():
    empty = (200, json.dumps({"workflow_runs": []}))
    fake = _NetFake(
        [TimeoutError("timed out")]
        + [empty] * len(CH.ACTIVE_STATUSES)
        + [(204, "")]
    )
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 0
    assert slept == [1]
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_list_runs_retries_transient_http_then_dispatches():
    empty = (200, json.dumps({"workflow_runs": []}))
    fake = _Fake([(503, "unavailable"), (429, "rate limited")] + [empty] * len(CH.ACTIVE_STATUSES) + [(204, "")])
    slept = []
    assert CH.cmd_dispatch(fake, env=_env(), sleep=slept.append) == 0
    assert slept == [1, 2]
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_list_runs_exhausted_urlerror_writes_output_and_exits_1(tmp_path):
    import urllib.error

    fake = _NetFake([urllib.error.URLError("<urlopen error timed out>")] * CH.LIST_ATTEMPTS)
    env = _env(GITHUB_OUTPUT=str(tmp_path / "out"))
    slept = []
    assert CH.cmd_dispatch(fake, env=env, sleep=slept.append) == 1
    assert slept == [1, 2, 4]
    assert [c for c in fake.calls if c[0] == "POST"] == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_heal_list_runs_exhausted_timeout_does_not_scan(tmp_path):
    fake = _NetFake([TimeoutError("timed out")] * CH.LIST_ATTEMPTS)
    env = _env(CHAIN_HEAL="1", GITHUB_OUTPUT=str(tmp_path / "out"))
    slept = []
    assert CH.cmd_dispatch(fake, env=env, sleep=slept.append) == 1
    assert slept == [1, 2, 4]
    assert [c for c in fake.calls if c[0] == "POST"] == []
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=0"


def test_cmd_dispatch_catches_uncaught_list_timeout_without_traceback(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(CH, "other_active_run_ids", boom)
    env = _env(GITHUB_OUTPUT=str(tmp_path / "out"))
    assert CH.cmd_dispatch(_Fake([]), env=env, sleep=lambda _s: None) == 1
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == "scan=1"


def test_http_request_refuses_non_github_host():
    with pytest.raises(RuntimeError):
        CH.http_request("GET", "https://example.invalid/hook", "tok")


def test_workflow_file_live_primary_mode_and_survives_a_long_wait():
    text = WF.read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "0"' in text
    assert "secrets.HS_WEBHOOK_URL" in text
    assert "secrets.HS_WEBHOOK_KEY" in text
    assert "timeout-minutes: 50" in text
    assert "queue: max" in text
    # scan.yml must remain push-disabled so there is zero double-push
    scan_yml = (WF.parent / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
