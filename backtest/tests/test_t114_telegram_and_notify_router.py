"""T-114 / Package 5: Telegram direct push + dual-channel notify router.

Notify-only. Frozen trading gates are unchanged. Tests passing is not a
profitability proof.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import notify_router as NR  # noqa: E402
import telegram_notifier as TN  # noqa: E402

TOKEN = "123456:TESTTOKEN_do_not_leak"
CHAT = "998877665"
PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)
RR = "\n盈亏比参考：盈亏比 1.98（入场参考 0.7787 → 官方 TP1 0.64775，官方止损 0.844918）"


def _env(**extra):
    env = {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_CHAT_ID": CHAT,
        "HS_TELEGRAM_ENABLED": "1",
        "HS_GROK_WEBHOOK_MODE": "dual_actionable_only",
        # Legacy dual_actionable_only / binance_actionable_only routing contract;
        # T-91 curated Signal Room gate is verified in test_t91_three_tier_signal_room_route.py.
        "HS_SIGNAL_ROOM_CURATED_GATE": "0",
    }
    env.update(extra)
    return env


def _png(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_bytes(PNG_1X1)
    return p


class _Recorder:
    def __init__(self, *, fail=False, status=200, body='{"ok":true}'):
        self.calls = []
        self.fail = fail
        self.status = status
        self.body = body

    def __call__(self, url, *, data, headers, timeout=30.0):
        if self.fail:
            raise RuntimeError(f"boom {url} token={TOKEN} chat={CHAT}")
        method = url.rstrip("/").rsplit("/", 1)[-1]
        self.calls.append({"method": method, "url": url, "data": data, "headers": headers})
        return self.status, self.body


def _binance_payload(kind="signals", **extra):
    p = {
        "kind": kind,
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "text": f"币安 BTCUSDT 有效跌破颈线，提示第一次入场。{RR}",
        "signals": [{
            "kind": kind,
            "exchange": "binance",
            "symbol": "BTCUSDT",
            "status": "可入场",
            "notify_body": f"币安 BTCUSDT 有效跌破颈线，提示第一次入场。{RR}",
        }],
    }
    p.update(extra)
    return p


def _okx_payload(kind="signals", **extra):
    p = {
        "kind": kind,
        "exchange": "okx",
        "symbol": "BTC-USDT-SWAP",
        "text": f"欧易 BTC-USDT-SWAP 有效跌破颈线，提示第一次入场。{RR}",
        "signals": [{
            "kind": kind,
            "exchange": "okx",
            "symbol": "BTC-USDT-SWAP",
            "status": "可入场",
            "notify_body": f"欧易 BTC-USDT-SWAP 有效跌破颈线，提示第一次入场。{RR}",
        }],
    }
    p.update(extra)
    return p


# ---------------------------------------------------------------------------
# Telegram transport
# ---------------------------------------------------------------------------
def test_telegram_zero_image_send_message():
    rec = _Recorder()
    logs = []
    r = TN.send_telegram_notification("北京时间 测试\n中文通知", [], env=_env(), http_post=rec, log=logs.append)
    assert r["ok"] is True and r["method"] == "sendMessage"
    assert [c["method"] for c in rec.calls] == ["sendMessage"]
    assert TOKEN not in json.dumps(logs) and CHAT not in json.dumps(logs)


def test_telegram_one_image_send_photo(tmp_path):
    rec = _Recorder()
    r = TN.send_telegram_notification("中文附图通知", [_png(tmp_path, "a.png")], env=_env(), http_post=rec)
    assert r["ok"] is True and r["method"] == "sendPhoto"
    assert rec.calls[0]["method"] == "sendPhoto"


def test_telegram_two_images_send_media_group(tmp_path):
    rec = _Recorder()
    r = TN.send_telegram_notification(
        "主图+小周期反攻图",
        [_png(tmp_path, "a.png"), _png(tmp_path, "b.png")],
        env=_env(),
        http_post=rec,
    )
    assert r["ok"] is True and r["method"] == "sendMediaGroup"
    assert rec.calls[0]["method"] == "sendMediaGroup"


def test_telegram_caption_overflow_splits_to_send_message(tmp_path):
    rec = _Recorder()
    body = "概要：" + ("汉" * 1100)
    r = TN.send_telegram_notification(body, [_png(tmp_path, "a.png")], env=_env(), http_post=rec)
    assert r["ok"] is True
    methods = [c["method"] for c in rec.calls]
    assert methods[0] == "sendPhoto"
    assert "sendMessage" in methods
    photo_data = rec.calls[0]["data"]
    assert "全文见下条".encode("utf-8") in photo_data
    assert body.encode("utf-8") not in photo_data or len(body) <= 1024


def test_telegram_long_text_chunks_send_message():
    rec = _Recorder()
    body = "段\n" + ("通知正文" * 1200)
    assert len(body) > 4096
    r = TN.send_telegram_notification(body, [], env=_env(), http_post=rec)
    assert r["ok"] is True and r["chunks"] >= 2
    assert all(c["method"] == "sendMessage" for c in rec.calls)


def test_telegram_network_error_is_best_effort_non_crash():
    rec = _Recorder(fail=True)
    logs = []
    r = TN.send_telegram_notification("中文", [], env=_env(), http_post=rec, log=logs.append)
    assert r["ok"] is False
    blob = "\n".join(logs) + json.dumps(r, ensure_ascii=False)
    assert TOKEN not in blob and CHAT not in blob
    assert "bot[redacted]" in blob or "send_failed" in blob


def test_telegram_redacts_token_and_chat_id_in_logs():
    rec = _Recorder(status=400, body=f'{{"ok":false,"desc":"bad {TOKEN} {CHAT}"}}')
    logs = []
    r = TN.send_telegram_notification("中文", [], env=_env(), http_post=rec, log=logs.append)
    assert r["ok"] is False
    blob = "\n".join(logs) + str(r)
    assert TOKEN not in blob
    assert CHAT not in blob
    assert TN.redact_secrets(f"https://api.telegram.org/bot{TOKEN}/sendMessage chat={CHAT}", env=_env()).count(TOKEN) == 0


# ---------------------------------------------------------------------------
# Dual-channel routing matrix (default dual_actionable_only)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind,text", [
    ("valid_break_confirm", "有效跌破颈线，提示第一次入场"),
    ("stage_ltf_preentry_window", "小周期前置回踩窗口，按微让价限价拆单"),
    ("stage_first_retest_entry", "首次回踩入场时机"),
    ("stage_second_entry_hint", "回攻颈线失败，提示加仓"),
    ("stage_rs_intrabar_pierce_alert", "盘中影线/现价已打穿右肩防线"),
    ("stage_rs_reclaim_exit", "回攻右肩成功，建议止损离场"),
    ("stage_old_runner_force_exit", "旧票 20% 底仓强制离场提醒"),
    ("stage_fib_1.0", "已到斐波那契 1.0"),
    ("stage_tp1", "官方 TP1 触发"),
    ("stage_stop", "官方止损触发"),
])
def test_binance_actionable_nodes_send_both_channels(kind, text):
    p = _binance_payload(kind)
    p["text"] = text + RR
    p["signals"][0]["kind"] = kind
    p["signals"][0]["notify_body"] = text + RR
    d = NR.decide_channels(p, env=_env())
    assert d["blocked"] is False
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "binance_actionable"


def test_dual_exchange_merged_binance_okx_keeps_grok():
    p = _binance_payload("signals")
    p["signals"].append({
        "kind": "signals",
        "exchange": "okx",
        "symbol": "BTC-USDT-SWAP",
        "status": "可入场",
        "notify_body": "对照欧易" + RR,
    })
    p["cross_exchange_peers"] = [{"exchange": "okx", "symbol": "BTC-USDT-SWAP"}]
    d = NR.decide_channels(p, env=_env())
    assert d["send_telegram"] is True and d["send_grok"] is True


@pytest.mark.parametrize("kind", [
    "signals",
    "stage_first_entry_hint",
    "stage_rs_intrabar_pierce_alert",
    "stage_fib_1.0",
    "stage_stop",
])
def test_okx_only_actionable_sends_both_channels_under_default(kind):
    d = NR.decide_channels(_okx_payload(kind), env=_env())
    assert d["send_telegram"] is True
    assert d["send_grok"] is True
    assert d["reason"] == "okx_actionable"


@pytest.mark.parametrize("kind", [
    "signals",
    "stage_first_entry_hint",
    "stage_rs_intrabar_pierce_alert",
    "stage_fib_1.0",
    "stage_stop",
])
def test_okx_only_even_actionable_is_telegram_only_when_binance_mode(kind):
    d = NR.decide_channels(_okx_payload(kind), env=_env(HS_GROK_WEBHOOK_MODE="binance_actionable_only"))
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "okx_only"


def test_binance_reverse_incubating_observation_is_telegram_only():
    p = _binance_payload("stage_reverse_incubating")
    p["text"] = "反向孕育观察：旧票已触 fib 1.0，反向头肩尚未破颈，不是入场信号。"
    p["signals"][0]["status"] = "反向孕育观察"
    p["signals"][0]["notify_body"] = p["text"]
    d = NR.decide_channels(p, env=_env())
    assert d["send_telegram"] is True
    assert d["send_grok"] is False
    assert d["reason"] == "observation"


def test_blocked_dedup_expired_send_neither():
    blocked = _binance_payload()
    blocked["blocked"] = True
    d1 = NR.decide_channels(blocked, env=_env())
    assert d1["blocked"] is True and d1["send_telegram"] is False and d1["send_grok"] is False

    dedup = _binance_payload()
    d2 = NR.decide_channels(dedup, env=_env(), deduplicated=True)
    assert d2["reason"] == "deduplicated" and d2["send_telegram"] is False and d2["send_grok"] is False

    expired = _binance_payload()
    expired["valid_until_shanghai"] = "2020-01-01T00:00:00"
    d3 = NR.decide_channels(expired, env=_env())
    assert d3["reason"] == "expired" and d3["send_telegram"] is False and d3["send_grok"] is False

    culled = _binance_payload()
    culled["signals"][0]["status"] = "形态淘汰·纵横不对称"
    d4 = NR.decide_channels(culled, env=_env())
    assert d4["blocked"] is True and d4["send_telegram"] is False and d4["send_grok"] is False


def test_switch_reversibility_all_off_and_telegram_disabled():
    okx = _okx_payload("signals")
    d_all = NR.decide_channels(okx, env=_env(HS_GROK_WEBHOOK_MODE="all"))
    assert d_all["send_telegram"] is True and d_all["send_grok"] is True
    d_off = NR.decide_channels(_binance_payload(), env=_env(HS_GROK_WEBHOOK_MODE="off"))
    assert d_off["send_telegram"] is True and d_off["send_grok"] is False
    d_tg0 = NR.decide_channels(_binance_payload(), env=_env(HS_TELEGRAM_ENABLED="0"))
    assert d_tg0["send_telegram"] is False and d_tg0["send_grok"] is True


def test_route_log_is_single_line_without_secrets():
    logs = []
    d = NR.decide_channels(_binance_payload(), env=_env())
    NR.log_route(d, tg="sent", grok="sent", log=logs.append)
    assert len(logs) == 1
    assert logs[0].startswith("[notify-route]")
    assert "tg=sent" in logs[0] and "grok=sent" in logs[0]
    assert TOKEN not in logs[0] and CHAT not in logs[0]


def test_post_webhook_http_okx_suppresses_grok_and_sends_telegram(monkeypatch, tmp_path):
    import scan_runner as SR

    rec = _Recorder()
    grok_calls = []
    monkeypatch.setenv("HS_TELEGRAM_ENABLED", "1")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setenv("HS_GROK_WEBHOOK_MODE", "binance_actionable_only")
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "k")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    monkeypatch.setattr(SR.requests, "post", lambda *a, **k: grok_calls.append(1) or (_ for _ in ()).throw(AssertionError("grok must be suppressed")))
    monkeypatch.setattr(TN, "_default_http_post", rec)
    p = _okx_payload("signals")
    p["signals"][0]["chart"] = str(_png(tmp_path, "okx.png"))
    status, style, _ = SR._post_webhook_http(p)
    assert grok_calls == []
    assert status == 200 and style == "telegram"
    assert rec.calls and rec.calls[0]["method"] in {"sendPhoto", "sendMessage"}


def test_post_webhook_http_binance_actionable_sends_grok(monkeypatch):
    import scan_runner as SR

    rec = _Recorder()
    grok = {"n": 0}

    class Resp:
        status_code = 200
        text = "ok"

    monkeypatch.setenv("HS_TELEGRAM_ENABLED", "1")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "k")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "remembered_auth_style", lambda: "bearer")
    monkeypatch.setattr(SR, "remember_auth_style", lambda *_: None)
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    monkeypatch.setattr(SR.requests, "post", lambda *a, **k: grok.__setitem__("n", grok["n"] + 1) or Resp())
    monkeypatch.setattr(TN, "_default_http_post", rec)
    status, style, _ = SR._post_webhook_http(_binance_payload("stage_fib_1.0"))
    assert status == 200
    assert grok["n"] == 1
    assert rec.calls


def test_workflow_wiring_telegram_secrets_without_touching_scan_yml():
    chain = (ROOT / ".github" / "workflows" / "scan_chain.yml").read_text(encoding="utf-8")
    fast = (ROOT / ".github" / "workflows" / "stage-watch-fast.yml").read_text(encoding="utf-8")
    scan = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    for text in (chain, fast):
        assert "TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}" in text
        assert "TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}" in text
        assert "HS_TELEGRAM_ENABLED:" in text
        assert "HS_GROK_WEBHOOK_MODE:" in text
    assert 'HS_PUSH_DISABLED: "1"' in scan
    assert "TELEGRAM_BOT_TOKEN" not in scan
    assert "TELEGRAM_CHAT_ID" not in scan
    assert "schedule:" not in scan
    assert "tests/test_t114_telegram_and_notify_router.py" in tests
    preflight = (ROOT / "scripts" / "preflight_dry_run.py").read_text(encoding="utf-8")
    verify = (ROOT / "scripts" / "verify_telegram_push.py").read_text(encoding="utf-8")
    assert "verify_telegram_push" not in preflight
    assert "--dry-run" in verify and "--live-test" in verify
    assert "state/" in verify


def test_router_is_wired_into_webhook_exit():
    src = (HERE / "scan_runner.py").read_text(encoding="utf-8")
    i = src.index("def _post_webhook_http")
    j = src.index("requests.post(", i)
    chunk = src[i:j]
    assert "apply_runtime_guard" in chunk
    assert "decide_channels" in chunk
    assert "send_telegram_for_payload" in chunk
