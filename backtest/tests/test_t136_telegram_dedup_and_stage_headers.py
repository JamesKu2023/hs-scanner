"""T-136: Telegram dedup when Grok webhook is paused, plus stage headers.

Notify-only. Frozen trading gates are unchanged. Tests passing is not a
profitability proof.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import notify_idempotency as NI  # noqa: E402
import notify_router as NR  # noqa: E402
import telegram_notifier as TN  # noqa: E402

TOKEN = "123456:TESTTOKEN_do_not_leak"
CHAT = "998877665"
SCORE = "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50"
DISABLED_BODY = 'Automation c51f1c6c-21a4-44f7-818c-81dbc6c83564 is disabled'

STAGE_CASES = [
    ("first_break_prep", "🟡 🏷️ 【第1阶段｜预备观察】", "只盯盘"),
    ("signals", "🟡 🏷️ 【第1阶段｜预备观察】", "只盯盘"),
    ("ihs_long", "🟡 🏷️ 【第1阶段｜预备观察】", "只盯盘"),
    ("valid_break_confirm", "🔴 🏷️ 【第2阶段｜确认破颈", "未回踩不追"),
    ("stage_first_entry_hint", "🔴 🏷️ 【第2阶段｜确认破颈", "未回踩不追"),
    ("stage_three_close_left", "🔴 🏷️ 【第2阶段｜确认破颈", "未回踩不追"),
    ("stage_first_retest_entry", "🎯 🏷️ 【第3阶段｜回踩到位·入场窗口", "回踩"),
    ("stage_ltf_preentry_window", "🎯 🏷️ 【第3阶段｜回踩到位·入场窗口", "回踩窗口"),
    ("stage_second_entry_hint", "🎯 🏷️ 【第3阶段｜回踩到位·入场窗口", "加仓"),
    ("stage_fib_1.0", "🚀 🏷️ 【第4阶段｜到达Fib·落袋/移损", "不要追"),
    ("stage_high_vol_up_warn", "⚠️ 🏷️ 【回攻/防守预警】", "不凭单条预警机械撤单"),
    ("stage_ltf_rs_strong_vol_warn", "⚠️ 🏷️ 【回攻/防守预警】", "不凭单条预警机械撤单"),
    ("stage_neck_reclaim_warn", "⚠️ 🏷️ 【回攻/防守预警】", "不凭单条预警机械撤单"),
    ("stage_ltf_neck_retest_start", "⚠️ 🏷️ 【回攻/防守预警】", "不凭单条预警机械撤单"),
    ("stage_reclaim_early_exit", "🛡️ 🏷️ 【提前离场评估】", "继续跟踪"),
    ("missed_fib10_notice", "⛔ 🏷️ 【已错失/失效｜关票】", "不要追"),
    ("stage_ltf_preentry_cancel", "⛔ 🏷️ 【已错失/失效｜关票】", "作废"),
    ("stage_retest_fail_after_fib", "⛔ 🏷️ 【已错失/失效｜关票】", "停止跟踪"),
    ("stage_rs_stop_exit", "⛔ 🏷️ 【已错失/失效｜关票】", "离场"),
]


def _env(**extra):
    env = {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_CHAT_ID": CHAT,
        "HS_TELEGRAM_ENABLED": "1",
        "HS_GROK_WEBHOOK_MODE": "dual_actionable_only",
    }
    env.update(extra)
    return env


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, url, *, data, headers, timeout=30.0):
        method = url.rstrip("/").rsplit("/", 1)[-1]
        self.calls.append({"method": method, "url": url, "data": data})
        return 200, '{"ok":true}'


def _score_fields():
    return dict(
        score100_pattern=64, score100_volume=40, score100_rsi=20, score100_macd=30,
        score100_summary_line=SCORE,
    )


def _payload(kind: str, *, symbol: str = "PONSUSDT", side: str = "short") -> dict:
    long = side == "long"
    entry, stop, tp1, tp2 = (10.0, 9.5, 11.0, 11.5) if long else (10.0, 10.5, 9.0, 8.5)
    direction = "倒头肩做多" if long else "头肩顶做空"
    body = (
        f"币安 {symbol} 15m {direction}\n"
        f"官方入场 {entry} 官方止损 {stop} TP1 {tp1} TP2 {tp2}\n"
        f"盈亏比 2.00\n100分评分：{SCORE}"
    )
    sig = dict(
        kind=kind,
        exchange="binance",
        symbol=symbol,
        side=side,
        pattern="ihs" if long else "hs",
        timeframe="15m",
        status="可入场" if kind not in {"first_break_prep", "missed_fib10_notice"} else "预备",
        official_entry=entry,
        entry=entry,
        stop=stop,
        target_1h=tp1,
        target_15h=tp2,
        rr=2.0,
        H_time="2026-12-26 10:00",
        tb="2026-12-26 12:00",
        rs_t="2026-12-26 11:00",
        telegram_locked_leverage=12,
        telegram_size_display="150.2 PONS",
        notify_body=body,
        text=body if kind != "missed_fib10_notice" else f"{symbol} 未入场先触 fib 1.0 已错失不追单",
        **_score_fields(),
    )
    if kind == "stage_ltf_preentry_cancel":
        sig["ltf_preentry_cancel_reason"] = "window_timeout"
        sig["text"] = f"{symbol} 小周期前置回踩窗口撤销"
        sig["notify_body"] = sig["text"]
    return {
        "kind": kind,
        "exchange": "binance",
        "symbol": symbol,
        "side": side,
        "timeframe": "15m",
        "H_time": sig["H_time"],
        "tb": sig["tb"],
        "rs_t": sig["rs_t"],
        "text": sig["text"],
        "signals": [sig],
        "push": True,
        **_score_fields(),
    }


def _isolate_ledger(monkeypatch, tmp_path: Path) -> Path:
    ledger = tmp_path / "notify_idempotency.json"
    remote = tmp_path / "remote_idempotency.json"
    remote.write_text('{"version":1,"entries":{}}\n', encoding="utf-8")
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(ledger))
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_REMOTE_PATH", str(remote))
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY", "1")
    return ledger


def _wire_post(monkeypatch, rec: _Recorder, grok_status: int, grok_body: str, grok_calls: dict):
    import scan_runner as SR

    class Resp:
        def __init__(self):
            self.status_code = grok_status
            self.text = grok_body

    monkeypatch.setenv("HS_TELEGRAM_ENABLED", "1")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setenv("HS_GROK_WEBHOOK_MODE", "dual_actionable_only")
    monkeypatch.setattr(SR, "push_disabled", lambda: False)
    monkeypatch.setattr(SR, "webhook_key_or_none", lambda: "k")
    monkeypatch.setattr(SR, "WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(SR, "remembered_auth_style", lambda: "bearer")
    monkeypatch.setattr(SR, "remember_auth_style", lambda *_: None)
    monkeypatch.setattr(SR, "decorate_payload", lambda p: p)
    monkeypatch.setattr(SR, "_WEBHOOK_SLEEP", lambda *_: None, raising=False)

    def fake_post(*_a, **_k):
        grok_calls["n"] += 1
        return Resp()

    monkeypatch.setattr(SR.requests, "post", fake_post)
    monkeypatch.setattr(TN, "_default_http_post", rec)
    return SR


def test_every_notification_kind_has_stage_header_cue_and_required_fields():
    for kind, header, cue_bit in STAGE_CASES:
        side = "long" if kind == "ihs_long" else "short"
        text = NR.format_notification(_payload(kind, side=side))["text"]
        first = text.splitlines()[0]
        assert first.startswith(header), (kind, first, text)
        assert "👉 决策提示：" in text, (kind, text)
        assert cue_bit in text, (kind, cue_bit, text)
        assert "北京时间 " in text
        if kind == "stage_ltf_preentry_cancel":
            assert "回踩窗口撤销" in text
            continue
        if kind == "missed_fib10_notice":
            assert "已错失不追单" in text
            continue
        assert "形态" in text and "/100" in text, (kind, text)
        assert "量能" in text and "/100" in text, (kind, text)
        assert "RSI" in text and "/50" in text, (kind, text)
        assert "MACD" in text and "/50" in text, (kind, text)
        assert "/40" not in text.replace("40/100", "").replace("40/60", "")
        if kind in {
            "first_break_prep", "valid_break_confirm", "stage_first_entry_hint",
            "stage_three_close_left", "stage_first_retest_entry",
            "stage_ltf_preentry_window", "stage_second_entry_hint",
            "signals", "ihs_long",
        }:
            assert "开仓杠杆 12×" in text, (kind, text)
            assert "允许亏损 30U 开仓数量" in text, (kind, text)
            assert "允许亏损 50U 开仓数量" in text, (kind, text)
            assert "允许亏损 100U 开仓数量" in text, (kind, text)


def test_chart_attachments_still_collected(tmp_path):
    png = tmp_path / "pons.png"
    png.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    p = _payload("stage_first_retest_entry")
    p["chart"] = str(png)
    p["signals"][0]["chart"] = str(png)
    formatted = NR.format_notification(p)
    assert formatted["images"], formatted
    assert formatted["text"].splitlines()[0].startswith("🎯 ")


def test_prebreak_telegram_sent_once_when_grok_webhook_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_SIGNAL_ROOM_CURATED_GATE", "0")
    _isolate_ledger(monkeypatch, tmp_path)
    rec = _Recorder()
    grok = {"n": 0}
    SR = _wire_post(monkeypatch, rec, 400, DISABLED_BODY, grok)
    payload = _payload("first_break_prep", symbol="AEROUSDT")
    status1, style1, excerpt1 = SR._post_webhook_http(json.loads(json.dumps(payload)))
    status2, style2, _ = SR._post_webhook_http(json.loads(json.dumps(payload)))
    assert status1 == 200 and style1 == "telegram", (status1, style1, excerpt1)
    assert "telegram already sent" in excerpt1
    assert status2 == 0 and style2 == "idempotent_skip"
    assert len(rec.calls) == 1, rec.calls
    assert grok["n"] == 1
    assert NI.payload_telegram_already_sent(payload) is True
    assert NI.payload_already_sent(payload) is True


def test_stage_breakout_telegram_sent_once_when_grok_webhook_disabled(monkeypatch, tmp_path):
    _isolate_ledger(monkeypatch, tmp_path)
    rec = _Recorder()
    grok = {"n": 0}
    SR = _wire_post(monkeypatch, rec, 400, DISABLED_BODY, grok)
    payload = _payload("stage_first_retest_entry", symbol="ALGOUSDT")
    payload["notification_id"] = "notification-stage-algo-1"
    status1, style1, _ = SR._post_webhook_http(json.loads(json.dumps(payload)))
    # Simulate a later stage-watch retry of the same event after the first 400.
    status2, style2, _ = SR._post_webhook_http(json.loads(json.dumps(payload)))
    assert status1 == 200 and style1 == "telegram"
    assert style2 == "idempotent_skip"
    assert len(rec.calls) == 1
    assert grok["n"] == 1


def test_temporary_grok_unavailable_retries_grok_without_resending_telegram(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_SIGNAL_ROOM_CURATED_GATE", "0")
    _isolate_ledger(monkeypatch, tmp_path)
    rec = _Recorder()
    grok = {"n": 0}
    SR = _wire_post(monkeypatch, rec, 503, "unavailable", grok)
    payload = _payload("first_break_prep", symbol="PONSUSDT")
    status1, style1, _ = SR._post_webhook_http(json.loads(json.dumps(payload)))
    assert status1 == 503
    assert len(rec.calls) == 1
    first_grok = grok["n"]
    assert first_grok >= 1
    assert NI.payload_telegram_already_sent(payload) is True
    assert NI.payload_already_sent(payload) is False
    status2, _, _ = SR._post_webhook_http(json.loads(json.dumps(payload)))
    assert status2 == 503
    assert len(rec.calls) == 1, "Telegram must not be resent while Grok is temporarily unavailable"
    assert grok["n"] > first_grok


def test_wake_candidate_treats_disabled_grok_as_complete_after_telegram(monkeypatch, tmp_path):
    import stage_tracking_followup as STF

    _isolate_ledger(monkeypatch, tmp_path)
    rec = _Recorder()
    grok = {"n": 0}
    SR = _wire_post(monkeypatch, rec, 400, DISABLED_BODY, grok)
    payload = _payload("valid_break_confirm", symbol="PONSUSDT")
    cand_path = tmp_path / "cand.json"
    cand_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    entry = {"path": str(cand_path), "push": True, "notification_id": "nid-pons-break"}
    res = STF.wake_candidate("stage|valid_break_confirm|pons", entry, SR._post_webhook_http)
    assert res.get("status") == "accepted_not_delivered"
    assert entry.get("wake_attempted") is True
    assert len(rec.calls) == 1
    # A second wake is consumed; even a forced re-post cannot resend Telegram.
    entry2 = {"path": str(cand_path), "push": True, "notification_id": "nid-pons-break"}
    res2 = STF.wake_candidate("stage|valid_break_confirm|pons", entry2, SR._post_webhook_http)
    assert res2.get("status") == "idempotent_skip"
    assert len(rec.calls) == 1


def test_prebreak_caller_marks_sent_on_disabled_grok(monkeypatch, tmp_path):
    _isolate_ledger(monkeypatch, tmp_path)
    rec = _Recorder()
    grok = {"n": 0}
    SR = _wire_post(monkeypatch, rec, 400, DISABLED_BODY, grok)
    payload = _payload("first_break_prep", symbol="AEROUSDT")
    status, style, _ = SR._post_webhook_http(payload)
    sent = (200 <= int(status or 0) < 300) or style in ("idempotent_skip", "ledger")
    assert sent is True
    assert len(rec.calls) == 1


def test_frozen_redlines_untouched():
    import same_hr_ls as SHLS
    assert float(SHLS.RR_MIN) == 1.0
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
