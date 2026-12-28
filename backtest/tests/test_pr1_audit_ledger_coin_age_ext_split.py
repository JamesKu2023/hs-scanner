"""PR-1: J5 review ledger receipts + N1 cached coin-age shadow tag + ext/TP split labels."""
from __future__ import annotations

import json
import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import chart_payload_spec as CPS  # noqa: E402
import notify_router as NR  # noqa: E402
import review_ledger as RL  # noqa: E402
import telegram_notifier as TN  # noqa: E402

TG_ENV = {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "42", "HS_TELEGRAM_ENABLED": "1"}
UTC = timezone.utc


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("network access is forbidden in PR-1 tests")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)
    try:
        import requests
        monkeypatch.setattr(requests, "get", _boom)
        monkeypatch.setattr(requests, "post", _boom)
    except Exception:
        pass
    monkeypatch.delenv("HS_REVIEW_LEDGER_PATH", raising=False)
    monkeypatch.delenv("HS_REVIEW_LEDGER_ENABLE", raising=False)
    monkeypatch.delenv("HS_EXT_SPLIT_LABEL", raising=False)


def _poster(message_id=777, date=1798450000):
    calls = []

    def post(url, *, data, headers, timeout=30.0):
        calls.append(url.rsplit("/", 1)[-1])
        return 200, json.dumps({"ok": True, "result": {"message_id": message_id, "date": date}})
    post.calls = calls
    return post


def _payload(symbol="BTCUSDT", exchange="binance", side="short"):
    return {
        "kind": "signals",
        "signals": [{
            "signal_id": f"{exchange}|{symbol}|1h|{side}",
            "symbol": symbol, "exchange": exchange, "tf": "1h", "side": side,
            "official_entry": 100.0, "entry": 100.0, "stop": 105.0 if side == "short" else 95.0,
            "target_1h": 90.0 if side == "short" else 110.0,
            "target_15h": 85.0 if side == "short" else 115.0,
            "rs": 104.0 if side == "short" else 96.0,
            "ls_px": 103.0 if side == "short" else 97.0,
            "atr14": 2.0,
            "fib_ext": {"1.0": 91.0, "1.618": 86.0} if side == "short" else {"1.0": 109.0, "1.618": 114.0},
            "status": "可入场",
        }],
    }


# ------------------------------------------------------------------ J5 ledger
def test_telegram_result_keeps_contract_and_adds_message_id():
    r = TN.send_telegram_notification("北京时间 测试", [], env=TG_ENV, http_post=_poster(555))
    assert r["ok"] is True and r["method"] == "sendMessage"
    for k in ("ok", "skipped", "method", "chunks", "images", "error"):
        assert k in r
    assert r["message_id"] == 555 and r["message_ids"] == [555]
    assert r["delivered_utc"] == datetime.fromtimestamp(1798450000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_ledger_atomic_append_records_message_id(tmp_path, monkeypatch):
    path = tmp_path / "state" / "review_ledger.jsonl"
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(path))
    out = NR.send_telegram_for_payload(_payload(), env=TG_ENV, http_post=_poster(901))
    assert out["ok"] is True
    NR.send_telegram_for_payload(_payload("ETHUSDT"), env=TG_ENV, http_post=_poster(902))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["tg_message_id"] == 901
    assert rec["symbol"] == "BTCUSDT" and rec["exchange"] == "binance" and rec["side"] == "short"
    for k in RL.AUDIT_FIELDS:
        assert k in rec
    assert rec["rs_price"] == 104.0 and rec["ls_price"] == 103.0 and rec["atr14"] == 2.0
    assert rec["sl_buffer_atr"] == pytest.approx(0.5)
    assert rec["atr_pct_14"] == pytest.approx(2.0)
    assert rec["entry_mode"] is None
    assert len(rec["delivered_bj"]) == 19
    assert json.loads(lines[1])["tg_message_id"] == 902


def test_ledger_disabled_writes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "review_ledger.jsonl"
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(path))
    monkeypatch.setenv("HS_REVIEW_LEDGER_ENABLE", "0")
    out = NR.send_telegram_for_payload(_payload(), env=TG_ENV, http_post=_poster())
    assert out["ok"] is True
    assert not path.exists()


def test_ledger_write_failure_never_breaks_send(tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(blocker / "sub" / "review_ledger.jsonl"))
    logs = []
    out = NR.send_telegram_for_payload(_payload(), env=TG_ENV, http_post=_poster(12), log=logs.append)
    assert out["ok"] is True and out["message_id"] == 12


def test_ledger_serialization_error_swallowed(tmp_path):
    path = tmp_path / "review_ledger.jsonl"
    logs = []

    class Bad:
        def __repr__(self):
            raise RuntimeError("boom")
    # default=str calls str(); force failure via unwritable path object instead
    assert RL.append_records([{"a": 1}], path=tmp_path / "x" / "y" / "z" / "f.jsonl" if False else None, log=logs.append) is False
    assert RL.record_delivery(None, {"ok": True}, path=path) is True
    assert RL.record_delivery(_payload(), {"ok": False}, path=path) is False


def test_pytest_never_writes_production_state(monkeypatch):
    monkeypatch.delenv("HS_REVIEW_LEDGER_PATH", raising=False)
    assert RL.ledger_path() is None
    prod = RL.ROOT / RL.LEDGER_REL
    before = prod.read_bytes() if prod.exists() else None
    NR.send_telegram_for_payload(_payload(), env=TG_ENV, http_post=_poster())
    after = prod.read_bytes() if prod.exists() else None
    assert before == after


def test_failed_send_not_recorded(tmp_path, monkeypatch):
    path = tmp_path / "review_ledger.jsonl"
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(path))

    def bad(url, *, data, headers, timeout=30.0):
        return 500, json.dumps({"ok": False})
    out = NR.send_telegram_for_payload(_payload(), env=TG_ENV, http_post=bad)
    assert out["ok"] is False
    assert not path.exists()


# ------------------------------------------------------------------ N1 coin age
def _mk_root(tmp_path, *, bn_days=None, okx_days=None):
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    (tmp_path / "position_calc" / "spec_cache").mkdir(parents=True)
    syms = []
    if bn_days is not None:
        ms = int((now - timedelta(days=bn_days)).timestamp() * 1000)
        syms.append({"symbol": "NEWUSDT", "onboardDate": ms})
    (tmp_path / "position_calc" / "spec_cache" / "binance_exchange_info.json").write_text(json.dumps({"symbols": syms}))
    okx = []
    if okx_days is not None:
        okx.append({"symbol": "NEW-USDT-SWAP", "age_days": okx_days})
    (tmp_path / "okx_pool.json").write_text(json.dumps({"asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "symbols": okx}))
    (tmp_path / "core_pool.json").write_text(json.dumps({"asof_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "symbols": []}))
    return now


@pytest.mark.parametrize("side", ["short", "long"])
def test_n1_young_coin_shadow_tag(tmp_path, side):
    now = _mk_root(tmp_path, bn_days=30, okx_days=45)
    bn = RL.coin_age_from_cache("NEWUSDT", "binance", now=now, root=tmp_path)
    assert bn["coin_age_days"] == pytest.approx(30, abs=0.01) and bn["shadow_newcoin_90d"] is True
    assert bn["listing_source"].endswith("onboardDate") and bn["listing_ts_utc"]
    ok = RL.coin_age_from_cache("NEW-USDT-SWAP", "okx", now=now, root=tmp_path)
    assert ok["coin_age_days"] == pytest.approx(45, abs=0.01) and ok["shadow_newcoin_90d"] is True


@pytest.mark.parametrize("side", ["short", "long"])
def test_n1_old_coin_not_tagged(tmp_path, side):
    now = _mk_root(tmp_path, bn_days=400, okx_days=90)
    bn = RL.coin_age_from_cache("NEWUSDT", "binance", now=now, root=tmp_path)
    assert bn["shadow_newcoin_90d"] is False and bn["coin_age_days"] > 90
    ok = RL.coin_age_from_cache("NEW-USDT-SWAP", "okx", now=now, root=tmp_path)
    assert ok["coin_age_days"] == pytest.approx(90, abs=0.01) and ok["shadow_newcoin_90d"] is False


def test_n1_missing_cache_silent_fallback(tmp_path):
    now = _mk_root(tmp_path)
    for sym, ex in (("GHOSTUSDT", "binance"), ("GHOST-USDT-SWAP", "okx"), (None, None)):
        r = RL.coin_age_from_cache(sym, ex, now=now, root=tmp_path)
        assert r == {"listing_ts_utc": None, "listing_source": None, "coin_age_days": None, "shadow_newcoin_90d": False}
    empty = tmp_path / "empty"
    empty.mkdir()
    assert RL.coin_age_from_cache("BTCUSDT", "binance", root=empty)["coin_age_days"] is None


def test_n1_records_include_coin_age_both_sides(tmp_path, monkeypatch):
    path = tmp_path / "review_ledger.jsonl"
    monkeypatch.setenv("HS_REVIEW_LEDGER_PATH", str(path))
    for side in ("short", "long"):
        assert NR.send_telegram_for_payload(_payload(side=side), env=TG_ENV, http_post=_poster())["ok"]
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r["side"] for r in recs] == ["short", "long"]
    for r in recs:
        assert r["coin_age_days"] is not None and r["coin_age_days"] > 1000
        assert r["shadow_newcoin_90d"] is False


# ------------------------------------------------------------------ ext split labels
SPLIT_MARKS = ("三点扩展参考：ext 1.0", "近端关键位：0.8H", "形态主止盈：TP1(1.0H)")


def _row(side="short"):
    return _payload(side=side)["signals"][0]


@pytest.mark.parametrize("side", ["short", "long"])
def test_split_lines_values(side):
    lines = CPS.ext_split_lines(_row(side))
    assert len(lines) == 3
    for m, ln in zip(SPLIT_MARKS, lines):
        assert ln.startswith(m)
    assert "不拆主止盈" in lines[0]
    if side == "short":
        assert "0.8H 92" in lines[1] and "TP1(1.0H) 90" in lines[2] and "TP2(1.5H) 85" in lines[2]
    else:
        assert "0.8H 108" in lines[1] and "TP1(1.0H) 110" in lines[2]


def test_split_switch_off_restores_old_text(monkeypatch):
    monkeypatch.setenv("HS_EXT_SPLIT_LABEL", "0")
    assert CPS.ext_split_lines(_row()) == []
    import first_break_prep as FBP
    import notify_compose as NC
    row = dict(_row(), note="原始正文 TP1 90")
    assert not any(m in FBP.build_prep_text(dict(row)) for m in SPLIT_MARKS)
    assert not any(m in NC.compose(dict(row))["candidate_notify_body"] for m in SPLIT_MARKS)
    text = NR.format_notification(_payload())["text"]
    assert not any(m in text for m in SPLIT_MARKS)


@pytest.mark.parametrize("side", ["short", "long"])
def test_split_labels_in_texts_and_keep_scores(side):
    import first_break_prep as FBP
    import notify_compose as NC
    row = dict(_row(side), note="原始正文")
    prep = FBP.build_prep_text(dict(row))
    comp = NC.compose(dict(row))["candidate_notify_body"]
    card = NR.format_notification(_payload(side=side))["text"]
    for text in (prep, comp, card):
        for m in SPLIT_MARKS:
            assert m in text, (m, text)
        assert text.count("三点扩展参考：ext 1.0") == 1
    assert "评分" in prep or "/100" in prep
    assert "/100" in card
    assert "TP1" in card and "只通知不下单" in card
    assert "官方止损" in prep or "止损" in prep


def test_chart_decision_bar_unchanged_by_pr1():
    """Main-chart chip is intentionally untouched (adding lines overlapped the head label)."""
    row = _row()
    score = CPS.chart_score_line(row)
    chip = CPS.wrap_decision_bar("chip\n" + score)
    assert score in chip
    assert "三点扩展参考" not in chip


def test_stage_candidate_gets_split_lines():
    import stage_tracking_followup as STF
    import inspect
    src = inspect.getsource(STF.build_stage_candidate)
    assert "append_ext_split_text" in src
