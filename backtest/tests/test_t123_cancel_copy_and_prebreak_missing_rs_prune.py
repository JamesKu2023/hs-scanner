"""T-123: pure-cancel copy and automatic prune of prebreak rows missing rs_ms.

Notify-only cleanup. Frozen trading gates are unchanged. Tests passing is not
a profitability proof.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import break_sizing_notify as BSN  # noqa: E402
import notify_router as NR  # noqa: E402
import prebreak_watch_pool as PWP  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")

FORBIDDEN_CANCEL_MARKERS = (
    "入场 ",
    "0.50",
    "0.618",
    "最高安全整数杠杆",
    "轻仓 30U",
    "开仓数量",
    "—/100",
    "—/50",
    "形态 —/100",
    "RSI —/50",
)


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _cancel_payload(*, side: str, reason: str, exchange: str = "binance") -> dict:
    long = side == "long"
    symbol = "ETH-USDT-SWAP" if exchange == "okx" else ("ETHUSDT" if long else "BTCUSDT")
    entry, stop, tp1 = (100.0, 95.0, 110.0) if long else (100.0, 105.0, 90.0)
    body = (
        f"{exchange} {symbol} 15m {'倒头肩做多' if long else '头肩顶做空'} · "
        f"小周期前置回踩窗口撤销（{reason}）。"
        f"入场 {entry}｜0.50 {entry + 1}｜0.618 {entry + 2}\n"
        f"最高安全整数杠杆 8×\n开仓数量 轻仓 30U\n"
        f"形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
    )
    sig = dict(
        kind="stage_ltf_preentry_cancel",
        exchange=exchange,
        symbol=symbol,
        timeframe="15m",
        tf="15m",
        side=side,
        pattern="ihs" if long else "hs",
        official_entry=entry,
        entry=entry,
        neck=entry,
        stop=stop,
        target_1h=tp1,
        tp1=tp1,
        wave1_fib50_entry=entry + ( -1 if long else 1),
        wave1_fib618_entry=entry + (-2 if long else 2),
        telegram_locked_leverage=8,
        telegram_size_display="轻仓 30U",
        ltf_preentry_cancel_reason=reason,
        text=body,
        notify_body=body,
    )
    return {
        "kind": "stage_ltf_preentry_cancel",
        "exchange": exchange,
        "symbol": symbol,
        "side": side,
        "text": body,
        "signals": [sig],
        "push": True,
    }


def _assert_pure_cancel(text: str, *, side: str, symbol: str, reason_cn: str) -> None:
    assert text.startswith("⛔ 🏷️ 【已错失/失效｜关票】")
    assert "👉 决策提示：" in text
    assert "北京时间 " in text
    assert symbol in text
    assert "15m" in text
    if side == "long":
        assert "倒头肩做多" in text
        assert "头肩顶做空" not in text
    else:
        assert "头肩顶做空" in text
        assert "倒头肩做多" not in text
    assert "回踩窗口撤销，拆单作废" in text
    assert reason_cn in text
    for marker in FORBIDDEN_CANCEL_MARKERS:
        assert marker not in text, (marker, text)


def test_kind_needs_entry_sizing_excludes_cancel_kinds():
    assert BSN.kind_needs_entry_sizing("stage_ltf_preentry_cancel") is False
    assert BSN.kind_needs_entry_sizing("stage_foo_cancel") is False
    assert BSN.kind_needs_entry_sizing("custom_window_cancel") is False
    assert BSN.kind_needs_entry_sizing("stage_ltf_preentry_window") is True
    assert BSN.kind_needs_entry_sizing("stage_first_entry_hint") is True
    assert BSN.kind_needs_entry_sizing("valid_break_confirm") is True
    assert BSN.kind_needs_entry_sizing("stage_first_retest_entry") is True


def test_offline_cancel_replay_short_and_long_are_pure_cancel():
    short = NR.format_notification(
        _cancel_payload(side="short", reason="ltf_body_reclaim")
    )["text"]
    _assert_pure_cancel(
        short,
        side="short",
        symbol="BTCUSDT",
        reason_cn="小周期放量实体收回颈线内侧",
    )
    long = NR.format_notification(
        _cancel_payload(side="long", reason="window_timeout", exchange="okx")
    )["text"]
    _assert_pure_cancel(
        long,
        side="long",
        symbol="ETH-USDT-SWAP",
        reason_cn="回踩窗口超时",
    )
    # Real entry cards still carry sizing; cancel exclusion must stay isolated.
    entry = {
        "kind": "stage_ltf_preentry_window",
        "signals": [{
            "kind": "stage_ltf_preentry_window",
            "exchange": "binance",
            "symbol": "BTCUSDT",
            "timeframe": "15m",
            "side": "short",
            "official_entry": 100.0,
            "entry": 100.0,
            "stop": 105.0,
            "target_1h": 90.0,
            "target_15h": 85.0,
            "rr": 2.0,
            "wave1_fib50_entry": 101.0,
            "wave1_fib618_entry": 102.0,
            "telegram_locked_leverage": 8,
            "telegram_size_display": "12.5 BTC",
            "score100_pattern": 64,
            "score100_volume": 40,
            "score100_rsi": 20,
            "score100_macd": 30,
        }],
    }
    entry_text = NR.format_notification(entry)["text"]
    assert "入场 " in entry_text
    assert "开仓数量" in entry_text


def _legacy_missing_rs(*, exchange: str, symbol: str, h_time: str) -> dict:
    return {
        "exchange": exchange,
        "symbol": symbol,
        "tf": "1h",
        "timeframe": "1h",
        "side": "long",
        "pattern": "ihs",
        "status": "观望",
        "H_time": h_time,
        "neck": 1.50,
        "break_level": 1.50,
        "official_entry": 1.50,
        "entry": 1.50,
        "stop": 1.20,
        "target_1h": 1.90,
        "current": 1.48,
        "rr": 1.33,
        "early_bird_sent": False,
        "first_break_prep_sent": False,
        "cancelled": False,
        "updated_ms": _ms(2026, 12, 23, 21, 45),
    }


def _valid_item() -> dict:
    rs_ms = _ms(2026, 12, 23, 13, 0)
    return {
        "exchange": "binance",
        "symbol": "NEARUSDT",
        "tf": "1h",
        "timeframe": "1h",
        "side": "long",
        "pattern": "ihs",
        "status": "观望",
        "H_time": "2026-12-23 01:00",
        "R_time": "2026-12-23 13:00",
        "h_ms": _ms(2026, 12, 23, 1, 0),
        "H_ms": _ms(2026, 12, 23, 1, 0),
        "rs_ms": rs_ms,
        "R_ms": rs_ms,
        "neck": 2.54,
        "break_level": 2.54,
        "official_entry": 2.54,
        "entry": 2.54,
        "stop": 2.11,
        "target_1h": 3.05,
        "tp1": 3.05,
        "current": 2.15,
        "rr": 1.20,
        "early_bird_sent": False,
        "first_break_prep_sent": False,
        "cancelled": False,
    }


LEGACY_SEVEN = (
    ("binance", "AVAXUSDT", "2026-12-23 02:00"),
    ("binance", "FILUSDT", "2026-12-23 00:00"),
    ("binance", "APTUSDT", "2026-12-23 02:00"),
    ("okx", "FIL-USDT-SWAP", "2026-12-23 00:00"),
    ("okx", "APT-USDT-SWAP", "2026-12-23 02:00"),
    ("okx", "ZAMA-USDT-SWAP", "2026-12-23 00:00"),
    ("binance", "1000BONKUSDT", "2026-12-23 02:00"),
)


def _legacy_pool() -> dict:
    pool = {}
    for exchange, symbol, h_time in LEGACY_SEVEN:
        item = _legacy_missing_rs(exchange=exchange, symbol=symbol, h_time=h_time)
        key = PWP.legacy_pool_key(item)
        item["pool_key"] = key
        pool[key] = item
    valid = _valid_item()
    vkey = PWP.pool_key(valid)
    valid["pool_key"] = vkey
    pool[vkey] = valid
    return pool


def _isolate_pool(tmp_path, monkeypatch, pool):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setattr(STF, "STATE_PATH", state_path)
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}, PWP.POOL_KEY: pool}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    return state


def test_load_pool_prunes_legacy_missing_rs_ms_and_keeps_valid():
    pool = _legacy_pool()
    state = {PWP.POOL_KEY: pool}
    loaded = PWP.load_pool(state)
    assert len([k for k in pool if "AVAXUSDT" in k]) == 1
    assert all(PWP.resolve_rs_ms(item) is not None for item in loaded.values())
    assert any(item.get("symbol") == "NEARUSDT" for item in loaded.values())
    assert not any(item.get("symbol") == "AVAXUSDT" for item in loaded.values())
    assert len(loaded) == 1


def test_evaluate_pool_persists_prune_of_seven_legacy_longs(tmp_path, monkeypatch):
    pool = _legacy_pool()
    valid_key = next(k for k, item in pool.items() if item.get("symbol") == "NEARUSDT")
    state = _isolate_pool(tmp_path, monkeypatch, pool)
    logs = []
    posts = []
    PWP.evaluate_pool(
        state=state,
        now_ms=_ms(2026, 12, 23, 22, 1),
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={valid_key: {"ltf_bars": [], "htf_bars": []}},
        log=logs.append,
    )
    saved = state[PWP.POOL_KEY]
    assert posts == []
    assert any(item.get("symbol") == "NEARUSDT" and item.get("rs_ms") for item in saved.values())
    for _ex, symbol, _h in LEGACY_SEVEN:
        assert not any(item.get("symbol") == symbol for item in saved.values()), symbol
    assert not any("prebreak skip missing rs_ms" in str(x) for x in logs)


def test_missing_rs_ms_fail_closed_if_evaluated_before_prune(tmp_path, monkeypatch):
    item = _legacy_missing_rs(exchange="binance", symbol="AVAXUSDT", h_time="2026-12-23 02:00")
    key = PWP.legacy_pool_key(item)
    item["pool_key"] = key
    state = _isolate_pool(tmp_path, monkeypatch, {key: item})
    monkeypatch.setattr(PWP, "prune_missing_rs_ms", lambda pool, log=None: 0)
    rs_ms = _ms(2026, 12, 23, 2, 0)
    htf = [_bar(rs_ms + 3_600_000, 1.52, 1.60, 1.51, 1.58, 5000.0)]
    ltf = [
        _bar(rs_ms + 900_000, 1.51, 1.58, 1.50, 1.56, 2200.0),
        _bar(rs_ms + 1_800_000, 1.56, 1.62, 1.55, 1.60, 2200.0),
    ]
    posts = []
    logs = []
    PWP.evaluate_pool(
        state=state,
        now_ms=rs_ms + 2 * 3_600_000,
        post_fn=lambda p: posts.append(p) or (200, "bearer", "ok"),
        injected={key: {"ltf_bars": ltf, "htf_bars": htf}},
        log=logs.append,
    )
    assert posts == []
    assert any("prebreak skip missing rs_ms" in str(x) for x in logs)
    kept = state[PWP.POOL_KEY][key]
    assert not kept.get("early_bird_sent")
    assert not kept.get("first_break_prep_sent")
