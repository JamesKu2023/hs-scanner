"""T-118: Telegram compact cards, no duplicate field concat, entry sizing.

Notify-only. Frozen trading gates are unchanged. Tests passing is not a
profitability proof.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import break_sizing_notify as BSN  # noqa: E402
import notify_router as NR  # noqa: E402

LEGACY_40 = re.compile(r"(?<!\d)/40(?!\d)")
SCORE_RE = re.compile(
    r"形态\s*\d+(?:\.\d+)?/100\s*·\s*量能\s*\d+(?:\.\d+)?/100\s*·\s*"
    r"RSI\s*\d+(?:\.\d+)?/50\s*·\s*MACD\s*\d+(?:\.\d+)?/50"
)
SIZING = (
    "四档综合加仓核算（15m 稳健档(10/20/35/50)）\n"
    "最高安全整数杠杆（锁定）：12×（防爆仓新公式：1.25× 安全缓冲）\n"
    "第一档 轻仓（累计上限10U）：单开 150.2 TRUMP，预估强平价 11.2（1.40 倍）"
)
SCORE = "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50"


def _score_fields(side: str) -> dict:
    if side == "long":
        return dict(
            score100_pattern=58, score100_volume=44, score100_rsi=22, score100_macd=18,
            score100_summary_line="形态 58/100 · 量能 44/100 · RSI 22/50 · MACD 18/50",
        )
    return dict(
        score100_pattern=64, score100_volume=40, score100_rsi=20, score100_macd=30,
        score100_summary_line=SCORE,
    )


def _entry_payload(*, side: str, kind: str, exchange: str = "binance") -> dict:
    long = side == "long"
    symbol = "TRUMP-USDT-SWAP" if exchange == "okx" else "TRUMPUSDT"
    entry, stop, tp1, tp2 = (10.0, 9.5, 11.0, 11.5) if long else (10.0, 10.5, 9.0, 8.5)
    direction = "倒头肩做多" if long else "头肩顶做空"
    body = (
        f"概要：{kind}\n"
        f"{exchange} {symbol} 15m {direction}\n"
        f"官方入场 {entry} 官方止损 {stop} TP1 {tp1} TP2 {tp2}\n"
        f"盈亏比 2.00\n100分评分：{_score_fields(side)['score100_summary_line']}\n"
        f"{SIZING}"
    )
    sig = dict(
        kind=kind,
        exchange=exchange,
        symbol=symbol,
        side=side,
        pattern="ihs" if long else "hs",
        timeframe="15m",
        status="提示第一次入场" if "second" not in kind else "提示第二次入场",
        official_entry=entry,
        entry=entry,
        stop=stop,
        target_1h=tp1,
        target_15h=tp2,
        rr=2.0,
        wave1_fib50_entry=10.2 if not long else 9.8,
        wave1_fib618_entry=10.3 if not long else 9.7,
        notify_body=body + "\n未回踩不追。只通知不下单。",
        notify_line=f"【{direction}】{symbol} 15m",
        text=body,
        note=body,
        **_score_fields(side),
    )
    return {
        "kind": kind,
        "exchange": exchange,
        "symbol": symbol,
        "side": side,
        "text": body,
        "notify_body": body + "\n未回踩不追。只通知不下单。",
        "notify_line": sig["notify_line"],
        "note": body,
        "notify_lines": [sig["notify_line"] + "\n" + body],
        "big_money_line": "大资金风向：顺风",
        "market_regime_state": "变盘过渡",
        "signals": [sig],
        **_score_fields(side),
    }


def test_duplicate_fields_are_not_concatenated():
    p = _entry_payload(side="short", kind="signals")
    text = NR.format_notification(p)["text"]
    assert text.count("TRUMPUSDT") == 1
    assert text.count("最高安全整数杠杆") == 1
    assert text.count("允许亏损 ") == 3
    assert "概要：" not in text
    assert text.count("四档综合加仓核算") == 0
    parts = NR._canonical_display_texts(p)
    assert len(parts) == 1


def test_telegram_card_is_compact_enough_for_caption():
    p = _entry_payload(side="short", kind="stage_first_entry_hint")
    text = NR.format_notification(p)["text"]
    assert text.startswith("🔴 🏷️ 【第2阶段｜确认破颈")
    assert "👉 决策提示：" in text
    assert "北京时间 " in text
    assert len(text) <= 1024
    assert "币安 TRUMPUSDT" in text
    assert "15m" in text
    assert "头肩顶做空" in text


def test_short_and_long_entry_stages_show_leverage_and_size():
    cases = [
        ("short", "valid_break_confirm"),
        ("short", "stage_first_entry_hint"),
        ("short", "stage_first_retest_entry"),
        ("short", "stage_second_entry_hint"),
        ("short", "stage_ltf_preentry_window"),
        ("long", "valid_break_confirm"),
        ("long", "stage_first_entry_hint"),
        ("long", "stage_first_retest_entry"),
        ("long", "stage_second_entry_hint"),
        ("long", "stage_ltf_preentry_window"),
        ("short", "signals"),
        ("long", "ihs_long"),
    ]
    for side, kind in cases:
        for exchange in ("binance", "okx"):
            p = _entry_payload(side=side, kind=kind, exchange=exchange)
            text = NR.format_notification(p)["text"]
            assert "最高安全整数杠杆 12×" in text, (side, kind, exchange, text)
            assert "强平缓冲≥1.25×" in text
            assert "允许亏损 30U 开仓数量" in text, (side, kind, exchange, text)
            assert "允许亏损 50U 开仓数量" in text, (side, kind, exchange, text)
            assert "允许亏损 100U 开仓数量" in text, (side, kind, exchange, text)
            assert "保证金" not in text
            assert "入场 " in text and "止损 " in text
            assert "TP1 " in text and "TP2 " in text
            assert "盈亏比 2.00" in text
            assert "0.50 " in text and "0.618 " in text
            if side == "long":
                assert "倒头肩做多" in text
            else:
                assert "头肩顶做空" in text


def test_missing_sizing_is_filled_or_reasoned(monkeypatch):
    p = _entry_payload(side="long", kind="stage_first_retest_entry")
    for obj in (p, p["signals"][0]):
        for k in ("text", "notify_body", "notify_line", "note"):
            if isinstance(obj.get(k), str):
                obj[k] = obj[k].replace(SIZING, "").strip()
        obj.pop("t57_sizing_text", None)

    def _fake_plan(*_a, **_k):
        return {
            "locked_leverage": 9,
            "cumulative_plan": [{
                "tier_index": 1,
                "stage": "轻仓",
                "target_total_loss": "10",
                "standalone": {"ok": True, "size_display": "88.5 TRUMP"},
            }],
        }, None

    monkeypatch.setenv("HS_TELEGRAM_FILL_SIZING", "1")
    monkeypatch.setattr(BSN, "fetch_plan_with_reason", _fake_plan)
    text = NR.format_notification(p)["text"]
    assert "最高安全整数杠杆 9×" in text
    assert "允许亏损 30U 开仓数量" in text

    p2 = _entry_payload(side="short", kind="stage_second_entry_hint")
    for obj in (p2, p2["signals"][0]):
        for k in ("text", "notify_body", "notify_line", "note"):
            if isinstance(obj.get(k), str):
                obj[k] = obj[k].replace(SIZING, "").strip()

    monkeypatch.setattr(BSN, "fetch_plan_with_reason", lambda *_a, **_k: (None, "取合约规格超时 6.0s"))
    text2 = NR.format_notification(p2)["text"]
    assert "最高安全整数杠杆" in text2
    assert "允许亏损 30U 开仓数量" in text2
    assert "保证金" not in text2


def test_score100_blocks_and_no_legacy_40():
    for side in ("short", "long"):
        p = _entry_payload(side=side, kind="stage_first_entry_hint")
        p["signals"][0]["four_layer_notify_line"] = "形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40"
        text = NR.format_notification(p)["text"]
        assert SCORE_RE.search(text), text
        assert LEGACY_40.search(text) is None
        assert "/40" not in text.replace("40/60", "").replace("40/100", "")
        assert "形态" in text and "/100" in text
        assert "RSI" in text and "/50" in text
        assert "MACD" in text and "/50" in text


def test_frozen_redlines_untouched():
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    import same_hr_ls as SHLS
    assert float(SHLS.RR_MIN) == 1.0
