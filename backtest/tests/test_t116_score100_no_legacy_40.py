"""T-116: notification / chart / payload scores use score100 blocks only.

Every stage text must contain 形态 …/100 · 量能 …/100 · RSI …/50 · MACD …/50
and must never contain a legacy /40 total. Short and long are mirrored.
Frozen trading gates are unchanged. Tests passing is not a profitability proof.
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

import first_break_prep as FBP  # noqa: E402
import four_layer_chart_overlay as FLCH  # noqa: E402
import four_layer_score_chart as FL  # noqa: E402
import notify_router as NR  # noqa: E402
import notify_wave_score_text as NWT  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402

LEGACY_40 = re.compile(r"(?<!\d)/40(?!\d)")
SCORE_RE = re.compile(
    r"形态\s*\d+(?:\.\d+)?/100\s*·\s*量能\s*\d+(?:\.\d+)?/100\s*·\s*"
    r"RSI\s*\d+(?:\.\d+)?/50\s*·\s*MACD\s*\d+(?:\.\d+)?/50"
)

SHORT = dict(
    exchange="binance", symbol="TRUMPUSDT", side="short", pattern="hs",
    official_entry=10.0, entry=10.0, stop=10.5, target_1h=9.0, target_15h=8.5,
    neck=10.0, rr=1.85, status="可入场",
    score100_pattern=64, score100_volume=40, score100_rsi=20, score100_macd=30,
    score100_total=154,
    four_layer_summary_line="形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40",
    four_layer_notify_line="形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40",
    note="币安 TRUMPUSDT 有效跌破颈线\n四层 形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40（只标注，未验证）",
)
LONG = dict(
    exchange="binance", symbol="TRUMPUSDT", side="long", pattern="ihs",
    official_entry=10.0, entry=10.0, stop=9.5, target_1h=11.0, target_15h=11.5,
    neck=10.0, rr=1.85, status="可入场",
    score100_pattern=58, score100_volume=44, score100_rsi=22, score100_macd=18,
    score100_total=142,
    four_layer_summary_line="形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40",
    note="币安 TRUMPUSDT 有效突破颈线\n四层 形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40",
)


def _assert_new_score(text: str, *, label: str) -> None:
    assert text, label
    assert LEGACY_40.search(text) is None, (label, text)
    assert "/40" not in text.replace("40/60", "").replace("40/100", ""), (label, text)
    assert SCORE_RE.search(text), (label, text)
    assert "形态" in text and "/100" in text
    assert "量能" in text and "/100" in text
    assert "RSI" in text and "/50" in text
    assert "MACD" in text and "/50" in text


def _ready(row: dict) -> dict:
    out = dict(row)
    out["score100_summary_line"] = S100.format_separated_score_line(row=out)
    S100.sanitize_score_fields(out)
    return out


def test_canonical_line_and_legacy_strip():
    line = S100.format_separated_score_line(64, 40, 20, 30)
    assert line == "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50"
    dirty = "正文\n四层 形态 4.0 · 量能 5.0 · RSI 4.0 · MACD 4.0｜17/40（只标注，未验证）\n尾"
    clean = S100.strip_legacy_score_text(dirty)
    assert "17/40" not in clean
    assert "正文" in clean and "尾" in clean
    # 40/100 and 40/60 must survive.
    assert S100.strip_legacy_score_text("量能 40/100") == "量能 40/100"
    assert "40/60" in S100.strip_legacy_score_text("按 40/60 拆单")


def test_score_100_summary_uses_separated_blocks_and_numeric_rr():
    out = S100.score_100(
        dict(SHORT, official_entry=0.7787, entry=0.7787, stop=0.8449178571428572, target_1h=0.64775),
        {},
        passed=True,
    )
    line = out["score100_summary_line"]
    assert SCORE_RE.search(line), line
    assert LEGACY_40.search(line) is None
    assert "盈亏比 1.98" in line
    for g in ("盈亏比 A", "盈亏比 B", "盈亏比 C"):
        assert g not in line


def test_four_layer_summary_never_emits_40():
    row = _ready(SHORT)
    assert FL.summary_line(4.0, 5.0, 4.0, 4.0, row=row) == (
        "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50"
    )
    assert FL.summary_line(4.0, 5.0, 4.0, 4.0) == ""
    board = FLCH._board_lines(row)
    joined = "\n".join(board or [])
    _assert_new_score(joined, label="chart_board")


def test_first_break_prep_short_and_long():
    for row in (_ready(SHORT), _ready(LONG)):
        text = FBP.build_prep_text(dict(row))
        _assert_new_score(text, label=f"first_break_prep:{row['side']}")
        payload = FBP.build_prep_payload(dict(row))
        _assert_new_score(payload["text"], label=f"prep_payload:{row['side']}")


def test_formal_breakout_presentation_strips_legacy_40():
    for row in (_ready(SHORT), _ready(LONG)):
        sig = dict(row)
        sig["notify_body"] = sig.get("note")
        out = SR.apply_notify_presentation(sig)
        body = out.get("notify_body") or out.get("note") or ""
        _assert_new_score(body, label=f"formal_break:{row['side']}")


def test_stage_window_and_reattack_texts_get_score100():
    for row in (_ready(SHORT), _ready(LONG)):
        ticket = {
            "side": row["side"],
            "score100_summary_line": row["score100_summary_line"],
            "score100_pattern": row["score100_pattern"],
            "score100_volume": row["score100_volume"],
            "score100_rsi": row["score100_rsi"],
            "score100_macd": row["score100_macd"],
            "row": row,
        }
        for kind, seed in (
            ("stage_ltf_preentry_window", "小周期前置回踩窗口，按微让价限价拆单 40/60"),
            ("stage_first_retest_entry", "首次回踩入场时机"),
            ("stage_rs_reject_second_entry", "回攻失败，提示加仓"),
        ):
            text = STF.insert_score100_line(seed, STF.score100_webhook_line(ticket))
            _assert_new_score(text, label=f"{kind}:{row['side']}")
            assert "40/60" in text or kind != "stage_ltf_preentry_window"


def test_telegram_and_webhook_payload_short_and_long():
    for row in (_ready(SHORT), _ready(LONG)):
        payload = {
            "kind": "signals",
            "exchange": "binance",
            "symbol": row["symbol"],
            "side": row["side"],
            "text": row["note"],
            "signals": [dict(row, notify_body=row["note"], kind="signals")],
            "score100_pattern": row["score100_pattern"],
            "score100_volume": row["score100_volume"],
            "score100_rsi": row["score100_rsi"],
            "score100_macd": row["score100_macd"],
            "score100_summary_line": row["score100_summary_line"],
        }
        formatted = NR.format_notification(payload)
        _assert_new_score(formatted["text"], label=f"telegram:{row['side']}")
        # Grok webhook payload keeps the structured score and cleaned text.
        assert LEGACY_40.search(payload.get("text") or "") is None
        _assert_new_score(
            payload.get("score100_display_line") or formatted["text"],
            label=f"webhook:{row['side']}",
        )


def test_compose_wave_score_text_uses_score100():
    short = _ready(SHORT)
    long = _ready(LONG)
    _assert_new_score(NWT.four_layer_line(short), label="wave_short")
    _assert_new_score(NWT.four_layer_line(long), label="wave_long")
    body = NWT.ensure_short_note_has_wave_and_score(short["note"], short)
    _assert_new_score(body, label="short_note")
    ihs = NWT.user_facing_ihs_block(long)
    _assert_new_score(ihs, label="ihs_block")


def test_frozen_gates_untouched():
    import same_hr_ls as SHLS
    import scan_health as SH
    assert float(SHLS.RR_MIN) == 1.0
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    tests = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "tests/test_t116_score100_no_legacy_40.py" in tests
