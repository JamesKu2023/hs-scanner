"""T-117: first-entry dual charts + canonical score line on every stage notice.

Notify-only. Frozen trading gates are unchanged. Tests passing is not a
profitability proof.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import first_break_prep as FBP  # noqa: E402
import notify_router as NR  # noqa: E402
import render_from_payload as RFP  # noqa: E402
import scan_runner as SR  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)

STAGE_KINDS = (
    "first_break_prep",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_ltf_preentry_window",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "valid_break_confirm",
    "signals",
)

LTF_REQUIRED = (
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "valid_break_confirm",
    "stage_ltf_preentry_window",
)

SHORT_SCORES = dict(
    score100_pattern=64, score100_volume=40, score100_rsi=20, score100_macd=30,
    score100_total=154,
)
LONG_SCORES = dict(
    score100_pattern=58, score100_volume=44, score100_rsi=22, score100_macd=18,
    score100_total=142,
)


def _assert_score_tokens(text: str, *, label: str) -> None:
    assert text, label
    assert "形态" in text, (label, text)
    assert "/100" in text, (label, text)
    assert "量能" in text, (label, text)
    assert "RSI" in text, (label, text)
    assert "/50" in text, (label, text)
    assert "MACD" in text, (label, text)
    cleaned = text.replace("40/100", "").replace("40/60", "")
    assert "/40" not in cleaned, (label, text)
    assert text.count("100分评分") <= 1 or text.count("形态") >= 1


def _ticket(side: str, *, with_scores: bool = True) -> dict:
    scores = SHORT_SCORES if side == "short" else LONG_SCORES
    row = {
        "exchange": "binance",
        "symbol": "TRUMPUSDT" if side == "long" else "TRUMPUSDT",
        "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "official_entry": 10.0,
        "entry": 10.0,
        "stop": 9.5 if side == "long" else 10.5,
        "target_1h": 11.0 if side == "long" else 9.0,
        "neck": 10.0,
    }
    if with_scores:
        row.update(scores)
        row["score100_summary_line"] = S100.format_separated_score_line(row=row)
    tk = {
        "event_id": f"evt-t117-{side}",
        "signal_id": f"{'ihs-long|' if side == 'long' else ''}binance|TRUMPUSDT|15m|{side}",
        "exchange": "binance",
        "symbol": "TRUMPUSDT",
        "tf": "15m",
        "step": 900_000,
        "side": side,
        "pattern": row["pattern"],
        "entry": 10.0,
        "stop": row["stop"],
        "tp1": row["target_1h"],
        "rs": 9.7 if side == "long" else 10.3,
        "row": dict(row),
    }
    if with_scores:
        tk.update(scores)
        tk["score100_summary_line"] = row["score100_summary_line"]
    return tk


def _png(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_bytes(PNG_1X1)
    return p


def test_first_entry_short_and_long_need_main_and_ltf_charts():
    for side in ("short", "long"):
        kind = "stage_first_entry_hint"
        sig = {
            "kind": kind,
            "side": side,
            "pattern": "ihs" if side == "long" else "hs",
            "signal_id": f"{kind}|{'ihs-long|' if side == 'long' else ''}binance|TRUMPUSDT|15m",
            "timeframe": "15m",
        }
        assert kind in NR.LTF_CHART_KINDS
        assert kind in RFP.LTF_STAGE_KINDS
        assert RFP._needs_ltf_chart(sig) is True
        payload = {"kind": kind, "signals": [sig], "side": side}
        assert NR._needs_dual_charts(payload, sig) is True


def test_confirmed_break_ltf_kinds_include_later_entries():
    for kind in LTF_REQUIRED:
        assert kind in NR.LTF_CHART_KINDS, kind
        assert kind in RFP.LTF_STAGE_KINDS, kind
        assert RFP._needs_ltf_chart({"kind": kind, "signal_id": f"{kind}|x"}) is True
    for kind in ("stage_fib_1.0", "stage_tp1", "stage_stop", "stage_time_floor_exit"):
        assert kind not in RFP.LTF_STAGE_KINDS, kind


def test_format_notification_requests_both_charts_for_first_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_TELEGRAM_RENDER_CHARTS", "1")
    main = _png(tmp_path, "main_15m.png")
    ltf = _png(tmp_path, "live_ltf_5m.png")
    calls = {"main": 0, "ltf": 0}

    def _main(sig, out_dir, payload_spec=None):
        calls["main"] += 1
        return main

    def _ltf(sig, out_dir, payload_spec=None, end_ms=None):
        calls["ltf"] += 1
        return ltf

    monkeypatch.setattr(RFP, "render_one", _main)
    monkeypatch.setattr(RFP, "render_ltf_status_for_signal", _ltf)

    for side in ("short", "long"):
        calls["main"] = calls["ltf"] = 0
        payload = {
            "kind": "stage_first_entry_hint",
            "exchange": "binance",
            "symbol": "TRUMPUSDT",
            "side": side,
            "text": "概要：第一次入场",
            "signals": [{
                "kind": "stage_first_entry_hint",
                "side": side,
                "pattern": "ihs" if side == "long" else "hs",
                "signal_id": f"stage_first_entry_hint|{side}|TRUMPUSDT|15m",
                "timeframe": "15m",
                "text": "概要：第一次入场",
            }],
        }
        formatted = NR.format_notification(payload)
        assert calls["main"] == 1, side
        assert calls["ltf"] == 1, side
        names = [p.name for p in formatted["images"]]
        assert "main_15m.png" in names
        assert "live_ltf_5m.png" in names
        assert names[0] == "main_15m.png"
        assert names[1] == "live_ltf_5m.png"


def test_existing_main_chart_still_attaches_ltf(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_TELEGRAM_RENDER_CHARTS", "1")
    main = _png(tmp_path, "already_main.png")
    ltf = _png(tmp_path, "added_ltf_5m.png")
    monkeypatch.setattr(RFP, "render_one", lambda *a, **k: (_ for _ in ()).throw(AssertionError("main already present")))
    monkeypatch.setattr(RFP, "render_ltf_status_for_signal", lambda *a, **k: ltf)
    payload = {
        "kind": "stage_first_entry_hint",
        "chart": str(main),
        "text": "第一次入场",
        "signals": [{
            "kind": "stage_first_entry_hint",
            "signal_id": "stage_first_entry_hint|TRUMPUSDT",
            "chart": str(main),
        }],
    }
    formatted = NR.format_notification(payload)
    names = [p.name for p in formatted["images"]]
    assert names[0] == "already_main.png"
    assert "added_ltf_5m.png" in names


def test_grok_render_path_needs_ltf_for_first_entry():
    for side in ("short", "long"):
        sig = {
            "kind": "stage_first_entry_hint",
            "side": side,
            "signal_id": f"stage_first_entry_hint|{side}",
        }
        assert RFP._needs_ltf_chart(sig) is True
        payload = {"kind": "stage_first_entry_hint", "signals": [sig]}
        assert RFP._needs_ltf_chart(payload) is True


def test_every_stage_text_has_canonical_score_line_short_and_long():
    for side in ("short", "long"):
        ticket = _ticket(side, with_scores=True)
        for kind in STAGE_KINDS:
            if kind == "first_break_prep":
                text = FBP.build_prep_text(dict(ticket["row"], timeframe="15m"))
            elif kind == "signals":
                sig = dict(ticket["row"], kind="signals", note="币安 TRUMPUSDT 有效破颈", notify_body="币安 TRUMPUSDT 有效破颈")
                out = SR.apply_notify_presentation(sig)
                text = out.get("notify_body") or out.get("note") or ""
            else:
                cand = {
                    "kind": kind,
                    "text": f"概要：{kind}",
                    "signals": [{"kind": kind, "text": f"概要：{kind}"}],
                }
                STF.enrich_stage_candidates(ticket, [], [cand], fetch_ltf_fn=lambda *a, **k: [])
                text = cand.get("text") or ""
            _assert_score_tokens(text, label=f"{kind}:{side}")
            if ticket.get("score100_pattern") is not None:
                assert f"{int(ticket['score100_pattern'])}/100" in text.replace(".0", "")


def test_missing_components_print_emdash_not_omit_line():
    ticket = _ticket("long", with_scores=False)
    cand = {
        "kind": "stage_first_entry_hint",
        "text": "概要：第一次入场",
        "signals": [{"kind": "stage_first_entry_hint", "text": "概要：第一次入场"}],
    }
    STF.enrich_stage_candidates(ticket, [], [cand], fetch_ltf_fn=lambda *a, **k: [])
    text = cand["text"]
    _assert_score_tokens(text, label="missing-long")
    assert "—/100" in text
    assert "—/50" in text
    line = S100.notification_score_line(ticket, prefix=True)
    assert line == "100分评分：形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"


def test_recover_scores_from_row_chart_spec_and_copy_components():
    ticket = _ticket("short", with_scores=False)
    ticket["row"]["score100_pattern"] = 64
    ticket["chart_spec"] = {
        "display": {
            "score100_volume": 40,
            "score100_rsi": 20,
            "score100_macd": 30,
        }
    }
    line = STF.score100_webhook_line(ticket)
    assert line == "100分评分：形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50"
    cand = {"kind": "stage_first_entry_hint", "text": "概要：第一次入场", "signals": [{"text": "概要：第一次入场"}]}
    STF.enrich_stage_candidates(ticket, [], [cand], fetch_ltf_fn=lambda *a, **k: [])
    assert cand["score100_volume"] == 40
    assert cand["score100_rsi"] == 20
    assert cand["score100_macd"] == 30
    assert cand["signals"][0]["score100_volume"] == 40


def test_ticket_registration_persists_component_scores():
    row = {
        "exchange": "binance",
        "symbol": "TRUMPUSDT",
        "timeframe": "15m",
        "side": "long",
        "pattern": "ihs",
        "signal_id": "ihs-long|binance|TRUMPUSDT|15m|2026-12-23 10:15",
        "break_bar_shanghai": "2026-12-23 10:15",
        "break_i": 10,
        "lt": 4,
        "rt": 8,
        "y1": 0.767,
        "y2": 0.758,
        "R": 9,
        "L": 3,
        "stop": 0.74,
        "official_entry": 0.755,
        "entry": 0.755,
        "target_1h": 0.78,
        "target_15h": 0.79,
        "rs_low": 0.745,
        "head_low": 0.736,
        **LONG_SCORES,
        "score100_summary_line": S100.format_separated_score_line(
            LONG_SCORES["score100_pattern"], LONG_SCORES["score100_volume"],
            LONG_SCORES["score100_rsi"], LONG_SCORES["score100_macd"],
        ),
    }
    tk = STF.ticket_from_signal_row(row, delivered_ms=1)
    assert tk is not None
    assert tk["score100_pattern"] == 58
    assert tk["score100_volume"] == 44
    assert tk["score100_rsi"] == 22
    assert tk["score100_macd"] == 18
    assert tk["row"]["score100_volume"] == 44


def test_telegram_and_grok_webhook_text_include_score_line():
    for side, scores in (("short", SHORT_SCORES), ("long", LONG_SCORES)):
        row = dict(scores)
        row["score100_summary_line"] = S100.format_separated_score_line(row=row)
        payload = {
            "kind": "stage_first_entry_hint",
            "exchange": "binance",
            "symbol": "TRUMPUSDT",
            "side": side,
            "text": "概要：本周期收盘站稳颈线外侧，建议第一次入场。",
            "signals": [{
                "kind": "stage_first_entry_hint",
                "side": side,
                "text": "概要：本周期收盘站稳颈线外侧，建议第一次入场。",
                **scores,
            }],
            **scores,
            "score100_summary_line": row["score100_summary_line"],
        }
        formatted = NR.format_notification(payload)
        _assert_score_tokens(formatted["text"], label=f"telegram:{side}")
        SR.decorate_payload(payload)
        grok_text = payload.get("text") or ""
        _assert_score_tokens(grok_text, label=f"webhook:{side}")
        assert payload.get("score100_display_line")


def test_frozen_gates_and_workflow_registration():
    import same_hr_ls as SHLS
    import scan_health as SH
    assert float(SHLS.RR_MIN) == 1.0
    assert SH.SCAN_SEC_15M_MAX == 180.0
    assert SH.SCAN_SEC_HTF_MAX == 360.0
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    tests = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    for name in (
        "tests/test_t113_chart_relayout_perf.py",
        "tests/test_t114_telegram_and_notify_router.py",
        "tests/test_t115_chain_watchdog_and_big_money.py",
        "tests/test_t116_score100_no_legacy_40.py",
        "tests/test_t117_first_entry_dual_chart_and_score_line.py",
    ):
        assert name in tests
    fast = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    wd = fast.index("python backtest/chain_watchdog.py")
    loop = fast.index("python backtest/gha_stage_watch.py")
    assert wd < loop
