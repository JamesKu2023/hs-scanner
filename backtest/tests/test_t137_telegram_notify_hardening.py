"""T-137: Telegram same-bar merge, early-exit once/upgrade, dual-exchange merge,
stage-label consistency, and 30/50/100U sizing with >=1.25x liq buffer.

Notify / display / persistence only. Frozen trading gates are unchanged.
Tests passing is not a profitability proof.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import break_sizing_notify as BSN  # noqa: E402
import cross_exchange_merge as CEM  # noqa: E402
import notify_idempotency as NI  # noqa: E402
import notify_router as NR  # noqa: E402
import notify_rr_text as RRT  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402


_STAGE_BY_KIND = {
    "stage_ltf_neck_retest_start": "回攻颈线",
    "stage_reclaim_warn_no_add": "回攻颈线成功（持仓风险警告）",
    "stage_high_vol_up_warn": "量能偏高的上升警示",
    "stage_reclaim_early_exit": "回攻颈线成功（继续跟踪）",
}


def _cand(kind: str, *, bar: int, situation: str, cms: int | None = None) -> dict:
    cms = int(cms if cms is not None else bar + 900_000)
    return STF.build_stage_candidate(
        kind=kind,
        x={
            "event_id": "evt-pump-15m",
            "signal_id": "binance|PUMPUSDT|15m|x",
            "exchange": "binance",
            "symbol": "PUMPUSDT",
            "tf": "15m",
            "step": 900_000,
            "side": "short",
            "entry": 1.0,
            "stop": 1.05,
            "tp1": 0.9,
        },
        stage=_STAGE_BY_KIND[kind],
        entry_hint="暂不加仓",
        situation=situation,
        body=f"PUMPUSDT {situation}",
        confirm_close_ms=cms,
        extra_key=f"{kind}|{bar}",
        bar_open_ms=bar,
        push=True,
    )


def test_same_bar_reclaim_start_and_risk_warn_merge_to_one_card():
    bar = 1_767_000_000_000
    start = _cand("stage_ltf_neck_retest_start", bar=bar, situation="小周期开始回攻颈线")
    warn = _cand("stage_reclaim_warn_no_add", bar=bar, situation="风险警示放量反攻")
    ordered = STF.order_and_dedup_stage_candidates([start, warn], ticket_id="evt-pump-15m", step_ms=900_000)
    kinds = [c["kind"] for c in ordered]
    assert kinds == ["stage_reclaim_warn_no_add"], kinds
    assert "同根合并" in ordered[0]["text"]
    assert "小周期开始回攻颈线" in ordered[0]["text"] or "回攻颈线" in ordered[0]["text"]


def test_same_bar_early_exit_outranks_reclaim_start_and_warn():
    bar = 1_767_000_000_000
    start = _cand("stage_ltf_neck_retest_start", bar=bar, situation="开始回攻")
    warn = _cand("stage_high_vol_up_warn", bar=bar, situation="放量反攻")
    early = _cand("stage_reclaim_early_exit", bar=bar, situation="提前离场评估")
    ordered = STF.order_and_dedup_stage_candidates(
        [start, warn, early], ticket_id="evt-pump-15m", step_ms=900_000,
    )
    assert [c["kind"] for c in ordered] == ["stage_reclaim_early_exit"]


def test_htf_reclaim_early_exit_does_not_repeat_on_later_bars():
    t0 = 1_760_000_000_000
    step_h = 3_600_000
    x = {
        "event_id": "evt-zec-t137", "signal_id": "okx|ZEC-USDT-SWAP|1h|t137",
        "exchange": "okx", "symbol": "ZEC-USDT-SWAP", "tf": "1h", "step": step_h,
        "side": "short", "entry": 99.5, "stop": 105.0, "tp1": 90.0, "rs": 104.0,
        "tb": t0, "t1": t0 - 2 * step_h, "y1": 100.0, "t2": t0 - step_h, "y2": 100.0,
    }
    htf1 = [[t0 + step_h, 99.0, 100.5, 98.8, 100.1, 100.0]]
    ts = {"valid_break_confirmed": True, "valid_break_confirm_ms": t0 + step_h}
    out1 = STF._append_post_entry_reclaim_candidates(x, htf1, 0, ts, [])
    assert any(c["kind"] == "stage_reclaim_early_exit" for c in out1), [c["kind"] for c in out1]
    assert "htf_close_beyond_reclaim_line|once" in (ts.get("t90_reclaim_exit_keys") or [])
    htf2 = htf1 + [
        [t0 + 2 * step_h, 100.1, 100.8, 100.0, 100.4, 110.0],
        [t0 + 3 * step_h, 100.4, 100.9, 100.2, 100.6, 120.0],
    ]
    out2 = STF._append_post_entry_reclaim_candidates(x, htf2, 0, ts, [])
    assert not any(c["kind"] == "stage_reclaim_early_exit" for c in out2), [c["kind"] for c in out2]


def test_early_exit_rule_upgrade_from_reclaim_line_to_rs_break_still_sends():
    t0 = 1_760_000_000_000
    step_h = 3_600_000
    x = {
        "event_id": "evt-trx-t137", "signal_id": "okx|TRX-USDT-SWAP|1h|t137",
        "exchange": "okx", "symbol": "TRX-USDT-SWAP", "tf": "1h", "step": step_h,
        "side": "short", "entry": 99.5, "stop": 105.0, "tp1": 90.0, "rs": 104.0,
        "tb": t0, "t1": t0 - 2 * step_h, "y1": 100.0, "t2": t0 - step_h, "y2": 100.0,
    }
    ts = {
        "valid_break_confirmed": True,
        "valid_break_confirm_ms": t0 + step_h,
        "t90_reclaim_exit_keys": ["htf_close_beyond_reclaim_line|once"],
    }
    htf_rs = [[t0 + 2 * step_h, 103.5, 104.6, 103.4, 104.2, 200.0]]
    out = STF._append_post_entry_reclaim_candidates(x, htf_rs, 0, ts, [])
    assert any(c["kind"] == "stage_reclaim_early_exit" for c in out)
    layer = next(c["t90_reclaim_layer"] for c in out if c["kind"] == "stage_reclaim_early_exit")
    assert layer["rule"] == "htf_close_beyond_rs"


def test_warn_same_severity_does_not_repeat_until_upgrade():
    t0 = 1_760_000_000_000
    step_h = 3_600_000
    step_l = 900_000
    x = {
        "event_id": "evt-gram-t137", "signal_id": "okx|GRAM-USDT-SWAP|1h|t137",
        "exchange": "okx", "symbol": "GRAM-USDT-SWAP", "tf": "1h", "step": step_h,
        "side": "short", "entry": 99.5, "stop": 105.0, "tp1": 90.0, "rs": 104.0,
        "tb": t0, "t1": t0 - 2 * step_h, "y1": 100.0, "t2": t0 - step_h, "y2": 100.0,
    }
    base_ltf = []
    for k in range(40):
        bt = t0 + step_h - (40 - k) * step_l
        c = 98.0 - 0.02 * k
        base_ltf.append([bt, c, c + 0.2, c - 0.2, c, 100.0])
    htf_safe = [[t0 + step_h, 98.0, 99.0, 97.5, 98.2, 500.0]]
    ltf_1 = base_ltf + [[t0 + step_h, 99.5, 100.6, 99.4, 100.4, 180.0]]
    x["_ltf_bars"] = ltf_1
    ts = {"valid_break_confirmed": True, "valid_break_confirm_ms": t0 + step_h}
    out1 = STF._append_post_entry_reclaim_candidates(x, htf_safe, 0, ts, [])
    warns1 = [c for c in out1 if c["kind"] == "stage_reclaim_warn_no_add"]
    assert len(warns1) == 1, [c["kind"] for c in out1]
    ltf_2 = ltf_1 + [[t0 + step_h + step_l, 100.4, 100.7, 100.3, 100.5, 180.0]]
    x["_ltf_bars"] = ltf_2
    out2 = STF._append_post_entry_reclaim_candidates(x, htf_safe, 0, ts, [])
    warns2 = [c for c in out2 if c["kind"] == "stage_reclaim_warn_no_add"]
    assert warns2 == [], [c["kind"] for c in out2]


def test_dual_exchange_prep_rows_merge_to_one_card_with_both_venues():
    bn = {
        "exchange": "binance", "symbol": "PONSUSDT", "timeframe": "15m", "side": "short",
        "official_entry": 1.23, "entry": 1.23, "stop": 1.30, "tp1": 1.10,
        "break_vol_ratio": 1.8,
    }
    ok = {
        "exchange": "okx", "symbol": "PONS-USDT-SWAP", "timeframe": "15m", "side": "short",
        "official_entry": 1.231, "entry": 1.231, "stop": 1.301, "tp1": 1.101,
        "break_vol_ratio": 1.2,
    }
    merged = CEM.merge_same_coin([bn, ok])
    assert len(merged) == 1
    assert merged[0]["cross_exchange_merged"] is True
    assert merged[0]["cross_exchange_label"] == "币安/欧易"
    payload = {
        "kind": "first_break_prep",
        "signals": [dict(merged[0], kind="first_break_prep", score100_pattern=64,
                         score100_volume=40, score100_rsi=20, score100_macd=30,
                         score100_summary_line="形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50")],
        "cross_exchange_merged": True,
        "cross_exchange_label": "币安/欧易",
        "cross_exchange_lines": merged[0].get("cross_exchange_lines"),
        "score100_summary_line": "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50",
    }
    text = NR.format_notification(payload)["text"]
    assert "币安/欧易" in text
    assert text.count("第1阶段｜预备观察") == 1


def test_cross_exchange_idempotency_key_ignores_venue(monkeypatch, tmp_path):
    ledger = tmp_path / "idem.json"
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY_PATH", str(ledger))
    monkeypatch.setenv("HS_NOTIFY_IDEMPOTENCY", "1")
    bn = {
        "kind": "first_break_prep", "exchange": "binance", "symbol": "AEROUSDT",
        "timeframe": "1h", "side": "short", "H_time": "2026-12-26 10:00",
        "tb": "2026-12-26 12:00", "rs_t": "2026-12-26 11:00",
    }
    ok = dict(bn, exchange="okx", symbol="AERO-USDT-SWAP")
    NI.mark_payload_sent({"kind": "first_break_prep", "signals": [bn]})
    assert NI.payload_already_sent({"kind": "first_break_prep", "signals": [ok]}) is True


def test_stage_headers_match_body_semantics_and_warn_cue():
    cases = [
        ("stage_ltf_neck_retest_start", "回攻/防守预警", "第2阶段｜确认破颈"),
        ("stage_reclaim_warn_no_add", "回攻/防守预警", "考虑撤销未成交限价"),
        ("stage_reclaim_early_exit", "提前离场评估", "失效/错失｜停止跟踪"),
        ("valid_break_confirm", "第2阶段｜确认破颈", "回攻/防守预警"),
        ("stage_first_retest_entry", "第3阶段｜回踩到位·入场窗口", "预备观察"),
        ("missed_fib10_notice", "已错失/失效｜关票", "提前离场评估"),
    ]
    for kind, want, forbid in cases:
        payload = {
            "kind": kind,
            "exchange": "binance",
            "symbol": "PUMPUSDT",
            "side": "short",
            "timeframe": "15m",
            "text": "PUMPUSDT 头肩顶做空 不关票、继续跟踪" if kind == "stage_reclaim_early_exit" else "PUMPUSDT",
            "signals": [{
                "kind": kind, "exchange": "binance", "symbol": "PUMPUSDT", "side": "short",
                "timeframe": "15m", "official_entry": 1.0, "entry": 1.0, "stop": 1.05,
                "target_1h": 0.9, "target_15h": 0.85, "rr": 2.0,
                "score100_pattern": 64, "score100_volume": 40, "score100_rsi": 20, "score100_macd": 30,
                "score100_summary_line": "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50",
                "text": "不关票、继续跟踪" if kind == "stage_reclaim_early_exit" else "PUMPUSDT",
            }],
        }
        text = NR.format_notification(payload)["text"]
        first = text.splitlines()[0]
        assert want in first, (kind, first)
        assert forbid not in text, (kind, text)
        assert "🏷️" in first
        if kind in {"stage_ltf_neck_retest_start", "stage_reclaim_warn_no_add"}:
            assert "综合盘面量价与关键位研判，不凭单条预警机械撤单" in text
        if kind == "stage_reclaim_early_exit":
            assert "继续跟踪" in text
            assert "不关票" in text
            assert "停止跟踪" not in text.splitlines()[0]


def test_conservative_leverage_covers_0382_and_keeps_125_buffer():
    # Official short entry farther from stop can allow 32x; 0.382 closer to stop must drop to 31x.
    official, stop = 1.0000, 1.0244
    e382 = 0.9980  # 浅回踩离止损更远，安全杠杆低于官方入场档
    lev_off = RRT._safe_int_lev(official, stop)
    lev_382 = RRT._safe_int_lev(e382, stop)
    assert lev_off is not None and lev_382 is not None
    assert lev_382 < lev_off
    sig = {
        "side": "short",
        "official_entry": official,
        "entry": official,
        "stop": stop,
        "wave1_fib382_entry": e382,
        "wave1_fib50_entry": 0.9990,
        "wave1_fib618_entry": 1.0002,
        "symbol": "PUMPUSDT",
    }
    cons = BSN.conservative_safe_leverage(sig, stop)
    assert cons == min(
        lev_off, lev_382, RRT._safe_int_lev(0.9990, stop), RRT._safe_int_lev(1.0002, stop)
    )
    for entry in (official, e382, 0.9990, 1.0002):
        dist = abs(stop - entry) / entry
        assert cons <= int(1.0 / (1.25 * dist) + 1e-12)
        buf = (1.0 / cons) / dist
        assert buf + 1e-9 >= 1.25


def test_allowed_loss_30_50_100_quantities_include_round_trip_fee():
    entry, stop = 10.0, 10.5
    fee = 0.0015
    unit = abs(entry - stop) + entry * fee
    for loss in (30, 50, 100):
        qty = BSN.qty_for_allowed_loss(entry, stop, loss, fee=fee)
        assert qty is not None
        assert abs(qty * unit - loss) < 1e-9
    lines = BSN.allowed_loss_size_lines({"symbol": "TRUMPUSDT"}, entry, stop)
    assert len(lines) == 3
    assert lines[0].startswith("允许亏损 30U 开仓数量")
    assert lines[1].startswith("允许亏损 50U 开仓数量")
    assert lines[2].startswith("允许亏损 100U 开仓数量")
    q30 = BSN.qty_for_allowed_loss(entry, stop, 30)
    q50 = BSN.qty_for_allowed_loss(entry, stop, 50)
    q100 = BSN.qty_for_allowed_loss(entry, stop, 100)
    assert q30 < q50 < q100


def test_telegram_entry_card_shows_three_loss_tiers_and_safe_leverage():
    payload = {
        "kind": "stage_first_retest_entry",
        "exchange": "binance",
        "symbol": "PUMPUSDT",
        "side": "short",
        "timeframe": "15m",
        "signals": [{
            "kind": "stage_first_retest_entry",
            "exchange": "binance",
            "symbol": "PUMPUSDT",
            "side": "short",
            "timeframe": "15m",
            "official_entry": 1.0,
            "entry": 1.0,
            "stop": 1.0244,
            "target_1h": 0.95,
            "target_15h": 0.93,
            "rr": 2.0,
            "wave1_fib382_entry": 0.9980,
            "wave1_fib50_entry": 0.9990,
            "wave1_fib618_entry": 1.0002,
            "score100_pattern": 64, "score100_volume": 40, "score100_rsi": 20, "score100_macd": 30,
            "score100_summary_line": "形态 64/100 · 量能 40/100 · RSI 20/50 · MACD 30/50",
            "text": "回踩到位",
        }],
    }
    text = NR.format_notification(payload)["text"]
    assert "允许亏损 30U 开仓数量" in text
    assert "允许亏损 50U 开仓数量" in text
    assert "允许亏损 100U 开仓数量" in text
    assert "强平缓冲≥1.25×" in text
    assert "0.382" in text


def test_frozen_redlines_untouched():
    assert float(SHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5
    scan = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan
    src = (HERE / "symmetry_select_and_score100.py").read_text(encoding="utf-8")
    assert "/100" in src and "/50" in src
