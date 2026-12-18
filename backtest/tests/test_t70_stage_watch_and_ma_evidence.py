"""T-70 tests: cloud delivered_tickets persistence, LTF BB20/EMA10/EMA5 evidence,
four-price + sizing block on all stage notifications, and lightweight gha_stage_watch."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stage_tracking_followup as S  # noqa: E402
import gha_stage_watch as W  # noqa: E402

STEP = 900_000
TB = 1_797_566_400_000  # 2026-12-18 12:00+08:00


def _bar(ts: int, o: float, h: float, l: float, c: float, v: float = 1000.0):
    return [ts, o, h, l, c, v]


def _make_ltf_bars(closes: list[float], step: int = 300_000, start_ts: int = TB) -> list:
    return [_bar(start_ts + i * step, c, c * 1.001, c * 0.999, c, 500.0) for i, c in enumerate(closes)]


# ---------------------------------------------------------------------------
# 1. Main-scan pushed tickets auto-persist into delivered_tickets (no drops)
# ---------------------------------------------------------------------------
def test_register_delivered_tickets_short_and_ihs_long(tmp_path, monkeypatch):
    st_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setattr(S, "STATE_PATH", st_path)
    monkeypatch.setattr(S, "PROD_DB", tmp_path / "nonexistent_delivery.sqlite")
    monkeypatch.setattr(S, "INTRABAR_WATCH_TICKETS_PATH", tmp_path / "nonexistent_ib.json")

    now_ms = int(time.time() * 1000)
    short_row = {
        "signal_id": "v6|binance|BTCUSDT|15m|2026-12-18 07:30",
        "exchange": "binance",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "side": "short",
        "stop": 103.0,
        "official_entry": 99.5,
        "target_1h": 90.0,
        "target_15h": 85.25,
        "rs_high": 102.0,
        "chart_spec": {
            "y1": 100.0,
            "y2": 100.0,
            "idx_ms": {
                "L": now_ms - 12 * STEP,
                "lt": now_ms - 10 * STEP,
                "rt": now_ms - 4 * STEP,
                "R": now_ms - 2 * STEP,
                "break_i": now_ms - STEP,
            },
        },
    }
    ihs_row = {
        "signal_id": "ihs-long|okx|KAITO-USDT-SWAP|15m|2026-12-18 07:30|可入场",
        "exchange": "okx",
        "symbol": "KAITO-USDT-SWAP",
        "timeframe": "15m",
        "side": "long",
        "pattern": "ihs",
        "break_bar_shanghai": __import__("datetime").datetime.fromtimestamp((now_ms - 2 * STEP) / 1000, __import__("zoneinfo").ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M"),
        "break_i": 50,
        "lt": 22,
        "rt": 41,
        "L": 18,
        "R": 45,
        "y1": 0.1121,
        "y2": 0.1115,
        "break_level": 0.111216,
        "official_entry": 0.111216,
        "stop": 0.109057,
        "target_1h": 0.1152,
        "target_15h": 0.117192,
        "rs_low": 0.1095,
        "head_low": 0.1078,
    }
    culled_row = dict(short_row, symbol="CULLEDUSDT", pattern_cull=True)
    stage_row = dict(short_row, symbol="STAGEUSDT", kind="stage_first_entry_hint")

    added = S.register_delivered_tickets([short_row, ihs_row, culled_row, stage_row], delivered_ms=now_ms)
    assert added == 2

    saved = json.loads(st_path.read_text(encoding="utf-8"))
    deliv = saved["delivered_tickets"]
    assert len(deliv) == 2
    syms = {v["symbol"]: v for v in deliv.values()}
    assert "BTCUSDT" in syms and syms["BTCUSDT"]["side"] == "short" and syms["BTCUSDT"]["tp2"] == 85.25
    assert "KAITO-USDT-SWAP" in syms and syms["KAITO-USDT-SWAP"]["side"] == "long" and syms["KAITO-USDT-SWAP"]["tp2"] == 0.117192

    # Idempotent re-registration does not duplicate
    assert S.register_delivered_tickets([short_row, ihs_row], delivered_ms=now_ms) == 0

    # list_active_tickets works even when delivery.sqlite does NOT exist
    active = S.list_active_tickets(now_ms=now_ms)
    assert len(active) == 2


# ---------------------------------------------------------------------------
# 2. Small-timeframe BB20 / EMA10 / EMA5 evidence (long & short mirror)
# ---------------------------------------------------------------------------
def test_compute_ma_and_ltf_evidence_mirror():
    # Uptrend closes -> price above EMA5/EMA10/BB20
    up_closes = [100.0 + i * 0.5 for i in range(25)]
    ind_up = S.compute_ma_indicators(_make_ltf_bars(up_closes))
    assert ind_up is not None
    assert ind_up["price"] > ind_up["ema5"] > ind_up["ema10"] > ind_up["bb20"]

    x_long = {"exchange": "okx", "symbol": "KAITO-USDT-SWAP", "tf": "15m", "side": "long",
              "_ltf_ma_bars": _make_ltf_bars(up_closes)}
    line_long = S.format_ltf_ma_evidence(x_long)
    assert "小级别(5m)均线佐证" in line_long
    assert "EMA5" in line_long and "EMA10" in line_long and "BB20中轨" in line_long
    assert "站上EMA5/EMA10/BB20均线共振" in line_long

    # Downtrend closes -> price below EMA5/EMA10/BB20 (1h -> 15m mapping)
    dn_closes = [120.0 - i * 0.5 for i in range(25)]
    x_short = {"exchange": "binance", "symbol": "BTCUSDT", "tf": "1h", "side": "short",
               "_ltf_ma_bars": _make_ltf_bars(dn_closes)}
    line_short = S.format_ltf_ma_evidence(x_short)
    assert "小级别(15m)均线佐证" in line_short
    assert "位于EMA5/EMA10/BB20均线下方共振" in line_short


# ---------------------------------------------------------------------------
# 3. Four prices (入场价/离场价/止损价/止盈价) + sizing note on all stage kinds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind,expect_add", [
    ("stage_first_entry_hint", "15U"),
    ("stage_second_entry_hint", "30U"),
    ("stage_third_entry_hint", "50U"),
    ("stage_neck_reclaim_warn", ""),
    ("stage_rs_reject_second_entry", "观察阶段，暂不加仓"),
    ("stage_rebreak_third_entry", "30U"),
    ("stage_fourth_entry_hint", "20U"),
    ("stage_rs_reclaim_exit", ""),
])
def test_four_prices_block_all_stage_kinds(kind, expect_add):
    x = {
        "exchange": "okx", "symbol": "KAITO-USDT-SWAP", "tf": "15m", "side": "long",
        "entry": 0.111216, "stop": 0.109057, "tp1": 0.1152, "tp2": 0.117192, "rs": 0.1095,
    }
    blk = S.format_four_prices_block(x, ref_price=0.1110, kind=kind, side="long")
    for token in ("四价位参考：", "入场价", "离场价", "止损价", "止盈价", "0.109057", "0.1152", "0.117192"):
        assert token in blk
    if expect_add:
        assert expect_add in blk


def test_evaluate_ticket_attaches_four_prices_and_ltf_ma():
    up_closes = [0.110 + i * 0.0001 for i in range(25)]
    x_long = {
        "event_id": "ev-kaito-test", "signal_id": "ihs-long|okx|KAITO-USDT-SWAP|15m|t|可入场",
        "exchange": "okx", "symbol": "KAITO-USDT-SWAP", "tf": "15m", "step": STEP,
        "side": "long", "pattern": "ihs",
        "t1": TB - 10 * STEP, "y1": 0.1112, "t2": TB - 2 * STEP, "y2": 0.1112,
        "tb": TB, "rs_t": TB - 4 * STEP, "L_ms": TB - 14 * STEP,
        "entry": 0.1115, "stop": 0.1090, "tp1": 0.1152, "tp2": 0.1172, "rs": 0.1095, "rs_low": 0.1095,
        "delivered_ms": TB, "row": {"head_low": 0.1078, "y2": 0.1112, "rs_low": 0.1095},
        "_ltf_ma_bars": _make_ltf_bars(up_closes),
    }
    bars = [
        _bar(TB - 4 * STEP, 0.1100, 0.1105, 0.1095, 0.1102),
        _bar(TB - 3 * STEP, 0.1102, 0.1108, 0.1100, 0.1105),
        _bar(TB - 2 * STEP, 0.1105, 0.1111, 0.1103, 0.1109),
        _bar(TB - STEP, 0.1109, 0.1111, 0.1104, 0.1108),
        _bar(TB, 0.1108, 0.1115, 0.1107, 0.1113),
        _bar(TB + STEP, 0.1113, 0.1116, 0.1111, 0.1114),
        _bar(TB + 2 * STEP, 0.1114, 0.1116, 0.1112, 0.1113),
        _bar(TB + 3 * STEP, 0.1113, 0.1115, 0.1111, 0.11125),
    ]
    cands = S.evaluate_ticket(x_long, bars, 0, {})
    assert any(c["kind"] == "stage_first_entry_hint" for c in cands)
    c0 = next(c for c in cands if c["kind"] == "stage_first_entry_hint")
    txt = c0["text"]
    assert "四价位参考：" in txt and "入场价" in txt and "离场价" in txt and "止损价" in txt and "止盈价" in txt
    assert "小级别(5m)均线佐证：" in txt and "BB20中轨" in txt


# ---------------------------------------------------------------------------
# 4. gha_stage_watch: fast idle exit & active run with dedupe (no double push)
# ---------------------------------------------------------------------------
def test_gha_stage_watch_idle_and_active_dedupe(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    st_dir = state_dir / "stage_tracking"
    st_dir.mkdir(parents=True)
    local_here = tmp_path / "backtest"
    (local_here / "notify_runtime").mkdir(parents=True)
    (local_here / "scan_out").mkdir(parents=True)

    monkeypatch.setattr(W, "STATE", state_dir)
    monkeypatch.setattr(W, "HERE", local_here)
    monkeypatch.setattr(S, "HERE", local_here)
    monkeypatch.setattr(S, "STATE_PATH", local_here / "notify_runtime" / "stage_tracking_followup_state.json")
    monkeypatch.setattr(S, "CUTOVER_PATH", local_here / "notify_runtime" / "stage_tracking_cutover.json")
    monkeypatch.setattr(S, "OUT_DIR", local_here / "notify_runtime" / "stage_tracking_candidates")
    monkeypatch.setattr(S, "PROD_DB", local_here / "notify_runtime" / "delivery.sqlite")
    monkeypatch.setattr(S, "INTRABAR_WATCH_TICKETS_PATH", local_here / "scan_out" / "intrabar_watch_tickets.json")

    # 4a. Empty state -> fast exit without calling fetch_bars
    (st_dir / "stage_tracking_followup_state.json").write_text(
        json.dumps({"emitted": {}, "tickets": {}, "delivered_tickets": {}}), encoding="utf-8"
    )
    fetch_calls = []
    monkeypatch.setattr(S, "fetch_bars", lambda x, now_ms: fetch_calls.append(x) or [])
    rep_idle = W.run_watch(dry_run=False, push_disabled=True)
    assert rep_idle["skipped_idle"] is True
    assert rep_idle["active"] == 0
    assert fetch_calls == []

    # 4b. Active ticket -> evaluates, pushes once, second run does not re-push
    now_ms = int(time.time() * 1000)
    tb_now = now_ms - 5 * STEP
    (st_dir / "stage_tracking_cutover.json").write_text(
        json.dumps({"cutover_start_shanghai": "2026-12-18T00:00:00+08:00", "cutover_start_ms": tb_now - 10 * STEP}),
        encoding="utf-8",
    )
    tk = {
        "event_id": "ev-watch-1", "signal_id": "v6|binance|ETHUSDT|15m|t",
        "exchange": "binance", "symbol": "ETHUSDT", "tf": "15m", "step": STEP,
        "side": "short", "pattern": "hs",
        "t1": tb_now - 10 * STEP, "y1": 100.0, "t2": tb_now - 2 * STEP, "y2": 100.0,
        "tb": tb_now, "rs_t": tb_now - 4 * STEP, "L_ms": tb_now - 14 * STEP,
        "entry": 99.5, "stop": 103.0, "tp1": 90.0, "tp2": 85.25, "rs": 102.0,
        "delivered_ms": tb_now, "row": {"rs_high": 102.0},
    }
    (st_dir / "stage_tracking_followup_state.json").write_text(
        json.dumps({"emitted": {}, "tickets": {}, "delivered_tickets": {"ev-watch-1": tk}}),
        encoding="utf-8",
    )
    syn_bars = [
        _bar(tb_now - 4 * STEP, 101.0, 102.0, 100.5, 101.2),
        _bar(tb_now - 3 * STEP, 101.2, 101.5, 100.2, 100.6),
        _bar(tb_now - 2 * STEP, 100.6, 100.9, 100.1, 100.3),
        _bar(tb_now - STEP, 100.3, 100.5, 100.0, 100.1),
        _bar(tb_now, 100.1, 100.2, 99.0, 99.4),
        _bar(tb_now + STEP, 99.4, 99.6, 99.1, 99.5),
        _bar(tb_now + 2 * STEP, 99.5, 99.7, 99.2, 99.6),
        _bar(tb_now + 3 * STEP, 99.6, 99.7, 99.3, 99.55),
    ]
    monkeypatch.setattr(S, "fetch_bars", lambda x, nm: syn_bars)

    pushed = []
    def fake_post(payload):
        pushed.append(payload)
        return 200, "bearer", "ok"

    # Run 1: pushes once
    rep1 = W.run_watch(dry_run=False, push_disabled=False, post_fn=fake_post)
    assert rep1["skipped_idle"] is False
    assert rep1["active"] == 1
    first_count = len(pushed)
    assert first_count >= 1
    assert all("四价位参考：" in (p.get("text") or "") for p in pushed)

    # Run 2: same state -> emitted dedupe prevents duplicate push!
    rep2 = W.run_watch(dry_run=False, push_disabled=False, post_fn=fake_post)
    assert rep2["skipped_idle"] is False
    assert len(pushed) == first_count  # no duplicate pushes!
