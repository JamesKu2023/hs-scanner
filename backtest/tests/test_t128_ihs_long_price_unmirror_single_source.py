"""T-128: IHS long stage candidates must unmirror numeric price fields to ticket single source of truth.

Reproduces the 2026-12-24 STRK 1h long stage_fib_1.618 incident where
evaluate_ihs_long_ticket unmirrored text strings but left mirrored (P - v)
prices (1.06987 / 1.0728 / 1.0652) on signals[0].official_entry/stop/target_1h.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from unittest import mock

import pytest

BACKTEST = Path(__file__).resolve().parents[1]
if str(BACKTEST) not in sys.path:
    sys.path.insert(0, str(BACKTEST))

import notify_router as NR
import stage_tracking_followup as STF

CST = dt.timezone(dt.timedelta(hours=8))
STEP1H = 3_600_000


def _ms(h: int, day: int = 24) -> int:
    return int(dt.datetime(2026, 12, day, h, 0, tzinfo=CST).timestamp() * 1000)


def _strk_1h_long_ticket() -> dict:
    tb = _ms(1, day=24)
    return dict(
        event_id="evt-strk-t128-long-1h",
        signal_id="ihs-long|binance|STRKUSDT|1h|2026-12-23 19:00|2026-12-24 01:00",
        exchange="binance",
        symbol="STRKUSDT",
        tf="1h",
        step=STEP1H,
        side="long",
        pattern="ihs",
        t1=_ms(19, day=23),
        y1=0.05712,
        t2=_ms(23, day=23),
        y2=0.05636,
        tb=tb,
        rs_t=_ms(0, day=24),
        L_ms=_ms(16, day=23),
        stop=0.05292392857142857,
        entry=0.05585333333333334,
        tp1=0.06052555555555556,
        tp2=0.06286166666666668,
        rs=0.05371,
        rs_low=0.05371,
        head_low=0.05211,
        fib_ext={
            "1.0": 0.05796,
            "1.272": 0.059116,
            "1.618": 0.0605865,
            "2.0": 0.06221,
        },
        source="ihs_long_pending_valid_break",
        valid_until_shanghai="2026-12-25 10:00",
        chart_spec={
            "v": 2,
            "compact": True,
            "side": "long",
            "pattern": "ihs",
            "tf": "1h",
            "display": {
                "exchange": "binance",
                "symbol": "STRKUSDT",
                "side": "long",
                "pattern": "ihs",
                "official_entry": 0.05585333333333334,
                "stop": 0.05292392857142857,
                "target_1h": 0.06052555555555556,
                "target_15h": 0.06286166666666668,
            },
        },
    )


def _short_ticket_other_symbol() -> dict:
    tb = _ms(1, day=24)
    return dict(
        event_id="evt-eth-t128-short-1h",
        signal_id="hs|binance|ETHUSDT|1h|2026-12-23 19:00|2026-12-24 01:00",
        exchange="binance",
        symbol="ETHUSDT",
        tf="1h",
        step=STEP1H,
        side="short",
        pattern="hs",
        t1=_ms(19, day=23),
        y1=3000.0,
        t2=_ms(23, day=23),
        y2=3000.0,
        tb=tb,
        rs_t=_ms(0, day=24),
        L_ms=_ms(16, day=23),
        stop=3120.0,
        entry=3000.0,
        tp1=2820.0,
        tp2=2730.0,
        rs=3080.0,
        rs_high=3080.0,
        head_high=3180.0,
        fib_ext={"1.0": 2900.0, "1.272": 2851.0, "1.618": 2788.0, "2.0": 2720.0},
        source="main_scan",
        valid_until_shanghai="2026-12-25 10:00",
        chart_spec={
            "v": 2,
            "compact": True,
            "side": "short",
            "pattern": "hs",
            "tf": "1h",
            "display": {
                "exchange": "binance",
                "symbol": "ETHUSDT",
                "side": "short",
                "pattern": "hs",
                "official_entry": 3000.0,
                "stop": 3120.0,
                "target_1h": 2820.0,
                "target_15h": 2730.0,
            },
        },
    )


def test_strk_1h_long_stage_fib_1618_prices_are_unmirrored_and_match_chart_spec():
    x = _strk_1h_long_ticket()
    tb = x["tb"]
    bars = [
        [_ms(0, day=24), 0.0540, 0.0550, 0.05371, 0.0548, 1000.0],
        [tb, 0.0550, 0.0563, 0.0549, 0.0560, 1500.0],
        [tb + STEP1H, 0.0560, 0.0566, 0.0559, 0.0564, 1500.0],
        [tb + 2 * STEP1H, 0.0564, 0.0570, 0.0563, 0.0568, 1500.0],
        [tb + 3 * STEP1H, 0.0568, 0.0610, 0.0567, 0.0608, 2500.0],  # hits fib 1.0, 1.272, 1.618
    ]
    # Simulate an already-entered ticket so stage_fib_1.618 fires.
    ts = {
        "valid_break_confirmed": True,
        "first_entry_hinted": True,
        "fib_emitted": ["1.0", "1.272"],
    }
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, tb - 5 * STEP1H, ts)
    STF.attach_stage_chart_spec(x, cands, bars=bars)

    fib1618 = [c for c in cands if c.get("kind") == "stage_fib_1.618"]
    assert fib1618, [c.get("kind") for c in cands]
    cand = fib1618[0]
    sig = cand["signals"][0]
    disp = cand["chart_spec"]["display"]

    # Must NEVER leak mirrored P - v values (~1.06987 / 1.0728 / 1.0652)
    assert sig["official_entry"] == pytest.approx(x["entry"])
    assert sig["entry"] == pytest.approx(x["entry"])
    assert sig["stop"] == pytest.approx(x["stop"])
    assert sig["official_stop"] == pytest.approx(x["stop"])
    assert sig["target_1h"] == pytest.approx(x["tp1"])
    assert sig["tp1"] == pytest.approx(x["tp1"])
    assert sig["target_15h"] == pytest.approx(x["tp2"])
    assert sig["tp2"] == pytest.approx(x["tp2"])
    assert sig["official_entry"] == pytest.approx(disp["official_entry"])
    assert sig["official_stop"] == pytest.approx(disp["stop"])
    assert sig["target_1h"] == pytest.approx(disp["target_1h"])
    assert sig["official_entry"] < 0.1
    assert sig["official_stop"] < 0.1
    assert sig["target_1h"] < 0.1

    # Rendered Telegram card must also display real STRK prices, never ~1.069/1.072/1.065.
    card_obj = NR.format_notification(cand)
    card = card_obj["text"] if isinstance(card_obj, dict) else str(card_obj)
    assert "1.069" not in card
    assert "1.072" not in card
    assert "1.065" not in card
    assert "0.05585" in card or "0.0559" in card
    assert "0.06053" in card or "0.0605" in card


def test_sequential_multi_ticket_evaluation_never_cross_contaminates_prices():
    eth = _short_ticket_other_symbol()
    strk = _strk_1h_long_ticket()
    tb = eth["tb"]
    eth_bars = [
        [_ms(0, day=24), 3050.0, 3080.0, 3030.0, 3040.0, 1000.0],
        [tb, 3010.0, 3020.0, 2980.0, 2990.0, 1500.0],
        [tb + STEP1H, 2990.0, 3000.0, 2960.0, 2970.0, 1500.0],
        [tb + 2 * STEP1H, 2970.0, 2980.0, 2750.0, 2780.0, 2500.0],
    ]
    strk_bars = [
        [_ms(0, day=24), 0.0540, 0.0550, 0.05371, 0.0548, 1000.0],
        [tb, 0.0550, 0.0563, 0.0549, 0.0560, 1500.0],
        [tb + STEP1H, 0.0560, 0.0566, 0.0559, 0.0564, 1500.0],
        [tb + 2 * STEP1H, 0.0564, 0.0610, 0.0563, 0.0608, 2500.0],
    ]
    ts_eth = {"valid_break_confirmed": True, "first_entry_hinted": True, "fib_emitted": ["1.0", "1.272"]}
    ts_strk = {"valid_break_confirmed": True, "first_entry_hinted": True, "fib_emitted": ["1.0", "1.272"]}

    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        c_eth = STF.evaluate_ticket(eth, eth_bars, tb - 5 * STEP1H, ts_eth)
        c_strk = STF.evaluate_ticket(strk, strk_bars, tb - 5 * STEP1H, ts_strk)

    STF.attach_stage_chart_spec(eth, c_eth, bars=eth_bars)
    STF.attach_stage_chart_spec(strk, c_strk, bars=strk_bars)

    e_sig = [c for c in c_eth if c.get("kind") == "stage_fib_1.618"][0]["signals"][0]
    s_sig = [c for c in c_strk if c.get("kind") == "stage_fib_1.618"][0]["signals"][0]

    assert e_sig["symbol"] == "ETHUSDT"
    assert e_sig["official_entry"] == pytest.approx(3000.0)
    assert e_sig["official_stop"] == pytest.approx(3120.0)
    assert e_sig["target_1h"] == pytest.approx(2820.0)

    assert s_sig["symbol"] == "STRKUSDT"
    assert s_sig["official_entry"] == pytest.approx(strk["entry"])
    assert s_sig["official_stop"] == pytest.approx(strk["stop"])
    assert s_sig["target_1h"] == pytest.approx(strk["tp1"])


def test_align_helper_fixes_top_level_and_signal_official_tp_if_present():
    x = _strk_1h_long_ticket()
    cand = {
        "kind": "stage_fib_1.618",
        "official_entry": 1.06987,
        "official_stop": 1.0728,
        "official_tp": 1.0652,
        "signals": [{
            "official_entry": 1.06987,
            "official_stop": 1.0728,
            "official_tp": 1.0652,
            "target_1h": 1.0652,
            "tp1": 1.0652,
        }],
    }
    STF._align_candidate_prices_to_ticket(cand, x)
    assert cand["official_entry"] == pytest.approx(x["entry"])
    assert cand["official_stop"] == pytest.approx(x["stop"])
    assert cand["official_tp"] == pytest.approx(x["tp1"])
    assert cand["signals"][0]["official_entry"] == pytest.approx(x["entry"])
    assert cand["signals"][0]["official_stop"] == pytest.approx(x["stop"])
    assert cand["signals"][0]["official_tp"] == pytest.approx(x["tp1"])
    assert cand["signals"][0]["target_1h"] == pytest.approx(x["tp1"])
