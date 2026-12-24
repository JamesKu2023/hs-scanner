"""T-127: Stage tracking fib 1.0 gates align with core TP1 / target_1h (not display-only fib_ext).

Display-only fib_ext["1.0"] is anchored at the right shoulder and can sit far
closer to entry than core neckline-measured TP1 / target_1h (e.g. STRK 1h long:
entry=0.05585, tp1=0.06053, display fib_ext["1.0"]=0.05796). Stage tracking
gates (path_reached_fib10, missed_fib10_notice, space_exhausted / already_realized_skip)
must use core TP1 / target_1h symmetrically across short/long and 15m/1H/4H,
falling back to fib_ext["1.0"] only for legacy tickets missing tp1/target_1h.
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

import first_break_prep as FBP
import stage_tracking_followup as STF

CST = dt.timezone(dt.timedelta(hours=8))
STEP_MAP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _ms(h: int, m: int = 0, day: int = 24) -> int:
    return int(dt.datetime(2026, 12, day, h, m, tzinfo=CST).timestamp() * 1000)


def _strk_long_ticket(tf: str = "1h", scale: float = 1.0, **overrides) -> dict:
    step = STEP_MAP[tf]
    tb = _ms(4, 0)
    s = scale
    base = dict(
        event_id=f"evt-strk-t127-long-{tf}-{s}",
        signal_id=f"ihs-long|binance|STRKUSDT|{tf}|2026-12-23 19:00|2026-12-24 01:00",
        exchange="binance",
        symbol="STRKUSDT",
        tf=tf,
        step=step,
        side="long",
        pattern="ihs",
        t1=tb - 15 * step,
        y1=0.05585 * s,
        t2=tb - 6 * step,
        y2=0.05585 * s,
        tb=tb,
        rs_t=tb - 5 * step,
        L_ms=tb - 18 * step,
        stop=0.05292 * s,
        entry=0.05585 * s,
        tp1=0.06053 * s,
        tp2=0.06286 * s,
        rs=0.05371 * s,
        rs_low=0.05371 * s,
        head_low=0.05211 * s,
        # Display-only fib_ext["1.0"] = 0.05796*s is <50% of the way to core TP1 0.06053*s
        fib_ext={"1.0": 0.05796 * s, "1.272": 0.05912 * s, "1.618": 0.06059 * s, "2.0": 0.06221 * s},
        source="ihs_long_pending_valid_break",
        valid_until_shanghai="2026-12-25 10:00",
    )
    base.update(overrides)
    return base


def _strk_short_ticket(tf: str = "1h", scale: float = 1.0, **overrides) -> dict:
    step = STEP_MAP[tf]
    tb = _ms(4, 0)
    s = scale
    # Mirror of STRK long around 0.10*s: entry=0.04415*s, tp1=0.03947*s, display fib_ext["1.0"]=0.04204*s
    base = dict(
        event_id=f"evt-strk-t127-short-{tf}-{s}",
        signal_id=f"hs|binance|STRKUSDT|{tf}|2026-12-23 19:00|2026-12-24 01:00",
        exchange="binance",
        symbol="STRKUSDT",
        tf=tf,
        step=step,
        side="short",
        pattern="hs",
        t1=tb - 15 * step,
        y1=0.04415 * s,
        t2=tb - 6 * step,
        y2=0.04415 * s,
        tb=tb,
        rs_t=tb - 5 * step,
        L_ms=tb - 18 * step,
        stop=0.04708 * s,
        entry=0.04415 * s,
        tp1=0.03947 * s,
        tp2=0.03714 * s,
        rs=0.04629 * s,
        rs_high=0.04629 * s,
        head_high=0.04789 * s,
        fib_ext={"1.0": 0.04204 * s, "1.272": 0.04088 * s, "1.618": 0.03941 * s, "2.0": 0.03779 * s},
        source="main_scan",
        valid_until_shanghai="2026-12-25 10:00",
    )
    base.update(overrides)
    return base


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_display_fib_ext_10_does_not_prematurely_close_long_ticket(tf):
    s = 100.0 if tf == "4h" else 1.0
    x = _strk_long_ticket(tf, scale=s)
    step = STEP_MAP[tf]
    tb = x["tb"]
    # Break bar + 1 bar that tags display fib_ext["1.0"] (0.05796*s) at 0.0585*s,
    # well short of core TP1 (0.06053*s). Must NOT close as missed_fib10_notice.
    bars = [
        [tb - 5 * step, 0.0545 * s, 0.0550 * s, 0.05371 * s, 0.0548 * s, 1000.0],
        [tb, 0.0555 * s, 0.0566 * s, 0.0554 * s, 0.0564 * s, 1500.0],
        [tb + step, 0.0564 * s, 0.0585 * s, 0.0563 * s, 0.0578 * s, 1800.0],
    ]
    ts: dict = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, tb - 10 * step, ts)
    assert not ts.get("closed"), f"{tf} long must not close on display fib_ext 1.0 alone"
    assert not any(c.get("kind") == "missed_fib10_notice" for c in cands)

    # Once price genuinely tags core TP1 (0.06053*s), ticket closes with missed_fib10_notice.
    bars_hit_tp1 = bars + [
        [tb + 2 * step, 0.0578 * s, 0.0607 * s, 0.0577 * s, 0.0602 * s, 2200.0],
    ]
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands2 = STF.evaluate_ticket(x, bars_hit_tp1, tb - 10 * step, ts)
    assert ts.get("closed") is True
    assert ts.get("closed_reason") == "missed_reached_fib10"
    assert [c.get("kind") for c in cands2] == ["missed_fib10_notice"]


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_display_fib_ext_10_does_not_prematurely_close_short_ticket(tf):
    s = 100.0 if tf == "4h" else 1.0
    x = _strk_short_ticket(tf, scale=s)
    step = STEP_MAP[tf]
    tb = x["tb"]
    # Tags display fib_ext["1.0"] (0.04204*s) at 0.0415*s, well above core TP1 (0.03947*s).
    bars = [
        [tb - 5 * step, 0.0455 * s, 0.04629 * s, 0.0450 * s, 0.0452 * s, 1000.0],
        [tb, 0.0445 * s, 0.0446 * s, 0.0434 * s, 0.0436 * s, 1500.0],
        [tb + step, 0.0436 * s, 0.0437 * s, 0.0415 * s, 0.0422 * s, 1800.0],
    ]
    ts: dict = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, tb - 10 * step, ts)
    assert not ts.get("closed"), f"{tf} short must not close on display fib_ext 1.0 alone"
    assert not any(c.get("kind") == "missed_fib10_notice" for c in cands)

    # Once price genuinely tags core TP1 (0.03947*s), ticket closes with missed_fib10_notice.
    bars_hit_tp1 = bars + [
        [tb + 2 * step, 0.0422 * s, 0.0423 * s, 0.0393 * s, 0.0398 * s, 2200.0],
    ]
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands2 = STF.evaluate_ticket(x, bars_hit_tp1, tb - 10 * step, ts)
    assert ts.get("closed") is True
    assert ts.get("closed_reason") == "missed_reached_fib10"
    assert [c.get("kind") for c in cands2] == ["missed_fib10_notice"]


def test_space_exhausted_uses_core_tp1_not_display_fib_ext():
    # Close at 5.77 is <13% remaining to display fib_ext 5.796,
    # but still >60% remaining to core TP1 6.053 -> must NOT downgrade to already_realized_skip.
    s = 100.0
    x = _strk_long_ticket("15m", scale=s)
    step = STEP_MAP["15m"]
    tb = x["tb"]
    bars = [
        [tb - 5 * step, 0.0545 * s, 0.0550 * s, 0.05371 * s, 0.0548 * s, 1000.0],
        [tb, 0.0555 * s, 0.0572 * s, 0.0554 * s, 0.0571 * s, 1500.0],
        [tb + step, 0.0571 * s, 0.0576 * s, 0.0570 * s, 0.0575 * s, 1500.0],
        [tb + 2 * step, 0.0575 * s, 0.0579 * s, 0.0574 * s, 0.0577 * s, 1500.0],
    ]
    ts: dict = {}
    with mock.patch.object(STF, "format_size_block", return_value="仓位核算"):
        cands = STF.evaluate_ticket(x, bars, tb - 10 * step, ts)
    left = [c for c in cands if c.get("kind") == "stage_three_close_left"]
    assert left, [c.get("kind") for c in cands]
    assert not left[0].get("already_realized_skip")
    assert left[0].get("_push") is True


def test_legacy_ticket_without_tp1_falls_back_to_fib_ext_10():
    x = _strk_short_ticket("1h", tp1=None)
    x.pop("tp1", None)
    assert STF._core_fib10_level(x) == pytest.approx(0.04204)
    step = STEP_MAP["1h"]
    tb = x["tb"]
    bars = [
        [tb, 0.0445, 0.0446, 0.0434, 0.0436, 1500.0],
        [tb + step, 0.0436, 0.0437, 0.0419, 0.0421, 1800.0],
    ]
    assert STF.path_reached_fib10(x, bars) is True


def test_first_break_prep_fib10_prefers_target_1h_over_display_fib_alias():
    row = {
        "target_1h": 0.06053,
        "fib_1.0": 0.05796,
        "fib_ext": {"1.0": 0.05796},
    }
    assert FBP.fib10_of(row) == pytest.approx(0.06053)
