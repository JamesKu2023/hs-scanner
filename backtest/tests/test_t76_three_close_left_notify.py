"""T-76: continuous three closes beyond the neckline must notify even when price has left the neckline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stage_tracking_followup as st


STEP = 900_000
BASE = 1797585300000  # 2026-12-18 17:15 +08


def _long_ticket():
    return dict(
        event_id="evt-t76-morpho",
        signal_id="ihs-long|binance|MORPHOUSDT|15m|2026-12-18 13:15|可入场",
        exchange="binance", symbol="MORPHOUSDT", tf="15m", step=STEP,
        side="long", pattern="ihs",
        t1=1797565500000, y1=1.454, t2=1797574500000, y2=1.449,
        tb=BASE, rs_t=1797579900000, L_ms=1797563700000,
        stop=1.4309285714285713, entry=1.443, tp1=1.466, tp2=1.4775,
        rs=1.434, rs_low=1.434, head_low=1.428,
        fib_ext={"1.0": 1.455, "1.272": 1.460712, "1.618": 1.467978, "2.0": 1.476},
        source="main_scan", notification_id="notification-test",
    )


def _bars(rows):
    out = []
    for i, (o, h, l, c) in enumerate(rows):
        out.append([BASE + i * STEP, o, h, l, c, 1000.0])
    return out


def test_long_three_close_left_is_pushed_with_sizing(monkeypatch):
    monkeypatch.setenv("HS_LTF_GATE", "0")
    # Binance spot MORPHOUSDT 15m, 17:15 through 18:30
    rows = [
        (1.440, 1.444, 1.437, 1.444),
        (1.444, 1.446, 1.440, 1.440),
        (1.440, 1.442, 1.435, 1.442),
        (1.443, 1.445, 1.441, 1.445),
        (1.445, 1.451, 1.444, 1.448),
        (1.449, 1.463, 1.449, 1.4625),
    ]
    state = {}
    cands = st.evaluate_ticket(_long_ticket(), _bars(rows), cut_ms=1797566400000, ticket_state=state)
    left = [c for c in cands if c.get("kind") == "stage_three_close_left"]
    assert left, [c.get("kind") for c in cands]
    c = left[0]
    text = c.get("text") or ""
    # PR17：该 MORPHO 快照距 fib 1.0 剩余约 16.7% < 20%，按已兑现放弃降级不主推，但仍完整记账。
    assert c.get("_push") is False
    assert c.get("already_realized_skip") is True
    assert c.get("downgrade_reason") == "already_realized_skip"
    assert "已兑现放弃" in text
    assert "只记录不推送" not in text
    assert "建议第一次入场" not in text.split("\n")[0]
    assert "连续三根收盘已在颈线外侧确认" in text
    assert "不提示追价" in text
    assert ("四档综合加仓核算" in text) or ("三档综合加仓核算" in text) or ("仓位核算" in text)
    assert "待按真实价格核算" not in text


def test_short_three_close_left_is_pushed():
    x = dict(
        event_id="evt-t76-short", signal_id="hs|binance|TESTUSDT|15m",
        exchange="binance", symbol="TESTUSDT", tf="15m", step=STEP,
        side="short", pattern="hs",
        t1=BASE - 20 * STEP, y1=100.0, t2=BASE - 10 * STEP, y2=100.0,
        tb=BASE, rs_t=BASE - 5 * STEP,
        stop=106.0, entry=100.0, tp1=94.0, rs=103.0,
        fib_ext={"1.0": 90.0, "1.272": 88.0, "1.618": 86.0},
        source="main_scan",
    )
    rows = [
        (100.2, 100.4, 99.4, 99.6),
        (99.6, 99.8, 98.0, 98.2),
        (98.2, 98.4, 97.5, 97.8),
        (97.8, 98.0, 97.0, 97.2),
    ]
    state = {}
    cands = st._evaluate_ticket_short(x, _bars(rows), cut_ms=0, ticket_state=state)
    left = [c for c in cands if c.get("kind") == "stage_three_close_left"]
    assert left, [c.get("kind") for c in cands]
    assert left[0].get("_push") is True
