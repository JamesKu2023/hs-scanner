"""T-104: first_break_prep must not roll back closed same-shape tickets or stale breaks.

Reproduces the 2026-12-22 15:31–15:43 CST live bug: 04:15 tickets already
closed=true were re-sent as first_break_prep because terminal tickets were
skipped in row_already_valid_break(). Short and long mirrors share the same
checks. Frozen gates are not changed. Tests passing is not a profitability proof.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import notify_display_policy as NDP  # noqa: E402
import scan_health as SH  # noqa: E402

CST = ZoneInfo("Asia/Shanghai")


def _ms(y, mo, d, h, m=0) -> int:
    return int(datetime(y, mo, d, h, m, tzinfo=CST).timestamp() * 1000)


TB_0415 = _ms(2026, 12, 22, 4, 15)
TB_1015 = _ms(2026, 12, 22, 10, 15)
TB_1515 = _ms(2026, 12, 22, 15, 15)
TB_1530 = _ms(2026, 12, 22, 15, 30)
NOW_1531 = _ms(2026, 12, 22, 15, 31)
H_0415 = "2026-12-22 04:15"


def _closed_ticket(*, eid, exchange, symbol, side, tb, h_time=H_0415):
    pattern = "ihs" if side == "long" else "hs"
    sid_side = "ihs-long" if side == "long" else "hs"
    snap = {
        "event_id": eid,
        "exchange": exchange,
        "symbol": symbol,
        "tf": "15m",
        "side": side,
        "pattern": pattern,
        "tb": tb,
        "H_time": h_time,
        "signal_id": f"{sid_side}|{exchange}|{symbol}|15m|{h_time}",
        "break_bar_shanghai": datetime.fromtimestamp(tb / 1000, CST).strftime("%Y-%m-%d %H:%M"),
    }
    ticket = {
        "first_entry_hinted": True,
        "valid_break_confirmed": True,
        "closed": True,
        "closed_reason": "rs_reclaim_failed",
        "terminal_reason": "rs_reclaim_failed",
    }
    return snap, ticket


def _prep_row(*, exchange, symbol, side, tb, h_time=H_0415, **extra):
    pattern = "ihs" if side == "long" else "hs"
    sid_side = "ihs-long" if side == "long" else "hs"
    row = {
        "exchange": exchange,
        "symbol": symbol,
        "timeframe": "15m",
        "tf": "15m",
        "side": side,
        "pattern": pattern,
        "tb": tb,
        "H_time": h_time,
        "break_bar_shanghai": datetime.fromtimestamp(tb / 1000, CST).strftime("%Y-%m-%d %H:%M"),
        "signal_id": f"{sid_side}|{exchange}|{symbol}|15m|{h_time}",
        "neck": 100.0,
        "official_entry": 100.0,
        "stop": 96.0 if side == "long" else 104.0,
        "target_1h": 108.0 if side == "long" else 94.0,
        "rr": 1.5,
    }
    row.update(extra)
    return row


def _state_for(pairs):
    tickets = {}
    delivered = {}
    for eid, snap, ticket in pairs:
        delivered[eid] = snap
        tickets[eid] = ticket
    return {"tickets": tickets, "delivered_tickets": delivered, "emitted": {}}


def _isolate(tmp_path, monkeypatch, state):
    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(state_path))
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    NDP.bind_stage_state(None)
    return state_path


# ---------------------------------------------------------------------------
# a) Live bug: closed 04:15 tickets must block the same-shape first_break_prep
# ---------------------------------------------------------------------------
def test_closed_0415_same_shape_blocks_binance_okx_and_both_sides(tmp_path, monkeypatch):
    etc_snap, etc_ts = _closed_ticket(
        eid="evt-etc-0415", exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415,
    )
    shib_snap, shib_ts = _closed_ticket(
        eid="evt-shib-0415", exchange="binance", symbol="1000SHIBUSDT", side="long", tb=TB_0415,
    )
    eth_snap, eth_ts = _closed_ticket(
        eid="evt-eth-0415", exchange="okx", symbol="ETH-USDT-SWAP", side="long", tb=TB_0415,
    )
    etc_s_snap, etc_s_ts = _closed_ticket(
        eid="evt-etc-0415-short", exchange="binance", symbol="ETCUSDT", side="short", tb=TB_0415,
    )
    state = _state_for([
        ("evt-etc-0415", etc_snap, etc_ts),
        ("evt-shib-0415", shib_snap, shib_ts),
        ("evt-eth-0415", eth_snap, eth_ts),
        ("evt-etc-0415-short", etc_s_snap, etc_s_ts),
    ])
    _isolate(tmp_path, monkeypatch, state)

    etc = _prep_row(exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415)
    shib = _prep_row(exchange="binance", symbol="1000SHIBUSDT", side="long", tb=TB_0415)
    shib_okx = _prep_row(exchange="okx", symbol="SHIB-USDT-SWAP", side="long", tb=TB_0415)
    eth = _prep_row(exchange="okx", symbol="ETH-USDT-SWAP", side="long", tb=TB_0415)
    etc_short = _prep_row(exchange="binance", symbol="ETCUSDT", side="short", tb=TB_0415)
    eth_short = _prep_row(exchange="okx", symbol="ETH-USDT-SWAP", side="short", tb=TB_0415)

    assert NDP.row_already_valid_break(etc, state) is True
    assert NDP.row_already_valid_break(shib, state) is True
    assert NDP.row_already_valid_break(eth, state) is True
    # Cross-exchange peer of the closed Binance 1000SHIB ticket is the same shape.
    assert NDP.row_already_valid_break(shib_okx, state) is True
    assert NDP.row_already_valid_break(etc_short, state) is True
    # Short ETH has no closed short ticket in this fixture.
    assert NDP.row_already_valid_break(eth_short, state) is False

    # Same H_time without a comparable tb still counts as the same closed shape.
    etc_h_only = dict(etc)
    etc_h_only.pop("tb", None)
    etc_h_only.pop("break_bar_shanghai", None)
    assert NDP.row_already_valid_break(etc_h_only, state) is True

    # Terminal unconfirmed same shape is still blocked.
    bare_state = _state_for([
        ("evt-etc-bare", etc_snap, {"closed": True, "terminal_reason": "expired"}),
    ])
    assert NDP.row_already_valid_break(etc, bare_state) is True


def test_closed_0415_does_not_block_later_new_shape_on_same_coin(tmp_path, monkeypatch):
    snap, ticket = _closed_ticket(
        eid="evt-etc-0415", exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415,
    )
    snap_s, ticket_s = _closed_ticket(
        eid="evt-etc-0415-short", exchange="binance", symbol="ETCUSDT", side="short", tb=TB_0415,
    )
    state = _state_for([
        ("evt-etc-0415", snap, ticket),
        ("evt-etc-0415-short", snap_s, ticket_s),
    ])
    _isolate(tmp_path, monkeypatch, state)

    later_long = _prep_row(
        exchange="binance", symbol="ETCUSDT", side="long", tb=TB_1015, h_time="2026-12-22 10:15",
    )
    later_short = _prep_row(
        exchange="binance", symbol="ETCUSDT", side="short", tb=TB_1530, h_time="2026-12-22 15:30",
    )
    assert NDP.row_already_valid_break(later_long, state) is False
    assert NDP.row_already_valid_break(later_short, state) is False

    # Missing timestamps cannot confirm the same shape, so a new ticket is not blocked.
    bare = {
        "exchange": "binance", "symbol": "ETCUSDT", "timeframe": "15m",
        "side": "long", "pattern": "ihs",
        "signal_id": "ihs-long|binance|ETCUSDT|15m",
    }
    snap_no_tb = dict(snap)
    snap_no_tb.pop("tb", None)
    snap_no_tb.pop("H_time", None)
    snap_no_tb.pop("break_bar_shanghai", None)
    loose = _state_for([("evt-etc-0415", snap_no_tb, ticket)])
    assert NDP.row_already_valid_break(bare, loose) is False


# ---------------------------------------------------------------------------
# c) Freshness: empty state still cannot resend an 11-hour-old 04:15 break
# ---------------------------------------------------------------------------
def test_stale_first_break_prep_freshness_window_both_sides(monkeypatch):
    monkeypatch.delenv("HS_FIRST_BREAK_PREP_MAX_AGE_SEC", raising=False)
    stale_long = _prep_row(exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415)
    stale_short = _prep_row(exchange="okx", symbol="ETH-USDT-SWAP", side="short", tb=TB_0415)
    fresh_long = _prep_row(
        exchange="binance", symbol="ETCUSDT", side="long", tb=TB_1515, h_time="2026-12-22 14:00",
    )
    fresh_short = _prep_row(
        exchange="okx", symbol="ETH-USDT-SWAP", side="short", tb=TB_1515, h_time="2026-12-22 14:00",
    )
    assert NDP.is_first_break_prep_stale(stale_long, now_ms=NOW_1531) is True
    assert NDP.is_first_break_prep_stale(stale_short, now_ms=NOW_1531) is True
    assert NDP.is_first_break_prep_stale(fresh_long, now_ms=NOW_1531) is False
    assert NDP.is_first_break_prep_stale(fresh_short, now_ms=NOW_1531) is False
    # 15:15 evaluated at 15:31 is 16 minutes, inside the 45-minute window.
    assert (NOW_1531 - TB_1515) == 16 * 60 * 1000
    # Exact 45-minute boundary is still fresh; one millisecond past is stale.
    assert NDP.is_first_break_prep_stale(fresh_long, now_ms=TB_1515 + 45 * 60 * 1000) is False
    assert NDP.is_first_break_prep_stale(fresh_long, now_ms=TB_1515 + 45 * 60 * 1000 + 1) is True

    shanghai_only = {
        "exchange": "binance", "symbol": "DOGEUSDT", "timeframe": "15m", "side": "long",
        "pattern": "ihs", "break_bar_shanghai": "2026-12-22 04:15",
    }
    assert NDP.is_first_break_prep_stale(shanghai_only, now_ms=NOW_1531) is True
    monkeypatch.setenv("HS_FIRST_BREAK_PREP_MAX_AGE_SEC", "600")
    assert NDP.is_first_break_prep_stale(fresh_long, now_ms=NOW_1531) is True
    # Historical fixtures without a break stamp stay on the original send path.
    assert NDP.is_first_break_prep_stale(
        {"exchange": "binance", "symbol": "AAAUSDT", "timeframe": "15m", "side": "short"},
        now_ms=NOW_1531,
    ) is False


# ---------------------------------------------------------------------------
# d) scan_runner prep entry must actually suppress the webhook
# ---------------------------------------------------------------------------
def test_scan_runner_blocks_closed_same_shape_and_stale_prep_zero_post(tmp_path, monkeypatch):
    import scan_runner as SR

    snap, ticket = _closed_ticket(
        eid="evt-etc-0415", exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415,
    )
    snap_s, ticket_s = _closed_ticket(
        eid="evt-eth-0415-short", exchange="okx", symbol="ETH-USDT-SWAP", side="short", tb=TB_0415,
    )
    state = _state_for([
        ("evt-etc-0415", snap, ticket),
        ("evt-eth-0415-short", snap_s, ticket_s),
    ])
    _isolate(tmp_path, monkeypatch, state)
    posts = []
    logs = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))

    closed_long = _prep_row(exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415)
    closed_short = _prep_row(exchange="okx", symbol="ETH-USDT-SWAP", side="short", tb=TB_0415)
    assert SR._post_15m_first_break_prep([closed_long], log=logs.append, now_ms=NOW_1531) is True
    assert SR._post_15m_first_break_prep([closed_short], log=logs.append, now_ms=NOW_1531) is True
    assert posts == []

    # Empty / reset state: 15:31 must still refuse the 04:15 prep as stale.
    empty = {"tickets": {}, "delivered_tickets": {}, "emitted": {}}
    _isolate(tmp_path, monkeypatch, empty)
    stale_long = _prep_row(exchange="binance", symbol="ETCUSDT", side="long", tb=TB_0415)
    stale_short = _prep_row(exchange="binance", symbol="1000SHIBUSDT", side="short", tb=TB_0415)
    logs.clear()
    assert SR._post_15m_first_break_prep([stale_long, stale_short], log=logs.append, now_ms=NOW_1531) is True
    assert posts == []
    assert any("stale_first_break_prep" in str(m) for m in logs)

    # 15:15 break evaluated at 15:31 still sends, both sides.
    fresh_long = _prep_row(
        exchange="binance", symbol="AAAUSDT", side="long", tb=TB_1515, h_time="2026-12-22 14:00",
    )
    fresh_short = _prep_row(
        exchange="binance", symbol="BBBUSDT", side="short", tb=TB_1515, h_time="2026-12-22 14:00",
    )
    assert SR._post_15m_first_break_prep([fresh_long], log=logs.append, now_ms=NOW_1531) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"
    posts.clear()
    assert SR._post_15m_first_break_prep([fresh_short], log=logs.append, now_ms=NOW_1531) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"

    # Later new shape on the closed ETC coin is not suppressed by the old ticket.
    later = _prep_row(
        exchange="binance", symbol="ETCUSDT", side="long", tb=TB_1515, h_time="2026-12-22 14:00",
    )
    _isolate(tmp_path, monkeypatch, state)
    posts.clear()
    assert NDP.row_already_valid_break(later, state) is False
    assert SR._post_15m_first_break_prep([later], log=logs.append, now_ms=NOW_1531) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"


def test_t102_terminal_new_shape_guard_still_holds(tmp_path, monkeypatch):
    """Keep the PR17 contract: a closed old ticket must not block a later new shape."""
    old_tb = 1_700_000_000_000
    new_tb = old_tb + 6 * 3600 * 1000
    state = {
        "tickets": {
            "evt-old-doge": {
                "first_entry_hinted": True, "valid_break_confirmed": True,
                "closed": True, "terminal_reason": "missed_reached_fib10",
            },
        },
        "delivered_tickets": {
            "evt-old-doge": {
                "event_id": "evt-old-doge", "exchange": "binance", "symbol": "DOGEUSDT",
                "tf": "15m", "side": "long", "pattern": "ihs", "tb": old_tb,
                "signal_id": "ihs-long|binance|DOGEUSDT|15m",
            },
        },
        "emitted": {},
    }
    _isolate(tmp_path, monkeypatch, state)
    new_doge = {
        "exchange": "binance", "symbol": "DOGEUSDT", "timeframe": "15m",
        "pattern": "ihs", "signal_id": "ihs-long|binance|DOGEUSDT|15m",
        "tb": new_tb, "neck": 0.12, "official_entry": 0.12, "stop": 0.11, "target_1h": 0.14, "rr": 1.5,
    }
    same_doge = dict(new_doge, tb=old_tb)
    assert NDP.row_already_valid_break(new_doge, state) is False
    assert NDP.row_already_valid_break(same_doge, state) is True


def test_frozen_redlines_untouched():
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert float(__import__("same_hr_ls").RR_MIN) == 1.0
