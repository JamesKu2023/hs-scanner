"""PR #17: cluster labels, quality-over-neck sort, already-realized downgrade, unit-diff prices.

三栋 2026-12-22 11:53（t790u）与 12:04（t792u）。Short and long mirrors share the same checks.
Frozen gates (official stop, RR_MIN=1.0, angle, sizing, five-wave annotate-only) are not changed.
Tests passing is not a profitability proof.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cross_exchange_merge as CEM  # noqa: E402
import neck_proximity_action as NPA  # noqa: E402
import notify_display_policy as NDP  # noqa: E402
import scan_health as SH  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402

STEP = 900_000
BASE = 1_800_000_000_000
PIVOT = 200.0


def _bar(t, o, h, l, c, v=1000.0):
    return [t, float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, p=PIVOT):
    return [b[0], p - b[1], p - b[3], p - b[2], p - b[4], b[5]]


def _short_ticket(**over):
    d = dict(
        event_id="evt-t102-s",
        signal_id="hs|binance|TESTUSDT|15m",
        exchange="binance",
        symbol="TESTUSDT",
        tf="15m",
        step=STEP,
        side="short",
        pattern="hs",
        t1=BASE - 20 * STEP,
        y1=100.0,
        t2=BASE - 10 * STEP,
        y2=100.0,
        tb=BASE,
        rs_t=BASE - 5 * STEP,
        rs=103.0,
        stop=106.0,
        entry=100.0,
        tp1=94.0,
        tp2=90.0,
        delivered_ms=BASE,
        fib_ext={"1.0": 90.0, "1.272": 88.0, "1.618": 86.0},
        _disable_ltf_extreme_fetch=True,
        row={},
    )
    d.update(over)
    return d


def _long_ticket(**over):
    s = _short_ticket()
    d = dict(
        s,
        event_id="evt-t102-l",
        signal_id="ihs-long|binance|TESTUSDT|15m",
        side="long",
        pattern="ihs",
        y1=PIVOT - 100.0,
        y2=PIVOT - 100.0,
        rs=PIVOT - 103.0,
        rs_low=PIVOT - 103.0,
        stop=PIVOT - 106.0,
        entry=PIVOT - 100.0,
        tp1=PIVOT - 94.0,
        tp2=PIVOT - 90.0,
        head_low=PIVOT - 108.0,
        fib_ext={"1.0": PIVOT - 90.0, "1.272": PIVOT - 88.0, "1.618": PIVOT - 86.0},
    )
    d.update(over)
    return d


def _confirm_bars_short(closes):
    """tb break then three confirming closes. `closes` are the four post-break closes."""
    rows = [
        _bar(BASE - 2 * STEP, 102.0, 104.0, 101.0, 102.5),
        _bar(BASE - 1 * STEP, 102.5, 102.6, 100.2, 100.4),
        _bar(BASE + 0 * STEP, 100.4, 100.5, closes[0] - 0.2, closes[0]),
        _bar(BASE + 1 * STEP, closes[0], closes[0] + 0.1, closes[1] - 0.2, closes[1]),
        _bar(BASE + 2 * STEP, closes[1], closes[1] + 0.1, closes[2] - 0.2, closes[2]),
        _bar(BASE + 3 * STEP, closes[2], closes[2] + 0.1, closes[3] - 0.2, closes[3]),
    ]
    return rows


def _ledger(tmp_path, monkeypatch):
    path = tmp_path / "display_review_ledger.json"
    monkeypatch.setenv("HS_DISPLAY_REVIEW_LEDGER", str(path))
    return path


# ---------------------------------------------------------------------------
# 1. Cluster labels
# ---------------------------------------------------------------------------
def test_cluster_labels_two_same_side_alts_short_and_long(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    now = 1_800_000_000_000
    shorts = [
        {"symbol": "SOLUSDT", "exchange": "binance", "side": "short", "tf": "15m",
         "htf_supports_short": False, "text": "SOL 做空", "confirm_close_ms": now},
        {"symbol": "AVAXUSDT", "exchange": "binance", "side": "short", "tf": "1h",
         "htf_supports_short": False, "text": "AVAX 做空", "confirm_close_ms": now},
    ]
    out_s = NDP.prepare_push_batch(shorts, now_ms=now, path=path)
    for row in out_s:
        assert "同批相关簇" in row["text"]
        assert "本批 2 个同向山寨" in row["text"]
        assert "SOL" in row["text"] and "AVAX" in row["text"]
        assert "逆大盘" in row["text"]
        assert "逆风期同批相关簇全组最多只选 1 笔，封顶逆风黄牌 4%（双所账户总净值，减半档）" in row["text"]
    longs = [
        {"symbol": "SOLUSDT", "exchange": "binance", "side": "long", "pattern": "ihs",
         "signal_id": "ihs-long|binance|SOLUSDT|15m", "tf": "4h",
         "htf_supports_long": True, "text": "SOL 倒头肩做多", "confirm_close_ms": now},
        {"symbol": "DOGEUSDT", "exchange": "binance", "side": "long", "pattern": "ihs",
         "signal_id": "ihs-long|binance|DOGEUSDT|15m", "tf": "15m",
         "htf_supports_long": True, "text": "DOGE 倒头肩做多", "confirm_close_ms": now},
    ]
    out_l = NDP.prepare_push_batch(longs, now_ms=now, path=path)
    for row in out_l:
        assert "同批相关簇" in row["text"]
        assert "顺大盘" in row["text"]
        assert "封顶逆风黄牌 4%" in row["text"]
    ledger = json.loads(path.read_text(encoding="utf-8"))
    kinds = [e.get("kind") for e in ledger.get("events") or []]
    assert kinds.count("cluster_related") >= 4


def test_cluster_not_marked_for_single_alt_or_btc_eth(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    now = 1_800_000_000_000
    one = NDP.prepare_push_batch(
        [{"symbol": "SOLUSDT", "side": "short", "text": "SOL", "confirm_close_ms": now}],
        now_ms=now, path=path,
    )
    assert "同批相关簇" not in one[0]["text"]
    majors = NDP.prepare_push_batch(
        [
            {"symbol": "BTCUSDT", "side": "short", "text": "BTC", "confirm_close_ms": now},
            {"symbol": "ETHUSDT", "side": "short", "text": "ETH", "confirm_close_ms": now},
        ],
        now_ms=now, path=path,
    )
    assert all("同批相关簇" not in r["text"] for r in majors)
    mixed = NDP.prepare_push_batch(
        [
            {"symbol": "BTCUSDT", "side": "short", "text": "BTC", "confirm_close_ms": now},
            {"symbol": "SOLUSDT", "side": "short", "text": "SOL", "confirm_close_ms": now},
        ],
        now_ms=now, path=path,
    )
    assert all("同批相关簇" not in r["text"] for r in mixed)


def test_cluster_unknown_market_when_btc_fields_missing(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    now = 1_800_000_000_000
    rows = NDP.prepare_push_batch(
        [
            {"symbol": "SOLUSDT", "side": "short", "text": "SOL", "confirm_close_ms": now},
            {"symbol": "LINKUSDT", "side": "short", "text": "LINK", "confirm_close_ms": now},
        ],
        now_ms=now, path=path,
    )
    assert all("大盘方向未明" in r["text"] for r in rows)


# ---------------------------------------------------------------------------
# 2. Weak pattern caution + quality-over-neck sort
# ---------------------------------------------------------------------------
def test_weak_pattern_forces_caution_even_when_neck_ok_short_and_long():
    bars_s = _confirm_bars_short([99.8, 99.7, 99.8, 99.85])
    xs = _short_ticket(row={"pattern_quality_tier": "一般"}, pattern_quality_tier="一般")
    xl = _long_ticket(row={"pattern_quality_tier": "一般"}, pattern_quality_tier="一般")
    cs = STF.evaluate_ticket(xs, bars_s, BASE - STEP, {})
    cl = STF.evaluate_ticket(xl, [_flip_bar(b) for b in bars_s], BASE - STEP, {})
    hint_s = [c for c in cs if c.get("kind") == "stage_first_entry_hint"]
    hint_l = [c for c in cl if c.get("kind") == "stage_first_entry_hint"]
    assert hint_s and hint_s[0].get("_push") is True
    assert hint_l and hint_l[0].get("_push") is True
    assert "贴颈可入" in hint_s[0]["text"]
    assert "弱形慎试" in hint_s[0]["text"]
    assert "贴颈可入" in hint_l[0]["text"]
    assert "弱形慎试" in hint_l[0]["text"]


def test_batch_sort_quality_beats_neck_proximity_short_and_long():
    strong_left = {
        "symbol": "SOLUSDT", "side": "short", "pattern_quality_tier": "优质",
        "neck_action": "left", "score100": 80, "text": "已离开，不追市价",
    }
    weak_neck = {
        "symbol": "AVAXUSDT", "side": "short", "pattern_quality_tier": "一般",
        "neck_action": "neck_ok", "score100": 90, "text": "贴颈可入",
    }
    ordered = NDP.sort_batch([weak_neck, strong_left])
    assert [r["symbol"] for r in ordered] == ["SOLUSDT", "AVAXUSDT"]
    strong_left_l = dict(strong_left, side="long", pattern="ihs", symbol="SOLUSDT")
    weak_neck_l = dict(weak_neck, side="long", pattern="ihs", symbol="AVAXUSDT")
    ordered_l = NDP.sort_batch([weak_neck_l, strong_left_l])
    assert [r["symbol"] for r in ordered_l] == ["SOLUSDT", "AVAXUSDT"]


# ---------------------------------------------------------------------------
# 3. Already realized skip
# ---------------------------------------------------------------------------
def test_space_exhausted_copy_is_already_realized_and_classify_order_unchanged():
    assert NPA.classify_break_action(price=91.0, entry=100.0, stop=104.0, fib10=90.0) == "space_exhausted"
    # still judged before neck proximity
    # Near the neck AND remaining space <20%: space_exhausted still wins.
    assert NPA.near_official_entry(99.9, 100.0, 104.0) is True
    assert NPA.classify_break_action(price=99.9, entry=100.0, stop=104.0, fib10=99.88) == "space_exhausted"
    line = NPA.action_first_line(
        action="space_exhausted", side="short", entry=100, stop=104, price=91, tf="15m", wind="顺风",
    )
    assert "已兑现放弃" in line
    assert "空间近尽" not in line
    long_line = NPA.action_first_line(
        action="space_exhausted", side="long", entry=100, stop=96, price=109, tf="1h", wind="逆风",
    )
    assert "已兑现放弃" in long_line


def test_already_realized_downgrades_webhook_but_keeps_ledger_short_and_long(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    # remaining to fib 90 from 91 is 1 / 10 = 10% < 20%; still above fib so not silent-void
    bars_s = _confirm_bars_short([95.1, 95.0, 94.8, 94.7])
    ts_s, ts_l = {}, {}
    cs = STF.evaluate_ticket(_short_ticket(), bars_s, BASE - STEP, ts_s)
    cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], BASE - STEP, ts_l)
    left_s = [c for c in cs if c.get("kind") == "stage_three_close_left"]
    left_l = [c for c in cl if c.get("kind") == "stage_three_close_left"]
    assert left_s, [c.get("kind") for c in cs]
    assert left_l, [c.get("kind") for c in cl]
    assert left_s[0].get("_push") is False
    assert left_l[0].get("_push") is False
    assert left_s[0].get("already_realized_skip") is True
    assert left_l[0].get("already_realized_skip") is True
    assert left_s[0].get("downgrade_reason") == "already_realized_skip"
    assert "已兑现放弃" in left_s[0]["text"]
    assert "已兑现放弃" in left_l[0]["text"]
    assert "空间近尽" not in left_s[0]["text"]
    ledger = json.loads(path.read_text(encoding="utf-8"))
    realized = [e for e in ledger.get("events") or [] if e.get("kind") == "already_realized_skip"]
    assert len(realized) >= 2
    assert all(e.get("downgrade_reason") == "already_realized_skip" for e in realized)
    assert all("已兑现放弃" in str(e.get("downgrade_reason_cn") or e.get("text") or "") for e in realized)


# ---------------------------------------------------------------------------
# 4. Cross-exchange unit difference
# ---------------------------------------------------------------------------
def test_unit_diff_1000shib_and_pepe_lists_both_venues_and_keeps_tiny_decimals():
    bn = {
        "exchange": "binance", "symbol": "1000SHIBUSDT", "timeframe": "15m", "side": "short",
        "break_vol_ratio": 1.8, "current": 0.00751, "entry": 0.00751, "official_entry": 0.00751,
        "stop": 0.00790, "tp1": 0.00710, "target_1h": 0.00710,
    }
    ok = {
        "exchange": "okx", "symbol": "SHIB-USDT-SWAP", "timeframe": "15m", "side": "short",
        "break_vol_ratio": 1.2, "current": 0.00000751, "entry": 0.00000751, "official_entry": 0.00000751,
        "stop": 0.00000790, "tp1": 0.00000710, "target_1h": 0.00000710,
    }
    merged = CEM.merge_same_coin([bn, ok])
    assert len(merged) == 1
    blob = "\n".join(merged[0]["cross_exchange_lines"])
    assert "计价单位差异" in blob
    assert "1000" in blob
    assert "币安" in blob and "欧易" in blob
    assert "官方入场" in blob and "官方止损" in blob and "TP1" in blob
    assert "0.00000751" in blob
    assert "官方止损 0.0000079" in blob
    assert "TP1 0.0000071" in blob
    assert CEM.fmt_px(0.00000751) == "0.00000751"
    assert CEM.fmt_px(0.00000751) != "0.0000"
    pepe_bn = dict(bn, symbol="1000PEPEUSDT", current=0.01234, entry=0.01234, official_entry=0.01234,
                   stop=0.01300, tp1=0.01100, target_1h=0.01100)
    pepe_ok = dict(ok, symbol="PEPE-USDT-SWAP", current=0.00001234, entry=0.00001234,
                   official_entry=0.00001234, stop=0.00001300, tp1=0.00001100, target_1h=0.00001100)
    merged_p = CEM.merge_same_coin([pepe_bn, pepe_ok])
    blob_p = "\n".join(merged_p[0]["cross_exchange_lines"])
    assert "计价单位差异" in blob_p
    assert "0.00001234" in blob_p
    # long mirror
    merged_l = CEM.merge_same_coin([dict(bn, side="long"), dict(ok, side="long")])
    assert "计价单位差异" in "\n".join(merged_l[0]["cross_exchange_lines"])


def test_same_unit_merge_keeps_compact_comparison_line():
    bn = {"exchange": "binance", "symbol": "VVVUSDT", "timeframe": "15m", "side": "short",
          "break_vol_ratio": 1.2, "current": 3.8, "entry": 3.9, "stop": 4.1}
    ok = {"exchange": "okx", "symbol": "VVV-USDT-SWAP", "timeframe": "15m", "side": "short",
          "break_vol_ratio": 2.4, "current": 3.81, "entry": 3.91, "stop": 4.11}
    merged = CEM.merge_same_coin([bn, ok])
    assert len(merged) == 1
    line = merged[0]["cross_exchange_lines"][0]
    assert line.startswith("对照 ")
    assert "计价单位差异" not in line
    assert merged[0].get("cross_exchange_unit_diff") is not True


# ---------------------------------------------------------------------------
# 5. first_break_prep must not roll back after valid-break confirmation
# ---------------------------------------------------------------------------
def test_first_break_prep_skipped_after_valid_break_confirmed(tmp_path, monkeypatch):
    import scan_runner as SR

    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(state_path))
    eid = "evt-doge-confirmed"
    state_path.write_text(json.dumps({
        "tickets": {eid: {"first_entry_hinted": True, "valid_break_confirmed": True}},
        "delivered_tickets": {eid: {
            "event_id": eid, "exchange": "binance", "symbol": "DOGEUSDT",
            "tf": "15m", "side": "long", "pattern": "ihs",
            "signal_id": "ihs-long|binance|DOGEUSDT|15m",
        }},
        "emitted": {},
    }), encoding="utf-8")
    posts = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))
    row = {
        "exchange": "binance", "symbol": "DOGEUSDT", "timeframe": "15m", "side": "long",
        "pattern": "ihs", "signal_id": "ihs-long|binance|DOGEUSDT|15m",
        "neck": 0.12, "official_entry": 0.12, "stop": 0.11, "target_1h": 0.14, "rr": 1.5,
    }
    assert NDP.row_already_valid_break(row) is True
    assert SR._post_15m_first_break_prep([row]) is True
    assert posts == []
    # unconfirmed ticket still sends
    fresh = dict(row, symbol="AAAUSDT", signal_id="hs|binance|AAAUSDT|15m", side="short", pattern="hs")
    assert SR._post_15m_first_break_prep([fresh]) is True
    assert posts and posts[0].get("kind") == "first_break_prep"


def _stage_cand(*, symbol, side, exchange="binance", text=None, **extra):
    sid_side = "ihs-long" if side == "long" else "hs"
    cand = {
        "kind": "stage_first_entry_hint",
        "text": text or (f"{symbol} {'倒头肩做多' if side == 'long' else '头肩顶做空'}"),
        "signals": [{
            "symbol": symbol,
            "exchange": exchange,
            "timeframe": extra.pop("tf", "15m"),
            "side": side,
            "pattern": "ihs" if side == "long" else "hs",
            "signal_id": f"stage_first_entry_hint|{sid_side}|{exchange}|{symbol}|15m",
            "text": text or "",
        }],
    }
    cand.update(extra)
    return cand


def test_stage_candidate_long_side_from_signals0_not_mixed_into_short_cluster(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    now = 1_800_000_000_000
    rows = [
        _stage_cand(symbol="SOLUSDT", side="long"),
        _stage_cand(symbol="DOGEUSDT", side="long"),
        _stage_cand(symbol="AVAXUSDT", side="short"),
    ]
    for row in rows:
        assert "side" not in row
        assert row["signals"][0]["side"] in ("long", "short")
        assert NDP.side_of(row) == row["signals"][0]["side"]
    out = NDP.prepare_push_batch(rows, now_ms=now, path=path)
    longs = [r for r in out if NDP.side_of(r) == "long"]
    shorts = [r for r in out if NDP.side_of(r) == "short"]
    assert len(longs) == 2 and len(shorts) == 1
    for r in longs:
        assert "同批相关簇" in r["text"]
        assert "方向 做多" in r["text"]
        assert "SOL" in r["text"] and "DOGE" in r["text"]
        assert "AVAX" not in r["text"]
        assert "本批 2 个同向山寨" in r["text"]
    assert "同批相关簇" not in shorts[0]["text"]


def test_stage_merge_cross_exchange_wakes_fills_real_unit_diff_prices(tmp_path):
    state = {"emitted": {}, "delivered_tickets": {}, "tickets": {}}
    bn_path = tmp_path / "bn.json"
    ok_path = tmp_path / "ok.json"
    bn_cand = {
        "kind": "stage_first_entry_hint",
        "text": "binance 1000SHIBUSDT 15m 头肩顶做空 · 有效突破确认通知。官方入场 0.00751，官方止损 0.00790，止盈 TP1 0.00710。",
        "signals": [{
            "exchange": "binance", "symbol": "1000SHIBUSDT", "timeframe": "15m",
            "side": "short", "signal_id": "stage_first_entry_hint|hs|binance|1000SHIBUSDT|15m",
            "source_event_id": "evt-shib-bn",
            "text": "binance 1000SHIBUSDT 官方入场 0.00751 官方止损 0.00790 TP1 0.00710",
        }],
    }
    ok_cand = {
        "kind": "stage_first_entry_hint",
        "text": "okx SHIB-USDT-SWAP 15m 头肩顶做空 · 有效突破确认通知。官方入场 0.00000751，官方止损 0.00000790，止盈 TP1 0.00000710。",
        "signals": [{
            "exchange": "okx", "symbol": "SHIB-USDT-SWAP", "timeframe": "15m",
            "side": "short", "signal_id": "stage_first_entry_hint|hs|okx|SHIB-USDT-SWAP|15m",
            "source_event_id": "evt-shib-ok",
            "text": "okx SHIB-USDT-SWAP 官方入场 0.00000751 官方止损 0.00000790 TP1 0.00000710",
        }],
    }
    bn_path.write_text(json.dumps(bn_cand, ensure_ascii=False), encoding="utf-8")
    ok_path.write_text(json.dumps(ok_cand, ensure_ascii=False), encoding="utf-8")
    state["delivered_tickets"] = {
        "evt-shib-bn": {
            "exchange": "binance", "symbol": "1000SHIBUSDT", "tf": "15m", "side": "short",
            "entry": 0.00751, "stop": 0.00790, "tp1": 0.00710,
        },
        "evt-shib-ok": {
            "exchange": "okx", "symbol": "SHIB-USDT-SWAP", "tf": "15m", "side": "short",
            "entry": 0.00000751, "stop": 0.00000790, "tp1": 0.00000710,
        },
    }
    state["emitted"] = {
        "k-bn": {"path": str(bn_path), "exchange": "binance", "symbol": "1000SHIBUSDT", "tf": "15m",
                 "kind": "stage_first_entry_hint", "push": True},
        "k-ok": {"path": str(ok_path), "exchange": "okx", "symbol": "SHIB-USDT-SWAP", "tf": "15m",
                 "kind": "stage_first_entry_hint", "push": True},
    }
    keep = STF._merge_cross_exchange_wakes(state, ["k-bn", "k-ok"])
    assert len(keep) == 1
    primary = json.loads(Path(state["emitted"][keep[0]]["path"]).read_text(encoding="utf-8"))
    text = primary.get("text") or ""
    assert "计价单位差异" in text
    assert "1000" in text
    assert "官方入场 —" not in text
    assert "官方止损 —" not in text
    assert "TP1 —" not in text
    assert "0.00751" in text
    assert "0.00000751" in text
    assert "0.0000079" in text or "0.00000790" in text
    assert "0.0000071" in text or "0.00000710" in text


def test_display_review_persists_in_stage_state_across_runner_reload(tmp_path, monkeypatch):
    ledger = tmp_path / "aux_ledger.json"
    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setenv("HS_DISPLAY_REVIEW_LEDGER", str(ledger))
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(state_path))
    now = 1_800_000_000_000
    state = {"emitted": {}, "tickets": {}, "delivered_tickets": {}}
    NDP.bind_stage_state(state)
    first = NDP.prepare_push_batch(
        [_stage_cand(symbol="SOLUSDT", side="short", text="SOL 做空")],
        now_ms=now, path=ledger, state=state,
    )
    assert "同批相关簇" not in first[0]["text"]
    NDP.record_already_realized({
        "kind": "stage_three_close_left",
        "symbol": "SOLUSDT",
        "exchange": "binance",
        "side": "short",
        "text": "已兑现放弃",
        "signals": [{"symbol": "SOLUSDT", "side": "short"}],
    }, path=ledger, state=state)
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    # Simulate a new runner: drop in-memory bind and auxiliary ledger, reload persisted state.
    NDP.bind_stage_state(None)
    if ledger.exists():
        ledger.unlink()
    reloaded = json.loads(state_path.read_text(encoding="utf-8"))
    assert reloaded.get("display_review", {}).get("recent_signals")
    assert any(e.get("kind") == "already_realized_skip" for e in reloaded.get("display_review", {}).get("events") or [])
    NDP.bind_stage_state(reloaded)
    second = NDP.prepare_push_batch(
        [_stage_cand(symbol="AVAXUSDT", side="short", text="AVAX 做空")],
        now_ms=now + 60_000, path=ledger, state=reloaded,
    )
    assert "同批相关簇" in second[0]["text"]
    assert "SOL" in second[0]["text"] and "AVAX" in second[0]["text"]
    assert "方向 做空" in second[0]["text"]


def test_first_break_prep_guard_ignores_terminal_old_ticket_and_blocks_active_both_sides(tmp_path, monkeypatch):
    import scan_runner as SR

    state_path = tmp_path / "stage_tracking_followup_state.json"
    monkeypatch.setenv("HS_STAGE_TRACKING_STATE", str(state_path))
    # Keep the 6h new-shape gap, but pin the live prep bar inside the 45m freshness window.
    new_tb = int(__import__("time").time() * 1000) - 10 * 60 * 1000
    old_tb = new_tb - 6 * 3600 * 1000
    state_path.write_text(json.dumps({
        "tickets": {
            "evt-old-doge": {
                "first_entry_hinted": True, "valid_break_confirmed": True,
                "closed": True, "terminal_reason": "missed_reached_fib10",
            },
            "evt-live-short": {"first_entry_hinted": True, "valid_break_confirmed": True},
            "evt-live-long": {"first_entry_hinted": True, "valid_break_confirmed": True},
        },
        "delivered_tickets": {
            "evt-old-doge": {
                "event_id": "evt-old-doge", "exchange": "binance", "symbol": "DOGEUSDT",
                "tf": "15m", "side": "long", "pattern": "ihs", "tb": old_tb,
                "signal_id": "ihs-long|binance|DOGEUSDT|15m",
            },
            "evt-live-short": {
                "event_id": "evt-live-short", "exchange": "binance", "symbol": "SOLUSDT",
                "tf": "15m", "side": "short", "pattern": "hs", "tb": new_tb,
            },
            "evt-live-long": {
                "event_id": "evt-live-long", "exchange": "binance", "symbol": "LINKUSDT",
                "tf": "15m", "pattern": "ihs", "tb": new_tb,
                "signal_id": "ihs-long|binance|LINKUSDT|15m",
            },
        },
        "emitted": {},
    }), encoding="utf-8")
    posts = []
    monkeypatch.setattr(SR, "post_webhook", lambda payload, styles=None: posts.append(payload) or (200, "bearer", "ok"))

    new_doge = {
        "exchange": "binance", "symbol": "DOGEUSDT", "timeframe": "15m",
        "pattern": "ihs", "signal_id": "ihs-long|binance|DOGEUSDT|15m",
        "tb": new_tb, "neck": 0.12, "official_entry": 0.12, "stop": 0.11, "target_1h": 0.14, "rr": 1.5,
    }
    assert NDP.side_of(new_doge) == "long"
    assert NDP.row_already_valid_break(new_doge) is False
    assert SR._post_15m_first_break_prep([new_doge]) is True
    assert posts and posts[-1].get("kind") == "first_break_prep"

    live_short = {
        "exchange": "binance", "symbol": "SOLUSDT", "timeframe": "15m", "side": "short",
        "tb": new_tb, "neck": 100, "official_entry": 100, "stop": 104, "target_1h": 94, "rr": 1.5,
    }
    posts.clear()
    assert NDP.row_already_valid_break(live_short) is True
    assert SR._post_15m_first_break_prep([live_short]) is True
    assert posts == []

    live_long = {
        "exchange": "binance", "symbol": "LINKUSDT", "timeframe": "15m",
        "pattern": "ihs", "signal_id": "ihs-long|binance|LINKUSDT|15m",
        "tb": new_tb, "neck": 12, "official_entry": 12, "stop": 11, "target_1h": 14, "rr": 1.5,
    }
    posts.clear()
    assert NDP.side_of(live_long) == "long"
    assert NDP.row_already_valid_break(live_long) is True
    assert SR._post_15m_first_break_prep([live_long]) is True
    assert posts == []


def test_already_realized_summary_does_not_suggest_first_entry(tmp_path, monkeypatch):
    _ledger(tmp_path, monkeypatch)
    bars_s = _confirm_bars_short([95.1, 95.0, 94.8, 94.7])
    cs = STF.evaluate_ticket(_short_ticket(), bars_s, BASE - STEP, {})
    cl = STF.evaluate_ticket(_long_ticket(), [_flip_bar(b) for b in bars_s], BASE - STEP, {})
    for cands in (cs, cl):
        left = [c for c in cands if c.get("kind") == "stage_three_close_left"]
        assert left
        head = (left[0].get("text") or "").split("\n")[0]
        assert "已兑现放弃" in (left[0].get("text") or "")
        assert "建议第一次入场" not in head


def test_persist_review_never_rewrites_committed_state_snapshot(tmp_path, monkeypatch):
    import hashlib

    committed = ROOT / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    before = hashlib.sha256(committed.read_bytes()).hexdigest()
    runtime = HERE / "notify_runtime" / "stage_tracking_followup_state.json"
    moved = None
    if runtime.exists():
        moved = tmp_path / "saved_runtime_stage_state.json"
        runtime.replace(moved)
    monkeypatch.delenv("HS_STAGE_TRACKING_STATE", raising=False)
    monkeypatch.delenv("HS_DISPLAY_REVIEW_LEDGER", raising=False)
    # Exercise the real save path used outside isolated ledger tests.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    NDP.bind_stage_state(None)
    try:
        assert not runtime.exists()
        loaded = NDP.load_stage_tracking_state()
        assert isinstance(loaded, dict)
        NDP.persist_review({
            "events": [{"kind": "already_realized_skip", "at_ms": 1, "symbol": "SOLUSDT"}],
            "recent_signals": [{"symbol": "SOLUSDT", "side": "short", "ts_ms": 1}],
        })
        NDP.save_stage_tracking_state(loaded or {"tickets": {}, "display_review": {"events": []}})
        after = hashlib.sha256(committed.read_bytes()).hexdigest()
        assert after == before
        assert "evt-c77e63e316617709ee141ead39d98c1d1afebe96c339340066fdc35b5c7f9710" in committed.read_text(encoding="utf-8")
        if runtime.exists():
            assert runtime.resolve() != committed.resolve()
    finally:
        if runtime.exists() and runtime.resolve() != committed.resolve():
            runtime.unlink()
        if moved is not None:
            runtime.parent.mkdir(parents=True, exist_ok=True)
            moved.replace(runtime)


def test_prep_guard_parses_break_bar_shanghai_when_tb_missing():
    old = {
        "symbol": "DOGEUSDT", "exchange": "binance", "tf": "15m", "side": "long",
        "pattern": "ihs", "break_bar_shanghai": "2026-12-22 09:00",
    }
    new = dict(old, break_bar_shanghai="2026-12-22 15:00")
    near = dict(old, break_bar_shanghai="2026-12-22 09:15")
    assert NDP._ticket_break_ms(old) is not None
    assert NDP._same_pattern_window(old, new) is False
    assert NDP._same_pattern_window(old, near) is True


def test_frozen_redlines_untouched():
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert float(__import__("same_hr_ls").RR_MIN) == 1.0
