"""T-112 / PR #29: reverse relay + Plan B 3-state regime + review ledger buckets.

Covers 15m/1H/4H and strict long/short mirror invariance.
Candidate rules are 未验证候选参数. Tests passing is not a profitability proof.
Notify-only: never places orders. Frozen gates are not changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import htf_strict_gate as HSG  # noqa: E402
import market_regime as MR  # noqa: E402
import notify_guard as NG  # noqa: E402
import reverse_relay as RR  # noqa: E402
import review_hub_sync as RHS  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402
import ihs_same_hr_ls as ISHLS  # noqa: E402
import neck_slope_priority as NSP  # noqa: E402
import ihs_notify_gate as IHG  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

T0 = 1_797_600_000_000
PIVOT = 200.0
TF_STEP = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _ohlc_from_close(close, *, wick=0.25, freq="1h", start="2026-10-01"):
    close = np.asarray(close, dtype=float)
    n = len(close)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    return pd.DataFrame({
        "dt": pd.date_range(start, periods=n, freq=freq, tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
    })


def _asof_after(df, delta):
    return pd.Timestamp(df["dt"].iloc[-1]) + pd.Timedelta(delta)


def uptrend_frame(n=80, start_px=100.0, step=1.2, freq="1h"):
    close = start_px + step * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq))


def downtrend_frame(n=80, start_px=200.0, step=1.2, freq="1h"):
    close = start_px - step * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq))


def flip_ohlc(df):
    out = df.copy()
    out["open"] = -df["open"].astype(float)
    out["close"] = -df["close"].astype(float)
    out["high"] = -df["low"].astype(float)
    out["low"] = -df["high"].astype(float)
    drop = [c for c in ("ema20", "ema50", "ema60", "atr", "rsi", "macd", "macd_sig", "macd_hist", "vol_ma20") if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
    return out


def choch_long_frame():
    pts = []
    px = 320.0
    for _ in range(100):
        px -= 1.5
        pts.append(px)
    for _ in range(5):
        px += 0.5
        pts.append(px)
    for _ in range(8):
        px -= 1.1
        pts.append(px)
    for _ in range(12):
        px += 0.95
        pts.append(px)
    return _ohlc_from_close(pts, wick=0.12, freq="1h", start="2026-07-01")


def bear_stack_frame(n=80, freq="4h", start_px=200.0, start="2026-06-01"):
    close = start_px - 1.1 * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq, start=start))


def bull_stack_frame(n=80, freq="4h", start_px=80.0, start="2026-06-01"):
    close = start_px + 1.1 * np.arange(n)
    return add_indicators(_ohlc_from_close(close, wick=0.3, freq=freq, start=start))


def _ondo_background():
    return dict(
        df_own_4h=bear_stack_frame(n=90, freq="4h", start_px=240.0, start="2026-06-20"),
        df_own_1d=bear_stack_frame(n=90, freq="1D", start_px=280.0, start="2026-04-01"),
        df_btc_4h=bear_stack_frame(n=90, freq="4h", start_px=90000.0, start="2026-06-20"),
        df_btc_1d=bear_stack_frame(n=90, freq="1D", start_px=92000.0, start="2026-04-01"),
    )


def _old_ticket(tf, side, *, reached=True):
    step = TF_STEP[tf]
    tk = dict(
        event_id=f"evt-old-{tf}-{side}",
        signal_id=f"sig-old-{tf}-{side}",
        exchange="okx",
        symbol="TEST-USDT-SWAP",
        tf=tf,
        timeframe=tf,
        step=step,
        side=side,
        pattern="ihs" if side == "long" else "hs",
        t1=T0 - 10 * step,
        y1=100.0,
        t2=T0 - 2 * step,
        y2=100.0,
        tb=T0,
        rs_t=T0 - 2 * step,
        delivered_ms=T0,
        reached_fib10=reached,
        neck=100.0,
        stop=110.0 if side == "short" else 90.0,
        rs=108.0 if side == "short" else 92.0,
        rs_high=108.0 if side == "short" else None,
        rs_low=None if side == "short" else 92.0,
        entry=100.0,
        tp1=90.0 if side == "short" else 110.0,
        fib_ext={"1.0": 90.0 if side == "short" else 110.0,
                 "1.272": 87.28 if side == "short" else 112.72,
                 "1.618": 83.82 if side == "short" else 116.18},
        row={},
    )
    return tk


def _reverse_row(tf, old_side, *, broken: bool):
    rev = RR.reverse_side(old_side)
    row = dict(
        event_id=f"evt-rev-{tf}-{rev}",
        signal_id=f"sig-rev-{tf}-{rev}",
        exchange="okx",
        symbol="TEST-USDT-SWAP",
        tf=tf,
        timeframe=tf,
        side=rev,
        pattern="ihs" if rev == "long" else "hs",
        H=12,
        H_ms=T0 + 4 * TF_STEP[tf],
        neck=100.0,
        status=("可入场" if broken else "观望"),
        kind=("entry" if broken else "forming"),
    )
    return row


def _bar(t, o, h, l, c, v=1000.0):
    return [int(t), float(o), float(h), float(l), float(c), float(v)]


def _flip_bar(b, pivot=PIVOT):
    return [b[0], pivot - b[1], pivot - b[3], pivot - b[2], pivot - b[4], b[5]]


# --------------------------------------------------------------------------- reverse relay
@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("old_side", ["short", "long"])
def test_fib10_unlocks_reverse_and_incubating_before_break(tf, old_side):
    old = _old_ticket(tf, old_side, reached=True)
    forming = _reverse_row(tf, old_side, broken=False)
    locked = _old_ticket(tf, old_side, reached=False)
    assert RR.old_ticket_masks_reverse(locked, forming, ticket_state={}) is True
    assert RR.old_ticket_masks_reverse(old, forming, ticket_state={"reached_fib10": True}) is False
    decision = RR.classify_reverse_relay(old, forming, ticket_state={"reached_fib10": True})
    assert decision["unlocked"] is True
    assert decision["incubating"] is True
    assert decision["handover"] is False
    assert decision["observation_only"] is True
    assert decision["entry_signal"] is False
    assert decision["label"] == "反向孕育观察"
    labeled = RR.apply_observation_label(dict(forming), decision)
    assert labeled["status"] == "反向孕育观察"
    assert labeled["observation_only"] is True
    text = RR.format_incubating_text(old, forming)
    assert "反向孕育观察" in text
    assert "不是入场信号" in text
    assert "只通知不下单" in text
    assert "未验证候选参数" in text


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("old_side", ["short", "long"])
def test_reverse_break_handover_and_runner_exit(tf, old_side):
    old = _old_ticket(tf, old_side, reached=True)
    broken = _reverse_row(tf, old_side, broken=True)
    st = {"reached_fib10": True}
    plan = RR.handover_plan(old, broken, ticket_state=st)
    assert plan["handover"] is True
    assert plan["close_old"] is True
    assert plan["open_new"] is True
    assert plan["emit_runner_exit"] is True
    assert plan["label"] == "关旧开新"
    assert "关旧开新" in RR.format_handover_text(old, broken)
    exit_txt = RR.format_runner_exit_text(old)
    assert "旧票 20% 底仓强制离场提醒" in exit_txt
    assert "只通知不下单" in exit_txt
    RR.apply_handover_to_old_state(st, plan, closed_at_ms=T0 + 10)
    assert st["closed"] is True
    assert st["closed_reason"] == "reverse_relay_handover"
    plan2 = RR.handover_plan(old, broken, ticket_state=st)
    assert plan2["idempotent_skip"] is True
    assert plan2["close_old"] is False
    assert plan2["open_new"] is False


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_reverse_relay_long_short_mirror_invariance(tf):
    old_s = _old_ticket(tf, "short")
    rev_s = _reverse_row(tf, "short", broken=False)
    d_s = RR.classify_reverse_relay(old_s, rev_s, ticket_state={"reached_fib10": True})
    old_l = RR.flip_relay_prices(old_s, PIVOT)
    rev_l = RR.flip_relay_prices(rev_s, PIVOT)
    d_l = RR.classify_reverse_relay(old_l, rev_l, ticket_state={"reached_fib10": True})
    assert d_s["incubating"] == d_l["incubating"]
    assert d_s["handover"] == d_l["handover"]
    assert d_s["label"] == d_l["label"]
    assert d_s["old_side"] == RR.reverse_side(d_l["old_side"])
    broken_s = _reverse_row(tf, "short", broken=True)
    broken_l = RR.flip_relay_prices(broken_s, PIVOT)
    p_s = RR.handover_plan(old_s, broken_s, ticket_state={"reached_fib10": True})
    p_l = RR.handover_plan(old_l, broken_l, ticket_state={"reached_fib10": True})
    assert p_s["handover"] == p_l["handover"]
    assert p_s["emit_runner_exit"] == p_l["emit_runner_exit"]


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
@pytest.mark.parametrize("old_side", ["short", "long"])
def test_stage_tracking_emits_incubating_then_handover(tf, old_side):
    old = _old_ticket(tf, old_side, reached=True)
    forming = _reverse_row(tf, old_side, broken=False)
    old["reverse_peer"] = forming
    bars = [_bar(T0 + i * TF_STEP[tf], 101.0, 101.4, 100.6, 101.0) for i in range(8)]
    if old_side == "long":
        bars = [_flip_bar(b) for b in bars]
    ts = {"reached_fib10": True, "first_entry_hinted": True}
    cands = STF.evaluate_ticket(old, bars, 0, ts)
    kinds = [c.get("kind") for c in cands]
    assert RR.KIND_INCUBATING in kinds
    incub = [c for c in cands if c.get("kind") == RR.KIND_INCUBATING][0]
    assert "反向孕育观察" in (incub.get("text") or "")
    assert "不是入场信号" in (incub.get("text") or "")
    assert NG.check_signal(incub, incub["signals"][0]) == []
    # Second pass is idempotent.
    cands2 = STF.evaluate_ticket(old, bars, 0, ts)
    assert RR.KIND_INCUBATING not in [c.get("kind") for c in cands2]

    old2 = _old_ticket(tf, old_side, reached=True)
    old2["reverse_peer"] = _reverse_row(tf, old_side, broken=True)
    ts2 = {"reached_fib10": True, "first_entry_hinted": True}
    cands3 = STF.evaluate_ticket(old2, bars, 0, ts2)
    kinds3 = [c.get("kind") for c in cands3]
    assert RR.KIND_RUNNER_EXIT in kinds3
    assert RR.KIND_HANDOVER in kinds3
    assert ts2.get("closed") is True
    exit_c = [c for c in cands3 if c.get("kind") == RR.KIND_RUNNER_EXIT][0]
    assert "旧票 20% 底仓强制离场提醒" in (exit_c.get("text") or "")
    hand_c = [c for c in cands3 if c.get("kind") == RR.KIND_HANDOVER][0]
    assert "关旧开新" in (hand_c.get("text") or "")
    assert NG.audit_notification_text(exit_c.get("text") or "", RR.KIND_RUNNER_EXIT) == []
    # Idempotent: closed ticket emits nothing further.
    assert STF.evaluate_ticket(old2, bars, 0, ts2) == []


# --------------------------------------------------------------------------- Plan B 3-state
def test_strict_mode_default_still_enforce(monkeypatch):
    monkeypatch.delenv("HS_HTF_STRICT_MODE", raising=False)
    assert HSG.resolve_strict_mode() == "enforce"


def test_1222_ondo_non_transition_still_hard_blocked():
    h1 = choch_long_frame()
    asof = _asof_after(h1, "1h")
    bg = _ondo_background()
    row = {
        "exchange": "binance", "symbol": "ONDOUSDT", "timeframe": "15m",
        "side": "long", "pattern": "ihs", "status": "可入场",
    }
    HSG.attach_htf_strict_gate(
        row, side="long", tf="15m", asof_ts=asof, df_direct=h1, direct_bar_delta="1h",
        mode="enforce", **bg,
    )
    assert row["htf_strict_blocked"] is True
    assert row["strict_gate"] == "red_card"
    assert row.get("plan_b_regime") == "单边空"
    full = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=asof, df_direct=h1, direct_bar_delta="1h",
        mode="enforce", **bg,
    )
    assert full["blocked"] is True
    assert full["reason_code"] == "red_card"
    assert full.get("plan_b_regime") == "单边空"


def test_transition_downgrades_original_and_relaxes_reverse_never_green():
    h1_long = choch_long_frame()
    asof = _asof_after(h1_long, "1h")
    bg = _ondo_background()
    facts = dict(
        prior_reached_fib10=True,
        reverse_broke_neckline=True,
        prior_side="short",
        daily_stack="bear",
        btc_4h_stack="bear",
    )
    # Reverse long: formerly red card → yellow ≤5U, never green.
    rev = HSG.evaluate_htf_strict(
        side="long", tf="15m", asof_ts=asof, df_direct=h1_long, direct_bar_delta="1h",
        mode="enforce", btc_relay_facts=facts, **bg,
    )
    assert rev.get("plan_b_regime") == "变盘过渡"
    assert rev["blocked"] is False
    assert rev["allow"] is True
    assert rev["yellow"] is True
    assert rev.get("green_card") is False
    assert rev.get("never_green") is True
    assert rev.get("plan_b_yellow_cap_u") == 5.0
    assert "逆风黄牌 4%" in str(rev.get("yellow_text") or "")
    assert rev["reason_code"] == "transition_reverse_yellow"

    # Original short with-trend would have been green → yellow ≤5U.
    down = downtrend_frame()
    orig = HSG.evaluate_htf_strict(
        side="short", tf="15m", asof_ts=_asof_after(down, "1h"), df_direct=down,
        direct_bar_delta="1h", mode="enforce", btc_relay_facts=facts,
        df_own_4h=bear_stack_frame(freq="4h"),
        df_own_1d=bear_stack_frame(freq="1D"),
        df_btc_4h=bear_stack_frame(freq="4h", start_px=90000.0),
        df_btc_1d=bear_stack_frame(freq="1D", start_px=92000.0),
    )
    assert orig.get("plan_b_regime") == "变盘过渡"
    assert orig["blocked"] is False
    assert orig["yellow"] is True
    assert orig.get("green_card") is False
    assert orig.get("plan_b_yellow_cap_u") == 5.0
    assert orig["reason_code"] == "transition_original_yellow"

    row = {"exchange": "binance", "symbol": "BTCUSDT", "timeframe": "15m", "side": "long"}
    HSG.attach_htf_strict_gate(
        row, side="long", tf="15m", asof_ts=asof, df_direct=h1_long, direct_bar_delta="1h",
        mode="enforce", btc_relay_facts=facts, **bg,
    )
    assert row["htf_strict_blocked"] is False
    assert row.get("plan_b_regime") == "变盘过渡"
    assert row.get("market_regime_state") == "变盘过渡"
    assert row.get("htf_strict_yellow") is True


def test_transition_requires_unflipped_daily_ema():
    facts = dict(
        prior_reached_fib10=True,
        reverse_broke_neckline=True,
        prior_side="short",
        daily_stack="bull",  # already flipped to new direction
        btc_4h_stack="bull",
    )
    ev = MR.evaluate_market_regime(btc_relay_facts=facts, daily_stack="bull", btc_4h_stack="bull")
    assert ev["regime"] == "单边多"
    assert ev["transition"] is False


def test_regime_mirror_invariance():
    bear = MR.evaluate_market_regime(daily_stack="bear", btc_4h_stack="bear")
    bull = MR.evaluate_market_regime(daily_stack="bull", btc_4h_stack="bull")
    assert bear["regime"] == "单边空"
    assert bull["regime"] == "单边多"
    assert MR.mirror_regime(bear["regime"]) == bull["regime"]
    trans_to_long = MR.evaluate_market_regime(btc_relay_facts=dict(
        prior_reached_fib10=True, reverse_broke_neckline=True,
        prior_side="short", daily_stack="bear",
    ))
    trans_to_short = MR.evaluate_market_regime(btc_relay_facts=dict(
        prior_reached_fib10=True, reverse_broke_neckline=True,
        prior_side="long", daily_stack="bull",
    ))
    assert trans_to_long["regime"] == trans_to_short["regime"] == "变盘过渡"
    assert trans_to_long["original_side"] == "short"
    assert trans_to_short["original_side"] == "long"
    assert trans_to_long["reverse_side"] == "long"
    assert trans_to_short["reverse_side"] == "short"


def test_attach_stamps_regime_on_ticket_fields():
    down = downtrend_frame()
    row = {"exchange": "binance", "symbol": "ETHUSDT", "timeframe": "1h", "side": "short"}
    HSG.attach_htf_strict_gate(
        row, side="short", tf="1h", df_direct=downtrend_frame(freq="4h"),
        asof_ts=_asof_after(down, "1h"), direct_bar_delta="4h", mode="enforce",
        df_btc_4h=bear_stack_frame(freq="4h", start_px=90000.0),
        df_btc_1d=bear_stack_frame(freq="1D", start_px=92000.0),
        df_own_1d=bear_stack_frame(freq="1D"),
    )
    assert row.get("plan_b_regime") in {"单边空", "单边多", "变盘过渡"}
    ticket = STF.ticket_from_signal_row(
        {
            "exchange": "binance", "symbol": "ETHUSDT", "timeframe": "15m",
            "side": "short", "pattern": "hs", "status": "可入场",
            "signal_id": "hs|binance|ETHUSDT|15m|2026-12-23 10:00|可入场",
            "entry": 100.0, "official_entry": 100.0, "stop": 102.0,
            "target_1h": 96.0, "target_15h": 94.0, "rs_high": 101.5,
            "plan_b_regime": row.get("plan_b_regime"),
            "market_regime_state": row.get("market_regime_state"),
            "chart_spec": {
                "y1": 100.0, "y2": 100.0,
                "idx_ms": {
                    "L": 1797537600000, "lt": 1797541200000,
                    "rt": 1797558300000, "R": 1797561900000, "break_i": 1797566400000,
                },
            },
        },
        delivered_ms=1797567840000,
    )
    assert ticket is not None
    assert ticket.get("plan_b_regime") == row.get("plan_b_regime")


# --------------------------------------------------------------------------- review ledger
def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_review_ledger_fib_tier_rates_and_transition_bucket(tmp_path):
    scanner = tmp_path / "hs-scanner"
    hub = tmp_path / "hs-review-hub"
    tickets = {}
    delivered = {}
    specs = [
        ("evt-a", "AAAUSDT", "short", {"reached_fib10": True, "fib_emitted": ["1.0"], "fib_hit_1_0": True},
         {"plan_b_regime": "单边空"}),
        ("evt-b", "BBBUSDT", "long", {"reached_fib10": True, "fib_emitted": ["1.0", "1.272"],
                                      "fib_hit_1_0": True, "fib_hit_1_272": True},
         {"plan_b_regime": "变盘过渡"}),
        ("evt-c", "CCCUSDT", "short", {"fib_emitted": ["1.0", "1.272", "1.618"],
                                       "fib_hit_1_0": True, "fib_hit_1_272": True, "fib_hit_1_618": True,
                                       "reached_fib10": True},
         {"plan_b_regime": "单边多"}),
    ]
    for eid, sym, side, st_extra, del_extra in specs:
        delivered[eid] = {
            "event_id": eid, "exchange": "binance", "symbol": sym, "tf": "15m",
            "side": side, "pattern": "ihs" if side == "long" else "hs",
            "entry": 1.23, "stop": 1.30 if side == "short" else 1.10,
            "tp1": 1.10 if side == "short" else 1.40,
            "delivered_ms": 1797907586149,
            **del_extra,
        }
        tickets[eid] = {
            "closed": True, "closed_reason": "tp1_hit", "terminal_reason": "tp1_hit",
            "terminal_at": "2026-12-23T13:35:00+08:00",
            **st_extra,
        }
    _write_json(scanner / "state" / "stage_tracking" / "stage_tracking_followup_state.json", {
        "tickets": tickets, "delivered_tickets": delivered,
    })
    (scanner / "charts" / "2026-12-23").mkdir(parents=True, exist_ok=True)
    _write_json(hub / "data" / "review_ledger.json", RHS.empty_ledger())
    _write_json(hub / "data" / "lesson_rules.json", RHS.empty_rules())
    _write_json(hub / "data" / "periodic_summaries.json", RHS.empty_periodic())
    _write_json(hub / "data" / "active_signals.json", RHS.empty_active())
    (hub / "assets" / "charts").mkdir(parents=True, exist_ok=True)

    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-23")
    assert report["state_untouched"] is True
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    assert ledger.get("fib_tier_hit_rates", {}).get("n") == 3
    rates = ledger["fib_tier_hit_rates"]
    assert rates["fib_1_0"]["hits"] == 3
    assert rates["fib_1_272"]["hits"] == 2
    assert rates["fib_1_618"]["hits"] == 1
    buckets = ledger["regime_buckets"]
    assert buckets["单边空"]["count"] == 1
    assert buckets["变盘过渡"]["count"] == 1
    assert buckets["单边多"]["count"] == 1
    assert buckets["过渡态"]["count"] == 1
    periodic = json.loads((hub / "data" / "periodic_summaries.json").read_text(encoding="utf-8"))
    assert periodic["fib_tier_hit_rates"]["fib_1_0"]["hits"] == 3
    assert periodic["regime_buckets"]["过渡态"]["count"] == 1
    # Active wall schema stays v2.2; no extra keys required.
    active = json.loads((hub / "data" / "active_signals.json").read_text(encoding="utf-8"))
    assert active["schema_version"] == "2.2"
    for sig in active.get("signals") or []:
        assert set(sig) <= RHS.ACTIVE_ALLOWED
    # Privacy sanitizer: no webhook / uid leaks in synced artifacts.
    blob = json.dumps(ledger, ensure_ascii=False) + json.dumps(periodic, ensure_ascii=False)
    assert "webhook" not in blob.lower()
    assert "api_key" not in blob.lower()
    privacy = hub / "scripts" / "privacy_check.py"
    src = Path("/tmp/hs-review-hub/scripts/privacy_check.py")
    if src.is_file():
        privacy.parent.mkdir(parents=True, exist_ok=True)
        privacy.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        import subprocess
        r = subprocess.run([sys.executable, str(privacy), "--root", str(hub)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    # Second sync must keep OOS dedup / noop timestamps contract.
    report2 = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-23")
    assert report2["added"] == []
    assert report2["wrote"] is False


def test_frozen_hard_gates_untouched():
    assert float(SHLS.RR_MIN) == 1.0 and float(ISHLS.RR_MIN) == 1.0
    assert float(SHLS.STOP_ATR) == 0.5 and float(ISHLS.STOP_ATR) == 0.5
    assert tuple(float(v) for v in NSP.NECK_STANDARD_ANGLE_BAND) == (-6.0, 9.0)
    assert tuple(float(v) for v in IHG.NECK_STANDARD_ANGLE_BAND) == (-9.0, 6.0)
    scan_yml = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    tests_yml = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "schedule:" not in tests_yml
    assert "test_t112_reverse_relay_and_regime_transition.py" in tests_yml


def test_notify_only_wording_contracts():
    old = _old_ticket("15m", "short")
    forming = _reverse_row("15m", "short", broken=False)
    blob = "\n".join([
        RR.format_incubating_text(old, forming),
        RR.format_handover_text(old, _reverse_row("15m", "short", broken=True)),
        RR.format_runner_exit_text(old),
    ])
    assert "只通知不下单" in blob
    assert "下单成功" not in blob
    assert "稳赚" not in blob
    assert RR.PARAM_MARK in blob
