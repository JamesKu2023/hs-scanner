"""T-182: issued LS/H/RS is the only cull/score/chart/ticket source.

Covers:
1. PUMPUSDT 15m 10:50:13 (left/head=0.200) cannot borrow an alternate LS to pass;
2. culled tickets never enter stage tracking or later stage analysis;
3. LS+head qualified but current RS unqualified: only this RS version is blocked;
   the same head may later print a qualified RS and pass.

Long/short mirrors. Frozen gates unchanged. Tests passing is not a profitability proof.
"""
from __future__ import annotations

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

import pattern_cull_and_score100 as PCS  # noqa: E402
import stage_tracking_followup as STF  # noqa: E402
import symmetry_select_and_score100 as S100  # noqa: E402
from hs_backtest import add_indicators, to_shanghai  # noqa: E402

STEP_MS = 900_000
T0 = 1_797_400_000_000


def _nk(lt, y1, rt, y2, i):
    return S100.neck_at(lt, y1, rt, y2, i)


def _pump_like_arrays():
    """Issued LS span 10:50:13 (lh=0.200). Alternate LS span 14:32:13 would pass."""
    n = 110
    L1, p0_1, lt1 = 20, 18, 28
    L2, p0_2, lt2 = 36, 32, 46
    H, rt, R, brk = 64, 78, 84, 91
    y1, y2 = 101.20, 101.00
    high = np.zeros(n)
    low = np.zeros(n)
    close = np.zeros(n)
    open_ = np.zeros(n)

    def nk(i):
        return _nk(lt1, y1, rt, y2, i)

    for i in range(n):
        high[i] = nk(i) - 0.35
        low[i] = nk(i) - 0.90
        close[i] = nk(i) - 0.55
        open_[i] = nk(i) - 0.50
    for i in range(0, p0_1 + 1):
        high[i] = nk(i) + 0.15
        low[i] = nk(i) - 0.20
        close[i] = nk(i) + 0.02
    for i in range(p0_1 + 1, L1):
        high[i] = nk(i) - 0.20
        low[i] = nk(i) - 0.70
        close[i] = nk(i) - 0.40
    low[L1] = 99.55
    high[L1] = 100.40
    close[L1] = 99.70
    for i in range(L1 + 1, lt1):
        high[i] = 100.50
        low[i] = 99.80
        close[i] = 100.10
    high[lt1] = y1
    low[lt1] = y1 - 0.45
    close[lt1] = y1 - 0.20
    high[p0_1] = y1 + 0.05
    for i in range(lt1 + 1, H):
        high[i] = 100.40
        low[i] = 99.70
        close[i] = 100.00
    low[L2] = 99.50
    high[L2] = 100.35
    close[L2] = 99.68
    high[lt2] = 101.05
    low[lt2] = 100.55
    close[lt2] = 100.80
    low[H] = 98.40
    high[H] = 99.40
    close[H] = 98.70
    open_[H] = 99.10
    for i in range(H + 1, rt):
        high[i] = 100.35
        low[i] = 99.60
        close[i] = 99.95
    high[rt] = y2
    low[rt] = y2 - 0.42
    close[rt] = y2 - 0.18
    for i in range(rt + 1, R):
        high[i] = 100.30
        low[i] = 99.70
        close[i] = 100.00
    low[R] = 99.52
    high[R] = 100.35
    close[R] = 99.72
    for i in range(R + 1, brk):
        high[i] = 100.70
        low[i] = 100.20
        close[i] = 100.45
    high[brk] = 101.55
    low[brk] = 100.70
    close[brk] = 101.35
    for i in range(brk + 1, n):
        high[i] = 101.50
        low[i] = 100.90
        close[i] = 101.20
    nk2 = _nk(lt2, float(high[lt2]), rt, y2, p0_2)
    high[p0_2] = max(nk2 + 0.04, float(high[lt2]) + 0.02)
    for i in range(p0_2 + 1, L2):
        high[i] = min(100.40, _nk(lt2, float(high[lt2]), rt, y2, i) - 0.08)
    meta = dict(n=n, L1=L1, L2=L2, H=H, R=R, brk=brk, lt1=lt1, lt2=lt2, rt=rt, y1=y1, y2=y2)
    return high, low, close, open_, meta


def _frame(high, low, close, open_):
    n = len(high)
    df = pd.DataFrame({
        "open_time": [T0 + i * STEP_MS for i in range(n)],
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000.0),
    })
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return add_indicators(df)


def _mirror_short(high, low, close, open_, pivot=210.0):
    return pivot - low, pivot - high, pivot - close, pivot - open_


def _issued_row(df, *, side, L, H, R, brk, extra=None):
    long = side == "long"
    row = {
        "exchange": "binance",
        "symbol": "PUMPUSDT",
        "timeframe": "15m",
        "tf": "15m",
        "side": side,
        "pattern": "ihs" if long else "hs",
        "status": "可入场",
        "L": int(L),
        "H": int(H),
        "R": int(R),
        "break_i": int(brk),
        "L_time": to_shanghai(df["dt"].iloc[int(L)]),
        "H_time": to_shanghai(df["dt"].iloc[int(H)]),
        "R_time": to_shanghai(df["dt"].iloc[int(R)]),
        "break_bar_shanghai": to_shanghai(df["dt"].iloc[int(brk)]),
        "ls_low" if long else "ls_high": float(df["low" if long else "high"].iloc[int(L)]),
        "head_low" if long else "head_high": float(df["low" if long else "high"].iloc[int(H)]),
        "rs_low" if long else "rs_high": float(df["low" if long else "high"].iloc[int(R)]),
        "stop": float(df["low" if long else "high"].iloc[int(R)]) + (-0.2 if long else 0.2),
        "official_entry": 101.0,
        "entry": 101.0,
        "target_1h": 103.0 if long else 99.0,
        "target_15h": 104.0 if long else 98.0,
    }
    if extra:
        row.update(extra)
    if side == "short":
        lt = int(row.get("lt") or L)
        rt = int(row.get("rt") or R)
        row["chart_spec"] = {
            "y1": float(row.get("y1") or 109.0),
            "y2": float(row.get("y2") or 109.0),
            "idx_ms": {
                "L": int(df["open_time"].iloc[int(L)]),
                "lt": int(df["open_time"].iloc[lt]),
                "rt": int(df["open_time"].iloc[rt]),
                "R": int(df["open_time"].iloc[int(R)]),
                "break_i": int(df["open_time"].iloc[int(brk)]),
            },
        }
        row["neck"] = float(row["chart_spec"]["y2"])
        row["break_level"] = float(row["chart_spec"]["y2"])
    return row


def _bars_from_df(df):
    out = []
    for rec in df.itertuples(index=False):
        out.append([
            int(rec.open_time), float(rec.open), float(rec.high),
            float(rec.low), float(rec.close), float(rec.volume),
        ])
    return out


@pytest.fixture
def pump_long():
    high, low, close, open_, meta = _pump_like_arrays()
    df = _frame(high, low, close, open_)
    return df, meta


@pytest.fixture
def pump_short():
    high, low, close, open_, meta = _pump_like_arrays()
    hs, ls, cs, os_ = _mirror_short(high, low, close, open_)
    df = _frame(hs, ls, cs, os_)
    return df, meta


def test_pump_issued_span_10_50_13_cannot_borrow_alternate_ls(pump_long):
    df, meta = pump_long
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    issued = S100.build_ls_candidate(
        high, low, meta["L1"], meta["H"], meta["R"],
        side="long", close=close, open_=open_, break_i=meta["brk"],
    )
    alt = S100.build_ls_candidate(
        high, low, meta["L2"], meta["H"], meta["R"],
        side="long", close=close, open_=open_, break_i=meta["brk"],
    )
    assert (issued["span_left"], issued["span_head"], issued["span_right"]) == (10, 50, 13)
    assert issued["span_lh"] == pytest.approx(0.200)
    assert S100.cull_decision(issued, side="long")["cull"] is True
    assert (alt["span_left"], alt["span_head"], alt["span_right"]) == (14, 32, 13)
    assert S100.cull_decision(alt, side="long")["cull"] is False

    row = _issued_row(
        df, side="long", L=meta["L1"], H=meta["H"], R=meta["R"], brk=meta["brk"],
        extra={"same_hr_ls_structures": [
            {"L": meta["L1"], "H": meta["H"], "R": meta["R"], "ls_role": "primary_pick_ls"},
            {"L": meta["L2"], "H": meta["H"], "R": meta["R"]},
        ]},
    )
    PCS.attach_cull_and_score100(row, df, htf_fetch=False)
    assert row["L"] == meta["L1"]
    assert row["sym_preferred_L"] == meta["L1"]
    assert (row["sym_span_left"], row["sym_span_head"], row["sym_span_right"]) == (10, 50, 13)
    assert row["pattern_cull"] is True
    assert row["culled_pattern"] is True
    assert row["pattern_cull_scope"] == "ls_or_head"
    assert row["cull_locks_head"] is False
    assert row["notify_blocked_by_cull"] is True
    assert any("左/头" in str(x) and "0.200" in str(x) for x in row["pattern_cull_reasons"])


def test_pump_short_mirror_issued_span_cannot_borrow_alternate_ls(pump_short):
    df, meta = pump_short
    row = _issued_row(
        df, side="short", L=meta["L1"], H=meta["H"], R=meta["R"], brk=meta["brk"],
        extra={"same_hr_ls_structures": [
            {"L": meta["L1"], "H": meta["H"], "R": meta["R"]},
            {"L": meta["L2"], "H": meta["H"], "R": meta["R"]},
        ]},
    )
    PCS.attach_cull_and_score100(row, df, htf_fetch=False)
    assert row["L"] == row["sym_preferred_L"] == meta["L1"]
    assert (row["sym_span_left"], row["sym_span_head"], row["sym_span_right"]) == (10, 50, 13)
    assert row["pattern_cull"] is True
    assert row["pattern_cull_scope"] == "ls_or_head"


def test_culled_pump_never_enters_stage_tracking_or_later_stages(pump_long, tmp_path, monkeypatch):
    df, meta = pump_long
    row = _issued_row(df, side="long", L=meta["L1"], H=meta["H"], R=meta["R"], brk=meta["brk"])
    PCS.attach_cull_and_score100(row, df, htf_fetch=False)
    geo = S100.build_ls_candidate(
        df["high"].to_numpy(), df["low"].to_numpy(), meta["L1"], meta["H"], meta["R"],
        side="long", close=df["close"].to_numpy(), open_=df["open"].to_numpy(), break_i=meta["brk"],
    )
    row.update(lt=int(geo["lt"]), rt=int(geo["rt"]), y1=float(geo["y1"]), y2=float(geo["y2"]))
    assert STF.ticket_from_signal_row(row, delivered_ms=T0 + meta["brk"] * STEP_MS) is None

    monkeypatch.setattr(STF, "STATE_PATH", tmp_path / "stage_state.json")
    (tmp_path / "stage_state.json").write_text(
        '{"emitted": {}, "tickets": {}, "delivered_tickets": {}}', encoding="utf-8",
    )
    assert STF.register_delivered_tickets([row], delivered_ms=T0 + meta["brk"] * STEP_MS) == 0

    leaked = {
        "event_id": "evt-pump-leak",
        "signal_id": "ihs-long|binance|PUMPUSDT|15m|leak",
        "exchange": "binance",
        "symbol": "PUMPUSDT",
        "tf": "15m",
        "step": STEP_MS,
        "side": "long",
        "pattern": "ihs",
        "L": meta["L1"],
        "H": meta["H"],
        "R": meta["R"],
        "lt": int(geo["lt"]),
        "rt": int(geo["rt"]),
        "y1": float(geo["y1"]),
        "y2": float(geo["y2"]),
        "break_i": meta["brk"],
        "L_ms": int(df["open_time"].iloc[meta["L1"]]),
        "H_ms": int(df["open_time"].iloc[meta["H"]]),
        "R_ms": int(df["open_time"].iloc[meta["R"]]),
        "rs_t": int(df["open_time"].iloc[meta["R"]]),
        "t1": int(df["open_time"].iloc[int(geo["lt"])]),
        "t2": int(df["open_time"].iloc[int(geo["rt"])]),
        "tb": int(df["open_time"].iloc[meta["brk"]]),
        "stop": 98.2,
        "entry": 101.0,
        "tp1": 103.0,
        "delivered_ms": T0,
        "sym_span_left": 10,
        "sym_span_head": 50,
        "sym_span_right": 13,
        "row": {"side": "long", "pattern": "ihs", "symbol": "PUMPUSDT"},
    }
    assert PCS.ticket_pattern_cull_reason(leaked, df=df) in ("pattern_cull", "culled_pattern")
    assert PCS.ticket_pattern_cull_reason(leaked, bars=_bars_from_df(df)) in ("pattern_cull", "culled_pattern")
    assert STF._ticket_pattern_culled(leaked, bars=_bars_from_df(df)) is True


def _rs_only_then_qualified(df, meta, side):
    """Same LS+head: first RS too short, later RS restores 14:32:13."""
    L, H = meta["L2"], meta["H"]
    first = dict(R=80, brk=83)
    second = dict(R=meta["R"], brk=meta["brk"])
    rows = []
    for spec in (first, second):
        row = _issued_row(df, side=side, L=L, H=H, R=spec["R"], brk=spec["brk"])
        PCS.attach_cull_and_score100(row, df, htf_fetch=False)
        geo = S100.build_ls_candidate(
            df["high"].to_numpy(), df["low"].to_numpy(), L, H, spec["R"],
            side=side, close=df["close"].to_numpy(), open_=df["open"].to_numpy(),
            break_i=spec["brk"],
        )
        row.update(lt=int(geo["lt"]), rt=int(geo["rt"]), y1=float(geo["y1"]), y2=float(geo["y2"]))
        if side == "short":
            row["chart_spec"] = {
                "y1": float(geo["y1"]),
                "y2": float(geo["y2"]),
                "idx_ms": {
                    "L": int(df["open_time"].iloc[int(L)]),
                    "lt": int(df["open_time"].iloc[int(geo["lt"])]),
                    "rt": int(df["open_time"].iloc[int(geo["rt"])]),
                    "R": int(df["open_time"].iloc[int(spec["R"])]),
                    "break_i": int(df["open_time"].iloc[int(spec["brk"])]),
                },
            }
            row["neck"] = float(geo["y2"])
            row["break_level"] = float(geo["y2"])
        rows.append(row)
    return rows


def test_same_head_unqualified_rs_blocked_later_qualified_rs_passes(pump_long):
    df, meta = pump_long
    first, second = _rs_only_then_qualified(df, meta, "long")
    assert first["H"] == second["H"] == meta["H"]
    assert first["L"] == second["L"] == meta["L2"]
    assert first["R"] != second["R"]
    assert first["pattern_cull"] is True
    assert first["pattern_cull_scope"] == "rs_only"
    assert first["cull_locks_head"] is False
    assert (first["sym_span_left"], first["sym_span_head"]) == (14, 32)
    assert first["sym_span_left"] / first["sym_span_head"] >= 0.25
    assert STF.ticket_from_signal_row(first, delivered_ms=T0) is None

    assert second["pattern_cull"] is False
    assert second.get("culled_pattern") is not True
    assert (second["sym_span_left"], second["sym_span_head"], second["sym_span_right"]) == (14, 32, 13)
    tk = STF.ticket_from_signal_row(second, delivered_ms=T0 + meta["brk"] * STEP_MS)
    assert tk is not None
    assert tk["H_time"] == second["H_time"]
    assert tk["R_time"] == second["R_time"]
    assert tk.get("cull_locks_head") is not True


def test_same_head_unqualified_rs_short_mirror(pump_short):
    df, meta = pump_short
    first, second = _rs_only_then_qualified(df, meta, "short")
    assert first["pattern_cull"] is True
    assert first["pattern_cull_scope"] == "rs_only"
    assert first["cull_locks_head"] is False
    assert STF.ticket_from_signal_row(first, delivered_ms=T0) is None
    assert second["pattern_cull"] is False
    tk = STF.ticket_from_signal_row(second, delivered_ms=T0 + meta["brk"] * STEP_MS)
    assert tk is not None
    assert tk["H"] == meta["H"]
    assert tk["R"] == meta["R"]


def test_frozen_hard_gates_untouched():
    import same_hr_ls as SHLS
    assert float(SHLS.STOP_ATR) == 0.5
    assert float(SHLS.RR_MIN) == 1.0
    src = (HERE / "symmetry_select_and_score100.py").read_text(encoding="utf-8")
    assert "SPAN_VS_HEAD_LO, SPAN_VS_HEAD_HI = 0.25, 1.50" in src
    assert "/100" in src and "/50" in src
    cull_src = (HERE / "pattern_cull_and_score100.py").read_text(encoding="utf-8")
    assert "prefer_with_primary_sticky" not in cull_src
    assert "expand_L_indices" not in cull_src
