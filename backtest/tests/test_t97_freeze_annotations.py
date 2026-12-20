"""T-97: 封版前轻量标注回归（弱结构黄灯 / 分阶段量能 / BTC 大盘背景 / 夜盘免盯盘），多空镜像。

只标注不拦单：候选数量、顺序、_push 不变；官方止损 / TP1 不变；不含禁止词。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from unittest import mock

import pytest

BT = Path(__file__).resolve().parents[1]
if str(BT) not in sys.path:
    sys.path.insert(0, str(BT))

import freeze_annotations as FZA
import stage_tracking_followup as STF

STEP = 900_000
PIV = 1.50


def _t(day, h, m=0):
    return int(dt.datetime(2026, 12, day, h, m, tzinfo=FZA.CST).timestamp() * 1000)


def _short_ticket(**ov):
    x = dict(
        event_id="evt-t97-short", signal_id="okx|T97-USDT-SWAP|15m|x|可入场", exchange="okx",
        symbol="T97-USDT-SWAP", tf="15m", step=STEP, side="short", pattern="hs",
        t1=_t(19, 22), y1=0.1000, t2=_t(20, 0), y2=0.1000, tb=_t(20, 1, 15),
        rs_t=_t(20, 0, 45), L_ms=_t(19, 21), stop=0.1120, entry=0.1000, tp1=0.0900, tp2=0.0850,
        rs=0.1040,
    )
    x.update(ov)
    return x


def _short_bars(ls=0.1060, head=0.1100, rs=0.1040, vols=None):
    """L 21:00, H 23:00, R 00:45, break 01:15, confirms 01:30..02:00."""
    v = vols or {}
    rows = []
    # 25 flat pre-bars before L for avg20 baseline
    t0 = _t(19, 14, 45)
    for i in range(25):
        rows.append([t0 + i * STEP, 0.1010, 0.1020, 0.1005, 0.1015, 1000.0])
    rows += [
        [_t(19, 21), 0.1030, ls, 0.1025, 0.1050, 1000.0],
        [_t(19, 21, 15), 0.1050, 0.1055, 0.1030, 0.1035, 1000.0],
        [_t(19, 21, 30), 0.1035, 0.1040, 0.1010, 0.1015, 1000.0],
        [_t(19, 21, 45), 0.1015, 0.1020, 0.1000, 0.1005, 1000.0],  # lt valley
        [_t(19, 22), 0.1005, 0.1040, 0.1002, 0.1035, 1000.0],
        [_t(19, 22, 15), 0.1035, 0.1060, 0.1030, 0.1055, 1000.0],
        [_t(19, 22, 30), 0.1055, 0.1080, 0.1050, 0.1075, 1000.0],
        [_t(19, 22, 45), 0.1075, 0.1090, 0.1070, 0.1085, 1000.0],
        [_t(19, 23), 0.1085, head, 0.1070, 0.1080, 1000.0],
        [_t(19, 23, 15), 0.1080, 0.1085, 0.1050, 0.1055, 1000.0],
        [_t(19, 23, 30), 0.1055, 0.1060, 0.1020, 0.1025, 1000.0],
        [_t(19, 23, 45), 0.1025, 0.1030, 0.1000, 0.1005, 1000.0],  # rt valley
        [_t(20, 0), 0.1005, 0.1020, 0.1002, 0.1018, 1000.0],
        [_t(20, 0, 15), 0.1018, 0.1030, 0.1015, 0.1028, 1000.0],
        [_t(20, 0, 30), 0.1028, 0.1038, 0.1025, 0.1036, 1000.0],
        [_t(20, 0, 45), 0.1036, rs, 0.1030, 0.1032, 1000.0],
        [_t(20, 1, 0), 0.1032, 0.1034, 0.1005, 0.1008, 1000.0],
        [_t(20, 1, 15), 0.1008, 0.1010, 0.0985, 0.0988, v.get("brk", 1000.0)],
        [_t(20, 1, 30), 0.0988, 0.0990, 0.0975, 0.0980, v.get("c1", 1000.0)],
        [_t(20, 1, 45), 0.0980, 0.0985, 0.0970, 0.0978, v.get("c2", 1000.0)],
        [_t(20, 2, 0), 0.0978, 0.0982, 0.0968, 0.0975, v.get("c3", 1000.0)],
    ]
    rows.sort(key=lambda b: b[0])
    return rows


def _mirror_bar(b):
    return [b[0], PIV - b[1], PIV - b[3], PIV - b[2], PIV - b[4], b[5]]


def _long_ticket(**ov):
    s = _short_ticket()
    x = dict(s, event_id="evt-t97-long", signal_id="ihs-long|okx|T97-USDT-SWAP|15m|x|可入场",
             side="long", pattern="ihs", y1=PIV - s["y1"], y2=PIV - s["y2"],
             stop=PIV - s["stop"], entry=PIV - s["entry"], tp1=PIV - s["tp1"], tp2=PIV - s["tp2"],
             rs=PIV - s["rs"], rs_low=PIV - s["rs"])
    x.update(ov)
    return x


def _cand(kind="stage_first_entry_hint", confirm_ms=None, text=None):
    confirm_ms = confirm_ms if confirm_ms is not None else _t(20, 2, 0) + STEP
    text = text or ("概要：本周期收盘站稳颈线外侧，确认有效突破。\n"
                    "止盈 TP1 0.09，官方止损 0.112。盈亏比 1.50。只通知不下单。")
    sig = dict(kind=kind, text=text, confirm_close_ms=confirm_ms, push=False)
    return dict(kind=kind, text=text, signals=[sig], _push=True, push=False)


def _run(x, bars, cands, ctx=None):
    return FZA.annotate_candidates(x, bars, cands, btc_ctx=ctx)


# ------------------------------------------------------------ 1. weak structure mirror
def test_short_high_right_shoulder_and_low_prominence_marks_yellow():
    x = _short_ticket()
    bars = _short_bars(ls=0.1030, head=0.1100, rs=0.1080)  # R>L, prom=(0.110-0.108)/0.01=0.2
    c = _cand()
    _run(x, bars, [c])
    assert FZA.WEAK_MARK in c["text"]
    assert "高右肩" in c["text"] and "头突出度偏低" in c["text"]
    assert c["t97_weak_structure"]["weak"] is True
    assert FZA.WEAK_MARK in c["signals"][0]["text"]


def test_long_low_right_shoulder_mirror_marks_yellow():
    x = _long_ticket()
    bars = [_mirror_bar(b) for b in _short_bars(ls=0.1030, head=0.1100, rs=0.1080)]
    c = _cand()
    _run(x, bars, [c])
    assert FZA.WEAK_MARK in c["text"]
    assert "低右肩" in c["text"] and "头突出度偏低" in c["text"]
    assert c["t97_weak_structure"]["weak"] is True


def test_short_clean_structure_not_marked():
    x = _short_ticket(y2=0.0990)  # 下倾颈线（顺势）
    bars = _short_bars(ls=0.1060, head=0.1100, rs=0.1030)  # R<L, prom large
    c = _cand()
    _run(x, bars, [c])
    assert FZA.WEAK_MARK not in c["text"]
    assert c["t97_weak_structure"]["weak"] is False


def test_long_clean_structure_not_marked():
    x = _long_ticket(y2=PIV - 0.0990)  # 镜像后上倾（顺势）
    bars = [_mirror_bar(b) for b in _short_bars(ls=0.1060, head=0.1100, rs=0.1030)]
    c = _cand()
    _run(x, bars, [c])
    assert FZA.WEAK_MARK not in c["text"]


def test_single_adverse_tilt_alone_not_marked():
    x = _short_ticket(y2=0.1005)  # 仅上倾
    bars = _short_bars(ls=0.1060, head=0.1100, rs=0.1030)
    c = _cand()
    _run(x, bars, [c])
    assert FZA.WEAK_MARK not in c["text"]


def test_missing_structure_fields_safe_skip():
    x = _short_ticket(L_ms=None, rs_t=None)
    c = _cand()
    out = _run(x, [], [c])
    assert out[0] is c
    assert FZA.WEAK_MARK not in c["text"]


# ------------------------------------------------------------ 2. staged volume
def test_pulse_break_and_good_confirm_volume():
    x = _short_ticket()
    bars = _short_bars(vols={"brk": 2500.0, "c1": 1200.0, "c2": 1100.0, "c3": 1000.0})
    c = _cand()
    _run(x, bars, [c])
    assert "单根破颈量比 2.50×（脉冲放量" in c["text"]
    assert "3根确认均量比 1.10×（接力良好）" in c["text"]


def test_weak_confirm_volume_long_mirror():
    x = _long_ticket()
    bars = [_mirror_bar(b) for b in _short_bars(vols={"brk": 900.0, "c1": 600.0, "c2": 700.0, "c3": 500.0})]
    c = _cand(kind="stage_three_close_left")
    _run(x, bars, [c])
    assert "单根破颈量比 0.90×" in c["text"] and "脉冲" not in c["text"]
    assert "3根确认均量比 0.60×（量能偏弱、谨防假破）" in c["text"]


def test_4h_two_bar_confirm_uses_confirm_bars():
    x = _short_ticket(tf="4h", step=14_400_000)
    bars = _short_bars(vols={"c2": 2000.0, "c3": 2000.0})
    sv = FZA.staged_volume(x, bars, _t(20, 2, 0) + 14_400_000)
    assert sv["confirm_n"] == 2
    assert sv["confirm_vol_ratio"] == pytest.approx(2.0)


def test_existing_low_volume_mark_preserved():
    x = _short_ticket()
    c = _cand(text="概要：⚠️ 无量突破、谨防假破｜确认有效突破。盈亏比 1.20。")
    _run(x, _short_bars(), [c])
    assert "⚠️ 无量突破、谨防假破" in c["text"]


# ------------------------------------------------------------ 3. BTC context
@pytest.mark.parametrize("side,ctx,needle", [
    ("long", {"daily": "bear", "h4": "bull"}, "逆大盘做多"),
    ("long", {"daily": "range", "h4": "bear"}, "逆大盘做多"),
    ("long", {"daily": "bull", "h4": "bull"}, "顺势配合"),
    ("short", {"daily": "bull", "h4": "bear"}, "逆势做空提醒"),
    ("short", {"daily": "range", "h4": "bull"}, "逆势做空提醒"),
    ("short", {"daily": "bear", "h4": "bear"}, "顺势配合"),
])
def test_btc_context_lines(side, ctx, needle):
    x = _short_ticket() if side == "short" else _long_ticket()
    bars = _short_bars() if side == "short" else [_mirror_bar(b) for b in _short_bars()]
    c = _cand()
    _run(x, bars, [c], ctx=ctx)
    assert FZA.BTC_MARK in c["text"] and needle in c["text"]
    assert c["t97_btc_context"]["ctx"] == ctx


def test_btc_offline_default_no_network_and_omitted():
    with mock.patch.object(FZA.urllib.request, "urlopen", side_effect=AssertionError("network")) as m:
        assert FZA.get_btc_context() is None  # pytest -> offline
        c = _cand()
        FZA.annotate_candidates(_short_ticket(), _short_bars(), [c])
        assert m.call_count == 0
    assert FZA.BTC_MARK not in c["text"]
    assert c["t97_btc_context"] is None


def test_btc_fetch_failure_degrades_silently(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    FZA._BTC_CACHE.update(ts=0.0, val=None, tried=False)
    with mock.patch.object(FZA, "_fetch_btc_closes", side_effect=TimeoutError("t")):
        assert FZA.get_btc_context() is None
    FZA._BTC_CACHE.update(ts=0.0, val=None, tried=False)
    assert FZA.get_btc_context(fetch_fn=lambda: (_ for _ in ()).throw(RuntimeError())) is None


def test_btc_context_from_closes_classification():
    up = [100 + i for i in range(80)]
    dn = [200 - i for i in range(80)]
    assert FZA.btc_context_from_closes(dn, dn) == {"daily": "bear", "h4": "bear"}
    assert FZA.btc_context_from_closes(up, up) == {"daily": "bull", "h4": "bull"}


# ------------------------------------------------------------ 4. night window
@pytest.mark.parametrize("h,m,night", [(0, 0, True), (8, 59, True), (9, 0, False), (23, 45, False), (14, 0, False)])
@pytest.mark.parametrize("side", ["short", "long"])
def test_night_unattended_line(h, m, night, side):
    x = _short_ticket() if side == "short" else _long_ticket()
    bars = _short_bars() if side == "short" else [_mirror_bar(b) for b in _short_bars()]
    c = _cand(confirm_ms=_t(20, h, m))
    _run(x, bars, [c])
    assert (FZA.NIGHT_MARK in c["text"]) is night
    assert c["t97_night_unattended"] is night
    if night:
        assert "预挂官方止损与 TP1 并降仓" in c["signals"][0]["text"]


# ------------------------------------------------------------ red lines
def test_annotation_only_never_filters_or_changes_levels():
    x = _short_ticket()
    before = dict(x)
    other = dict(kind="stage_neck_reclaim_warn", text="回攻", signals=[{"text": "回攻"}])
    c1 = _cand()
    c2 = _cand(kind="stage_three_close_left")
    cands = [c1, other, c2]
    ids = [id(c) for c in cands]
    out = _run(x, _short_bars(ls=0.1030, rs=0.1080), cands, ctx={"daily": "bull", "h4": "bull"})
    assert [id(c) for c in out] == ids and len(out) == 3
    assert c1["_push"] is True and c2["_push"] is True
    assert other["text"] == "回攻" and "t97_annotation_only" not in other
    assert x == before
    assert "官方止损 0.112" in c1["text"] and "TP1 0.09" in c1["text"]


def test_idempotent_and_no_forbidden_words():
    x = _short_ticket()
    c = _cand(confirm_ms=_t(20, 3, 0))
    bars = _short_bars(ls=0.1030, rs=0.1080)
    _run(x, bars, [c], ctx={"daily": "bear", "h4": "bear"})
    t1 = c["text"]
    _run(x, bars, [c], ctx={"daily": "bear", "h4": "bear"})
    assert c["text"] == t1
    assert c["text"].count(FZA.WEAK_MARK) == 1
    for bad in ("保证金", "持仓未知", "盈亏比 A", "盈亏比 B", "盈亏比 C", "盈亏比 D"):
        assert bad not in c["text"]


def test_run_followup_hook_present_after_t87():
    src = (BT / "stage_tracking_followup.py").read_text(encoding="utf-8")
    i = src.index("cands = t87_annotate_low_volume_break(x, bars, cands)  # T-87：评分行补齐后再核一次量能分")
    assert "_FZA.annotate_candidates(x, bars, cands)" in src[i:i + 400]
