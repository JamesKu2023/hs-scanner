"""T-88 / T-92: Right-shoulder & head validation across HS short & IHS long (15m/1H/4H, closed & intrabar).

Replays the real 2026-12-19 Binance SAPIENUSDT 15m IHS case where:
  L=06:45 (0.04437), lt=07:30 (0.04500), H=11:30 (0.04406), rt=12:30 (0.04503),
  stale R_sys=14:00 (0.04426), actual post-rt low=15:00 (0.04400 < H 0.04406),
  touch bar=17:00 (high 0.04515 > neck 0.045057).

Verifies:
1. Closed-bar detectors (scan_ihs_long, scan_v6, scan_htf) reject structures when any bar in
   (H, break] breaches or equals Head, and never leak invalidated/stale R into watch buffers.
2. intrabar_watchlist_export (short & IHS long) never exports stale or head-breached snapshots.
3. intrabar_touch_runner.check_structure & rs_structure_invalid_reason block stale watchlist
   entries whose R is superseded by a newer extreme or whose Head is breached/equaled.
4. Valid HS short & IHS long structures still pass cleanly (positive controls).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_BT = Path(__file__).resolve().parents[1]
_RS = _BT.parent / "research"
for _p in (_BT, _RS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ihs_same_hr_ls as IHLS
import intrabar_touch_runner as ITR
import intrabar_watchlist_export as IWE
import scan_htf as SHTF
import scan_ihs_long as SIL
import scan_v6 as SV6


# Real Binance SAPIENUSDT 15m bars covering 2026-12-18 09:00 .. 2026-12-19 17:00 Asia/Shanghai
SAPIEN_15M_BARS = [[1797554700000, 0.04244, 0.04284, 0.04232, 0.04238, 63359.9], [1797555600000, 0.0424, 0.04267, 0.0424, 0.04251, 374440.3], [1797556500000, 0.04254, 0.04266, 0.04246, 0.04246, 77443.4], [1797557400000, 0.04247, 0.04252, 0.04227, 0.04247, 437904.9], [1797558300000, 0.04244, 0.0426, 0.04244, 0.04246, 131552.9], [1797559200000, 0.04252, 0.04268, 0.04152, 0.04171, 398625.1], [1797560100000, 0.0417, 0.0419, 0.04067, 0.04151, 1228744.5], [1797561000000, 0.04155, 0.04162, 0.04118, 0.04118, 247903.1], [1797561900000, 0.0412, 0.04136, 0.04115, 0.04128, 150680.9], [1797562800000, 0.04126, 0.04149, 0.0412, 0.04146, 66379.4], [1797563700000, 0.04149, 0.04178, 0.04149, 0.04175, 151249.3], [1797564600000, 0.04176, 0.04192, 0.04165, 0.04165, 95018.0], [1797565500000, 0.04164, 0.04181, 0.04151, 0.04181, 67381.2], [1797566400000, 0.04182, 0.04212, 0.04179, 0.04187, 138937.8], [1797567300000, 0.0419, 0.04223, 0.0419, 0.04221, 71377.9], [1797568200000, 0.04217, 0.04218, 0.04194, 0.04214, 128363.4], [1797569100000, 0.0421, 0.04217, 0.04198, 0.04198, 75942.0], [1797570000000, 0.04196, 0.04202, 0.0416, 0.04169, 138719.5], [1797570900000, 0.04167, 0.04167, 0.04133, 0.04143, 266248.5], [1797571800000, 0.04148, 0.04169, 0.0414, 0.04169, 35795.5], [1797572700000, 0.04163, 0.04163, 0.04121, 0.04121, 22572.2], [1797573600000, 0.0412, 0.04125, 0.04094, 0.04108, 100724.3], [1797574500000, 0.04105, 0.04116, 0.04098, 0.04108, 33892.7], [1797575400000, 0.04108, 0.04126, 0.04102, 0.04114, 94423.1], [1797576300000, 0.04112, 0.0412, 0.04097, 0.04097, 91282.9], [1797577200000, 0.04107, 0.04113, 0.04094, 0.04113, 35863.3], [1797578100000, 0.04111, 0.04112, 0.04092, 0.04111, 109529.4], [1797579000000, 0.04114, 0.04116, 0.04103, 0.04109, 56113.8], [1797579900000, 0.04106, 0.04117, 0.04101, 0.0411, 37812.1], [1797580800000, 0.04113, 0.04118, 0.041, 0.04106, 164589.4], [1797581700000, 0.04104, 0.04116, 0.04094, 0.04094, 160875.7], [1797582600000, 0.04092, 0.04104, 0.04079, 0.04094, 276606.4], [1797583500000, 0.04092, 0.04109, 0.04077, 0.04105, 326374.5], [1797584400000, 0.0411, 0.04138, 0.04107, 0.04121, 112812.9], [1797585300000, 0.04124, 0.04177, 0.04124, 0.04172, 113280.3], [1797586200000, 0.04174, 0.04192, 0.0416, 0.04187, 53028.6], [1797587100000, 0.04187, 0.043, 0.04162, 0.043, 554441.1], [1797588000000, 0.04292, 0.04357, 0.0428, 0.04332, 288874.2], [1797588900000, 0.04335, 0.04358, 0.0429, 0.04314, 364379.5], [1797589800000, 0.04314, 0.0439, 0.04297, 0.04378, 620583.0], [1797590700000, 0.04379, 0.04462, 0.04373, 0.04401, 474928.1], [1797591600000, 0.04403, 0.0445, 0.04396, 0.04437, 393474.2], [1797592500000, 0.04437, 0.0447, 0.04365, 0.04398, 529546.9], [1797593400000, 0.04399, 0.04412, 0.04365, 0.0437, 175620.6], [1797594300000, 0.04374, 0.04423, 0.04368, 0.04413, 481221.6], [1797595200000, 0.04409, 0.04428, 0.04384, 0.0439, 146800.6], [1797596100000, 0.0439, 0.04391, 0.04293, 0.04305, 315061.2], [1797597000000, 0.04302, 0.04347, 0.04282, 0.04313, 448590.2], [1797597900000, 0.04312, 0.0432, 0.043, 0.04311, 97990.9], [1797598800000, 0.04311, 0.04327, 0.04302, 0.04313, 93232.3], [1797599700000, 0.04311, 0.04364, 0.04306, 0.04345, 156330.5], [1797600600000, 0.04347, 0.04347, 0.04312, 0.0433, 68083.6], [1797601500000, 0.0433, 0.04352, 0.04316, 0.04352, 196050.4], [1797602400000, 0.04349, 0.04371, 0.04338, 0.04338, 110427.8], [1797603300000, 0.0434, 0.04354, 0.04334, 0.04342, 31446.8], [1797604200000, 0.04345, 0.04364, 0.04316, 0.04352, 276281.3], [1797605100000, 0.04347, 0.04383, 0.04342, 0.04373, 144761.6], [1797606000000, 0.04372, 0.04397, 0.0437, 0.04397, 149147.2], [1797606900000, 0.04398, 0.0443, 0.04394, 0.04412, 210091.9], [1797607800000, 0.0441, 0.04429, 0.04399, 0.04411, 164629.9], [1797608700000, 0.04408, 0.0443, 0.04395, 0.0443, 108749.5], [1797609600000, 0.04432, 0.04435, 0.04364, 0.04378, 183471.1], [1797610500000, 0.0438, 0.044, 0.04376, 0.04391, 35781.0], [1797611400000, 0.04392, 0.04448, 0.04377, 0.04438, 142650.3], [1797612300000, 0.04439, 0.04448, 0.04426, 0.0444, 11644.1], [1797613200000, 0.04446, 0.04454, 0.0443, 0.04444, 70065.8], [1797614100000, 0.04446, 0.04461, 0.04422, 0.04422, 116307.4], [1797615000000, 0.04424, 0.04482, 0.04424, 0.04478, 170976.2], [1797615900000, 0.04478, 0.04478, 0.04444, 0.04461, 88003.6], [1797616800000, 0.04465, 0.04507, 0.04465, 0.04489, 263481.2], [1797617700000, 0.04494, 0.04553, 0.04485, 0.04488, 271356.2], [1797618600000, 0.04494, 0.04539, 0.04488, 0.0451, 377132.0], [1797619500000, 0.04508, 0.04536, 0.04488, 0.04531, 258463.4], [1797620400000, 0.04526, 0.04537, 0.04503, 0.04525, 117270.5], [1797621300000, 0.04531, 0.0456, 0.04523, 0.04554, 113534.4], [1797622200000, 0.04558, 0.04573, 0.04515, 0.04521, 160504.1], [1797623100000, 0.04519, 0.04522, 0.04502, 0.04506, 32662.6], [1797624000000, 0.04508, 0.04521, 0.04478, 0.0449, 285921.0], [1797624900000, 0.04491, 0.04524, 0.04491, 0.04498, 240658.6], [1797625800000, 0.04496, 0.04506, 0.04484, 0.04506, 65685.5], [1797626700000, 0.04508, 0.04514, 0.0446, 0.04483, 400013.0], [1797627600000, 0.04482, 0.04504, 0.04473, 0.04475, 44992.1], [1797628500000, 0.0448, 0.04482, 0.04479, 0.04479, 2374.2], [1797629400000, 0.04484, 0.04485, 0.04454, 0.04464, 68990.2], [1797630300000, 0.04464, 0.04482, 0.04454, 0.04473, 213410.0], [1797631200000, 0.04473, 0.04478, 0.04457, 0.04459, 66954.9], [1797632100000, 0.04459, 0.04464, 0.04443, 0.0446, 40643.3], [1797633000000, 0.0446, 0.0446, 0.04446, 0.04446, 24708.3], [1797633900000, 0.04444, 0.04446, 0.04437, 0.04444, 7494.3], [1797634800000, 0.04446, 0.04485, 0.04446, 0.04477, 280157.8], [1797635700000, 0.04477, 0.04497, 0.04471, 0.04473, 125122.1], [1797636600000, 0.04478, 0.045, 0.04476, 0.04479, 312226.9], [1797637500000, 0.04482, 0.04486, 0.04475, 0.04486, 58755.2], [1797638400000, 0.04485, 0.0449, 0.04451, 0.04451, 96781.8], [1797639300000, 0.04451, 0.04456, 0.04445, 0.04446, 36572.3], [1797640200000, 0.04446, 0.04482, 0.04446, 0.04468, 150086.2], [1797641100000, 0.04466, 0.04488, 0.04464, 0.04482, 153921.1], [1797642000000, 0.04483, 0.04483, 0.04453, 0.04454, 178554.3], [1797642900000, 0.04454, 0.04478, 0.04451, 0.0447, 78357.8], [1797643800000, 0.04466, 0.04485, 0.04455, 0.04476, 225611.4], [1797644700000, 0.04478, 0.04499, 0.0447, 0.04472, 47681.3], [1797645600000, 0.04474, 0.04476, 0.04458, 0.04465, 62676.3], [1797646500000, 0.04463, 0.04463, 0.04424, 0.04436, 72694.8], [1797647400000, 0.04436, 0.04442, 0.0442, 0.04431, 89427.4], [1797648300000, 0.04434, 0.04439, 0.04431, 0.04432, 16875.6], [1797649200000, 0.04435, 0.04452, 0.04421, 0.04435, 132754.9], [1797650100000, 0.04433, 0.04438, 0.04422, 0.04428, 32225.8], [1797651000000, 0.04426, 0.04427, 0.04406, 0.04412, 288683.9], [1797651900000, 0.0441, 0.04444, 0.04408, 0.04444, 86958.8], [1797652800000, 0.04444, 0.04483, 0.04436, 0.04477, 76930.5], [1797653700000, 0.04475, 0.04498, 0.0447, 0.04498, 44302.3], [1797654600000, 0.045, 0.04503, 0.04466, 0.04466, 80685.6], [1797655500000, 0.04466, 0.04466, 0.04451, 0.04455, 12295.9], [1797656400000, 0.04452, 0.04454, 0.04438, 0.04451, 57824.1], [1797657300000, 0.04451, 0.04457, 0.04442, 0.0445, 22768.0], [1797658200000, 0.04448, 0.04462, 0.04444, 0.04458, 2137.0], [1797659100000, 0.04464, 0.04469, 0.0444, 0.0444, 99933.7], [1797660000000, 0.0444, 0.04441, 0.04426, 0.04427, 112640.3], [1797660900000, 0.0443, 0.04434, 0.04413, 0.0442, 61794.7], [1797661800000, 0.0442, 0.04432, 0.04415, 0.04423, 91662.7], [1797662700000, 0.04425, 0.04425, 0.04412, 0.04414, 40151.1], [1797663600000, 0.04413, 0.04413, 0.044, 0.04408, 55074.2], [1797664500000, 0.04412, 0.04424, 0.04412, 0.04421, 15410.6], [1797665400000, 0.04426, 0.04452, 0.04426, 0.04452, 407098.9], [1797666300000, 0.04454, 0.04468, 0.04451, 0.0446, 113723.9], [1797667200000, 0.04461, 0.04486, 0.04461, 0.04467, 20060.8], [1797668100000, 0.04467, 0.04472, 0.04446, 0.04454, 75976.3], [1797669000000, 0.04456, 0.0448, 0.04455, 0.04476, 108921.7], [1797669900000, 0.0448, 0.04502, 0.04477, 0.04502, 118553.4], [1797670800000, 0.04504, 0.04515, 0.04464, 0.04464, 188945.6]]

L_MS = 1797633900000
LT_MS = 1797636600000
H_MS = 1797651000000
RT_MS = 1797654600000
R_STALE_MS = 1797660000000
BRK_MS = 1797670800000


def _df_from_bars(bars_list, *, closed_until_ms: int | None = None, mirror_short: bool = False) -> pd.DataFrame:
    rows = []
    shift = 0.10
    for ms, o, h, l, c, v in bars_list:
        if mirror_short:
            o, h, l, c = shift - o, shift - l, shift - h, shift - c
        rows.append(dict(open_time=int(ms), open=float(o), high=float(h), low=float(l), close=float(c), volume=float(v)))
    df = pd.DataFrame(rows)
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["rsi"] = 45.0
    df["macd"] = -0.001
    df["macd_sig"] = 0.0
    df["macd_hist"] = -0.001
    if closed_until_ms is not None:
        df["closed"] = df["open_time"] <= int(closed_until_ms)
    return df.reset_index(drop=True)


def test_sapien_ihs_real_bars_filtered_and_not_in_watch_buf():
    df_closed = _df_from_bars([b for b in SAPIEN_15M_BARS if b[0] < BRK_MS])
    rows = SIL.detect(df_closed)
    # H=11:30 must NOT appear in detected rows or IHS_WATCH_BUF
    assert not any(int(df_closed["open_time"].iloc[int(r["H"])]) == H_MS for r in rows)
    assert not any(int(s["H_ms"]) == H_MS for s in SIL.IHS_WATCH_BUF)
    # intrabar_watchlist_export must NOT export H=11:30 either
    exported = IWE.structures_from_ihs_df(df_closed, exchange="binance", symbol="SAPIENUSDT")
    assert not any(int(e["H_ms"]) == H_MS for e in exported)


def test_sapien_ihs_stale_watchlist_entry_blocked_at_intrabar_touch():
    df_live = _df_from_bars(SAPIEN_15M_BARS, closed_until_ms=BRK_MS - 900_000)
    stale_entry = ITR.build_watchlist_entry(
        exchange="binance", symbol="SAPIENUSDT", side="long", pattern="ihs",
        timeframe="15m",
        L_ms=L_MS, H_ms=H_MS, R_ms=R_STALE_MS, lt_ms=LT_MS, rt_ms=RT_MS,
        y1=0.04500, y2=0.04503, close_break_delivered=False,
    )
    ledger = {}
    events = ITR.check_structure(stale_entry, df_live, ledger)
    assert not any(ev.get("kind") == "touch" for ev in events)
    rec = ledger.get(stale_entry["structure_key"]) or {}
    assert rec.get("rs_structure_invalid") is True
    assert "头部" in str(rec.get("rs_structure_invalid_reason") or "")


def test_sapien_short_mirror_filtered_across_all_paths():
    df_closed = _df_from_bars([b for b in SAPIEN_15M_BARS if b[0] < BRK_MS], mirror_short=True)
    rows_15m = SV6.detect_15m("SAPIENUSDT", df_closed, None)
    assert not any(int(df_closed["open_time"].iloc[int(r["H"])]) == H_MS for r in rows_15m)
    assert not any(int(s["H_ms"]) == H_MS for s in SV6.WATCH_STRUCTURES_BUF)

    rows_htf = SHTF.detect(df_closed)
    assert not any(int(df_closed["open_time"].iloc[int(r["H"])]) == H_MS for r in rows_htf)

    exported = IWE.structures_from_short_df(df_closed, exchange="binance", symbol="SAPIENUSDT")
    assert not any(int(e["H_ms"]) == H_MS for e in exported)

    df_live = _df_from_bars(SAPIEN_15M_BARS, closed_until_ms=BRK_MS - 900_000, mirror_short=True)
    stale_entry = ITR.build_watchlist_entry(
        exchange="binance", symbol="SAPIENUSDT", side="short", pattern="hs",
        timeframe="15m",
        L_ms=L_MS, H_ms=H_MS, R_ms=R_STALE_MS, lt_ms=LT_MS, rt_ms=RT_MS,
        y1=0.10 - 0.04500, y2=0.10 - 0.04503, close_break_delivered=False,
    )
    ledger = {}
    events = ITR.check_structure(stale_entry, df_live, ledger)
    assert not any(ev.get("kind") == "touch" for ev in events)
    rec = ledger.get(stale_entry["structure_key"]) or {}
    assert rec.get("rs_structure_invalid") is True
    assert "头部" in str(rec.get("rs_structure_invalid_reason") or "")


def _synthetic_hs_df(n=120, *, side="short", extra_rs_bar_val=None, equal_head=False):
    # Build clean HS top (or IHS bottom via flip) with L=50, lt=56, H=62, rt=68, R=74, touch=80
    base_ms = 1797600000000
    high = np.full(n, 100.0)
    low = np.full(n, 99.0)
    opn = np.full(n, 99.5)
    close = np.full(n, 99.5)
    # L=50, lt=56, H=62, rt=68, R=74
    high[50], low[50] = 104.0, 102.5
    high[56], low[56] = 100.0, 98.0
    high[62], low[62] = 108.0, 106.0
    high[68], low[68] = 100.0, 98.0
    high[74], low[74] = 103.5, 102.0
    if equal_head:
        high[76] = 108.0  # equals H
    elif extra_rs_bar_val is not None:
        high[76] = float(extra_rs_bar_val)  # higher than R=103.5, still below H=108.0
    # forming touch bar at 80 breaking below neck 98.0
    opn[80], high[80], low[80], close[80] = 98.5, 98.6, 97.5, 97.8

    if side == "long":
        shift = 200.0
        o2, h2, l2, c2 = shift - opn, shift - low, shift - high, shift - close
        opn, high, low, close = o2, h2, l2, c2

    df = pd.DataFrame({
        "open_time": [base_ms + i * 900_000 for i in range(n)],
        "open": opn, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
        "atr": np.full(n, 1.0),
        "closed": [i < 80 for i in range(n)],
    })
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df


def test_superseded_rs_and_equal_head_rejected_both_sides():
    for side in ("short", "long"):
        # 1. Newer extreme between R and touch (even without breaching head) rejects stale R
        df_sup = _synthetic_hs_df(side=side, extra_rs_bar_val=105.0)
        ix = dict(L=50, lt=56, H=62, rt=68, R=74)
        reason = ITR.rs_structure_invalid_reason({"side": side}, df_sup, ix, touch_i=80)
        assert reason is not None and "右肩" in reason

        # 2. Equal-to-head bar after H rejects structure
        df_eq = _synthetic_hs_df(side=side, equal_head=True)
        reason_eq = ITR.rs_structure_invalid_reason({"side": side}, df_eq, ix, touch_i=80)
        assert reason_eq is not None and "头部" in reason_eq

        # 3. Positive control: valid structure passes rs_structure_invalid_reason & geo
        df_ok = _synthetic_hs_df(side=side)
        assert ITR.rs_structure_invalid_reason({"side": side}, df_ok, ix, touch_i=80) is None
        h_arr = df_ok["high"].to_numpy(float)
        l_arr = df_ok["low"].to_numpy(float)
        a_arr = df_ok["atr"].to_numpy(float)
        if side == "short":
            assert SV6.geo_head(h_arr, l_arr, 50, 62, 74) is not None
            assert SHTF.price_geometry(h_arr, l_arr, a_arr, 50, 62, 74) is not None
            # Equal-to-head inside [L, R] rejected by geo_head & price_geometry
            h_bad = h_arr.copy(); h_bad[74] = h_bad[62]
            assert SV6.geo_head(h_bad, l_arr, 50, 62, 74) is None
            assert SHTF.price_geometry(h_bad, l_arr, a_arr, 50, 62, 74) is None
        else:
            assert IHLS.geo_ihs(h_arr, l_arr, 50, 62, 74) is not None
            l_bad = l_arr.copy(); l_bad[74] = l_bad[62]
            assert IHLS.geo_ihs(h_arr, l_bad, 50, 62, 74) is None
