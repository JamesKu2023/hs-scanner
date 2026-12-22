"""T-62: 一/二/三次入场量化佐证（0–100 分四维评分）。

第二次/第三次（反攻颈线失败、反攻右肩失败、二次破颈）：
  结构≤35 / K线≤25 / 量能≤20 / 指标≤20
  硬门：第二次≥55、第三次≥60；≥2 独立维度；且必须含结构或K线之一
  严格拦截单根缩量小阴/小阳

第一次（连续3根站稳颈下/颈上）：
  站稳质量≤35 / 量能≤25 / 动量≤25 / 低周期无强反向≤15
  硬门：≥55；≥2 维度；无强反向阻挡

做空逻辑写在本模块；倒头肩做多由上游镜像 K 线后复用。
不下单。不改官方止损 / RR_MIN / 夹角门 / 未回踩不追。
"""
from __future__ import annotations

from typing import Any

# ---- thresholds ----
SECOND_ENTRY_MIN = 55
THIRD_ENTRY_MIN = 60
FIRST_ENTRY_MIN = 55

STRUCT_CAP = 35
CANDLE_CAP = 25
VOLUME_CAP = 20
INDICATOR_CAP = 20

FIRST_HOLD_CAP = 35
FIRST_VOL_CAP = 25
FIRST_MOM_CAP = 25
FIRST_NO_REV_CAP = 15

VOL_BASE_N = 20
PIVOT_L = 2
PIVOT_R = 2


# ---- shared light indicators (duplicated lightly to keep module standalone) ----
def _ema(xs: list[float], n: int) -> list[float | None]:
    if not xs or n <= 0:
        return [None] * len(xs)
    out: list[float | None] = [None] * len(xs)
    a = 2.0 / (n + 1)
    s = 0.0
    for i, v in enumerate(xs):
        s = v if i == 0 else a * v + (1 - a) * s
        out[i] = s
    return out


def _rsi(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < 2:
        return out
    diffs = [0.0] + [closes[i] - closes[i - 1] for i in range(1, n)]
    ups = [max(d, 0.0) for d in diffs]
    dns = [max(-d, 0.0) for d in diffs]
    a = 1.0 / period
    au = ups[0]
    ad = dns[0]
    for i in range(n):
        au = a * ups[i] + (1 - a) * au
        ad = a * dns[i] + (1 - a) * ad
        if i == 0:
            out[i] = None
            continue
        if ad == 0:
            out[i] = 100.0 if au > 0 else 50.0
        else:
            rs = au / ad
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def _macd(closes: list[float], fast: int = 12, slow: int = 26, signal: int = 9):
    ef = _ema(closes, fast)
    es = _ema(closes, slow)
    line: list[float | None] = []
    for a, b in zip(ef, es):
        if a is None or b is None:
            line.append(None)
        else:
            line.append(a - b)
    line_f = [0.0 if v is None else v for v in line]
    sig = _ema(line_f, signal)
    hist: list[float | None] = []
    for a, b in zip(line, sig):
        if a is None or b is None:
            hist.append(None)
        else:
            hist.append(a - b)
    return line, sig, hist


def _vol_ma(vols: list[float], n: int = VOL_BASE_N) -> list[float | None]:
    out: list[float | None] = [None] * len(vols)
    for i in range(len(vols)):
        if i < n:
            continue
        window = vols[i - n : i]
        out[i] = sum(window) / n if window else None
    return out


def _ohlc_cols(bars: list):
    o = [float(b[1]) for b in bars]
    h = [float(b[2]) for b in bars]
    l = [float(b[3]) for b in bars]
    c = [float(b[4]) for b in bars]
    v = [float(b[5]) if len(b) > 5 and b[5] is not None else 0.0 for b in bars]
    return o, h, l, c, v


def _body(o, c):
    return abs(c - o)


# ---- pivots ----
def pivot_highs(highs: list[float], left: int = PIVOT_L, right: int = PIVOT_R) -> list[int]:
    out = []
    for i in range(left, len(highs) - right):
        window_l = highs[i - left : i]
        window_r = highs[i + 1 : i + right + 1]
        if not window_l or not window_r:
            continue
        if highs[i] > max(window_l) and highs[i] >= max(window_r):
            out.append(i)
    return out


def pivot_lows(lows: list[float], left: int = PIVOT_L, right: int = PIVOT_R) -> list[int]:
    out = []
    for i in range(left, len(lows) - right):
        window_l = lows[i - left : i]
        window_r = lows[i + 1 : i + right + 1]
        if not window_l or not window_r:
            continue
        if lows[i] < min(window_l) and lows[i] <= min(window_r):
            out.append(i)
    return out


# ---- structure: mini H&S / 5-wave / BOS ----
def detect_mini_head_shoulders(bars: list, end_i: int, lookback: int = 48) -> dict | None:
    """Local LS-H-RS + neck break on/before end_i. Short (bearish) geometry."""
    if end_i < 10 or not bars:
        return None
    start = max(0, end_i - lookback)
    o, h, l, c, v = _ohlc_cols(bars)
    # prefer tight pivots (L=R=1), then standard, then prominence fallback
    hs = [start + i for i in pivot_highs(h[start : end_i + 1], left=1, right=1)]
    if len(hs) < 3:
        hs = [start + i for i in pivot_highs(h[start : end_i + 1], left=2, right=2)]
    if len(hs) < 3:
        idxs = list(range(start + 1, end_i))
        idxs.sort(key=lambda i: h[i], reverse=True)
        cand = []
        for i in idxs:
            if all(abs(i - j) >= 2 for j in cand):
                cand.append(i)
            if len(cand) >= 6:
                break
        hs = sorted(cand)
    best = None
    for a in range(len(hs)):
        for b in range(a + 1, len(hs)):
            for d in range(b + 1, len(hs)):
                i_ls, i_h, i_rs = hs[a], hs[b], hs[d]
                if not (h[i_h] > h[i_ls] and h[i_h] > h[i_rs]):
                    continue
                # shoulders not wildly asymmetric vs head span
                span = h[i_h] - min(h[i_ls], h[i_rs])
                if span <= 0:
                    continue
                if abs(h[i_ls] - h[i_rs]) / span > 0.85:
                    continue
                # head must clearly dominate both shoulders
                if h[i_h] < max(h[i_ls], h[i_rs]) * 1.01:
                    continue
                if i_h - i_ls < 1 or i_rs - i_h < 1:
                    continue
                t1 = min(range(i_ls, i_h + 1), key=lambda i: l[i])
                t2 = min(range(i_h, i_rs + 1), key=lambda i: l[i])
                neck = (l[t1] + l[t2]) / 2.0
                if neck >= min(h[i_ls], h[i_rs]):
                    continue
                broke_i = None
                for i in range(i_rs, end_i + 1):
                    if c[i] < neck:
                        broke_i = i
                        break
                if broke_i is None:
                    continue
                score_like = (h[i_h] - neck) / max(h[i_h], 1e-12)
                cand = dict(
                    name="小级别头肩顶",
                    ls=h[i_ls], head=h[i_h], rs=h[i_rs],
                    ls_i=i_ls, head_i=i_h, rs_i=i_rs,
                    neck=neck, break_i=broke_i,
                    break_ts=bars[broke_i][0] if broke_i < len(bars) else None,
                    detail=(
                        f"小级别头肩顶 LS={h[i_ls]:.8g} H={h[i_h]:.8g} RS={h[i_rs]:.8g} "
                        f"小颈={neck:.8g} 已收盘破小颈"
                    ),
                    _rank=score_like,
                )
                if best is None or cand["_rank"] > best["_rank"]:
                    best = cand
    if best:
        best.pop("_rank", None)
    return best


def detect_five_wave_top(bars: list, end_i: int, lookback: int = 48) -> dict | None:
    """5-wave rally then failure: W3>W1, W4 above W1 start zone, W5 then breaks W4 low."""
    if end_i < 12 or not bars:
        return None
    start = max(0, end_i - lookback)
    o, h, l, c, v = _ohlc_cols(bars)
    ph = [start + i for i in pivot_highs(h[start : end_i + 1])]
    pl = [start + i for i in pivot_lows(l[start : end_i + 1])]
    if len(ph) < 3 or len(pl) < 2:
        return None
    # try combinations of 3 highs + intervening lows
    for i1 in range(len(ph)):
        for i3 in range(i1 + 1, len(ph)):
            for i5 in range(i3 + 1, len(ph)):
                w1, w3, w5 = ph[i1], ph[i3], ph[i5]
                if not (h[w3] > h[w1]):
                    continue
                # lows between
                lows_12 = [j for j in pl if w1 < j < w3]
                lows_34 = [j for j in pl if w3 < j < w5]
                if not lows_12 or not lows_34:
                    continue
                w2 = min(lows_12, key=lambda j: l[j])
                w4 = min(lows_34, key=lambda j: l[j])
                # start of wave1 ≈ prior low before w1
                prior_lows = [j for j in pl if j < w1] or [start]
                w0 = max(prior_lows)
                # W4 should not break W1 start core (allow tiny pierce)
                if l[w4] < l[w0] * 0.998:
                    continue
                # W5 then fails: close below W4 low after w5
                fail_i = None
                for i in range(w5, end_i + 1):
                    if c[i] < l[w4]:
                        fail_i = i
                        break
                # or momentum decay: w5 high not much above w3 and close weak
                decay = h[w5] <= h[w3] * 1.002 and c[end_i] < (h[w5] + l[w5]) / 2
                if fail_i is None and not decay:
                    continue
                return dict(
                    name="小级别五浪顶",
                    w1=h[w1], w3=h[w3], w5=h[w5], w4_low=l[w4],
                    fail_i=fail_i if fail_i is not None else end_i,
                    detail=(
                        f"小级别五浪顶 W1={h[w1]:.8g} W3={h[w3]:.8g} W5={h[w5]:.8g} "
                        f"W4低={l[w4]:.8g}"
                        + (" 已跌破W4低" if fail_i is not None else " 五浪冲高动能衰减")
                    ),
                )
    return None



def detect_bullish_impulse_advance(
    bars: list,
    end_i: int,
    *,
    neck: float | None = None,
    lookback: int = 60,
) -> dict | None:
    """T-63: detect LTF 5-wave *up* impulse that invalidates "retest-fail" shorts.

    Heuristic (short-side risk): after a neck break, a clean bullish impulse has
    W3 thrusting through neck with volume, W4 holding above W1 high and neck,
    and W5 making a new high. Such structure is a long impulse — never treat W4
    dip as 反攻失败.
    """
    if end_i < 10 or not bars:
        return None
    start = max(0, end_i - lookback)
    o, h, l, c, v = _ohlc_cols(bars)
    ph = pivot_highs(h[start: end_i + 1], left=1, right=1)
    pl = pivot_lows(l[start: end_i + 1], left=1, right=1)
    # remap to absolute indices
    ph = [start + i for i in ph]
    pl = [start + i for i in pl]
    if len(ph) < 3 or len(pl) < 2:
        return None
    # take last three pivot highs as W1/W3/W5 candidates (increasing)
    cand = None
    for a in range(len(ph) - 2):
        for b in range(a + 1, len(ph) - 1):
            for d in range(b + 1, len(ph)):
                w1, w3, w5 = ph[a], ph[b], ph[d]
                if not (h[w1] < h[w3] and h[w5] >= h[w3] * 0.985):
                    # allow W5 slightly below W3 for truncation, but prefer W5 >= W3*0.985
                    if h[w5] < h[w1]:
                        continue
                if not (h[w3] > h[w1]):
                    continue
                # W2 between w1-w3, W4 between w3-w5
                mids2 = [i for i in pl if w1 < i < w3]
                mids4 = [i for i in pl if w3 < i < w5]
                if not mids2 or not mids4:
                    continue
                w2 = min(mids2, key=lambda i: l[i])
                w4 = min(mids4, key=lambda i: l[i])
                # impulse rules: W2 above W1 start proxy; W4 above W1 high; W3 longest
                if l[w2] >= h[w1]:
                    continue
                if l[w4] <= h[w1]:
                    continue  # W4 must hold above W1 high
                if neck is not None:
                    try:
                        nk = float(neck)
                    except Exception:
                        nk = None
                    if nk is not None and l[w4] < nk:
                        continue  # W4 must hold neck as support
                len1 = h[w1] - l[w2]
                len3 = h[w3] - l[w2]
                len5 = h[w5] - l[w4]
                if len3 < max(len1, 1e-12) * 1.05 and h[w3] <= h[w1]:
                    continue
                # volume: W3 leg avg vol >= 1.1 * prior
                v3 = sum(v[i] for i in range(w2, w3 + 1)) / max(1, (w3 - w2 + 1))
                v1 = sum(v[i] for i in range(max(start, w1 - (w3 - w2)), w1 + 1)) / max(1, (w3 - w2 + 1))
                vol_ok = v3 >= v1 * 1.05 if v1 > 0 else True
                score = 0
                score += 25 if h[w3] > h[w1] else 0
                score += 25 if l[w4] > h[w1] else 0
                score += 20 if (neck is None or l[w4] >= float(neck)) else 0
                score += 15 if vol_ok else 0
                score += 15 if h[w5] >= h[w3] * 0.99 else 5
                if score < 60:
                    continue
                item = dict(
                    name="低周期五浪上涨推动",
                    w1=w1, w2=w2, w3=w3, w4=w4, w5=w5,
                    score=score,
                    vol_ok=vol_ok,
                    note=(
                        f"低周期五浪推动 W1={h[w1]:.8g} W3={h[w3]:.8g} W5={h[w5]:.8g}；"
                        f"W4低={l[w4]:.8g} 守住W1高={h[w1]:.8g}"
                        + (f"与颈={float(neck):.8g}" if neck is not None else "")
                        + ("；3浪放量" if vol_ok else "")
                        + " —— 不得把第4浪回踩当反攻失败；谨防扫右肩止损"
                    ),
                )
                if cand is None or item["score"] > cand["score"] or item["w5"] > cand["w5"]:
                    cand = item
    return cand


def detect_bos_break(bars: list, end_i: int, lookback: int = 24) -> dict | None:
    """Break of structure: close below prior significant swing low of the rally."""
    if end_i < 6 or not bars:
        return None
    start = max(0, end_i - lookback)
    o, h, l, c, v = _ohlc_cols(bars)
    # local rally high
    hi_i = max(range(start, end_i + 1), key=lambda i: h[i])
    if hi_i <= start + 1:
        return None
    # swing low before that high
    pl = [start + i for i in pivot_lows(l[start : hi_i + 1])]
    if not pl:
        sl_i = min(range(start, hi_i), key=lambda i: l[i])
    else:
        sl_i = pl[-1]
    level = l[sl_i]
    if c[end_i] < level and o[end_i] > c[end_i]:
        drop = (level - c[end_i]) / max(level, 1e-12)
        if drop >= 0.0005:  # meaningful
            return dict(
                name="微结构破坏BOS",
                level=level,
                detail=f"微结构破坏BOS 跌破反攻段前低 {level:.8g}（收盘 {c[end_i]:.8g}）",
            )
    # small double top break
    ph = [start + i for i in pivot_highs(h[start : end_i + 1])]
    if len(ph) >= 2:
        a, b = ph[-2], ph[-1]
        if abs(h[a] - h[b]) / max(h[a], 1e-12) <= 0.01:
            mid_low = min(l[a : b + 1])
            if c[end_i] < mid_low:
                return dict(
                    name="小双顶破颈",
                    level=mid_low,
                    detail=f"小双顶破颈 跌破两顶间低点 {mid_low:.8g}",
                )
    return None


def score_structure(bars: list, end_i: int) -> tuple[int, list[str], list[dict]]:
    hits: list[dict] = []
    notes: list[str] = []
    pts = 0
    hs = detect_mini_head_shoulders(bars, end_i)
    if hs:
        hits.append(hs)
        notes.append(hs["detail"])
        pts += 25
    fw = detect_five_wave_top(bars, end_i)
    if fw:
        hits.append(fw)
        notes.append(fw["detail"])
        pts += 20
    bos = detect_bos_break(bars, end_i)
    if bos:
        hits.append(bos)
        notes.append(bos["detail"])
        pts += 15
    return min(STRUCT_CAP, pts), notes, hits


# ---- candle point scoring (reuse names compatible with T-60) ----
def _engulfing_bear(o, h, l, c, i) -> bool:
    if i < 1:
        return False
    return c[i] < o[i] and o[i - 1] < c[i - 1] and o[i] >= c[i - 1] and c[i] <= o[i - 1]


def _dark_cloud(o, h, l, c, i) -> bool:
    if i < 1:
        return False
    if not (c[i] < o[i] and c[i - 1] > o[i - 1]):
        return False
    mid = (o[i - 1] + c[i - 1]) / 2
    return o[i] > c[i - 1] and c[i] < mid and c[i] > o[i - 1]


def _shooting_star(o, h, l, c, i) -> bool:
    body = _body(o[i], c[i])
    upper = h[i] - max(o[i], c[i])
    lower = min(o[i], c[i]) - l[i]
    rng = h[i] - l[i]
    if rng <= 0:
        return False
    return upper >= 2 * max(body, rng * 0.05) and lower <= max(body, rng * 0.1) and c[i] <= o[i] + body * 0.25


def _long_upper_reject(o, h, l, c, i) -> bool:
    rng = h[i] - l[i]
    if rng <= 0:
        return False
    upper = h[i] - max(o[i], c[i])
    body = _body(o[i], c[i])
    return upper >= 1.5 * max(body, rng * 0.08) and c[i] < (h[i] + l[i]) / 2 and c[i] <= o[i]


def _evening_star(o, h, l, c, i) -> bool:
    if i < 2:
        return False
    b0 = _body(o[i - 2], c[i - 2])
    b1 = _body(o[i - 1], c[i - 1])
    if not (c[i - 2] > o[i - 2] and b0 > 0):
        return False
    if b1 > b0 * 0.5:
        return False
    return c[i] < o[i] and c[i] < (o[i - 2] + c[i - 2]) / 2


def _pierce_reject_impulse(o, h, l, c, i) -> bool:
    """Significant rally-then-reject: upper wick / close back ≤ mid of bar range, amplitude ≥0.3%."""
    rng = h[i] - l[i]
    if rng <= 0:
        return False
    amp = rng / max(c[i], 1e-12)
    upper = h[i] - max(o[i], c[i])
    if amp < 0.003:
        return False
    return upper / rng >= 0.45 and c[i] <= (h[i] + l[i]) / 2


CANDLE_POINTS = {
    "看跌吞没": 22,
    "黄昏星": 20,
    "乌云盖顶": 18,
    "射击之星": 16,
    "显著冲高回落": 14,
    "长上影受阻": 12,
}


def detect_scored_candles(bars: list, i: int) -> list[tuple[str, int]]:
    if i < 0 or i >= len(bars):
        return []
    o, h, l, c, v = _ohlc_cols(bars)
    checks = [
        ("看跌吞没", _engulfing_bear),
        ("乌云盖顶", _dark_cloud),
        ("黄昏星", _evening_star),
        ("射击之星", _shooting_star),
        ("长上影受阻", _long_upper_reject),
        ("显著冲高回落", _pierce_reject_impulse),
    ]
    out = []
    for name, fn in checks:
        try:
            if fn(o, h, l, c, i):
                out.append((name, CANDLE_POINTS[name]))
        except Exception:
            pass
    return out


def score_candles(bars: list, end_i: int, look: int = 4) -> tuple[int, list[str]]:
    notes: list[str] = []
    pts = 0
    start = max(0, end_i - look + 1)
    seen = set()
    for i in range(start, end_i + 1):
        for name, p in detect_scored_candles(bars, i):
            if name in seen:
                continue
            seen.add(name)
            pts += p
            notes.append(f"{name}(+{p})")
    return min(CANDLE_CAP, pts), notes


def score_volume(bars: list, end_i: int) -> tuple[int, list[str]]:
    notes: list[str] = []
    if end_i < 0 or end_i >= len(bars):
        return 0, notes
    o, h, l, c, vols = _ohlc_cols(bars)
    vma = _vol_ma(vols)
    base = vma[end_i]
    pts = 0
    if not base or base <= 0:
        notes.append("量能基线不足")
        return 0, notes
    r = vols[end_i] / base
    if r >= 1.5:
        pts += 18
        notes.append(f"反打放量 量比{r:.2f}×(≥1.5,+18)")
    elif r >= 1.25:
        pts += 14
        notes.append(f"反打放量 量比{r:.2f}×(≥1.25,+14)")
    else:
        notes.append(f"确认棒量比{r:.2f}×未达1.25")
    # bounce shrink then expand
    if end_i >= 2 and vma[end_i - 1]:
        prev_r = vols[end_i - 1] / vma[end_i - 1]
        if prev_r <= 0.8 and r >= 1.25:
            pts += 4
            notes.append(f"反攻缩量({prev_r:.2f}×)+转弱放量(+4)")
    # price up / vol down divergence near local high
    if end_i >= 3:
        hi_now = h[end_i]
        hi_prev = max(h[end_i - 3 : end_i])
        v_now = vols[end_i]
        v_prev = max(vols[end_i - 3 : end_i]) or 1e-12
        if hi_now >= hi_prev and v_now < v_prev * 0.85 and r < 1.1:
            pts += 8
            notes.append(f"冲高缩量背离(+8)")
    return min(VOLUME_CAP, pts), notes


def _normalized_score_bars(bars: list) -> list:
    try:
        import ltf_indicator_guard as _LIG
        return _LIG.prepare_ltf_bars(bars)
    except Exception:
        return list(bars or [])


def score_indicators(bars: list, end_i: int) -> tuple[int, list[str]]:
    notes: list[str] = []
    bars = _normalized_score_bars(bars)
    if end_i >= len(bars):
        end_i = len(bars) - 1
    if end_i < 5 or end_i >= len(bars):
        return 0, ["指标样本不足"]
    o, h, l, c, v = _ohlc_cols(bars)
    _line, _sig, hist = _macd(c)
    rsi = _rsi(c, 14)
    ema9 = _ema(c, 9)
    ema21 = _ema(c, 21)
    pts = 0
    h0, h1 = hist[end_i], hist[end_i - 1]
    h2 = hist[end_i - 2] if end_i >= 2 else None
    if h0 is not None and h1 is not None:
        if h1 > 0 and h0 <= 0:
            pts += 12
            notes.append("MACD柱翻绿/死叉(+12)")
        elif h2 is not None and h0 < h1 < h2 and h2 > 0 and (h2 - h0) >= max(abs(h2) * 0.5, 1e-8):
            pts += 8
            notes.append("MACD柱连续缩短(+8)")
    r0 = rsi[end_i]
    peak = None
    peak_i = None
    for j in range(max(0, end_i - 6), end_i + 1):
        rj = rsi[j]
        if rj is None:
            continue
        if peak is None or rj > peak:
            peak, peak_i = rj, j
    if r0 is not None and peak is not None and peak_i is not None and peak_i < end_i:
        if peak >= 70 and (peak - r0) >= 5:
            pts += 10
            notes.append(f"RSI超买回落 {peak:.1f}→{r0:.1f}(+10)")
        if end_i >= 4:
            i_prev = max(0, end_i - 4)
            if rsi[i_prev] is not None and h[end_i] >= h[i_prev] and r0 < rsi[i_prev] - 3 and peak >= 65:
                pts += 10
                notes.append("RSI顶背离(+10)")
    if r0 is not None and r0 < 50 and (rsi[end_i - 1] or 50) >= 50:
        pts += 6
        notes.append(f"RSI下穿50轴→{r0:.1f}(+6)")
    e9, e21 = ema9[end_i], ema21[end_i]
    try:
        import ltf_indicator_guard as _LIG
        ref_px = c[end_i]
        e9 = _LIG.guard_ema(e9, ref_px, name="EMA9")
        e21 = _LIG.guard_ema(e21, ref_px, name="EMA21")
    except Exception:
        pass
    if e9 is not None and c[end_i] < e9:
        pts += 5
        notes.append(f"跌破EMA9({e9:.8g})(+5)")
    if e21 is not None and c[end_i] < e21:
        pts += 5
        notes.append(f"跌破EMA21({e21:.8g})(+5)")
    if not notes:
        notes.append(
            f"MACD柱={None if h0 is None else round(h0, 5)}、"
            f"RSI={None if r0 is None else round(r0, 1)}（未见明确拐头）"
        )
    return min(INDICATOR_CAP, pts), notes


def _is_tiny_shrink_bar(bars: list, end_i: int) -> bool:
    """Single tiny shrink candle should never alone pass."""
    if end_i < 1 or end_i >= len(bars):
        return False
    o, h, l, c, vols = _ohlc_cols(bars)
    rng = h[end_i] - l[end_i]
    body = abs(c[end_i] - o[end_i])
    if rng <= 0:
        return True
    amp = rng / max(c[end_i], 1e-12)
    vma = _vol_ma(vols)
    base = vma[end_i]
    shrink = bool(base and base > 0 and vols[end_i] / base < 0.9)
    tiny = amp < 0.0025 and body / rng < 0.55
    return tiny and shrink


def score_retest_fail_on_bars(
    bars: list,
    end_i: int,
    *,
    entry_tier: str = "second",
    neck: float | None = None,
) -> dict:
    """Score one LTF series. entry_tier: second|third."""
    bars = _normalized_score_bars(bars)
    if end_i >= len(bars):
        end_i = len(bars) - 1
    thr = THIRD_ENTRY_MIN if entry_tier == "third" else SECOND_ENTRY_MIN
    s_pts, s_notes, s_hits = score_structure(bars, end_i)
    c_pts, c_notes = score_candles(bars, end_i)
    v_pts, v_notes = score_volume(bars, end_i)
    i_pts, i_notes = score_indicators(bars, end_i)
    total = s_pts + c_pts + v_pts + i_pts
    dims = {
        "structure": s_pts > 0,
        "candle": c_pts > 0,
        "volume": v_pts > 0,
        "indicator": i_pts > 0,
    }
    n_dims = sum(1 for x in dims.values() if x)
    must_struct_or_candle = dims["structure"] or dims["candle"]
    tiny = _is_tiny_shrink_bar(bars, end_i)
    impulse = detect_bullish_impulse_advance(bars, end_i, neck=neck)
    ok = (
        total >= thr
        and n_dims >= 2
        and must_struct_or_candle
        and not (tiny and s_pts == 0 and c_pts < 14)
        and impulse is None
    )
    reasons = []
    if not must_struct_or_candle:
        reasons.append("缺结构佐证与K线反转")
    if n_dims < 2:
        reasons.append(f"仅命中{n_dims}维")
    if total < thr:
        reasons.append(f"总分{total}<门槛{thr}")
    if tiny and s_pts == 0 and c_pts < 14:
        reasons.append("单根缩量小阴/弱形态拦截")
        ok = False
    if impulse is not None:
        reasons.append("低周期呈五浪推动反攻，第4浪回踩不可当反攻失败")
        ok = False
    return {
        "ok": ok,
        "total": total,
        "threshold": thr,
        "entry_tier": entry_tier,
        "dims": dims,
        "n_dims": n_dims,
        "scores": {
            "structure": s_pts,
            "candle": c_pts,
            "volume": v_pts,
            "indicator": i_pts,
        },
        "notes": {
            "structure": s_notes,
            "candle": c_notes,
            "volume": v_notes,
            "indicator": i_notes,
        },
        "structure_hits": s_hits,
        "reject_reasons": reasons,
        "impulse_advance": impulse,
        "impulse_block": impulse is not None,
    }


def merge_retest_scores(per_tf_scores: dict[str, dict], *, entry_tier: str) -> dict:
    """Take best total across LTFs; union notes/dims."""
    thr = THIRD_ENTRY_MIN if entry_tier == "third" else SECOND_ENTRY_MIN
    if not per_tf_scores:
        return {
            "ok": False,
            "total": 0,
            "threshold": thr,
            "entry_tier": entry_tier,
            "dims": {"structure": False, "candle": False, "volume": False, "indicator": False},
            "n_dims": 0,
            "scores": {"structure": 0, "candle": 0, "volume": 0, "indicator": 0},
            "notes": {"structure": [], "candle": [], "volume": [], "indicator": []},
            "structure_hits": [],
            "reject_reasons": ["无低周期样本"],
            "per_tf": {},
            "best_tf": None,
        }
    best_tf = max(per_tf_scores.keys(), key=lambda t: per_tf_scores[t].get("total", 0))
    best = dict(per_tf_scores[best_tf])
    # union dims/notes (scores take max per dim)
    scores = {"structure": 0, "candle": 0, "volume": 0, "indicator": 0}
    notes = {"structure": [], "candle": [], "volume": [], "indicator": []}
    hits = []
    for tf, sc in per_tf_scores.items():
        for k in scores:
            if sc["scores"].get(k, 0) > scores[k]:
                scores[k] = sc["scores"][k]
            for n in sc.get("notes", {}).get(k) or []:
                tag = f"[{tf}]{n}"
                if tag not in notes[k]:
                    notes[k].append(tag)
        hits.extend(sc.get("structure_hits") or [])
    total = sum(scores.values())
    # re-cap total? dimensions already capped individually; sum can exceed 100 if we max across TFs
    # Recalc total as sum of max-per-dim but still respect caps (already capped)
    total = min(100, sum(scores.values()))
    dims = {k: scores[k] > 0 for k in scores}
    n_dims = sum(1 for x in dims.values() if x)
    must = dims["structure"] or dims["candle"]
    ok = total >= thr and n_dims >= 2 and must
    reasons = []
    if not must:
        reasons.append("缺结构佐证与K线反转")
    if n_dims < 2:
        reasons.append(f"仅命中{n_dims}维")
    if total < thr:
        reasons.append(f"总分{total}<门槛{thr}")
    # tiny-bar veto if ALL tfs look tiny-weak
    if all(
        (not sc.get("ok")) and "单根缩量" in ",".join(sc.get("reject_reasons") or [])
        for sc in per_tf_scores.values()
    ):
        ok = False
        reasons.append("各低周期均为缩量弱形态")
    # T-63: any LTF bullish impulse advance blocks treating as retest-fail
    impulse_hits = [sc for sc in per_tf_scores.values() if sc.get("impulse_block")]
    impulse_block = bool(impulse_hits)
    impulse_advance = None
    if impulse_hits:
        impulse_advance = impulse_hits[0].get("impulse_advance")
        ok = False
        if "低周期呈五浪推动反攻，第4浪回踩不可当反攻失败" not in reasons:
            reasons.append("低周期呈五浪推动反攻，第4浪回踩不可当反攻失败")
    return {
        "ok": ok,
        "total": total,
        "threshold": thr,
        "entry_tier": entry_tier,
        "dims": dims,
        "n_dims": n_dims,
        "scores": scores,
        "notes": notes,
        "structure_hits": hits,
        "reject_reasons": reasons,
        "per_tf": per_tf_scores,
        "best_tf": best_tf,
        "best": best,
        "impulse_block": impulse_block,
        "impulse_advance": impulse_advance,
    }


# ---- first entry scoring ----
def _engulfing_bull(o, h, l, c, i) -> bool:
    if i < 1:
        return False
    return c[i] > o[i] and o[i - 1] > c[i - 1] and o[i] <= c[i - 1] and c[i] >= o[i - 1]


def detect_strong_bullish_reversal(bars: list, end_i: int, look: int = 5) -> list[str]:
    """Strong opposite (bullish) reversal that should block a short first-entry tip."""
    if end_i < 1:
        return []
    o, h, l, c, v = _ohlc_cols(bars)
    names = []
    start = max(1, end_i - look + 1)
    for i in range(start, end_i + 1):
        if _engulfing_bull(o, h, l, c, i):
            names.append("强看涨吞没")
        # hammer
        rng = h[i] - l[i]
        if rng > 0:
            lower = min(o[i], c[i]) - l[i]
            upper = h[i] - max(o[i], c[i])
            body = abs(c[i] - o[i])
            if lower >= 2 * max(body, rng * 0.05) and upper <= max(body, rng * 0.1) and c[i] >= o[i]:
                names.append("锤子线")
        # double bottom rough
    pl = pivot_lows([float(b[3]) for b in bars[: end_i + 1]])
    if len(pl) >= 2:
        a, b = pl[-2], pl[-1]
        la, lb = float(bars[a][3]), float(bars[b][3])
        if abs(la - lb) / max(la, 1e-12) <= 0.008 and c[end_i] > max(la, lb):
            # neck break up
            mid_hi = max(float(bars[j][2]) for j in range(a, b + 1))
            if c[end_i] > mid_hi:
                names.append("双底突破")
    # RSI bull div
    rsi = _rsi([float(b[4]) for b in bars], 14)
    if end_i >= 5 and rsi[end_i] is not None:
        i_prev = end_i - 4
        if rsi[i_prev] is not None:
            if float(bars[end_i][3]) <= float(bars[i_prev][3]) and rsi[end_i] > rsi[i_prev] + 3 and rsi[end_i] < 40:
                names.append("RSI底背离")
    return list(dict.fromkeys(names))


def score_first_entry(
    *,
    htf_bars: list,
    complete_i: int,
    neck: float,
    entry: float | None = None,
    stop: float | None = None,
    tp1: float | None = None,
    ltf_bundle: dict[str, list] | None = None,
    ltf_end_ms: int | None = None,
    step_ms_map: dict[str, int] | None = None,
) -> dict:
    """First-entry 0-100 score on HTF three-close quality + LTF veto/momentum."""
    thr = FIRST_ENTRY_MIN
    htf_bars = _normalized_score_bars(htf_bars)
    if not htf_bars or complete_i is None or complete_i < 2 or complete_i >= len(htf_bars):
        return {
            "ok": False,
            "total": 0,
            "threshold": thr,
            "blocked": True,
            "block_reason": "样本不足",
            "scores": {},
            "notes": {},
            "dims": {},
            "n_dims": 0,
            "reject_reasons": ["样本不足"],
        }
    if ltf_bundle:
        ltf_bundle = {tf: _normalized_score_bars(lb) for tf, lb in ltf_bundle.items()}
    o, h, l, c, vols = _ohlc_cols(htf_bars)
    # --- dim1 hold quality ---
    hold_pts = 0
    hold_notes = []
    # 3 closes below neck
    ok3 = all(c[complete_i - j] < float(neck) for j in range(3))
    if ok3:
        hold_pts += 15
        hold_notes.append("连续3根收盘站稳颈下(+15)")
    else:
        hold_notes.append("未满足连续3根收盘颈下")
    # no strong bullish engulf on the 3 bars
    bull = False
    for i in range(complete_i - 2, complete_i + 1):
        if _engulfing_bull(o, h, l, c, i):
            bull = True
            break
    if not bull:
        hold_pts += 8
        hold_notes.append("确认段无强反向大实体吞没(+8)")
    else:
        hold_notes.append("确认段出现强看涨吞没（扣质量分）")
    # not hugging neck: close at least 0.05% below or body clear
    dist = (float(neck) - c[complete_i]) / max(float(neck), 1e-12)
    if dist >= 0.0005:
        hold_pts += 7
        hold_notes.append(f"收盘离颈{dist*100:.3f}%未贴边(+7)")
    else:
        hold_notes.append(f"收盘贴颈边(距{dist*100:.3f}%)")
    # RR
    rr_ok = False
    if stop is not None and tp1 is not None and entry is not None:
        risk = abs(float(stop) - float(entry))
        reward = abs(float(entry) - float(tp1))
        if risk > 0 and reward / risk >= 1.0 - 1e-12:
            rr_ok = True
    elif stop is not None and entry is not None and neck is not None:
        # approximate TP1 = entry - (stop-entry) → RR≈1
        risk = abs(float(stop) - float(entry))
        if risk > 0:
            rr_ok = True  # official pattern assumes RR gate already passed at break
    if rr_ok:
        hold_pts += 5
        hold_notes.append("现价测算RR≥1.0(+5)")
    else:
        hold_notes.append("RR信息不足或未达1.0")
    hold_pts = min(FIRST_HOLD_CAP, hold_pts)

    # --- dim2 volume ---
    vol_pts = 0
    vol_notes = []
    vma = _vol_ma(vols)
    ratios = []
    for i in range(max(0, complete_i - 2), complete_i + 1):
        base = vma[i]
        if base and base > 0:
            ratios.append(vols[i] / base)
    best_r = max(ratios) if ratios else 0.0
    if best_r >= 1.5:
        vol_pts = 25
        vol_notes.append(f"破颈/确认段放量 量比{best_r:.2f}×(+25)")
    elif best_r >= 1.2:
        vol_pts = 18
        vol_notes.append(f"破颈/确认段放量 量比{best_r:.2f}×(+18)")
    elif best_r >= 1.0:
        vol_pts = 8
        vol_notes.append(f"量比{best_r:.2f}×偏弱(+8)")
    else:
        vol_notes.append(f"确认段无量/缩量 量比{best_r:.2f}×（疑假破）")
    vol_pts = min(FIRST_VOL_CAP, vol_pts)

    # --- dim3 momentum ---
    mom_pts = 0
    mom_notes = []
    _line, _sig, hist = _macd(c)
    rsi = _rsi(c, 14)
    ema9 = _ema(c, 9)
    ema21 = _ema(c, 21)
    h0 = hist[complete_i]
    r0 = rsi[complete_i]
    if h0 is not None and h0 <= 0:
        mom_pts += 10
        mom_notes.append(f"本周期MACD柱空头({h0:.5g})(+10)")
    if r0 is not None and r0 < 50:
        mom_pts += 8
        mom_notes.append(f"本周期RSI={r0:.1f}<50(+8)")
    elif r0 is not None:
        mom_notes.append(f"本周期RSI={r0:.1f}未在空头区")
    e9, e21 = ema9[complete_i], ema21[complete_i]
    try:
        import ltf_indicator_guard as _LIG
        ref_px = c[complete_i]
        e9 = _LIG.guard_ema(e9, ref_px, name="EMA9")
        e21 = _LIG.guard_ema(e21, ref_px, name="EMA21")
    except Exception:
        pass
    if e9 is not None and c[complete_i] < e9:
        mom_pts += 4
        mom_notes.append("收盘在EMA9下方(+4)")
    if e21 is not None and c[complete_i] < e21:
        mom_pts += 3
        mom_notes.append("收盘在EMA21下方(+3)")

    # LTF momentum bonus / check
    reverse_names: list[str] = []
    if ltf_bundle:
        for tf, lbars in ltf_bundle.items():
            if not lbars:
                continue
            end_i = len(lbars) - 1
            if ltf_end_ms is not None and step_ms_map and tf in step_ms_map:
                step = step_ms_map[tf]
                end_i = -1
                for i, b in enumerate(lbars):
                    if int(b[0]) + step <= int(ltf_end_ms) + 1:
                        end_i = i
                if end_i < 0:
                    continue
            rev = detect_strong_bullish_reversal(lbars, end_i)
            for n in rev:
                reverse_names.append(f"[{tf}]{n}")
            # LTF MACD/RSI continuation
            lc = [float(b[4]) for b in lbars]
            if end_i >= 5:
                _, _, lh = _macd(lc)
                lr = _rsi(lc, 14)
                if lh[end_i] is not None and lh[end_i] <= 0:
                    mom_pts += 2
                    mom_notes.append(f"[{tf}]MACD空头延续(+2)")
                if lr[end_i] is not None and lr[end_i] < 50:
                    mom_pts += 2
                    mom_notes.append(f"[{tf}]RSI<50(+2)")
    mom_pts = min(FIRST_MOM_CAP, mom_pts)

    # --- dim4 no strong reverse ---
    blocked = bool(reverse_names)
    if blocked:
        norev_pts = 0
        norev_notes = [f"低周期强反向阻挡：{'、'.join(reverse_names)}（拦截首次入场）"]
    else:
        norev_pts = FIRST_NO_REV_CAP
        norev_notes = ["低周期未见强反向反转结构(+15)"]

    scores = {
        "hold": hold_pts,
        "volume": vol_pts,
        "momentum": mom_pts,
        "no_reverse": norev_pts,
    }
    notes = {
        "hold": hold_notes,
        "volume": vol_notes,
        "momentum": mom_notes,
        "no_reverse": norev_notes,
    }
    dims = {k: scores[k] > 0 for k in scores}
    n_dims = sum(1 for x in dims.values() if x)
    total = min(100, sum(scores.values()))
    ok = (not blocked) and total >= thr and n_dims >= 2
    reject = []
    if blocked:
        reject.append("低周期强反向阻挡")
    if total < thr:
        reject.append(f"总分{total}<门槛{thr}")
    if n_dims < 2:
        reject.append(f"仅命中{n_dims}维")
    return {
        "ok": ok,
        "total": total,
        "threshold": thr,
        "blocked": blocked,
        "block_reason": ("、".join(reverse_names) if blocked else None),
        "scores": scores,
        "notes": notes,
        "dims": dims,
        "n_dims": n_dims,
        "reject_reasons": reject,
        "reverse_names": reverse_names,
    }


def format_quant_block(score: dict, *, title: str) -> str:
    """Compact Chinese block for notification body."""
    total = score.get("total", 0)
    thr = score.get("threshold", 0)
    ok = score.get("ok")
    head = f"入场量化依据（{total}/100分，门槛{thr}分，{'通过' if ok else '未过'}）"
    lines = [f"{title}{head}："]
    scores = score.get("scores") or {}
    notes = score.get("notes") or {}
    # order
    order = list(scores.keys())
    label = {
        "structure": "结构",
        "candle": "K线",
        "volume": "量能",
        "indicator": "指标",
        "hold": "站稳质量",
        "momentum": "动量",
        "no_reverse": "无强反向",
    }
    caps = {
        "structure": STRUCT_CAP,
        "candle": CANDLE_CAP,
        "volume": VOLUME_CAP,
        "indicator": INDICATOR_CAP,
        "hold": FIRST_HOLD_CAP,
        "momentum": FIRST_MOM_CAP,
        "no_reverse": FIRST_NO_REV_CAP,
    }
    parts = []
    for k in order:
        lab = label.get(k, k)
        cap = caps.get(k, 25)
        ns = notes.get(k) or []
        detail = "；".join(ns[:4]) if ns else "—"
        parts.append(f"{lab}{scores.get(k, 0)}/{cap}（{detail}）")
    lines.append("；".join(parts) + "。")
    if score.get("reject_reasons"):
        lines.append("未过原因：" + "；".join(score["reject_reasons"]) + "。")
    if score.get("blocked") and score.get("block_reason"):
        lines.append(f"强反向拦截：{score['block_reason']}。")
    return "".join(lines)
