"""头肩/倒头肩峰谷点旁的K线形态标注（隔离候选 t505+t507）。

目录以 TA-Lib 61 个 CDL_* 形态识别函数为准，另加 Bulkowski 镊顶/镊底。
本机未装 talib：按 TA-Lib 公开 Must-have 注释与默认 CandleSettings 自行实现。
加密合约几乎无跳空：开盘等于前收时，若其余条件满足，仍可按形状标注（不改判定去凑跳空）。

只标注，不是淘汰门。吞没/乌云盖顶可触发既有最多 2 分结构加分；其他形态不加不减。
测试通过 ≠ 盈利验证。
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

ROLE_PEAK = "peak"
ROLE_TROUGH = "trough"
ROLE_OTHER = "other"

# TA-Lib 默认 CandleSettings（ta_global.c）
# (avgPeriod, factor, rangeType)  rangeType: body|hl|shadows|body_of_self
_SETTINGS = {
    "BodyLong": (10, 1.0, "body"),
    "BodyVeryLong": (10, 3.0, "body"),
    "BodyShort": (10, 1.0, "body"),
    "BodyDoji": (10, 0.1, "hl"),
    "ShadowLong": (0, 1.0, "body_self"),   # longer than real body
    "ShadowVeryLong": (0, 2.0, "body_self"),
    "ShadowShort": (10, 1.0, "shadows"),
    "ShadowVeryShort": (10, 0.1, "hl"),
    "Near": (5, 0.2, "hl"),
    "Far": (5, 0.6, "hl"),
    "Equal": (5, 0.05, "hl"),
}

# 根数：用于拥挤时优先
# 反转优先于续形（挤时）
REVERSAL = {
    "双鸦", "三只乌鸦", "三内部上涨", "三内部下跌", "三线打击", "三外部上涨", "三外部下跌",
    "南方三星", "红三兵", "弃婴", "大敌当前", "捉腰带线", "脱离", "藏婴吞没", "反击线",
    "乌云盖顶", "十字星线", "吞没", "看涨吞没", "看跌吞没", "十字黄昏星", "黄昏星",
    "锤子线", "上吊线", "孕线", "看涨孕线", "看跌孕线", "十字孕线", "陷阱", "修正陷阱",
    "家鸽", "相同三乌鸦", "颈内线", "倒锤子", "反冲", "较长光头光脚决定方向的反冲", "梯底",
    "相同低价", "铺垫", "十字启明星", "启明星", "颈上线", "刺透", "射击之星", "停顿形态",
    "条形三明治", "探水竿", "向上跳空并列阴阳线", "向下跳空并列阴阳线", "插入线", "三星", "奇特三河床", "向上跳空双鸦",
    "镊顶", "镊底",
}

# --------------------------------------------------------------------------- utils
def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _arr(a):
    return np.asarray(a, dtype=float)


def _body(o, c):
    return abs(c - o)


def _realbody_avg(o, h, l, c, i, period):
    if period <= 0 or i <= 0:
        return max(_body(o[i], c[i]) if i >= 0 else 0.0, 1e-12)
    j0 = max(0, i - period)
    vals = [_body(o[j], c[j]) for j in range(j0, i)]
    m = float(np.mean(vals)) if vals else 0.0
    # 避免全平盘上下文把「短实体」门槛压成 0，导致锤子等永假
    if m < 1e-12:
        ref = abs(c[i - 1]) if i >= 1 else abs(c[i]) if i >= 0 else 1.0
        m = max(ref * 0.001, 1e-6)
    return m


def _hl_avg(h, l, i, period):
    if period <= 0 or i <= 0:
        return max(h[i] - l[i], 0.0) if i >= 0 else 1e-12
    j0 = max(0, i - period)
    vals = [max(h[j] - l[j], 0.0) for j in range(j0, i)]
    m = float(np.mean(vals)) if vals else 0.0
    if m < 1e-12:
        ref = abs(h[i - 1]) if i >= 1 else 1.0
        m = max(ref * 0.002, 1e-6)
    return m


def _shadows_sum(o, h, l, c, i):
    return (h[i] - max(o[i], c[i])) + (min(o[i], c[i]) - l[i])


def _shadows_avg(o, h, l, c, i, period):
    if period <= 0 or i <= 0:
        return max(_shadows_sum(o, h, l, c, i), 0.0)
    j0 = max(0, i - period)
    return float(np.mean([_shadows_sum(o, h, l, c, j) for j in range(j0, i)])) or 1e-12


def candle_avg(kind: str, o, h, l, c, i) -> float:
    period, factor, rtype = _SETTINGS[kind]
    if rtype == "body":
        return factor * _realbody_avg(o, h, l, c, i, period)
    if rtype == "hl":
        return factor * _hl_avg(h, l, i, period)
    if rtype == "shadows":
        # ShadowShort factor 1.0 vs half in comment — TA uses factor on avg of shadow sums;
        # "shorter than half" is historically factor 0.5 in some docs; default table says 1.0.
        return factor * _shadows_avg(o, h, l, c, i, period)
    if rtype == "body_self":
        return factor * _body(o[i], c[i])
    return 0.0


def is_bull(o, c):
    return c > o


def is_bear(o, c):
    return c < o


def upper_shadow(o, h, c):
    return h - max(o, c)


def lower_shadow(o, l, c):
    return min(o, c) - l


def is_doji_body(o, h, l, c, i):
    return _body(o[i], c[i]) <= candle_avg("BodyDoji", o, h, l, c, i)


def is_body_long(o, h, l, c, i):
    return _body(o[i], c[i]) > candle_avg("BodyLong", o, h, l, c, i)


def is_body_short(o, h, l, c, i):
    return _body(o[i], c[i]) < candle_avg("BodyShort", o, h, l, c, i)


def is_body_very_long(o, h, l, c, i):
    return _body(o[i], c[i]) > candle_avg("BodyVeryLong", o, h, l, c, i)


def shadow_very_short_upper(o, h, l, c, i):
    return upper_shadow(o[i], h[i], c[i]) < candle_avg("ShadowVeryShort", o, h, l, c, i)


def shadow_very_short_lower(o, h, l, c, i):
    return lower_shadow(o[i], l[i], c[i]) < candle_avg("ShadowVeryShort", o, h, l, c, i)


def shadow_long_lower(o, h, l, c, i):
    return lower_shadow(o[i], l[i], c[i]) > candle_avg("ShadowLong", o, h, l, c, i)


def shadow_long_upper(o, h, l, c, i):
    return upper_shadow(o[i], h[i], c[i]) > candle_avg("ShadowLong", o, h, l, c, i)


def shadow_very_long_lower(o, h, l, c, i):
    return lower_shadow(o[i], l[i], c[i]) > candle_avg("ShadowVeryLong", o, h, l, c, i)


def near_eq(a, b, o, h, l, c, i):
    return abs(a - b) <= candle_avg("Equal", o, h, l, c, i)


def near_dist(a, b, o, h, l, c, i):
    return abs(a - b) <= candle_avg("Near", o, h, l, c, i)


def far_dist(a, b, o, h, l, c, i):
    return abs(a - b) >= candle_avg("Far", o, h, l, c, i)


def realbody_gap_up(o, c, i, j):
    """i after j: gap up between real bodies. 开盘=前收 视为可标注（无真实跳空）。"""
    return min(o[i], c[i]) >= max(o[j], c[j])


def realbody_gap_down(o, c, i, j):
    return max(o[i], c[i]) <= min(o[j], c[j])


def shadows_gap_up(h, l, i, j):
    return l[i] >= h[j]


def shadows_gap_down(h, l, i, j):
    return h[i] <= l[j]


def soft_gap_up_bodies(o, c, i, j):
    """其余条件满足时，开盘等于前收也算形状成立（加密无跳空）。"""
    if realbody_gap_up(o, c, i, j):
        return True
    # open == prior close (or tiny epsilon)
    return abs(o[i] - c[j]) <= max(1e-12, abs(c[j]) * 1e-6)


def soft_gap_down_bodies(o, c, i, j):
    if realbody_gap_down(o, c, i, j):
        return True
    return abs(o[i] - c[j]) <= max(1e-12, abs(c[j]) * 1e-6)


def engulfing_bull(o, c, i):
    # white engulfs prior black
    return (is_bull(o[i], c[i]) and is_bear(o[i - 1], c[i - 1])
            and c[i] >= o[i - 1] and o[i] <= c[i - 1])


def engulfing_bear(o, c, i):
    return (is_bear(o[i], c[i]) and is_bull(o[i - 1], c[i - 1])
            and o[i] >= c[i - 1] and c[i] <= o[i - 1])


# --------------------------------------------------------------------------- pattern detectors → int (+100/-100/0)
def CDLDOJI(o, h, l, c, i):
    if i < 0:
        return 0
    return 100 if is_doji_body(o, h, l, c, i) else 0


def CDLDRAGONFLYDOJI(o, h, l, c, i):
    if i < 0 or not is_doji_body(o, h, l, c, i):
        return 0
    if not shadow_very_short_upper(o, h, l, c, i):
        return 0
    if lower_shadow(o[i], l[i], c[i]) <= candle_avg("ShadowVeryShort", o, h, l, c, i):
        return 0
    return 100


def CDLGRAVESTONEDOJI(o, h, l, c, i):
    if i < 0 or not is_doji_body(o, h, l, c, i):
        return 0
    if not shadow_very_short_lower(o, h, l, c, i):
        return 0
    if upper_shadow(o[i], h[i], c[i]) <= candle_avg("ShadowVeryShort", o, h, l, c, i):
        return 0
    return 100


def CDLLONGLEGGEDDOJI(o, h, l, c, i):
    if i < 0 or not is_doji_body(o, h, l, c, i):
        return 0
    if (upper_shadow(o[i], h[i], c[i]) > candle_avg("ShadowLong", o, h, l, c, i)
            or lower_shadow(o[i], l[i], c[i]) > candle_avg("ShadowLong", o, h, l, c, i)):
        return 100
    return 0


def CDLRICKSHAWMAN(o, h, l, c, i):
    # long-legged doji with body near midpoint of range
    if CDLLONGLEGGEDDOJI(o, h, l, c, i) == 0:
        return 0
    mid = (h[i] + l[i]) / 2.0
    body_mid = (o[i] + c[i]) / 2.0
    return 100 if near_eq(body_mid, mid, o, h, l, c, i) else 0


def CDLTAKURI(o, h, l, c, i):
    # dragonfly doji with very long lower shadow
    if CDLDRAGONFLYDOJI(o, h, l, c, i) == 0:
        return 0
    return 100 if shadow_very_long_lower(o, h, l, c, i) else 0


def CDLSPINNINGTOP(o, h, l, c, i):
    if i < 0:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if is_doji_body(o, h, l, c, i):
        return 0
    if (upper_shadow(o[i], h[i], c[i]) > candle_avg("ShadowShort", o, h, l, c, i)
            and lower_shadow(o[i], l[i], c[i]) > candle_avg("ShadowShort", o, h, l, c, i)):
        return 100
    return 0


def CDLHIGHWAVE(o, h, l, c, i):
    if i < 0:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if (upper_shadow(o[i], h[i], c[i]) > candle_avg("ShadowVeryLong", o, h, l, c, i)
            or lower_shadow(o[i], l[i], c[i]) > candle_avg("ShadowVeryLong", o, h, l, c, i)):
        return 100
    return 0


def CDLLONGLINE(o, h, l, c, i):
    if i < 0:
        return 0
    if not is_body_long(o, h, l, c, i):
        return 0
    # short shadows relative to body
    if (upper_shadow(o[i], h[i], c[i]) < candle_avg("ShadowShort", o, h, l, c, i)
            and lower_shadow(o[i], l[i], c[i]) < candle_avg("ShadowShort", o, h, l, c, i)):
        return 100 if is_bull(o[i], c[i]) else -100
    return 0


def CDLSHORTLINE(o, h, l, c, i):
    if i < 0:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if is_doji_body(o, h, l, c, i):
        return 0
    if (upper_shadow(o[i], h[i], c[i]) < candle_avg("ShadowShort", o, h, l, c, i)
            and lower_shadow(o[i], l[i], c[i]) < candle_avg("ShadowShort", o, h, l, c, i)):
        return 100 if is_bull(o[i], c[i]) else -100
    return 0


def CDLMARUBOZU(o, h, l, c, i):
    if i < 0 or _body(o[i], c[i]) <= 0:
        return 0
    if not is_body_long(o, h, l, c, i):
        return 0
    if shadow_very_short_upper(o, h, l, c, i) and shadow_very_short_lower(o, h, l, c, i):
        return 100 if is_bull(o[i], c[i]) else -100
    return 0


def CDLCLOSINGMARUBOZU(o, h, l, c, i):
    if i < 0 or _body(o[i], c[i]) <= 0:
        return 0
    if not is_body_long(o, h, l, c, i):
        return 0
    if is_bull(o[i], c[i]) and shadow_very_short_upper(o, h, l, c, i):
        return 100
    if is_bear(o[i], c[i]) and shadow_very_short_lower(o, h, l, c, i):
        return -100
    return 0


def CDLBELTHOLD(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_long(o, h, l, c, i):
        return 0
    # bullish: open near low, little lower shadow; bearish opposite
    if is_bull(o[i], c[i]) and shadow_very_short_lower(o, h, l, c, i):
        return 100
    if is_bear(o[i], c[i]) and shadow_very_short_upper(o, h, l, c, i):
        return -100
    return 0


def CDLHAMMER(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if not shadow_long_lower(o, h, l, c, i):
        return 0
    if not shadow_very_short_upper(o, h, l, c, i):
        return 0
    # near prior lows
    near = candle_avg("Near", o, h, l, c, i - 1)
    if min(o[i], c[i]) <= l[i - 1] + near or o[i] <= l[i - 1] + near:
        return 100
    return 0


def CDLHANGINGMAN(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if not shadow_long_lower(o, h, l, c, i):
        return 0
    if not shadow_very_short_upper(o, h, l, c, i):
        return 0
    near = candle_avg("Near", o, h, l, c, i - 1)
    if max(o[i], c[i]) >= h[i - 1] - near or o[i] >= h[i - 1] - near:
        return -100
    return 0


def CDLINVERTEDHAMMER(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if not shadow_long_upper(o, h, l, c, i):
        return 0
    if not shadow_very_short_lower(o, h, l, c, i):
        return 0
    near = candle_avg("Near", o, h, l, c, i - 1)
    if min(o[i], c[i]) <= l[i - 1] + near:
        return 100
    return 0


def CDLSHOOTINGSTAR(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if not shadow_long_upper(o, h, l, c, i):
        return 0
    if not shadow_very_short_lower(o, h, l, c, i):
        return 0
    near = candle_avg("Near", o, h, l, c, i - 1)
    if max(o[i], c[i]) >= h[i - 1] - near:
        return -100
    return 0


def CDLENGULFING(o, h, l, c, i):
    if i < 1:
        return 0
    if engulfing_bull(o, c, i):
        return 100
    if engulfing_bear(o, c, i):
        return -100
    return 0


def CDLHARAMI(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    # second body inside first
    if max(o[i], c[i]) < max(o[i - 1], c[i - 1]) and min(o[i], c[i]) > min(o[i - 1], c[i - 1]):
        if is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i]):
            return -100
        if is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i]):
            return 100
        # same color harami still recognized with direction of first opposite trend implication
        return -100 if is_bull(o[i - 1], c[i - 1]) else 100
    return 0


def CDLHARAMICROSS(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if not is_doji_body(o, h, l, c, i):
        return 0
    if max(o[i], c[i]) < max(o[i - 1], c[i - 1]) and min(o[i], c[i]) > min(o[i - 1], c[i - 1]):
        return -100 if is_bull(o[i - 1], c[i - 1]) else 100
    return 0


def CDLDARKCLOUDCOVER(o, h, l, c, i, penetration=0.5):
    if i < 1:
        return 0
    if not (is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    # open above prior high (or equal soft)
    if o[i] < h[i - 1] and not near_eq(o[i], h[i - 1], o, h, l, c, i):
        # allow open above prior close as softer for no-gap markets if above mid
        if o[i] < c[i - 1]:
            return 0
    # close into prior body beyond penetration
    thr = c[i - 1] - penetration * _body(o[i - 1], c[i - 1])
    if c[i] < thr and c[i] > o[i - 1]:
        return -100
    return 0


def CDLPIERCING(o, h, l, c, i):
    if i < 1:
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if o[i] > l[i - 1] and not near_eq(o[i], l[i - 1], o, h, l, c, i):
        if o[i] > c[i - 1]:
            return 0
    thr = c[i - 1] + 0.5 * _body(o[i - 1], c[i - 1])
    if c[i] > thr and c[i] < o[i - 1]:
        return 100
    return 0


def CDLDOJISTAR(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if not is_doji_body(o, h, l, c, i):
        return 0
    if is_bull(o[i - 1], c[i - 1]) and soft_gap_up_bodies(o, c, i, i - 1):
        return -100
    if is_bear(o[i - 1], c[i - 1]) and soft_gap_down_bodies(o, c, i, i - 1):
        return 100
    return 0


def CDLMATCHINGLOW(o, h, l, c, i):
    if i < 1:
        return 0
    if not is_bear(o[i - 1], c[i - 1]):
        return 0
    if not is_bear(o[i], c[i]):
        return 0
    if near_eq(c[i], c[i - 1], o, h, l, c, i):
        return 100
    return 0


def CDLCOUNTERATTACK(o, h, l, c, i):
    if i < 1:
        return 0
    if is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i]) and is_body_long(o, h, l, c, i - 1) and is_body_long(o, h, l, c, i):
        if near_eq(c[i], c[i - 1], o, h, l, c, i):
            return 100
    if is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i]) and is_body_long(o, h, l, c, i - 1) and is_body_long(o, h, l, c, i):
        if near_eq(c[i], c[i - 1], o, h, l, c, i):
            return -100
    return 0


def CDLSEPARATINGLINES(o, h, l, c, i):
    if i < 1:
        return 0
    # opposite colors, same open
    if is_bull(o[i], c[i]) and is_bear(o[i - 1], c[i - 1]) and near_eq(o[i], o[i - 1], o, h, l, c, i):
        if is_body_long(o, h, l, c, i) and shadow_very_short_lower(o, h, l, c, i):
            return 100
    if is_bear(o[i], c[i]) and is_bull(o[i - 1], c[i - 1]) and near_eq(o[i], o[i - 1], o, h, l, c, i):
        if is_body_long(o, h, l, c, i) and shadow_very_short_upper(o, h, l, c, i):
            return -100
    return 0


def CDLONNECK(o, h, l, c, i):
    if i < 1:
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if o[i] < l[i - 1] or near_eq(o[i], l[i - 1], o, h, l, c, i):
        if near_eq(c[i], l[i - 1], o, h, l, c, i):
            return -100  # continuation bearish
    return 0


def CDLINNECK(o, h, l, c, i):
    if i < 1:
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if o[i] < l[i - 1] or near_eq(o[i], l[i - 1], o, h, l, c, i):
        # close into prior body but below midpoint
        mid = (o[i - 1] + c[i - 1]) / 2.0
        if c[i] > l[i - 1] and c[i] < mid:
            return -100
    return 0


def CDLTHRUSTING(o, h, l, c, i):
    if i < 1:
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if o[i] < l[i - 1] or near_eq(o[i], l[i - 1], o, h, l, c, i):
        mid = (o[i - 1] + c[i - 1]) / 2.0
        if c[i] > mid and c[i] < o[i - 1]:
            return -100  # weak, continuation bearish
    return 0


def CDLHOMINGPIGEON(o, h, l, c, i):
    if i < 1:
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and is_bear(o[i], c[i])):
        return 0
    if not is_body_long(o, h, l, c, i - 1):
        return 0
    if not is_body_short(o, h, l, c, i):
        return 0
    if max(o[i], c[i]) < max(o[i - 1], c[i - 1]) and min(o[i], c[i]) > min(o[i - 1], c[i - 1]):
        return 100
    return 0


def CDLKICKING(o, h, l, c, i):
    if i < 1:
        return 0
    # two marubozu opposite colors with gap
    if CDLMARUBOZU(o, h, l, c, i - 1) == 0 or CDLMARUBOZU(o, h, l, c, i) == 0:
        return 0
    if is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i]) and soft_gap_up_bodies(o, c, i, i - 1):
        return 100
    if is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i]) and soft_gap_down_bodies(o, c, i, i - 1):
        return -100
    return 0


def CDLKICKINGBYLENGTH(o, h, l, c, i):
    v = CDLKICKING(o, h, l, c, i)
    if v == 0:
        return 0
    # direction by longer marubozu
    if _body(o[i], c[i]) >= _body(o[i - 1], c[i - 1]):
        return 100 if is_bull(o[i], c[i]) else -100
    return 100 if is_bull(o[i - 1], c[i - 1]) else -100


# ---- 3-bar ----
def CDLMORNINGSTAR(o, h, l, c, i, penetration=0.5):
    if i < 2:
        return 0
    if not (is_bear(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not is_body_short(o, h, l, c, i - 1):
        return 0
    if not soft_gap_down_bodies(o, c, i - 1, i - 2):
        return 0
    if not is_bull(o[i], c[i]):
        return 0
    thr = c[i - 2] + penetration * _body(o[i - 2], c[i - 2])  # well within first body from below
    # third closes well into first body
    if c[i] > (o[i - 2] + c[i - 2]) / 2.0:
        return 100
    return 0


def CDLEVENINGSTAR(o, h, l, c, i, penetration=0.5):
    if i < 2:
        return 0
    if not (is_bull(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not is_body_short(o, h, l, c, i - 1):
        return 0
    if not soft_gap_up_bodies(o, c, i - 1, i - 2):
        return 0
    if not is_bear(o[i], c[i]):
        return 0
    if c[i] < (o[i - 2] + c[i - 2]) / 2.0:
        return -100
    return 0


def CDLMORNINGDOJISTAR(o, h, l, c, i, penetration=0.5):
    if i < 2:
        return 0
    if not is_doji_body(o, h, l, c, i - 1):
        return 0
    return CDLMORNINGSTAR(o, h, l, c, i, penetration)


def CDLEVENINGDOJISTAR(o, h, l, c, i, penetration=0.5):
    if i < 2:
        return 0
    if not is_doji_body(o, h, l, c, i - 1):
        return 0
    return CDLEVENINGSTAR(o, h, l, c, i, penetration)


def CDLABANDONEDBABY(o, h, l, c, i, penetration=0.5):
    if i < 2:
        return 0
    if not is_doji_body(o, h, l, c, i - 1):
        return 0
    # gaps on shadows (soft: allow equal)
    if is_bear(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2) and is_bull(o[i], c[i]):
        g1 = shadows_gap_down(h, l, i - 1, i - 2) or l[i - 1] <= h[i - 2]
        g2 = shadows_gap_up(h, l, i, i - 1) or l[i] >= h[i - 1]
        if g1 and g2 and c[i] > (o[i - 2] + c[i - 2]) / 2.0:
            return 100
    if is_bull(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2) and is_bear(o[i], c[i]):
        g1 = shadows_gap_up(h, l, i - 1, i - 2) or h[i - 1] >= l[i - 2]
        g2 = shadows_gap_down(h, l, i, i - 1) or h[i] <= l[i - 1]
        if g1 and g2 and c[i] < (o[i - 2] + c[i - 2]) / 2.0:
            return -100
    return 0


def CDLTRISTAR(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_doji_body(o, h, l, c, i - 2) and is_doji_body(o, h, l, c, i - 1) and is_doji_body(o, h, l, c, i)):
        return 0
    # middle doji gaps above (bear) or below (bull)
    if soft_gap_up_bodies(o, c, i - 1, i - 2) and soft_gap_down_bodies(o, c, i, i - 1):
        return -100
    if soft_gap_down_bodies(o, c, i - 1, i - 2) and soft_gap_up_bodies(o, c, i, i - 1):
        return 100
    return 0


def CDL3INSIDE(o, h, l, c, i):
    if i < 2:
        return 0
    # harami + confirmation
    if CDLHARAMI(o, h, l, c, i - 1) > 0 and is_bull(o[i], c[i]) and c[i] > o[i - 2]:
        return 100
    if CDLHARAMI(o, h, l, c, i - 1) < 0 and is_bear(o[i], c[i]) and c[i] < o[i - 2]:
        return -100
    return 0


def CDL3OUTSIDE(o, h, l, c, i):
    if i < 2:
        return 0
    if engulfing_bull(o, c, i - 1) and c[i] > c[i - 1]:
        return 100
    if engulfing_bear(o, c, i - 1) and c[i] < c[i - 1]:
        return -100
    return 0


def CDL3BLACKCROWS(o, h, l, c, i):
    if i < 3:
        return 0
    # three declining black with very short lower shadows; first under prior white high
    for k in (i - 2, i - 1, i):
        if not is_bear(o[k], c[k]):
            return 0
        if not shadow_very_short_lower(o, h, l, c, k):
            return 0
    if not (c[i] < c[i - 1] < c[i - 2]):
        return 0
    if not (min(o[i - 1], c[i - 1]) <= max(o[i - 2], c[i - 2]) and max(o[i - 1], c[i - 1]) >= min(o[i - 2], c[i - 2])):
        return 0
    if not (min(o[i], c[i]) <= max(o[i - 1], c[i - 1]) and max(o[i], c[i]) >= min(o[i - 1], c[i - 1])):
        return 0
    if is_bull(o[i - 3], c[i - 3]) and c[i - 2] < h[i - 3]:
        return -100
    return -100  # still three black crows shape


def CDL3WHITESOLDIERS(o, h, l, c, i):
    if i < 2:
        return 0
    for k in (i - 2, i - 1, i):
        if not is_bull(o[k], c[k]):
            return 0
        if is_body_short(o, h, l, c, k):
            return 0
        if not shadow_very_short_upper(o, h, l, c, k):
            return 0
    if not (c[i] > c[i - 1] > c[i - 2]):
        return 0
    if not (near_dist(o[i - 1], c[i - 2], o, h, l, c, i - 1) or (min(o[i - 2], c[i - 2]) <= o[i - 1] <= max(o[i - 2], c[i - 2]))):
        return 0
    if not (near_dist(o[i], c[i - 1], o, h, l, c, i) or (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1]))):
        return 0
    return 100


def CDLADVANCEBLOCK(o, h, l, c, i):
    if i < 2:
        return 0
    # like white soldiers but weakening (shorter bodies / longer upper shadows)
    for k in (i - 2, i - 1, i):
        if not is_bull(o[k], c[k]):
            return 0
    if not (c[i] > c[i - 1] > c[i - 2]):
        return 0
    # progressive shorter or longer upper shadows
    if (_body(o[i], c[i]) < _body(o[i - 2], c[i - 2])
            or upper_shadow(o[i], h[i], c[i]) > upper_shadow(o[i - 2], h[i - 2], c[i - 2])):
        return -100
    return 0


def CDLSTALLEDPATTERN(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bull(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not (is_bull(o[i - 1], c[i - 1]) and is_body_long(o, h, l, c, i - 1)):
        return 0
    if not is_bull(o[i], c[i]):
        return 0
    if is_body_short(o, h, l, c, i) or is_doji_body(o, h, l, c, i):
        if near_dist(o[i], c[i - 1], o, h, l, c, i) or o[i] >= c[i - 1]:
            return -100
    return 0


def CDL2CROWS(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bull(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not is_bear(o[i - 1], c[i - 1]):
        return 0
    if not soft_gap_up_bodies(o, c, i - 1, i - 2):
        return 0
    if not is_bear(o[i], c[i]):
        return 0
    if (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1])
            and min(o[i - 2], c[i - 2]) < c[i] < max(o[i - 2], c[i - 2])):
        return -100
    return 0


def CDLUPSIDEGAP2CROWS(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bull(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not (is_bear(o[i - 1], c[i - 1]) and soft_gap_up_bodies(o, c, i - 1, i - 2)):
        return 0
    if not is_bear(o[i], c[i]):
        return 0
    # third opens above second, engulfs second, closes above first
    if o[i] > max(o[i - 1], c[i - 1]) or near_eq(o[i], max(o[i - 1], c[i - 1]), o, h, l, c, i):
        if engulfing_bear(o, c, i) or (o[i] >= c[i - 1] and c[i] <= o[i - 1]):
            if c[i] > c[i - 2]:
                return -100
    return 0


def CDLIDENTICAL3CROWS(o, h, l, c, i):
    if i < 2:
        return 0
    for k in (i - 2, i - 1, i):
        if not is_bear(o[k], c[k]):
            return 0
    if not (c[i] < c[i - 1] < c[i - 2]):
        return 0
    # each opens near prior close
    if near_eq(o[i - 1], c[i - 2], o, h, l, c, i - 1) and near_eq(o[i], c[i - 1], o, h, l, c, i):
        return -100
    return 0


def CDLSTICKSANDWICH(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bear(o[i - 2], c[i - 2]) and is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i])):
        return 0
    if near_eq(c[i], c[i - 2], o, h, l, c, i):
        return 100
    return 0


def CDLUNIQUE3RIVER(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bear(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2)):
        return 0
    if not is_bear(o[i - 1], c[i - 1]):
        return 0
    # second lower low, closes off low (has lower shadow)
    if l[i - 1] >= l[i - 2]:
        return 0
    if not shadow_long_lower(o, h, l, c, i - 1):
        return 0
    if not (is_bull(o[i], c[i]) and is_body_short(o, h, l, c, i)):
        return 0
    if c[i] < c[i - 1]:
        return 100
    return 0


def CDLLADDERBOTTOM(o, h, l, c, i):
    if i < 4:
        return 0
    # three declining black, then black with upper shadow, then white that opens above prior body
    for k in (i - 4, i - 3, i - 2):
        if not is_bear(o[k], c[k]):
            return 0
    if not (c[i - 2] < c[i - 3] < c[i - 4]):
        return 0
    if not is_bear(o[i - 1], c[i - 1]):
        return 0
    if not shadow_long_upper(o, h, l, c, i - 1):
        return 0
    if is_bull(o[i], c[i]) and o[i] > max(o[i - 1], c[i - 1]):
        return 100
    return 0


# ---- 4/5 bar ----
def CDL3LINESTRIKE(o, h, l, c, i):
    if i < 3:
        return 0
    # three white then black closing below first open
    if (is_bull(o[i - 3], c[i - 3]) and is_bull(o[i - 2], c[i - 2]) and is_bull(o[i - 1], c[i - 1])
            and c[i - 1] > c[i - 2] > c[i - 3] and is_bear(o[i], c[i]) and c[i] < o[i - 3]):
        return 100  # bullish strike (reversal up after bearish-looking 4th)
    if (is_bear(o[i - 3], c[i - 3]) and is_bear(o[i - 2], c[i - 2]) and is_bear(o[i - 1], c[i - 1])
            and c[i - 1] < c[i - 2] < c[i - 3] and is_bull(o[i], c[i]) and c[i] > o[i - 3]):
        return -100
    return 0


def CDLRISEFALL3METHODS(o, h, l, c, i):
    if i < 4:
        return 0
    # rising: long white, three small declining within, then white closing above first close
    if is_bull(o[i - 4], c[i - 4]) and is_body_long(o, h, l, c, i - 4):
        ok = True
        for k in (i - 3, i - 2, i - 1):
            if not is_body_short(o, h, l, c, k):
                ok = False
            if max(o[k], c[k]) > max(o[i - 4], c[i - 4]) or min(o[k], c[k]) < min(o[i - 4], c[i - 4]):
                # allow within high-low range of first
                if h[k] > h[i - 4] or l[k] < l[i - 4]:
                    ok = False
        if ok and is_bull(o[i], c[i]) and c[i] > c[i - 4]:
            return 100
    if is_bear(o[i - 4], c[i - 4]) and is_body_long(o, h, l, c, i - 4):
        ok = True
        for k in (i - 3, i - 2, i - 1):
            if not is_body_short(o, h, l, c, k):
                ok = False
            if h[k] > h[i - 4] or l[k] < l[i - 4]:
                ok = False
        if ok and is_bear(o[i], c[i]) and c[i] < c[i - 4]:
            return -100
    return 0


def CDLXSIDEGAP3METHODS(o, h, l, c, i):
    if i < 2:
        return 0
    # upside gap three methods: white, white with gap, black that opens in second and closes in first
    if is_bull(o[i - 2], c[i - 2]) and is_bull(o[i - 1], c[i - 1]) and soft_gap_up_bodies(o, c, i - 1, i - 2):
        if is_bear(o[i], c[i]) and (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1])):
            if min(o[i - 2], c[i - 2]) < c[i] < max(o[i - 2], c[i - 2]):
                return 100
    if is_bear(o[i - 2], c[i - 2]) and is_bear(o[i - 1], c[i - 1]) and soft_gap_down_bodies(o, c, i - 1, i - 2):
        if is_bull(o[i], c[i]) and (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1])):
            if min(o[i - 2], c[i - 2]) < c[i] < max(o[i - 2], c[i - 2]):
                return -100
    return 0


def CDLTASUKIGAP(o, h, l, c, i):
    if i < 2:
        return 0
    # upside tasuki: white, white gap up, black opens in second body closes in gap
    if is_bull(o[i - 2], c[i - 2]) and is_bull(o[i - 1], c[i - 1]) and soft_gap_up_bodies(o, c, i - 1, i - 2):
        if is_bear(o[i], c[i]) and (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1])):
            gap_lo, gap_hi = max(o[i - 2], c[i - 2]), min(o[i - 1], c[i - 1])
            if gap_lo <= c[i] <= gap_hi or near_dist(c[i], gap_lo, o, h, l, c, i):
                return 100
    if is_bear(o[i - 2], c[i - 2]) and is_bear(o[i - 1], c[i - 1]) and soft_gap_down_bodies(o, c, i - 1, i - 2):
        if is_bull(o[i], c[i]) and (min(o[i - 1], c[i - 1]) <= o[i] <= max(o[i - 1], c[i - 1])):
            gap_hi, gap_lo = min(o[i - 2], c[i - 2]), max(o[i - 1], c[i - 1])
            if gap_lo <= c[i] <= gap_hi or near_dist(c[i], gap_hi, o, h, l, c, i):
                return -100
    return 0


def CDLGAPSIDESIDEWHITE(o, h, l, c, i):
    if i < 2:
        return 0
    # after a gap, two white side by side
    if is_bull(o[i - 1], c[i - 1]) and is_bull(o[i], c[i]):
        if soft_gap_up_bodies(o, c, i - 1, i - 2) and near_eq(o[i], o[i - 1], o, h, l, c, i) and near_eq(_body(o[i], c[i]), _body(o[i - 1], c[i - 1]), o, h, l, c, i):
            return 100
        if soft_gap_down_bodies(o, c, i - 1, i - 2) and near_eq(o[i], o[i - 1], o, h, l, c, i):
            return -100
    return 0


def CDLBREAKAWAY(o, h, l, c, i):
    if i < 4:
        return 0
    # bullish breakaway: long black, gap black, small, small, long white into gap
    if is_bear(o[i - 4], c[i - 4]) and is_body_long(o, h, l, c, i - 4):
        if is_bear(o[i - 3], c[i - 3]) and soft_gap_down_bodies(o, c, i - 3, i - 4):
            if is_body_short(o, h, l, c, i - 2) and is_body_short(o, h, l, c, i - 1):
                if is_bull(o[i], c[i]) and is_body_long(o, h, l, c, i) and c[i] > c[i - 3]:
                    return 100
    if is_bull(o[i - 4], c[i - 4]) and is_body_long(o, h, l, c, i - 4):
        if is_bull(o[i - 3], c[i - 3]) and soft_gap_up_bodies(o, c, i - 3, i - 4):
            if is_body_short(o, h, l, c, i - 2) and is_body_short(o, h, l, c, i - 1):
                if is_bear(o[i], c[i]) and is_body_long(o, h, l, c, i) and c[i] < c[i - 3]:
                    return -100
    return 0


def CDLMATHOLD(o, h, l, c, i, penetration=0.5):
    # similar to rising three methods with stricter first/second gap
    if i < 4:
        return 0
    if is_bull(o[i - 4], c[i - 4]) and is_body_long(o, h, l, c, i - 4):
        if is_bull(o[i - 3], c[i - 3]) and soft_gap_up_bodies(o, c, i - 3, i - 4):
            ok = True
            for k in (i - 2, i - 1):
                if h[k] > h[i - 3] or l[k] < l[i - 4]:
                    ok = False
            if ok and is_bull(o[i], c[i]) and c[i] > c[i - 3]:
                return 100
    return 0


def CDL3STARSINSOUTH(o, h, l, c, i):
    if i < 2:
        return 0
    if not (is_bear(o[i - 2], c[i - 2]) and is_body_long(o, h, l, c, i - 2) and shadow_long_lower(o, h, l, c, i - 2)):
        return 0
    if not is_bear(o[i - 1], c[i - 1]):
        return 0
    if o[i - 1] <= c[i - 2]:
        return 0
    if l[i - 1] >= l[i - 2]:
        return 0
    if not is_bear(o[i], c[i]):
        return 0
    if not (shadow_very_short_upper(o, h, l, c, i) and shadow_very_short_lower(o, h, l, c, i)):
        return 0
    if h[i] < h[i - 1] and l[i] > l[i - 1]:
        return 100
    return 0


def CDLCONCEALBABYSWALL(o, h, l, c, i):
    if i < 3:
        return 0
    # four black; 1-2 marubozu-like, 3 opens with gap down has upper shadow, 4 engulfs 3
    for k in (i - 3, i - 2, i - 1, i):
        if not is_bear(o[k], c[k]):
            return 0
    if not (shadow_very_short_upper(o, h, l, c, i - 3) and shadow_very_short_lower(o, h, l, c, i - 3)):
        return 0
    if not (shadow_very_short_upper(o, h, l, c, i - 2) and shadow_very_short_lower(o, h, l, c, i - 2)):
        return 0
    if not soft_gap_down_bodies(o, c, i - 1, i - 2):
        return 0
    if not shadow_long_upper(o, h, l, c, i - 1):
        return 0
    if h[i] >= h[i - 1] and l[i] <= l[i - 1]:
        return 100
    return 0


def CDLHIKKAKE(o, h, l, c, i):
    if i < 3:
        return 0
    # basic: inside bar then break that fails next bar (hikkake)
    # bar i-2 inside i-3; i-1 breaks; i closes back inside
    inside = h[i - 2] < h[i - 3] and l[i - 2] > l[i - 3]
    if not inside:
        return 0
    # bullish hikkake: downside fakeout then close back
    if l[i - 1] < l[i - 2] and c[i] > h[i - 2]:
        return 100
    if h[i - 1] > h[i - 2] and c[i] < l[i - 2]:
        return -100
    return 0


def CDLHIKKAKEMOD(o, h, l, c, i):
    # modified: context candle before copy of hikkake; approximate as hikkake with prior trend
    if i < 4:
        return 0
    v = CDLHIKKAKE(o, h, l, c, i)
    if v == 0:
        return 0
    if v > 0 and c[i - 4] > o[i - 4]:
        return 0  # wants prior down context for bullish
    if v < 0 and c[i - 4] < o[i - 4]:
        return 0
    return v


# Bulkowski tweezers
def TWEEZER_BOTTOM(o, h, l, c, i):
    if i < 1:
        return 0
    # two candles with matching lows; first bearish second bullish preferred
    if not near_eq(l[i], l[i - 1], o, h, l, c, i):
        return 0
    if is_bear(o[i - 1], c[i - 1]) and is_bull(o[i], c[i]):
        return 100
    if near_eq(l[i], l[i - 1], o, h, l, c, i):
        return 100
    return 0


def TWEEZER_TOP(o, h, l, c, i):
    if i < 1:
        return 0
    if not near_eq(h[i], h[i - 1], o, h, l, c, i):
        return 0
    if is_bull(o[i - 1], c[i - 1]) and is_bear(o[i], c[i]):
        return -100
    return -100 if near_eq(h[i], h[i - 1], o, h, l, c, i) else 0


# --------------------------------------------------------------------------- catalog
# (func_name, detector, bars, naming_mode)
# naming_mode: 'signed' → 看涨X/看跌X or split; 'fixed' → always same CN; 'pair' → (bull_cn, bear_cn)
# 'neutral' → undirected name regardless of sign

def _name_for(key: str, val: int) -> str | None:
    if val == 0:
        return None
    meta = CATALOG[key]
    mode = meta["mode"]
    cn = meta["cn"]
    if mode == "neutral":
        return cn
    if mode == "pair":
        return cn[0] if val > 0 else cn[1]
    if mode == "signed":
        # cn may be base like 吞没
        if val > 0:
            return cn if cn.startswith("看涨") else f"看涨{cn}"
        return cn if cn.startswith("看跌") else f"看跌{cn}"
    if mode == "fixed_pos":
        return cn if val > 0 else None
    if mode == "fixed_neg":
        return cn if val < 0 else None
    if mode == "as_is_signed":
        # cn is single; direction embedded by returning cn only when sign matches expectation
        return cn
    return cn


CATALOG: dict[str, dict] = {
    "CDL2CROWS": {"fn": CDL2CROWS, "bars": 3, "cn": "双鸦", "mode": "fixed_neg"},
    "CDL3BLACKCROWS": {"fn": CDL3BLACKCROWS, "bars": 3, "cn": "三只乌鸦", "mode": "fixed_neg"},
    "CDL3INSIDE": {"fn": CDL3INSIDE, "bars": 3, "cn": ("三内部上涨", "三内部下跌"), "mode": "pair"},
    "CDL3LINESTRIKE": {"fn": CDL3LINESTRIKE, "bars": 4, "cn": "三线打击", "mode": "signed"},
    "CDL3OUTSIDE": {"fn": CDL3OUTSIDE, "bars": 3, "cn": ("三外部上涨", "三外部下跌"), "mode": "pair"},
    "CDL3STARSINSOUTH": {"fn": CDL3STARSINSOUTH, "bars": 3, "cn": "南方三星", "mode": "fixed_pos"},
    "CDL3WHITESOLDIERS": {"fn": CDL3WHITESOLDIERS, "bars": 3, "cn": "红三兵", "mode": "fixed_pos"},
    "CDLABANDONEDBABY": {"fn": CDLABANDONEDBABY, "bars": 3, "cn": "弃婴", "mode": "signed"},
    "CDLADVANCEBLOCK": {"fn": CDLADVANCEBLOCK, "bars": 3, "cn": "大敌当前", "mode": "fixed_neg"},
    "CDLBELTHOLD": {"fn": CDLBELTHOLD, "bars": 1, "cn": "捉腰带线", "mode": "signed"},
    "CDLBREAKAWAY": {"fn": CDLBREAKAWAY, "bars": 5, "cn": "脱离", "mode": "signed"},
    "CDLCLOSINGMARUBOZU": {"fn": CDLCLOSINGMARUBOZU, "bars": 1, "cn": "收盘光头光脚", "mode": "signed"},
    "CDLCONCEALBABYSWALL": {"fn": CDLCONCEALBABYSWALL, "bars": 4, "cn": "藏婴吞没", "mode": "fixed_pos"},
    "CDLCOUNTERATTACK": {"fn": CDLCOUNTERATTACK, "bars": 2, "cn": "反击线", "mode": "signed"},
    "CDLDARKCLOUDCOVER": {"fn": CDLDARKCLOUDCOVER, "bars": 2, "cn": "乌云盖顶", "mode": "fixed_neg"},
    "CDLDOJI": {"fn": CDLDOJI, "bars": 1, "cn": "十字星", "mode": "neutral"},
    "CDLDOJISTAR": {"fn": CDLDOJISTAR, "bars": 2, "cn": "十字星线", "mode": "signed"},
    "CDLDRAGONFLYDOJI": {"fn": CDLDRAGONFLYDOJI, "bars": 1, "cn": "蜻蜓十字", "mode": "neutral"},
    "CDLENGULFING": {"fn": CDLENGULFING, "bars": 2, "cn": "吞没", "mode": "signed"},
    "CDLEVENINGDOJISTAR": {"fn": CDLEVENINGDOJISTAR, "bars": 3, "cn": "十字黄昏星", "mode": "fixed_neg"},
    "CDLEVENINGSTAR": {"fn": CDLEVENINGSTAR, "bars": 3, "cn": "黄昏星", "mode": "fixed_neg"},
    "CDLGAPSIDESIDEWHITE": {"fn": CDLGAPSIDESIDEWHITE, "bars": 3, "cn": "跳空并列阳线", "mode": "signed"},
    "CDLGRAVESTONEDOJI": {"fn": CDLGRAVESTONEDOJI, "bars": 1, "cn": "墓碑十字", "mode": "neutral"},
    "CDLHAMMER": {"fn": CDLHAMMER, "bars": 1, "cn": "锤子线", "mode": "fixed_pos"},
    "CDLHANGINGMAN": {"fn": CDLHANGINGMAN, "bars": 1, "cn": "上吊线", "mode": "fixed_neg"},
    "CDLHARAMI": {"fn": CDLHARAMI, "bars": 2, "cn": "孕线", "mode": "signed"},
    "CDLHARAMICROSS": {"fn": CDLHARAMICROSS, "bars": 2, "cn": "十字孕线", "mode": "signed"},
    "CDLHIGHWAVE": {"fn": CDLHIGHWAVE, "bars": 1, "cn": "风高浪大线", "mode": "neutral"},
    "CDLHIKKAKE": {"fn": CDLHIKKAKE, "bars": 3, "cn": "陷阱", "mode": "signed"},
    "CDLHIKKAKEMOD": {"fn": CDLHIKKAKEMOD, "bars": 4, "cn": "修正陷阱", "mode": "signed"},
    "CDLHOMINGPIGEON": {"fn": CDLHOMINGPIGEON, "bars": 2, "cn": "家鸽", "mode": "fixed_pos"},
    "CDLIDENTICAL3CROWS": {"fn": CDLIDENTICAL3CROWS, "bars": 3, "cn": "相同三乌鸦", "mode": "fixed_neg"},
    "CDLINNECK": {"fn": CDLINNECK, "bars": 2, "cn": "颈内线", "mode": "fixed_neg"},
    "CDLINVERTEDHAMMER": {"fn": CDLINVERTEDHAMMER, "bars": 1, "cn": "倒锤子", "mode": "fixed_pos"},
    "CDLKICKING": {"fn": CDLKICKING, "bars": 2, "cn": "反冲", "mode": "signed"},
    "CDLKICKINGBYLENGTH": {"fn": CDLKICKINGBYLENGTH, "bars": 2, "cn": "较长光头光脚决定方向的反冲", "mode": "signed"},
    "CDLLADDERBOTTOM": {"fn": CDLLADDERBOTTOM, "bars": 5, "cn": "梯底", "mode": "fixed_pos"},
    "CDLLONGLEGGEDDOJI": {"fn": CDLLONGLEGGEDDOJI, "bars": 1, "cn": "长腿十字", "mode": "neutral"},
    "CDLLONGLINE": {"fn": CDLLONGLINE, "bars": 1, "cn": "长线", "mode": "signed"},
    "CDLMARUBOZU": {"fn": CDLMARUBOZU, "bars": 1, "cn": "光头光脚", "mode": "signed"},
    "CDLMATCHINGLOW": {"fn": CDLMATCHINGLOW, "bars": 2, "cn": "相同低价", "mode": "fixed_pos"},
    "CDLMATHOLD": {"fn": CDLMATHOLD, "bars": 5, "cn": "铺垫", "mode": "fixed_pos"},
    "CDLMORNINGDOJISTAR": {"fn": CDLMORNINGDOJISTAR, "bars": 3, "cn": "十字启明星", "mode": "fixed_pos"},
    "CDLMORNINGSTAR": {"fn": CDLMORNINGSTAR, "bars": 3, "cn": "启明星", "mode": "fixed_pos"},
    "CDLONNECK": {"fn": CDLONNECK, "bars": 2, "cn": "颈上线", "mode": "fixed_neg"},
    "CDLPIERCING": {"fn": CDLPIERCING, "bars": 2, "cn": "刺透", "mode": "fixed_pos"},
    "CDLRICKSHAWMAN": {"fn": CDLRICKSHAWMAN, "bars": 1, "cn": "黄包车夫", "mode": "neutral"},
    "CDLRISEFALL3METHODS": {"fn": CDLRISEFALL3METHODS, "bars": 5, "cn": ("上升三法", "下降三法"), "mode": "pair"},
    "CDLSEPARATINGLINES": {"fn": CDLSEPARATINGLINES, "bars": 2, "cn": "分离线", "mode": "signed"},
    "CDLSHOOTINGSTAR": {"fn": CDLSHOOTINGSTAR, "bars": 1, "cn": "射击之星", "mode": "fixed_neg"},
    "CDLSHORTLINE": {"fn": CDLSHORTLINE, "bars": 1, "cn": "短线", "mode": "signed"},
    "CDLSPINNINGTOP": {"fn": CDLSPINNINGTOP, "bars": 1, "cn": "纺锤线", "mode": "neutral"},
    "CDLSTALLEDPATTERN": {"fn": CDLSTALLEDPATTERN, "bars": 3, "cn": "停顿形态", "mode": "fixed_neg"},
    "CDLSTICKSANDWICH": {"fn": CDLSTICKSANDWICH, "bars": 3, "cn": "条形三明治", "mode": "fixed_pos"},
    "CDLTAKURI": {"fn": CDLTAKURI, "bars": 1, "cn": "探水竿", "mode": "fixed_pos"},
    "CDLTASUKIGAP": {"fn": CDLTASUKIGAP, "bars": 3, "cn": ("向上跳空并列阴阳线", "向下跳空并列阴阳线"), "mode": "pair"},
    "CDLTHRUSTING": {"fn": CDLTHRUSTING, "bars": 2, "cn": "插入线", "mode": "fixed_neg"},
    "CDLTRISTAR": {"fn": CDLTRISTAR, "bars": 3, "cn": "三星", "mode": "signed"},
    "CDLUNIQUE3RIVER": {"fn": CDLUNIQUE3RIVER, "bars": 3, "cn": "奇特三河床", "mode": "fixed_pos"},
    "CDLUPSIDEGAP2CROWS": {"fn": CDLUPSIDEGAP2CROWS, "bars": 3, "cn": "向上跳空双鸦", "mode": "fixed_neg"},
    "CDLXSIDEGAP3METHODS": {"fn": CDLXSIDEGAP3METHODS, "bars": 3, "cn": ("向上跳空三法", "向下跳空三法"), "mode": "pair"},
    "TWEEZER_TOP": {"fn": TWEEZER_TOP, "bars": 2, "cn": "镊顶", "mode": "fixed_neg"},
    "TWEEZER_BOTTOM": {"fn": TWEEZER_BOTTOM, "bars": 2, "cn": "镊底", "mode": "fixed_pos"},
}


# ---- TA-Lib exact bridge (vendored libta-lib).
# SOFTGAP_DEFAULT_FALSE_AND_HARD_FAIL_T509
# CDL_* 必须走桥接；缺库明确失败，禁止静默退回纯 Python。
# soft_gap 默认关闭：主标签/图上只用精确命中；soft_gap 仅可写入单独字段。
_GAP_SOFT_KEYS = {
    "CDLABANDONEDBABY", "CDLDOJISTAR", "CDLKICKING", "CDLKICKINGBYLENGTH",
    "CDLMORNINGSTAR", "CDLEVENINGSTAR", "CDLMORNINGDOJISTAR", "CDLEVENINGDOJISTAR",
    "CDL2CROWS", "CDLUPSIDEGAP2CROWS", "CDLTASUKIGAP", "CDLGAPSIDESIDEWHITE",
    "CDLBREAKAWAY", "CDLMATHOLD", "CDLXSIDEGAP3METHODS", "CDLTRISTAR",
    "CDLCONCEALBABYSWALL",
}
_PURE_FN = {k: v["fn"] for k, v in CATALOG.items() if k.startswith("CDL")}
_TALIB_OK = None
_TALIB_REQUIRED_MSG = (
    "缺 libta-lib，禁止静默退回纯 Python。"
    "切产必须带上候选 lib/libta-lib.so（或确认运行库即为该候选 vendored 这份）。"
)


class TalibLibraryMissing(RuntimeError):
    """缺 vendored libta-lib 时明确失败。"""


def _talib_ok() -> bool:
    global _TALIB_OK
    if _TALIB_OK is not None:
        return _TALIB_OK
    try:
        from talib_cdl_bridge import available
        _TALIB_OK = bool(available())
    except Exception:
        _TALIB_OK = False
    return _TALIB_OK


def require_talib() -> None:
    """CDL_* 判定前必须成功；失败抛错，不回退纯 Python。"""
    if _talib_ok():
        return
    try:
        from talib_cdl_bridge import require as _br_require, TalibLibraryMissing as _BrMiss
        _br_require()
    except Exception as e:
        if e.__class__.__name__ == "TalibLibraryMissing":
            raise TalibLibraryMissing(str(e)) from e
        raise TalibLibraryMissing(_TALIB_REQUIRED_MSG) from e
    if not _talib_ok():
        raise TalibLibraryMissing(_TALIB_REQUIRED_MSG)


def _talib_at(key: str, o, h, l, c, i: int) -> int:
    """Exact TA-Lib value; requires lib (no silent 0-from-fallback)."""
    require_talib()
    if i < 0:
        return 0
    from talib_cdl_bridge import value_at
    return int(value_at(key, o, h, l, c, i))


def _install_talib_wrappers():
    """Wrap CDL_* to TA-Lib only. Missing lib → fail on call, never pure-Python CDL."""
    for key in list(_PURE_FN.keys()):
        def _make(k):
            def _fn(o, h, l, c, i, *a, **kw):
                return int(_talib_at(k, o, h, l, c, i))
            _fn.__name__ = k
            return _fn
        wrapped = _make(key)
        CATALOG[key]["fn"] = wrapped
        globals()[key] = wrapped

_install_talib_wrappers()

PATTERN_BARS = {}
for _k, _m in CATALOG.items():
    cn = _m["cn"]
    bars = _m["bars"]
    if isinstance(cn, tuple):
        PATTERN_BARS[cn[0]] = bars
        PATTERN_BARS[cn[1]] = bars
    else:
        PATTERN_BARS[cn] = bars
        PATTERN_BARS[f"看涨{cn}"] = bars
        PATTERN_BARS[f"看跌{cn}"] = bars


def detect_all_at(o, h, l, c, i: int, *, include_soft_gap: bool = False) -> list[tuple]:
    """Return list of (name, bars, abs_signal[, soft_gap]) at end bar i.

    默认精确口径（include_soft_gap=False）。CDL_* 必须 TA-Lib；缺库明确失败。
    soft_gap 仅在显式 include_soft_gap=True 时用纯 Python 跳空放宽补标，并标 soft_gap=True；
    镊顶/镊底仍为纯 Python（非 TA-Lib）。
    """
    require_talib()
    o, h, l, c = _arr(o), _arr(h), _arr(l), _arr(c)
    hits = []
    for key, meta in CATALOG.items():
        if i + 1 < meta["bars"]:
            continue
        soft = False
        try:
            if key.startswith("CDL"):
                val = int(_talib_at(key, o, h, l, c, i) or 0)
                if val == 0 and include_soft_gap and key in _GAP_SOFT_KEYS:
                    try:
                        sval = int(_PURE_FN[key](o, h, l, c, i))
                    except Exception:
                        sval = 0
                    if sval != 0:
                        val = sval
                        soft = True
            else:
                # TWEEZER_* etc.
                val = int(meta["fn"](o, h, l, c, i))
        except TalibLibraryMissing:
            raise
        except Exception:
            val = 0
        name = _name_for(key, val)
        if name:
            hits.append((name, meta["bars"], abs(val), soft))
    return hits


def select_labels(hits: Iterable, *, max_chars: int = 48, max_names: int = 6) -> str:
    """同一点多个命中都保留；太挤时优先根数更多的反转形态。"""
    items = []
    for h in hits:
        if isinstance(h, tuple):
            if len(h) >= 3:
                items.append((h[0], h[1], h[2]))
            else:
                continue
        elif isinstance(h, str) and h:
            items.append((h, PATTERN_BARS.get(h, 1), 100))
    if not items:
        return ""
    # unique by name, keep max bars
    by = {}
    for name, bars, sig in items:
        if name not in by or bars > by[name][1]:
            by[name] = (name, bars, sig)
    items = list(by.values())
    items.sort(key=lambda x: (-x[1], 0 if x[0] in REVERSAL else 1, x[0]))
    # if crowded, keep preference order already sorted
    text = "、".join(n for n, _, _ in items)
    if len(items) > max_names or len(text) > max_chars:
        kept = []
        for name, bars, sig in items:
            kept.append(name)
            t = "、".join(kept)
            if len(kept) >= max_names or len(t) > max_chars:
                break
        # ensure we didn't drop all multi-bar reversals if any
        return "、".join(kept)
    return text


def labels_at(o, h, l, c, i: int, role: str = ROLE_OTHER) -> str:
    if i is None or i < 0:
        return ""
    return select_labels(detect_all_at(o, h, l, c, int(i), include_soft_gap=False))


def full_labels_at(o, h, l, c, i: int) -> str:
    """该点全部命中，按 select_labels 的优先顺序（根数多、反转优先）顿号连接，不截断。"""
    if i is None or i < 0:
        return ""
    return select_labels(
        detect_all_at(o, h, l, c, int(i), include_soft_gap=False),
        max_chars=10**6, max_names=10**6,
    )


def implemented_catalog() -> list[str]:
    return list(CATALOG.keys())


def pivot_roles_hs_short(side: str = "short") -> dict:
    if side == "long":
        return {
            "p0": ROLE_PEAK, "L": ROLE_TROUGH, "H": ROLE_TROUGH, "R": ROLE_TROUGH,
            "lt": ROLE_PEAK, "rt": ROLE_PEAK, "break_i": ROLE_PEAK,
        }
    return {
        "p0": ROLE_TROUGH, "L": ROLE_PEAK, "H": ROLE_PEAK, "R": ROLE_PEAK,
        "lt": ROLE_TROUGH, "rt": ROLE_TROUGH, "break_i": ROLE_TROUGH,
    }


def collect_pivot_indices(row: dict, df=None) -> dict:
    out = {}
    for k in ("p0", "L", "H", "R", "lt", "rt", "break_i"):
        v = row.get(k)
        if v is None and k == "p0":
            v = row.get("v6_ls_start") or row.get("sym_p0")
        if v is None and k == "break_i":
            v = row.get("t") or row.get("first_break_t")
            vs = (row.get("volume_score_adv") or {})
            if v is None:
                v = vs.get("break_i")
            ts = (row.get("time_span") or {})
            if v is None:
                v = ts.get("break_i")
        if v is None:
            continue
        try:
            ii = int(v)
        except (TypeError, ValueError):
            continue
        if df is not None and (ii < 0 or ii >= len(df)):
            continue
        out[k] = ii
    return out


def annotate_row_candle_patterns(row: dict, df) -> dict:
    """主标签精确口径；soft_gap 只进 candle_pattern_soft_gap，不进图上主标签。"""
    if df is None or not len(df):
        row["candle_pattern_labels"] = {}
        row["candle_pattern_soft_gap"] = {}
        return row
    require_talib()
    side = "long" if (
        row.get("side") == "long" or row.get("pattern") == "ihs"
        or ("倒" in str(row.get("pattern_cn") or ""))
    ) else "short"
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    piv = collect_pivot_indices(row, df)
    labels = {}
    any_engulf = False
    any_dark = False
    soft_map = {}
    for key, idx in piv.items():
        exact_hits = detect_all_at(o, h, l, c, idx, include_soft_gap=False)
        lab = select_labels(exact_hits, max_chars=10**6, max_names=10**6)
        # soft_gap 单独探测，不并入主标签
        soft_hits = detect_all_at(o, h, l, c, idx, include_soft_gap=True)
        soft_only = [
            h[0] for h in soft_hits
            if len(h) > 3 and h[3] and h[0] not in {x[0] for x in exact_hits}
        ]
        if lab:
            labels[key] = lab
            if "吞没" in lab:
                any_engulf = True
            if "乌云盖顶" in lab:
                any_dark = True
        if soft_only:
            soft_map[key] = soft_only
    row["candle_pattern_labels"] = labels
    row["candle_pattern_soft_gap"] = soft_map
    if any_engulf:
        row["pivot_engulfing"] = True
    elif "pivot_engulfing" not in row:
        row["pivot_engulfing"] = False
    if any_dark:
        row["dark_cloud_cover"] = True
    elif "dark_cloud_cover" not in row:
        row["dark_cloud_cover"] = False
    return row


def _wrap_names(names: list[str], per_line: int = 2) -> str:
    lines = ["、".join(names[k:k + per_line]) for k in range(0, len(names), per_line)]
    return "\n".join(lines)


def _priority_keep(names: list[str], k: int) -> list[str]:
    """缩短显示时保留前 k 个（已按根数多、反转优先排序）。"""
    return names[:max(1, k)]


def _seg_hits_rect(p, q, rect) -> bool:
    """线段 pq 是否与矩形相交（Liang-Barsky）。"""
    x0, y0 = rect.x0, rect.y0
    x1, y1 = rect.x1, rect.y1
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return True


def draw_labels_on_ax(ax, df, row, *, font=None, zorder: int = 9, fontsize: float = 6.5):
    """登记形态标注；实际排版推迟到 fig.savefig（此时颈线、分数条、入场/止损线都已画完）。"""
    labs = row.get("candle_pattern_labels") or {}
    if not labs:
        return
    fig = ax.figure
    fig._cpl_pending = (ax, df, row, font, zorder, fontsize)
    if not getattr(fig, "_cpl_savefig_wrapped", False):
        orig = fig.savefig

        def _savefig(*a, **k):
            pend = getattr(fig, "_cpl_pending", None)
            if pend is not None and not getattr(fig, "_cpl_done", False):
                fig._cpl_done = True
                try:
                    _layout_labels(pend[0], pend[1], pend[2], font=pend[3],
                                   zorder=pend[4], fontsize=pend[5])
                except Exception as e:  # 标注失败不影响出图
                    print(f"  candle pattern layout skipped: {type(e).__name__} {e}", flush=True)
            return orig(*a, **k)

        fig.savefig = _savefig
        fig._cpl_savefig_wrapped = True


def _layout_labels(ax, df, row, *, font=None, zorder: int = 9, fontsize: float = 6.5):
    """把各点形态名放在该点旁：换行、错开、必要时引线；避开已有文字、K线、颈线/结构线。

    行数据 row["candle_pattern_labels"] 不改（完整名单）。若图上为可读必须缩短，
    省略项记入 row["candle_pattern_chart_display"][key]["omitted"]，文字末尾加「…」。
    """
    labs = row.get("candle_pattern_labels") or {}
    if not labs:
        return
    from matplotlib.transforms import Bbox

    fig = ax.figure
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    o = df["open"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    piv = collect_pivot_indices(row, df)
    keys = [k for k in ("p0", "L", "lt", "H", "rt", "R", "break_i") if k in labs and k in piv and labs[k]]
    keys += [k for k in labs if k not in keys and k in piv and labs[k]]
    if not keys:
        return

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dpi_scale = fig.dpi / 72.0

    # ---- 障碍：已有文字
    obstacles = []  # (Bbox, kind)
    texts = list(ax.texts)
    for lg in ([ax.get_legend()] if ax.get_legend() is not None else []):
        texts.append(lg)
    for t in texts:
        try:
            if not t.get_visible():
                continue
            if hasattr(t, "get_text") and not str(t.get_text()).strip():
                continue
            bb = t.get_window_extent(rend)
            obstacles.append((bb.expanded(1.04, 1.15), "text"))
        except Exception:
            continue
    # ---- 障碍：K线（影线+实体）
    candle_segs = []
    x0v, x1v = ax.get_xlim()
    for i in range(max(0, int(np.floor(min(x0v, x1v)))), min(len(df) - 1, int(np.ceil(max(x0v, x1v)))) + 1):
        a = ax.transData.transform((i, float(l[i])))
        b = ax.transData.transform((i, float(h[i])))
        bl = ax.transData.transform((i - 0.34, 0))[0]
        br = ax.transData.transform((i + 0.34, 0))[0]
        candle_segs.append(Bbox.from_extents(min(bl, br), min(a[1], b[1]), max(bl, br), max(a[1], b[1])))
    # ---- 障碍：线（颈线、结构折线、入场/止损/目标横线）
    line_segs = []
    for ln in ax.lines:
        try:
            if not ln.get_visible():
                continue
            pts = ln.get_xydata()
            if pts is None or len(pts) < 2:
                continue
            dp = ln.get_transform().transform(pts)
            for j in range(len(dp) - 1):
                if np.all(np.isfinite(dp[j])) and np.all(np.isfinite(dp[j + 1])):
                    line_segs.append((tuple(dp[j]), tuple(dp[j + 1])))
        except Exception:
            continue
    for ln in list(ax.collections):
        pass

    axbb = ax.get_window_extent(rend)
    pad = 3.0 * dpi_scale

    def conflicts(bb, placed):
        b = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
        if b.x0 < axbb.x0 + 2 or b.x1 > axbb.x1 - 2 or b.y0 < axbb.y0 + 2 or b.y1 > axbb.y1 - 2:
            return True
        for ob, _k in obstacles:
            if b.overlaps(ob):
                return True
        for cb in candle_segs:
            if b.overlaps(cb):
                return True
        for p, q in line_segs:
            if _seg_hits_rect(p, q, b):
                return True
        for pb in placed:
            if b.overlaps(pb):
                return True
        return False

    placed = []
    display = {}
    # 先放命中多的点（更需要空间），但保持可读；顺序按 x
    order = sorted(keys, key=lambda k: piv[k])
    for key in order:
        i = piv[key]
        names = [x for x in str(labs[key]).split("、") if x]
        if not names:
            continue
        anchor_hi = ax.transData.transform((i, float(h[i])))
        anchor_lo = ax.transData.transform((i, float(l[i])))
        cx = anchor_hi[0]
        top_y = max(anchor_hi[1], anchor_lo[1])
        bot_y = min(anchor_hi[1], anchor_lo[1])

        omitted = []
        chosen = None
        # 逐步尝试：全部名字（每行2个 / 每行1个），再按优先顺序缩短
        variants = []
        for k in range(len(names), 0, -1):
            keep = _priority_keep(names, k)
            for per in (2, 1, 3):
                variants.append((keep, per))
        for keep, per in variants:
            txt = _wrap_names(keep, per)
            probe = ax.text(0, 0, txt, fontsize=fontsize, fontproperties=font,
                            ha="left", va="bottom", linespacing=1.15,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#adb5bd", lw=0.4))
            tb = probe.get_window_extent(rend)
            probe.remove()
            w, hh = tb.width, tb.height
            gap = 6.0 * dpi_scale
            cands = []
            # 上下方向：从近到远
            for step in range(0, 40):
                dist = gap + step * 7.0 * dpi_scale
                for dxf in (0.0, -0.5, 0.5, -1.0, 1.0):
                    dx = dxf * w
                    # 上方：文字底部在 top_y + dist
                    cands.append((cx - w / 2 + dx, top_y + dist, dist + abs(dx) * 0.6))
                    # 下方：文字顶部在 bot_y - dist
                    cands.append((cx - w / 2 + dx, bot_y - dist - hh, dist + abs(dx) * 0.6))
            # 左右侧
            for step in range(0, 12):
                dist = gap + 4 * dpi_scale + step * 8.0 * dpi_scale
                for vy in (0.0, 0.5, -0.5, 1.0, -1.0):
                    yb = (top_y + bot_y) / 2 - hh / 2 + vy * hh
                    cands.append((cx + dist + 4 * dpi_scale, yb, dist + abs(vy) * hh * 0.6 + 6))
                    cands.append((cx - dist - 4 * dpi_scale - w, yb, dist + abs(vy) * hh * 0.6 + 6))
            cands.sort(key=lambda t: t[2])
            for x, y, _cost in cands:
                bb = Bbox.from_extents(x, y, x + w, y + hh)
                if not conflicts(bb, placed):
                    chosen = (txt, bb)
                    break
            if chosen is not None:
                omitted = [n for n in names if n not in keep]
                break
        if chosen is None:
            # 实在放不下：只显示第一个优先名，放在点上方近处（极端兜底）
            keep = names[:1]
            txt = keep[0]
            probe = ax.text(0, 0, txt, fontsize=fontsize, fontproperties=font, ha="left", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#adb5bd", lw=0.4))
            tb = probe.get_window_extent(rend)
            probe.remove()
            bb = Bbox.from_extents(cx - tb.width / 2, top_y + 6 * dpi_scale,
                                   cx + tb.width / 2, top_y + 6 * dpi_scale + tb.height)
            chosen = (txt, bb)
            omitted = names[1:]
        txt, bb = chosen
        if omitted:
            txt = txt + "…"
            # 加省略号后重新量宽，保持左下角不变；若变宽后冲突则接受（极少）
            probe = ax.text(0, 0, txt, fontsize=fontsize, fontproperties=font, ha="left", va="bottom",
                            linespacing=1.15,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#adb5bd", lw=0.4))
            tb = probe.get_window_extent(rend)
            probe.remove()
            bb = Bbox.from_extents(bb.x0, bb.y0, bb.x0 + tb.width, bb.y0 + tb.height)
        # 文字像素框 -> 轴坐标
        inv = ax.transData.inverted()
        (dx0, dy0) = inv.transform((bb.x0, bb.y0))
        t = ax.text(dx0, dy0, txt, fontsize=fontsize, fontproperties=font, color="#495057",
                    ha="left", va="bottom", linespacing=1.15, zorder=zorder,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#adb5bd", lw=0.4, alpha=0.88))
        try:
            t.set_gid(f"candle_pattern:{key}")
        except Exception:
            pass
        # 引线：从点（上方标签连最高价，下方连最低价）到文字框最近点
        bcx, bcy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        if bb.y0 >= top_y:
            src = (cx, top_y)
            dst = (min(max(cx, bb.x0), bb.x1), bb.y0)
        elif bb.y1 <= bot_y:
            src = (cx, bot_y)
            dst = (min(max(cx, bb.x0), bb.x1), bb.y1)
        elif bb.x0 >= cx:
            src = (cx, (top_y + bot_y) / 2)
            dst = (bb.x0, min(max(src[1], bb.y0), bb.y1))
        else:
            src = (cx, (top_y + bot_y) / 2)
            dst = (bb.x1, min(max(src[1], bb.y0), bb.y1))
        dist_px = float(np.hypot(dst[0] - src[0], dst[1] - src[1]))
        if dist_px > 10 * dpi_scale:
            s_d = inv.transform(src)
            d_d = inv.transform(dst)
            ln, = ax.plot([s_d[0], d_d[0]], [s_d[1], d_d[1]], color="#adb5bd", lw=0.6,
                          ls=":", zorder=zorder - 1)
            ln.set_gid(f"candle_pattern_leader:{key}")
        placed.append(Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad))
        shown = [n for n in names if n not in omitted]
        display[key] = {"shown": "、".join(shown), "omitted": omitted,
                        "reason": "图上拥挤，按根数更多的反转形态优先保留" if omitted else ""}
    row["candle_pattern_chart_display"] = display
    try:
        import scan_15m as _SC
        _SC.relayout_price_labels(ax, df, row, font=font)
    except Exception as e:
        print(f"  price label relayout skipped: {type(e).__name__} {e}", flush=True)


# ---------------------------------------------------------------------------
# T-45 / T-46（2026-12-17）：K线形态标注写进通知文案。只展示/辅助参考，
# 不是通知门，不改任何状态、止损、止盈、RR_MIN、未回踩不追。
NOTIFY_LINE_PREFIX = "K线形态标注（只作参考，不作通知门）："
_NOTIFY_POINT_ORDER = ["p0", "L", "lt", "H", "rt", "R", "break_i"]
_NOTIFY_POINT_CN_SHORT = {"p0": "起点", "L": "左肩", "lt": "左谷", "H": "头",
                          "rt": "右谷", "R": "右肩", "break_i": "破位"}
_NOTIFY_POINT_CN_LONG = {"p0": "起点", "L": "左肩", "lt": "左颈", "H": "头",
                         "rt": "右颈", "R": "右肩", "break_i": "破位"}


def _row_is_ihs_long(row: dict) -> bool:
    return (row.get("side") == "long" or row.get("pattern") == "ihs"
            or "倒" in str(row.get("pattern_cn") or "")
            or str(row.get("signal_id") or "").startswith("ihs-long"))


def candle_pattern_notify_line(row: dict) -> str:
    """各点位 K 线形态一行文字；没有任何命中则返回空串（不写「无」）。"""
    labs = row.get("candle_pattern_labels")
    if not isinstance(labs, dict) or not labs:
        return ""
    cn = _NOTIFY_POINT_CN_LONG if _row_is_ihs_long(row) else _NOTIFY_POINT_CN_SHORT
    items = []
    for k in _NOTIFY_POINT_ORDER + [k for k in labs if k not in _NOTIFY_POINT_ORDER]:
        v = labs.get(k)
        if v:
            items.append(f"{cn.get(k, k)}：{v}")
    if not items:
        return ""
    return NOTIFY_LINE_PREFIX + "；".join(items)


def append_candle_pattern_notify_text(row: dict, fields=("notify_body",)) -> dict:
    """把形态标注行追加到指定文案字段（幂等）。异常只跳过，不影响通知。"""
    try:
        line = candle_pattern_notify_line(row)
        if not line:
            return row
        row["candle_pattern_notify_line"] = line
        for f in fields:
            body = row.get(f)
            if body is None and f != "notify_body":
                continue
            body = str(body or "")
            if NOTIFY_LINE_PREFIX in body:
                continue
            row[f] = (body + ("\n" if body else "") + line).strip()
    except Exception:
        pass
    return row
