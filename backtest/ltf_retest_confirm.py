"""T-60: 低维度周期多维共振确认（回攻颈线失败三类节点）。

第二次通知节点：
  1) not_to_neck          不到颈线就回落
  2) above_neck_below_rs  过颈线不到右肩（含微刺右肩边受阻）
  3) second_break         二次破颈线

低周期映射：15m→5m+3m；1H→15m+5m；4H→1H+15m。
多维证据：K线反转形态 / 成交量配合 / MACD·RSI 动能转弱。
T-62 升级：0–100 分四维量化（结构/K线/量能/指标）；第二次≥55、第三次≥60；≥2 维且必须含结构或K线；拦截单根缩量弱阴。
只读两所公开K线；带缓存与超时；失败降级为不推送（防误报），绝不抛异常卡主扫。
不下单。未回踩不追空不变。
"""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Callable

import entry_quant_confirm as EQ

# ---- constants ----
LTF_MAP = {
    "15m": ("5m", "3m"),
    "1h": ("15m", "5m"),
    "4h": ("1h", "15m"),
}
STEP_MS = {
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}
OKX_BAR = {
    "3m": "3m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1H",
    "4h": "4H",
}
VOL_BASE_N = 20
VOL_CONFIRM_MULT = 1.2
VOL_SHRINK_MULT = 0.8
FETCH_TIMEOUT_S = 6.0
CACHE_TTL_S = 60.0
LOOK_BARS = 8  # LTF bars ending at/before HTF confirm close to inspect

NODE_NOT_TO_NECK = "not_to_neck"
NODE_ABOVE_NECK_BELOW_RS = "above_neck_below_rs"
NODE_SECOND_BREAK = "second_break"

_CACHE: dict[str, tuple[float, list]] = {}


def classify_node(
    *,
    result: str,
    reached_neck: bool = False,
    closed_above: bool = False,
    is_second_break: bool = False,
    ep_high: float | None = None,
    rs: float | None = None,
) -> str:
    """Map classify/followup labels onto the three T-60 nodes."""
    if is_second_break:
        return NODE_SECOND_BREAK
    r = result or ""
    if r.startswith("回攻失败（未到颈线）") or (not reached_neck and "未到颈线" in r):
        return NODE_NOT_TO_NECK
    if not reached_neck and not closed_above and "未到颈线" not in r and r.startswith("回攻失败"):
        return NODE_NOT_TO_NECK
    # wick-reject / closed-above then fail / 待核微刺右肩 → node 2
    return NODE_ABOVE_NECK_BELOW_RS


def rs_micro_touch_note(ep_high: float | None, rs: float | None, stop: float | None = None,
                       mirror_pivot: float | None = None) -> str:
    """Annotate 触及/微刺右肩边受阻 when high grazes RS but stop not hit."""
    if ep_high is None or rs is None:
        return ""
    try:
        h, r = float(ep_high), float(rs)
    except (TypeError, ValueError):
        return ""
    if r <= 0:
        return ""
    # within 0.15% of RS or absolute few ticks relative to price
    # Ratio must use the REAL right-shoulder price. Under the long mirror y'=P-y,
    # |h'-r'| = |h-r| but r' is about 1, so divide by the real RS = P - r'.
    denom = r if mirror_pivot is None else abs(float(mirror_pivot) - r)
    if denom <= 0:
        return ""
    near = abs(h - r) / denom <= 0.0015 or h >= r
    stop_hit = False
    if stop is not None:
        try:
            stop_hit = h >= float(stop)
        except (TypeError, ValueError):
            stop_hit = False
    if near and not stop_hit:
        if h >= r:
            return "触及/微刺右肩边受阻（盘中到过右肩高/边，收盘被打回右肩内侧且未触止损）"
        return "接近右肩边受阻（最高贴近右肩，收盘未站上右肩且未触止损）"
    return ""


# ---- indicators (pure python / light) ----
def _ema(xs: list[float], n: int) -> list[float | None]:
    if not xs or n <= 0:
        return [None] * len(xs)
    out: list[float | None] = [None] * len(xs)
    a = 2.0 / (n + 1)
    s = 0.0
    for i, v in enumerate(xs):
        if i == 0:
            s = v
        else:
            s = a * v + (1 - a) * s
        out[i] = s if i >= n - 1 else (s if i == 0 else a * v + (1 - a) * (out[i - 1] or v))
        # warm-up: still produce values; death-cross logic uses recent bars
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
    # Wilder / ewm alpha=1/period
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
    # signal on available line values (treat None as 0 early)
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
        window = vols[i - n : i]  # exclude current
        out[i] = sum(window) / n if window else None
    return out


# ---- candle patterns (short / bearish; long = mirrored bars upstream) ----
def _body(o, c):
    return abs(c - o)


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
    b2 = _body(o[i], c[i])
    if not (c[i - 2] > o[i - 2] and b0 > 0):
        return False
    if b1 > b0 * 0.5:
        return False
    return c[i] < o[i] and c[i] < (o[i - 2] + c[i - 2]) / 2


def _top_fractal_break(o, h, l, c, i) -> bool:
    """Clear top fractal: middle high peak, then close breaks prior low with real body."""
    if i < 2:
        return False
    if not (h[i - 1] > h[i - 2] and h[i - 1] > h[i]):
        return False
    rng = h[i] - l[i]
    body = abs(c[i] - o[i])
    if rng <= 0 or body < max(rng * 0.45, (h[i - 1] - l[i - 1]) * 0.25):
        return False
    return c[i] < l[i - 1] and c[i] < o[i]


def _two_bear_bodies(o, h, l, c, i) -> bool:
    """Two consecutive decisive bear bodies (not tiny chop)."""
    if i < 1:
        return False
    if not (c[i] < o[i] and c[i - 1] < o[i - 1] and c[i] < c[i - 1]):
        return False
    for j in (i - 1, i):
        rng = h[j] - l[j]
        body = abs(c[j] - o[j])
        if rng <= 0 or body < rng * 0.55:
            return False
    # meaningful drop vs prior close
    return (o[i - 1] - c[i]) / max(abs(o[i - 1]), 1e-12) >= 0.0015


def detect_bearish_candles(bars: list, i: int) -> list[str]:
    if i < 0 or i >= len(bars):
        return []
    o = [float(b[1]) for b in bars]
    h = [float(b[2]) for b in bars]
    l = [float(b[3]) for b in bars]
    c = [float(b[4]) for b in bars]
    names = []
    checks = [
        ("看跌吞没", lambda: _engulfing_bear(o, h, l, c, i)),
        ("乌云盖顶", lambda: _dark_cloud(o, h, l, c, i)),
        ("黄昏星", lambda: _evening_star(o, h, l, c, i)),
        ("射击之星", lambda: _shooting_star(o, h, l, c, i)),
        ("长上影受阻", lambda: _long_upper_reject(o, h, l, c, i)),
        ("顶分型跌破前低", lambda: _top_fractal_break(o, h, l, c, i)),
        ("连续实体阴线压制", lambda: _two_bear_bodies(o, h, l, c, i)),
    ]
    for cn, fn in checks:
        try:
            if fn():
                names.append(cn)
        except Exception:
            pass
    return names


# ---- volume / indicator evidence ----
def volume_evidence(bars: list, focus_i: int) -> tuple[bool, list[str]]:
    notes = []
    if focus_i < 0 or focus_i >= len(bars) or len(bars[focus_i]) < 6:
        return False, notes
    vols = [float(b[5]) if len(b) > 5 and b[5] is not None else 0.0 for b in bars]
    vma = _vol_ma(vols)
    v = vols[focus_i]
    base = vma[focus_i]
    ok = False
    if base and base > 0:
        r = v / base
        if r >= VOL_CONFIRM_MULT:
            notes.append(f"确认棒量比 {r:.2f}×近{VOL_BASE_N}均量（≥{VOL_CONFIRM_MULT}）")
            ok = True
        # bounce shrink + turn expand
        if focus_i >= 2 and vma[focus_i - 1]:
            prev_r = vols[focus_i - 1] / vma[focus_i - 1] if vma[focus_i - 1] else 0
            if prev_r <= VOL_SHRINK_MULT and r >= VOL_CONFIRM_MULT:
                notes.append(f"反弹缩量({prev_r:.2f}×)+转弱放量({r:.2f}×)")
                ok = True
        if not ok:
            notes.append(f"确认棒量比 {r:.2f}×（未达{VOL_CONFIRM_MULT}）")
    else:
        notes.append("量能基线不足")
    return ok, notes


def indicator_evidence(bars: list, focus_i: int) -> tuple[bool, list[str]]:
    notes = []
    if focus_i < 5 or focus_i >= len(bars):
        return False, notes
    try:
        import ltf_indicator_guard as _LIG
        bars = _LIG.normalize_bars(bars)
        if focus_i >= len(bars):
            focus_i = len(bars) - 1
    except Exception:
        _LIG = None
    closes = [float(b[4]) for b in bars]
    _line, _sig, hist = _macd(closes)
    rsi = _rsi(closes, 14)
    ok = False
    # MACD hist flip / death: prior >0 and now <=0, or 3-bar decline from local peak
    h0 = hist[focus_i]
    h1 = hist[focus_i - 1] if focus_i >= 1 else None
    h2 = hist[focus_i - 2] if focus_i >= 2 else None
    dif_now = _line[focus_i] if focus_i < len(_line) else None
    dea_now = _sig[focus_i] if focus_i < len(_sig) else None
    if h0 is not None and h1 is not None:
        note = None
        if _LIG is not None:
            note = _LIG.macd_note_for_evidence(h1, h0, dif_now, dea_now, side="short")
        elif h1 > 0 and h0 <= 0:
            note = "MACD柱翻绿/死叉（柱由正转负）"
        if note:
            notes.append(note)
            ok = True
        elif h2 is not None and h0 < h1 < h2 and h2 > 0 and (h2 - h0) >= max(abs(h2) * 0.5, 1e-8):
            # only count shortening when the decay is material (not tiny chop)
            notes.append("MACD柱连续缩短（动能衰减）")
            ok = True
    # RSI: 明确拐头 = 高位(>=70)回落，或顶背离；不做 60 附近软回落
    r0 = rsi[focus_i]
    peak = None
    peak_i = None
    for j in range(max(0, focus_i - 6), focus_i + 1):
        rj = rsi[j]
        if rj is None:
            continue
        if peak is None or rj > peak:
            peak, peak_i = rj, j
    if r0 is not None and peak is not None and peak_i is not None and peak_i < focus_i:
        drop = peak - r0
        if peak >= 70 and drop >= 5:
            notes.append(f"RSI高位回落（{peak:.1f}→{r0:.1f}）")
            ok = True
        if focus_i >= 4:
            highs = [float(b[2]) for b in bars]
            i_now = focus_i
            i_prev = max(0, focus_i - 4)
            prev_hi = max(highs[i_prev:i_now] or [highs[i_now]])
            if highs[i_now] >= prev_hi and rsi[i_prev] is not None:
                if highs[i_now] >= highs[i_prev] and r0 < rsi[i_prev] - 3 and peak >= 65:
                    notes.append("RSI顶背离迹象（价新高/近高而RSI更低）")
                    ok = True
    if not ok:
        if h0 is not None:
            notes.append(f"MACD柱={h0:.5g}、RSI={None if r0 is None else round(r0, 1)}（未见明确拐头）")
        else:
            notes.append("指标样本不足")
    return ok, notes


def _scan_window_evidence(bars: list, end_i: int) -> dict:
    """Scan last few bars ending at end_i for best bearish evidence."""
    candle_hits: list[str] = []
    vol_ok = False
    vol_notes: list[str] = []
    ind_ok = False
    ind_notes: list[str] = []
    best_i = end_i
    start = max(0, end_i - 3)
    for i in range(start, end_i + 1):
        names = detect_bearish_candles(bars, i)
        if names:
            candle_hits = list(dict.fromkeys(candle_hits + [f"{n}@{i}" for n in names]))
            # prefer latest with pattern
            best_i = i
    # volume / indicator on best pattern bar or end_i
    focus = best_i if candle_hits else end_i
    vol_ok, vol_notes = volume_evidence(bars, focus)
    ind_ok, ind_notes = indicator_evidence(bars, focus)
    # also allow volume/indicator on end_i if focus differed
    if focus != end_i:
        vok2, vn2 = volume_evidence(bars, end_i)
        iok2, in2 = indicator_evidence(bars, end_i)
        vol_ok = vol_ok or vok2
        ind_ok = ind_ok or iok2
        if vok2:
            vol_notes = list(dict.fromkeys(vol_notes + vn2))
        if iok2:
            ind_notes = list(dict.fromkeys(ind_notes + in2))
    candle_names = []
    for h in candle_hits:
        candle_names.append(h.split("@", 1)[0])
    candle_names = list(dict.fromkeys(candle_names))
    return {
        "candle_ok": bool(candle_names),
        "candle_names": candle_names,
        "volume_ok": vol_ok,
        "volume_notes": vol_notes,
        "indicator_ok": ind_ok,
        "indicator_notes": ind_notes,
        "focus_i": focus,
    }


STRONG_CANDLES = {
    "看跌吞没", "乌云盖顶", "黄昏星", "射击之星",
}
# 连续实体阴线 / 顶分型 / 长上影：节点2/3可算K线维；节点1不算「明确反转」

def _gate(node: str, ev: dict) -> tuple[bool, str]:
    names = ev.get("candle_names") or []
    strong = any(n in STRONG_CANDLES for n in names)
    weak_candle = bool(names) and not strong
    c_any = bool(names)
    v, ind = ev["volume_ok"], ev["indicator_ok"]
    # For counting 2/3 on nodes 2/3, any candle counts
    c = c_any
    n_hit = sum(1 for x in (c, v, ind) if x)
    if node == NODE_NOT_TO_NECK:
        # 节点1：必须有明确反转K线（吞没/乌云/黄昏星/射击之星），且量能或强指标
        if strong and (v or ind):
            return True, "节点1严格门槛通过（明确反转K线 + 量能或指标）"
        why_k = "明确反转有" if strong else ("仅弱形态/无" if weak_candle or not c_any else "无")
        return False, (
            f"节点1严格门槛未过（需吞没/乌云/黄昏星/射击之星等明确反转K线，且量能或指标至少一项；"
            f"K线={why_k} 量={'有' if v else '无'} 指标={'有' if ind else '无'}）"
        )
    if n_hit >= 2:
        return True, f"节点门槛通过（{n_hit}/3 维共振）"
    return False, f"节点门槛未过（仅 {n_hit}/3 维；需至少2维）"


# ---- fetch ----
def _cache_get(key: str) -> list | None:
    hit = _CACHE.get(key)
    if not hit:
        return None
    ts, rows = hit
    if time.time() - ts > CACHE_TTL_S:
        return None
    return rows


def _cache_set(key: str, rows: list) -> None:
    _CACHE[key] = (time.time(), rows)


def clear_cache() -> None:
    _CACHE.clear()


def fetch_ltf_bars(
    exchange: str,
    symbol: str,
    tf: str,
    end_ms: int,
    *,
    limit: int = 80,
    timeout_s: float = FETCH_TIMEOUT_S,
) -> list:
    """Fetch completed klines ending at/before end_ms. Bars: [ts,o,h,l,c,vol]."""
    step = STEP_MS.get(tf)
    if not step:
        return []
    start_ms = end_ms - (limit + 2) * step
    key = f"{exchange}|{symbol}|{tf}|{start_ms}|{end_ms}|{limit}"
    cached = _cache_get(key)
    if cached is not None:
        return cached
    rows: list = []
    if exchange == "binance":
        import binance_data
        # T-98 fix: do NOT pass start_ms = end_ms - (limit + 2) * step together with limit to Binance,
        # because Binance klines paginate forward from startTime and truncate the newest 1-2 completed bars
        # (causing a deterministic +1 bar / +5m delay on every 5m LTF alert). Passing end_ms only returns
        # the newest bars ending at end_ms.
        fetch_limit = min(int(limit) + 2, 500)
        df = binance_data.fetch(
            symbol, tf, fetch_limit,
            start_ms=None, end_ms=end_ms, allow_okx_in_pool=True,
        )
        if df is not None and len(df):
            for rec in df.itertuples(index=False):
                ts = int(rec.open_time)
                if ts + step <= end_ms + 1:  # completed by end_ms
                    rows.append([ts, float(rec.open), float(rec.high), float(rec.low), float(rec.close), float(rec.volume)])
    else:
        # OKX history-candles: after = newer-than cursor going backward
        bar = OKX_BAR.get(tf, tf)
        after = end_ms + step
        remain = limit
        while remain > 0:
            batch = min(100, remain)
            u = (
                f"https://www.okx.com/api/v5/market/history-candles?instId={symbol}"
                f"&bar={bar}&after={after}&limit={batch}"
            )
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            data = json.load(urllib.request.urlopen(req, timeout=timeout_s)).get("data") or []
            if not data:
                break
            for k in data:
                if k[8] != "1":
                    continue
                ts = int(k[0])
                if start_ms <= ts and ts + step <= end_ms + 1:
                    rows.append([ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])])
            after = int(data[-1][0])
            if after < start_ms:
                break
            remain -= len(data)
            time.sleep(0.05)
    try:
        import ltf_indicator_guard as _LIG
        rows = _LIG.normalize_bars(rows)
    except Exception:
        rows.sort(key=lambda r: r[0])
    # dedupe
    seen = set()
    uniq = []
    for r in rows:
        if r[0] in seen:
            continue
        seen.add(r[0])
        uniq.append(r)
    if len(uniq) > limit:
        uniq = uniq[-limit:]
    _cache_set(key, uniq)
    return uniq


def _mirror_bars(bars: list, P: float) -> list:
    out = []
    for b in bars or []:
        nb = [b[0], P - float(b[1]), P - float(b[3]), P - float(b[2]), P - float(b[4])]
        if len(b) > 5:
            nb.append(b[5])
        out.append(nb)
    return out


def _end_index_at_or_before(bars: list, end_ms: int, step: int) -> int:
    """Last bar whose close_ms (=ts+step) <= end_ms."""
    idx = -1
    for i, b in enumerate(bars):
        if int(b[0]) + step <= end_ms + 1:
            idx = i
    return idx


def analyze_ltf_bundle(
    bundle: dict[str, list],
    *,
    confirm_close_ms: int,
    node: str,
    entry_tier: str | None = None,
    neck: float | None = None,
) -> dict:
    """Analyze pre-fetched LTF bar dict {tf: bars} without network.

    T-62: primary gate is 0-100 quant score (structure/candle/volume/indicator).
    Legacy 2/3 boolean merged fields are still filled for display/compat.
    """
    if entry_tier is None:
        entry_tier = "third" if node == NODE_SECOND_BREAK else "second"
    per_tf = {}
    per_tf_scores: dict[str, dict] = {}
    any_candle = False
    any_vol = False
    any_ind = False
    candle_names: list[str] = []
    vol_notes: list[str] = []
    ind_notes: list[str] = []
    for tf, bars in bundle.items():
        step = STEP_MS.get(tf, 0)
        if not bars or not step:
            per_tf[tf] = {"ok": False, "reason": "无K线"}
            continue
        try:
            import ltf_indicator_guard as _LIG
            bars = _LIG.prepare_ltf_bars(bars)
        except Exception:
            bars = sorted(bars, key=lambda b: int(b[0]))
        end_i = _end_index_at_or_before(bars, confirm_close_ms, step)
        if end_i < 0:
            per_tf[tf] = {"ok": False, "reason": "确认时点前无已收盘棒"}
            continue
        ev = _scan_window_evidence(bars, end_i)
        sc = EQ.score_retest_fail_on_bars(bars, end_i, entry_tier=entry_tier, neck=neck)
        per_tf[tf] = {**ev, "quant": sc}
        per_tf_scores[tf] = sc
        if ev["candle_ok"]:
            any_candle = True
            for n in ev["candle_names"]:
                if n not in candle_names:
                    candle_names.append(n)
        if ev["volume_ok"]:
            any_vol = True
            vol_notes.extend(ev["volume_notes"])
        if ev["indicator_ok"]:
            any_ind = True
            ind_notes.extend(ev["indicator_notes"])
    merged = {
        "candle_ok": any_candle,
        "candle_names": candle_names,
        "volume_ok": any_vol,
        "volume_notes": list(dict.fromkeys(vol_notes)),
        "indicator_ok": any_ind,
        "indicator_notes": list(dict.fromkeys(ind_notes)),
    }
    quant = EQ.merge_retest_scores(per_tf_scores, entry_tier=entry_tier)
    ok = bool(quant.get("ok"))
    node_tag = {
        NODE_NOT_TO_NECK: "节点1",
        NODE_ABOVE_NECK_BELOW_RS: "节点2",
        NODE_SECOND_BREAK: "节点3",
    }.get(node, node)
    gate_note = (
        f"{node_tag} T-62量化{'通过' if ok else '未过'}（{quant.get('total', 0)}/100，门槛{quant.get('threshold')}；"
        f"{quant.get('n_dims', 0)}维"
        + (("；" + "；".join(quant.get("reject_reasons") or [])) if not ok else "")
        + "）"
    )
    impulse_hits = [
        (tf, (per_tf_scores[tf].get("impulse_advance") or {}).get("note"))
        for tf in per_tf_scores
        if per_tf_scores[tf].get("impulse_block")
    ]
    impulse_block = bool(impulse_hits) or bool(quant.get("impulse_block"))
    impulse_note = "；".join(n for _, n in impulse_hits if n) or (
        (quant.get("impulse_advance") or {}).get("note") if impulse_block else ""
    )
    if impulse_block:
        ok = False
        gate_note = (
            f"{node_tag} T-63五浪推动反攻拦截（不可把第4浪回踩当反攻失败；谨防扫右肩止损）"
            + (f"：{impulse_note}" if impulse_note else "")
        )
        quant = dict(quant)
        quant["ok"] = False
        quant["impulse_block"] = True
        rr = list(quant.get("reject_reasons") or [])
        if "低周期呈五浪推动反攻，第4浪回踩不可当反攻失败" not in rr:
            rr.append("低周期呈五浪推动反攻，第4浪回踩不可当反攻失败")
        quant["reject_reasons"] = rr
    return {
        "ok": ok,
        "gate_note": gate_note,
        "merged": merged,
        "per_tf": per_tf,
        "ltf_tfs": list(bundle.keys()),
        "quant": quant,
        "entry_tier": entry_tier,
        "impulse_block": impulse_block,
        "impulse_note": impulse_note,
    }


def format_reason_text(result: dict, *, node: str, rs_note: str = "") -> str:
    """Chinese block for notification body (T-62 quant + legacy dims)."""
    tfs = "、".join(result.get("ltf_tfs") or [])
    m = result.get("merged") or {}
    quant = result.get("quant") or {}
    parts = []
    if result.get("impulse_block") or quant.get("impulse_block"):
        parts.append("五浪推动：" + (result.get("impulse_note") or "低周期呈推动浪反攻，谨防扫右肩止损"))
    if m.get("candle_names"):
        parts.append("K线：" + "、".join(m["candle_names"]))
    else:
        parts.append("K线：未见明确反转/受阻形态")
    if m.get("volume_notes"):
        parts.append("量能：" + "；".join(m["volume_notes"][:3]))
    else:
        parts.append("量能：无放量压制")
    if m.get("indicator_notes"):
        parts.append("指标：" + "；".join(m["indicator_notes"][:3]))
    else:
        parts.append("指标：未见明确拐头")
    node_cn = {
        NODE_NOT_TO_NECK: "不到颈线",
        NODE_ABOVE_NECK_BELOW_RS: "过颈线不到右肩",
        NODE_SECOND_BREAK: "二次破颈线",
    }.get(node, node)
    head = "低周期共振理由" if result.get("ok") else "低周期未共振（拦截不推送）"
    lines = [
        f"{head}（节点：{node_cn}；参考周期 {tfs or '无'}）："
        + "；".join(parts)
        + f"。{result.get('gate_note') or ''}"
    ]
    if quant:
        tier = quant.get("entry_tier") or result.get("entry_tier") or "second"
        title = "第二次入场·" if tier == "second" else "第三次入场·"
        lines.append(EQ.format_quant_block(quant, title=title))
    if rs_note:
        lines.append(rs_note + "。")
    if result.get("degraded"):
        lines.append(f"低周期取数降级：{result.get('degrade_reason') or '超时/失败'}，按防误报不推送。")
    return "".join(lines)


def confirm_retest_fail(
    *,
    exchange: str,
    symbol: str,
    tf: str,
    node: str,
    confirm_close_ms: int,
    mirror_pivot: float | None = None,
    fetch_fn: Callable | None = None,
    timeout_s: float = FETCH_TIMEOUT_S,
    prefetched: dict[str, list] | None = None,
    rs_note: str = "",
    entry_tier: str | None = None,
    neck: float | None = None,
) -> dict:
    """Main entry. Returns ok/reasons; never raises."""
    base = {
        "ok": False,
        "node": node,
        "degraded": False,
        "degrade_reason": None,
        "ltf_tfs": list(LTF_MAP.get(tf, ())),
        "merged": {},
        "per_tf": {},
        "reason_text": "",
        "gate_note": "",
    }
    ltf_tfs = LTF_MAP.get(tf)
    if not ltf_tfs:
        base["degraded"] = True
        base["degrade_reason"] = f"无低周期映射:{tf}"
        base["reason_text"] = format_reason_text(base, node=node, rs_note=rs_note)
        return base
    bundle: dict[str, list] = {}
    if prefetched is not None:
        bundle = {k: list(v) for k, v in prefetched.items() if k in ltf_tfs}
    else:
        fetcher = fetch_fn or fetch_ltf_bars
        try:
            for ltf in ltf_tfs:
                bars = fetcher(exchange, symbol, ltf, confirm_close_ms, timeout_s=timeout_s)
                if mirror_pivot is not None:
                    bars = _mirror_bars(bars, float(mirror_pivot))
                bundle[ltf] = bars
        except Exception as ex:
            base["degraded"] = True
            base["degrade_reason"] = f"{type(ex).__name__}:{ex}"[:120]
            base["ltf_tfs"] = list(ltf_tfs)
            base["reason_text"] = format_reason_text(base, node=node, rs_note=rs_note)
            return base
    if mirror_pivot is not None and prefetched is not None:
        bundle = {k: _mirror_bars(v, float(mirror_pivot)) for k, v in bundle.items()}
    tier = entry_tier or ("third" if node == NODE_SECOND_BREAK else "second")
    analyzed = analyze_ltf_bundle(
        bundle, confirm_close_ms=confirm_close_ms, node=node, entry_tier=tier, neck=neck,
    )
    base.update(analyzed)
    base["node"] = node
    base["reason_text"] = format_reason_text(base, node=node, rs_note=rs_note)
    return base


# ---- T-62 first-entry wrapper (HTF + optional LTF) ----
def confirm_first_entry(
    *,
    htf_bars: list,
    complete_i: int,
    neck: float,
    entry: float | None = None,
    stop: float | None = None,
    tp1: float | None = None,
    exchange: str = "",
    symbol: str = "",
    tf: str = "",
    confirm_close_ms: int | None = None,
    mirror_pivot: float | None = None,
    fetch_fn: Callable | None = None,
    timeout_s: float = FETCH_TIMEOUT_S,
    prefetched: dict[str, list] | None = None,
) -> dict:
    """Score first entry; fetch LTF when possible. Never raises."""
    bundle: dict[str, list] = {}
    ltf_tfs = LTF_MAP.get(tf) or ()
    try:
        if prefetched is not None:
            bundle = {k: list(v) for k, v in prefetched.items() if k in ltf_tfs}
        elif confirm_close_ms is not None and ltf_tfs:
            fetcher = fetch_fn or fetch_ltf_bars
            for ltf in ltf_tfs:
                bars = fetcher(exchange, symbol, ltf, int(confirm_close_ms), timeout_s=timeout_s)
                if mirror_pivot is not None:
                    bars = _mirror_bars(bars, float(mirror_pivot))
                bundle[ltf] = bars
        if mirror_pivot is not None and prefetched is not None:
            bundle = {k: _mirror_bars(v, float(mirror_pivot)) for k, v in bundle.items()}
    except Exception as ex:
        score = EQ.score_first_entry(
            htf_bars=htf_bars, complete_i=complete_i, neck=neck,
            entry=entry, stop=stop, tp1=tp1, ltf_bundle=None,
        )
        score["degraded"] = True
        score["degrade_reason"] = f"{type(ex).__name__}:{ex}"[:120]
        # 量化与低周期指标仅参考，降级不拦截第一次入场通知
        score["ok"] = True
        score["reference_only"] = True
        score["reject_reasons"] = list(score.get("reject_reasons") or []) + ["低周期取数失败（仅参考，不拦截）"]
        score["reason_text"] = EQ.format_quant_block(score, title="第一次入场·")
        return score
    score = EQ.score_first_entry(
        htf_bars=htf_bars,
        complete_i=complete_i,
        neck=neck,
        entry=entry,
        stop=stop,
        tp1=tp1,
        ltf_bundle=bundle or None,
        ltf_end_ms=confirm_close_ms,
        step_ms_map=STEP_MS,
    )
    score["ltf_tfs"] = list(bundle.keys())
    score["reason_text"] = EQ.format_quant_block(score, title="第一次入场·")
    return score

