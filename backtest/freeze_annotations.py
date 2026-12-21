"""T-97（三栋 2026-12-20 10:27 拍板三步走第二步）：封版前最后一次轻量标注。

只在首条有效突破确认通知（stage_first_entry_hint / stage_three_close_left）上追加精炼标注与结构化字段：
  1. 弱结构黄灯警示（高/低右肩、头突出度偏低、逆向颈线倾斜；命中突出度偏低或 ≥2 项才标）；
  2. 破颈分阶段量能（破颈单根量比 + 确认段均量比）；
  3. BTC 大盘背景（日线 EMA20/EMA50 + 4H EMA20；拉取失败/离线静默省略）；
  4. 夜盘 00:00–08:59（北京时间）免盯盘口径。

红线：只标注、绝不拦单、绝不改变候选数量/顺序/_push/push；不改官方止损、TP1/TP2、RR_MIN、
四档上限、杠杆、标准夹角、五浪门与扫描池；不加反转 K 线。任何内部异常一律原样返回（fail-open）。
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
import urllib.request

CST = dt.timezone(dt.timedelta(hours=8))

FIRST_VALID_KINDS = frozenset({"stage_first_entry_hint", "stage_three_close_left"})

WEAK_MARK = "⚠️ 弱结构警示"
VOL_MARK = "破颈分阶段量能："
BTC_MARK = "大盘背景："
NIGHT_MARK = "【夜盘免盯盘】"
DEFECT_MARK = "⚠️ 形态/量能缺陷警示"
NIGHT_LINE = ("【夜盘免盯盘】当前处于 00:00–08:59 睡眠时段，建议强制预挂官方止损与 TP1 并降仓处理，"
              "不依赖盘中动态早离。")

PROM_WEAK = 0.35
PULSE_RATIO = 2.0
CONFIRM_GOOD = 1.0

BTC_CACHE_TTL_S = 300.0
BTC_TIMEOUT_S = 3.0
_BTC_CACHE: dict = {"ts": 0.0, "val": None, "tried": False}


# --------------------------------------------------------------------------- helpers
def _f(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def ticket_side(x: dict) -> str:
    side = str(x.get("side") or (x.get("row") or {}).get("side") or "").lower()
    if side == "long" or str(x.get("signal_id") or "").startswith("ihs-long") or x.get("pattern") == "ihs":
        return "long"
    return "short"


def _neck_at(x: dict, t: int) -> float | None:
    try:
        t1, t2 = int(x["t1"]), int(x["t2"])
        if t2 == t1:
            return None
        y1, y2 = float(x["y1"]), float(x["y2"])
        return y1 + (y2 - y1) / (t2 - t1) * (int(t) - t1)
    except Exception:
        return None


def _idx_of(bars: list, t) -> int | None:
    if t is None:
        return None
    try:
        t = int(t)
    except (TypeError, ValueError):
        return None
    for i, b in enumerate(bars or []):
        try:
            if int(b[0]) == t:
                return i
        except Exception:
            continue
    return None


def _chart_idx(x: dict) -> dict:
    for src in (x.get("chart_spec"), x.get("row"), (x.get("row") or {}).get("chart_spec")):
        if isinstance(src, dict) and isinstance(src.get("idx_ms"), dict):
            return src["idx_ms"]
    return {}


# --------------------------------------------------------------------------- 1. weak structure
def structure_points(x: dict, bars: list) -> dict:
    """Closed-bar structure endpoints L/H/R in real prices. Missing -> None (never raises)."""
    out = {"L": None, "H": None, "R": None, "H_t": None, "hgt": None}
    try:
        side = ticket_side(x)
        row = x.get("row") if isinstance(x.get("row"), dict) else {}
        ci = _chart_idx(x)
        li = _idx_of(bars, x.get("L_ms") if x.get("L_ms") is not None else ci.get("L"))
        ri = _idx_of(bars, x.get("rs_t") if x.get("rs_t") is not None else ci.get("R"))
        hi = _idx_of(bars, ci.get("H"))
        if side == "short":
            ext = lambda b: float(b[2])
            pick = max
            L = _f(row.get("ls_high")) or _f((row.get("pattern_quality_observations") or {}).get("ls_high")
                                            if isinstance(row.get("pattern_quality_observations"), dict) else None)
            R = _f(x.get("rs_high")) or _f(row.get("rs_high"))
        else:
            ext = lambda b: float(b[3])
            pick = min
            L = _f(x.get("ls_low")) or _f(row.get("ls_low"))
            R = _f(x.get("rs_low")) or _f(row.get("rs_low"))
        # 已收盘端点 K 线极值优先（票据里的 rs 可能回落为止损价，不作结构端点）
        if li is not None:
            L = ext(bars[li])
        if ri is not None:
            R = ext(bars[ri])
        H = None
        if hi is not None:
            H = ext(bars[hi])
        elif li is not None and ri is not None and ri >= li:
            seg = bars[li:ri + 1]
            if seg:
                hb = pick(seg, key=ext)
                H = ext(hb)
                hi = bars.index(hb)
        if H is None:
            H = _f(x.get("head_low")) if side == "long" else _f(x.get("head_high"))
            if H is None:
                H = _f(row.get("head_low")) if side == "long" else _f(row.get("head_high"))
        out.update(L=L, H=H, R=R)
        if H is not None:
            if hi is not None:
                ht = int(bars[hi][0])
            else:
                ht = None
            out["H_t"] = ht
            if ht is not None:
                nk = _neck_at(x, ht)
                if nk is not None:
                    out["hgt"] = (H - nk) if side == "short" else (nk - H)
        if (out["hgt"] is None or out["hgt"] <= 0) and H is not None:
            # fallback: 形态高度 = 头到两颈线锚点较低者（做多镜像：较高者）
            try:
                y1, y2 = float(x["y1"]), float(x["y2"])
                out["hgt"] = (H - min(y1, y2)) if side == "short" else (max(y1, y2) - H)
            except Exception:
                pass
    except Exception:
        pass
    return out


def neck_tilt_adverse(x: dict) -> bool | None:
    """逆向颈线倾斜：做空上倾（y2>y1）、做多下倾（y2<y1）。缺字段 None。"""
    try:
        y1, y2 = float(x["y1"]), float(x["y2"])
    except Exception:
        return None
    if ticket_side(x) == "short":
        return y2 > y1
    return y2 < y1


def weak_structure(x: dict, bars: list) -> dict:
    res = {"weak": False, "hits": [], "prominence": None, "points": None}
    try:
        side = ticket_side(x)
        p = structure_points(x, bars)
        res["points"] = p
        L, H, R, hgt = p["L"], p["H"], p["R"], p["hgt"]
        hits = []
        if L is not None and R is not None:
            if (side == "short" and R > L) or (side == "long" and R < L):
                hits.append("高右肩" if side == "short" else "低右肩")
        prom = None
        if H is not None and R is not None and hgt is not None and hgt > 0:
            prom = ((H - R) / hgt) if side == "short" else ((R - H) / hgt)
        res["prominence"] = None if prom is None else round(prom, 4)
        prom_weak = prom is not None and prom < PROM_WEAK - 1e-12
        if prom_weak:
            hits.append("头突出度偏低")
        adv = neck_tilt_adverse(x)
        if adv:
            hits.append("逆向颈线倾斜")
        res["hits"] = hits
        res["weak"] = bool(prom_weak or len(hits) >= 2)
    except Exception:
        pass
    return res


def weak_structure_line(x: dict, ws: dict) -> str | None:
    if not ws.get("weak"):
        return None
    names = "/".join(ws.get("hits") or []) or "结构偏弱"
    prom = ws.get("prominence")
    ptxt = f"，头突出度 {prom:.2f}" if isinstance(prom, (int, float)) else ""
    return (f"{WEAK_MARK}（{names}{ptxt}）：结构偏弱，建议降为观察档轻仓或谨慎参与（只提醒，不拦单）。")


# --------------------------------------------------------------------------- 2. staged break volume
def _vol(b) -> float | None:
    try:
        if len(b) > 5 and b[5] is not None:
            v = float(b[5])
            return v if v >= 0 else None
    except Exception:
        pass
    return None


def staged_volume(x: dict, bars: list, confirm_close_ms: int | None) -> dict:
    res = {"break_vol_ratio": None, "confirm_vol_ratio": None, "confirm_n": None}
    try:
        if not bars:
            return res
        bi = _idx_of(bars, x.get("tb"))
        if bi is None:
            return res
        base_vols = [v for v in (_vol(b) for b in bars[max(0, bi - 20):bi]) if v is not None]
        if not base_vols:
            return res
        base = sum(base_vols) / len(base_vols)
        if base <= 0:
            return res
        bv = _vol(bars[bi])
        if bv is not None:
            res["break_vol_ratio"] = round(bv / base, 4)
        tf = str(x.get("tf") or "").lower()
        step = int(x.get("step") or {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}.get(tf, 900_000))
        n_need = 2 if tf == "4h" else 3
        # 确认段末根：收盘时刻 <= confirm_close_ms 的最后一根本周期已收盘 K 线
        end = None
        if confirm_close_ms is not None:
            for i in range(bi, len(bars)):
                if int(bars[i][0]) + step <= int(confirm_close_ms):
                    end = i
                else:
                    break
        if end is None:
            return res
        start = max(bi, end - n_need + 1)
        seg = [v for v in (_vol(b) for b in bars[start:end + 1]) if v is not None]
        if seg:
            res["confirm_vol_ratio"] = round((sum(seg) / len(seg)) / base, 4)
            res["confirm_n"] = len(seg)
    except Exception:
        pass
    return res


def staged_volume_line(sv: dict) -> str | None:
    b, c, n = sv.get("break_vol_ratio"), sv.get("confirm_vol_ratio"), sv.get("confirm_n")
    parts = []
    if b is not None:
        s = f"单根破颈量比 {b:.2f}×"
        if b >= PULSE_RATIO - 1e-12:
            s += "（脉冲放量，易直接走远踏空、严禁追单）"
        parts.append(s)
    if c is not None:
        lbl = f"{n}根确认均量比" if n else "确认均量比"
        tag = "接力良好" if c >= CONFIRM_GOOD - 1e-12 else "量能偏弱、谨防假破"
        parts.append(f"{lbl} {c:.2f}×（{tag}）")
    if not parts:
        return None
    return VOL_MARK + "；".join(parts) + "（只标注）"


# --------------------------------------------------------------------------- 3. BTC context
def _ema(vals: list[float], n: int) -> float | None:
    if len(vals) < n:
        return None
    k = 2.0 / (n + 1)
    e = sum(vals[:n]) / n
    for v in vals[n:]:
        e = v * k + e * (1 - k)
    return e


def _offline_mode() -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    if os.environ.get("HS_BTC_CONTEXT_OFFLINE") == "1":
        return True
    if "--offline" in sys.argv:
        return True
    return False


def _http_json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": "hs-scanner"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _fetch_btc_closes(tf: str, timeout: float) -> list[float] | None:
    """Closed BTC closes oldest->newest. OKX first, Binance fallback. None on failure."""
    now_ms = int(time.time() * 1000)
    step = 86_400_000 if tf == "1d" else 14_400_000
    try:
        bar = "1Dutc" if tf == "1d" else "4H"
        d = _http_json(f"https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT-SWAP&bar={bar}&limit=100", timeout)
        rows = d.get("data") or []
        out = []
        for r in rows:
            t = int(r[0])
            closed = (str(r[8]) == "1") if len(r) > 8 else (t + step <= now_ms)
            if closed:
                out.append((t, float(r[4])))
        out.sort()
        if len(out) >= 55:
            return [c for _, c in out]
    except Exception:
        pass
    try:
        iv = "1d" if tf == "1d" else "4h"
        import binance_data as _BD
        df = _BD.fetch("BTCUSDT", iv, 100)
        if df is not None and len(df):
            out = [
                (int(r.open_time), float(r.close))
                for r in df.itertuples(index=False)
                if int(r.open_time) + step <= now_ms
            ]
            out.sort()
            if len(out) >= 55:
                return [c for _, c in out]
    except Exception:
        pass
    return None


def btc_context_from_closes(d_closes: list[float], h4_closes: list[float]) -> dict | None:
    try:
        e20d, e50d = _ema(d_closes, 20), _ema(d_closes, 50)
        e20h = _ema(h4_closes, 20)
        if None in (e20d, e50d, e20h) or not d_closes or not h4_closes:
            return None
        cd, ch = d_closes[-1], h4_closes[-1]
        if cd < e20d and e20d < e50d:
            daily = "bear"
        elif cd > e20d and e20d > e50d:
            daily = "bull"
        else:
            daily = "range"
        h4 = "bull" if ch > e20h else "bear"
        return {"daily": daily, "h4": h4}
    except Exception:
        return None


_UNSET = object()


def get_btc_context(fetch_fn=None) -> dict | None:
    """Cached (5 min) BTC context. Offline/pytest -> None unless fetch_fn injected. Never raises."""
    try:
        if fetch_fn is None and _offline_mode():
            return None
        now = time.time()
        if fetch_fn is None and _BTC_CACHE["tried"] and now - _BTC_CACHE["ts"] < BTC_CACHE_TTL_S:
            return _BTC_CACHE["val"]
        if fetch_fn is not None:
            val = fetch_fn()
        else:
            d = _fetch_btc_closes("1d", BTC_TIMEOUT_S)
            h = _fetch_btc_closes("4h", BTC_TIMEOUT_S)
            val = btc_context_from_closes(d, h) if d and h else None
        if fetch_fn is None:
            _BTC_CACHE.update(ts=now, val=val, tried=True)
        return val if isinstance(val, dict) else None
    except Exception:
        return None


def btc_line(side: str, ctx: dict | None) -> tuple[str | None, str | None]:
    if not isinstance(ctx, dict) or ctx.get("daily") not in ("bear", "bull", "range"):
        return None, None
    daily, h4 = ctx.get("daily"), ctx.get("h4")
    dcn = {"bear": "日线空头", "bull": "日线多头", "range": "日线震荡"}[daily]
    hcn = "4H 偏多/反弹" if h4 == "bull" else "4H 偏空"
    if side == "long":
        if daily == "bear" or h4 == "bear":
            return (f"⚠️ {BTC_MARK}BTC {dcn}（{hcn}），属逆大盘做多，建议降为观察档轻仓（只提醒，不拦单）", "counter")
        return (f"{BTC_MARK}BTC 顺势配合（{dcn}，{hcn}）", "with")
    if daily == "bull" or h4 == "bull":
        return (f"{BTC_MARK}BTC {hcn if h4 == 'bull' else dcn}（{dcn}；逆势做空提醒，注意仓位控制）", "counter")
    return (f"{BTC_MARK}BTC 顺势配合（{dcn}，{hcn}）", "with")


# --------------------------------------------------------------------------- 4. night
def is_night_window(ms) -> bool:
    try:
        return 0 <= dt.datetime.fromtimestamp(int(ms) / 1000, CST).hour < 9
    except Exception:
        return False


# --------------------------------------------------------------------------- 5. T-98 左肩结构缺陷 + 成交量两项缺陷（纯警示不拦单，多空镜像）
def _rsi14_series(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < period + 1:
        return out
    gains, losses = [], []
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains) / period
    al = sum(losses) / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0.0)) / period
        al = (al * (period - 1) + max(-d, 0.0)) / period
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def _macd_dif_series(closes: list[float], fast: int = 12, slow: int = 26) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < slow:
        return out
    kf, ks = 2.0 / (fast + 1), 2.0 / (slow + 1)
    ef = sum(closes[:fast]) / fast
    for i in range(fast, slow):
        ef = closes[i] * kf + ef * (1.0 - kf)
    es = sum(closes[:slow]) / slow
    out[slow - 1] = ef - es
    for i in range(slow, n):
        ef = closes[i] * kf + ef * (1.0 - kf)
        es = closes[i] * ks + es * (1.0 - ks)
        out[i] = ef - es
    return out


def _mean_vol(bars: list, i0: int, i1: int) -> float | None:
    if not bars or i0 is None or i1 is None:
        return None
    a, b = max(0, min(int(i0), int(i1))), min(len(bars) - 1, max(int(i0), int(i1)))
    vals = []
    for j in range(a, b + 1):
        try:
            v = float(bars[j][5])
            if math.isfinite(v) and v >= 0:
                vals.append(v)
        except Exception:
            continue
    return (sum(vals) / len(vals)) if vals else None


def _resolve_key_indices(x: dict, bars: list) -> dict:
    ci = _chart_idx(x)
    row = x.get("row") if isinstance(x.get("row"), dict) else {}
    li = _idx_of(bars, x.get("L_ms") if x.get("L_ms") is not None else ci.get("L"))
    lti = _idx_of(bars, x.get("t1") if x.get("t1") is not None else ci.get("lt"))
    hi = _idx_of(bars, ci.get("H"))
    rti = _idx_of(bars, x.get("t2") if x.get("t2") is not None else ci.get("rt"))
    ri = _idx_of(bars, x.get("rs_t") if x.get("rs_t") is not None else ci.get("R"))
    bi = _idx_of(bars, x.get("tb") if x.get("tb") is not None else ci.get("break_i"))
    p0 = _idx_of(bars, ci.get("p0")) if ci.get("p0") is not None else None
    if hi is None and lti is not None and rti is not None and rti > lti + 1:
        side = ticket_side(x)
        seg = range(lti + 1, rti)
        try:
            if side == "long":
                hi = min(seg, key=lambda j: float(bars[j][3]))
            else:
                hi = max(seg, key=lambda j: float(bars[j][2]))
        except Exception:
            hi = None
    return {"p0": p0, "L": li, "lt": lti, "H": hi, "rt": rti, "R": ri, "break_i": bi, "row": row}


def left_shoulder_and_span_defects(x: dict, bars: list) -> dict:
    """Detect isolated single-wick left shoulder & overlong head span asymmetry (short & long mirrored).
    Annotation-only; never culls or blocks.
    """
    out: dict = {
        "has_defect": False,
        "hits": [],
        "pin_ls": False,
        "ls_wick_ratio": None,
        "ls_body_ratio": None,
        "overlong_head": False,
        "spans": None,
    }
    try:
        side = ticket_side(x)
        idx = _resolve_key_indices(x, bars or [])
        row = idx["row"]
        li = idx["L"]

        # 1) 孤立长影线/单针左肩（空头看上影，多头看下影）
        if li is not None and bars and 0 <= li < len(bars):
            b = bars[li]
            o, h, l, c = float(b[1]), float(b[2]), float(b[3]), float(b[4])
            rng = h - l
            if rng > 0:
                body = abs(c - o)
                adv_wick = (min(o, c) - l) if side == "long" else (h - max(o, c))
                wr = adv_wick / rng
                br = body / rng
                out["ls_wick_ratio"] = round(wr, 3)
                out["ls_body_ratio"] = round(br, 3)
                if wr >= 0.55 and br <= 0.30:
                    out["pin_ls"] = True
                    w_lbl = "下影" if side == "long" else "上影"
                    out["hits"].append(f"左肩偏单针（{w_lbl}占{wr*100:.0f}%、实体仅{br*100:.0f}%）")

        # 2) 头部跨度相对左右肩过长不对称（如 9:24:7）
        sl = _f(row.get("span_left"))
        sh = _f(row.get("span_head"))
        sr = _f(row.get("span_right"))
        if None in (sl, sh, sr) and isinstance(row.get("time_span"), dict):
            ts = row["time_span"]
            sl = sl if sl is not None else _f(ts.get("span_left"))
            sh = sh if sh is not None else _f(ts.get("span_head"))
            sr = sr if sr is not None else _f(ts.get("span_right"))
        if None in (sl, sh, sr):
            lti, rti, bi, p0 = idx["lt"], idx["rt"], idx["break_i"], idx["p0"]
            if lti is not None and rti is not None and bi is not None:
                if sh is None and rti > lti:
                    sh = float(rti - lti)
                if sr is None and bi > rti:
                    sr = float(bi - rti)
                if sl is None:
                    if p0 is not None and lti > p0:
                        sl = float(lti - p0)
                    elif li is not None and lti > li:
                        sl = float((lti - li) * 2)
        if sl is not None and sh is not None and sr is not None and sl > 0 and sh > 0 and sr > 0:
            isl, ish, isr = int(round(sl)), int(round(sh)), int(round(sr))
            out["spans"] = (isl, ish, isr)
            if ish >= 12 and ish >= 2.0 * max(isl, isr):
                out["overlong_head"] = True
                out["hits"].append(f"头跨度偏长不对称（左{isl}:头{ish}:右{isr}）")

        out["has_defect"] = bool(out["hits"])
    except Exception:
        pass
    return out


def volume_defects(x: dict, bars: list) -> dict:
    """Detect two volume defects (short & long mirrored, annotation-only):
      1) Head advance volume > left-shoulder advance volume AND no RSI/MACD divergence;
      2) Right-shoulder reversal volume significantly weaker than head reversal volume.
    """
    out: dict = {
        "has_defect": False,
        "hits": [],
        "head_vs_ls_adv_ratio": None,
        "no_rsi_macd_div": None,
        "rs_vs_head_rev_ratio": None,
    }
    try:
        side = ticket_side(x)
        idx = _resolve_key_indices(x, bars or [])
        row = idx["row"]
        li, lti, hi, rti, ri, bi, p0 = idx["L"], idx["lt"], idx["H"], idx["rt"], idx["R"], idx["break_i"], idx["p0"]

        # 缺陷①：头部推进量 > 左肩推进量 且 RSI/MACD 均无背离
        head_ls_ratio = _f(row.get("head_vs_ls_adv_ratio"))
        if head_ls_ratio is None and bars and li is not None and lti is not None and hi is not None and hi >= lti:
            ls_start = p0 if (p0 is not None and p0 <= li) else max(0, li - max(1, lti - li))
            v_ls = _mean_vol(bars, ls_start, li)
            v_hd = _mean_vol(bars, lti, hi)
            if v_ls is not None and v_ls > 0 and v_hd is not None:
                head_ls_ratio = v_hd / v_ls
        if head_ls_ratio is not None:
            out["head_vs_ls_adv_ratio"] = round(head_ls_ratio, 2)

        no_div = None
        if row.get("rsi_div") is False and row.get("macd_div") is False:
            no_div = True
        elif bars and li is not None and hi is not None and 0 <= li < hi < len(bars):
            closes = [float(b[4]) for b in bars]
            rsis = _rsi14_series(closes, 14)
            difs = _macd_dif_series(closes, 12, 26)
            rl, rh = rsis[li], rsis[hi]
            dl, dh = difs[li], difs[hi]
            if side == "long":
                rsi_no_div = (rh <= rl) if (rl is not None and rh is not None) else None
                macd_no_div = (dh <= dl) if (dl is not None and dh is not None) else None
            else:
                rsi_no_div = (rh >= rl) if (rl is not None and rh is not None) else None
                macd_no_div = (dh >= dl) if (dl is not None and dh is not None) else None
            if rsi_no_div is not None and macd_no_div is not None:
                no_div = bool(rsi_no_div and macd_no_div)
            elif rsi_no_div is not None:
                no_div = bool(rsi_no_div)
        out["no_rsi_macd_div"] = no_div

        if head_ls_ratio is not None and head_ls_ratio >= 1.15 and no_div is True:
            arr = "↓" if side == "long" else "↑"
            out["hits"].append(f"头推进量高于左肩（头{arr}{head_ls_ratio:.2f}×左{arr}）且RSI/MACD均无背离")

        # 缺陷②：右肩反转/下砸量能明显弱于头部反转量能
        rs_hd_ratio = _f(row.get("rs_vs_head_rev_ratio"))
        if rs_hd_ratio is None and bars and hi is not None and rti is not None and ri is not None and bi is not None:
            v_hd_rev = _mean_vol(bars, hi, rti)
            v_rs_rev = _mean_vol(bars, ri, bi)
            if v_hd_rev is not None and v_hd_rev > 0 and v_rs_rev is not None:
                rs_hd_ratio = v_rs_rev / v_hd_rev
        if rs_hd_ratio is not None:
            out["rs_vs_head_rev_ratio"] = round(rs_hd_ratio, 2)
            if rs_hd_ratio <= 0.55:
                if side == "long":
                    out["hits"].append(f"右肩反攻量能明显弱于头部（右肩↑/头↑={rs_hd_ratio:.2f}×）")
                else:
                    out["hits"].append(f"右肩下砸量能明显弱于头部（右肩↓/头↓={rs_hd_ratio:.2f}×）")

        out["has_defect"] = bool(out["hits"])
    except Exception:
        pass
    return out


def defect_warning_line(sd: dict | None, vd: dict | None) -> str | None:
    hits = []
    if isinstance(sd, dict):
        hits.extend(sd.get("hits") or [])
    if isinstance(vd, dict):
        hits.extend(vd.get("hits") or [])
    if not hits:
        return None
    return f"{DEFECT_MARK}：{'；'.join(hits)}（纯警示不拦单）"


# --------------------------------------------------------------------------- mount
def _confirm_ms(c: dict):
    for s in c.get("signals") or []:
        if isinstance(s, dict) and s.get("confirm_close_ms") is not None:
            return s.get("confirm_close_ms")
    return c.get("confirm_close_ms")


def _append(c: dict, lines: list[str]) -> None:
    if not lines:
        return
    def add(t: str) -> str:
        t = t or ""
        new = [ln for ln in lines if ln not in t]
        if not new:
            return t
        return t.rstrip() + "\n" + "\n".join(new)
    c["text"] = add(c.get("text") or "")
    for s in c.get("signals") or []:
        if isinstance(s, dict):
            s["text"] = add(s.get("text") or "")


def annotate_candidates(x: dict, bars: list, cands: list, *, btc_ctx=_UNSET, btc_fetch_fn=None) -> list:
    """Append T-97 annotations to first valid-break candidates. Never adds/removes/reorders candidates."""
    try:
        if not isinstance(cands, list) or not isinstance(x, dict):
            return cands
        targets = [c for c in cands if isinstance(c, dict) and c.get("kind") in FIRST_VALID_KINDS]
        if not targets:
            return cands
        side = ticket_side(x)
        ws = weak_structure(x, bars or [])
        wline = weak_structure_line(x, ws)
        sd = left_shoulder_and_span_defects(x, bars or [])
        vd = volume_defects(x, bars or [])
        dline = defect_warning_line(sd, vd)
        if btc_ctx is _UNSET:
            btc_ctx = get_btc_context(btc_fetch_fn)
        bline, brel = btc_line(side, btc_ctx)
        for c in targets:
            cms = _confirm_ms(c)
            sv = staged_volume(x, bars or [], cms)
            vline = staged_volume_line(sv)
            night = is_night_window(cms) if cms is not None else False
            lines = [ln for ln in (wline, dline, vline, bline, NIGHT_LINE if night else None) if ln]
            _append(c, lines)
            fields = {
                "t97_weak_structure": {"weak": ws.get("weak"), "hits": ws.get("hits"),
                                       "prominence": ws.get("prominence")},
                "t97_staged_volume": sv,
                "t97_btc_context": ({"ctx": btc_ctx, "relation": brel} if btc_ctx else None),
                "t97_night_unattended": bool(night),
                "t97_annotation_only": True,
                "t98_structure_defects": sd,
                "t98_volume_defects": vd,
            }
            c.update(fields)
            for s in c.get("signals") or []:
                if isinstance(s, dict):
                    s.update(fields)
    except Exception:
        pass
    return cands
