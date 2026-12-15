"""段内红绿量能标注加分（只标注，不成门）。

规格：/workspace/trading/coordination/20261208_intra_leg_green_red_volume_score_spec.md
授权：三栋 t469u（统筹转述）接受「段内红绿量能只标注加分」。

本模块是纯函数集合：输入 df + 段端点 → 段内绿/红根数、绿/红量、绿/红均量、
展示标签、模范判定与段内加分。它：
- 不导入、不修改任何生产模块；段端点由调用方（或本模块的只读适配函数）给出；
- 输出只写 ``intra_leg_*`` 命名空间的标注字段，不写 may_enter / blocks /
  notify / veto / gate 类字段；
- 不改认肩、夹角、RR_MIN、官方止损/止盈、段间阶梯（段间仍用整段量）。
测试通过不是盈利验证；加减分未验证。
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

MISSING = "未核到"
ONE_SIDE_NONE = "一侧无根"
UNVERIFIED_NOTE = "未验证"

# 展示带宽（经验展示用；不是通知门、不得回锁）。
OBVIOUS_RATIO = 1.2   # 红均量/绿均量 ≥ 1.2（含）才写「明显」；镜像侧对称
FLAT_LO, FLAT_HI = 0.9, 1.1  # 0.9 ≤ 绿均量/红均量 ≤ 1.1（含）为「持平」
_EPS = 1e-12

PATTERN_SHORT = "hs_short"   # 头肩顶做空
PATTERN_IHS = "ihs_long"     # 倒头肩做多（镜像）
PATTERNS = (PATTERN_SHORT, PATTERN_IHS)

UP_LEGS = ("左肩↑", "头↑", "右肩↑")
DOWN_LEGS = ("左肩↓", "头↓", "右肩↓")
ALL_LEGS = ("左肩↑", "左肩↓", "头↑", "头↓", "右肩↑", "右肩↓")

# 各形态两组「阶梯」：攻向端点的三段 / 端点后反向三段。
LADDERS = {
    PATTERN_SHORT: {"up": UP_LEGS, "down": DOWN_LEGS},
    PATTERN_IHS: {"down": DOWN_LEGS, "up": UP_LEGS},
}
LADDER_ROLE = {
    PATTERN_SHORT: {"up": "上涨段（攻向峰）", "down": "下跌段（峰后回落）"},
    PATTERN_IHS: {"down": "下跌段（攻向谷）", "up": "上涨段（谷后反弹）"},
}
IMPRESSION = {
    "up": "段内红绿：上涨模范阶梯",
    "down": "段内红绿：下跌模范阶梯",
}

# 模范加分文案（做空按规格 3.1/3.2；倒头肩为镜像文案，带「镜像」字样）。
BONUS_TEXT = {
    PATTERN_SHORT: {
        "左肩↑": "加分（攻势健康）",
        "头↑": "加分（攻势走弱）",
        "右肩↑": "加分（抛压占优）",
        "左肩↓": "加分（回落偏健康消化）",
        "头↓": "加分（抛压起来）",
        "右肩↓": "加分（下跌段抛压占优）",
    },
    PATTERN_IHS: {
        "左肩↓": "加分（杀跌有量·镜像）",
        "头↓": "加分（杀跌走弱·镜像）",
        "右肩↓": "加分（杀跌衰竭·镜像）",
        "左肩↑": "加分（反弹偏健康消化·镜像）",
        "头↑": "加分（反弹买盘起来·镜像）",
        "右肩↑": "加分（反弹段买盘占优·镜像）",
    },
}
# 非模范时的展示词（规格：头段「未走弱」、右肩段「未占优」）。
NOT_MODEL_TEXT = {
    "left": "未加分",
    "head": "未走弱",
    "right": "未占优",
}

OUTPUT_PREFIX = "intra_leg_"
FORBIDDEN_OUTPUT_KEYS = (
    "may_enter", "blocks", "notify", "veto", "gate", "stop", "tp1", "rr",
    "target", "entry",
)


# ---------------------------------------------------------------- helpers
def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _idx(x):
    if x is None:
        return None
    try:
        if isinstance(x, float) and math.isnan(x):
            return None
        return int(x)
    except (TypeError, ValueError):
        return None


def fmt_wan_per_bar(v) -> str:
    x = _finite(v)
    if x is None:
        return "无"
    return f"{x / 1e4:.1f}万/根"


def _position(leg: str) -> str:
    if leg.startswith("左肩"):
        return "left"
    if leg.startswith("头"):
        return "head"
    if leg.startswith("右肩"):
        return "right"
    raise ValueError(f"unknown leg name: {leg!r}")


def _dominant_color(pattern: str, leg: str) -> str:
    """模范阶梯左侧（左肩段）占优的颜色。

    做空：左肩段绿>红 → dominant=green。
    倒头肩镜像：攻向谷的左肩↓红>绿 → dominant=red；谷后反弹的左肩↑亦镜像为红>绿。
    """
    if pattern == PATTERN_SHORT:
        return "green"
    if pattern == PATTERN_IHS:
        return "red"
    raise ValueError(f"unknown pattern: {pattern!r}")


def candle_colors(open_, close) -> np.ndarray:
    """'g' if close>=open（绿柱/上涨日），'r' if close<open（红柱/下跌日），'?' 非有限。"""
    o = np.asarray(open_, dtype=float)
    c = np.asarray(close, dtype=float)
    out = np.full(o.shape, "?", dtype="<U1")
    ok = np.isfinite(o) & np.isfinite(c)
    out[ok & (c >= o)] = "g"
    out[ok & (c < o)] = "r"
    return out


# ---------------------------------------------------------------- segment metrics
def intra_leg_metrics(df: pd.DataFrame, start, end, last_closed=None) -> dict:
    """段内绿/红统计，闭区间 [start, end]，含两端点，只计已收盘根。

    与现网 volume_advance_observe.interval_volume 同口径：start>end、越界、
    end 在 last_closed 之后、区间内量非有限 → 未核到。另：开/收盘非有限 → 未核到。
    """
    out = {
        "start": _idx(start), "end": _idx(end),
        "n_g": None, "n_r": None, "V_g": None, "V_r": None,
        "avg_g": None, "avg_r": None, "total": None, "bar_count": None,
        "missing": True, "missing_reason": None,
    }
    s, e = out["start"], out["end"]
    if s is None or e is None:
        out["missing_reason"] = "missing_index"
        return out
    if s > e:
        out["missing_reason"] = "start_after_end"
        return out
    n = len(df)
    if s < 0 or e >= n:
        out["missing_reason"] = "index_out_of_range"
        return out
    lc = _idx(last_closed)
    if lc is not None and e > lc:
        out["missing_reason"] = "end_not_closed"
        return out
    if "volume" not in df.columns or "open" not in df.columns or "close" not in df.columns:
        out["missing_reason"] = "missing_column"
        return out
    vol = df["volume"].to_numpy(dtype=float)[s : e + 1]
    if vol.size == 0 or not np.isfinite(vol).all():
        out["missing_reason"] = "nonfinite_volume"
        return out
    col = candle_colors(df["open"].to_numpy(dtype=float)[s : e + 1],
                        df["close"].to_numpy(dtype=float)[s : e + 1])
    if (col == "?").any():
        out["missing_reason"] = "nonfinite_ohlc"
        return out
    g, r = col == "g", col == "r"
    n_g, n_r = int(g.sum()), int(r.sum())
    V_g, V_r = float(vol[g].sum()), float(vol[r].sum())
    out.update(
        n_g=n_g, n_r=n_r, V_g=V_g, V_r=V_r,
        avg_g=(V_g / n_g if n_g else None),
        avg_r=(V_r / n_r if n_r else None),
        total=float(vol.sum()), bar_count=int(vol.size),
        missing=False, missing_reason=None,
    )
    return out


# ---------------------------------------------------------------- relation labels
def relation_label(avg_g, avg_r, n_g, n_r) -> dict:
    """绿/红均量关系展示标签。

    relation ∈ {持平, 红明显>绿, 红略强, 绿明显>红, 绿略强, 一侧无根, 未核到}
    """
    if not n_g and not n_r:
        return {"relation": MISSING, "g_over_r": None, "r_over_g": None}
    if not n_g or not n_r:
        return {"relation": ONE_SIDE_NONE, "g_over_r": None, "r_over_g": None,
                "present_side": "green" if n_g else "red"}
    ag, ar = _finite(avg_g), _finite(avg_r)
    if ag is None or ar is None:
        return {"relation": MISSING, "g_over_r": None, "r_over_g": None}
    if ag == 0 and ar == 0:
        return {"relation": MISSING, "g_over_r": None, "r_over_g": None,
                "note": "两侧均量为零"}
    g_over_r = math.inf if ar == 0 else ag / ar
    r_over_g = math.inf if ag == 0 else ar / ag
    if FLAT_LO - _EPS <= g_over_r <= FLAT_HI + _EPS:
        rel = "持平"
    elif r_over_g + _EPS >= OBVIOUS_RATIO:
        rel = "红明显>绿"
    elif g_over_r + _EPS >= OBVIOUS_RATIO:
        rel = "绿明显>红"
    elif ar > ag:
        rel = "红略强"
    else:
        rel = "绿略强"
    return {"relation": rel, "g_over_r": g_over_r, "r_over_g": r_over_g}


def _cmp(a, b) -> int:
    """-1 if a<b, 0 equal, 1 if a>b (tolerance)."""
    if abs(a - b) <= _EPS * max(1.0, abs(a), abs(b)):
        return 0
    return 1 if a > b else -1


def model_check(pattern: str, leg: str, metrics: dict, rel: dict) -> dict:
    """模范判定（只加分标注）。返回 model(True/False/None) 与 verdict 文案。"""
    pos = _position(leg)
    dom = _dominant_color(pattern, leg)
    other = "red" if dom == "green" else "green"
    dom_cn, oth_cn = ("绿", "红") if dom == "green" else ("红", "绿")
    if metrics.get("missing"):
        return {"model": None, "bonus": 0, "verdict": MISSING}
    if rel.get("relation") == ONE_SIDE_NONE:
        return {"model": None, "bonus": 0, "verdict": f"{ONE_SIDE_NONE}，不加分"}
    if rel.get("relation") == MISSING:
        return {"model": None, "bonus": 0, "verdict": MISSING}
    a_dom = metrics["avg_g"] if dom == "green" else metrics["avg_r"]
    a_oth = metrics["avg_r"] if dom == "green" else metrics["avg_g"]
    c = _cmp(a_dom, a_oth)  # dominant vs other
    relation = rel["relation"]
    flat = relation == "持平"
    oth_obvious = relation == (f"{oth_cn}明显>{dom_cn}")
    dom_obvious = relation == (f"{dom_cn}明显>{oth_cn}")
    if pos == "left":
        ok = c > 0  # 左肩：占优色均量 > 另一色均量
    elif pos == "head":
        ok = flat or c < 0  # 头：持平，或占优色均量 < 另一色均量
    else:
        ok = oth_obvious  # 右肩：另一色均量明显 > 占优色均量（≥1.2 含）
    if ok:
        verdict = BONUS_TEXT[pattern][leg]
    else:
        if pos == "head" and dom_obvious:
            verdict = NOT_MODEL_TEXT["head"]
        elif pos == "right":
            verdict = NOT_MODEL_TEXT["right"]
        else:
            verdict = NOT_MODEL_TEXT["left"]
    return {"model": bool(ok), "bonus": 1 if ok else 0, "verdict": verdict,
            "dominant_color": dom, "other_color": other}


def segment_text(leg: str, metrics: dict, rel: dict, chk: dict) -> str:
    if metrics.get("missing"):
        return f"{leg} {MISSING}"
    g = fmt_wan_per_bar(metrics.get("avg_g")) if metrics.get("n_g") else "无"
    r = fmt_wan_per_bar(metrics.get("avg_r")) if metrics.get("n_r") else "无"
    relation = rel.get("relation")
    paren = relation
    verdict = chk.get("verdict") or ""
    if relation == ONE_SIDE_NONE:
        # verdict already says 「一侧无根，不加分」; do not repeat it in the parenthesis.
        return f"{leg} 绿{g} · 红{r}（{verdict or ONE_SIDE_NONE}）".rstrip()
    return f"{leg} 绿{g} · 红{r}（{relation}）{verdict}".rstrip()


def evaluate_segment(df: pd.DataFrame, leg: str, start, end, *,
                     pattern: str = PATTERN_SHORT, last_closed=None) -> dict:
    if pattern not in PATTERNS:
        raise ValueError(pattern)
    m = intra_leg_metrics(df, start, end, last_closed=last_closed)
    rel = relation_label(m.get("avg_g"), m.get("avg_r"), m.get("n_g"), m.get("n_r"))
    chk = model_check(pattern, leg, m, rel)
    out = {"leg": leg, "pattern": pattern, **m, **rel, **chk}
    out["text"] = segment_text(leg, m, rel, chk)
    return out


# ---------------------------------------------------------------- ladder / summary
def evaluate_intra_leg(df: pd.DataFrame, segments: Mapping[str, tuple], *,
                       pattern: str = PATTERN_SHORT, last_closed=None) -> dict:
    """对给定段端点逐段评估，并给两组阶梯加分与综合印象。

    segments: {段名: (start, end)}，段名为 ALL_LEGS 之一；缺的段标未核到。
    返回 dict 只含 intra_leg_* 标注字段（不写 may_enter / blocks 等）。
    """
    if pattern not in PATTERNS:
        raise ValueError(pattern)
    legs = {}
    for leg in ALL_LEGS:
        se = segments.get(leg)
        if se is None:
            se = (None, None)
        legs[leg] = evaluate_segment(df, leg, se[0], se[1], pattern=pattern,
                                     last_closed=last_closed)
    ladders = {}
    impressions = []
    for key, names in LADDERS[pattern].items():
        trio = [legs[n] for n in names]
        bonus = sum(int(t["bonus"]) for t in trio)
        all_model = all(t["model"] is True for t in trio)
        ladders[key] = {
            "legs": list(names),
            "role": LADDER_ROLE[pattern][key],
            "bonus": bonus,
            "max_bonus": 3,
            "all_model": all_model,
            "impression": IMPRESSION[key] if all_model else None,
        }
        if all_model:
            impressions.append(IMPRESSION[key])
    total = sum(l["bonus"] for l in ladders.values())
    result = {
        OUTPUT_PREFIX + "pattern": pattern,
        OUTPUT_PREFIX + "legs": legs,
        OUTPUT_PREFIX + "ladders": ladders,
        OUTPUT_PREFIX + "bonus_up": ladders["up"]["bonus"],
        OUTPUT_PREFIX + "bonus_down": ladders["down"]["bonus"],
        OUTPUT_PREFIX + "bonus_total": total,
        OUTPUT_PREFIX + "impressions": impressions,
        OUTPUT_PREFIX + "annotation_only": True,
        OUTPUT_PREFIX + "unverified": UNVERIFIED_NOTE,
    }
    result[OUTPUT_PREFIX + "text"] = format_intra_leg_lines(result)
    assert_annotation_only(result)
    return result


def format_intra_leg_lines(result: dict) -> str:
    """出图/通知正文可用的 1～2+ 行文字（默认不接线生产 runner）。"""
    legs = result[OUTPUT_PREFIX + "legs"]
    pattern = result[OUTPUT_PREFIX + "pattern"]
    lines = []
    for key, names in LADDERS[pattern].items():
        lad = result[OUTPUT_PREFIX + "ladders"][key]
        body = "；".join(legs[n]["text"] for n in names)
        lines.append(f"段内红绿·{lad['role']}：{body}｜加分 {lad['bonus']}/3")
    for imp in result[OUTPUT_PREFIX + "impressions"]:
        lines.append(imp)
    lines.append(f"段内红绿加分合计 {result[OUTPUT_PREFIX + 'bonus_total']}/6（只标注，{UNVERIFIED_NOTE}，不成门）")
    return "\n".join(lines)


def attach_intra_leg_annotation(row: dict, result: dict) -> dict:
    """把标注复制到 row 的 intra_leg_* 字段；不触碰任何其它字段。返回新 dict。"""
    new = dict(row)
    for k, v in result.items():
        if not k.startswith(OUTPUT_PREFIX):
            continue
        new[k] = v
    return new


def assert_annotation_only(obj) -> None:
    """审计：输出键不得含 may_enter / blocks / notify / veto / gate 等门禁字段。"""
    def walk(o, path=""):
        if isinstance(o, Mapping):
            for k, v in o.items():
                ks = str(k).lower()
                for bad in FORBIDDEN_OUTPUT_KEYS:
                    if bad in ks and not ks.startswith(OUTPUT_PREFIX):
                        raise AssertionError(f"forbidden gate-like key: {path}{k}")
                walk(v, f"{path}{k}.")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{path}{i}.")
    walk(obj)


# ---------------------------------------------------------------- endpoint adapters (read-only)
def short_segments_from_adv(adv: Mapping) -> dict:
    """做空：沿用现网量能分段端点（不重算、不改）。

    左肩↑ [p0, L]；左肩↓ [L, lt]；头↑ [lt, H]；头↓ [H, rt]；右肩↑ [rt, R]；
    右肩↓ = V_RD 最后一腿 [rs_down.start, rs_down.end]（未破颈则未核到）。
    adv 为 volume_score_annotate.volumes_for_set / attach_segments_to_adv 的输出。
    """
    rd = adv.get("rs_down") or {}
    rd_ok = not rd.get("missing", True)
    return {
        "左肩↑": (adv.get("p0"), adv.get("L")),
        "左肩↓": (adv.get("L"), adv.get("lt")),
        "头↑": (adv.get("lt"), adv.get("H")),
        "头↓": (adv.get("H"), adv.get("rt")),
        "右肩↑": (adv.get("rt"), adv.get("R")),
        "右肩↓": (rd.get("start"), rd.get("end")) if rd_ok else (None, None),
    }


def ihs_segments_from_points(points: Mapping) -> dict:
    """倒头肩镜像端点（价格取负后与短边同一套分段）。

    points: p0=起跌高点, L=左肩低, lt=左颈峰, H=头低, rt=右颈峰, R=右肩低,
            break_i=首次收盘上破外延颈根, rs_up_start=可选：右肩低与上破之间
            最近一个回落低点（对应短边「破颈前最近反弹高点」）。
    左肩↓ [p0, L]；左肩↑ [L, lt]；头↓ [lt, H]；头↑ [H, rt]；右肩↓ [rt, R]；
    右肩↑ = 上破前最后一腿 [rs_up_start or R, break_i]（未上破则未核到）。
    """
    brk = _idx(points.get("break_i"))
    start = points.get("rs_up_start")
    if start is None:
        start = points.get("R")
    return {
        "左肩↓": (points.get("p0"), points.get("L")),
        "左肩↑": (points.get("L"), points.get("lt")),
        "头↓": (points.get("lt"), points.get("H")),
        "头↑": (points.get("H"), points.get("rt")),
        "右肩↓": (points.get("rt"), points.get("R")),
        "右肩↑": (start, brk) if brk is not None else (None, None),
    }


# ---------------------------------------------------------------- short chart labels
_SHORT_LEG = {
    "左肩↑": "左↑", "头↑": "头↑", "右肩↑": "右↑",
    "左肩↓": "左↓", "头↓": "头↓", "右肩↓": "右↓",
}


def short_relation(rel_label: str | None) -> str:
    """Compact relation for the volume-band / row-6 short label."""
    return {
        "持平": "绿≈红",
        "红明显>绿": "红明显>绿",
        "红略强": "红略强",
        "绿明显>红": "绿明显>红",
        "绿略强": "绿略强",
        ONE_SIDE_NONE: "一侧无根",
        MISSING: MISSING,
    }.get(rel_label or "", rel_label or MISSING)


def intra_leg_short_label(result: dict) -> str:
    """One short line, e.g. 「段内 左↑绿>红 / 头↑绿≈红 / 右↑红明显>绿｜左↓… / 头↓… / 右↓…」."""
    legs = result[OUTPUT_PREFIX + "legs"]
    pattern = result[OUTPUT_PREFIX + "pattern"]
    groups = []
    for key in ("up", "down") if pattern == PATTERN_SHORT else ("down", "up"):
        names = LADDERS[pattern][key]
        groups.append(" / ".join(
            f"{_SHORT_LEG[n]}{short_relation(legs[n].get('relation'))}" for n in names
        ))
    line = "段内 " + "｜".join(groups)
    imps = result.get(OUTPUT_PREFIX + "impressions") or []
    if imps:
        line += "｜" + "；".join(i.replace("段内红绿：", "") for i in imps)
    return line
