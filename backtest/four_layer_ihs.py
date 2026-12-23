"""倒头肩做多四层镜像（隔离候选）：形态 / 量能 / RSI / MACD，各 0–10，合计 0–40。

只标注，不挡通知，不改 may_enter / status / 官方止损 / RR_MIN。
形态层：右肩高于左肩（低点）、头低于两肩、颈线夹角门 [-6,+6]、时间跨度；高周期多头排列可选。
量能层：优先段内红绿（pattern=ihs_long）；段间若无 volume_advance 则记未评完。
RSI/MACD：头对左肩「价新低 + 指标抬高」背离 6 分；右肩对头指标更强 4 / 持平 2 / 更弱 0。
"""
from __future__ import annotations

import copy

import numpy as np

import four_layer_score_chart as FL
import intra_leg_green_red as IL
import notify_score_and_alt_stop as NSAS

ANGLE_GATE_LO, ANGLE_GATE_HI = FL.ANGLE_GATE_LO, FL.ANGLE_GATE_HI


def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def score_rs_above_ls(ls_low, rs_low, height):
    """镜像：右肩低点高于左肩低点 → 加分。"""
    if ls_low is None or rs_low is None or height is None or height <= 0:
        return None
    if rs_low > ls_low:
        if (rs_low - ls_low) / height >= 0.15:
            return 3
        return 2
    if rs_low == ls_low:
        return 1
    return 0


def score_head_below_shoulders(head_low, ls_low, rs_low, height):
    if head_low is None or ls_low is None or rs_low is None or height is None or height <= 0:
        return None
    lower = min(ls_low, rs_low)
    ratio = (lower - head_low) / height
    if ratio >= 0.20:
        return 2
    if ratio >= 0.10:
        return 1
    return 0


def pattern_layer_ihs(row: dict, df=None) -> dict:
    ls = _finite(row.get("ls_low"))
    rs = _finite(row.get("rs_low"))
    head = _finite(row.get("head_low"))
    if df is not None:
        try:
            if ls is None and row.get("L") is not None:
                ls = float(df["low"].iloc[int(row["L"])])
            if rs is None and row.get("R") is not None:
                rs = float(df["low"].iloc[int(row["R"])])
            if head is None and row.get("H") is not None:
                head = float(df["low"].iloc[int(row["H"])])
        except Exception:
            pass
    y1 = _finite(row.get("y1"))
    y2 = _finite(row.get("y2"))
    height = _finite(row.get("head_height"))
    if height is None and None not in (head, y1, y2):
        # neck at head approx (y1+y2)/2 style fallback already in head_height when packed
        height = max((y1 or 0) - head, (y2 or 0) - head, 0)
    missing = any(v is None for v in (ls, rs, head)) or not height or height <= 0
    theta = row.get("neck_standard_angle_deg")
    items = {
        "rs_above_ls": None if missing else score_rs_above_ls(ls, rs, height),
        "head_below_shoulders": None if missing else score_head_below_shoulders(head, ls, rs, height),
        "neck_angle": FL.score_neck_angle_gate6(theta),
        "time_span": NSAS.score_time_span(row.get("v6_spans") or row.get("spans")),
        "htf_align": None,  # 高周期多头排列：本候选不发明，不计分母
    }
    if missing:
        return {"score": None, "earned": None, "available": None, "items": items,
                "unfinished": ["形态"], "whole_unfinished": True, "theta": theta}
    max_pts = {"rs_above_ls": 3, "head_below_shoulders": 2, "neck_angle": 1,
               "time_span": 2, "htf_align": 2}
    labels = {"rs_above_ls": "右肩高于左肩", "head_below_shoulders": "头低于两肩",
              "neck_angle": "颈线夹角", "time_span": "时间跨度", "htf_align": "高周期多头排列"}
    earned = available = 0
    unfinished = []
    for k, mx in max_pts.items():
        pts = items.get(k)
        if pts is None:
            unfinished.append(labels[k])
            continue
        earned += pts
        available += mx
    if available <= 0:
        return {"score": None, "earned": None, "available": None, "items": items,
                "unfinished": unfinished or ["形态"], "whole_unfinished": True, "theta": theta}
    return {"score": NSAS.scale_dimension(earned, available), "earned": earned,
            "available": available, "items": items, "unfinished": unfinished,
            "whole_unfinished": False, "theta": theta}


def _rsi14(close: np.ndarray) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) < 15:
        return out
    d = np.diff(c)
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    au = np.mean(up[:14])
    ad = np.mean(dn[:14])
    for i in range(14, len(d)):
        au = (au * 13 + up[i]) / 14
        ad = (ad * 13 + dn[i]) / 14
        rs = au / ad if ad > 0 else np.inf
        out[i + 1] = 100 - 100 / (1 + rs) if np.isfinite(rs) else 100.0
    return out


def _macd_hist(close: np.ndarray) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    def ema(a, n):
        out = np.full(len(a), np.nan)
        if len(a) < n:
            return out
        a = np.asarray(a, float)
        k = 2 / (n + 1)
        out[n - 1] = np.mean(a[:n])
        for i in range(n, len(a)):
            out[i] = a[i] * k + out[i - 1] * (1 - k)
        return out
    ema12, ema26 = ema(c, 12), ema(c, 26)
    macd = ema12 - ema26
    signal = ema(np.nan_to_num(macd, nan=0.0), 9)
    # recompute signal only where macd finite
    hist = macd - signal
    return hist


def indicator_layer_ihs(row: dict, df=None, *, kind: str) -> dict:
    dim_name = "RSI" if kind == "rsi" else "MACD"
    if df is None or row.get("L") is None or row.get("H") is None or row.get("R") is None:
        return {"score": None, "earned": None, "available": None,
                "items": {"head_vs_ls": None, "rs_vs_head": None},
                "unfinished": [dim_name], "whole_unfinished": True}
    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    series = _rsi14(close) if kind == "rsi" else _macd_hist(close)
    L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
    ls_i, h_i, rs_i = series[L], series[H], series[R]
    if not all(np.isfinite(x) for x in (ls_i, h_i, rs_i)):
        return {"score": None, "earned": None, "available": None,
                "items": {"head_vs_ls": None, "rs_vs_head": None},
                "unfinished": [dim_name], "whole_unfinished": True}
    ls_px, h_px = float(low[L]), float(low[H])
    price_new_low = h_px < ls_px
    head_pts = 6 if (price_new_low and h_i > ls_i) else 0
    if h_i == rs_i:
        rs_pts = 2
    elif rs_i > h_i:
        rs_pts = 4
    else:
        rs_pts = 0
    earned = head_pts + rs_pts
    return {"score": NSAS.scale_dimension(earned, 10), "earned": earned, "available": 10,
            "items": {"head_vs_ls": head_pts, "rs_vs_head": rs_pts},
            "unfinished": [], "whole_unfinished": False, "price_new_low": price_new_low}


def volume_layer_ihs(row: dict, df=None, last_closed=None) -> dict:
    intra = None
    if df is not None:
        points = {
            "p0": row.get("p0") or row.get("v6_ls_start"),
            "L": row.get("L"), "lt": row.get("lt"), "H": row.get("H"),
            "rt": row.get("rt"), "R": row.get("R"),
            "break_i": row.get("break_i") if row.get("break_i") is not None else row.get("t"),
        }
        segs = IL.ihs_segments_from_points(points)
        try:
            intra = IL.evaluate_intra_leg(df, segs, pattern=IL.PATTERN_IHS, last_closed=last_closed)
        except Exception:
            intra = None
    # Inter-segment volume not wired for IHS yet → only intra counts when present.
    items = {}
    unfinished = ["段间:倒头肩段间未接"]
    intra_e = intra_a = 0
    if intra is None:
        for leg in IL.ALL_LEGS:
            items[f"intra:{leg}"] = None
            unfinished.append(f"段内:{leg}")
    else:
        for leg in IL.ALL_LEGS:
            lg = intra["intra_leg_legs"][leg]
            if lg.get("model") is None:
                items[f"intra:{leg}"] = None
                unfinished.append(f"段内:{leg}")
                continue
            pts = 1 if lg.get("model") else 0
            items[f"intra:{leg}"] = pts
            intra_e += pts
            intra_a += 1
    available = intra_a
    earned = intra_e
    if available <= 0:
        return {"score": None, "earned": None, "available": None, "items": items,
                "unfinished": unfinished or ["量能"], "whole_unfinished": True,
                "inter_earned": None, "inter_available": None,
                "intra_earned": intra_e, "intra_available": intra_a, "_intra": intra}
    return {"score": NSAS.scale_dimension(earned, available), "earned": earned,
            "available": available, "items": items, "unfinished": unfinished,
            "whole_unfinished": False,
            "inter_earned": None, "inter_available": None,
            "intra_earned": intra_e, "intra_available": intra_a, "_intra": intra}


def compute_four_layer_ihs(row: dict, df=None, last_closed=None, *args, **kwargs) -> dict:
    pat = pattern_layer_ihs(row, df)
    vol = volume_layer_ihs(row, df, last_closed=last_closed)
    rsi = indicator_layer_ihs(row, df, kind="rsi")
    macd = indicator_layer_ihs(row, df, kind="hist")

    def sc(d):
        return None if d.get("whole_unfinished") else d.get("score")

    p, v, r_, m = sc(pat), sc(vol), sc(rsi), sc(macd)
    finished = [x for x in (p, v, r_, m) if x is not None]
    total = sum(finished) if finished else None
    denom = 10 * len(finished) if finished else None
    line = FL.summary_line(p, v, r_, m, row=row)
    intra = vol.get("_intra")
    imps = list((intra or {}).get("intra_leg_impressions") or [])
    short = IL.intra_leg_short_label(intra) if intra is not None else "段内 未核到"
    notify = line + (("｜" + "；".join(imps)) if imps else "")
    out = {
        "four_layer_pattern": p,
        "four_layer_volume": v,
        "four_layer_rsi": r_,
        "four_layer_macd": m,
        "four_layer_total": total,
        "four_layer_total_denom": denom,
        "four_layer_summary_line": line,
        "four_layer_notify_line": notify,
        "four_layer_volume_inter_earned": vol.get("inter_earned"),
        "four_layer_volume_inter_available": vol.get("inter_available"),
        "four_layer_volume_intra_earned": vol.get("intra_earned"),
        "four_layer_volume_intra_available": vol.get("intra_available"),
        "four_layer_volume_items": vol.get("items"),
        "four_layer_pattern_items": pat.get("items"),
        "four_layer_neck_angle_gate": [ANGLE_GATE_LO, ANGLE_GATE_HI],
        "four_layer_intra_leg_short_label": short,
        "four_layer_intra_leg_impressions": imps,
        "four_layer_annotation_only": True,
        "four_layer_side": "long",
        "four_layer_pattern_kind": "ihs",
    }
    if intra is not None:
        for k in FL.INTRA_KEYS:
            if k in intra:
                out[k] = intra[k]
    return out


def attach_four_layer_ihs(row: dict, df=None, last_closed=None) -> dict:
    if not isinstance(row, dict):
        return row
    protected = {k: copy.deepcopy(row.get(k)) for k in (
        "may_enter", "blocks", "notify_blocks", "status", "stop", "target_1h",
        "official_entry", "rr", "official_rr", "notify_structure_gate",
    ) if k in row}
    try:
        res = compute_four_layer_ihs(row, df, last_closed=last_closed)
        for k, v in res.items():
            if k.startswith("_"):
                continue
            row[k] = v
    except Exception as e:
        row["four_layer_error"] = f"{type(e).__name__}: {e}"
    for k, v in protected.items():
        row[k] = v
    return row


# Monkey-patch hook used by demos / future cutover: replace NotImplemented stub.
def install_into_four_layer_module():
    FL.compute_four_layer_ihs = compute_four_layer_ihs
