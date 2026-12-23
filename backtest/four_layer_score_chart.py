"""四层打分上图（形态 / 量能 / RSI / MACD，各 0–10，合计 0–40）+ 段内红绿标注。

规格：
- /workspace/trading/coordination/20261208_four_layer_score_on_chart_spec.md（含三栋 t470u、t471u）
- /workspace/trading/coordination/20261208_intra_leg_green_red_volume_score_spec.md（t469u）
- 基线 /workspace/trading/coordination/20261202_hs_four_dimension_score_draft_r2.md

只标注。本模块：
- 形态 / RSI / MACD 三层直接复用同目录拷贝的 notify_score_and_alt_stop（NSAS）分项；
  唯一差异：颈线夹角分项按现网门 θ∈[-6.0°, +6.0°] 计「门内」（旧 r2 的 +9° 上沿不再用）。
- 量能层 = 段间既有小分（NSAS 五项，每项 0–2）+ 段内红绿小分（六段每模范 +1），
  按「已得 / 已可评满分」折 0–10（0.5 进位，正中远离 0）。
- 只写 ``four_layer_*`` / ``intra_leg_*`` 字段；不写 may_enter / blocks / status /
  官方止损止盈 / 质量标签；高/中/低切档未锁，只写分数不改质量标签。
- 先做空短边；倒头肩四层镜像只留接口说明，不在本候选实现。
测试通过不是盈利验证；分数未验证。
"""
from __future__ import annotations

import copy

import notify_score_and_alt_stop as NSAS
import intra_leg_green_red as IL

PREFIX = "four_layer_"
ANGLE_GATE_LO, ANGLE_GATE_HI = -6.0, 9.0
ANGLE_EDGE_BAND = 1.0
UNVERIFIED = "未验证"

FOUR_LAYER_KEYS = (
    "four_layer_pattern",
    "four_layer_volume",
    "four_layer_rsi",
    "four_layer_macd",
    "four_layer_total",
    "four_layer_total_denom",
    "four_layer_summary_line",
    "four_layer_notify_line",
    "four_layer_volume_inter_earned",
    "four_layer_volume_inter_available",
    "four_layer_volume_intra_earned",
    "four_layer_volume_intra_available",
    "four_layer_volume_items",
    "four_layer_pattern_items",
    "four_layer_neck_angle_gate",
    "four_layer_intra_leg_short_label",
    "four_layer_intra_leg_impressions",
    "four_layer_annotation_only",
)
INTRA_KEYS = (
    "intra_leg_pattern",
    "intra_leg_legs",
    "intra_leg_bonus_up",
    "intra_leg_bonus_down",
    "intra_leg_bonus_total",
    "intra_leg_impressions",
    "intra_leg_text",
)

# Keys this module must never write or change (superset of NSAS.FORBIDDEN_WRITE).
PROTECTED_KEYS = frozenset(set(NSAS.FORBIDDEN_WRITE) | {
    "may_enter", "blocks", "notify_blocks", "observe_blocks_notify",
    "notify_structure_gate", "status",
    "four_dim_score_text", "four_dim_pattern", "four_dim_volume", "four_dim_rsi",
    "four_dim_macd", "four_dim_total", "four_dim_placeholder_tier",
    "pattern_quality_tier", "pattern_quality_eligibility", "stop", "target_1h",
    "official_entry", "rr", "official_rr",
})


# ---------------------------------------------------------------- neck angle (gate [-6, +6])
def score_neck_angle_gate6(theta):
    """颈线夹角分项 0–1，门内按现网 θ∈[-6.0°, +6.0°]（含边界）。

    与 NSAS.score_neck_angle 同构，只把上沿 +9° 换成 +6°：
    - 最优 1：0.0° ≤ θ ≤ 4.0° 或 |θ| ≤ 2.0°
    - 距门边不足 1.0°：[-6.0, -5.0) 或 (5.0, 6.0] → 0
    - 其余门内 → 0.5
    - 门外 → None（未评，不计分母；已过门通知不应出现）
    """
    if theta is None:
        return None
    t = float(theta)
    if (0.0 <= t <= 4.0) or (abs(t) <= 2.0):
        return 1
    if ANGLE_GATE_LO <= t <= ANGLE_GATE_HI:
        if (ANGLE_GATE_LO <= t < ANGLE_GATE_LO + ANGLE_EDGE_BAND) or (
            ANGLE_GATE_HI - ANGLE_EDGE_BAND < t <= ANGLE_GATE_HI
        ):
            return 0
        return 0.5
    return None


# ---------------------------------------------------------------- layers
def pattern_layer(row: dict, df=None, htf_align=None) -> dict:
    """形态层：复用 NSAS 分项，仅替换颈线夹角分项为 [-6,+6] 口径。"""
    base = NSAS.score_pattern_dimension(row, df, htf_align=htf_align)
    items = dict(base.get("items") or {})
    theta = NSAS.standard_angle_deg(row, df)
    items["neck_angle"] = score_neck_angle_gate6(theta)
    if base.get("whole_unfinished") and base.get("earned") is None and "形态" in (base.get("unfinished") or []):
        # Whole-dimension unfinished because key prices missing: keep as is.
        if all(items.get(k) is None for k in ("rs_below_ls", "head_above_shoulders")):
            return {**base, "items": items, "theta": theta}
    max_pts = {"rs_below_ls": 3, "head_above_shoulders": 2, "neck_angle": 1,
               "time_span": 2, "htf_align": 2}
    labels = {"rs_below_ls": "右肩低于左肩", "head_above_shoulders": "头高出两肩",
              "neck_angle": "颈线夹角", "time_span": "时间跨度", "htf_align": "高周期空头排列"}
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


def intra_leg_for_row(row: dict, df=None, last_closed=None) -> dict | None:
    """做空段内红绿：端点沿用现网量能分段（row['volume_score_adv']）。"""
    if df is None:
        return None
    adv = row.get("volume_score_adv")
    if not isinstance(adv, dict) or not adv:
        try:
            import volume_score_annotate as VSA
            sets = VSA.volumes_for_row(df, row, last_closed=last_closed)
            adv = VSA.preferred_adv(sets)
        except Exception:
            adv = None
    if not isinstance(adv, dict) or not adv:
        return None
    segs = IL.short_segments_from_adv(adv)
    return IL.evaluate_intra_leg(df, segs, pattern=IL.PATTERN_SHORT, last_closed=last_closed)


def volume_layer(row: dict, intra: dict | None) -> dict:
    """量能层 = 段间（NSAS 五项）+ 段内红绿（六段），折 0–10。"""
    inter = NSAS.score_volume_dimension(row)
    inter_e = inter.get("earned") if not inter.get("whole_unfinished") else None
    inter_a = inter.get("available") if not inter.get("whole_unfinished") else None
    items = {f"inter:{k}": v for k, v in (inter.get("items") or {}).items()}
    unfinished = [f"段间:{u}" for u in (inter.get("unfinished") or [])]
    intra_e = intra_a = 0
    if intra is None:
        for leg in IL.ALL_LEGS:
            items[f"intra:{leg}"] = None
            unfinished.append(f"段内:{leg}")
    else:
        for leg in IL.ALL_LEGS:
            lg = intra["intra_leg_legs"][leg]
            if lg.get("model") is None:  # 未核到 / 一侧无根 → 不计入分母
                items[f"intra:{leg}"] = None
                unfinished.append(f"段内:{leg}")
                continue
            pts = 1 if lg.get("model") else 0
            items[f"intra:{leg}"] = pts
            intra_e += pts
            intra_a += 1
    earned = (inter_e or 0) + intra_e
    available = (inter_a or 0) + intra_a
    if available <= 0:
        return {"score": None, "earned": None, "available": None, "items": items,
                "unfinished": unfinished or ["量能"], "whole_unfinished": True,
                "inter_earned": inter_e, "inter_available": inter_a,
                "intra_earned": intra_e, "intra_available": intra_a}
    return {"score": NSAS.scale_dimension(earned, available), "earned": earned,
            "available": available, "items": items, "unfinished": unfinished,
            "whole_unfinished": False,
            "inter_earned": inter_e, "inter_available": inter_a,
            "intra_earned": intra_e, "intra_available": intra_a}


def _fmt(x) -> str:
    """One decimal helper retained for internal 0–10 layer math only."""
    if x is None:
        return "—"
    return f"{float(x):.1f}"


def _fmt_total(x) -> str:
    if x is None:
        return "—"
    v = float(x)
    return str(int(v)) if v == int(v) else f"{v:.1f}"


def summary_line(pattern, volume, rsi, macd, row=None) -> str:
    """Display line is score100 only: 形态 X/100 · 量能 Y/100 · RSI Z/50 · MACD W/50.

    The 0–10 /40 arguments are ignored for user-facing text. If score100 is not
    on the row yet, return empty rather than a legacy /40 line.
    """
    try:
        import symmetry_select_and_score100 as S100
        if isinstance(row, dict):
            line = S100.public_score_line(row, prefix=False)
            if line:
                return line
        return ""
    except Exception:  # noqa: BLE001
        return ""


def compute_four_layer(row: dict, df=None, df_htf=None, htf_ts=None, htf_bar_delta=None,
                       last_closed=None) -> dict:
    htf_align = NSAS.compute_htf_align(row, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta)
    pat = pattern_layer(row, df, htf_align=htf_align)
    intra = intra_leg_for_row(row, df, last_closed=last_closed)
    vol = volume_layer(row, intra)
    rsi = NSAS.score_indicator_dimension(row, df, kind="rsi")
    macd = NSAS.score_indicator_dimension(row, df, kind="hist")

    def sc(d):
        return None if d.get("whole_unfinished") else d.get("score")

    p, v, r_, m = sc(pat), sc(vol), sc(rsi), sc(macd)
    finished = [x for x in (p, v, r_, m) if x is not None]
    total = sum(finished) if finished else None
    denom = 10 * len(finished) if finished else None
    line = summary_line(p, v, r_, m, row=row)
    imps = list((intra or {}).get("intra_leg_impressions") or [])
    short = IL.intra_leg_short_label(intra) if intra is not None else "段内 未核到"
    notify = line
    if line and imps:
        notify = line + "｜" + "；".join(imps)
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
        "_four_layer_pattern": pat,
        "_four_layer_volume": vol,
        "_intra_leg": intra,
    }
    if intra is not None:
        for k in INTRA_KEYS:
            if k in intra:
                out[k] = intra[k]
    return out


def attach_four_layer(row: dict, df=None, df_htf=None, htf_ts=None, htf_bar_delta=None,
                      last_closed=None) -> dict:
    """给已过门破颈通知行加四层摘要与段内红绿标注。就地写新字段，受保护字段原样。

    范围与 NSAS.in_scope 相同（已合格且已过门的破颈通知）。范围外：清空本模块字段。
    任何异常只跳过标注，不影响行。
    """
    if not isinstance(row, dict):
        return row
    before = {k: copy.deepcopy(row.get(k)) for k in PROTECTED_KEYS if k in row}
    present = {k for k in PROTECTED_KEYS if k in row}
    try:
        if not NSAS.in_scope(row):
            for k in FOUR_LAYER_KEYS + INTRA_KEYS:
                if k in row:
                    row[k] = None
        else:
            res = compute_four_layer(row, df, df_htf=df_htf, htf_ts=htf_ts,
                                     htf_bar_delta=htf_bar_delta, last_closed=last_closed)
            for k, v in res.items():
                if k.startswith("_"):
                    continue
                row[k] = v
    except Exception as e:  # annotation only; never break the scan
        row["four_layer_error"] = f"{type(e).__name__}: {e}"
    # Guard: restore any protected key if something changed it.
    for k in PROTECTED_KEYS:
        if k in present:
            if row.get(k) != before[k]:
                row[k] = before[k]
        elif k in row and k not in FOUR_LAYER_KEYS and k not in INTRA_KEYS:
            # We must not have created a protected key.
            if k in ("may_enter", "blocks", "notify_blocks"):
                del row[k]
    return row


def notify_four_layer_line(row: dict) -> str:
    """通知正文用的一行（与图上摘要条同一字符串，外加段内印象半句）。"""
    return row.get("four_layer_notify_line") or ""


# ---------------------------------------------------------------- IHS mirror (interface only)
def compute_four_layer_ihs(*args, **kwargs):
    """倒头肩做多四层镜像：本候选不实现（等 T-33 复验过后再并）。"""
    raise NotImplementedError("倒头肩四层镜像待 T-33 复验后并线；本候选只做空短边")


# ---------------------------------------------------------------- notify body line
NOTIFY_LINE_PREFIX = "四层 "
_FOUR_DIM_PREFIX = NSAS.SCORE_PREFIX


def notify_line_text(row: dict) -> str:
    try:
        import symmetry_select_and_score100 as S100
        line = S100.public_score_line(row, prefix=True)
        if line:
            return line
    except Exception:  # noqa: BLE001
        pass
    return ""


def insert_notify_line(text: str, line: str) -> str:
    """Insert the four-layer line right after the existing 四维打分 line (idempotent).

    Existing text is otherwise untouched; if no 四维 line exists, append at the end.
    """
    text = text or ""
    line = (line or "").strip()
    lines = [l for l in text.split("\n")]
    # drop any previous four-layer line (idempotent re-attach)
    lines = [l for l in lines if not l.strip().startswith(NOTIFY_LINE_PREFIX + "形态")]
    if not line:
        return "\n".join(lines).strip()
    for i, l in enumerate(lines):
        if l.strip().startswith(_FOUR_DIM_PREFIX):
            lines.insert(i + 1, line)
            return "\n".join(lines).strip()
    base = "\n".join(lines).rstrip()
    return (base + "\n" + line).strip() if base else line


def attach_notify_line(row: dict) -> dict:
    """Strip legacy /40 lines. Insert score100 only; never write a /40 total."""
    if not isinstance(row, dict):
        return row
    try:
        import symmetry_select_and_score100 as S100
        S100.sanitize_score_fields(row)
    except Exception:  # noqa: BLE001
        pass
    line = notify_line_text(row)
    for key in ("note", "notify_body"):
        if row.get(key) is None:
            continue
        text = row.get(key) or ""
        try:
            import symmetry_select_and_score100 as S100
            text = S100.strip_legacy_score_text(text)
        except Exception:  # noqa: BLE001
            pass
        if line and line not in text and "100分评分" not in text and "形态 " not in text:
            text = insert_notify_line(text, line)
        row[key] = text
    return row
