"""五浪认肩情形甲/乙 + 头跨度审计（2026-12-04 切产；2026-12-05 t443u 纠正情形乙；2026-12-05 取消头跨度通知硬门）。

依据（以此刻文件为准）：
  /workspace/trading/coordination/20261204_neck_angle_first_wave_ls_span_gate_spec.md
  三栋 2026-12-04 约 20:03 确认夹角上沿与头跨度硬门；约 20:12 提出第三浪左肩；
  约 20:14（t432u）更正：五浪认肩分两种情形，不可一概而论。
  约 20:50 统筹锁定：回调低点取窗口内最深的已确认合格 swing low；五浪之后再创新高超过三浪须重新判定；
  情形甲须真正按第三浪肩点重画颈线并进入破颈通知审核。

本模块只回答「这一行能不能进入既有破颈通知审核」的结构部分，外加情形甲的通知结构重选。
不改官方止损/止盈公式、RR_MIN、建议风险、深度门 k、LAM、币种池、例程。
经验调整，未验证；测试通过不是盈利验证。

t516（2026-12-12）：高周期支持做空 + 上升五浪硬门。
  规格 /workspace/trading/coordination/20261212_t516_htf_support_and_rising_five_wave_gate_spec.md
  - 五浪起点用上升腿真正起涨低点（leg_origin），不用左肩前局部小低点代替。
  - 高周期不支持或缺失 → 不通知（缺失不当成支持）。
  - 倒头肩做多路径不改本模块判定（其走 ihs_notify_gate）。
  - 五浪判定窗口截到破位棒（含）；破位后 K 线不得改判。盘中触线用触线当时已收盘 K 线。
  - 做空通知入口：审计缺失/未评估/异常一律不放行（structure_gate_passes）。

2026-12-21 21:41 三栋拍板：五浪未完成 / 五浪计数从拦截硬门槛降为纯标注放行。
  - 仍计算并记录五浪情形（已完成 / 未完成 / 情形甲 / 情形乙 / 未判定）与左肩浪位。
  - 通知文案继续标注五浪信息。
  - 不得再因「五浪未完成」、五浪未判定或五浪摆动计数差异拒绝进入通知审核、拒推或拦单。
  - 15m / 1H / 4H 全周期一致；夹角、高周期趋势、缺破位棒等既有硬门不变。

浪点（规格第 4 条，沿用现有独立回调口径，不自定新阈值）：
  p0       = 现有 v6 左肩起涨低点（row["v6_ls_start"]，C6.ls_start）
  回调低点 := 该段回调窗口（前一浪高点之后、价格再超过该高点之前）内最深的已确认合格 swing low（不是第一个）
  像样独立回调 := 存在这样的回调低点，且跌幅 ≥ k·u（现有 v6 深度门），
                 k = C6.K = 1.5，u = hs_shoulder_v3_core.unit_series（ATR 滚动中位数）
  显著高点 := 现有 swing high（hs_shoulder_v3_core.swing_highs）
  第一浪高点 = p0 之后第一个有像样独立回调、且回调低点未跌破 p0 的显著高点
  第三浪高点 = 该回调低点之后的下一波更强延伸（高于第一浪高点）显著高点，且其后有像样独立回调
  第五浪高点 = 第三浪之后又一次像样独立回调（第三浪的回调低点）之后出现的第一个已收盘确认的显著高点
  情形乙（三栋 t443u 2026-12-05）：已确认的第五浪高点且未超过第三浪高点时，该高点就是右肩；
              不得再因「浪高之后还没有已确认、够深度的回调低点」记「五浪未完成」挡破颈通知。
  第五浪已完成（用于情形甲与重新判定）:= 第五浪高点之后的回调窗口内有最深的已确认合格 swing low（跌幅 ≥ k·u）
  重新判定 := 一度完成的五浪之后，又出现已确认显著高点创新高并超过第三浪高点 → 后高点为新的五浪；
              新五浪（已超过三浪）未完成时记「五浪未完成」，不锁回旧的情形乙
  依据补充：/workspace/trading/coordination/20261205_case_yi_notify_gate_correction.md
形成中 K 线：扫描取数已丢弃未收盘棒（scan_15m.fetch_klines: close_time < now）；本模块只用传入 df 的棒，
  并把落在 df 末尾、右侧确认棒不足 SW_RIGHT 根的 swing 不当作已确认端点。
"""
from __future__ import annotations

import math

import numpy as np

AUDIT_KEY = "notify_structure_gate"

# 头跨度硬门倍数（规格第 3 条，含等于）。经验值，未验证。
HEAD_SPAN_MAX_MULTIPLE = 2.0

CASE_JIA = "情形甲"
CASE_YI = "情形乙"
CASE_INCOMPLETE = "五浪未完成"
CASE_UNKNOWN = "未判定"


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def resolve_level(lv, *keys):
    """Read a finite price from lv using canonical names then aliases. Never KeyError."""
    if not isinstance(lv, dict):
        return None
    for key in keys:
        if key in lv:
            v = _finite(lv.get(key))
            if v is not None:
                return v
    return None


def normalize_trade_levels(lv) -> dict | None:
    """Copy lv and fill target_1h/stop/current from aliases. None if lv is not a dict."""
    if not isinstance(lv, dict):
        return None
    out = dict(lv)
    t1 = resolve_level(out, "target_1h", "tp1", "t1", "target", "official_target")
    t2 = resolve_level(out, "target_15h", "tp2", "t2", "target15")
    stop = resolve_level(out, "stop")
    cur = resolve_level(out, "current", "close")
    if t1 is not None:
        out["target_1h"] = t1
        out.setdefault("tp1", t1)
    if t2 is not None:
        out["target_15h"] = t2
    if stop is not None:
        out["stop"] = stop
    if cur is not None:
        out["current"] = cur
    return out


def _idx(x):
    v = _finite(x)
    return None if v is None else int(v)


def resolve_rising_start(high, low, L, H, local_p0=None) -> dict:
    """五浪起点 = 形成该头肩的上升腿真正起涨低点。

    现有 v6_ls_start / ls_start 若停在左肩前局部小低点，回到 leg_origin（头前上升腿起点）。
    不新发明深度门槛：leg_origin / ls_start 均沿用现有 v3/v6 定义。
    """
    import hs_shoulder_v3_core as V
    out = dict(p0=None, A=None, local_p0=None, source=None)
    if H is None:
        return out
    A = int(V.leg_origin(high, low, int(H)))
    out["A"] = A
    local = None if local_p0 is None else int(local_p0)
    out["local_p0"] = local
    if local is None:
        out.update(p0=A, source="leg_origin_only")
        return out
    if local <= A:
        out.update(p0=local, source="local_at_or_before_leg_origin")
        return out
    # local 在 A 之后：若 A 更低，视为局部小低点，回到整段起涨
    if float(low[A]) < float(low[local]) - 1e-15:
        out.update(p0=A, source="leg_origin_replaces_local_micro_low")
        return out
    out.update(p0=local, source="local_ls_start")
    return out



# --------------------------------------------------------------------------- spans
def head_span_gate(spans, multiple=HEAD_SPAN_MAX_MULTIPLE) -> dict:
    """跨度审计：span_H ≤ multiple × max(span_L, span_R)（含等于）。

    spans: 现有 v6 跨度 dict {"ls","head","rs"}（p0→左谷、左谷→右谷、右谷→p3）。
    缺字段：不发明否决（passes=True, evaluated=False）。
    2026-12-05 统筹交办：本函数仍供展示/审计；通知入口不得再因 passes=False 否决。
    """
    out = dict(evaluated=False, passes=True, span_L=None, span_H=None, span_R=None,
               limit=None, multiple=float(multiple))
    if not isinstance(spans, dict):
        return out
    sl, sh, sr = _finite(spans.get("ls")), _finite(spans.get("head")), _finite(spans.get("rs"))
    if sl is None or sh is None or sr is None:
        return out
    limit = float(multiple) * max(sl, sr)
    out.update(evaluated=True, span_L=sl, span_H=sh, span_R=sr, limit=limit, passes=bool(sh <= limit + 1e-9))
    return out


# --------------------------------------------------------------------------- waves
def _swing_lows(low):
    import hs_shoulder_v3_core as V
    n = len(low)
    out = np.zeros(n, bool)
    for p in range(V.SW_LEFT, n - V.SW_RIGHT):
        if low[p] <= low[p - V.SW_LEFT:p].min() and low[p] < low[p + 1:p + 1 + V.SW_RIGHT].min():
            out[p] = True
    return out


def five_wave_points(high, low, unit, p0, end=None, k=None) -> dict:
    import hs_shoulder_v3_core as V
    import hs_v6_core as C6
    if k is None:
        k = C6.K
    n = len(high)
    end = n - 1 if end is None else int(min(end, n - 1))
    sw = V.swing_highs(high)
    sl = _swing_lows(low)
    p0 = int(p0)

    def thr(i):
        u = unit[i] if 0 <= i < len(unit) else np.nan
        return k * u if np.isfinite(u) and u > 0 else np.inf

    def confirmed_high(p):
        # swing high needs SW_RIGHT later closed bars (swing_highs already enforces p + SW_RIGHT < n)
        return bool(sw[p]) and p + V.SW_RIGHT <= end

    def window_end(p):
        """回调窗口右端：p 之后、价格（high）再超过 high[p] 之前的最后一根已收盘棒。"""
        stop = end
        for j in range(p + 1, end + 1):
            if high[j] > high[p]:
                stop = j - 1
                break
        return stop

    def deepest_pullback(p):
        """2026-12-04 约 20:50 统筹锁定：回调低点 = 该段回调窗口内最深的已确认合格 swing low
        （不是第一个合格 swing low）。窗口 = p 之后、价格再超过 high[p] 之前。
        合格 = 已收盘确认的 swing low 且 high[p] − low[该低点] ≥ k·u[p]（现有 v6 深度门）。
        """
        stop = window_end(p)
        best = None
        for q in range(p + 1, stop + 1):
            if not sl[q] or q + V.SW_RIGHT > end:
                continue
            d = float(high[p] - low[q])
            if d < thr(p):
                continue
            if best is None or low[q] < low[best]:
                best = q
        if best is None:
            return None, None
        return int(best), float(high[p] - low[best])

    def proper(p):
        t, d = deepest_pullback(p)
        return (t is not None), t, d

    out = dict(p0=p0, w1=None, w1_pullback_low=None, w3=None, w3_pullback_low=None,
               w5=None, w5_completed=False, w5_completion_low=None, case=CASE_UNKNOWN,
               w5_history=[], rejudged=False,
               pullback_rule="deepest confirmed qualified swing low in window (k=1.5u)")
    w1 = None
    for p in range(p0 + 1, end + 1):
        if not confirmed_high(p):
            continue
        ok, t, _ = proper(p)
        if ok and low[t] >= low[p0]:
            w1 = (p, t)
            break
    if w1 is None:
        return out
    out["w1"], out["w1_pullback_low"] = int(w1[0]), int(w1[1])
    w3 = None
    for p in range(w1[1] + 1, end + 1):
        if not confirmed_high(p) or high[p] <= high[w1[0]]:
            continue
        ok, t, _ = proper(p)
        if ok:
            w3 = (p, t)
            break
    if w3 is None:
        return out
    out["w3"], out["w3_pullback_low"] = int(w3[0]), int(w3[1])

    # 第五浪序列：第三浪回调低点之后的反弹高点。若一度完成的五浪之后又创新高并超过第三浪，
    # 后高点视为新的五浪（重新判定）。每个候选五浪的「完成」= 其后窗口内最深的已确认合格 swing low。
    cands = [p for p in range(w3[1] + 1, end + 1) if confirmed_high(p)]
    if not cands:
        out["case"] = CASE_INCOMPLETE
        return out
    cur = cands[0]
    history = []
    while True:
        comp, _ = deepest_pullback(cur)
        history.append(dict(w5=int(cur), completed=comp is not None,
                            completion_low=None if comp is None else int(comp),
                            above_w3=bool(high[cur] > high[w3[0]])))
        if comp is None:
            break
        nxt = None
        for p in cands:
            if p <= comp:
                continue
            # 之后创新高并超过第三浪高点
            if high[p] > high[w3[0]] and high[p] > high[cur]:
                nxt = p
                break
        if nxt is None:
            break
        cur = nxt
        out["rejudged"] = True
    out["w5_history"] = history
    last = history[-1]
    out["w5"] = int(cur)
    out["w5_completed"] = bool(last["completed"])
    out["w5_completion_low"] = last["completion_low"]
    above_w3 = bool(high[cur] > high[w3[0]])
    if above_w3:
        # 情形甲：五浪已超过三浪。完成回调仍用于情形甲定性与「重新判定」链；
        # 未完成时记「五浪未完成」，不锁回旧的情形乙（规格保留）。
        out["case"] = CASE_JIA if last["completed"] else CASE_INCOMPLETE
    else:
        # 情形乙（三栋 t443u）：已确认第五浪高点且未超过第三浪 → 该高点即右肩，
        # 不得再等浪高之后的确认回调低点才允许进入破颈通知。
        out["case"] = CASE_YI
    return out


# --------------------------------------------------------------------------- structure helpers
def _geo(high, low, L, H, R):
    """Existing 15m v6 geometry (scan_v6.geo_head), unchanged. HTF price_geometry differs only by
    requiring atr[R] > 0; recorded separately, not used to veto."""
    import scan_v6 as S6
    return S6.geo_head(high, low, int(L), int(H), int(R))


def _row_indices(row) -> dict:
    """Recover L/H/R/lt/rt/p0/break from the row or its same_hr / pattern-quality fields
    (signals.json drops top-level L/H/R/lt/rt)."""
    out = {}
    for k in ("L", "H", "R", "lt", "rt"):
        out[k] = _idx(row.get(k))
    pq = row.get("pattern_quality_observations") or {}
    structs = row.get("same_hr_ls_structures") or []
    prim = None
    for s in structs:
        if isinstance(s, dict) and s.get("ls_role") == "primary_pick_ls":
            prim = s
            break
    if prim is None and structs and isinstance(structs[0], dict):
        prim = structs[0]
    for k in ("L", "H", "R", "lt", "rt"):
        if out[k] is None and isinstance(pq, dict):
            out[k] = _idx(pq.get(k))
        if out[k] is None and prim is not None:
            out[k] = _idx(prim.get(k))
    out["p0"] = _idx(row.get(WAVE_P0_KEY))  # 情形甲改写后保留原上涨段 p0
    if out["p0"] is None:
        out["p0"] = _idx(row.get("v6_ls_start"))
    if out["p0"] is None and isinstance(pq, dict):
        out["p0"] = _idx(pq.get("p0"))
    out["t"] = _idx(row.get("break_i"))
    if out["t"] is None:
        out["t"] = _idx(row.get("_ev_t"))
    return out


def _spans_for(high, low, L, H, R, t):
    import scan_v6 as S6
    if None in (L, H, R, t):
        return None
    p = S6.prop_score(high, low, int(L), int(H), int(R), int(t))
    return p.get("v6_spans")


def _jia_right_shoulder(high, low, unit, H, t, k):
    """五浪（头部）之后的反弹高点 = 现有 v6 右肩走法（RightWalker：右谷后反弹段最高，因果）。
    只用破位棒之前的棒；破位棒本身不作右肩。"""
    import hs_v6_core as C6
    u = unit[int(H)]
    if not (np.isfinite(u) and u > 0):
        return None
    W = C6.RightWalker(high, low, int(H), u, k)
    last = int(t) - 1
    for j in range(int(H) + 1, last + 1):
        W.update(j)
    R = W.rs()
    if R is None or R >= t or R <= H:
        return None
    return int(R)


def evaluate_row(row, df) -> dict:
    """Compute the structure audit for one scan row using its (closed-bar) frame."""
    import hs_shoulder_v3_core as V
    import hs_v6_core as C6
    import neck_slope_priority as NSP

    audit = dict(
        spec="/workspace/trading/coordination/20261204_neck_angle_first_wave_ls_span_gate_spec.md",
        evaluated=False,
        angle_rounded=None, angle_passes=True,
        row_span_gate=None,
        wave_case=CASE_UNKNOWN,
        waves=None,
        row_ls_wave=None,
        jia_structure=None,
        notify_structure="row",
        rewrite_to_jia=False,
        blocks=[],
        passes=True,
        note=None,
    )
    if not isinstance(row, dict) or df is None or not len(df):
        return audit
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atrv = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else None
    unit = V.unit_series(atrv) if atrv is not None else np.full(len(high), np.nan)
    ix = _row_indices(row)
    audit["indices"] = ix

    theta = NSP.rounded_standard_angle_from_row(row)
    audit["angle_rounded"] = theta
    if theta is not None:
        lo, hi = NSP.standard_angle_band()
        audit["angle_passes"] = bool(lo <= theta <= hi)

    # T-66: 统一用颈线延伸交点计算左肩起点与横向跨度，并校验左谷回调不得跌破左肩起点（做空镜像）
    ls_neck = None
    ls_neck_meta = {}
    if ix.get("L") is not None and ix.get("lt") is not None and ix.get("rt") is not None:
        try:
            import symmetry_select_and_score100 as _S100
            _lt_i, _rt_i = int(ix["lt"]), int(ix["rt"])
            _y1 = float(row.get("y1")) if row.get("y1") is not None else float(low[_lt_i])
            _y2 = float(row.get("y2")) if row.get("y2") is not None else float(low[_rt_i])
            ls_neck, ls_neck_meta = _S100.neck_left_intersection(
                high, low, int(ix["L"]), _lt_i, _y1, _rt_i, _y2, side="short",
            )
            audit["ls_start_neck"] = ls_neck
            audit["ls_neck_meta"] = ls_neck_meta
        except Exception:
            ls_neck = None
            ls_neck_meta = {}
    _spans_in = row.get("v6_spans")
    if ls_neck is not None and ix.get("lt") is not None and ix.get("rt") is not None and ix.get("t") is not None:
        _spans_in = {
            "ls": float(int(ix["lt"]) - int(ls_neck)),
            "head": float(int(ix["rt"]) - int(ix["lt"])),
            "rs": float(int(ix["t"]) - int(ix["rt"])),
        }
    rsg = head_span_gate(_spans_in)
    audit["row_span_gate"] = rsg

    # t516：五浪起点优先整段上升起涨低点（leg_origin），保留 local 供审计
    local_p0 = ix.get("p0")
    if local_p0 is None and ix.get("L") is not None and ix.get("H") is not None:
        A = V.leg_origin(high, low, int(ix["H"]))
        local_p0 = int(C6.ls_start(high, low, int(ix["L"]), A, 0.0))
    p0_meta = None
    p0 = None
    if ix.get("H") is not None:
        p0_meta = resolve_rising_start(high, low, ix.get("L"), ix.get("H"), local_p0)
        p0 = p0_meta.get("p0")
        ix["p0"] = p0
        ix["local_p0"] = local_p0
        ix["rising_start_source"] = p0_meta.get("source")
        audit["rising_start"] = p0_meta
    # t516 复核/review2：五浪只允许用到破位棒为止的已收盘 K 线；破位后走势不得改判浪型。
    # 盘中触线：调用方传入的 df 已是触线当时已收盘帧，且应写入 break_i。
    # 缺破位棒时不得退回 frame_last_bar；五浪记未判定，并由缺破位棒硬门不放行。
    t_break = ix.get("t")
    wave_end = None
    if t_break is not None and 0 <= int(t_break) <= len(high) - 1:
        wave_end = int(t_break)
        audit["wave_eval_asof"] = "break_bar_inclusive"
    else:
        audit["wave_eval_asof"] = "missing_break_bar"
    audit["wave_eval_end"] = wave_end

    if wave_end is None:
        audit["note"] = "缺破位棒：五浪不按帧末判定（t516）；缺破位棒仍不通知"
        waves = None
        audit["wave_case"] = CASE_UNKNOWN
        audit["missing_break_bar"] = True
    elif p0 is None:
        audit["note"] = "缺 p0：五浪情形记未判定（仅标注，不扣发）"
        waves = None
        audit["wave_case"] = CASE_UNKNOWN
    else:
        waves = five_wave_points(high, low, unit, p0, end=wave_end)
        audit["waves"] = waves
        audit["wave_case"] = waves.get("case", CASE_UNKNOWN)

        # 显式：若已有 w1 但回调低点跌破起点（数值保护），记无效上升五浪
        w1 = waves.get("w1")
        w1pb = waves.get("w1_pullback_low")
        if w1 is not None and w1pb is not None and float(low[int(w1pb)]) < float(low[int(p0)]) - 1e-15:
            waves["case"] = CASE_UNKNOWN
            waves["invalid_reason"] = "1浪回调跌破起点"
            audit["wave_case"] = CASE_UNKNOWN
            audit["w1_pullback_broke_start"] = True
    audit["evaluated"] = True

    L = ix.get("L")
    if waves is not None and L is not None:
        if waves.get("w1") is not None and int(L) == int(waves["w1"]):
            audit["row_ls_wave"] = "第一浪"
        elif waves.get("w3") is not None and int(L) == int(waves["w3"]):
            audit["row_ls_wave"] = "第三浪"
        else:
            audit["row_ls_wave"] = "其他"

    # 本行自身结构的硬门（夹角）。头跨度仅审计/展示，2026-12-05 起不再写入否决 blocks。
    row_blocks = []
    if not audit["angle_passes"]:
        lo, hi = NSP.standard_angle_band()
        row_blocks.append(f"夹角超出 [{lo}°, {hi}°]")
    if ls_neck_meta.get("neck_left_no_intersect"):
        audit["neck_left_no_intersect"] = True
        row_blocks.append("neck_left_no_intersect: 颈线向左延伸超窗未与价格相交")
    if ls_neck_meta.get("ls_callback_broke_start"):
        audit["ls_callback_broke_start"] = True
        audit["wave_case"] = CASE_UNKNOWN
        row_blocks.append("ls_callback_broke_start: 左肩回调（左谷）跌破左肩起点，左肩无效")
    audit["row_blocks"] = row_blocks
    audit["row_span_note"] = (
        "头跨度超过左右较大者的 2 倍（仅展示，不否决）"
        if (rsg.get("evaluated") and not rsg.get("passes")) else None
    )
    blocks = list(row_blocks)
    wave_blocks = []
    wave_notes = []
    if audit.get("missing_break_bar"):
        wave_blocks.append("缺破位棒：不通知")

    case = audit["wave_case"]
    L_row, H_row = ix.get("L"), ix.get("H")
    jia_match = False
    if case == CASE_JIA and waves is not None and L_row is not None and H_row is not None \
            and waves.get("w3") is not None and waves.get("w5") is not None:
        jia_match = int(L_row) == int(waves["w3"]) and int(H_row) == int(waves["w5"])
    if case == CASE_JIA and not jia_match:
        # 情形甲：若第三浪左肩套自身合格，仍按该套重画颈线；不合格则保留本行头肩，只标注。
        jia = _evaluate_jia(row, df, high, low, atrv, unit, waves, ix)
        audit["jia_structure"] = jia
        if jia.get("passes"):
            audit["notify_structure"] = "jia"
            audit["rewrite_to_jia"] = True
            audit["program_row_blocks"] = list(row_blocks)
            blocks = []
        else:
            audit["notify_structure"] = "row"
            wave_notes.append("情形甲（五浪已超过三浪）：本行不是第三浪左肩套；五浪计数仅标注，不扣发")
    elif audit.get("row_ls_wave") == "其他":
        wave_notes.append("左肩不是第一浪或情形甲第三浪（中间反弹）：仅标注，不扣发")
        if case == CASE_INCOMPLETE:
            wave_notes.append("五浪未完成（仅标注，不扣发）")
        elif case == CASE_UNKNOWN:
            wave_notes.append("五浪未判定（仅标注，不扣发）")
    elif case == CASE_INCOMPLETE:
        wave_notes.append("五浪未完成（仅标注，不扣发）")
    elif case == CASE_UNKNOWN:
        reason = None
        if isinstance(waves, dict):
            reason = waves.get("invalid_reason")
        wave_notes.append((reason or "五浪未判定") + "（仅标注，不扣发）")
    elif case == CASE_YI:
        if audit.get("row_ls_wave") != "第一浪":
            wave_notes.append("情形乙：左肩未标为第一浪（仅标注，不扣发）")
    elif case == CASE_JIA and jia_match:
        # 本行已是第三浪左肩套
        pass

    # t516 高周期支持做空：若行上已有审计，则未评估/不支持 → 不通知。
    # 键缺失时不在此发明 HTF blocks（由 attach require_htf=True 写入缺失审计；通知入口 structure_gate_passes 拦未评估）。
    htf_audit = row.get("htf_short_support")
    if isinstance(htf_audit, dict):
        audit["htf_short_support"] = htf_audit
        if not htf_audit.get("evaluated"):
            wave_blocks.append("高周期缺失或不支持做空：不通知")
        elif not htf_audit.get("supports_short"):
            # 4H daily not_support is a yellow card (pass + halved ≤5U), not a hard block.
            try:
                import htf_short_support as _HSS
                if _HSS.is_4h_daily_not_support_yellow(row, side="short"):
                    _HSS.apply_4h_daily_not_support_yellow(row, side="short")
                    audit["htf_support_ok"] = True
                    audit["htf_daily_yellow"] = True
                else:
                    wave_blocks.append(htf_audit.get("reason") or "高周期不支持做空：不通知")
            except Exception:
                wave_blocks.append(htf_audit.get("reason") or "高周期不支持做空：不通知")
        else:
            audit["htf_support_ok"] = True

    audit["wave_notes"] = wave_notes
    audit["wave_blocks"] = wave_blocks
    audit["blocks"] = blocks + wave_blocks
    audit["passes"] = not audit["blocks"]
    # 图用浪点（起点/1/2/3/4/5）
    if waves is not None:
        audit["wave_plot"] = dict(
            p0=waves.get("p0"),
            w1=waves.get("w1"),
            w2=waves.get("w1_pullback_low"),
            w3=waves.get("w3"),
            w4=waves.get("w3_pullback_low"),
            w5=waves.get("w5"),
            case=audit.get("wave_case"),
            ls_wave=audit.get("row_ls_wave"),
        )
    return audit



def _evaluate_jia(row, df, high, low, atrv, unit, waves, ix) -> dict:
    import hs_v6_core as C6
    import same_hr_ls as SHLS
    import neck_slope_priority as NSP
    out = dict(L=None, H=None, R=None, lt=None, rt=None, geometry_ok=False, angle_rounded=None,
               angle_passes=False, span_gate=None, rr_at_break=None, rr_passes=False,
               close_below_neck=False, passes=False, reasons=[])
    w3, w5 = waves.get("w3"), waves.get("w5")
    t = ix.get("t")
    if w3 is None or w5 is None or t is None:
        out["reasons"].append("第三浪/第五浪/破位棒缺失")
        return out
    L, H, t = int(w3), int(w5), int(t)
    out["break_i"] = t
    R = _jia_right_shoulder(high, low, unit, H, t, C6.K)
    out.update(L=L, H=H, R=R)
    if R is None:
        out["reasons"].append("第五浪之后没有已确认的反弹右肩")
        return out
    g = _geo(high, low, L, H, R)
    if g is None:
        out["reasons"].append("现有几何不合格（含头高 − max(左肩高, 右肩高) ≥ 0.2×形态高度）")
        # still record geometry numbers for audit
        lt = L + int(np.argmin(low[L:H + 1]))
        rt = H + int(np.argmin(low[H:R + 1]))
        out.update(lt=int(lt), rt=int(rt))
    else:
        lt, y1, rt, y2, hgt = g
        out.update(geometry_ok=True, lt=int(lt), rt=int(rt))
    lt, rt = out["lt"], out["rt"]
    y1, y2 = float(low[lt]), float(low[rt])
    theta = NSP.rounded_standard_neck_angle_deg(lt, y1, rt, y2, float(high[H]))
    out["angle_rounded"] = theta
    if theta is not None:
        lo, hi = NSP.standard_angle_band()
        out["angle_passes"] = bool(lo <= theta <= hi)
    else:
        out["angle_passes"] = True  # missing: no invented veto
    if not out["angle_passes"]:
        out["reasons"].append("第三浪左肩套标准夹角超出 [-6.0°, +9.0°]")
    spans = _spans_for(high, low, L, H, R, t)
    sg = head_span_gate(spans)
    out["span_gate"] = sg
    # 2026-12-05：头跨度仅审计；不再写入 reasons / 不再参与 passes
    # close break of the redrawn neckline on the row's break bar + R:R at break level
    import scan_v6 as S6
    if t < 0 or t >= len(df):
        # 破位棒不在传入 df 内：无法核对重画颈线的收盘破位 → 第三浪套不判合格，不抛异常吞掉审计
        out["reasons"].append("破位棒不在已收盘数据内，无法核对重画颈线收盘破位")
        return out
    nk, brk = S6.v6_break_level(lt, y1, rt, y2, t, None)
    close_t = float(df["close"].iloc[t])
    open_t = float(df["open"].iloc[t])
    out["neck_at_break"] = float(nk)
    out["close_below_neck"] = bool(close_t < open_t and close_t < brk)
    if not out["close_below_neck"]:
        out["reasons"].append("破位棒未阴线收盘跌破重画颈线")
    stop_atr = SHLS.STOP_ATR
    if atrv is not None and np.isfinite(atrv[t]) and atrv[t] > 0:
        stop = float(high[R] + stop_atr * atrv[t])
        hgt_head = float(high[H] - S6.neck_at(lt, y1, rt, y2, H))  # pattern height at head (existing def)
        t1 = float(nk - hgt_head)
        rr = (brk - t1) / (stop - brk) if stop > brk > t1 else 0.0
        out["rr_at_break"] = float(rr)
        out["rr_passes"] = bool(rr >= SHLS.RR_MIN)
    if not out["rr_passes"]:
        out["reasons"].append("第三浪左肩套破位价 R:R 未达 RR_MIN=1.0")
    out["passes"] = bool(out["geometry_ok"] and out["angle_passes"]
                         and out["close_below_neck"] and out["rr_passes"])
    return out


def attach(row, df, df_htf=None, htf_ts=None, htf_bar_delta=None, *, require_htf=False) -> dict:
    """Attach audit. Does not change recognition, status, prices, stops or targets.

    t516：传入高周期已收盘数据；require_htf=True 时缺失记不支持并不放行。
    扫描/触线入口传 True；单测默认 False。
    倒头肩做多不要走本 attach 做空门（其用 ihs_notify_gate）。
    """
    if not isinstance(row, dict):
        return row
    try:
        try:
            import htf_short_support as HSS
            if df_htf is not None:
                HSS.attach_htf_support(row, df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta)
            elif require_htf and "htf_short_support" not in row:
                row["htf_short_support"] = dict(
                    evaluated=False, supports_short=False, reason="高周期数据缺失",
                )
                row["htf_supports_short"] = False
                row["htf_support_reason"] = "高周期数据缺失"
        except Exception as htf_exc:  # noqa: BLE001
            if require_htf:
                row["htf_short_support"] = dict(
                    evaluated=False, supports_short=False, reason="高周期数据缺失",
                    error=f"{type(htf_exc).__name__}: {htf_exc}",
                )
                row["htf_supports_short"] = False
        audit = evaluate_row(row, df)
        row[AUDIT_KEY] = audit
        if audit.get("rewrite_to_jia") and isinstance(audit.get("jia_structure"), dict):
            rec = rewrite_row_to_jia(row, df, audit["jia_structure"])
            audit["jia_rewrite"] = rec
            if not rec.get("applied"):
                # 2026-12-21：五浪仅纯标注。情形甲改写失败不得拦单；保留原合格形态放行。
                fail_notes = list(rec.get("live_blocks") or ["第三浪套改写未执行"])
                audit["notify_structure"] = "row"
                audit["rewrite_to_jia"] = False
                audit["jia_rewrite_failed"] = True
                audit["jia_rewrite_notes"] = fail_notes
                notes = list(audit.get("wave_notes") or [])
                notes.extend(f"{n}（仅标注，不扣发）" for n in fail_notes)
                audit["wave_notes"] = notes
                audit["blocks"] = list(audit.get("row_blocks") or []) + list(audit.get("wave_blocks") or [])
                audit["passes"] = not audit["blocks"]
            else:
                audit["rewritten"] = True
    except Exception as exc:  # never break scanning; t516：异常/未评估一律不放行做空通知
        row[AUDIT_KEY] = dict(
            evaluated=False, passes=False,
            blocks=["结构门异常：不通知"],
            error=f"{type(exc).__name__}: {exc}",
        )
    return row


def structure_gate_passes(row) -> bool:
    """做空通知入口：审计缺失、未评估、异常或 passes=False → 不放行。

    倒头肩做多不要走本函数（其用 ihs_notify_gate）。
    """
    if not isinstance(row, dict):
        return False
    a = row.get(AUDIT_KEY)
    if not isinstance(a, dict):
        return False
    if a.get("error"):
        return False
    if not a.get("evaluated"):
        return False
    return bool(a.get("passes", False))


# --------------------------------------------------------------------------- 情形甲：真正重画通知行
ORIGINAL_KEY = "five_wave_original_structure"
WAVE_P0_KEY = "five_wave_p0"


def _sh(df, i):
    from hs_backtest import to_shanghai
    return to_shanghai(df["dt"].iloc[int(i)])


def jia_trade_levels(df, L, H, R, t, lt, y1, rt, y2, status) -> dict | None:
    """情形甲第三浪套的交易数值。公式沿用现有 make_signal（hs_opt_strategy.make_signal）：
    形态高度 = head − neck(head)；颈线 = neck(破位棒)；TP1 = 颈线 − 1.0H；TP2 = 颈线 − 1.5H；
    官方止损 = min(右肩高, 右肩至入场前最高) + 0.5×破位棒ATR；可入场官方入场 = 破位后一根开盘；
    已破位·等回踩官方入场 = 重画颈线破位价（未回踩不追空）。不改公式，只换肩点。"""
    import scan_15m as SC
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    opn = df["open"].to_numpy(dtype=float)
    atrv = df["atr"].to_numpy(dtype=float)
    vr = float(df["volume"].iloc[t] / df["vol_ma20"].iloc[t]) if df["vol_ma20"].iloc[t] > 0 else 0.0
    entry_i = int(t) + 1
    if entry_i >= len(df):
        return None
    from hs_opt_strategy import make_signal
    sig = make_signal("", df, int(L), int(H), int(R), int(t), entry_i, int(lt), float(y1), int(rt), float(y2), vr)
    if sig is None:
        return None
    nk = float(sig.neck)
    stop = float(sig.stop)
    t1 = float(sig.target)
    cur = float(df["close"].iloc[-1])
    out = dict(neck=nk, stop=stop, target_1h=t1, tp1=t1, t1=t1,
               target_15h=float(sig.target15), tp2=float(sig.target15),
               height=float(sig.height), current=cur,
               official_entry_next_open=float(sig.entry_px))
    if status == "已破位·等回踩":
        brk = nk
        out["official_entry"] = brk
        out["suggest_entry"] = brk
        out["break_level"] = brk
        out["rr"] = (brk - t1) / (stop - brk) if stop > brk > t1 else 0.0
    else:
        entry_px = float(sig.entry_px)
        # live_entries: suggest = entry_px only when the official entry bar is the last closed bar
        out["official_entry"] = entry_px
        out["suggest_entry"] = entry_px if entry_i == len(df) - 1 else cur
        out["break_level"] = nk
        out["rr"] = (cur - t1) / (stop - cur) if stop > cur else 0.0
    return out


def jia_live_checks(df, lv, t, status) -> list[str]:
    """把现有 live_entries / live_retest 的价格类门按第三浪套数值重算（不改门槛）。"""
    import scan_15m as SC
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    lv = normalize_trade_levels(lv) or {}
    stop = resolve_level(lv, "stop")
    t1 = resolve_level(lv, "target_1h", "tp1", "t1", "target")
    cur = resolve_level(lv, "current", "close")
    t15 = resolve_level(lv, "target_15h", "tp2", "t2", "target15")
    bad = []
    if stop is None or t1 is None or cur is None:
        bad.append("第三浪套交易数值缺失（止损/TP1/现价），改写跳过")
        return bad
    if status == "已破位·等回踩":
        brk = resolve_level(lv, "break_level", "neck", "official_entry")
        if brk is None:
            bad.append("第三浪套回踩：止损/破位价/TP1 次序不成立")
            return bad
        if not (stop > brk > t1 and t15 is not None and t15 > 0):
            bad.append("第三浪套回踩：止损/破位价/TP1 次序不成立")
        if stop > brk > t1 and (brk - t1) / (stop - brk) < SC.RR_MIN:
            bad.append("第三浪套回踩：破位价 R:R 未达 RR_MIN=1.0")
        if float(np.max(high[int(t):])) >= stop or float(np.min(low[int(t):])) <= t1:
            bad.append("第三浪套回踩：破位棒起已触及止损或 TP1")
    else:
        if not (stop > cur > t1):
            bad.append("第三浪套：现价不在止损与 TP1 之间")
        i0 = int(t) + 1
        if i0 < len(df) and (float(np.max(high[i0:])) >= stop or float(np.min(low[i0:])) <= t1):
            bad.append("第三浪套：入场后已触及止损或 TP1")
        rr_now = (cur - t1) / (stop - cur) if stop > cur else 0.0
        if rr_now < SC.RR_MIN:
            bad.append("第三浪套：现价 R:R 未达 RR_MIN=1.0")
    return bad


def _snapshot_original(row) -> dict:
    keys = ("L", "H", "R", "lt", "rt", "y1", "y2", "L_time", "H_time", "R_time", "neck", "break_level",
            "official_entry", "suggest_entry", "stop", "target_1h", "target_15h", "rr",
            "neck_standard_angle_deg", "v6_spans", "v6_ls_start", "status")
    return {k: row.get(k) for k in keys if k in row}


def rewrite_row_to_jia(row, df, jia) -> dict:
    """把通知行改写为情形甲第三浪套。返回记录。"""
    import scan_15m as SC
    import scan_v6 as S6
    L, H, R, lt, rt = (int(jia[k]) for k in ("L", "H", "R", "lt", "rt"))
    t = int(jia["break_i"])
    low = df["low"].to_numpy(dtype=float)
    y1, y2 = float(low[lt]), float(low[rt])
    status = row.get("status")
    lv = jia_trade_levels(df, L, H, R, t, lt, y1, rt, y2, status)
    rec = dict(applied=False, original=_snapshot_original(row), live_blocks=[])
    if lv is None:
        rec["live_blocks"].append("第三浪套交易数值无法计算（入场棒缺失或止损不高于入场）")
        return rec
    lv = normalize_trade_levels(lv) or lv
    live_bad = jia_live_checks(df, lv, t, status)
    rec["live_blocks"] = live_bad
    rec["levels"] = lv
    if live_bad:
        return rec
    row[ORIGINAL_KEY] = rec["original"]
    if WAVE_P0_KEY not in row and rec["original"].get("v6_ls_start") is not None:
        row[WAVE_P0_KEY] = rec["original"]["v6_ls_start"]
    row.update({
        "L": L, "H": H, "R": R, "lt": lt, "rt": rt, "y1": y1, "y2": y2,
        "L_time": _sh(df, L), "H_time": _sh(df, H), "R_time": _sh(df, R),
        "neck": lv["neck"], "break_level": lv["break_level"],
        "official_entry": lv["official_entry"], "suggest_entry": lv["suggest_entry"],
        "stop": lv["stop"], "target_1h": lv["target_1h"], "target_15h": lv["target_15h"],
        "rr": float(lv["rr"]),
    })
    cur = lv["current"]
    row["dist_stop_pct"] = 100.0 * (lv["stop"] - cur) / cur
    row["dist_t1_pct"] = 100.0 * (cur - lv["target_1h"]) / cur
    row.setdefault("tp1", lv["target_1h"])
    ref = float(row.get("suggest_entry") or row.get("official_entry") or 0)
    if ref and lv["stop"] > ref:
        import math
        d = (lv["stop"] - ref) / ref
        lev = max(1, min(50, int(math.floor(1.0 / (2.0 * d + 0.005)))))
        row["leverage_cap"] = lev
        row["leverage_note"] = f"杠杆≤{lev}x（强平距离≥2×止损距离）"
    SC.attach_neck_slope(row, df)
    S6.decorate(row, df, t, row.get("timeframe") or "15m", SC.pivot_confirmation)
    SC.attach_shoulder_prop(row, df)
    _refresh_structure_annotations(row, df, L, H, R, t)
    rec["applied"] = True
    return rec


def _refresh_structure_annotations(row, df, L, H, R, t) -> None:
    """情形甲改写后，同步行内带肩点索引的结构标注，避免 runner 复核从旧第一浪结构取回端点。
    只改标注内容，不改双左肩规则本身。"""
    import scan_v6 as S6
    import same_hr_ls as SHLS
    import hs_shoulder_v3_core as V
    from hs_backtest import to_shanghai
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atrv = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else None
    structs = row.get("same_hr_ls_structures")
    if isinstance(structs, list) and structs:
        try:
            sw = V.swing_highs(high)
            nge = S6.next_greater(high)
            unit = V.unit_series(atrv) if atrv is not None else None
            u = unit[int(H)] if unit is not None else None
            raw = SHLS.collect_same_hr_ls(
                high, low, sw, nge, int(H), u, C6_K(), int(L), int(R), int(t),
                geo_fn=lambda LL, HH, RR: S6.geo_head(high, low, LL, HH, RR),
                atrv=atrv, stop_atr=SHLS.STOP_ATR, rr_min=SHLS.RR_MIN,
            )
            ev = {"same_hr_ls_raw": raw}
            old_text = row.get("same_hr_ls_text")
            if old_text and isinstance(row.get("note"), str):
                row["note"] = row["note"].replace(old_text, "").strip()
            SHLS.finalize_row(row, df, ev, to_shanghai)
        except Exception as exc:  # annotation only
            row["five_wave_same_hr_refresh_error"] = f"{type(exc).__name__}: {exc}"
    pq = row.get("pattern_quality_observations")
    if isinstance(pq, dict):
        pq = dict(pq)
        for k, v in (("L", L), ("H", H), ("R", R)):
            if k in pq:
                pq[k] = int(v)
        for k in ("lt", "rt"):
            if k in pq and row.get(k) is not None:
                pq[k] = int(row[k])
        for k in ("y1", "y2"):
            if k in pq and row.get(k) is not None:
                pq[k] = float(row[k])
        row["pattern_quality_observations"] = pq


def C6_K():
    import hs_v6_core as C6
    return C6.K
