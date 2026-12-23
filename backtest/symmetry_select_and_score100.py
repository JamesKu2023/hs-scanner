"""对称认肩 + 入选/淘汰 + 100 分评分（候选 span_cull_score100_20261210）。

横向：与图上 official_time_span 一致（三栋 t493u）
  left = lt - p0，head = rt - lt，right = 首次破颈 − rt
  峰距比 (R−H)/(H−L) 只作对照，不淘汰、不参与左肩优选、不参与横向打分。
  跨度带经验：左/头·右/头 ∈ [0.25,1.50]，左/右 ∈ [0.50,2.00]（不收紧，以免误伤 JUP）。

纵向真正起落硬门（t498 / DGAI 18:15）：
  头肩顶：左肩高点必须 > 右颈谷 y2；若 ls_px ≤ y2 → 淘汰（倒头肩镜像：ls_px ≥ y2）。
  另保留既有：肩差/高度、头相对两肩、凸起比硬门（案例校过，见 notes）。

评分（t513 ABC 版，候选 score_abc_chart_20261211）：只对已过门合格形态打分；每一项只加不减；未出现/未走完/缺失记 0。
  不再合成总分，去掉旧及格基线。分开显示：形态 X/100 · 量能 Y/100 · RSI Z/50 · MACD W/50。
  形态 100 = 横30 + 纵30 + 颈线10 + 关键点K线30。盈亏比只显示具体数值，不进分数，不标 A/B/C。
  量能 100 = 段间50 + 段内红绿30 + 破颈量20。RSI/MACD 各50。
  分数不作为通知门。倒头肩镜像。回攻/回攻失败无已定识别时记 0（待定）。

迟到目标拦截（通知门，非形态淘汰）：从第一次破颈到准备通知，破位后极值只要到过官方目标、
  进入过 fib 1～1.272 或越过 1.272，不再作为可入场通知。做空看下（破位后最低）、做多看上（破位后最高）。
  到过目标区后又回到颈线附近，仍算走过目标区；现价只作对照。极值取不到时标明极值缺失。
  不改变「未回踩不追」。

倒头肩做多全部镜像。不改：官方止损、RR_MIN=1.0、未回踩不追、夹角门 θ∈[-6,+9]、不下单。
测试通过 ≠ 盈利验证。三栋 t498u 同意顾问建议后落地候选，未切产。
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

# Legacy /40 four-layer / four-dim display. Denominator 40 only — never match 40/100.
_LEGACY_40_DENOM = re.compile(r"(?<!\d)/40(?!\d)")
_LEGACY_SCORE_LINE = re.compile(
    r"(四维打分|四层\s*形态|合计\s*[\d.—]+\s*/\s*40)",
)


def _fmt_block(value, cap: int) -> str:
    if value is None or value == "":
        return f"—/{cap}"
    try:
        return f"{float(value):.0f}/{cap}"
    except (TypeError, ValueError):
        return f"—/{cap}"


def format_separated_score_line(pattern=None, volume=None, rsi=None, macd=None, *,
                                row: dict | None = None) -> str:
    """Canonical user-facing score line. Additive blocks only; no /40 total."""
    src = row if isinstance(row, dict) else {}
    if pattern is None:
        pattern = src.get("score100_pattern")
    if volume is None:
        volume = src.get("score100_volume")
    if rsi is None:
        rsi = src.get("score100_rsi")
    if macd is None:
        macd = src.get("score100_macd")
    return (
        f"形态 {_fmt_block(pattern, 100)} · 量能 {_fmt_block(volume, 100)} · "
        f"RSI {_fmt_block(rsi, 50)} · MACD {_fmt_block(macd, 50)}"
    )


def is_legacy_score_line(text: str) -> bool:
    s = str(text or "")
    if _LEGACY_40_DENOM.search(s):
        return True
    if _LEGACY_SCORE_LINE.search(s):
        return True
    return False


def strip_legacy_score_text(text: str) -> str:
    """Drop leftover /40 four-layer and 四维打分 lines from notification text."""
    if not text:
        return text or ""
    keep = [ln for ln in str(text).split("\n") if not is_legacy_score_line(ln)]
    return "\n".join(keep).strip()


SCORE100_COMPONENT_KEYS = (
    "score100_pattern",
    "score100_volume",
    "score100_rsi",
    "score100_macd",
)
SCORE100_PERSIST_KEYS = SCORE100_COMPONENT_KEYS + (
    "score100",
    "score100_total",
    "score100_summary_line",
    "score100_passed",
    "pattern_quality_tier",
)
SCORE_NOTIFY_KINDS_PREFIXES = ("stage_",)
SCORE_NOTIFY_KINDS = frozenset({
    "signals",
    "ihs_long",
    "first_break_prep",
    "valid_break_confirm",
    "neckline_retest_failure",
})


def _iter_score_sources(obj) -> list[dict]:
    """Collect dicts that may carry score100 component fields."""
    found: list[dict] = []
    seen: set[int] = set()

    def _add(src) -> None:
        if not isinstance(src, dict):
            return
        ident = id(src)
        if ident in seen:
            return
        seen.add(ident)
        found.append(src)
        nested_row = src.get("row")
        if isinstance(nested_row, dict):
            _add(nested_row)
        spec = src.get("chart_spec")
        if isinstance(spec, dict):
            _add(spec)
            disp = spec.get("display")
            if isinstance(disp, dict):
                _add(disp)
            spec_row = spec.get("row")
            if isinstance(spec_row, dict):
                _add(spec_row)
        for sig in src.get("signals") or []:
            _add(sig)

    _add(obj)
    return found


def recover_score_fields(obj: dict | None) -> dict:
    """Copy score100 fields from row / chart_spec / signals when the ticket omitted them."""
    recovered: dict = {}
    for src in _iter_score_sources(obj):
        for key in SCORE100_PERSIST_KEYS:
            if key in recovered:
                continue
            if src.get(key) is not None:
                recovered[key] = src.get(key)
    return recovered


def apply_recovered_scores(obj: dict | None) -> dict:
    if not isinstance(obj, dict):
        return {}
    recovered = recover_score_fields(obj)
    for key, val in recovered.items():
        if obj.get(key) is None:
            obj[key] = val
    nested = obj.get("row")
    if isinstance(nested, dict):
        for key, val in recovered.items():
            if nested.get(key) is None:
                nested[key] = val
    return obj


def text_has_canonical_score(text: str) -> bool:
    s = str(text or "")
    cleaned = s.replace("40/100", "").replace("40/60", "")
    return (
        "形态" in s
        and "量能" in s
        and "RSI" in s
        and "MACD" in s
        and "/100" in s
        and "/50" in s
        and "/40" not in cleaned
    )


def public_score_line(row: dict | None, *, prefix: bool = True) -> str:
    """Notification / chart score line from score100 fields only."""
    row = row if isinstance(row, dict) else {}
    view = dict(row)
    apply_recovered_scores(view)
    raw = str(view.get("score100_summary_line") or "").strip()
    if view.get("score100_pattern") is not None or view.get("score100_volume") is not None:
        line = format_separated_score_line(row=view)
    elif raw and not is_legacy_score_line(raw) and "形态" in raw and "/100" in raw:
        # Keep an already-separated or pipe-joined score100 line; drop RR/span tail.
        head = raw.split("｜", 1)[0].strip()
        if head.startswith("100分评分"):
            head = head.split("：", 1)[-1].strip()
        if all(tok in raw for tok in ("形态", "量能", "RSI", "MACD")):
            line = raw.split("｜盈亏比", 1)[0].replace("｜", " · ").replace("　", " · ")
            if line.startswith("100分评分"):
                line = line.split("：", 1)[-1].strip()
        else:
            line = head
    else:
        return ""
    if prefix and line and not line.startswith("100分评分"):
        return "100分评分：" + line
    return line


def notification_score_line(row: dict | None, *, prefix: bool = True) -> str:
    """Always return the canonical 100-score line. Missing blocks use em-dash placeholders."""
    view = dict(row) if isinstance(row, dict) else {}
    apply_recovered_scores(view)
    line = public_score_line(view, prefix=False)
    if not line:
        line = format_separated_score_line(row=view)
    if prefix and line and not line.startswith("100分评分"):
        return "100分评分：" + line
    return line


def kind_needs_score_line(kind: str | None) -> bool:
    k = str(kind or "").strip()
    if not k:
        return False
    if k in SCORE_NOTIFY_KINDS:
        return True
    return k.startswith(SCORE_NOTIFY_KINDS_PREFIXES)


def insert_canonical_score_line(text: str, score_line: str) -> str:
    """Keep exactly one canonical score line near the front of the body."""
    text = text or ""
    score_line = (score_line or "").strip()
    if not score_line:
        return text
    if text_has_canonical_score(text):
        return text
    if score_line in text:
        return text
    lines = text.split("\n") if text else []
    if lines:
        lines.insert(1 if lines[0].startswith("概要：") else 0, score_line)
        return "\n".join(lines)
    return score_line


def ensure_payload_score_line(payload: dict | None) -> dict:
    """Attach the canonical score line to Telegram / Grok notification payloads."""
    if not isinstance(payload, dict):
        return {}
    apply_recovered_scores(payload)
    kind = str(payload.get("kind") or "")
    rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
    if not kind and rows:
        kind = str(rows[0].get("kind") or "")
    needs = kind_needs_score_line(kind) or any(kind_needs_score_line(s.get("kind")) for s in rows)
    if not needs:
        pub = public_score_line(payload, prefix=True)
        if not pub and rows:
            pub = public_score_line(rows[0], prefix=True)
        if pub:
            payload["score100_display_line"] = pub
        return payload
    line = notification_score_line(payload, prefix=True)
    if (not text_has_canonical_score(line)) and rows:
        line = notification_score_line(rows[0], prefix=True)
    payload["score100_display_line"] = line
    for key in SCORE100_PERSIST_KEYS:
        if payload.get(key) is None:
            for src in [payload, *rows]:
                if isinstance(src, dict) and src.get(key) is not None:
                    payload[key] = src.get(key)
                    break
    for field in ("text", "notify_body", "notify_line", "note", "body"):
        val = payload.get(field)
        if isinstance(val, str) and val:
            payload[field] = insert_canonical_score_line(strip_legacy_score_text(val), line)
    if not any(isinstance(payload.get(f), str) and payload.get(f) for f in ("text", "notify_body", "note", "body")):
        payload["text"] = line
    for sig in rows:
        apply_recovered_scores(sig)
        for key in SCORE100_PERSIST_KEYS:
            if sig.get(key) is None and payload.get(key) is not None:
                sig[key] = payload.get(key)
        for field in ("text", "notify_body", "notify_line", "note", "body"):
            val = sig.get(field)
            if isinstance(val, str) and val:
                sig[field] = insert_canonical_score_line(strip_legacy_score_text(val), line)
    return payload


def sanitize_score_fields(row: dict) -> dict:
    """Rewrite display fields so notifications/charts never keep /40 text."""
    if not isinstance(row, dict):
        return row
    line = public_score_line(row, prefix=False)
    if line:
        row["four_layer_summary_line"] = line
        row["four_layer_notify_line"] = line
        row["four_dim_score_text"] = line
        if not row.get("score100_summary_line") or is_legacy_score_line(str(row.get("score100_summary_line"))):
            row["score100_summary_line"] = line
    for key in ("note", "notify_body", "notify_line", "text", "candidate_notify_body"):
        if isinstance(row.get(key), str) and row.get(key):
            row[key] = strip_legacy_score_text(row[key])
    return row

# ---- weights：t513 ABC 版（只加不减，无及格基线；盈亏比/高周期不进分）----
W_PATTERN = 100
PASS_PATTERN_BASE = 0           # 取消旧及格基线；保留常量名兼容旧引用
W_HORIZ = 30                    # 横向：左右肩跨度比15 + 对头接近15
W_HORIZ_LR = 15
W_HORIZ_VS_HEAD = 15
W_VERT = 30                     # 纵向：肩差10 + 凸起10 + 头相对两肩10
W_VERT_SHOULDER = 10
W_VERT_PROTRUSION = 10
W_VERT_HEAD = 10
W_RR = 0                        # 盈亏比不打分，只标 A/B/C
W_NECK = 10                     # 夹角5 + 颈线方向·左右肩高低5
W_ANGLE = 5
W_NECK_SH = 5
W_NECK_SH_RS = 3                # 做空右肩低于左肩（倒头肩镜像）
W_NECK_SH_TILT = 2              # 颈线有明确倾斜
W_HTF = 0                       # 高周期不打分，只标 A/B/C
W_KEY_CANDLE = 30               # 关键点 K 线形态
# 旧 t499 分项取消；保留常量=0 兼容
W_BREAK_VP = 0
W_RETEST = 0
W_START_END = 0
W_CANDLE = 0
W_RS_CLEAR = 0
assert (W_HORIZ + W_VERT + W_RR + W_NECK + W_HTF + W_KEY_CANDLE) == W_PATTERN
assert W_HORIZ_LR + W_HORIZ_VS_HEAD == W_HORIZ
assert W_ANGLE + W_NECK_SH == W_NECK
assert W_NECK_SH_RS + W_NECK_SH_TILT == W_NECK_SH
assert W_VERT_SHOULDER + W_VERT_PROTRUSION + W_VERT_HEAD == W_VERT

W_VOLUME = 100
PASS_VOL_BASE = 0
W_VOL_INTER = 50
W_VOL_INTRA = 30                # 六段各 5
W_VOL_BREAK = 20
W_VOL_BONUS = 0                 # 兼容旧名
W_VOL_INTER_HEAD_LS = 15
W_VOL_INTER_RS_HEAD = 15
W_VOL_INTER_RS_DN = 10
W_VOL_INTER_REB = 5
W_VOL_INTER_REB_DN = 5
W_VOL_INTRA_LEG = 5
assert W_VOL_INTER + W_VOL_INTRA + W_VOL_BREAK == W_VOLUME
assert (W_VOL_INTER_HEAD_LS + W_VOL_INTER_RS_HEAD + W_VOL_INTER_RS_DN
        + W_VOL_INTER_REB + W_VOL_INTER_REB_DN) == W_VOL_INTER
assert W_VOL_INTRA_LEG * 6 == W_VOL_INTRA

W_INDIC = 100                   # RSI50 + MACD50
PASS_INDIC_BASE = 0
W_RSI = 50
W_MACD = 50
W_INDIC_BONUS = 0
W_IND_DIV = 15
W_IND_NO_REV = 15
W_IND_HEAD_SIDE = 10
W_IND_RS_VS_HEAD = 5
W_IND_BREAK = 5
assert W_RSI + W_MACD == W_INDIC
assert (W_IND_DIV + W_IND_NO_REV + W_IND_HEAD_SIDE + W_IND_RS_VS_HEAD + W_IND_BREAK) == W_RSI

# 关键点 K 线位置满分（头肩顶；倒头肩镜像时位置语义对调由调用方处理）
KEY_CANDLE_CAPS = {
    "p0": 3, "L": 4, "lt": 3, "H": 5, "rt": 3, "R": 4, "break_i": 4,
    "retest": 2, "retest_fail": 2,
}
assert sum(KEY_CANDLE_CAPS.values()) == W_KEY_CANDLE

# 待定项（规格未给已定识别规则 → 记 0，报告列出）
PENDING_SCORE_ITEMS = (
    "回攻颈线识别",
    "回攻失败识别",
    "看涨启动（相对看涨反转的额外类别）",
    "单根极端K线自动界定",
)

# Cull thresholds — 经验，未样本外验证；DGAI/FF cull、JUP/LIT keep、ARB cull
SHOULDER_BAL_CULL = 0.65          # |LS-RS| / hgt > this → cull
SPAN_VS_HEAD_LO, SPAN_VS_HEAD_HI = 0.25, 1.50
SPAN_LR_LO, SPAN_LR_HI = 0.50, 2.00
# LIT 口径（顾问 2026-12-11）：右/头 < 0.25 时，若左/右仍在 [0.50, 2.00]（含边界）、
# 左/头在 [0.25, 1.50] 内、且纵向门都通过 → 不单独淘汰，只「少给横向加分」。
# 「少给」规格未给数值：实现口径为横向加分记 0（不发明比例曲线；未验证，供顾问核对）。
# 不减其他加分。右/头 > 1.50 上限、左/头 [0.25, 1.50]、左/右 [0.50, 2.00] 均不动。
RH_SMALL_EXEMPT_HORIZ_SCORE = 0.0
HEAD_REL_LO = 0.30
PROTRUSION_RATIO_SOFT = 0.45
PROTRUSION_RATIO_CULL = 0.30      # JUP≈0.48 须保留；见回归报告案例值
# T-63（2026-12-17 ALGO）：尖峰头 + 两肩相对头过弱 → 淘汰（文献：Bulkowski 比例协调；StockCharts 肩大致等高）
# avg(ls_prot,rs_prot)/hgt 过小且头出肩余量过大时，量度目标虚胖、右肩止损极窄，易被回抽扫损。
SPIKE_HEAD_WIDTH_MAX = 2
SPIKE_HEAD_WICK_MIN = 0.45
SPIKE_WEAK_SHOULDER_AVG_MAX = 0.50   # avg protrusion / hgt
SPIKE_HEAD_CLEAR_MIN = 0.40          # (head - max(shoulders)) / hgt
EXTREME_WEAK_SHOULDER_AVG_MAX = 0.32  # no spike required
EXTREME_HEAD_CLEAR_MIN = 0.55
ANGLE_LO, ANGLE_HI = -6.0, 9.0

# 迟到目标：fib 1.0 起算（含 1.272 及更远）
FIB_LATE_LO, FIB_LATE_HI = 1.0, 1.272
STATUS_CULL = "形态淘汰·纵横不对称"
STATUS_LATE_TARGET = "已到目标·不再作为可入场"
CULL_NO_NOTIFY = True
SIDEWAYS_TAG = "横盘，不是上升趋势里的头肩"


def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def neck_at(x1, y1, x2, y2, x: float) -> float:
    x1, x2 = float(x1), float(x2)
    if x2 == x1:
        return float(y1)
    return float(y1 + (y2 - y1) * (float(x) - x1) / (x2 - x1))


def peak_ratio(L: int, H: int, R: int) -> float | None:
    if H == L:
        return None
    return float(R - H) / float(H - L)


def p0_index(high, low, L: int, H: int, *, side: str = "short") -> int:
    """Left-shoulder origin matching chart / volume path.
    short: scan_15m._prop_pre_trough；long: ihs_v6_core.ls_start（镜像）。
    """
    L, H = int(L), int(H)
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    if side == "long":
        try:
            import ihs_v6_core as I6
            import hs_v6_core as C6
            thr = 0.0
            A = max(0, L - (H - L))
            return int(I6.ls_start(high, low, L, A, thr if thr > 0 else 1e-12))
        except Exception:
            # mirror of short walk on flipped series
            fh, fl = -low, -high
            a0 = max(0, L - (H - L))
            m, mp = float(fl[L]), L
            for i in range(L - 1, a0 - 1, -1):
                if float(fl[i]) < m:
                    m, mp = float(fl[i]), i
                elif float(fh[i]) - m >= 0.5 * (float(fh[L]) - m):
                    break
            return int(mp)
    try:
        import scan_15m as SC
        return int(SC._prop_pre_trough(low, L, H, high))
    except Exception:
        a0 = max(0, L - (H - L))
        m, mp = float(low[L]), L
        for i in range(L - 1, a0 - 1, -1):
            if float(low[i]) < m:
                m, mp = float(low[i]), i
            elif float(high[i]) - m >= 0.5 * (float(high[L]) - m):
                break
        return int(mp)


def neck_left_intersection(
    high, low, L: int, lt: int, y1: float, rt: int, y2: float,
    *, side: str = "short", max_lookback: int | None = None,
) -> tuple[int | None, dict]:
    """T-66: 左肩起点 = 颈线向左延伸与价格曲线的最近交点（头肩顶/倒头肩严格镜像）。

    做空（头肩顶）：L 左侧最近一根 low[i] <= neck(i) 的棒；
    做多（倒头肩）：L 左侧最近一根 high[i] >= neck(i) 的棒；
    最大回溯 max(3 * H_width, 120) 根，超窗仍未相交 → 返回 (None, {"neck_left_no_intersect": True, ...})。
    同时校验左肩回调是否越过左肩起点（做空 low[lt] < low[ls_start]；做多 high[lt] > high[ls_start]）。
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    n = len(high)
    L_i, lt_i, rt_i = int(L), int(lt), int(rt)
    h_width = max(1, rt_i - lt_i)
    cap = int(max_lookback) if max_lookback is not None else max(3 * h_width, 120)
    lo_bound = max(0, L_i - cap)
    ls_start = None
    for i in range(min(L_i - 1, n - 1), lo_bound - 1, -1):
        nk = neck_at(lt_i, y1, rt_i, y2, i)
        if side == "long":
            if np.isfinite(high[i]) and float(high[i]) >= nk - 1e-12:
                ls_start = int(i)
                break
        else:
            if np.isfinite(low[i]) and float(low[i]) <= nk + 1e-12:
                ls_start = int(i)
                break
    if ls_start is None:
        return None, {
            "neck_left_no_intersect": True,
            "ls_start_max_lookback": cap,
            "ls_callback_broke_start": False,
        }
    # T-66 Item 2: 校验左峰/左谷回调是否越过左肩起点（双边镜像）
    broke = False
    if 0 <= lt_i < n:
        if side == "long":
            # 做多：左峰高点高于左肩起点高点 → 回调深度破起点
            if np.isfinite(high[lt_i]) and np.isfinite(high[ls_start]) and float(high[lt_i]) > float(high[ls_start]) + 1e-12:
                broke = True
        else:
            # 做空：左谷低点低于左肩起点低点 → 回调深度破起点
            if np.isfinite(low[lt_i]) and np.isfinite(low[ls_start]) and float(low[lt_i]) < float(low[ls_start]) - 1e-12:
                broke = True
    return ls_start, {
        "neck_left_no_intersect": False,
        "ls_start_max_lookback": cap,
        "ls_start_px": float(high[ls_start]) if side == "long" else float(low[ls_start]),
        "ls_callback_broke_start": broke,
    }


def first_close_break_index(close, lt, y1, rt, y2, *, side: str = "short",
                            start=None, last=None) -> int | None:
    close = np.asarray(close, float)
    n = len(close)
    i0 = int(start if start is not None else rt)
    i1 = int(last if last is not None else n - 1)
    for i in range(max(0, i0), min(n - 1, i1) + 1):
        nk = neck_at(lt, y1, rt, y2, i)
        c = _finite(close[i])
        if c is None:
            continue
        if side == "long":
            if c > nk:
                return i
        else:
            if c < nk:
                return i
    return None


def chart_time_span(p0, lt, rt, break_i) -> dict:
    """Same definition as volume_score_annotate.official_time_span."""
    p0_i = None if p0 is None else int(p0)
    lt_i = None if lt is None else int(lt)
    rt_i = None if rt is None else int(rt)
    brk = None if break_i is None else int(break_i)
    left = None if (lt_i is None or p0_i is None) else int(lt_i - p0_i)
    head = None if (lt_i is None or rt_i is None) else int(rt_i - lt_i)
    right = None if (rt_i is None or brk is None) else int(brk - rt_i)
    ratio = None
    label = None
    if None not in (left, head, right):
        ratio = f"{left}:{head}:{right}"
        label = f"左 {left}根 / 头 {head}根 / 右 {right}根"
    lh = (left / head) if (left is not None and head and head > 0) else None
    rh = (right / head) if (right is not None and head and head > 0) else None
    lr = (left / right) if (left is not None and right and right > 0) else None
    return {
        "span_left": left, "span_head": head, "span_right": right,
        "span_ratio_label": ratio, "span_label": label,
        "span_lh": lh, "span_rh": rh, "span_lr": lr,
        "p0": p0_i, "span_lt": lt_i, "span_rt": rt_i, "break_i": brk,
    }


def trough_geometry(high, low, L: int, H: int, R: int, *, side: str = "short"):
    """Return lt,y1,rt,y2,hgt for short (pullback lows) or long IHS (pullback highs)."""
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    if side == "long":
        lt = int(L + int(np.argmax(high[L:H + 1])))
        rt = int(H + int(np.argmax(high[H:R + 1])))
        y1, y2 = float(high[lt]), float(high[rt])
        hgt = float(neck_at(lt, y1, rt, y2, H) - low[H])
        ls_px, rs_px, head_px = float(low[L]), float(low[R]), float(low[H])
        ls_prot = float(y1 - ls_px)
        rs_prot = float(y2 - rs_px)
    else:
        lt = int(L + int(np.argmin(low[L:H + 1])))
        rt = int(H + int(np.argmin(low[H:R + 1])))
        y1, y2 = float(low[lt]), float(low[rt])
        hgt = float(high[H] - neck_at(lt, y1, rt, y2, H))
        ls_px, rs_px, head_px = float(high[L]), float(high[R]), float(high[H])
        ls_prot = float(ls_px - y1)
        rs_prot = float(rs_px - y2)
    return dict(
        lt=lt, y1=y1, rt=rt, y2=y2, hgt=hgt,
        ls_px=ls_px, rs_px=rs_px, head_px=head_px,
    ), ls_prot, rs_prot


def vertical_metrics(ls_px, rs_px, head_px, hgt, *, side: str = "short",
                     ls_protrusion=None, rs_protrusion=None, y2=None) -> dict:
    hgt = _finite(hgt)
    out = {
        "ls_px": _finite(ls_px), "rs_px": _finite(rs_px), "head_px": _finite(head_px),
        "hgt": hgt, "shoulder_bal": None, "head_rel": None, "ls_rs_ratio": None,
        "ls_protrusion": _finite(ls_protrusion), "rs_protrusion": _finite(rs_protrusion),
        "protrusion_ratio": None, "y2": _finite(y2),
        "ls_vs_right_neck": None, "ls_clears_right_neck": None,
    }
    if None in (out["ls_px"], out["rs_px"], out["head_px"]) or not hgt or hgt <= 0:
        return out
    out["shoulder_bal"] = abs(out["ls_px"] - out["rs_px"]) / hgt
    out["ls_rs_ratio"] = out["ls_px"] / out["rs_px"] if out["rs_px"] else None
    lp, rp = out["ls_protrusion"], out["rs_protrusion"]
    if lp is not None and rp is not None and max(abs(lp), abs(rp)) > 0:
        out["protrusion_ratio"] = min(abs(lp), abs(rp)) / max(abs(lp), abs(rp))
    if side == "long":
        den = out["rs_px"] - out["head_px"]
        out["head_rel"] = ((out["ls_px"] - out["head_px"]) / den) if den else None
        out["rs_clear_of_neck_proxy"] = (out["rs_px"] - out["head_px"]) / hgt
        if out["y2"] is not None:
            # 倒头肩：左肩须真正低于右侧颈峰
            out["ls_vs_right_neck"] = out["y2"] - out["ls_px"]
            out["ls_clears_right_neck"] = bool(out["ls_px"] < out["y2"])
    else:
        den = out["head_px"] - out["rs_px"]
        out["head_rel"] = ((out["head_px"] - out["ls_px"]) / den) if den else None
        out["rs_clear_of_neck_proxy"] = (out["head_px"] - out["rs_px"]) / hgt
        if out["y2"] is not None:
            # 头肩顶：左肩须真正高出右侧颈谷
            out["ls_vs_right_neck"] = out["ls_px"] - out["y2"]
            out["ls_clears_right_neck"] = bool(out["ls_px"] > out["y2"])
    return out


def prefer_key_chart_span(cand: dict) -> tuple:
    """Higher is better. 只按图上三段跨度（三栋 t493u）；峰距比不参与。

    1) 图上左/右跨度接近 1:1
    2) 左、右相对头都不至于过短：min(左/头, 右/头) 越大越好（避免 4:65:2 这种）
    3) 左/头 与 右/头 的差更小
    左肩起点次要。图上跨度缺失 → 排最后。
    """
    lr = cand.get("span_lr")
    if lr is None or not np.isfinite(lr) or lr <= 0:
        time_s = -10.0
    else:
        time_s = -abs(float(lr) - 1.0)
    lh, rh = cand.get("span_lh"), cand.get("span_rh")
    if lh is not None and rh is not None and np.isfinite(lh) and np.isfinite(rh) and lh > 0 and rh > 0:
        vs_head_s = min(float(lh), float(rh))  # larger better
        bal_s = -abs(float(lh) - float(rh))
    else:
        vs_head_s = -1.0
        bal_s = -5.0
    L = cand.get("L") or 0
    return (time_s, vs_head_s, bal_s, int(L))


def spike_head_metrics(high, low, H: int, hgt: float, *, side: str = "short",
                       open_=None, close=None) -> dict:
    """T-63: detect climax/spike head (narrow unique extreme; optional wick ratio)."""
    out = {
        "spike_width": None, "spike_wick": None, "spike_unique": None,
        "is_spike_head": False, "head_clear_ratio": None, "shoulder_avg_ratio": None,
    }
    try:
        high = np.asarray(high, float)
        low = np.asarray(low, float)
        H = int(H)
        hgt = float(hgt)
        if hgt <= 0 or not (0 <= H < len(high)):
            return out
        head = float(high[H]) if side != "long" else float(low[H])
        thr = head - 0.10 * hgt if side != "long" else head + 0.10 * hgt
        lo_i = max(0, H - 2)
        hi_i = min(len(high) - 1, H + 2)
        if side == "long":
            width = int(sum(1 for i in range(lo_i, hi_i + 1) if float(low[i]) <= thr))
            w = range(max(0, H - 3), min(len(low), H + 4))
            unique = all(float(low[i]) > head for i in w if i != H)
            rng = float(high[H]) - float(low[H])
            wick = None
            if open_ is not None and close is not None and rng > 0:
                body_ext = min(float(open_[H]), float(close[H]))
                wick = (body_ext - float(low[H])) / rng
        else:
            width = int(sum(1 for i in range(lo_i, hi_i + 1) if float(high[i]) >= thr))
            w = range(max(0, H - 3), min(len(high), H + 4))
            unique = all(float(high[i]) < head for i in w if i != H)
            rng = float(high[H]) - float(low[H])
            wick = None
            if open_ is not None and close is not None and rng > 0:
                body_ext = max(float(open_[H]), float(close[H]))
                wick = (float(high[H]) - body_ext) / rng
        out["spike_width"] = width
        out["spike_wick"] = None if wick is None else float(wick)
        out["spike_unique"] = bool(unique)
        if wick is None:
            is_spike = bool(unique) and width <= SPIKE_HEAD_WIDTH_MAX
        else:
            is_spike = width <= SPIKE_HEAD_WIDTH_MAX and (unique or width == 1) and wick >= SPIKE_HEAD_WICK_MIN
        out["is_spike_head"] = bool(is_spike)
    except Exception:
        return out
    return out


def tall_spike_head_cull_reason(c: dict, *, side: str = "short") -> str | None:
    """Return cull reason if T-63 tall/spike-weak-shoulder gate fires."""
    hgt = _finite(c.get("hgt"))
    lp = _finite(c.get("ls_protrusion"))
    rp = _finite(c.get("rs_protrusion"))
    if hgt is None or hgt <= 0 or lp is None or rp is None:
        return None
    avg_r = (abs(lp) + abs(rp)) / (2.0 * hgt)
    clear = _finite(c.get("rs_clear_of_neck_proxy"))
    if clear is None:
        ls_px, rs_px, head_px = _finite(c.get("ls_px")), _finite(c.get("rs_px")), _finite(c.get("head_px"))
        if None not in (ls_px, rs_px, head_px):
            if side == "long":
                clear = (min(ls_px, rs_px) - head_px) / hgt
            else:
                clear = (head_px - max(ls_px, rs_px)) / hgt
    if clear is None or not np.isfinite(clear):
        return None
    c["shoulder_avg_ratio"] = float(avg_r)
    c["head_clear_ratio"] = float(clear)
    # Extreme weak shoulders vs towering head (no spike required)
    if avg_r < EXTREME_WEAK_SHOULDER_AVG_MAX and clear >= EXTREME_HEAD_CLEAR_MIN:
        return (
            f"头肩高度极端失衡 avg肩/头={avg_r:.3f}<{EXTREME_WEAK_SHOULDER_AVG_MAX}"
            f" 且头出肩={clear:.3f}>={EXTREME_HEAD_CLEAR_MIN}（T-63）"
        )
    is_spike = bool(c.get("is_spike_head"))
    if is_spike and avg_r < SPIKE_WEAK_SHOULDER_AVG_MAX and clear >= SPIKE_HEAD_CLEAR_MIN:
        wick = c.get("spike_wick")
        width = c.get("spike_width")
        return (
            f"尖峰头+弱肩淘汰 width={width} wick={wick if wick is not None else '—'} "
            f"avg肩/头={avg_r:.3f}<{SPIKE_WEAK_SHOULDER_AVG_MAX} "
            f"头出肩={clear:.3f}>={SPIKE_HEAD_CLEAR_MIN}（T-63 ALGO口径）"
        )
    return None


def build_ls_candidate(high, low, L, H, R, *, side: str = "short", times=None,
                       close=None, open_=None, break_i=None, last_i=None) -> dict:
    geo, ls_prot, rs_prot = trough_geometry(high, low, int(L), int(H), int(R), side=side)
    vert = vertical_metrics(
        geo["ls_px"], geo["rs_px"], geo["head_px"], geo["hgt"], side=side,
        ls_protrusion=ls_prot, rs_protrusion=rs_prot, y2=geo["y2"],
    )
    pr = peak_ratio(int(L), int(H), int(R))
    p0, ls_neck_meta = neck_left_intersection(
        high, low, int(L), geo["lt"], geo["y1"], geo["rt"], geo["y2"], side=side,
    )
    bi = break_i
    if bi is None and close is not None:
        bi = first_close_break_index(
            close, geo["lt"], geo["y1"], geo["rt"], geo["y2"],
            side=side, start=geo["rt"], last=last_i,
        )
    if bi is None:
        bi = first_neck_touch_index(
            high, low, geo["lt"], geo["y1"], geo["rt"], geo["y2"], int(R), side=side,
        )
    span = chart_time_span(p0, geo["lt"], geo["rt"], bi)
    span.update(ls_neck_meta)
    c = dict(
        L=int(L), H=int(H), R=int(R), side=side, peak_ratio=pr,
        peak_left_bars=int(H - L), peak_right_bars=int(R - H),
        **geo,
        **{k: vert[k] for k in (
            "shoulder_bal", "head_rel", "ls_rs_ratio", "rs_clear_of_neck_proxy",
            "ls_protrusion", "rs_protrusion", "protrusion_ratio",
            "ls_vs_right_neck", "ls_clears_right_neck",
        )},
        **span,
    )
    sp = spike_head_metrics(
        high, low, int(H), geo["hgt"], side=side, open_=open_, close=close,
    )
    c.update(sp)
    if c.get("ls_protrusion") is not None and c.get("rs_protrusion") is not None and geo["hgt"]:
        c["shoulder_avg_ratio"] = (abs(float(c["ls_protrusion"])) + abs(float(c["rs_protrusion"]))) / (2.0 * float(geo["hgt"]))
        if side == "long":
            c["head_clear_ratio"] = (min(float(c["ls_px"]), float(c["rs_px"])) - float(c["head_px"])) / float(geo["hgt"])
        else:
            c["head_clear_ratio"] = (float(c["head_px"]) - max(float(c["ls_px"]), float(c["rs_px"]))) / float(geo["hgt"])
    if times is not None:
        try:
            c["L_time"] = str(times[int(L)])
            c["H_time"] = str(times[int(H)])
            c["R_time"] = str(times[int(R)])
        except Exception:
            pass
    return c


def enumerate_and_prefer(high, low, Ls, H, R, *, side: str = "short", times=None,
                         close=None, open_=None, break_i=None, last_i=None) -> dict:
    """Prefer best chart-span symmetry among non-culled; if all cull → cull."""
    cands = [
        build_ls_candidate(
            high, low, L, H, R, side=side, times=times,
            close=close, open_=open_, break_i=break_i, last_i=last_i,
        )
        for L in Ls
    ]
    if not cands:
        return dict(preferred=None, candidates=[], cull=True, cull_reason="无候选左肩",
                    cull_reasons=["无候选左肩"], notify_blocked=True, status_if_cull=STATUS_CULL)
    ranked = sorted(cands, key=prefer_key_chart_span, reverse=True)
    survivors = []
    for c in ranked:
        d = cull_decision(c, side=side)
        c = dict(c)
        c["_cull"] = d
        if not d["cull"]:
            survivors.append(c)
    if survivors:
        preferred = survivors[0]
        decision = preferred["_cull"]
    else:
        preferred = ranked[0]
        decision = cull_decision(preferred, side=side)
    # strip helper
    for c in cands:
        c.pop("_cull", None)
    return dict(preferred=preferred, candidates=cands, **decision)


def _rh_small_lr_lh_ok(c: dict) -> bool:
    """右/头 < 0.25，且左/右在 [0.50, 2.00] 含边界、左/头未被淘汰（缺左/头比例则不算）。"""
    rh, lr, lh = c.get("span_rh"), c.get("span_lr"), c.get("span_lh")
    right = c.get("span_right")
    if rh is None or not np.isfinite(rh) or right is None or right < 0:
        return False
    if not (float(rh) < SPAN_VS_HEAD_LO):
        return False
    if lr is None or not np.isfinite(lr) or not (SPAN_LR_LO <= float(lr) <= SPAN_LR_HI):
        return False
    if lh is None or not np.isfinite(lh) or float(lh) < SPAN_VS_HEAD_LO or float(lh) > SPAN_VS_HEAD_HI:
        return False
    return True


def cull_decision(c: dict, *, side: str = "short") -> dict:
    """Return cull bool + reasons. DGAI@18:15 vertical cull; FF@15:00 cull; JUP/LIT keep."""
    reasons = []
    horiz_reasons = []
    rh_low_reason = None
    hgt = c.get("hgt")
    if hgt is None or not np.isfinite(hgt) or hgt <= 0:
        reasons.append("形态高度无效")
    n_pre_horiz = len(reasons)

    # ---- 横向：颈线延伸交点时间跨度（T-66 双边镜像统一口径）----
    if c.get("neck_left_no_intersect"):
        reasons.append("neck_left_no_intersect: 颈线向左延伸超窗未与价格相交，淘汰")
        horiz_reasons.append(reasons[-1])
    if c.get("ls_callback_broke_start"):
        reasons.append("ls_callback_broke_start: 左肩回调（左峰/左谷）越过左肩起点，左肩无效")
        horiz_reasons.append(reasons[-1])
    left, head, right = c.get("span_left"), c.get("span_head"), c.get("span_right")
    lh, rh, lr = c.get("span_lh"), c.get("span_rh"), c.get("span_lr")
    if not c.get("neck_left_no_intersect") and (None in (left, head) or head is None or head <= 0 or left is None or left < 0):
        reasons.append("图上横向跨度无效（缺 left/head）")
    else:
        if lh is not None and np.isfinite(lh):
            if lh < SPAN_VS_HEAD_LO or lh > SPAN_VS_HEAD_HI:
                reasons.append(
                    f"图上左/头 {lh:.3f} 超出 [{SPAN_VS_HEAD_LO},{SPAN_VS_HEAD_HI}]"
                    f"（{left}:{head}:{right if right is not None else '?'}）"
                )
                horiz_reasons.append(reasons[-1])
        if right is None or right < 0:
            pass
        else:
            if rh is not None and np.isfinite(rh):
                if rh < SPAN_VS_HEAD_LO:
                    reasons.append(
                        f"图上右/头 {rh:.3f} 超出 [{SPAN_VS_HEAD_LO},{SPAN_VS_HEAD_HI}]"
                        f"（{left}:{head}:{right}）"
                    )
                    horiz_reasons.append(reasons[-1])
                elif rh > SPAN_VS_HEAD_HI:
                    reasons.append(
                        f"图上右/头 {rh:.3f} 超出 [{SPAN_VS_HEAD_LO},{SPAN_VS_HEAD_HI}]"
                        f"（{left}:{head}:{right}）"
                    )
                    horiz_reasons.append(reasons[-1])
            if lr is not None and np.isfinite(lr):
                if lr < SPAN_LR_LO or lr > SPAN_LR_HI:
                    reasons.append(
                        f"图上左/右 {lr:.3f} 超出 [{SPAN_LR_LO},{SPAN_LR_HI}]"
                        f"（{left}:{head}:{right}）"
                    )
                    horiz_reasons.append(reasons[-1])

    # ---- 纵向：左肩相对右侧颈谷/颈峰的真正起落（DGAI 18:15）----
    ls_clear = c.get("ls_clears_right_neck")
    ls_vs = c.get("ls_vs_right_neck")
    y2 = c.get("y2")
    ls_px = c.get("ls_px")
    if ls_clear is None and y2 is not None and ls_px is not None:
        if side == "long":
            ls_vs = float(y2) - float(ls_px)
            ls_clear = bool(float(ls_px) < float(y2))
        else:
            ls_vs = float(ls_px) - float(y2)
            ls_clear = bool(float(ls_px) > float(y2))
    if y2 is not None and ls_px is not None and ls_clear is False:
        if side == "long":
            reasons.append(
                f"左肩未低于右侧颈峰（ls={float(ls_px):.6g} ≥ y2={float(y2):.6g}，"
                f"ls_vs_right_neck={float(ls_vs) if ls_vs is not None else float('nan'):.6g}）"
            )
        else:
            reasons.append(
                f"左肩未高出右侧颈谷（ls={float(ls_px):.6g} ≤ y2={float(y2):.6g}，"
                f"ls_vs_right_neck={float(ls_vs) if ls_vs is not None else float('nan'):.6g}）"
            )

    bal = c.get("shoulder_bal")
    href = c.get("head_rel")
    if bal is None or not np.isfinite(bal):
        reasons.append("纵向肩差无效")
    elif bal > SHOULDER_BAL_CULL:
        reasons.append(f"纵向肩差/高度 {bal:.3f} > {SHOULDER_BAL_CULL}")
    if href is not None and np.isfinite(href) and href < HEAD_REL_LO:
        reasons.append(f"两肩相对头部比例 {href:.3f} < {HEAD_REL_LO}")
    prot = c.get("protrusion_ratio")
    if prot is not None and np.isfinite(prot) and prot < PROTRUSION_RATIO_CULL:
        reasons.append(
            f"两肩相对颈谷凸起比 {prot:.3f} < {PROTRUSION_RATIO_CULL}（经验硬门，未样本外验证）"
        )
    rs, head_px = c.get("rs_px"), c.get("head_px")
    if None not in (ls_px, rs, head_px) and hgt and hgt > 0:
        if side == "long":
            excess = min(float(ls_px), float(rs)) - float(head_px)
        else:
            excess = float(head_px) - max(float(ls_px), float(rs))
        if excess < 0.2 * hgt:
            reasons.append(f"头相对两肩余量不足 {excess:.6g} < 0.2×hgt")
    # ---- T-63：尖峰头 + 弱肩 / 极端头高比 ----
    tall_reason = tall_spike_head_cull_reason(c, side=side)
    if tall_reason:
        reasons.append(tall_reason)
    # ---- LIT 口径：右/头 < 0.25 是否单独豁免 ----
    rh_exempt = False
    rh_notes: list[str] = []
    if rh_low_reason is not None:
        vertical_reasons = [r for r in reasons[n_pre_horiz:] if r not in horiz_reasons]
        other_reasons = reasons[:n_pre_horiz] + vertical_reasons + horiz_reasons
        if _rh_small_lr_lh_ok(c) and not other_reasons:
            rh_exempt = True
            rh_notes.append(
                f"右/头低于 {SPAN_VS_HEAD_LO} 不单独淘汰（LIT 口径）：左/右在 "
                f"[{SPAN_LR_LO},{SPAN_LR_HI}] 且纵向门通过；横向加分记 "
                f"{RH_SMALL_EXEMPT_HORIZ_SCORE:.0f}（「少给」的实现口径，未验证）"
            )
        else:
            reasons.append(rh_low_reason)
    cull = bool(reasons)
    return dict(
        cull=cull,
        cull_reasons=reasons,
        rh_small_exempt=rh_exempt,
        rh_small_notes=rh_notes,
        status_if_cull=STATUS_CULL if cull else None,
        notify_blocked=bool(cull and CULL_NO_NOTIFY),
    )



def score_horizontal(c: dict | None = None, peak_ratio_v: float | None = None) -> float:
    """0–30：三段横向跨度。峰距比不参与。返回总分；细分见 score_horizontal_parts。"""
    parts = score_horizontal_parts(c, peak_ratio_v=peak_ratio_v)
    return float(parts.get("total") or 0.0)


def score_horizontal_parts(c: dict | None = None, peak_ratio_v: float | None = None) -> dict:
    """横向细分：左右肩跨度比最多15；左/头与右/头接近最多15。"""
    out = {"lr": 0.0, "vs_head": 0.0, "total": 0.0, "rh_small_exempt": False}
    if not isinstance(c, dict):
        return out
    if c.get("rh_small_exempt"):
        out["rh_small_exempt"] = True
        out["note"] = "右/头<0.25 豁免：横向记 0"
        return out
    lr = _finite(c.get("span_lr"))
    lh = _finite(c.get("span_lh"))
    rh = _finite(c.get("span_rh"))
    if lr is None or not np.isfinite(lr) or lr <= 0:
        sl, sh, sr = (_finite(c.get(k)) for k in ("span_left", "span_head", "span_right"))
        if None not in (sl, sh, sr) and sh and sr:
            lr = sl / sr
            lh = sl / sh
            rh = sr / sh
        else:
            return out
    if lr is None or not np.isfinite(lr) or lr <= 0:
        return out
    # 左右肩跨度比接近 1
    dev = abs(float(lr) - 1.0)
    if dev <= 0.15:
        out["lr"] = 15.0
    elif dev <= 0.30:
        out["lr"] = 10.0
    elif SPAN_LR_LO <= lr <= SPAN_LR_HI:
        out["lr"] = 5.0
    # 左/头 与 右/头 接近
    if lh is not None and rh is not None and np.isfinite(lh) and np.isfinite(rh):
        if (SPAN_VS_HEAD_LO <= lh <= SPAN_VS_HEAD_HI and
                SPAN_VS_HEAD_LO <= rh <= SPAN_VS_HEAD_HI):
            d2 = abs(float(lh) - float(rh))
            if d2 <= 0.15:
                out["vs_head"] = 15.0
            elif d2 <= 0.30:
                out["vs_head"] = 10.0
            else:
                out["vs_head"] = 5.0
    out["total"] = min(float(W_HORIZ), float(out["lr"]) + float(out["vs_head"]))
    return out


def score_vertical(shoulder_bal: float | None, head_rel: float | None,
                   protrusion_ratio: float | None = None) -> float:
    """0–30：纵向价格比例。满分 肩差10 + 凸起10 + 头相对两肩10。"""
    parts = score_vertical_parts(shoulder_bal, head_rel, protrusion_ratio)
    return float(parts.get("total") or 0.0)


def score_vertical_parts(shoulder_bal: float | None, head_rel: float | None,
                         protrusion_ratio: float | None = None) -> dict:
    out = {"shoulder": 0.0, "protrusion": 0.0, "head": 0.0, "total": 0.0}
    if shoulder_bal is not None and np.isfinite(shoulder_bal):
        if shoulder_bal <= 0.20:
            out["shoulder"] = 10.0
        elif shoulder_bal <= 0.35:
            out["shoulder"] = 6.0
        elif shoulder_bal <= 0.50:
            out["shoulder"] = 3.0
        elif shoulder_bal <= SHOULDER_BAL_CULL:
            out["shoulder"] = 1.0
    if protrusion_ratio is not None and np.isfinite(protrusion_ratio):
        if protrusion_ratio >= 0.85:
            out["protrusion"] = 10.0
        elif protrusion_ratio >= 0.70:
            out["protrusion"] = 6.0
        elif protrusion_ratio >= PROTRUSION_RATIO_SOFT:
            out["protrusion"] = 3.0
        elif protrusion_ratio >= PROTRUSION_RATIO_CULL:
            out["protrusion"] = 1.0
    if head_rel is not None and np.isfinite(head_rel):
        d = abs(float(head_rel) - 1.0)
        if d <= 0.25:
            out["head"] = 10.0
        elif d <= 0.45:
            out["head"] = 5.0
        elif float(head_rel) >= HEAD_REL_LO:
            out["head"] = 2.0
    out["total"] = min(
        float(W_VERT),
        float(out["shoulder"]) + float(out["protrusion"]) + float(out["head"]),
    )
    return out


def score_angle(theta, *, side: str = "short") -> float:
    """0–5 整数：颈线夹角。硬门外 0。
    做空：夹角门 [-6.0°, +9.0°]，最好档 [-2.0°, +4.0°] → 5；边缘档 [-6.0°, -5.0°) 或 (8.0°, 9.0°] → 1；其余门内 → 3。
    做多（倒头肩镜像，T-64）：垂直镜像 t -> -t，夹角门 [-9.0°, +6.0°]，最好档 [-4.0°, +2.0°] → 5；边缘档 [-9.0°, -8.0°) 或 (5.0°, 6.0°] → 1；其余门内 → 3。
    """
    t = _finite(theta)
    if t is None:
        return 0.0
    if side == "long":
        t = -t
    if not (ANGLE_LO <= t <= ANGLE_HI):
        return 0.0
    if (0.0 <= t <= 4.0) or abs(t) <= 2.0:
        pts = 5.0
    elif (-6.0 <= t < -5.0) or (8.0 < t <= 9.0):
        pts = 1.0
    else:
        pts = 3.0
    return min(float(W_ANGLE), pts)


def score_neck_shoulder_harmony(c: dict, *, side: str = "short") -> float:
    """0–5：颈线方向与左右肩高低。做空右肩低于左肩 3，有明确倾斜再加 2；倒头肩镜像。"""
    y1, y2 = _finite(c.get("y1")), _finite(c.get("y2"))
    ls, rs = _finite(c.get("ls_px")), _finite(c.get("rs_px"))
    if None in (ls, rs):
        return 0.0
    if side == "long":
        good = rs > ls
    else:
        good = rs < ls
    if not good:
        return 0.0
    pts = float(W_NECK_SH_RS)
    if y1 is not None and y2 is not None and y1 != y2:
        pts += float(W_NECK_SH_TILT)
    return min(float(W_NECK_SH), pts)


def classify_rr_plan(row: dict, *, side: str = "short") -> tuple[str | None, float | None, str | None]:
    """官方回踩盈亏比 → A/B/C 或缺失。不进形态分。A≥2.0；B∈[1.5,2.0)；C∈[1.0,1.5)。<1 仍由门槛过滤。"""
    rr = None
    for k in ("official_rr", "official_plan_rr", "rr_est"):
        rr = _finite(row.get(k))
        if rr is not None:
            break
    if rr is None:
        try:
            entry = float(row.get("official_entry"))
            stop = float(row.get("stop"))
            t1 = float(row["target_1h"] if row.get("target_1h") is not None else row.get("tp1"))
            if side == "long":
                if stop < entry < t1:
                    rr = (t1 - entry) / (entry - stop)
            else:
                if stop > entry > t1:
                    rr = (entry - t1) / (stop - entry)
            rr = float(rr) if rr is not None and np.isfinite(rr) else None
        except (TypeError, ValueError, ZeroDivisionError):
            rr = None
    if rr is None:
        return None, None, "盈亏比缺失"
    if rr < 1.0:
        return None, rr, None  # 门槛过滤；不另设一类
    if rr < 1.5:
        return "C", rr, None
    if rr < 2.0:
        return "B", rr, None
    return "A", rr, None


def score_rr_plan(row: dict, *, side: str = "short") -> tuple[float, str | None]:
    """兼容旧接口：盈亏比不再打分，恒返回 0；缺失时仍标明。"""
    tier, _rr, miss = classify_rr_plan(row, side=side)
    return 0.0, miss


def classify_htf_state(row: dict, *, side: str = "short") -> tuple[str | None, str | None]:
    """高周期 A/B/C 或缺失。做空：A 空头排列，B 横盘，C 上涨趋势没变；倒头肩反过来。不进分。"""
    state = str(row.get("htf_align_state") or "")
    if (not state) or state in ("数据缺失", "缺失"):
        # 候选修法：行上高周期被清空/未带上时，用候选补齐键（htf_board_fill_candidate 只读重算）
        filled = str(row.get("htf_board_state_filled") or "")
        if filled:
            state = filled
    sideways = bool(
        row.get("sideways_range_hs") or row.get("is_sideways_hs")
        or row.get("sideways_hs_tag")
        or str(row.get("trend_context") or "") in ("range", "sideways", "横盘")
    )
    missing = (not state) or state in ("数据缺失", "缺失") or (
        row.get("htf_align_score") is None and not state and not sideways
    )
    if side == "long":
        if state == "多头排列":
            return "A", None
        if sideways or state in ("横盘",):
            return "B", None
        if state in ("空头排列", "均线缠绕"):
            return "C", None
        if missing or state == "数据缺失":
            return None, "高周期缺失"
        return "C", None
    if state == "空头排列":
        return "A", None
    if sideways or state in ("横盘",):
        return "B", None
    if state in ("多头排列", "均线缠绕"):
        return "C", None
    if missing or state == "数据缺失":
        return None, "高周期缺失"
    return "C", None


def score_htf_state(row: dict, *, side: str = "short") -> tuple[float, str | None]:
    """兼容旧接口：高周期不再打分，恒返回 0；缺失时仍标明。"""
    _tier, miss = classify_htf_state(row, side=side)
    return 0.0, miss


def _candle_kind(name: str) -> str:
    """Classify CN label: bull_rev / bear_rev / bull_cont / bear_cont / neutral / other."""
    if not name:
        return "other"
    n = str(name)
    neutrals = ("十字星", "纺锤线", "风高浪大线", "长腿十字", "黄包车夫", "蜻蜓十字", "墓碑十字", "十字星线")
    if any(x == n or n.endswith(x) for x in neutrals) or n in neutrals:
        # signed 十字星线 can be 看涨/看跌 — those are not neutral
        if n.startswith("看涨") or n.startswith("看跌"):
            pass
        else:
            return "neutral"
    bull_rev = (
        "启明星", "十字启明星", "看涨吞没", "刺透", "锤子线", "倒锤子", "镊底", "红三兵",
        "看涨弃婴", "三内部上涨", "三外部上涨", "家鸽", "相同低价", "梯底", "探水竿",
        "南方三星", "奇特三河床", "条形三明治", "藏婴吞没", "铺垫",
    )
    bear_rev = (
        "黄昏星", "十字黄昏星", "乌云盖顶", "看跌吞没", "射击之星", "上吊线", "镊顶",
        "三只乌鸦", "相同三乌鸦", "看跌弃婴", "三内部下跌", "三外部下跌", "双鸦",
        "向上跳空双鸦", "大敌当前", "停顿形态",
    )
    bear_cont = (
        "下降三法", "向下跳空三法", "向下跳空并列阴阳线", "颈内线", "颈上线", "插入线",
        "看跌分离线", "看跌长线", "看跌光头光脚", "看跌收盘光头光脚", "看跌捉腰带线",
        "看跌短线",
    )
    bull_cont = (
        "上升三法", "向上跳空三法", "向上跳空并列阴阳线", "跳空并列阳线",
        "看涨分离线", "看涨长线", "看涨光头光脚", "看涨收盘光头光脚", "看涨捉腰带线",
        "看涨短线",
    )
    if n.startswith("看涨") and any(n.endswith(x) or x in n for x in ("吞没", "孕线", "弃婴", "反冲", "三线打击", "陷阱", "三星")):
        return "bull_rev"
    if n.startswith("看跌") and any(n.endswith(x) or x in n for x in ("吞没", "孕线", "弃婴", "反冲", "三线打击", "陷阱", "三星")):
        return "bear_rev"
    for x in bull_rev:
        if x in n:
            return "bull_rev"
    for x in bear_rev:
        if x in n:
            return "bear_rev"
    for x in bear_cont:
        if x in n:
            return "bear_cont"
    for x in bull_cont:
        if x in n:
            return "bull_cont"
    if n.startswith("看涨"):
        return "bull_rev"
    if n.startswith("看跌"):
        return "bear_rev"
    return "other"


def _qualifies_for_key_pos(pos: str, kind: str, *, side: str) -> bool:
    """Whether a candle kind earns the position's points (HS short / IHS mirror)."""
    # 回攻 / 回攻失败：无已定识别 → 永不由本函数给分
    if pos in ("retest", "retest_fail"):
        return False
    if kind in ("neutral", "other"):
        return False
    if side == "long":
        # 倒头肩镜像
        if pos == "p0":
            return kind in ("bear_rev",)  # 起点是起跌高点：看跌反转
        if pos in ("L", "H", "R"):
            return kind in ("bull_rev",)  # 谷：看涨反转
        if pos in ("lt", "rt"):
            return kind in ("bull_cont", "bull_rev")  # 颈峰：看涨延续或看涨
        if pos == "break_i":
            return kind in ("bull_rev", "bull_cont")
        return False
    # 头肩顶
    if pos == "p0":
        return kind in ("bull_rev",)  # 看涨反转；「看涨启动」待定不加
    if pos in ("L", "H", "R"):
        return kind in ("bear_rev",)
    if pos in ("lt", "rt"):
        # 看涨反转不加；看跌延续或看跌形态才加
        return kind in ("bear_cont", "bear_rev")
    if pos == "break_i":
        # 看跌形态；十字/纺锤等犹豫不加（neutral 已排除）
        return kind in ("bear_rev", "bear_cont")
    return False


def score_key_candles(row: dict, df=None, *, side: str = "short") -> tuple[float, dict]:
    """0–22：关键点 K 线。只用精确口径主标签（不含 soft_gap）。同一位置只计一次满分。"""
    detail = {
        "pending": list(PENDING_SCORE_ITEMS),
        "positions": {},
        "note": "主标签精确口径；soft_gap 不参与加分；中性只标注不加分；单根极端本身不加分",
    }
    # 回攻两项待定 → 0
    detail["positions"]["retest"] = {"pts": 0.0, "cap": KEY_CANDLE_CAPS["retest"], "why": "回攻识别待定"}
    detail["positions"]["retest_fail"] = {"pts": 0.0, "cap": KEY_CANDLE_CAPS["retest_fail"], "why": "回攻失败识别待定"}

    labels = row.get("candle_pattern_labels") if isinstance(row.get("candle_pattern_labels"), dict) else {}
    # If missing and df present, annotate exact-only (require talib)
    if df is not None and not labels:
        try:
            import candle_pattern_labels as CPL
            CPL.annotate_row_candle_patterns(row, df)
            labels = row.get("candle_pattern_labels") or {}
        except Exception as e:
            detail["candle_annotate_error"] = f"{type(e).__name__}: {e}"
            labels = {}

    total = 0.0
    for pos, cap in KEY_CANDLE_CAPS.items():
        if pos in ("retest", "retest_fail"):
            continue
        lab = labels.get(pos) or ""
        names = [x for x in str(lab).split("、") if x]
        earned = 0.0
        used = None
        for name in names:
            kind = _candle_kind(name)
            if _qualifies_for_key_pos(pos, kind, side=side):
                earned = float(cap)
                used = {"name": name, "kind": kind}
                break
        detail["positions"][pos] = {
            "pts": earned, "cap": float(cap), "labels": names, "used": used,
        }
        total += earned
    # soft_gap must not contribute — explicitly ignore candle_pattern_soft_gap
    detail["soft_gap_ignored"] = True
    return min(float(W_KEY_CANDLE), total), detail


def score_rs_clear(rs_clear_proxy: float | None) -> float:
    """兼容旧引用，恒 0。"""
    return 0.0


def _flag_bonus(row: dict, keys: tuple, cap: float) -> tuple[float, str | None]:
    for k in keys:
        if k not in row or row.get(k) is None:
            continue
        v = row.get(k)
        if isinstance(v, bool):
            return (float(cap) if v else 0.0), k
        f = _finite(v)
        if f is not None:
            return max(0.0, min(float(cap), f)), k
    return 0.0, None


def score_break_vp_bonus(row: dict) -> tuple[float, str | None]:
    """t509：破颈量并入量能 14 分；本项形态侧取消。"""
    return 0.0, None


def score_retest_bonus(row: dict) -> tuple[float, str | None]:
    """t509：回攻改关键点 K；无已定识别 → 0。"""
    return 0.0, None


def score_start_end_bonus(row: dict) -> tuple[float, str | None]:
    return 0.0, None


def score_candle_structure_bonus(row: dict) -> float:
    """t509：并入关键点 K；本项取消。"""
    return 0.0


def _adv_of(row: dict) -> dict:
    adv = row.get("volume_score_adv")
    return adv if isinstance(adv, dict) else {}


def score_volume_block(row: dict, *, passed: bool, df=None, side: str = "short") -> tuple[float, dict]:
    """量能 100：段间50 + 段内红绿30 + 破颈量20。不满足记 0；反扑未结束记 0。"""
    detail = {"inter": {}, "intra": {}, "break": {}, "pending": []}
    if not passed:
        return 0.0, {**detail, "note": "未过门不计分"}
    adv = _adv_of(row)
    comps = (adv.get("comparisons") if adv else None) or {}

    # ---- 段间 50（头肩顶口径；倒头肩用已有 adv 镜像字段，仍按比较布尔）----
    inter_pts = 0.0

    def _leg(key_row, key_adv, *alts):
        for k in (key_row, key_adv, *alts):
            if k is None:
                continue
            if isinstance(k, str):
                v = row.get(k)
                if v is None and adv:
                    v = adv.get(k)
            else:
                v = k
            f = _finite(v)
            if f is not None:
                return f
        return None

    vl = _leg("volume_advance_vl", "vl")
    vh = _leg("volume_advance_vh", "vh")
    vr = _leg("volume_advance_vr", "vr")
    vhd = _leg("volume_advance_vhd", "vhd")
    vrd = _leg("volume_vrd", "vrd")

    # 头部上涨量 < 左肩上涨量 → 15
    p = 0.0
    if vl is not None and vh is not None:
        p = float(W_VOL_INTER_HEAD_LS) if vh < vl else 0.0
    elif (comps.get("row1") or {}).get("bonus") is True:
        p = float(W_VOL_INTER_HEAD_LS)
    elif (comps.get("row1") or {}).get("bonus") is False:
        p = 0.0
    detail["inter"]["head_up_lt_ls_up"] = p
    inter_pts += p

    # 右肩上涨量 < 头部上涨量 → 15
    p = 0.0
    if vh is not None and vr is not None:
        p = float(W_VOL_INTER_RS_HEAD) if vr < vh else 0.0
    elif (comps.get("row2") or {}).get("decay") is True:
        p = float(W_VOL_INTER_RS_HEAD)
    elif (comps.get("row2") or {}).get("decay") is False:
        p = 0.0
    detail["inter"]["rs_up_lt_head_up"] = p
    inter_pts += p

    # 右肩下跌量 > 头部下跌量 → 10
    p = 0.0
    if vrd is not None and vhd is not None:
        p = float(W_VOL_INTER_RS_DN) if vrd > vhd else 0.0
    elif (comps.get("row3") or {}).get("bonus") is True:
        p = float(W_VOL_INTER_RS_DN)
    elif (comps.get("row3") or {}).get("bonus") is False:
        p = 0.0
    detail["inter"]["rs_dn_gt_head_dn"] = p
    inter_pts += p

    # 完整第一波反扑量 < 右肩上涨量 → 5；未结束 0
    reb_status = adv.get("reb_status") if adv else None
    vreb = _finite(adv.get("vreb")) if adv and reb_status == "confirmed" else None
    p = 0.0
    if reb_status == "confirmed" and vreb is not None and vr is not None:
        p = float(W_VOL_INTER_REB) if vreb < vr else 0.0
    else:
        r4v = str((comps.get("row4") or {}).get("verdict") or "")
        if "更健康" in r4v:
            p = float(W_VOL_INTER_REB)
        elif "危险" in r4v or "不小于" in r4v:
            p = 0.0
        else:
            p = 0.0  # 未结束
            detail["inter"]["reb_unfinished"] = True
    detail["inter"]["reb_lt_rs_up"] = p
    inter_pts += p

    # 反扑后下降均量 > 反扑上涨均量 且 > 右肩下跌均量 → 5；未结束 0
    row5 = comps.get("row5") or {}
    p = 0.0
    if row5.get("unfinished") is False and row5.get("bonus") is True:
        p = float(W_VOL_INTER_REB_DN)
    elif row5.get("unfinished") is False and row5.get("bonus") is False:
        p = 0.0
    else:
        dn_status = adv.get("reb_dn_status") if adv else None
        bar_dn = _finite(adv.get("vreb_dn_mean")) if adv and dn_status == "confirmed" else None
        bar_reb = _finite(adv.get("vreb_mean")) if adv and reb_status == "confirmed" else None
        vrd_mean = _finite(adv.get("vrd_mean")) if adv else None
        if None not in (bar_dn, bar_reb) and vrd_mean is not None:
            p = float(W_VOL_INTER_REB_DN) if (bar_dn > bar_reb and bar_dn > vrd_mean) else 0.0
        else:
            p = 0.0
            detail["inter"]["reb_dn_unfinished"] = True
    detail["inter"]["reb_dn_avg"] = p
    inter_pts += p
    inter_pts = min(float(W_VOL_INTER), inter_pts)

    # ---- 段内红绿 30，每段 5 ----
    intra_pts = 0.0
    intra = row.get("intra_leg_legs") if isinstance(row.get("intra_leg_legs"), dict) else None
    if intra is None and isinstance(row.get("intra_leg_pattern"), str):
        # four_layer / intra_leg attach sometimes nests differently
        pass
    # Prefer evaluate result already on row
    if isinstance(row.get("intra_leg_legs"), dict):
        legs = row["intra_leg_legs"]
    elif isinstance((row.get("four_layer_volume_items") or {}), dict):
        legs = None
    else:
        legs = None
    if legs is None and df is not None:
        try:
            import intra_leg_green_red as IL
            import volume_score_annotate as VSA
            adv2 = adv or VSA.preferred_adv(VSA.volumes_for_row(df, row))
            if isinstance(adv2, dict) and adv2:
                segs = IL.short_segments_from_adv(adv2) if side != "long" else None
                if side == "long":
                    # IHS segments helper if present
                    segs = getattr(IL, "ihs_segments_from_adv", lambda a: None)(adv2)
                if segs:
                    pat = IL.PATTERN_IHS if side == "long" else IL.PATTERN_SHORT
                    ev = IL.evaluate_intra_leg(df, segs, pattern=pat)
                    legs = (ev or {}).get("intra_leg_legs")
                    if ev:
                        row.setdefault("intra_leg_legs", legs)
        except Exception as e:
            detail["intra"]["error"] = f"{type(e).__name__}: {e}"
            legs = None
    leg_order = ("左肩↑", "头↑", "右肩↑", "左肩↓", "头↓", "右肩↓")
    if isinstance(legs, dict):
        for leg in leg_order:
            lg = legs.get(leg) or {}
            model = lg.get("model")
            pts = float(W_VOL_INTRA_LEG) if model is True else 0.0
            # 一侧无根 → 0
            if lg.get("relation") == "一侧无根" or model is None:
                pts = 0.0
            detail["intra"][leg] = pts
            intra_pts += pts
    else:
        # Fallback: four_layer intra items already 0/1
        items = row.get("four_layer_volume_items") or {}
        if isinstance(items, dict):
            for leg in leg_order:
                v = items.get(f"intra:{leg}")
                pts = float(W_VOL_INTRA_LEG) if v == 1 or v is True else 0.0
                detail["intra"][leg] = pts
                intra_pts += pts
        else:
            detail["intra"]["missing"] = True
    intra_pts = min(float(W_VOL_INTRA), intra_pts)

    # ---- 破颈量 20：破颈棒 > 前20根已收盘成交量中位数 ----
    break_pts = 0.0
    break_note = None
    bi = row.get("break_i")
    if bi is None and adv:
        bi = adv.get("break_i")
    forming = bool(row.get("intrabar_touch") or row.get("status") == "盘中触线·未收盘"
                   or row.get("forming_bar") or row.get("break_bar_unclosed"))
    if forming and row.get("break_bar_closed") is not True:
        break_pts = 0.0
        break_note = "破颈棒未收盘"
    elif df is not None and bi is not None and "volume" in getattr(df, "columns", []):
        try:
            bi = int(bi)
            vol = df["volume"].to_numpy(dtype=float)
            if 0 <= bi < len(vol):
                # 前 20 根已收盘：bi-20 .. bi-1
                lo = max(0, bi - 20)
                prev = vol[lo:bi]
                prev = prev[np.isfinite(prev)]
                cur = float(vol[bi]) if np.isfinite(vol[bi]) else None
                if cur is not None and len(prev):
                    med = float(np.median(prev))
                    break_pts = float(W_VOL_BREAK) if cur > med else 0.0
                    detail["break"]["vol"] = cur
                    detail["break"]["median20"] = med
                else:
                    break_note = "破颈量缺失"
            else:
                break_note = "破颈量缺失"
        except Exception as e:
            break_note = f"破颈量错误:{type(e).__name__}"
    else:
        # Fallback to existing break_vol_ok (vs 1.5×ma20) only as weak proxy → still 0 if unknown
        if row.get("break_vol_ok") is True:
            # Not the same as median rule; do not invent — mark pending-ish
            break_pts = 0.0
            break_note = "无df按中位数核验，break_vol_ok不作满分替代"
            detail["pending"].append("破颈量中位数需df")
        else:
            break_note = "破颈量缺失"
    detail["break"]["pts"] = break_pts
    detail["break"]["note"] = break_note
    total = min(100.0, inter_pts + intra_pts + break_pts)
    detail["inter_pts"] = inter_pts
    detail["intra_pts"] = intra_pts
    detail["break_pts"] = break_pts
    return total, detail


def _pivot_peaks(df, L, H, R, *, side: str = "short"):
    """RSI14 / MACD hist peaks within ±2 of pivots. Price at pivot high (short) or low (long)."""
    n = len(df)
    out = {}
    rsi = df["rsi"].to_numpy(dtype=float) if "rsi" in df.columns else None
    hist = df["macd_hist"].to_numpy(dtype=float) if "macd_hist" in df.columns else None
    pxcol = "low" if side == "long" else "high"
    px = df[pxcol].to_numpy(dtype=float) if pxcol in df.columns else None

    # Spec: 枢轴 ±2 根取峰值（与现网 MOM_WIN=2 一致，取窗口 max）
    def ind_peak(arr, p):
        if arr is None or p is None:
            return None
        p = int(p)
        seg = arr[max(0, p - 2): min(n, p + 3)]
        seg = seg[np.isfinite(seg)]
        return float(seg.max()) if len(seg) else None

    for name, idx in (("LS", L), ("H", H), ("RS", R)):
        if idx is None:
            out[name] = {}
            continue
        i = int(idx)
        out[name] = {
            "i": i,
            "price": float(px[i]) if px is not None and 0 <= i < n and np.isfinite(px[i]) else None,
            "rsi": ind_peak(rsi, i),
            "hist": ind_peak(hist, i),
        }
    return out


def score_indicator_block(row: dict, df=None, *, side: str = "short", passed: bool = True) -> tuple[float, dict]:
    """RSI 50 + MACD 50。倒头肩镜像。强弱分界：头侧10、右肩5、破颈5。"""
    detail = {"rsi": {}, "macd": {}, "warn": []}
    if not passed:
        return 0.0, {**detail, "note": "未过门不计分"}
    L, H, R = row.get("L"), row.get("H"), row.get("R")
    piv = None
    if df is not None and None not in (L, H, R):
        try:
            # ensure indicators
            work = df
            if "rsi" not in df.columns or "macd_hist" not in df.columns:
                from hs_backtest import add_indicators
                work = add_indicators(df.copy())
            piv = _pivot_peaks(work, L, H, R, side=side)
        except Exception as e:
            detail["error"] = f"{type(e).__name__}: {e}"
    if piv is None:
        conf = row.get("_pivot_conf") if isinstance(row.get("_pivot_conf"), dict) else {}
        pivots = (conf.get("pivots") or {}) if conf else {}
        if pivots:
            piv = {}
            for k in ("LS", "H", "RS"):
                p = pivots.get(k) or {}
                piv[k] = {"price": _finite(p.get("price")), "rsi": _finite(p.get("rsi")), "hist": _finite(p.get("hist"))}

    def one_side(ind_key: str, zero_level: float) -> tuple[float, dict]:
        d = {}
        if not piv or any(not piv.get(k) for k in ("LS", "H", "RS")):
            return 0.0, {"missing": True}
        ls_i = _finite((piv["LS"] or {}).get(ind_key))
        h_i = _finite((piv["H"] or {}).get(ind_key))
        rs_i = _finite((piv["RS"] or {}).get(ind_key))
        ls_px = _finite((piv["LS"] or {}).get("price"))
        h_px = _finite((piv["H"] or {}).get("price"))
        rs_px = _finite((piv["RS"] or {}).get("price"))
        if None in (ls_i, h_i, rs_i, ls_px, h_px):
            return 0.0, {"missing": True}

        pts = 0.0
        if side == "long":
            # 底背离：价更低、指标更高
            price_new_low = h_px < ls_px
            if price_new_low and h_i > ls_i:
                pts += 15.0
                d["head_vs_ls_div"] = 15.0
            else:
                d["head_vs_ls_div"] = 0.0
            # 右肩对头部不出现反向背离：反向=右肩价高于头但指标更低
            # 镜像：右肩价高于头部，但指标低于头部 → 反向；右肩指标不低于头部给 15
            # Spec short: 反向背离指右肩价格低于头部，但 RSI 高于头部。右肩 RSI 不高于头部即给 15。
            # Long mirror: 右肩价格高于头部，但 RSI 低于头部 → 反向 → 0；右肩 RSI 不低于头部 → 15
            if rs_i is None:
                d["rs_no_reverse_div"] = 0.0
            else:
                # 镜像：右肩指标不低于头部 → 15；更低 → 0（危险提醒）
                if rs_i < h_i:
                    d["rs_no_reverse_div"] = 0.0
                    detail["warn"].append(f"{ind_key}右肩反向/弱于头部危险")
                else:
                    pts += 15.0
                    d["rs_no_reverse_div"] = 15.0
            # 零轴/50：头在下方 10；右肩高于头 5；破颈时落到上方 5
            if h_i < zero_level:
                pts += float(W_IND_HEAD_SIDE)
                d["head_side_zero"] = float(W_IND_HEAD_SIDE)
            else:
                d["head_side_zero"] = 0.0
            if rs_i is not None and rs_i > h_i:
                pts += float(W_IND_RS_VS_HEAD)
                d["rs_vs_head_zero"] = float(W_IND_RS_VS_HEAD)
            else:
                d["rs_vs_head_zero"] = 0.0
            # 破颈
            brk_pts, brk_note = _break_ind_pts(row, df, ind_key, zero_level, side=side)
            d["break_cross"] = brk_pts
            if brk_note:
                d["break_note"] = brk_note
            pts += brk_pts
        else:
            # 头肩顶
            price_new_high = h_px > ls_px
            if price_new_high and h_i < ls_i:
                pts += 15.0
                d["head_vs_ls_div"] = 15.0
            else:
                d["head_vs_ls_div"] = 0.0
            if rs_i is None:
                d["rs_no_reverse_div"] = 0.0
            else:
                # 反向：右肩价低于头但 RSI 高于头 → 0；右肩 RSI 不高于头 → 15
                reverse = (rs_px is not None and rs_px < h_px and rs_i > h_i)
                if rs_i > h_i:
                    d["rs_no_reverse_div"] = 0.0
                    detail["warn"].append(f"{ind_key}右肩反向/强于头部危险")
                else:
                    pts += 15.0
                    d["rs_no_reverse_div"] = 15.0
                if reverse:
                    detail["warn"].append(f"{ind_key}右肩反向背离危险")
            if h_i > zero_level:
                pts += float(W_IND_HEAD_SIDE)
                d["head_side_zero"] = float(W_IND_HEAD_SIDE)
            else:
                d["head_side_zero"] = 0.0
            if rs_i is not None and rs_i < h_i:
                pts += float(W_IND_RS_VS_HEAD)
                d["rs_vs_head_zero"] = float(W_IND_RS_VS_HEAD)
            else:
                d["rs_vs_head_zero"] = 0.0
            brk_pts, brk_note = _break_ind_pts(row, df, ind_key, zero_level, side=side)
            d["break_cross"] = brk_pts
            if brk_note:
                d["break_note"] = brk_note
            pts += brk_pts
        return min(50.0, pts), d

    rsi_pts, rsi_d = one_side("rsi", 50.0)
    macd_pts, macd_d = one_side("hist", 0.0)
    detail["rsi"] = rsi_d
    detail["macd"] = macd_d
    detail["rsi_pts"] = rsi_pts
    detail["macd_pts"] = macd_pts
    return min(100.0, rsi_pts + macd_pts), detail


def _break_ind_pts(row, df, ind_key, zero_level, *, side: str) -> tuple[float, str | None]:
    """破颈时指标跨过强弱分界：短 RSI<50 / hist<0；多镜像。未收盘 0。"""
    if bool(row.get("intrabar_touch") or row.get("status") == "盘中触线·未收盘"
            or row.get("forming_bar") or row.get("break_bar_unclosed")) and row.get("break_bar_closed") is not True:
        return 0.0, "破颈棒未收盘"
    bi = row.get("break_i")
    adv = _adv_of(row)
    if bi is None:
        bi = adv.get("break_i")
    if df is None or bi is None:
        return 0.0, "破颈指标缺失"
    try:
        bi = int(bi)
        col = "rsi" if ind_key == "rsi" else "macd_hist"
        work = df
        if col not in df.columns:
            from hs_backtest import add_indicators
            work = add_indicators(df.copy())
        if col not in work.columns or not (0 <= bi < len(work)):
            return 0.0, "破颈指标缺失"
        v = _finite(work[col].iloc[bi])
        if v is None:
            return 0.0, "破颈指标缺失"
        if side == "long":
            ok = v > zero_level
        else:
            ok = v < zero_level
        return (float(W_IND_BREAK) if ok else 0.0), None
    except Exception as e:
        return 0.0, f"破颈指标错误:{type(e).__name__}"


IND_DETAIL_KEYS = (
    ("head_vs_ls_div", 15),
    ("rs_no_reverse_div", 15),
    ("head_side_zero", 10),
    ("rs_vs_head_zero", 5),
    ("break_cross", 5),
)


def indicator_detail_board_lines(ind_detail: dict | None, *, side: str = "short") -> list[str]:
    """分数板 RSI / MACD 细分（各五项）。分数直接取 score_indicator_block 的 detail["rsi"] / detail["macd"]，不另算。
    标签短写；倒头肩用镜像说法。指标缺失时各项标「—」。只标注。"""
    ind_detail = ind_detail if isinstance(ind_detail, dict) else {}
    if side == "long":
        labs = {
            "rsi": ("头对左肩底背离", "右肩无反向背离", "头部RSI在50下", "右肩RSI高于头", "破颈RSI上50"),
            "macd": ("头对左肩底背离", "右肩无反向背离", "头部柱在零轴下", "右肩柱高于头", "破颈柱上零轴"),
        }
    else:
        labs = {
            "rsi": ("头对左肩背离", "右肩无反向背离", "头部RSI在50上", "右肩RSI低于头", "破颈RSI落50下"),
            "macd": ("头对左肩背离", "右肩无反向背离", "头部柱在零轴上", "右肩柱低于头", "破颈柱落零下"),
        }
    out: list[str] = []
    for key, title, cap_total in (("rsi", "RSI细分", W_RSI), ("macd", "MACD细分", W_MACD)):
        d = ind_detail.get(key) if isinstance(ind_detail.get(key), dict) else {}
        missing = (not d) or bool(d.get("missing"))
        pts_total = ind_detail.get(f"{key}_pts")
        head = f"{title} " + ("—/" if missing or pts_total is None else f"{float(pts_total):.0f}/") + str(cap_total)
        out.append(head)
        for (k, cap), lab in zip(IND_DETAIL_KEYS, labs[key]):
            if missing or d.get(k) is None:
                out.append(f"  {lab} —/{cap}")
            else:
                out.append(f"  {lab} {float(d.get(k)):.0f}/{cap}")
    return out


def score_100(row: dict, preferred: dict, *, df=None, side: str = "short",
              passed: bool | None = None) -> dict:
    """t513：形态/100、量能/100、RSI/50、MACD/50 分开显示；盈亏比/高周期 A/B/C 不进分。"""
    if passed is None:
        passed = not bool(row.get("pattern_cull"))
    if not passed:
        line1 = format_separated_score_line(0, 0, 0, 0)
        line2 = "盈亏比 —　高周期 —"
        line3 = "未过门不计分"
        one = f"{line1}｜{line2}｜{line3}"
        return dict(
            score100_total=None,
            score100_pattern=0.0,
            score100_pass_base=0.0,
            score100_horizontal=0.0,
            score100_horizontal_lr=0.0,
            score100_horizontal_vs_head=0.0,
            score100_vertical=0.0,
            score100_vertical_shoulder=0.0,
            score100_vertical_protrusion=0.0,
            score100_vertical_head=0.0,
            score100_rr=0.0,
            score100_rr_tier=None,
            score100_rr_value=None,
            score100_angle=0.0,
            score100_neck_shoulder=0.0,
            score100_neck=0.0,
            score100_htf=0.0,
            score100_htf_tier=None,
            score100_key_candle=0.0,
            score100_break_vp=0.0,
            score100_retest=0.0,
            score100_start_end=0.0,
            score100_candle=0.0,
            score100_rs_clear=0.0,
            score100_volume=0.0,
            score100_indicator=0.0,
            score100_rsi=0.0,
            score100_macd=0.0,
            score100_passed=False,
            score100_span_label=(preferred or {}).get("span_label") or "—",
            score100_pending=list(PENDING_SCORE_ITEMS),
            score100_summary_line=one,
            score100_summary_lines=[line1, line2, line3],
            score100_board_lines=[line1, line2, line3],
            score100_weights={
                "pattern": W_PATTERN, "horizontal": W_HORIZ, "vertical": W_VERT,
                "rr": W_RR, "neck": W_NECK, "angle": W_ANGLE, "neck_shoulder": W_NECK_SH,
                "htf": W_HTF, "key_candle": W_KEY_CANDLE,
                "volume": W_VOLUME, "indicator": W_INDIC, "pass_base": 0,
            },
        )

    h_parts = score_horizontal_parts(preferred)
    rh_exempt = bool(cull_decision(preferred, side=side).get("rh_small_exempt"))
    if rh_exempt:
        h_parts = {"lr": 0.0, "vs_head": 0.0, "total": float(RH_SMALL_EXEMPT_HORIZ_SCORE),
                   "rh_small_exempt": True, "note": "右/头<0.25 豁免：横向记 0"}
    h = float(h_parts.get("total") or 0.0)
    v_parts = score_vertical_parts(
        preferred.get("shoulder_bal"), preferred.get("head_rel"),
        preferred.get("protrusion_ratio"),
    )
    v = float(v_parts.get("total") or 0.0)
    rr_tier, rr_val, rr_miss = classify_rr_plan(row, side=side)
    a = score_angle(row.get("neck_standard_angle_deg"), side=side)
    ns = score_neck_shoulder_harmony(preferred, side=side)
    neck = min(float(W_NECK), a + ns)
    htf_tier, htf_miss = classify_htf_state(row, side=side)
    kc_pts, kc_detail = score_key_candles(row, df, side=side)
    # 形态分不含盈亏比/高周期
    pattern = min(float(W_PATTERN), h + v + neck + kc_pts)

    vol, vol_detail = score_volume_block(row, passed=True, df=df, side=side)
    indic, ind_detail = score_indicator_block(row, df, side=side, passed=True)
    rsi_pts = float(ind_detail.get("rsi_pts") or 0.0)
    macd_pts = float(ind_detail.get("macd_pts") or 0.0)

    span_lab = preferred.get("span_label") or preferred.get("span_ratio_label") or "—"
    miss_bits = []
    if rr_miss:
        miss_bits.append(rr_miss)
    if htf_miss:
        miss_bits.append(htf_miss)
    miss_txt = ("；" + "；".join(miss_bits)) if miss_bits else ""

    # 三栋 2026-12-19 09:57：盈亏比一律显示具体数值（两位小数），不再写 A/B/C/D；无有效数值显示 —。
    # score100_rr_tier 内部字段保留，仅改展示。
    try:
        rr_lab = f"{float(rr_val):.2f}" if rr_val is not None and np.isfinite(float(rr_val)) else "—"
    except (TypeError, ValueError):
        rr_lab = "—"
    # t516/t543：做空写支持做空/不支持/缺失；做多写支持做多/不支持/缺失；不再回退 A/B/C
    htf_sup = row.get("htf_short_support") if isinstance(row, dict) else None
    htf_long = row.get("htf_long_support") if isinstance(row, dict) else None
    if side == "short":
        if isinstance(htf_sup, dict) and htf_sup:
            if htf_sup.get("supports_short"):
                htf_lab = "支持做空"
            elif not htf_sup.get("evaluated"):
                htf_lab = "缺失"
            else:
                htf_lab = "不支持"
        else:
            # 做空行没有 htf_short_support：记缺失，禁止回退 A/B/C
            htf_lab = "缺失"
    else:
        if isinstance(htf_long, dict) and htf_long:
            if htf_long.get("supports_long"):
                htf_lab = "支持做多"
            elif not htf_long.get("evaluated"):
                htf_lab = "缺失"
            else:
                htf_lab = "不支持"
        else:
            htf_lab = "缺失"

    inter_pts = float(vol_detail.get("inter_pts") or 0.0)
    intra_pts = float(vol_detail.get("intra_pts") or 0.0)
    break_pts = float(vol_detail.get("break_pts") or 0.0)

    # 图面分数板：一眼总分 + ABC + 细分分行（右侧独立空白区）
    line1 = format_separated_score_line(pattern, vol, rsi_pts, macd_pts)
    line2 = f"盈亏比 {rr_lab}　高周期 {htf_lab}"
    brk_note = vol_detail.get('break', {}).get('note')
    board = [
        line1,
        line2,
        "形态细分",
        f"横向 {h:.0f}/{W_HORIZ}",
        f"  左右肩比 {float(h_parts.get('lr') or 0.0):.0f}/{W_HORIZ_LR}",
        f"  对头 {float(h_parts.get('vs_head') or 0.0):.0f}/{W_HORIZ_VS_HEAD}",
        f"纵向 {v:.0f}/{W_VERT}",
        f"  肩差 {float(v_parts.get('shoulder') or 0.0):.0f}/{W_VERT_SHOULDER}",
        f"  凸起 {float(v_parts.get('protrusion') or 0.0):.0f}/{W_VERT_PROTRUSION}",
        f"  头 {float(v_parts.get('head') or 0.0):.0f}/{W_VERT_HEAD}",
        f"颈线 {neck:.0f}/{W_NECK}",
        f"  夹角 {a:.0f}/{W_ANGLE} · 肩高低 {ns:.0f}/{W_NECK_SH}",
        f"关键K {kc_pts:.0f}/{W_KEY_CANDLE}",
        "量能细分",
        f"  段间 {inter_pts:.0f}/{W_VOL_INTER}",
        f"  段内 {intra_pts:.0f}/{W_VOL_INTRA}",
        f"  破颈 {break_pts:.0f}/{W_VOL_BREAK}" + (f"（{brk_note}）" if brk_note else ""),
    ]
    # 右侧分数板补 RSI / MACD 细分（取 score_indicator_block 已算好的分项）
    board.extend(indicator_detail_board_lines(ind_detail, side=side))
    if rh_exempt:
        board.insert(6, "  右/头<0.25 豁免：横向记 0")
    if miss_bits:
        board.append("；".join(miss_bits))
    one_line = f"{line1}｜{line2}｜跨度 {span_lab}{miss_txt}"
    total_sum = round(pattern + vol + rsi_pts + macd_pts, 1)

    return dict(
        score100_total=total_sum,
        score100_pattern=round(pattern, 1),
        score100_pass_base=0.0,
        score100_horizontal=round(h, 1),
        score100_horizontal_lr=round(float(h_parts.get("lr") or 0.0), 1),
        score100_horizontal_vs_head=round(float(h_parts.get("vs_head") or 0.0), 1),
        score100_rh_small_exempt=rh_exempt,
        score100_rh_small_note=(
            "右/头<0.25 豁免不淘汰：横向加分记 0（「少给」的实现口径，未验证）" if rh_exempt else None
        ),
        score100_vertical=round(v, 1),
        score100_vertical_shoulder=round(float(v_parts.get("shoulder") or 0.0), 1),
        score100_vertical_protrusion=round(float(v_parts.get("protrusion") or 0.0), 1),
        score100_vertical_head=round(float(v_parts.get("head") or 0.0), 1),
        score100_rr=0.0,
        score100_rr_tier=rr_tier,
        score100_rr_value=rr_val,
        score100_rr_missing=rr_miss,
        score100_angle=round(a, 1),
        score100_neck_shoulder=round(ns, 1),
        score100_neck=round(neck, 1),
        score100_htf=0.0,
        score100_htf_tier=htf_tier,
        score100_htf_missing=htf_miss,
        score100_key_candle=round(kc_pts, 1),
        score100_key_candle_detail=kc_detail,
        score100_break_vp=0.0,
        score100_retest=0.0,
        score100_start_end=0.0,
        score100_candle=0.0,
        score100_rs_clear=0.0,
        score100_bonus_sources={
            "note": "t513：盈亏比/高周期只标ABC；soft_gap不参与关键K加分；待定项记0",
            "pending": list(PENDING_SCORE_ITEMS),
        },
        score100_volume=round(vol, 1),
        score100_volume_detail=vol_detail,
        score100_indicator=round(indic, 1),
        score100_rsi=round(rsi_pts, 1),
        score100_macd=round(macd_pts, 1),
        score100_indicator_detail=ind_detail,
        score100_passed=True,
        score100_span_label=span_lab,
        score100_pending=list(PENDING_SCORE_ITEMS),
        score100_weights={
            "pattern": W_PATTERN, "pass_base": 0,
            "horizontal": W_HORIZ, "horizontal_lr": W_HORIZ_LR,
            "horizontal_vs_head": W_HORIZ_VS_HEAD,
            "vertical": W_VERT, "vertical_shoulder": W_VERT_SHOULDER,
            "vertical_protrusion": W_VERT_PROTRUSION, "vertical_head": W_VERT_HEAD,
            "rr": W_RR, "neck": W_NECK, "angle": W_ANGLE, "neck_shoulder": W_NECK_SH,
            "htf": W_HTF, "key_candle": W_KEY_CANDLE,
            "volume": W_VOLUME, "vol_inter": W_VOL_INTER, "vol_intra": W_VOL_INTRA,
            "vol_break": W_VOL_BREAK,
            "indicator": W_INDIC, "rsi": W_RSI, "macd": W_MACD,
        },
        score100_summary_line=one_line,
        score100_summary_lines=board,
        score100_board_lines=board,
    )



def _neck_geometry_for_late(row: dict, preferred: dict | None):
    """迟到 fib 用的颈线几何：preferred（attach 算出的 sym_metrics）→ row.sym_metrics → 行上 lt/y1/rt/y2。"""
    for src in (preferred, row.get("sym_metrics"), row):
        if not isinstance(src, dict):
            continue
        lt, y1, rt, y2 = (_finite(src.get(k)) for k in ("lt", "y1", "rt", "y2"))
        if None not in (lt, y1, rt, y2):
            R = src.get("R", row.get("R"))
            return int(lt), float(y1), int(rt), float(y2), R
    return None


def late_fib_start_bar(row: dict, preferred: dict | None = None, *, side: str = "short",
                       df=None) -> tuple[int | None, str | None, dict]:
    """迟到 fib 锚点所在的「起点棒」，与盘中补全同一规则：
    首次收盘破颈（first_close_break_index，右颈谷 rt 起）与首次盘中触线（first_neck_touch_index，右肩次根起）中较早者。
    df 或颈线几何缺失时，退回行上的第一次破颈索引（first_break_t → break_i → …）。
    """
    extra: dict = {}
    geo = _neck_geometry_for_late(row, preferred)
    if geo is not None and df is not None and len(df):
        lt, y1, rt, y2, R = geo
        cols = getattr(df, "columns", [])
        if R is not None and {"high", "low", "close"} <= set(cols):
            high = np.asarray(df["high"], float)
            low = np.asarray(df["low"], float)
            close = np.asarray(df["close"], float)
            cb = first_close_break_index(close, lt, y1, rt, y2, side=side, start=rt)
            tt = first_neck_touch_index(high, low, lt, y1, rt, y2, int(R), side=side)
            extra["late_fib_first_close_break_i"] = cb
            extra["late_fib_first_neck_touch_i"] = tt
            cands = [(x, nm) for x, nm in ((cb, "first_close_break"),
                                           (tt, "first_neck_touch")) if x is not None]
            if cands:
                start, src = min(cands, key=lambda z: z[0])
                return int(start), f"start:{src}", extra
    bi, bi_src = _first_break_index(row)
    if bi is not None:
        return int(bi), f"row:{bi_src}", extra
    return None, None, extra


def measured_move_targets(row: dict, preferred: dict | None = None, *, side: str = "short",
                          df=None) -> dict:
    """迟到目标用的 fib 1.0 / 1.272（顾问 2026-12-11 口径）。

    锚点取颈线：起点棒（首次收盘破颈与首次盘中触线中较早者）处的外延颈线 neck_at(lt,y1,rt,y2,起点棒)。
    做空 锚 − k×形态高度；做多 锚 + k×形态高度。三条路径（收盘做空 / 倒头肩做多 / 盘中触线）同一套。
    row['fib_ext'] 是伍浪扩展（右肩高 − k×(头高−右颈谷)），只作展示对照，不参与迟到判断。
    无颈线几何或无起点棒时，只用行上 neck / break_level（破位棒外延颈线价）作锚；
    不再用 official_entry / entry / current，也不回退到 fib_ext。算不出则 fib 为 None（标明缺失）。
    """
    pref = preferred if isinstance(preferred, dict) else (row.get("sym_metrics") or {})
    hgt = _finite(pref.get("hgt") or row.get("head_height"))
    out = {"fib_1.0": None, "fib_1.272": None, "basis": None, "hgt": hgt,
           "anchor": None, "anchor_bar_i": None, "anchor_bar_source": None}
    ext = row.get("fib_ext") if isinstance(row.get("fib_ext"), dict) else None
    if ext:
        # 仅留作对照，不参与判断
        out["fib_ext_display_only"] = {"1.0": _finite(ext.get("1.0")), "1.272": _finite(ext.get("1.272"))}
    anchor = None
    geo = _neck_geometry_for_late(row, preferred)
    if geo is not None:
        start, src, extra = late_fib_start_bar(row, preferred, side=side, df=df)
        out.update(extra)
        if start is not None:
            lt, y1, rt, y2, _R = geo
            anchor = float(neck_at(lt, y1, rt, y2, int(start)))
            out["basis"] = f"neck_at_start_bar:{src}"
            out["anchor_bar_i"] = int(start)
            out["anchor_bar_source"] = src
    if anchor is None:
        for k in ("neck", "break_level"):
            anchor = _finite(row.get(k))
            if anchor is not None:
                out["basis"] = f"anchor:{k}(neckline_value_on_row)"
                break
    if anchor is None or hgt is None or hgt <= 0:
        if anchor is None:
            out["basis"] = "neckline_anchor_missing"
        return out
    out["anchor"] = anchor
    if side == "long":
        out["fib_1.0"] = anchor + 1.0 * hgt
        out["fib_1.272"] = anchor + 1.272 * hgt
    else:
        out["fib_1.0"] = anchor - 1.0 * hgt
        out["fib_1.272"] = anchor - 1.272 * hgt
    return out


_EXTREME_KEYS_SHORT = ("post_break_extreme", "break_extreme", "post_break_low",
                      "post_break_min_low", "min_low_after_break", "lowest_after_break")
_EXTREME_KEYS_LONG = ("post_break_extreme", "break_extreme", "post_break_high",
                      "post_break_max_high", "max_high_after_break", "highest_after_break")


def first_neck_touch_index(high, low, lt, y1, rt, y2, R, *, side: str = "short",
                           last=None) -> int | None:
    """第一次盘中触线棒（含形成中棒）：右肩次根起，做空 low < 外延颈；做多 high > 外延颈。
    与 forming_bar_neck_touch.bar_touches_neck 同一判定。"""
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    n = len(low)
    i1 = n - 1 if last is None else min(int(last), n - 1)
    for i in range(max(0, int(R) + 1), i1 + 1):
        nk = neck_at(lt, y1, rt, y2, i)
        if side == "long":
            if np.isfinite(high[i]) and high[i] > nk:
                return i
        else:
            if np.isfinite(low[i]) and low[i] < nk:
                return i
    return None


def late_target_inputs_fallback(row: dict, preferred: dict | None = None, *, side: str = "short",
                                df=None) -> tuple[dict, dict]:
    """迟到目标接线补全（只在行上缺输入时启用；行上已有的输入一律不动）。

    盘中触线 intrabar_touch_runner._pattern_culled 传入的行只有 side/pattern/L/H/R：
    没有 break_i / first_break_t，也没有 fib_ext / 颈线 / 入场 / 现价 → 原来极值与 fib1.0 都算不出。
    补全规则（用 attach 已算出的 sym_metrics：lt/y1/rt/y2/hgt/R）：
    - 起点：「第一次破颈」取 首次收盘破颈 与 首次盘中触线 中较早者（触线不晚于收盘破颈；
      盘中触线通知时常常尚未收盘破颈）。
    - fib 1.0 / 1.272：由 measured_move_targets 按颈线锚口径统一计算（起点棒处外延颈线 ± k×hgt），
      三条路径同一套；row.fib_ext（伍浪扩展）不参与。
    - 通知时刻现价：缺时取 df 最后一根（含形成中）close，只作对照。
    返回 (late 用的行副本, 补全说明)。无法补全时在说明里写明缺失项。
    """
    info: dict = {"late_target_inputs_fallback_used": False}
    bi, _ = _first_break_index(row)
    tg = measured_move_targets(row, preferred, side=side, df=df)
    has_fib = tg.get("fib_1.0") is not None
    has_px = any(_finite(row.get(k)) is not None for k in ("current", "last", "close", "notify_price"))
    has_row_extreme = any(_finite(row.get(k)) is not None
                          for k in (_EXTREME_KEYS_LONG if side == "long" else _EXTREME_KEYS_SHORT))
    if bi is not None and has_fib and has_px:
        return row, info
    if df is None or not len(df):
        return row, info
    pref = preferred if isinstance(preferred, dict) else (row.get("sym_metrics") or {})
    lt, y1, rt, y2 = (_finite(pref.get(k)) for k in ("lt", "y1", "rt", "y2"))
    R = pref.get("R", row.get("R"))
    hgt = _finite(pref.get("hgt") or row.get("head_height"))
    cols = getattr(df, "columns", [])
    if None in (lt, y1, rt, y2) or R is None or not {"high", "low", "close"} <= set(cols):
        info["late_target_inputs_fallback_missing"] = "缺颈线几何 lt/y1/rt/y2 或 R 或 df 列"
        return row, info
    lt, rt, R = int(lt), int(rt), int(R)
    high = np.asarray(df["high"], float)
    low = np.asarray(df["low"], float)
    close = np.asarray(df["close"], float)
    work = dict(row)
    info["late_target_inputs_fallback_used"] = True
    start = bi
    if bi is None and not has_row_extreme:
        cb = first_close_break_index(close, lt, y1, rt, y2, side=side, start=rt)
        tt = first_neck_touch_index(high, low, lt, y1, rt, y2, R, side=side)
        cands = [(x, nm) for x, nm in ((cb, "fallback:first_close_break"),
                                       (tt, "fallback:first_neck_touch")) if x is not None]
        if cands:
            start, src = min(cands, key=lambda z: z[0])
            work["first_break_t"] = int(start)
            info["late_target_start_i"] = int(start)
            info["late_target_start_source"] = src
            info["late_target_first_close_break_i"] = cb
            info["late_target_first_neck_touch_i"] = tt
        else:
            info["late_target_inputs_fallback_missing"] = "右肩后尚无触线/收盘破颈，破位后极值无从起算"
    if not has_fib:
        # T-66 Item 5: 缺 fib_ext 时按 H / 颈线 / 破位点强制现算，绝不因缺字段跳过迟到拦截
        tg2 = measured_move_targets(work, preferred, side=side, df=df)
        if tg2.get("fib_1.0") is None:
            H_idx = pref.get("H", row.get("H"))
            if H_idx is not None and 0 <= int(H_idx) < len(high):
                h_i = int(H_idx)
                nk_h = neck_at(lt, y1, rt, y2, h_i)
                h_px = float(low[h_i]) if side == "long" else float(high[h_i])
                hgt_calc = (nk_h - h_px) if side == "long" else (h_px - nk_h)
                anc_i = int(start) if start is not None else int(R)
                nk_anc = neck_at(lt, y1, rt, y2, anc_i)
                if hgt_calc > 0 and np.isfinite(nk_anc):
                    sgn = 1.0 if side == "long" else -1.0
                    work["head_height"] = hgt_calc
                    work["neck"] = nk_anc
                    work["target_1h"] = nk_anc + sgn * hgt_calc
                    work["fib_ext"] = {
                        "1.0": nk_anc + sgn * 1.0 * hgt_calc,
                        "1.272": nk_anc + sgn * 1.272 * hgt_calc,
                        "1.618": nk_anc + sgn * 1.618 * hgt_calc,
                    }
                    info["late_target_fib_computed_fallback"] = True
            tg2 = measured_move_targets(work, preferred, side=side, df=df)
        if tg2.get("fib_1.0") is None:
            info["late_target_fib_missing"] = True
            info.setdefault("late_target_inputs_fallback_missing", "fib1.0 无法计算（缺颈线锚或形态高度）")
    if not has_px:
        px = _finite(close[-1])
        if px is not None:
            work["current"] = px
            info["late_target_notify_price_source"] = "fallback:df.close[-1]"
    return work, info


def _first_break_index(row: dict) -> tuple[int | None, str | None]:
    """第一次破颈棒索引：first_break_t → break_i → volume_score_adv.break_i → time_span.break_i。"""
    adv = row.get("volume_score_adv") if isinstance(row.get("volume_score_adv"), dict) else {}
    ts = row.get("time_span") if isinstance(row.get("time_span"), dict) else {}
    for name, v in (("first_break_t", row.get("first_break_t")),
                    ("break_i", row.get("break_i")),
                    ("volume_score_adv.break_i", adv.get("break_i")),
                    ("time_span.break_i", ts.get("break_i"))):
        if v is None:
            continue
        try:
            return int(v), name
        except (TypeError, ValueError):
            continue
    return None, None


def post_break_extreme_from(row: dict, df=None, *, side: str = "short",
                            post_break_extreme: float | None = None) -> dict:
    """破位后极值：做空=第一次破颈以来最低 low；做多=最高 high。

    顺序：显式参数 → 行上极值字段 → df 的 high/low 自首次破颈棒至最后一根（含形成中棒，盘中极值算「到过」）。
    取不到 → extreme=None 且 missing=True；绝不用现价冒充极值。
    """
    ex = _finite(post_break_extreme)
    if ex is not None:
        return dict(extreme=ex, source="arg:post_break_extreme", missing=False)
    for k in (_EXTREME_KEYS_LONG if side == "long" else _EXTREME_KEYS_SHORT):
        ex = _finite(row.get(k))
        if ex is not None:
            return dict(extreme=ex, source=f"row:{k}", missing=False)
    bi, bi_src = _first_break_index(row)
    if df is not None and bi is not None:
        try:
            cols = getattr(df, "columns", [])
            col = "high" if side == "long" else "low"
            if col in cols and len(df):
                arr = np.asarray(df[col], dtype=float)
                n = len(arr)
                if 0 <= bi < n:
                    seg = arr[bi:n]
                    seg = seg[np.isfinite(seg)]
                    if len(seg):
                        ex = float(np.max(seg)) if side == "long" else float(np.min(seg))
                        return dict(extreme=ex, source=f"df.{col}[{bi}:{n}] via {bi_src}",
                                    missing=False, break_i=bi)
        except Exception:
            pass
    return dict(extreme=None, source=None, missing=True, break_i=bi)


def _reached(level_price: float | None, level: float | None, side: str) -> bool:
    if level_price is None or level is None:
        return False
    return level_price >= level if side == "long" else level_price <= level


def late_target_block(row: dict, preferred: dict | None = None, *, side: str = "short",
                      notify_price: float | None = None,
                      post_break_extreme: float | None = None, df=None) -> dict:
    """t499：破位后极值到过官方目标 / 进入 fib 1.0～1.272 / 越过 1.272 → 拦截可入场通知。

    做空看向下，做多看向上。现价只作对照（现价本身也是路径上的一点，现价到过同样拦截）。
    极值缺失：只按现价对照，late_target_extreme_missing=True，不声称已覆盖极值。
    不改变「未回踩不追」；不把已过期/已拦截票改回可入场。
    """
    side = side or ("long" if row.get("side") == "long" else "short")
    px = _finite(notify_price)
    if px is None:
        for k in ("current", "last", "close", "notify_price"):
            px = _finite(row.get(k))
            if px is not None:
                break
    tg = measured_move_targets(row, preferred, side=side, df=df)
    f1, f1272 = tg.get("fib_1.0"), tg.get("fib_1.272")
    official = None
    official_src = None
    for k in ("target_1h", "tp1", "official_target"):
        official = _finite(row.get(k))
        if official is not None:
            official_src = k
            break
    exi = post_break_extreme_from(row, df, side=side, post_break_extreme=post_break_extreme)
    extreme = exi["extreme"]

    def hits(p):
        out = []
        if _reached(p, official, side):
            out.append(f"官方目标({official_src})={official:.6g}")
        if _reached(p, f1, side):
            out.append(f"fib1.0={f1:.6g}")
        return out

    ex_hits = hits(extreme) if extreme is not None else []
    px_hits = hits(px) if px is not None else []
    blocked = bool(ex_hits or px_hits)
    reason = None
    if blocked:
        parts = []
        if ex_hits:
            parts.append(f"破位后{'最高' if side == 'long' else '最低'} {extreme:.6g} 已到过 " + "、".join(ex_hits))
        if px_hits:
            parts.append(f"通知时刻现价 {px:.6g} 已到 " + "、".join(px_hits))
        reason = "；".join(parts) + f"（1.272={f1272}），不再作为可入场通知"
    basis = "post_break_extreme" if extreme is not None else "notify_time_current_only_extreme_missing"
    fib_missing = f1 is None and official is None
    if fib_missing and not blocked:
        basis = basis + "|fib1.0_and_official_missing_not_evaluated"
    return dict(
        late_target_fib_missing=bool(fib_missing),
        late_target_blocked=blocked,
        late_target_reason=reason,
        late_target_notify_price=px,
        late_target_notify_price_reached=bool(px_hits),
        late_target_post_break_extreme=extreme,
        late_target_extreme_reached=bool(ex_hits),
        late_target_extreme_source=exi.get("source"),
        late_target_extreme_missing=bool(exi.get("missing")),
        late_target_official=official,
        late_target_fib=tg,
        late_target_price_basis=basis,
    )


def apply_sideways_tag(row: dict) -> dict:
    """已过门破颈的横盘头肩仍通知，但标明标签。不因五浪未完成扣发。"""
    flag = bool(row.get("sideways_range_hs") or row.get("is_sideways_hs")
                or str(row.get("trend_context") or "") in ("range", "sideways", "横盘"))
    if flag:
        row["sideways_hs_tag"] = SIDEWAYS_TAG
        note = row.get("note") or ""
        if SIDEWAYS_TAG not in note:
            row["note"] = (note + "\n" + SIDEWAYS_TAG).strip() if note else SIDEWAYS_TAG
    return row


def dual_structure_annotation(row: dict) -> dict:
    """两套头肩：标记更好的一套；入场结论不一致时按悲观处理。

    出图双色由 scan_15m 红=优选 / 紫=伴生 完成；此处写明哪套更好并悲观合成。
    仅当 same_hr 伴生结构 ≥2 套时写双套标注，避免单套噪音。
    """
    structs = [s for s in (row.get("same_hr_ls_structures") or []) if isinstance(s, dict)]
    pref_L = row.get("sym_preferred_L")
    pref_time = row.get("sym_preferred_L_time")
    better = pref_time or (f"L={pref_L}" if pref_L is not None else None)
    row["dual_hs_better"] = better
    row["dual_hs_colors"] = {"preferred": "#e63946", "companion": "#9d4edd"}
    pessimistic = False
    details = []
    if len(structs) >= 2:
        for s in structs:
            if s.get("pattern_cull") or s.get("late_target_blocked") or s.get("entry_ok") is False:
                if not s.get("preferred_ref"):
                    pessimistic = True
                    details.append(f"伴生 {s.get('L_time')} 不可入场")
        entry_flags = [s.get("entry_ok") for s in structs if "entry_ok" in s]
        if True in entry_flags and False in entry_flags:
            pessimistic = True
            details.append("两套入场结论不一致")
        if better:
            tag = f"双套标注：更好={better}；颜色 红=更好 紫=伴生"
            if pessimistic:
                tag += "；入场按悲观"
            note = row.get("note") or ""
            if "双套标注" not in note:
                row["note"] = (note + "\n" + tag).strip() if note else tag
    row["dual_hs_pessimistic"] = bool(pessimistic)
    row["dual_hs_pessimistic_reasons"] = details
    return row


def apply_notify_gates_after_cull(row: dict, preferred: dict | None = None,
                                  *, side: str = "short", df=None) -> dict:
    """形态淘汰之后的通知门：迟到目标、横盘标签、双套悲观。不改止损/RR。"""
    if row.get("notify_blocked_by_cull") or row.get("pattern_cull"):
        # 淘汰不通知；仍可写双套信息
        dual_structure_annotation(row)
        return row
    late_row, fb_info = late_target_inputs_fallback(row, preferred, side=side, df=df)
    late = late_target_block(late_row, preferred, side=side, df=df)
    row.update(late)
    row.update(fb_info)
    if fb_info.get("late_target_inputs_fallback_missing") and (
            late.get("late_target_extreme_missing") or late.get("late_target_fib_missing")):
        row["late_target_check_incomplete"] = True
        row["late_target_check_incomplete_reason"] = fb_info["late_target_inputs_fallback_missing"]
    if late.get("late_target_blocked"):
        row["may_enter_notify_review"] = False
        row["notify_blocked_by_late_target"] = True
        # 接线：生产 scan_15m / ihs_long_notify_path 只在 notify_blocked_by_cull 时 continue；
        # intrabar_touch_runner._pattern_culled 只看 notify_blocked_by_cull 或 pattern_cull。
        # 同时置 notify_blocked_by_cull 让三条路径都停发；但迟到 ≠ 形态淘汰：
        # pattern_cull 不改、pattern_cull_reasons 不写迟到原因，另记 notify_block_kind / notify_block_reasons。
        row["notify_blocked_by_cull"] = True
        row["notify_block_kind"] = "late_target"
        row["notify_block_reasons"] = [late.get("late_target_reason") or STATUS_LATE_TARGET]
        if row.get("status") in ("可入场", "已破位·等回踩", "观察", "盘中触线·未收盘"):
            row["status_before_late_target"] = row.get("status")
            row["status"] = STATUS_LATE_TARGET
        reason = late.get("late_target_reason") or STATUS_LATE_TARGET
        note = row.get("note") or ""
        if reason not in note:
            row["note"] = (note + "\n" + reason).strip() if note else reason
    apply_sideways_tag(row)
    dual_structure_annotation(row)
    return row



def apply_to_row(row: dict, high, low, Ls, H, R, *, side: str = "short",
                 times=None, df=None, close=None, open_=None, break_i=None) -> dict:
    """Attach preference, cull, and score100 onto row. Blocks notify when culled."""
    if close is None and df is not None and "close" in getattr(df, "columns", []):
        close = df["close"].to_numpy(dtype=float)
    if open_ is None and df is not None and "open" in getattr(df, "columns", []):
        open_ = df["open"].to_numpy(dtype=float)
    if break_i is None and isinstance(row, dict):
        break_i = row.get("break_i")
        if break_i is None:
            adv = row.get("volume_score_adv") or {}
            if isinstance(adv, dict):
                break_i = adv.get("break_i")
    result = enumerate_and_prefer(
        high, low, Ls, H, R, side=side, times=times,
        close=close, open_=open_, break_i=break_i,
    )
    pref = result.get("preferred")
    row["sym_ls_candidates"] = [
        {k: c.get(k) for k in (
            "L", "L_time", "ls_px", "peak_ratio", "peak_left_bars", "peak_right_bars",
            "span_left", "span_head", "span_right", "span_label", "span_lr", "span_lh", "span_rh",
            "shoulder_bal", "head_rel", "protrusion_ratio", "ls_vs_right_neck",
            "ls_clears_right_neck", "y2", "hgt")}
        for c in (result.get("candidates") or [])
    ]
    row["pattern_cull"] = bool(result.get("cull"))
    row["pattern_cull_reasons"] = list(result.get("cull_reasons") or [])
    row["pattern_cull_status"] = result.get("status_if_cull")
    if result.get("notify_blocked"):
        row["may_enter_notify_review"] = False
        row["notify_blocked_by_cull"] = True
        if row.get("status") in ("可入场", "已破位·等回踩", "观察", "盘中触线·未收盘"):
            row["status_before_cull"] = row.get("status")
            row["status"] = STATUS_CULL
    if pref:
        row["sym_preferred_L"] = pref.get("L")
        row["sym_preferred_L_time"] = pref.get("L_time")
        row["sym_preferred_ls_px"] = pref.get("ls_px")
        row["sym_peak_ratio"] = pref.get("peak_ratio")
        row["sym_span_label"] = pref.get("span_label")
        row["sym_span_left"] = pref.get("span_left")
        row["sym_span_head"] = pref.get("span_head")
        row["sym_span_right"] = pref.get("span_right")
        row["sym_shoulder_bal"] = pref.get("shoulder_bal")
        row["sym_head_rel"] = pref.get("head_rel")
        row["sym_protrusion_ratio"] = pref.get("protrusion_ratio")
        row["sym_ls_vs_right_neck"] = pref.get("ls_vs_right_neck")
        row["sym_ls_clears_right_neck"] = pref.get("ls_clears_right_neck")
        row["sym_is_spike_head"] = pref.get("is_spike_head")
        row["sym_spike_width"] = pref.get("spike_width")
        row["sym_spike_wick"] = pref.get("spike_wick")
        row["sym_shoulder_avg_ratio"] = pref.get("shoulder_avg_ratio")
        row["sym_head_clear_ratio"] = pref.get("head_clear_ratio")
        row["sym_metrics"] = pref
        sc = score_100(row, pref, df=df, side=side, passed=not bool(row.get("pattern_cull")))
        row.update(sc)
    apply_notify_gates_after_cull(row, pref, side=side, df=df)
    return row


def collect_L_indices_from_row(row: dict) -> list[int]:
    """Gather candidate L indices already on the row (primary + same_hr)."""
    out = []
    if row.get("L") is not None:
        out.append(int(row["L"]))
    for s in row.get("same_hr_ls_structures") or []:
        if s.get("L") is not None:
            out.append(int(s["L"]))
    seen = set()
    uniq = []
    for L in out:
        if L not in seen:
            seen.add(L)
            uniq.append(L)
    return uniq
