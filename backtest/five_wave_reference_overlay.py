"""封版可视化 v2（2026-12-25 21:18 三栋拍板）：主周期大浪 W 与小周期子浪 w。

主周期（大浪 W）：
  倒头肩做多：头部最低点 H 为 0 → 头后颈线右峰 rt 为 W1 → 右肩最低点 RS 为 W2 → 右肩破颈进入主升 W3。
  头肩顶做空：完全镜像：头部最高点 H 为 0 → 头后颈线右谷 rt 为 W1 → 右肩最高点 RS 为 W2 → 破颈进入主跌 W3。
  仅在 W2（右肩）已走出时，用实线连 0→W1→W2，从 W2 沿破颈延续方向画一条 W3 参考延伸虚线箭头。
  不再画右侧假想 1-2-3-4-5 折线。

小周期（子浪 w，主 W3 内部）：
  以右肩极值 RS 为起点 0；仅当破颈后走出已收盘真实波段极值才用实线标 0→w1，
  其后若已有已收盘真实回撤点再标 w2。未走出已收盘真实极值前零虚线、零假想五浪，
  只放极简角标「子浪待形成实极值·参考标注·非硬门」。

纯标注：不参与任何放行、拦截、入场、止损或评分；不改坐标范围。任何异常只跳过，不影响出图。
"""
from __future__ import annotations

REF_LABEL = "参考标注·非硬门"
LTF_PENDING_LABEL = "子浪待形成实极值·参考标注·非硬门"
LTF_RS_OUTSIDE_NOTE = "右肩在窗外"
MAIN_SOLID_GID = "five_wave_main_solid"
MAIN_W3_GID = "five_wave_main_w3_ref"
MAIN_LABEL_GID = "five_wave_main_label"
MAIN_REF_GID = "five_wave_main_ref_label"
LTF_SOLID_GID = "five_wave_ltf_solid"
LTF_LABEL_GID = "five_wave_ltf_label"
LTF_PENDING_GID = "five_wave_ltf_pending_label"
# 兼容旧名：旧假想路径 gid 保留常量但不再绘制。
SOLID_GID = MAIN_SOLID_GID
HYP_GID = "five_wave_hypothetical_path"
HYP_LABEL_GID = "five_wave_hypothetical_label"
HYP_LABEL = REF_LABEL

# 沿用既有已确认 swing 的右侧根数（展示用，非硬门）。
CONFIRM_RIGHT_BARS = 2
_COLOR = "#1d3557"
_REF_COLOR = "#6c757d"


def _int(v):
    try:
        if v is None:
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _float(v):
    try:
        if v is None:
            return None
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def mark_real_waves_solid(ax, gid: str) -> None:
    """兼容保留：把指定 gid 的线改为实线（只改线型）。"""
    try:
        for ln in ax.lines:
            if ln.get_gid() == gid:
                ln.set_linestyle("-")
    except Exception:
        pass


def main_wave_points(high, low, row: dict, side: str):
    """返回 [(x, y, label)] = [0(H), W1(rt), W2(R)]；右肩未走出或字段缺失返回 []。"""
    try:
        is_long = str(side or "short").lower() == "long"
        n = len(high)
        H, rt, R = _int(row.get("H")), _int(row.get("rt")), _int(row.get("R"))
        if H is None or rt is None or R is None:
            return []
        if not (0 <= H < n and 0 <= rt < n and 0 <= R < n):
            return []
        if not (H < rt < R):
            return []
        y2 = _float(row.get("y2"))
        if is_long:
            p0 = float(low[H])
            w1 = y2 if y2 is not None else float(high[rt])
            w2 = float(low[R])
        else:
            p0 = float(high[H])
            w1 = y2 if y2 is not None else float(low[rt])
            w2 = float(high[R])
        return [(H, p0, "0"), (rt, w1, "W1"), (R, w2, "W2")]
    except Exception:
        return []


def _label(ax, x, y, text, dx, dy, ha, va, font, gid, color=_COLOR, size=9.0):
    an = ax.annotate(
        text, (x, y), xytext=(dx, dy), textcoords="offset points",
        ha=ha, va=va, fontsize=size, fontweight="bold", color=color,
        fontproperties=font, zorder=9,
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor=color,
                  linewidth=0.5, alpha=0.88),
    )
    an.set_gid(gid)
    return an


def draw_main_waves(ax, high, low, row: dict, *, side: str, font=None) -> bool:
    """主周期大浪：实线 0→W1→W2 + W2 起一条 W3 参考延伸虚线箭头 + 「参考标注·非硬门」。"""
    try:
        pts = main_wave_points(high, low, row, side)
        if len(pts) < 3:
            return False
        is_long = str(side or "short").lower() == "long"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=_COLOR, linewidth=1.6,
                linestyle="-", alpha=0.9, zorder=5, gid=MAIN_SOLID_GID)
        for x, y, lab in pts:
            ax.scatter([x], [y], s=20, color=_COLOR, zorder=6, edgecolors="white", linewidths=0.4,
                       gid=f"five_wave_main_dot:{lab}")
        (x0, y0, _), (x1, y1, _), (x2, y2, _) = pts
        if is_long:
            # 做多：头/右肩时间标签在点下方，右颈标签在点上方。
            # 0 放头的左侧，W1 放右峰左侧，W2 放右肩左上，避开原有标签。
            _label(ax, x0, y0, "0", -14, 2, "right", "center", font, f"{MAIN_LABEL_GID}:0")
            _label(ax, x1, y1, "W1", -12, -6, "right", "top", font, f"{MAIN_LABEL_GID}:W1")
            _label(ax, x2, y2, "W2", -12, 10, "right", "bottom", font, f"{MAIN_LABEL_GID}:W2")
        else:
            # 做空镜像：头/右肩时间标签在点上方。0 放头左侧，W1 放右谷左侧，W2 放右肩左下。
            _label(ax, x0, y0, "0", -14, -2, "right", "center", font, f"{MAIN_LABEL_GID}:0")
            _label(ax, x1, y1, "W1", -12, 6, "right", "bottom", font, f"{MAIN_LABEL_GID}:W1")
            _label(ax, x2, y2, "W2", -12, -10, "right", "top", font, f"{MAIN_LABEL_GID}:W2")

        # W3 参考延伸：从 W2 向右、沿破颈延续方向（做多向上 / 做空向下）一条虚线箭头。
        xa, xb = ax.get_xlim()
        ya, yb = ax.get_ylim()
        yspan = abs(yb - ya) or 1.0
        room = xb - x2
        dx = max(2.0, min(5.0, room * 0.35))
        xe = min(x2 + dx, xb - 0.6)
        dy = yspan * 0.13
        ye = y2 + dy if is_long else y2 - dy
        ye = min(max(ye, min(ya, yb) + yspan * 0.04), max(ya, yb) - yspan * 0.04)
        arr = ax.annotate(
            "", xy=(xe, ye), xytext=(x2, y2),
            arrowprops=dict(arrowstyle="-|>", color=_REF_COLOR, lw=1.3,
                            linestyle=(0, (4, 3)), shrinkA=3, shrinkB=0),
            zorder=5,
        )
        arr.set_gid(MAIN_W3_GID)
        # W3 与参考说明叠放在箭头末端外侧（做多向上、做空向下），不向右延伸压到后续 K 线与价签。
        if is_long:
            _label(ax, xe, ye, "W3", 0, 6, "center", "bottom", font, f"{MAIN_LABEL_GID}:W3",
                   color=_REF_COLOR, size=8.5)
            _label(ax, xe, ye, REF_LABEL, 0, 22, "center", "bottom", font, MAIN_REF_GID,
                   color=_REF_COLOR, size=7.0)
        else:
            # 做空箭头向下，末端下方常是下跌 K 线：W3 放末端左侧，参考说明放末端右侧，避开下方 K 线。
            _label(ax, xe, ye, "W3", -8, 0, "right", "center", font, f"{MAIN_LABEL_GID}:W3",
                   color=_REF_COLOR, size=8.5)
            _label(ax, xe, ye, REF_LABEL, 8, 2, "left", "center", font, MAIN_REF_GID,
                   color=_REF_COLOR, size=7.0)
        return True
    except Exception:
        return False


def draw_reference(ax, *, side: str, last_x: float, font=None, real_points=None) -> None:
    """旧入口兼容：不再画任何假想 1-2-3-4-5 虚线。主/小周期改由 draw_main_waves / draw_ltf_subwaves。"""
    return None


# ---------------------------------------------------------------- 小周期子浪

def _rs_origin(meta: dict, ot_w, h_w, l_w, is_long: bool):
    """返回 (x, y, in_window)。

    方案 A：仅当右肩时间落在图窗内、且能定位该右肩周期内的真实极值棒时，
    返回该棒上的真实 0 点 (ix, y, True)。
    右肩早于图窗左缘时返回 (None, None, False)，绝不在左缘 x=0 画假 0，
    也不读取票面 rs（该字段可能等于官方止损）。
    """
    import numpy as np
    import chart_cst_time as CCT
    spec = meta.get("chart_spec") if isinstance(meta.get("chart_spec"), dict) else None
    rs_ms = CCT.resolve_shoulder_ms(meta, spec).get("R")
    htf = str(meta.get("htf_tf") or meta.get("tf") or "15m")
    step = CCT.htf_step_ms(htf)
    if rs_ms is None:
        return None
    ix = CCT.ltf_extreme_index_for_ms(ot_w, rs_ms, step, h_w, l_w, side=("long" if is_long else "short"))
    if ix is not None:
        y = float(l_w[ix]) if is_long else float(h_w[ix])
        return float(ix), y, True
    ot = np.asarray(ot_w, dtype="int64")
    if len(ot) and int(rs_ms) < int(ot[0]):
        return None, None, False
    return None


def _first_pullback(hi, lo, i1: int, n: int, is_long: bool):
    """w1 之后的第一段已收盘回撤点。

    优先取第一处已被随后已收盘 K 线回头确认的回撤极值；
    若回撤仍在延续、尚未回头，则取 w1 之后当前已收盘回撤极值。
    """
    import numpy as np
    src = lo if is_long else hi
    run_i, run_v = None, None
    for j in range(i1 + 1, n):
        v = float(src[j])
        if run_v is None or (v < run_v if is_long else v > run_v):
            run_i, run_v = j, v
        after = src[j + 1:]
        if run_i == j and len(after) >= CONFIRM_RIGHT_BARS:
            chk = after[:CONFIRM_RIGHT_BARS]
            turned = bool(np.all(chk > v)) if is_long else bool(np.all(chk < v))
            if turned:
                return (j, v)
    if run_i is None:
        return None
    return (run_i, run_v)


def ltf_subwave_points(meta: dict, ot_w, h_w, l_w, is_long: bool):
    """计算小周期子浪点。

    返回 dict：origin=(x,y,in_window) 或 None；w1=(i,y) 仅在已收盘真实极值确认后；
    w2=(i,y) 仅在 w1 之后出现已收盘回撤点；confirmed=bool。
    确认口径与展示层一致：极值之后至少 CONFIRM_RIGHT_BARS 根已收盘 K 线回头且未再创新极值。
    """
    import numpy as np
    out = {"origin": None, "w1": None, "w2": None, "confirmed": False, "rs_outside": False}
    try:
        n = len(ot_w)
        if n == 0:
            return out
        origin = _rs_origin(meta, ot_w, h_w, l_w, is_long)
        if origin is not None and origin[2] is False:
            # 右肩在窗外：不保留任何可绘制的起点。
            out["rs_outside"] = True
            origin = None
        elif origin is not None and not origin[2]:
            origin = None
        out["origin"] = origin
        tb = _int(meta.get("tb"))
        ot = np.asarray(ot_w, dtype="int64")
        if tb:
            post = np.where(ot >= tb)[0]
            if len(post) == 0:
                return out
            start = int(post[0])
        else:
            return out
        if origin is not None and origin[2]:
            start = max(start, int(origin[0]))
        hi = np.asarray(h_w, dtype=float)
        lo = np.asarray(l_w, dtype=float)
        seg = np.arange(start, n)
        if len(seg) <= CONFIRM_RIGHT_BARS:
            return out
        if is_long:
            ext_val = float(np.nanmax(hi[seg]))
            i1 = int(max(i for i in seg if hi[i] == ext_val))
            after = hi[i1 + 1:]
            ok = len(after) >= CONFIRM_RIGHT_BARS and bool(np.all(after < ext_val))
        else:
            ext_val = float(np.nanmin(lo[seg]))
            i1 = int(max(i for i in seg if lo[i] == ext_val))
            after = lo[i1 + 1:]
            ok = len(after) >= CONFIRM_RIGHT_BARS and bool(np.all(after > ext_val))
        if not ok:
            return out
        out["w1"] = (i1, ext_val)
        out["confirmed"] = True
        if i1 + 1 < n:
            out["w2"] = _first_pullback(hi, lo, i1, n, is_long)
        return out
    except Exception:
        return out


def draw_ltf_subwaves(ax, meta: dict, ot_w, h_w, l_w, *, side: str, font=None) -> dict:
    """小周期子浪标注。未确认真实极值：零线，仅角标。已确认：实线 0→w1(→w2)。"""
    is_long = str(side or "short").lower() == "long"
    res = ltf_subwave_points(meta, ot_w, h_w, l_w, is_long)
    try:
        if not res.get("confirmed") or res.get("w1") is None:
            t = ax.text(
                0.995, 0.015, LTF_PENDING_LABEL, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.4, color="#495057",
                fontproperties=font, zorder=4, alpha=0.98, gid=LTF_PENDING_GID,
            )
            return res
        xs, ys, labs = [], [], []
        org = res.get("origin")
        # 只有右肩在窗内的真实极值才画 0；窗外不画、不从左缘引线。
        if org is not None and org[2] and org[0] is not None:
            xs.append(org[0]); ys.append(org[1]); labs.append("0")
        i1, v1 = res["w1"]
        xs.append(float(i1)); ys.append(float(v1)); labs.append("w1")
        if res.get("w2") is not None:
            i2, v2 = res["w2"]
            xs.append(float(i2)); ys.append(float(v2)); labs.append("w2")
        if len(xs) >= 2:
            ax.plot(xs, ys, color=_COLOR, linewidth=1.5, linestyle="-", alpha=0.9,
                    zorder=5, gid=LTF_SOLID_GID, clip_on=True)
        for x, y, lab in zip(xs, ys, labs):
            ax.scatter([x], [y], s=18, color=_COLOR, zorder=6, edgecolors="white",
                       linewidths=0.4, gid=f"five_wave_ltf_dot:{lab}", clip_on=True)
            if lab == "w1":
                # 左上角常有肩/头时间角标，w1 标在极值点右侧，避免压住角标。
                dy, va = (6, "bottom") if is_long else (-6, "top")
                _label(ax, x, y, lab, 12, dy, "left", va, font, f"{LTF_LABEL_GID}:{lab}", size=8.5)
                continue
            if lab == "w2":
                dy, va = (-8, "top") if is_long else (8, "bottom")
            else:
                dy, va = (8, "bottom") if is_long else (-8, "top")
            _label(ax, x, y, lab, 0, dy, "center", va, font, f"{LTF_LABEL_GID}:{lab}", size=8.5)
        note = "子浪 " + "→".join(labs) + "·" + REF_LABEL
        if res.get("rs_outside"):
            note = "子浪 " + "→".join(labs) + "·" + LTF_RS_OUTSIDE_NOTE + "·" + REF_LABEL
        t = ax.text(
            0.995, 0.015, note, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.6, color=_REF_COLOR,
            fontproperties=font, zorder=4, alpha=0.95, gid=MAIN_REF_GID + ":ltf",
        )
    except Exception:
        pass
    return res
