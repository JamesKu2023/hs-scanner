"""分数板 + 段内红绿第 6 行短标签 出图（候选 score_abc_chart_20261211）。

t513 分数板画在图右侧单独留出的空白区（画布向右加宽，原有各栏按像素位置不动）：
  第一行大字：形态 xx/100　量能 xx/100　RSI xx/50　MACD xx/50
  第二行：盈亏比 具体数值（两位小数）　高周期
  下面分行小字：横向（左右肩比、对头）/ 纵向（肩差、凸起、头）/ 颈线 / 关键K / 量能（段间、段内、破颈）
不遮挡 K 线、成交量、RSI、MACD；不移动止损 / TP1 / TP2 价格标注。做空与倒头肩共用。
无百分行时回退四层。叠加异常只跳过，不影响原图。
"""
from __future__ import annotations

SUMMARY_GID = "four_layer_summary_bar"
SCORE100_GID = "score100_summary_bar"
PANEL_GID = "score100_side_panel"
ROW6_GID = "four_layer_intra_leg_row6"

PANEL_WIDTH_IN = 4.3      # 右侧空白区宽度（英寸）
PANEL_GAP_IN = 0.12
HEAD_FS = 16.0            # 第一行总分字号
ABC_FS = 13.0             # 第二行 ABC 字号
DETAIL_FS = 11.0          # 细分字号
LINE_STEP_IN = 0.30       # 细分行距（英寸）
MIN_LINE_STEP_IN = 0.21   # 行数多时行距下限（11pt 字高约 0.15 英寸，仍可分辨）


def _axes_by_ylabel(fig, label):
    for ax in fig.axes:
        if ax.get_ylabel() == label:
            return ax
    return None


def _ratio_axes(fig):
    for ax in fig.axes:
        for t in ax.texts:
            if (t.get_gid() or "").startswith("hs_ratio_row:"):
                return ax
    return None


def _ratio_row_ys(ax_ratio):
    ys = []
    for t in ax_ratio.texts:
        g = t.get_gid() or ""
        if g.startswith("hs_ratio_row:") and g != "hs_ratio_rows":
            ys.append(float(t.get_position()[1]))
    return sorted(ys, reverse=True)


def _board_lines(row: dict) -> list[str] | None:
    for key in ("score100_board_lines", "score100_summary_lines"):
        lines = row.get(key)
        if isinstance(lines, (list, tuple)) and lines:
            return [str(x) for x in lines]
    s100 = row.get("score100_summary_line")
    if s100:
        return [str(s100)]
    try:
        import symmetry_select_and_score100 as S100
        line = S100.public_score_line(row, prefix=False)
        if line:
            return [line]
    except Exception:  # noqa: BLE001
        pass
    return None


def _summary_text(row: dict) -> tuple[str | None, str]:
    """兼容旧接口：Return (joined_line, prefix)."""
    lines = _board_lines(row)
    if not lines:
        return None, ""
    return "\n".join(lines), ""


def _remove_inline_boards(fig) -> None:
    """倒头肩出图函数原先把分数板画在价格栏右下角（压 K 线），改为右侧空白区后去掉旧板。"""
    for ax in fig.axes:
        for t in list(ax.texts):
            s = t.get_text() or ""
            if t.get_transform() is ax.transAxes and (
                s.startswith("形态 ") or s.startswith("四层 ")
            ) and ("/100" in s or "未验证" in s):
                t.remove()


def _add_right_panel(fig):
    """画布向右加宽 PANEL_WIDTH_IN；已有坐标轴与 fig 文字保持像素位置不变。返回空白区 axes。"""
    for ax in fig.axes:
        if (ax.get_gid() or "") == PANEL_GID:
            return ax
    w0, h0 = (float(v) for v in fig.get_size_inches())
    w1 = w0 + PANEL_WIDTH_IN
    scale = w0 / w1
    saved = [(ax, ax.get_position().frozen()) for ax in fig.axes]
    saved_txt = [(t, t.get_position()) for t in fig.texts
                 if t.get_transform() is fig.transFigure]
    fig.set_size_inches(w1, h0, forward=False)
    for ax, pos in saved:
        ax.set_position([pos.x0 * scale, pos.y0, pos.width * scale, pos.height])
    for t, (x, y) in saved_txt:
        t.set_position((x * scale, y))
    x0 = (w0 + PANEL_GAP_IN) / w1
    panel = fig.add_axes([x0, 0.0, 1.0 - x0 - 0.01, 1.0])
    panel.set_axis_off()
    panel.set_gid(PANEL_GID)
    panel.patch.set_visible(False)
    return panel


def _sample_banner(row: dict) -> str | None:
    b = row.get("score100_sample_banner")
    return str(b) if b else None


def draw_side_panel(fig, row: dict) -> bool:
    import scan_15m as SC
    lines = _board_lines(row)
    if not lines:
        return False
    _remove_inline_boards(fig)
    panel = _add_right_panel(fig)
    w_in, h_in = (float(v) for v in fig.get_size_inches())
    x = 0.04
    y_in = h_in - 0.30  # 从顶部往下排，单位英寸

    def put(text, fs, color, weight="normal", dy_in=LINE_STEP_IN, indent=0.0):
        nonlocal y_in
        t = panel.text(
            x + indent, y_in / h_in, text, transform=panel.transAxes,
            fontproperties=SC.FONT, fontsize=fs, color=color, fontweight=weight,
            va="top", ha="left", clip_on=False,
        )
        return t

    banner = _sample_banner(row)
    if banner:
        for bl in banner.split("\n"):
            put(bl, 11.0, "#b00020", weight="bold")
            y_in -= 0.27
        y_in -= 0.15

    head = lines[0]
    parts = [p for p in head.split("　") if p.strip()]
    if len(parts) >= 2 and head.startswith("形态 "):
        # 第一行拆成两行大字，保证在空白区宽度内且明显大于细分
        half = (len(parts) + 1) // 2
        put("　".join(parts[:half]), HEAD_FS, "#111", weight="bold")
        y_in -= 0.42
        put("　".join(parts[half:]), HEAD_FS, "#111", weight="bold")
        y_in -= 0.50
    else:
        put(head, HEAD_FS, "#111", weight="bold")
        y_in -= 0.50
    if len(lines) > 1:
        put(lines[1], ABC_FS, "#1d3557", weight="bold")
        y_in -= 0.46
    detail_lines = lines[2:]
    # 行数多时（加入 RSI/MACD 细分后）适当缩小细分行距，保证落在空白区内；字号不缩。
    step = LINE_STEP_IN
    avail = y_in - 0.30 - 0.30  # 预留底部「只标注，未验证」与边距
    if detail_lines and len(detail_lines) * step > avail:
        step = max(MIN_LINE_STEP_IN, avail / len(detail_lines))
    for ln in detail_lines:
        stripped = ln.strip()
        is_header = any(stripped == h or stripped.startswith(h + " ") for h in ("形态细分", "量能细分", "RSI细分", "MACD细分"))
        indent = 0.0 if not ln.startswith("  ") else 0.05
        put(ln.strip() if is_header else ln.rstrip(), DETAIL_FS,
            "#555" if is_header else "#111", weight="bold" if is_header else "normal",
            indent=indent)
        y_in -= step
    y_in -= 0.10
    put("只标注，未验证", 9.5, "#777")
    # 分隔线：空白区与原图之间
    panel.plot([0.0, 0.0], [0.02, 0.98], transform=panel.transAxes, color="#cccccc", lw=0.8,
               clip_on=False)
    return True


def draw_overlay(fig, row: dict) -> dict:
    drawn = {"summary": False, "row6": False, "score100": False}
    if not isinstance(row, dict):
        return drawn
    import scan_15m as SC
    # Score100 already sits in the main-chart decision bar. Do not widen the
    # canvas with a duplicate right-side board that clips and leaves blank space.
    _remove_inline_boards(fig)
    lines = _board_lines(row)
    if lines:
        drawn["summary"] = True
        drawn["score100"] = bool(
            row.get("score100_summary_line") or row.get("score100_board_lines")
            or row.get("score100_pattern") is not None
        )
    short = row.get("four_layer_intra_leg_short_label")
    ax_ratio = _ratio_axes(fig)
    if short and ax_ratio is not None:
        ys = _ratio_row_ys(ax_ratio)
        if len(ys) >= 2:
            step = ys[0] - ys[1]
            y6 = ys[-1] - step
        else:
            y6 = 0.0
        t = ax_ratio.text(
            0.0, y6, short, transform=ax_ratio.transAxes,
            fontproperties=SC.FONT, fontsize=7.6, color="#1d3557", va="center", ha="left",
            clip_on=False,
        )
        t.set_gid(ROW6_GID)
        drawn["row6"] = True
    return drawn


def rebalance_ratio_pane(fig) -> bool:
    """Only when a row-6 exists: tighten comparison rows so the 6th line fits."""
    ax_ratio = _ratio_axes(fig)
    if ax_ratio is None:
        return False
    if not any((t.get_gid() or "") == ROW6_GID for t in ax_ratio.texts):
        return False
    rows = []
    for t in ax_ratio.texts:
        g = t.get_gid() or ""
        if g.startswith("hs_ratio_row:") and g[len("hs_ratio_row:"):].isdigit():
            rows.append((int(g.split(":")[1]), t))
    rows.sort()
    top, step = 0.92, 0.17
    for i, (_, t) in enumerate(rows):
        t.set_position((t.get_position()[0], top - i * step))
    y6 = top - len(rows) * step
    for t in ax_ratio.texts:
        if (t.get_gid() or "") == ROW6_GID:
            t.set_position((t.get_position()[0], y6))
        if (t.get_gid() or "") == "hs_vol_contrast_3bar":
            t.set_position((1.0, 1.0))
            t.set_va("bottom")
    return True
