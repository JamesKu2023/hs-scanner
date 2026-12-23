"""倒头肩做多决策出图（候选 ihs_chart_unify_wave_rsi_macd_20261216）。

对齐做空 plot_setup 面板种类：价格、成交量、RSI、MACD + 右侧分数板。
在价格图上画出已有五浪点（不另发明浪规则）；窗口右端以破位棒为准。
不改认肩/硬门/推送判定；只读 df + row 画 PNG。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
import pandas as pd

FONT = None
for fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
):
    if Path(fp).exists():
        FONT = font_manager.FontProperties(fname=fp)
        break

READONLY_INDICATOR_NOTE = "只读指标，不定肩"


def _neck_at(x1, y1, x2, y2, x):
    x1, x2 = float(x1), float(x2)
    if x2 == x1:
        return float(y1)
    return float(y1 + (y2 - y1) * (float(x) - x1) / (x2 - x1))


def _hline(ax, y, color, text, xmax, xmin, gid=None):
    if y is None or not np.isfinite(float(y)):
        return
    y = float(y)
    ax.hlines(y, xmin, xmax, colors=color, linestyles="--", lw=1.05, zorder=1)
    lab = ax.text(xmax + 0.6, y, text, color=color, fontproperties=FONT, fontsize=8,
                  va="center", ha="left", zorder=7, clip_on=False)
    if gid:
        lab.set_gid(gid)


def _ensure_indicators(df: pd.DataFrame) -> pd.DataFrame:
    need = ("rsi", "macd", "macd_sig", "macd_hist")
    if all(c in df.columns for c in need):
        return df
    try:
        from hs_backtest import add_indicators
        out = add_indicators(df.copy())
        return out
    except Exception as e:  # cosmetic only
        print(f"  ihs indicators skipped: {type(e).__name__} {e}", flush=True)
        return df


def _wave_bundle(row: dict) -> tuple[dict, str, str]:
    """Return (wave_plot_dict, case, ls_wave) from existing fields only."""
    gate = row.get("notify_structure_gate") or {}
    wp = gate.get("wave_plot") or {}
    waves = gate.get("waves") or row.get("waves") or {}
    if not wp and waves:
        wp = dict(
            p0=waves.get("p0"),
            w1=waves.get("w1"),
            w2=waves.get("w1_pullback_low"),
            w3=waves.get("w3"),
            w4=waves.get("w3_pullback_low"),
            w5=waves.get("w5"),
            case=waves.get("case") or gate.get("wave_case") or row.get("wave_case"),
            ls_wave=gate.get("row_ls_wave"),
        )
    case = (
        (wp.get("case") if wp else None)
        or gate.get("wave_case")
        or row.get("wave_case")
        or ""
    )
    ls_wave = (wp.get("ls_wave") if wp else None) or gate.get("row_ls_wave") or ""
    return wp or {}, str(case or ""), str(ls_wave or "")


def _draw_five_wave_ihs(ax, high, low, row: dict) -> None:
    """镜像做空五浪标注：IHS 推动浪画在低点，回撤浪画在高点。只用已有 wave 字段。"""
    wp, case, _ls_wave = _wave_bundle(row)
    if not wp or wp.get("p0") is None:
        return
    if case == "情形甲":
        ls_tag, h_tag, rs_tag = "左肩=3浪", "头=5浪", "右肩=五浪后反弹"
        specs = [
            ("p0", "起", "起点", False),   # IHS: start at high
            ("w1", "1", "1浪", True),
            ("w2", "2", "2浪高", False),
            ("w3", "3", "3浪(=左肩)", True),
            ("w4", "4", "4浪高", False),
            ("w5", "5", "5浪(=头)", True),
        ]
    else:
        # 情形乙 / 默认：左肩=1浪、头=3浪、右肩=5浪（与门一致）
        ls_tag, h_tag, rs_tag = "左肩=1浪", "头=3浪", "右肩=5浪"
        specs = [
            ("p0", "起", "起点", False),
            ("w1", "1", "1浪(=左肩)", True),
            ("w2", "2", "2浪高", False),
            ("w3", "3", "3浪(=头)", True),
            ("w4", "4", "4浪高", False),
            ("w5", "5", "5浪(=右肩)", True),
        ]

    n = len(high)
    raw = []
    for key, short, long_lab, is_trough in specs:
        i = wp.get(key)
        if i is None:
            continue
        try:
            i = int(i)
        except (TypeError, ValueError):
            continue
        if i < 0 or i >= n:
            continue
        y = float(low[i]) if is_trough else float(high[i])
        raw.append((i, y, short, long_lab))
    if len(raw) < 2:
        return

    ax.plot(
        [p[0] for p in raw], [p[1] for p in raw],
        color="#6c757d", linewidth=1.0, linestyle="--", alpha=0.85, zorder=5,
        gid="ihs_five_wave_path",
    )
    for i, y, short, _long in raw:
        sc = ax.scatter([i], [y], s=22, color="#495057", zorder=6,
                        edgecolors="white", linewidths=0.4)
        sc.set_gid(f"ihs_five_wave_dot:{short}")

    # 短号标在浪点旁：低点浪（1/3/5）放在点的左上，避开下方「左肩/头/右肩」；
    # 高点浪（起/2/4）放在点的右下，避开上方「左颈/右颈」。不在左侧另放说明框。
    trough_keys = set()
    for key, short, long_lab, is_trough in specs:
        if is_trough:
            trough_keys.add(short)
    for i, y, short, _long in raw:
        if short in trough_keys:
            dx, dy, ha, va = -10, 12, "right", "bottom"
        else:
            dx, dy, ha, va = 10, -12, "left", "top"
        an = ax.annotate(
            short, (i, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=16, fontweight="bold", color="#1d3557",
            fontproperties=FONT, zorder=11,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#fff3bf", edgecolor="#1d3557",
                      linewidth=0.5, alpha=0.95),
        )
        an.set_gid(f"ihs_five_wave_label:{short}")


def _draw_momentum_ihs(ax_rsi, ax_mh, df: pd.DataFrame, idx, row: dict) -> None:
    """RSI / MACD 面板，布局对齐做空；异常只跳过。"""
    try:
        n = len(df)
        rsi = df["rsi"].to_numpy(dtype=float) if "rsi" in df.columns else np.full(n, np.nan)
        mh = df["macd_hist"].to_numpy(dtype=float) if "macd_hist" in df.columns else np.full(n, np.nan)
        ax_rsi.plot(idx, rsi[idx], color="#6a4c93", lw=1.0)
        for lv, ls in ((70, ":"), (50, "-"), (30, ":")):
            ax_rsi.axhline(lv, color="grey", lw=0.6, ls=ls)
        ax_rsi.set_ylabel("RSI14", fontsize=8)
        ax_rsi.grid(True, alpha=0.2)
        mhi = np.nan_to_num(mh[idx])
        ax_mh.bar(idx, mhi, color=np.where(mhi >= 0, "#2a9d8f", "#c1121f"), width=0.8)
        ax_mh.axhline(0, color="grey", lw=0.6)
        if "macd" in df.columns:
            ax_mh.plot(idx, df["macd"].to_numpy(dtype=float)[idx],
                       color="#1d3557", lw=1.0, label="DIF")
        if "macd_sig" in df.columns:
            ax_mh.plot(idx, df["macd_sig"].to_numpy(dtype=float)[idx],
                       color="#e76f51", lw=1.0, label="DEA")
        ax_mh.set_ylabel("MACD", fontproperties=FONT, fontsize=8)
        ax_mh.grid(True, alpha=0.2)
        finite_hist = [float(v) for v in mhi if np.isfinite(v)]
        if finite_hist:
            lo_h, hi_h = min(finite_hist), max(finite_hist)
            pad_h = max((hi_h - lo_h) * 0.22, 1e-9)
            ax_mh.set_ylim(lo_h - pad_h, hi_h + pad_h)
        if "macd" in df.columns or "macd_sig" in df.columns:
            ax_mh.legend(fontsize=7, loc="upper left")

        # 在 L/H/R 标注指标值（不定肩）
        cols = {"LS": "#457b9d", "H": "#e9c46a", "RS": "#e76f51"}
        pivots = []
        for lab, key in (("LS", "L"), ("H", "H"), ("RS", "R")):
            try:
                i = int(row[key])
            except (TypeError, ValueError, KeyError):
                continue
            if i < 0 or i >= n or not (idx[0] <= i <= idx[-1]):
                continue
            pivots.append((lab, i, cols[lab]))
        for lab, i, col in pivots:
            if np.isfinite(rsi[i]):
                ax_rsi.scatter([i], [rsi[i]], s=22, color=col, zorder=5,
                               edgecolors="k", linewidths=0.3)
                ax_rsi.annotate(f"{lab} {rsi[i]:.1f}", (i, rsi[i]), xytext=(0, 5),
                                textcoords="offset points", ha="center", fontsize=7, color="k")
            if np.isfinite(mh[i]):
                ax_mh.scatter([i], [mh[i]], s=22, color=col, zorder=5,
                              edgecolors="k", linewidths=0.3)
                try:
                    import chart_payload_spec as CPS
                    CPS.annotate_macd_pivot(ax_mh, i, mh[i], lab, gid=f"ihs_macd_pivot:{lab}")
                except Exception:
                    yoff = 11 if float(mh[i]) >= 0 else -13
                    ax_mh.annotate(
                        f"{lab} {mh[i]:.3g}", (i, mh[i]), xytext=(0, yoff),
                        textcoords="offset points", ha="center",
                        va=("bottom" if float(mh[i]) >= 0 else "top"),
                        fontsize=7, color="k",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                    )

        ax_rsi.text(
            0.01, 0.06, READONLY_INDICATOR_NOTE,
            transform=ax_rsi.transAxes, fontproperties=FONT, fontsize=7.5, color="#333",
            zorder=6, gid="ihs_readonly_indicator_note",
        )
    except Exception as e:
        print(f"  ihs momentum panel skipped: {type(e).__name__} {e}", flush=True)



def ihs_volume_ratio_brief(row: dict) -> str:
    """Compact 量能几比几 text for the top decision bar."""
    try:
        import chart_payload_spec as CPS
        brief = CPS.volume_ratio_brief(row)
        if brief and "未核到" not in brief:
            return brief
    except Exception:
        pass
    lines = _ratio_lines_ihs(row)
    if lines:
        brief = "；".join(str(x) for x in lines[:2])
        return f"量能几比几 {brief}"
    adv = row.get("volume_advance") or row.get("volume_advance_sets")
    if isinstance(adv, dict) and adv.get("comparisons"):
        comps = adv.get("comparisons") or {}
        bits = []
        for k in ("row1", "row2"):
            item = comps.get(k)
            if isinstance(item, dict) and item.get("text"):
                bits.append(str(item["text"]))
            elif item:
                bits.append(str(item))
        if bits:
            return "量能几比几 " + "；".join(bits)
    return "量能几比几 未核到"


def ihs_decision_bar_text(row: dict, tf_label: str = "15m") -> str:
    """IHS top bar: 颈线夹角、盈亏比、五浪纯标注、量能几比几. Display only."""
    exch = row.get("exchange_cn") or row.get("exchange") or ""
    sym = row.get("symbol") or ""
    ang = row.get("neck_standard_angle_deg")
    try:
        ang_s = f"{float(ang):+.1f}°" if ang is not None and np.isfinite(float(ang)) else "—"
    except (TypeError, ValueError):
        ang_s = "—"
    rr = row.get("rr") if row.get("rr") is not None else row.get("rr_est")
    if rr is None:
        rr = row.get("chart_display_rr")
    if rr is None:
        try:
            entry = float(row.get("official_entry") or row.get("entry") or row.get("neck"))
            stop = float(row.get("stop"))
            tp1 = float(row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
            risk = entry - stop
            if risk > 0:
                rr = (tp1 - entry) / risk
            elif abs(entry - stop) > 0:
                rr = abs(tp1 - entry) / abs(entry - stop)
        except (TypeError, ValueError):
            rr = None
    try:
        rr_s = f"{float(rr):.2f}" if rr is not None and np.isfinite(float(rr)) else "—"
    except (TypeError, ValueError):
        rr_s = "—"
    try:
        import chart_payload_spec as CPS
        wave_s = CPS.wave_annotate_text(row)
        score_s = CPS.chart_score_line(row)
    except Exception:
        wc = row.get("wave_case") or (row.get("notify_structure_gate") or {}).get("wave_case") or "未判定"
        wave_s = f"五浪 {wc}"
        score_s = "形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"
    name = f"{exch} {sym}  {tf_label}".strip()
    return (
        f"{name}    夹角 {ang_s}    盈亏比 {rr_s}    {wave_s}    "
        f"{ihs_volume_ratio_brief(row)}    纸面 · 未验证\n"
        f"{score_s}"
    )


def _ratio_lines_ihs(row: dict) -> list[str]:
    """一段一行，文字取信号里已有的段内红绿标注，不另算。"""
    legs = row.get("intra_leg_legs") or {}
    order = ["左肩↓", "头↓", "右肩↓", "左肩↑", "头↑", "右肩↑"]
    lines = []
    if isinstance(legs, dict) and legs:
        for k in order:
            item = legs.get(k)
            if isinstance(item, dict) and item.get("text"):
                lines.append(str(item["text"]))
    if lines:
        return lines
    short = row.get("four_layer_intra_leg_short_label")
    if short:
        return [str(short)]
    return []


def _draw_ratio_panel_ihs(ax_ratio, row: dict) -> None:
    """独立窄面板，画法对齐做空 ax_ratio：标题一行 + 每行一条，不换行、不叠字。"""
    ax_ratio.set_ylim(0, 1)
    ax_ratio.set_yticks([])
    ax_ratio.set_xticks([])
    ax_ratio.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
    for sp in ax_ratio.spines.values():
        sp.set_visible(False)
    title = ax_ratio.text(
        0.0, 0.97, "量能几比几（只标注，不是通知门，未验证）",
        transform=ax_ratio.transAxes, fontproperties=FONT, fontsize=7.5,
        color="#555", ha="left", va="top", clip_on=False,
    )
    title.set_gid("ihs_ratio_title")
    lines = _ratio_lines_ihs(row)
    if not lines:
        adv = row.get("volume_advance") if isinstance(row.get("volume_advance"), dict) else {}
        comps = adv.get("comparisons") if isinstance(adv.get("comparisons"), dict) else {}
        for key in ("row1", "row2", "row3", "row4", "row5"):
            item = comps.get(key)
            if isinstance(item, dict) and item.get("text"):
                lines.append(str(item["text"]))
            elif isinstance(item, str) and item.strip():
                lines.append(item.strip())
    if not lines:
        miss = ax_ratio.text(0.01, 0.5, "量能几比几  未核到", transform=ax_ratio.transAxes,
                             fontproperties=FONT, fontsize=8, color="#555", va="center")
        miss.set_gid("hs_ratio_rows")
        return
    # Keep rows readable: title sits inside the pane, lines stay off the edges.
    top, step = 0.78, 0.145
    for i, ln in enumerate(lines):
        txt = ax_ratio.text(
            0.0, top - i * step, ln, transform=ax_ratio.transAxes,
            fontproperties=FONT, fontsize=7.6, color="#222", va="center", ha="left",
            clip_on=False,
        )
        txt.set_gid(f"hs_ratio_row:{i+1}")


def _separate_last_bar_price_labels(ax) -> None:
    """Nudge the last-bar CST label when it collides with TP1 / entry / stop / reclaim."""
    last = None
    others = []
    for t in list(ax.texts):
        gid = t.get_gid() or ""
        text = t.get_text() or ""
        if gid == "ihs_last_bar_cst":
            last = t
        elif gid in {"ihs_tp1", "ihs_entry", "ihs_stop", "ihs_reclaim"} or text.startswith("颈线"):
            others.append(t)
    if last is None or not others:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lb = last.get_window_extent(rend)
    hits = [o for o in others if lb.overlaps(o.get_window_extent(rend))]
    if not hits:
        return
    x, y = last.xyann if hasattr(last, "xyann") else (0, 14)
    for dx, dy in (
        (0, 16), (0, 24), (0, 32), (0, -16), (0, -24),
        (-18, 14), (-28, 14), (-18, 24), (-28, 22), (-36, 18),
        (-18, -16), (-28, -20),
    ):
        last.xyann = (x + dx, y + dy)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        lb2 = last.get_window_extent(rend)
        if not any(lb2.overlaps(o.get_window_extent(rend)) for o in others):
            return
    # Last resort: keep the left/up shift so the latest-bar stamp stays readable.
    last.xyann = (x - 28, y + 22)


def _separate_neck_entry_labels(ax) -> None:
    """右侧「颈线」与「入场」价签若重叠，只挪颈线文字。"""
    neck = entry = None
    for t in ax.texts:
        s = t.get_text() or ""
        if s.startswith("颈线 "):
            neck = t
        elif (t.get_gid() or "") == "ihs_entry":
            entry = t
    if neck is None or entry is None:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    nb = neck.get_window_extent(rend)
    eb = entry.get_window_extent(rend)
    if not nb.overlaps(eb):
        return
    # 入场不动。颈线文字上移到入场价签上方。
    neck.set_va("bottom")
    x, y = neck.get_position()
    # 用点数偏移
    neck.set_position((x, y))
    shift = (eb.y1 - nb.y0) + 3
    neck.set_transform(neck.get_transform())
    neck.xyann = None
    from matplotlib.transforms import offset_copy
    neck.set_transform(offset_copy(ax.transData, fig=fig, x=0, y=shift, units="dots"))



def _compact_candle_legend(body: str) -> str:
    lines = [ln.strip() for ln in str(body).splitlines() if ln.strip()]
    if not lines:
        return ""
    if lines[0].startswith("K线形态"):
        items = lines[1:]
    else:
        items = lines
    # 两行以内，放进价格窗和成交量之间的窄缝
    if len(items) <= 3:
        return "K线形态　" + "　".join(items)
    mid = (len(items) + 1) // 2
    return "K线形态　" + "　".join(items[:mid]) + chr(10) + "　".join(items[mid:])


def _place_candle_legend_below_price(fig, ax, ax_vol, df) -> None:
    """K线形态清单移到价格窗下方、成交量上方的空白带，不盖蜡烛，也不压成交量柱。"""
    leg = None
    for t in ax.texts:
        if t.get_gid() == "hs_candle_pattern_legend" and t.get_visible():
            leg = t
            break
    if leg is None:
        # 可能已经挪过
        return
    body = _compact_candle_legend(leg.get_text())
    leg.set_visible(False)
    pos_p = ax.get_position()
    pos_v = ax_vol.get_position()
    gap_needed = 0.052
    cur_gap = pos_p.y0 - pos_v.y1
    if cur_gap < gap_needed:
        grow = gap_needed - cur_gap
        ax.set_position([pos_p.x0, pos_p.y0 + grow * 0.30, pos_p.width, pos_p.height - grow * 0.30])
        shift = grow * 0.70
        for other in fig.axes:
            if other is ax:
                continue
            op = other.get_position()
            if op.x0 > 0.74:
                continue
            other.set_position([op.x0, max(0.015, op.y0 - shift), op.width, max(0.04, op.height - shift * 0.15)])
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pb = ax.get_window_extent(rend)
    vb = ax_vol.get_window_extent(rend)
    gap_top = pb.y0
    gap_bot = vb.y1
    inv = fig.transFigure.inverted()
    x_fig, _ = inv.transform((pb.x0 + 4, gap_top))
    txt = fig.text(
        x_fig, 0.5, body, ha="left", va="center",
        fontsize=6.4, color="#495057", fontproperties=FONT, linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#ced4da",
                  linewidth=0.5, alpha=0.96),
        zorder=10, clip_on=False,
    )
    txt.set_gid("hs_candle_pattern_legend_moved")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = txt.get_window_extent(rend)
    avail = gap_top - gap_bot
    if bb.height > avail - 2 and avail > 8:
        txt.set_fontsize(max(5.4, 6.4 * (avail - 2) / bb.height))
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        bb = txt.get_window_extent(rend)
    mid = (gap_top + gap_bot) / 2
    y_fig = inv.transform((0, mid))[1]
    txt.set_position((x_fig, y_fig))


def _fit_ratio_row6(fig) -> None:
    """分数板叠加的段内短标签留在量能面板内，不掉进 RSI。"""
    rax = None
    for ax in fig.axes:
        if any((t.get_gid() or "").startswith("hs_ratio_row:") for t in ax.texts):
            rax = ax
            break
    if rax is None:
        return
    rows = []
    row6 = None
    for t in rax.texts:
        g = t.get_gid() or ""
        if g.startswith("hs_ratio_row:") and g.split(":")[-1].isdigit():
            rows.append((int(g.split(":")[-1]), t))
        elif g == "four_layer_intra_leg_row6":
            row6 = t
    if row6 is None or not rows:
        return
    rows.sort()
    n = len(rows) + 1
    top, bot = 0.88, 0.06
    step = (top - bot) / max(n - 1, 1)
    for i, (_, t) in enumerate(rows):
        t.set_position((0.0, top - i * step))
        t.set_fontsize(7.1)
    row6.set_position((0.0, top - len(rows) * step))
    row6.set_fontsize(7.1)
    row6.set_clip_on(False)


def plot_ihs_long(df: pd.DataFrame, row: dict, out_path: Path, *,
                  title_extra: str = "", tf_label: str = "15m") -> Path:
    df = _ensure_indicators(df)
    try:
        import chart_payload_spec as CPS
        CPS.hydrate_chart_display(row, df, side="long")
    except Exception as e:
        print(f"  ihs chart display hydrate skipped: {type(e).__name__} {e}", flush=True)
    n = len(df)
    L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
    lt, rt = int(row["lt"]), int(row["rt"])
    y1, y2 = float(row["y1"]), float(row["y2"])
    break_i = row.get("break_i")
    if break_i is None:
        break_i = row.get("t")
    try:
        break_i = int(break_i) if break_i is not None else R
    except (TypeError, ValueError):
        break_i = R
    # 窗口：含五浪起点，右端截到破位棒（+少量边距仅便于价签，不用于改浪）
    wp, _case, _ = _wave_bundle(row)
    p0 = wp.get("p0")
    left_candidates = [min(L, lt) - 8]
    if p0 is not None:
        try:
            left_candidates.append(int(p0) - 2)
        except (TypeError, ValueError):
            pass
    left = max(0, min(left_candidates))
    # 主周期出图右边界延至最新确认棒，不再硬截在破位棒后 2 根。
    right = n - 1
    if right < max(R, break_i):
        right = min(n - 1, max(R, break_i))
    if right - left > 300:
        left = max(0, right - 300)
    idx = np.arange(left, right + 1)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    fig, (ax, ax_vol, ax_ratio, ax_rsi, ax_mh) = plt.subplots(
        5, 1, figsize=(13.2, 11.4), dpi=120, sharex=True,
        gridspec_kw={"height_ratios": [3.45, 0.98, 0.92, 0.92, 0.98], "hspace": 0.10},
    )
    wick_segs = []
    bodies = []
    body_colors = []
    for i in idx:
        up = c[i] >= o[i]
        col = "#2a9d8f" if up else "#c1121f"
        wick_segs.append(((i, l[i]), (i, h[i])))
        body_lo, body_hi = min(o[i], c[i]), max(o[i], c[i])
        height = max(body_hi - body_lo, (h[i] - l[i]) * 0.002 + 1e-12)
        bodies.append([
            (i - 0.32, body_lo), (i + 0.32, body_lo),
            (i + 0.32, body_lo + height), (i - 0.32, body_lo + height),
        ])
        body_colors.append(col)
    ax.add_collection(LineCollection(wick_segs, colors=body_colors, linewidths=0.9, zorder=2))
    ax.add_collection(PolyCollection(
        bodies, facecolors=body_colors, edgecolors=body_colors, linewidths=0.4, zorder=3,
    ))

    # Structure polyline on lows: L -> lt(high) -> H -> rt(high) -> R
    xs = [L, lt, H, rt, R]
    ys = [float(l[L]), y1, float(l[H]), y2, float(l[R])]
    ax.plot(xs, ys, color="#e63946", lw=1.8, zorder=5)
    ax.scatter(xs, ys, s=36, color="#e63946", zorder=6, edgecolors="k", linewidths=0.3)

    import chart_cst_time as CCT
    peaks = [
        (L, float(l[L]), "左肩", "#3d5a80", "L"),
        (H, float(l[H]), "头", "#c9a227", "H"),
        (R, float(l[R]), "右肩", "#e76f51", "R"),
    ]
    for x, y, lab, col, kind in peaks:
        ax.scatter([x], [y], s=58, color=col, zorder=7, edgecolors="k", linewidths=0.35)
        ts = CCT.bar_open_ts(df, x)
        an = CCT.annotate_peak_cst(
            ax, x, y, lab, ts, side="long", color=col, font=FONT,
            gid=f"ihs_peak_label:{kind}", fontsize=9.0,
        )
        if an is None:
            ax.annotate(lab, (x, y), xytext=(0, -12), textcoords="offset points",
                        ha="center", va="top", color=col, fontproperties=FONT, fontsize=9.5, zorder=8)

    for x, y, lab, col in ((lt, y1, "左颈", "#457b9d"), (rt, y2, "右颈", "#457b9d")):
        ax.scatter([x], [y], s=36, color=col, zorder=6, edgecolors="k", linewidths=0.3)
        ax.annotate(lab, (x, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", va="bottom", color=col, fontproperties=FONT, fontsize=8.0, zorder=8)

    # 五浪路径（已有字段）
    _draw_five_wave_ihs(ax, h, l, row)

    # t505：起点/峰谷/终点 K 线形态（只标注）
    try:
        import candle_pattern_labels as CPL
        if row.get("candle_pattern_labels") is None:
            CPL.annotate_row_candle_patterns(row, df)
        CPL.draw_labels_on_ax(ax, df, row, font=FONT, zorder=9)
    except Exception:
        pass

    # Neckline through lt/rt extended to right
    x_neck = np.arange(lt, right + 1)
    y_neck = np.array([_neck_at(lt, y1, rt, y2, x) for x in x_neck])
    ax.plot(x_neck, y_neck, color="#1d3557", lw=1.4, ls="-", zorder=4)
    ang = row.get("neck_standard_angle_deg")
    ang_s = f"{float(ang):+.1f}°" if isinstance(ang, (int, float)) and np.isfinite(ang) else "—"
    ax.text(right + 0.6, float(y_neck[-1]), f"颈线 {ang_s}", color="#1d3557",
            fontproperties=FONT, fontsize=8.5, va="center", ha="left", zorder=7, clip_on=False)

    from render_ltf_status_chart import fmt_chart_px as _fmt_cpx
    entry = row.get("entry") or row.get("official_entry") or row.get("break_level") or row.get("neck")
    stop = row.get("stop")
    tp1 = row.get("target_1h") or row.get("t1")
    _hline(ax, entry, "#1d3557", f"入场  {_fmt_cpx(entry)}", right, left, "ihs_entry")
    _hline(ax, stop, "#c1121f", f"止损  {_fmt_cpx(stop)}", right, left, "ihs_stop")
    _hline(ax, tp1, "#2a9d8f", f"TP1  {_fmt_cpx(tp1)}", right, left, "ihs_tp1")
    # T-98：在倒头肩主周期图上画出并标注当前站回线价位（多空镜像：min(外延颈线, 官方入场)）
    _rl_v = row.get("reclaim_line")
    if _rl_v is None and lt is not None and rt is not None and rt != lt and row.get("y1") is not None and row.get("y2") is not None:
        try:
            _nk_end = float(row["y1"]) + (float(row["y2"]) - float(row["y1"])) / float(rt - lt) * float(right - lt)
            _rl_v = min(_nk_end, float(entry)) if entry is not None else _nk_end
        except Exception:
            _rl_v = None
    if _rl_v is not None:
        ax.hlines(float(_rl_v), left, right, colors="#e07a00", linestyles="--", linewidth=1.1, alpha=0.88, zorder=4)
        _an_rl = ax.annotate(
            f"站回线  {_fmt_cpx(_rl_v)}",
            xy=(right, float(_rl_v)), xytext=(4, -9), textcoords="offset points",
            va="top", ha="left", fontsize=8.0, color="#b85d00", fontproperties=FONT, zorder=9,
            bbox=dict(boxstyle="round,pad=0.12", fc="#fff3e0", ec="#e07a00", lw=0.6, alpha=0.92),
        )
        _an_rl.set_gid("ihs_reclaim")

    rr = row.get("rr") if row.get("rr") is not None else row.get("rr_est")
    try:
        rr_s = f"{float(rr):.2f}" if rr is not None and np.isfinite(float(rr)) else "—"
    except (TypeError, ValueError):
        rr_s = "—"
    wc = row.get("wave_case") or (row.get("notify_structure_gate") or {}).get("wave_case") or "—"
    chip = ihs_decision_bar_text(row, tf_label)
    board = row.get("score100_board_lines") or row.get("score100_summary_lines")
    if isinstance(board, (list, tuple)) and board:
        fl = "\n".join(str(x) for x in board)
        fl_prefix = ""
        multi_fl = True
    else:
        try:
            import symmetry_select_and_score100 as S100
            fl = S100.public_score_line(row, prefix=False) or row.get("score100_summary_line") or "—"
        except Exception:  # noqa: BLE001
            fl = row.get("score100_summary_line") or "—"
        fl_prefix = ""
        multi_fl = False
    exch = row.get("exchange_cn") or row.get("exchange") or ""
    sym = row.get("symbol") or ""
    tb = ax.text(0.01, 0.985, chip, transform=ax.transAxes, fontproperties=FONT, fontsize=8.2,
            color="#222", va="top", ha="left", linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cfcfcf",
                      alpha=0.92, lw=0.6), zorder=9)
    tb.set_gid("ihs_decision_bar")
    # 旧右下角板保留作回退；有右侧分数板时 overlay 会移除
    if fl and fl != "—":
        body = f"{fl_prefix}{fl}"
        if "未验证" not in body:
            body = body + ("\n（只标注，未验证）" if multi_fl else "（只标注，未验证）")
        ax.text(0.99, 0.02, body, transform=ax.transAxes,
                fontproperties=FONT, fontsize=(7.2 if multi_fl else 8.0), color="#111",
                va="bottom", ha="right", linespacing=1.25,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#bdbdbd",
                          alpha=0.96, lw=0.7), zorder=9)

    # Volume
    if "volume" in df.columns:
        vol = df["volume"].to_numpy(float)
        cols = ["#2a9d8f" if c[i] >= o[i] else "#c1121f" for i in idx]
        ax_vol.bar(idx, vol[idx], color=cols, width=0.7, zorder=2)
    ax_vol.set_ylabel("成交量", fontproperties=FONT, fontsize=9)

    _draw_ratio_panel_ihs(ax_ratio, row)
    _draw_momentum_ihs(ax_rsi, ax_mh, df, idx, row)

    ax.set_ylabel("价格", fontproperties=FONT, fontsize=9)
    extra = str(title_extra or "").replace("候选统一出图", "").strip()
    title = f"{exch} {sym}  {tf_label}  倒头肩做多  {extra}".strip()
    ax.set_title(title, fontproperties=FONT, fontsize=13, pad=8)
    ax.grid(True, alpha=0.25)
    ax_vol.grid(True, alpha=0.2)

    # x ticks on bottom panel
    tick_ax = ax_mh
    if "dt" in df.columns:
        times = pd.to_datetime(df["dt"], utc=True).dt.tz_convert("Asia/Shanghai")
        tick_pos = list(range(left, right + 1, max(1, (right - left) // 8)))
        tick_ax.set_xticks(tick_pos)
        tick_ax.set_xticklabels([times.iloc[i].strftime("%m-%d %H:%M") for i in tick_pos],
                               rotation=20, ha="right", fontsize=7.5)
    ymin = min(float(np.nanmin(l[idx])), float(stop or np.nanmin(l[idx])))
    ymax = max(float(np.nanmax(h[idx])), float(tp1 or np.nanmax(h[idx])))
    rng = max(ymax - ymin, 1e-9)
    ax.set_ylim(ymin - 0.24 * rng, ymax + 0.18 * rng)
    ax.set_xlim(left - 1, right + 11)
    try:
        CCT.annotate_last_bar_cst(
            ax, right, float(h[right]), float(l[right]), CCT.bar_open_ts(df, right),
            side="long", font=FONT, gid="ihs_last_bar_cst",
        )
        CCT.expand_xlim_right(ax, extra=1.6)
    except Exception as e:
        print(f"  last-bar CST label skipped: {type(e).__name__} {e}", flush=True)

    try:
        import four_layer_chart_overlay as FLCH
        FLCH.draw_overlay(fig, row)
    except Exception as e:
        print(f"  score board overlay skipped: {type(e).__name__} {e}", flush=True)
    # K线形态清单在 fig.savefig 时才生成，必须在那之后再挪，否则会被重新画回价格窗左侧。
    _prev_save = fig.savefig
    def _savefig_then_move(*a, **k):
        pend = getattr(fig, "_cpl_pending", None)
        if pend is not None and not getattr(fig, "_cpl_done", False):
            fig._cpl_done = True
            try:
                import candle_pattern_labels as CPL
                CPL._layout_labels(pend[0], pend[1], pend[2], font=pend[3],
                                   zorder=pend[4], fontsize=pend[5])
            except Exception as e:
                print(f"  candle pattern layout skipped: {type(e).__name__} {e}", flush=True)
        try:
            _place_candle_legend_below_price(fig, ax, ax_vol, df)
        except Exception as e:
            print(f"  candle legend move skipped: {type(e).__name__} {e}", flush=True)
        try:
            _separate_neck_entry_labels(ax)
        except Exception as e:
            print(f"  neck/entry label split skipped: {type(e).__name__} {e}", flush=True)
        try:
            _separate_last_bar_price_labels(ax)
        except Exception as e:
            print(f"  last-bar/price label split skipped: {type(e).__name__} {e}", flush=True)
        return _prev_save(*a, **k)
    fig.savefig = _savefig_then_move
    try:
        _fit_ratio_row6(fig)
    except Exception as e:
        print(f"  ratio row6 fit skipped: {type(e).__name__} {e}", flush=True)
    try:
        _separate_neck_entry_labels(ax)
    except Exception as e:
        print(f"  neck/entry label split skipped: {type(e).__name__} {e}", flush=True)
    try:
        _separate_last_bar_price_labels(ax)
    except Exception as e:
        print(f"  last-bar/price label split skipped: {type(e).__name__} {e}", flush=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
