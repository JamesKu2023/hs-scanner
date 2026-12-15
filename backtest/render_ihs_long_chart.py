"""倒头肩做多简化出图（隔离候选）。

对齐做空简化决策图要素：左肩/头/右肩点、颈线与夹角、入场/止损/TP1、盈亏比、五浪情形。
不改认肩生产代码；只读 df + row 画 PNG。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

FONT = None
for fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
):
    if Path(fp).exists():
        FONT = font_manager.FontProperties(fname=fp)
        break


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


def plot_ihs_long(df: pd.DataFrame, row: dict, out_path: Path, *,
                  title_extra: str = "", tf_label: str = "15m") -> Path:
    n = len(df)
    L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
    lt, rt = int(row["lt"]), int(row["rt"])
    y1, y2 = float(row["y1"]), float(row["y2"])
    left = max(0, min(L, lt) - 8)
    right = min(n - 1, max(R, int(row.get("break_i") or row.get("t") or R)) + 10)
    if right - left > 300:
        left = max(0, right - 300)
    idx = np.arange(left, right + 1)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    fig, (ax, ax_vol) = plt.subplots(
        2, 1, figsize=(13.0, 8.6), dpi=130, sharex=True,
        gridspec_kw={"height_ratios": [3.6, 1.0], "hspace": 0.06},
    )
    for i in idx:
        up = c[i] >= o[i]
        col = "#2a9d8f" if up else "#c1121f"
        ax.vlines(i, l[i], h[i], color=col, lw=0.9, zorder=2)
        body_lo, body_hi = min(o[i], c[i]), max(o[i], c[i])
        height = max(body_hi - body_lo, (h[i] - l[i]) * 0.002 + 1e-12)
        ax.add_patch(Rectangle((i - 0.32, body_lo), 0.64, height,
                               facecolor=col, edgecolor=col, lw=0.4, zorder=3))

    # Structure polyline on lows: L -> lt(high) -> H -> rt(high) -> R
    xs = [L, lt, H, rt, R]
    ys = [float(l[L]), y1, float(l[H]), y2, float(l[R])]
    ax.plot(xs, ys, color="#e63946", lw=1.8, zorder=5)
    ax.scatter(xs, ys, s=36, color="#e63946", zorder=6, edgecolors="k", linewidths=0.3)

    peaks = [
        (L, float(l[L]), "左肩", "#3d5a80"),
        (H, float(l[H]), "头", "#c9a227"),
        (R, float(l[R]), "右肩", "#e76f51"),
    ]
    for x, y, lab, col in peaks:
        ax.scatter([x], [y], s=58, color=col, zorder=7, edgecolors="k", linewidths=0.35)
        ax.annotate(lab, (x, y), xytext=(0, -12), textcoords="offset points",
                    ha="center", va="top", color=col, fontproperties=FONT, fontsize=9.5, zorder=8)

    # 颈峰点（谷角色对调后的 lt/rt）短标
    for x, y, lab, col in ((lt, y1, "左颈", "#457b9d"), (rt, y2, "右颈", "#457b9d")):
        ax.scatter([x], [y], s=36, color=col, zorder=6, edgecolors="k", linewidths=0.3)
        ax.annotate(lab, (x, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", va="bottom", color=col, fontproperties=FONT, fontsize=8.0, zorder=8)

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

    entry = row.get("entry") or row.get("official_entry") or row.get("break_level") or row.get("neck")
    stop = row.get("stop")
    tp1 = row.get("target_1h") or row.get("t1")
    _hline(ax, entry, "#1d3557", f"入场  {entry}", right, left, "ihs_entry")
    _hline(ax, stop, "#c1121f", f"止损  {stop}", right, left, "ihs_stop")
    _hline(ax, tp1, "#2a9d8f", f"TP1  {tp1}", right, left, "ihs_tp1")

    rr = row.get("rr") if row.get("rr") is not None else row.get("rr_est")
    try:
        rr_s = f"{float(rr):.2f}" if rr is not None and np.isfinite(float(rr)) else "—"
    except (TypeError, ValueError):
        rr_s = "—"
    wc = row.get("wave_case") or (row.get("notify_structure_gate") or {}).get("wave_case") or "—"
    board = row.get("score100_board_lines") or row.get("score100_summary_lines")
    if isinstance(board, (list, tuple)) and board:
        fl = "\n".join(str(x) for x in board)
        fl_prefix = ""
        multi_fl = True
    else:
        fl = row.get("score100_summary_line") or row.get("four_layer_summary_line") or "—"
        fl_prefix = "" if row.get("score100_summary_line") else "四层 "
        multi_fl = False
    exch = row.get("exchange_cn") or row.get("exchange") or ""
    sym = row.get("symbol") or ""
    chip = f"{exch} {sym}  {tf_label}    夹角 {ang_s}    盈亏比 {rr_s}    五浪 {wc}    纸面 · 未验证"
    ax.text(0.01, 0.985, chip, transform=ax.transAxes, fontproperties=FONT, fontsize=9.0,
            color="#222", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cfcfcf",
                      alpha=0.92, lw=0.6), zorder=9)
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
    ax.set_ylabel("价格", fontproperties=FONT, fontsize=9)
    title = f"{exch} {sym}  {tf_label}  倒头肩做多  {title_extra}".strip()
    ax.set_title(title, fontproperties=FONT, fontsize=13, pad=8)
    ax.grid(True, alpha=0.25)
    ax_vol.grid(True, alpha=0.2)
    # x ticks as Shanghai time sparsely
    if "dt" in df.columns:
        times = pd.to_datetime(df["dt"], utc=True).dt.tz_convert("Asia/Shanghai")
        tick_pos = list(range(left, right + 1, max(1, (right - left) // 8)))
        ax_vol.set_xticks(tick_pos)
        ax_vol.set_xticklabels([times.iloc[i].strftime("%m-%d %H:%M") for i in tick_pos],
                               rotation=0, fontsize=7.5)
    ymin = min(float(np.nanmin(l[idx])), float(stop or np.nanmin(l[idx])))
    ymax = max(float(np.nanmax(h[idx])), float(tp1 or np.nanmax(h[idx])))
    rng = max(ymax - ymin, 1e-9)
    ax.set_ylim(ymin - 0.08 * rng, ymax + 0.10 * rng)
    ax.set_xlim(left - 1, right + 8)
    # t513 分数板：改画到右侧单独空白区（four_layer_chart_overlay），去掉价格栏右下角旧板
    try:
        import four_layer_chart_overlay as FLCH
        FLCH.draw_overlay(fig, row)
    except Exception as e:  # cosmetic only
        print(f"  score board overlay skipped: {type(e).__name__} {e}", flush=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
