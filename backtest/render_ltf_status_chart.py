#!/workspace/venv/bin/python
"""T-98: LTF Real-Time Counter-Attack Status Chart (dual-chart companion to HTF overview).

Renders a focused small-timeframe (15m->5m, 1H->15m, 4H->1H; short & long mirrored)
post-break real-time chart showing:
  - Price pane: candlesticks, EMA5, EMA10, BB20 mid-band, extended neckline,
    current reclaim line, right-shoulder defense line & official stop reference
    (smart y-scaling so klines are never squashed), trigger bar highlight & Chinese judgment box;
  - Volume pane: volume bars, right-shoulder average volume baseline, counter-attack vol ratio badge;
  - RSI14 pane: RSI14 curve + 50-axis;
  - MACD pane: DIF, DEA, histogram.

Display-only; never modifies hard gates or places orders.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import cjk_font as CJK

TZ8 = timezone(timedelta(hours=8))


def _load_cjk_font() -> FontProperties:
    return CJK.ensure_cjk_font()


FONT = _load_cjk_font()


def fmt_chart_px(v) -> str:
    """Clean price string without IEEE 754 float tails or scientific notation."""
    try:
        x = float(v)
        if not math.isfinite(x):
            return "—"
    except (TypeError, ValueError):
        return "—"
    ax = abs(x)
    if ax >= 1000:
        d = 2
    elif ax >= 100:
        d = 3
    elif ax >= 1:
        d = 4
    elif ax >= 0.0001:
        d = 6
    else:
        d = 8
    s = f"{x:.{d}f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).ewm(span=span, adjust=False).mean().to_numpy()


def _sma(arr: np.ndarray, win: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).rolling(win, min_periods=max(1, win // 2)).mean().to_numpy()


def _rsi14(arr: np.ndarray, period: int = 14) -> np.ndarray:
    s = pd.Series(arr, dtype=float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.to_numpy()


def _macd(arr: np.ndarray):
    dif = _ema(arr, 12) - _ema(arr, 26)
    dea = pd.Series(dif, dtype=float).ewm(span=9, adjust=False).mean().to_numpy()
    hist = dif - dea
    return dif, dea, hist


def _neck_price_at(meta: dict, t_ms: int) -> float | None:
    try:
        t1, t2 = int(meta["t1"]), int(meta["t2"])
        y1, y2 = float(meta["y1"]), float(meta["y2"])
        if t2 == t1:
            return None
        return y1 + (y2 - y1) / (t2 - t1) * (int(t_ms) - t1)
    except Exception:
        return None


def _separate_ltf_right_labels(ax) -> None:
    """Keep 站回线 and 颈线 right-edge labels from sitting on top of each other."""
    neck = reclaim = None
    for t in list(ax.texts) + list(getattr(ax, "artists", []) or []):
        gid = t.get_gid() or ""
        if gid == "ltf_neck_label":
            neck = t
        elif gid == "ltf_reclaim_label":
            reclaim = t
    if neck is None or reclaim is None:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    nb = neck.get_window_extent(rend)
    rb = reclaim.get_window_extent(rend)
    if not nb.overlaps(rb):
        return
    # Keep neck fixed; nudge reclaim vertically away from the neck label.
    shift = (nb.y1 - rb.y0) + 4.0 if rb.y0 <= nb.y0 else -((rb.y1 - nb.y0) + 4.0)
    if hasattr(reclaim, "xyann"):
        x, y = reclaim.xyann
        reclaim.xyann = (x, y + shift)
    else:
        x, y = reclaim.get_position()
        reclaim.set_position((x, y))


def plot_ltf_status_chart(df_ltf: pd.DataFrame, meta: dict, out_path: Path) -> Path:
    """Draw the LTF real-time counter-attack status chart and save PNG to out_path."""
    global FONT
    FONT = CJK.ensure_cjk_font()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if df_ltf is None or len(df_ltf) == 0:
        raise ValueError("df_ltf is empty")

    df = df_ltf.sort_values("open_time").reset_index(drop=True)
    ot = df["open_time"].astype("int64").to_numpy()
    o = df["open"].astype(float).to_numpy()
    h = df["high"].astype(float).to_numpy()
    l = df["low"].astype(float).to_numpy()
    c = df["close"].astype(float).to_numpy()
    v = df["volume"].astype(float).to_numpy() if "volume" in df.columns else np.zeros(len(df))

    # Indicators computed on full df before slicing to post-break window
    ema5_all = _ema(c, 5)
    ema10_all = _ema(c, 10)
    bb20_all = _sma(c, 20)
    rsi_all = _rsi14(c, 14)
    dif_all, dea_all, hist_all = _macd(c)

    # Focus window: ~12 bars before break bar tb up to latest bar
    tb = int(meta.get("tb") or 0)
    if tb > 0:
        post_idx = np.where(ot >= tb)[0]
        start_i = max(0, int(post_idx[0]) - 12) if len(post_idx) else max(0, len(df) - 60)
    else:
        start_i = max(0, len(df) - 60)
    # Keep at most 90 bars for crisp readability
    if len(df) - start_i > 90:
        start_i = len(df) - 90

    sl = slice(start_i, len(df))
    ot_w, o_w, h_w, l_w, c_w, v_w = ot[sl], o[sl], h[sl], l[sl], c[sl], v[sl]
    ema5, ema10, bb20 = ema5_all[sl], ema10_all[sl], bb20_all[sl]
    rsi, dif, dea, hist = rsi_all[sl], dif_all[sl], dea_all[sl], hist_all[sl]
    n = len(ot_w)
    xs = np.arange(n)

    side = str(meta.get("side") or "short").lower()
    is_long = (side == "long")
    symbol = str(meta.get("symbol") or "")
    exchange = str(meta.get("exchange") or "")
    htf_tf = str(meta.get("htf_tf") or meta.get("tf") or "15m").upper()
    ltf_tf = str(meta.get("ltf_tf") or "5m")

    # Right-shoulder average volume baseline (if not provided, fallback to MA20 of LTF vol)
    rs_avg_vol = meta.get("rs_avg_vol")
    if rs_avg_vol is None:
        rs_avg_vol = float(np.nanmean(v[-21:-1])) if len(v) > 5 else (float(np.nanmean(v)) if len(v) else None)
    else:
        rs_avg_vol = float(rs_avg_vol)

    # Trigger bar index in window
    trig_ms = meta.get("trigger_bar_ms")
    trig_i = None
    if trig_ms is not None:
        matches = np.where(ot_w == int(trig_ms))[0]
        if len(matches):
            trig_i = int(matches[0])
    if trig_i is None:
        trig_i = n - 1

    vol_ratio = meta.get("vol_ratio")
    if vol_ratio is None and rs_avg_vol and rs_avg_vol > 0 and 0 <= trig_i < n:
        vol_ratio = float(v_w[trig_i]) / float(rs_avg_vol)

    fig = plt.figure(figsize=(12.8, 8.2), dpi=135, facecolor="white")
    gs = fig.add_gridspec(4, 1, height_ratios=[3.6, 1.05, 0.95, 0.95], hspace=0.08)
    ax_p = fig.add_subplot(gs[0])
    ax_v = fig.add_subplot(gs[1], sharex=ax_p)
    ax_r = fig.add_subplot(gs[2], sharex=ax_p)
    ax_m = fig.add_subplot(gs[3], sharex=ax_p)

    # --- Candlesticks ---
    up_col, dn_col = "#2a9d8f", "#d62828"
    for i in range(n):
        col = up_col if c_w[i] >= o_w[i] else dn_col
        ax_p.plot([i, i], [l_w[i], h_w[i]], color=col, lw=0.95, zorder=3)
        lo_b = min(o_w[i], c_w[i])
        hi_b = max(o_w[i], c_w[i])
        body_h = max(hi_b - lo_b, (np.nanmax(h_w) - np.nanmin(l_w)) * 0.0018)
        ax_p.add_patch(Rectangle((i - 0.34, lo_b), 0.68, body_h, facecolor=col, edgecolor=col, lw=0.6, zorder=4))

    # --- Moving Averages: EMA5, EMA10, BB20 mid ---
    ax_p.plot(xs, ema5, color="#f77f00", lw=1.1, label="EMA5", zorder=5)
    ax_p.plot(xs, ema10, color="#3a86ff", lw=1.1, label="EMA10", zorder=5)
    ax_p.plot(xs, bb20, color="#8338ec", lw=1.15, ls="--", label="BB20中轨", zorder=5)

    # --- Extended Neckline ---
    nk_vals = [_neck_price_at(meta, int(t)) for t in ot_w]
    nk_now = nk_vals[-1] if nk_vals and nk_vals[-1] is not None else None
    if all(nv is not None for nv in nk_vals):
        ax_p.plot(xs, nk_vals, color="#264653", lw=1.4, ls="-", zorder=6)
        ax_p.annotate(
            f"颈线 {fmt_chart_px(nk_now)}",
            xy=(n - 1, float(nk_now)), xytext=(6, 0), textcoords="offset points",
            va="center", ha="left", fontsize=8.5, color="#264653", fontproperties=FONT,
            gid="ltf_neck_label",
        )

    # --- Reclaim line ---
    rl = meta.get("reclaim_line")
    if rl is None and nk_now is not None:
        ent = meta.get("entry") or meta.get("official_entry")
        if ent is not None:
            rl = min(float(nk_now), float(ent)) if is_long else max(float(nk_now), float(ent))
        else:
            rl = float(nk_now)
    if rl is not None:
        rl = float(rl)
        ax_p.axhline(rl, color="#e07a00", lw=1.35, ls="--", alpha=0.92, zorder=6)
        _dy_rl = -12 if (nk_now is not None and rl < float(nk_now)) else 12
        ax_p.annotate(
            f"站回线 {fmt_chart_px(rl)}",
            xy=(n - 1, rl), xytext=(6, _dy_rl), textcoords="offset points",
            va="center", ha="left", fontsize=8.8, color="#b85d00", fontproperties=FONT,
            bbox=dict(boxstyle="round,pad=0.16", fc="#fff3e0", ec="#e07a00", lw=0.7),
            gid="ltf_reclaim_label",
        )

    # --- Smart y-limits so klines are never squashed by far-away stop/RS ---
    p_lo = float(np.nanmin(l_w))
    p_hi = float(np.nanmax(h_w))
    if rl is not None:
        p_lo, p_hi = min(p_lo, rl), max(p_hi, rl)
    if nk_now is not None:
        p_lo, p_hi = min(p_lo, float(nk_now)), max(p_hi, float(nk_now))
    span_core = max(p_hi - p_lo, 1e-9)

    rs_val = float(meta["rs"]) if meta.get("rs") is not None else None
    stop_val = float(meta["stop"]) if meta.get("stop") is not None else None
    edge_notes = []

    for val, col, ls, lbl, gid in (
        (rs_val, "#d62828", "--", "右肩防线", "ltf_rs_label"),
        (stop_val, "#9d0208", ":", "官方止损", "ltf_stop_label"),
    ):
        if val is None:
            continue
        # Only expand y-axis if within 1.6x core kline range; otherwise annotate cleanly at edge
        if (p_lo - 1.6 * span_core) <= val <= (p_hi + 1.6 * span_core):
            ax_p.axhline(val, color=col, lw=1.1, ls=ls, alpha=0.85, zorder=5)
            ax_p.annotate(
                f"{lbl} {fmt_chart_px(val)}",
                xy=(n - 1, val), xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8.3, color=col, fontproperties=FONT, gid=gid,
            )
            p_lo, p_hi = min(p_lo, val), max(p_hi, val)
        else:
            arrow = "↓" if val < p_lo else "↑"
            edge_notes.append(f"{arrow} {lbl} {fmt_chart_px(val)}")

    pad_y = max(p_hi - p_lo, 1e-9) * 0.18
    ax_p.set_ylim(p_lo - pad_y, p_hi + pad_y)
    ax_p.set_xlim(-0.8, n + max(8.5, n * 0.15))

    if edge_notes:
        va_e = "bottom" if is_long else "top"
        y_e = 0.03 if is_long else 0.97
        ax_p.text(
            0.99, y_e, " ｜ ".join(edge_notes), transform=ax_p.transAxes,
            ha="right", va=va_e, fontsize=8.5, color="#9d0208", fontproperties=FONT,
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff0f0", ec="#d62828", lw=0.7),
        )

    # --- Highlight trigger bar & judgment box ---
    if 0 <= trig_i < n:
        for ax in (ax_p, ax_v, ax_r, ax_m):
            ax.axvspan(trig_i - 0.45, trig_i + 0.45, color="#ffb703", alpha=0.18, zorder=1)
        trig_t = datetime.fromtimestamp(int(ot_w[trig_i]) / 1000, TZ8).strftime("%m-%d %H:%M")
        trig_px = float(c_w[trig_i])
        ax_p.scatter([trig_i], [trig_px], s=42, color="#fb8500", edgecolor="#000", lw=0.7, zorder=8)
        judgment = str(meta.get("judgment") or "").strip()
        if not judgment:
            vr_s = f"｜反攻量比 {vol_ratio:.2f}×" if vol_ratio is not None else ""
            rl_s = f"｜站回线 {fmt_chart_px(rl)}" if rl is not None else ""
            judgment = f"触发K线 {trig_t} ({ltf_tf}) 收 {fmt_chart_px(trig_px)}{rl_s}{vr_s}"
        ax_p.text(
            0.01, 0.96, judgment, transform=ax_p.transAxes,
            ha="left", va="top", fontsize=9.0, color="#1d3557", fontproperties=FONT,
            bbox=dict(boxstyle="round,pad=0.28", fc="#fefae0", ec="#e07a00", lw=0.9),
            gid="ltf_judgment_box",
        )

    leg = ax_p.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.85, fontsize=8.0, prop=FONT)
    leg.get_frame().set_linewidth(0.5)
    ax_p.grid(True, ls=":", alpha=0.35)
    ax_p.set_ylabel("价格", fontproperties=FONT, fontsize=9)

    side_cn = "倒头肩做多" if is_long else "头肩顶做空"
    last_t_str = datetime.fromtimestamp(int(ot_w[-1]) / 1000, TZ8).strftime("%Y-%m-%d %H:%M")
    title = f"{exchange.upper()} {symbol} · {htf_tf} {side_cn} · 小级别({ltf_tf})实时反攻状态图（最新棒 {last_t_str} 北京）"
    ax_p.set_title(title, fontproperties=FONT, fontsize=11.0, pad=8)

    # --- Volume pane ---
    v_cols = [up_col if c_w[i] >= o_w[i] else dn_col for i in range(n)]
    ax_v.bar(xs, v_w, width=0.68, color=v_cols, alpha=0.82, zorder=3)
    if rs_avg_vol and rs_avg_vol > 0:
        ax_v.axhline(rs_avg_vol, color="#e07a00", lw=1.1, ls="--", zorder=4)
        ax_v.text(
            0.01, 0.88,
            f"右肩均量基线 {rs_avg_vol:,.0f}" + (f" ｜ 触发棒反攻量比 {vol_ratio:.2f}×" if vol_ratio is not None else ""),
            transform=ax_v.transAxes, ha="left", va="top", fontsize=8.2, color="#b85d00", fontproperties=FONT,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e07a00", alpha=0.85, lw=0.6),
            gid="ltf_vol_badge",
        )
    ax_v.grid(True, ls=":", alpha=0.35)
    ax_v.set_ylabel("成交量", fontproperties=FONT, fontsize=8.5)

    # --- RSI14 pane ---
    ax_r.plot(xs, rsi, color="#457b9d", lw=1.2, zorder=4)
    ax_r.axhline(50.0, color="#e63946", lw=1.0, ls="--", alpha=0.85, zorder=3)
    ax_r.axhline(70.0, color="#adb5bd", lw=0.6, ls=":", zorder=2)
    ax_r.axhline(30.0, color="#adb5bd", lw=0.6, ls=":", zorder=2)
    ax_r.set_ylim(10, 90)
    if np.isfinite(rsi[trig_i]):
        ax_r.text(
            0.01, 0.86, f"RSI14 = {rsi[trig_i]:.1f}（50轴虚线）",
            transform=ax_r.transAxes, ha="left", va="top", fontsize=8.2, color="#1d3557", fontproperties=FONT,
        )
    ax_r.grid(True, ls=":", alpha=0.35)
    ax_r.set_ylabel("RSI14", fontproperties=FONT, fontsize=8.5)

    # --- MACD pane ---
    h_cols = [up_col if val >= 0 else dn_col for val in hist]
    ax_m.bar(xs, hist, width=0.62, color=h_cols, alpha=0.75, zorder=3)
    ax_m.plot(xs, dif, color="#1d3557", lw=0.95, zorder=4)
    ax_m.plot(xs, dea, color="#f77f00", lw=0.95, zorder=4)
    ax_m.axhline(0.0, color="#6c757d", lw=0.8, ls="-", zorder=2)
    ax_m.grid(True, ls=":", alpha=0.35)
    ax_m.set_ylabel("MACD", fontproperties=FONT, fontsize=8.5)

    # --- X-axis time ticks (Beijing time) ---
    tick_step = max(1, n // 9)
    ticks = list(range(0, n, tick_step))
    if (n - 1) not in ticks:
        ticks.append(n - 1)
    # Keep the latest bar time; drop the previous tick when the two labels would collide.
    if len(ticks) >= 2 and (ticks[-1] - ticks[-2]) < max(2, tick_step):
        ticks.pop(-2)
    labels = [datetime.fromtimestamp(int(ot_w[i]) / 1000, TZ8).strftime("%m-%d %H:%M") for i in ticks]
    ax_m.set_xticks(ticks)
    ax_m.set_xticklabels(labels, fontsize=8.0, fontproperties=FONT)
    for ax in (ax_p, ax_v, ax_r):
        plt.setp(ax.get_xticklabels(), visible=False)

    # Beijing-time labels: shoulders/head when in window, corner box when left of window, last bar always.
    try:
        import chart_cst_time as CCT
        spec = meta.get("chart_spec") if isinstance(meta.get("chart_spec"), dict) else None
        shoulders = CCT.resolve_shoulder_ms(meta, spec)
        htf_step = CCT.htf_step_ms(htf_tf)
        in_window = {"L": False, "H": False, "R": False}
        for kind in ("L", "H", "R"):
            ms = shoulders.get(kind)
            ix = CCT.ltf_extreme_index_for_ms(
                ot_w, ms, htf_step, h_w, l_w, side=("long" if is_long else "short"),
            )
            if ix is None:
                continue
            in_window[kind] = True
            y = float(l_w[ix] if is_long else h_w[ix])
            CCT.annotate_peak_cst(
                ax_p, ix, y, CCT.PEAK_NAMES[kind], ms,
                side=("long" if is_long else "short"),
                color=CCT.PEAK_COLORS[kind], font=FONT,
                gid=f"ltf_peak_label:{kind}", fontsize=8.2,
            )
        if not all(in_window.values()):
            # Judgment box sits top-left; right edge holds RS/stop/neck labels.
            # Place the compact shoulder-time chip under the judgment box.
            CCT.annotate_shoulder_corner_cst(
                ax_p, shoulders.get("L"), shoulders.get("H"), shoulders.get("R"),
                font=FONT, gid="ltf_shoulder_corner_cst", loc="upper left",
                y=0.80,
            )
        if n:
            CCT.annotate_last_bar_cst(
                ax_p, n - 1, float(h_w[-1]), float(l_w[-1]), int(ot_w[-1]),
                side=("long" if is_long else "short"),
                font=FONT, gid="ltf_last_bar_cst",
            )
            CCT.expand_xlim_right(ax_p, extra=1.2)
            CCT.expand_ylim_for_time_labels(ax_p, side=("long" if is_long else "short"), extra=0.06)
    except Exception:
        pass

    try:
        _separate_ltf_right_labels(ax_p)
    except Exception:
        pass

    fig.subplots_adjust(left=0.07, right=0.91, top=0.94, bottom=0.06)
    try:
        import five_wave_reference_overlay as FWR
        _real = FWR._real_points_ltf(ax_p, meta, ot_w, h_w, l_w, is_long)
        FWR.draw_reference(ax_p, side=("long" if is_long else "short"), last_x=n - 1, font=FONT, real_points=_real)
    except Exception:
        pass
    fig.savefig(out_path, dpi=135)
    plt.close(fig)
    return out_path
