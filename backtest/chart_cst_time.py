"""Beijing-time labels for push charts (display only).

Converts UTC timestamps / naive UTC / epoch ms to Asia/Shanghai ``MM-DD HH:MM``.
Never changes trading gates, entries, stops, or notify decisions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CST = ZoneInfo("Asia/Shanghai")
HTF_STEP_MS = {
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "60m": 3_600_000,
    "1hour": 3_600_000,
    "4hour": 14_400_000,
}
PEAK_BBOX = dict(boxstyle="round,pad=0.16", fc="white", ec="#cfcfcf", lw=0.5, alpha=0.84)
LAST_BBOX = dict(boxstyle="round,pad=0.16", fc="#f8f9fa", ec="#6c757d", lw=0.55, alpha=0.90)
CORNER_BBOX = dict(boxstyle="round,pad=0.22", fc="white", ec="#adb5bd", lw=0.6, alpha=0.92)
PEAK_COLORS = {"L": "#3d5a80", "H": "#c9a227", "R": "#e76f51"}
PEAK_NAMES = {"L": "左肩", "H": "头", "R": "右肩"}


def fmt_cst_mdhm(ts_or_ms: Any) -> str:
    """Format any UTC / naive-UTC / epoch-ms / tz-aware time as ``MM-DD HH:MM`` in Asia/Shanghai.

    Example: ``2026-12-22 17:30 UTC`` → ``12-23 01:30``. Missing / invalid input returns ``""``.
    """
    ts = _to_utc_timestamp(ts_or_ms)
    if ts is None:
        return ""
    try:
        return ts.tz_convert(CST).strftime("%m-%d %H:%M")
    except Exception:
        return ""


def peak_label_text(name: str, ts_or_ms: Any) -> str:
    """Compact two-line peak label, e.g. ``左肩\\n12-23 01:30``. Falls back to name only."""
    t = fmt_cst_mdhm(ts_or_ms)
    name = str(name or "").strip() or ""
    if name and t:
        return f"{name}\n{t}"
    return name or t


def last_bar_label_text(ts_or_ms: Any) -> str:
    t = fmt_cst_mdhm(ts_or_ms)
    return f"末棒 {t}" if t else ""


def shoulder_corner_text(l_ms: Any = None, h_ms: Any = None, r_ms: Any = None) -> str:
    parts = []
    for name, ms in (("左肩", l_ms), ("头", h_ms), ("右肩", r_ms)):
        t = fmt_cst_mdhm(ms)
        if t:
            parts.append(f"{name} {t}")
    return " · ".join(parts)


def bar_open_ts(df: pd.DataFrame | None, i: Any) -> Any:
    """Return the open timestamp of bar ``i`` from ``open_time`` (ms) or ``dt``."""
    if df is None:
        return None
    try:
        idx = int(i)
    except (TypeError, ValueError):
        return None
    if idx < 0 or idx >= len(df):
        return None
    try:
        if "open_time" in df.columns:
            return int(df["open_time"].iloc[idx])
        if "dt" in df.columns:
            return df["dt"].iloc[idx]
    except Exception:
        return None
    return None


def htf_step_ms(tf: Any) -> int:
    key = str(tf or "15m").strip().lower()
    return int(HTF_STEP_MS.get(key, 900_000))


def resolve_shoulder_ms(meta_or_row: dict | None, spec: dict | None = None) -> dict:
    """Collect L/H/R open-ms from ticket / row / chart_spec. Missing keys stay None."""
    src = meta_or_row if isinstance(meta_or_row, dict) else {}
    spec = spec if isinstance(spec, dict) else {}
    idx = spec.get("idx_ms") if isinstance(spec.get("idx_ms"), dict) else {}
    row = src.get("row") if isinstance(src.get("row"), dict) else {}

    def _pick(*vals):
        for v in vals:
            ms = _as_epoch_ms(v)
            if ms is not None:
                return ms
        return None

    return {
        "L": _pick(src.get("L_ms"), idx.get("L"), src.get("L_time"), row.get("L_ms"), row.get("L_time")),
        "H": _pick(src.get("H_ms"), idx.get("H"), src.get("H_time"), row.get("H_ms"), row.get("H_time")),
        "R": _pick(
            src.get("R_ms"), idx.get("R"), src.get("rs_t"), src.get("R_time"),
            row.get("R_ms"), row.get("R_time"), row.get("rs_t"),
        ),
    }


def ltf_index_for_ms(ot_w, ms: Any, step_ms: int) -> int | None:
    """Index of the first window bar overlapping the HTF bar that opened at ``ms``."""
    hits = ltf_indices_for_ms(ot_w, ms, step_ms)
    return int(hits[0]) if len(hits) else None


def ltf_indices_for_ms(ot_w, ms: Any, step_ms: int):
    """All window-bar indices overlapping the HTF bar that opened at ``ms``."""
    if ms is None or ot_w is None or len(ot_w) == 0:
        return np.array([], dtype=int)
    try:
        ms = int(ms)
        step_ms = int(step_ms) if step_ms else 0
    except (TypeError, ValueError):
        return np.array([], dtype=int)
    ot = np.asarray(ot_w, dtype="int64")
    if step_ms > 0:
        hits = np.where((ot >= ms) & (ot < ms + step_ms))[0]
        if len(hits):
            return hits
    return np.where(ot == ms)[0]


def ltf_extreme_index_for_ms(ot_w, ms: Any, step_ms: int, highs, lows, *, side: str = "short") -> int | None:
    """Window index of the HTF pivot extreme (high for short, low for long)."""
    hits = ltf_indices_for_ms(ot_w, ms, step_ms)
    if len(hits) == 0:
        return None
    if str(side).lower() == "long":
        j = int(np.nanargmin(np.asarray(lows, dtype=float)[hits]))
    else:
        j = int(np.nanargmax(np.asarray(highs, dtype=float)[hits]))
    return int(hits[j])


def annotate_peak_cst(
    ax,
    x,
    y,
    name: str,
    ts_or_ms: Any,
    *,
    side: str = "short",
    color: str = "#3d5a80",
    font=None,
    gid: str | None = None,
    fontsize: float = 8.6,
):
    """Label a shoulder/head with Beijing time, offset away from the candle."""
    is_long = str(side).lower() == "long"
    text = peak_label_text(name, ts_or_ms)
    if not text:
        return None
    dy = -16 if is_long else 14
    va = "top" if is_long else "bottom"
    an = ax.annotate(
        text,
        (x, y),
        xytext=(0, dy),
        textcoords="offset points",
        ha="center",
        va=va,
        color=color,
        fontproperties=font,
        fontsize=fontsize,
        zorder=9,
        linespacing=1.15,
        bbox=PEAK_BBOX,
        arrowprops=dict(arrowstyle="-", color=color, lw=0.55, alpha=0.65, shrinkA=0, shrinkB=2),
        annotation_clip=False,
    )
    if gid:
        an.set_gid(gid)
    return an


def annotate_last_bar_cst(
    ax,
    x,
    high,
    low,
    ts_or_ms: Any,
    *,
    side: str = "short",
    font=None,
    gid: str = "chart_last_bar_cst",
    fontsize: float = 8.0,
):
    """Label the rightmost plotted bar with Beijing time, on the empty side of the candle."""
    text = last_bar_label_text(ts_or_ms)
    if not text:
        return None
    try:
        hi = float(high)
        lo = float(low)
        x = float(x)
    except (TypeError, ValueError):
        return None
    ymin, ymax = ax.get_ylim()
    rng = max(float(ymax) - float(ymin), 1e-9)
    is_long = str(side).lower() == "long"
    # Prefer the blank side: shorts sit high → label below last bar; longs sit low → label above.
    # If that side is cramped against the axis, flip.
    prefer_below = not is_long
    space_above = float(ymax) - hi
    space_below = lo - float(ymin)
    put_below = prefer_below
    if prefer_below and space_below < 0.08 * rng and space_above > space_below:
        put_below = False
    if (not prefer_below) and space_above < 0.08 * rng and space_below > space_above:
        put_below = True
    y = lo if put_below else hi
    dy = -14 if put_below else 14
    va = "top" if put_below else "bottom"
    an = ax.annotate(
        text,
        (x, y),
        xytext=(0, dy),
        textcoords="offset points",
        ha="center",
        va=va,
        color="#343a40",
        fontproperties=font,
        fontsize=fontsize,
        zorder=10,
        bbox=LAST_BBOX,
        arrowprops=dict(arrowstyle="-", color="#6c757d", lw=0.5, alpha=0.7, shrinkA=0, shrinkB=2),
        annotation_clip=False,
    )
    if gid:
        an.set_gid(gid)
    return an


def annotate_shoulder_corner_cst(
    ax,
    l_ms: Any = None,
    h_ms: Any = None,
    r_ms: Any = None,
    *,
    font=None,
    gid: str = "chart_shoulder_corner_cst",
    loc: str = "lower left",
    x: float | None = None,
    y: float | None = None,
    ha: str | None = None,
    va: str | None = None,
):
    """Compact corner box with LS / head / RS Beijing times. No-op if all missing."""
    text = shoulder_corner_text(l_ms, h_ms, r_ms)
    if not text:
        return None
    if loc == "upper right":
        dx, dy, dha, dva = 0.99, 0.98, "right", "top"
    elif loc == "upper left":
        dx, dy, dha, dva = 0.01, 0.98, "left", "top"
    elif loc == "lower right":
        dx, dy, dha, dva = 0.99, 0.02, "right", "bottom"
    else:
        dx, dy, dha, dva = 0.01, 0.02, "left", "bottom"
    t = ax.text(
        dx if x is None else x,
        dy if y is None else y,
        text,
        transform=ax.transAxes,
        ha=dha if ha is None else ha,
        va=dva if va is None else va,
        fontsize=7.6,
        color="#1d3557",
        fontproperties=font,
        bbox=CORNER_BBOX,
        zorder=10,
        clip_on=False,
    )
    t.set_gid(gid)
    return t


def expand_ylim_for_time_labels(ax, *, side: str = "short", extra: float = 0.08) -> None:
    """Add a little y padding so two-line peak labels stay inside the frame."""
    try:
        ymin, ymax = ax.get_ylim()
        rng = max(float(ymax) - float(ymin), 1e-9)
        if str(side).lower() == "long":
            ax.set_ylim(float(ymin) - extra * rng, float(ymax) + 0.03 * rng)
        else:
            ax.set_ylim(float(ymin) - 0.03 * rng, float(ymax) + extra * rng)
    except Exception:
        return


def expand_xlim_right(ax, extra: float = 2.4) -> None:
    try:
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(float(xmin), float(xmax) + float(extra))
    except Exception:
        return


def _as_epoch_ms(v: Any) -> int | None:
    if v is None or v is False:
        return None
    if isinstance(v, (int, np.integer)):
        n = int(v)
        return _normalize_epoch_ms(n)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return None
        return _normalize_epoch_ms(int(v))
    ts = _to_utc_timestamp(v)
    if ts is None:
        return None
    try:
        return int(ts.timestamp() * 1000)
    except Exception:
        return None


def _normalize_epoch_ms(n: int) -> int | None:
    if n <= 0:
        return None
    # Seconds vs milliseconds: kline open_time is ~1e12.
    if n < 10_000_000_000:
        n *= 1000
    if n < 10_000_000_000 or n > 10_000_000_000_000:
        return None
    return n


def _to_utc_timestamp(ts_or_ms: Any) -> pd.Timestamp | None:
    if ts_or_ms is None or ts_or_ms is False:
        return None
    try:
        if isinstance(ts_or_ms, (int, np.integer, float, np.floating)) and not isinstance(ts_or_ms, bool):
            if isinstance(ts_or_ms, (float, np.floating)) and not np.isfinite(ts_or_ms):
                return None
            ms = _normalize_epoch_ms(int(ts_or_ms))
            if ms is None:
                return None
            return pd.Timestamp(ms, unit="ms", tz="UTC")
        if isinstance(ts_or_ms, datetime):
            ts = pd.Timestamp(ts_or_ms)
        else:
            ts = pd.Timestamp(ts_or_ms)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
    except Exception:
        try:
            if isinstance(ts_or_ms, str) and ts_or_ms.strip().isdigit():
                return _to_utc_timestamp(int(ts_or_ms.strip()))
        except Exception:
            return None
        return None
