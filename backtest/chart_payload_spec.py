"""T-84：通知附图用的精简 chart_spec（做空头肩顶 + 做多倒头肩，15m/1H/4H，首破 + 阶段跟踪）。

背景：云端 GitHub Actions 画的 PNG 留在 runner 临时目录；倒头肩通知 payload 里只有 runner 本地路径
（chart=/home/runner/...），且没有 chart_spec，本机收到 webhook 后既拿不到图也画不出来。
本模块只生成 / 读取「画图坐标」，不参与认肩、硬门、淘汰、仓位或推送判定。

精简原则：只带重画所需的几何（各点位的 K 线开盘时间 ms、颈线两端价、少量展示字段），
不带整行 row（整行含 notify_structure_gate / sym_metrics / score 明细，单行可达 10KB+），
并把 chart_spec 放在 signal 的最前面，即使 webhook 正文尾部被截断也能拿到。
"""
from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

SPEC_VERSION = 2
IDX_KEYS = ("L", "H", "R", "lt", "rt", "break_i", "p0")
WAVE_KEYS = ("p0", "w1", "w2", "w3", "w4", "w5")
# 展示字段白名单（只影响图上文字/价签，不影响几何）
DISPLAY_KEYS = (
    "exchange", "exchange_cn", "symbol", "status", "side", "pattern",
    "entry", "official_entry", "break_level", "neck", "stop",
    "target_1h", "target_15h", "t1", "t2", "rr", "rr_est",
    "neck_standard_angle_deg", "wave_case", "score100_summary_line",
    "score100_pattern", "score100_volume", "score100_rsi", "score100_macd",
    "score100", "score100_total",
    "score100_board_lines", "score100_summary_lines",
    "four_layer_summary_line", "four_layer_intra_leg_short_label",
    "ls_low", "head_low", "rs_low", "ls_high", "head_high", "rs_high",
)
MAX_SPEC_BYTES = 6000  # 单条精简 spec 上限（契约测试校验）
TF_LABEL = {"15m": "15m", "1h": "1小时", "4h": "4小时"}
STEP_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _open_times(df: pd.DataFrame):
    if "open_time" in df.columns:
        return df["open_time"].to_numpy(dtype="int64")
    return (pd.to_datetime(df["dt"], utc=True).astype("int64") // 1_000_000).to_numpy()


def _int_or_none(v):
    try:
        if v is None:
            return None
        f = float(v)
        if not math.isfinite(f):
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _json_safe(v: Any) -> Any:
    return json.loads(json.dumps(v, ensure_ascii=False, default=str))


def side_of(sig: dict) -> str:
    sid = str(sig.get("signal_id") or "")
    if (str(sig.get("side") or "").lower() == "long" or sig.get("pattern") == "ihs"
            or "ihs-long" in sid or "|long|" in sid):
        return "long"
    return "short"


def tf_of(sig: dict) -> str:
    tf = str(sig.get("timeframe") or sig.get("tf") or "15m").strip().lower()
    return {"60m": "1h", "1hour": "1h", "4hour": "4h"}.get(tf, tf)


def build_compact_spec(df: pd.DataFrame, row: dict, tf: str, *, side: str | None = None,
                       tf_label: str | None = None, title_extra: str = "") -> dict:
    """Compact redraw spec from a scan row + the frame it was detected on."""
    ot = _open_times(df)
    n = len(ot)

    def t(i):
        i = _int_or_none(i)
        if i is None or not (0 <= i < n):
            return None
        return int(ot[i])

    side = side or side_of(row)
    brk = row.get("break_i")
    if brk is None:
        brk = row.get("t")
    idx_src = {"L": row.get("L"), "H": row.get("H"), "R": row.get("R"),
               "lt": row.get("lt"), "rt": row.get("rt"), "break_i": brk}
    gate = row.get("notify_structure_gate") if isinstance(row.get("notify_structure_gate"), dict) else {}
    waves = gate.get("waves") if isinstance(gate.get("waves"), dict) else {}
    wp = gate.get("wave_plot") if isinstance(gate.get("wave_plot"), dict) else {}
    p0 = row.get("p0")
    if p0 is None:
        p0 = wp.get("p0", waves.get("p0", gate.get("ls_start_neck")))
    idx_src["p0"] = p0
    idx_ms = {k: t(v) for k, v in idx_src.items() if t(v) is not None}
    wave_src = {
        "p0": wp.get("p0", waves.get("p0")),
        "w1": wp.get("w1", waves.get("w1")),
        "w2": wp.get("w2", waves.get("w1_pullback_low")),
        "w3": wp.get("w3", waves.get("w3")),
        "w4": wp.get("w4", waves.get("w3_pullback_low")),
        "w5": wp.get("w5", waves.get("w5")),
    }
    wave_ms = {k: t(v) for k, v in wave_src.items() if t(v) is not None}
    disp = {}
    for k in DISPLAY_KEYS:
        v = row.get(k)
        if v is None or isinstance(v, (dict,)) and k not in ("score100_board_lines",):
            if not (isinstance(v, list)):
                continue
        if isinstance(v, dict):
            continue
        disp[k] = _json_safe(v)
    if waves.get("case") and "wave_case" not in disp:
        disp["wave_case"] = waves.get("case")
    if gate.get("row_ls_wave"):
        disp["_row_ls_wave"] = gate.get("row_ls_wave")
    spec = {
        "v": SPEC_VERSION,
        "compact": True,
        "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "tf": tf,
        "tf_label": tf_label or TF_LABEL.get(tf, tf),
        "title_extra": title_extra or "",
        "n_bars": int(n),
        "first_open_ms": int(ot[0]),
        "last_open_ms": int(ot[-1]),
        "idx_ms": idx_ms,
        "y1": float(row["y1"]),
        "y2": float(row["y2"]),
        "display": disp,
    }
    if wave_ms:
        spec["wave_ms"] = wave_ms
    return spec


def spec_from_ticket(tk: dict) -> dict | None:
    """Stage ticket → compact spec (works for tickets registered before this change)."""
    if not isinstance(tk, dict):
        return None
    tf = str(tk.get("tf") or "").lower()
    if tf not in STEP_MS:
        return None
    side = "long" if (tk.get("side") == "long" or tk.get("pattern") == "ihs"
                      or str(tk.get("signal_id") or "").startswith("ihs-long")) else "short"
    lt_ms, rt_ms, tb = tk.get("t1"), tk.get("t2"), tk.get("tb")
    y1, y2 = tk.get("y1"), tk.get("y2")
    if None in (lt_ms, rt_ms, tb, y1, y2):
        return None
    idx = {"lt": int(lt_ms), "rt": int(rt_ms), "break_i": int(tb)}
    if tk.get("L_ms") is not None:
        idx["L"] = int(tk["L_ms"])
    if tk.get("rs_t") is not None:
        idx["R"] = int(tk["rs_t"])
    # Prefer explicit ticket timestamps; fall back to any YYYY-MM-DD HH:MM token in signal_id.
    h_ms = tk.get("H_ms") or tk.get("H")
    if h_ms is None and tk.get("H_time"):
        try:
            h = pd.Timestamp(str(tk.get("H_time"))).tz_localize("Asia/Shanghai").tz_convert("UTC")
            h_ms = int(h.timestamp() * 1000)
        except Exception:
            h_ms = None
    if h_ms is None:
        parts = str(tk.get("signal_id") or "").split("|")
        for token in parts:
            if len(token) >= 16 and token[4] == "-" and " " in token:
                try:
                    h = pd.Timestamp(token).tz_localize("Asia/Shanghai").tz_convert("UTC")
                    h_ms = int(h.timestamp() * 1000)
                    break
                except Exception:
                    continue
    if h_ms is not None:
        try:
            idx["H"] = int(h_ms)
        except (TypeError, ValueError):
            pass
    row = tk.get("row") if isinstance(tk.get("row"), dict) else {}
    disp_src = dict(row)
    for k in DISPLAY_KEYS:
        if disp_src.get(k) is None and tk.get(k) is not None:
            disp_src[k] = tk.get(k)
    disp = {k: _json_safe(v) for k, v in disp_src.items() if k in DISPLAY_KEYS and not isinstance(v, (dict, list))}
    disp.setdefault("exchange", tk.get("exchange"))
    disp.setdefault("symbol", tk.get("symbol"))
    disp["side"] = side
    disp["pattern"] = "ihs" if side == "long" else "hs"
    if tk.get("stop") is not None:
        disp.setdefault("stop", tk.get("stop"))
    if tk.get("entry") is not None:
        disp.setdefault("official_entry", tk.get("entry"))
        disp.setdefault("break_level", tk.get("entry"))
    if tk.get("tp1") is not None:
        disp.setdefault("target_1h", tk.get("tp1"))
    if tk.get("tp2") is not None:
        disp.setdefault("target_15h", tk.get("tp2"))
    step = STEP_MS[tf]
    return {
        "v": SPEC_VERSION, "compact": True, "side": side,
        "pattern": "ihs" if side == "long" else "hs",
        "tf": tf, "tf_label": TF_LABEL.get(tf, tf), "title_extra": "",
        "n_bars": 300, "first_open_ms": None,
        "last_open_ms": int(tb) + 2 * step,
        "idx_ms": idx, "y1": float(y1), "y2": float(y2), "display": disp,
        "from_ticket": True,
    }


def put_front(d: dict, key: str, value) -> dict:
    """Move/insert key as the first key of dict d (in place)."""
    if value is None:
        return d
    rest = {k: v for k, v in d.items() if k != key}
    d.clear()
    d[key] = value
    d.update(rest)
    return d


def attach_front(sig: dict, spec: dict | None) -> dict:
    if isinstance(sig, dict) and isinstance(spec, dict):
        put_front(sig, "chart_spec", spec)
    return sig


def resolve_indices(spec: dict, df: pd.DataFrame) -> dict:
    """Map *_ms in spec back to bar indices of the re-fetched frame."""
    ot = _open_times(df)
    pos = {int(t): i for i, t in enumerate(ot)}
    row: dict = {}
    idx = spec.get("idx_ms") or {}
    missing = []
    for k in IDX_KEYS:
        if k in idx and idx[k] is not None:
            if int(idx[k]) in pos:
                row[k] = pos[int(idx[k])]
            else:
                missing.append(k)
    for need in ("L", "H", "R", "lt", "rt"):
        if need not in row:
            missing.append(need)
    if missing:
        raise ValueError("chart_spec bars not in window: " + ",".join(sorted(set(missing))))
    row["y1"], row["y2"] = float(spec["y1"]), float(spec["y2"])
    if "p0" in row:
        row["p0"] = int(row["p0"])
    wm = spec.get("wave_ms") or {}
    if wm:
        waves = {}
        name = {"p0": "p0", "w1": "w1", "w2": "w1_pullback_low", "w3": "w3",
                "w4": "w3_pullback_low", "w5": "w5"}
        for k, ms in wm.items():
            if int(ms) in pos and k in name:
                waves[name[k]] = pos[int(ms)]
        disp = spec.get("display") or {}
        if disp.get("wave_case"):
            waves["case"] = disp.get("wave_case")
        row["notify_structure_gate"] = {"waves": waves, "wave_case": disp.get("wave_case"),
                                        "row_ls_wave": disp.get("_row_ls_wave")}
    elif "p0" in row:
        row["notify_structure_gate"] = {"waves": {"p0": row["p0"]}}
    for k, v in (spec.get("display") or {}).items():
        if not k.startswith("_"):
            row.setdefault(k, v)
    return row


def spec_from_touch(ev: dict, entry: dict) -> dict | None:
    """Intrabar first-touch event + watchlist entry (L_ms/H_ms/R_ms/lt_ms/rt_ms) -> compact spec."""
    try:
        tf = tf_of(ev)
        if tf not in STEP_MS:
            return None
        side = "long" if (ev.get("side") == "long" or entry.get("side") == "long") else "short"
        idx = {}
        for k, src in (("L", "L_ms"), ("H", "H_ms"), ("R", "R_ms"), ("lt", "lt_ms"),
                       ("rt", "rt_ms"), ("p0", "p0_ms")):
            if entry.get(src) is not None:
                idx[k] = int(entry[src])
        tb = ev.get("touch_i_open_ms")
        if tb is None and ev.get("touch_bar_shanghai"):
            tb = int(pd.Timestamp(ev["touch_bar_shanghai"]).tz_localize("Asia/Shanghai").timestamp() * 1000)
        if tb is not None:
            idx["break_i"] = int(tb)
        if None in (idx.get("L"), idx.get("H"), idx.get("R"), idx.get("lt"), idx.get("rt")):
            return None
        y1, y2 = entry.get("y1"), entry.get("y2")
        if y1 is None or y2 is None:
            return None
        last = max(idx.values())
        disp = {"exchange": ev.get("exchange"), "symbol": ev.get("symbol"), "side": side,
                "pattern": "ihs" if side == "long" else "hs", "status": ev.get("status")}
        for k_ev, k_d in (("neck", "neck"), ("official_stop", "stop"), ("neck_standard_angle_deg",
                          "neck_standard_angle_deg"), ("score100_summary_line", "score100_summary_line")):
            if ev.get(k_ev) is not None:
                disp[k_d] = ev.get(k_ev)
        return {
            "v": SPEC_VERSION, "compact": True, "side": side,
            "pattern": "ihs" if side == "long" else "hs", "tf": tf,
            "tf_label": TF_LABEL.get(tf, tf), "title_extra": "",
            "n_bars": 300, "first_open_ms": None, "last_open_ms": int(last),
            "idx_ms": idx, "y1": float(y1), "y2": float(y2), "display": disp,
            "from_touch": True,
        }
    except Exception:
        return None
