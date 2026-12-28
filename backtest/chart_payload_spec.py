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
    "reclaim_line", "five_wave_note", "wave_status_line", "five_wave_label",
    "volume_ratio_brief", "neck_price", "H_high",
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
    # T-82: chart_spec 的 p0 只写唯一真相源 neck_left_intersection 的左肩起点；
    # 不再写 row.p0 / 五浪起点 waves.p0 / 旧起涨低点。无交点则不写 p0。
    p0 = None
    try:
        import volume_advance_observe as VAO
        probe = dict(row)
        probe["side"] = side
        p0, _meta = VAO.neck_left_origin(df, probe)
    except Exception:
        p0 = None
    try:
        b_i, rt_i = _int_or_none(idx_src["break_i"]), _int_or_none(idx_src["rt"])
        if b_i is not None and rt_i is not None and b_i < rt_i:
            idx_src["break_i"] = None
    except Exception:
        pass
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
        # T-82: 恢复的 p0 必须 0 <= p0 < L 且不超回看上限 max(3*(rt-lt), 120)，否则丢弃，
        # 由当前窗口的 neck_left_intersection 重新计算。
        try:
            import volume_advance_observe as VAO
            if not VAO.p0_in_bounds(row["p0"], row.get("L"), row.get("lt"), row.get("rt"), len(df)):
                row.pop("p0", None)
                row["chart_spec_p0_rejected"] = True
        except Exception:
            pass
    if row.get("break_i") is not None and row.get("rt") is not None:
        try:
            if int(row["break_i"]) < int(row["rt"]):
                row.pop("break_i", None)
                row["chart_spec_break_rejected"] = True
        except (TypeError, ValueError):
            pass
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
    elif "p0" in row and "p0" in idx:
        row["notify_structure_gate"] = {"waves": {"p0": row["p0"]}}
    for k, v in (spec.get("display") or {}).items():
        if not k.startswith("_"):
            row.setdefault(k, v)
    hydrate_chart_display(row, df, side=spec.get("side") or side_of(row))
    return row


def _finite_num(v):
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def chart_score_line(row: dict | None) -> str:
    """Main-chart score line. Missing blocks use em-dash; never a legacy /40 total."""
    try:
        import symmetry_select_and_score100 as S100
        view = dict(row or {})
        S100.apply_recovered_scores(view)
        return S100.notification_score_line(view, prefix=False)
    except Exception:  # noqa: BLE001
        return "形态 —/100 · 量能 —/100 · RSI —/50 · MACD —/50"


def volume_ratio_brief(row: dict | None) -> str:
    row = row if isinstance(row, dict) else {}
    stored = row.get("volume_ratio_brief")
    if isinstance(stored, str) and stored.strip() and "—" not in stored and "未核到" not in stored:
        text = stored.strip()
        return text if text.startswith("量能几比几") else f"量能几比几 {text}"
    adv = row.get("volume_advance") or row.get("volume_advance_sets")
    if isinstance(adv, dict):
        comps = adv.get("comparisons")
        if not isinstance(comps, dict):
            try:
                import volume_score_annotate as VSA
                comps = VSA.five_comparisons(adv)
            except Exception:  # noqa: BLE001
                comps = None
        if isinstance(comps, dict):
            bits = []
            for key in ("row1", "row2"):
                item = comps.get(key)
                if isinstance(item, dict) and item.get("text"):
                    bits.append(str(item["text"]))
                elif isinstance(item, str) and item.strip():
                    bits.append(item.strip())
            if bits:
                return "量能几比几 " + "；".join(_compact_ratio_bit(b) for b in bits)
    legs = row.get("intra_leg_legs") or {}
    if isinstance(legs, dict) and legs:
        bits = [str(v.get("text")) for v in legs.values() if isinstance(v, dict) and v.get("text")]
        if bits:
            return "量能几比几 " + "；".join(_compact_ratio_bit(b) for b in bits[:2])
    return "量能几比几 未核到"


def _compact_ratio_bit(text: str) -> str:
    s = str(text or "").strip()
    if " = " in s:
        left, right = s.split(" = ", 1)
        ratio = right.split()[0] if right.split() else right
        name = left.split("  ")[0].strip()
        return f"{name} {ratio}".strip()
    return s[:28]


def wrap_decision_bar(text: str, width: int = 72) -> str:
    """Keep the top decision chip inside the price panel by wrapping long lines."""
    out: list[str] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if len(line) <= width:
            out.append(line)
            continue
        parts = [p for p in line.replace("    ", "｜").split("｜") if p.strip()]
        cur = ""
        for part in parts:
            piece = part.strip()
            cand = piece if not cur else f"{cur}    {piece}"
            if cur and len(cand) > width:
                out.append(cur)
                cur = piece
            else:
                cur = cand
        if cur:
            out.append(cur)
    return "\n".join(out)


def wave_annotate_text(row: dict | None) -> str:
    row = row if isinstance(row, dict) else {}
    for k in ("wave_status_line", "five_wave_note", "five_wave_label", "wave_note"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            text = v.strip()
            return text if text.startswith("五浪") else f"五浪 {text}"
    wc = row.get("wave_case")
    if not wc:
        gate = row.get("notify_structure_gate") if isinstance(row.get("notify_structure_gate"), dict) else {}
        wc = gate.get("wave_case")
    if wc:
        return f"五浪 {wc}"
    return "五浪 未判定"


def hydrate_chart_display(row: dict, df=None, *, side: str | None = None) -> dict:
    """Fill display-only chart fields from ticket values or re-fetched klines.

    Never changes recognition, gates, stops, or sizing.
    """
    if not isinstance(row, dict):
        return row
    side = side or side_of(row)
    try:
        hh = int(row["H"]) if row.get("H") is not None else None
    except (TypeError, ValueError):
        hh = None
    if df is not None and hh is not None and 0 <= hh < len(df):
        try:
            if side == "long":
                if row.get("head_low") is None:
                    row["head_low"] = float(df["low"].iloc[hh])
            elif row.get("head_high") is None and row.get("H_high") is None:
                row["head_high"] = float(df["high"].iloc[hh])
        except Exception:  # noqa: BLE001
            pass
    if row.get("neck_standard_angle_deg") is None:
        try:
            if side == "long":
                import ihs_notify_gate as IG
                head_low = row.get("head_low")
                if head_low is None and df is not None and hh is not None:
                    head_low = float(df["low"].iloc[hh])
                ang = IG.rounded_standard_neck_angle_deg_ihs(
                    row.get("lt"), row.get("y1"), row.get("rt"), row.get("y2"), head_low,
                )
            else:
                import neck_slope_priority as NSP
                ang = NSP.rounded_standard_angle_from_row(row, df=df)
            if ang is not None:
                row["neck_standard_angle_deg"] = ang
        except Exception:  # noqa: BLE001
            pass
    if row.get("rr") is None and row.get("rr_est") is None:
        entry = _finite_num(
            row.get("official_entry") if row.get("official_entry") is not None
            else (row.get("entry") if row.get("entry") is not None else row.get("suggest_entry"))
        )
        stop = _finite_num(row.get("stop") if row.get("stop") is not None else row.get("official_stop"))
        tp1 = _finite_num(row.get("target_1h") if row.get("target_1h") is not None else row.get("tp1"))
        if entry is not None and stop is not None and tp1 is not None:
            if side == "long":
                risk, rew = entry - stop, tp1 - entry
            else:
                risk, rew = stop - entry, entry - tp1
            if risk > 0 and rew == rew:
                row["chart_display_rr"] = rew / risk
            elif abs(entry - stop) > 0:
                row["chart_display_rr"] = abs(tp1 - entry) / abs(entry - stop)
    try:
        lt, rt = int(row["lt"]), int(row["rt"])
        y1, y2 = float(row["y1"]), float(row["y2"])
        x = (len(df) - 1) if df is not None else rt
        if rt != lt:
            neck_px = y1 + (y2 - y1) * (float(x) - lt) / float(rt - lt)
            row.setdefault("neck_price", float(neck_px))
    except Exception:  # noqa: BLE001
        pass
    if not row.get("wave_case"):
        gate = row.get("notify_structure_gate") if isinstance(row.get("notify_structure_gate"), dict) else {}
        if gate.get("wave_case"):
            row["wave_case"] = gate.get("wave_case")
    if df is not None and "volume" in getattr(df, "columns", ()) and not isinstance(row.get("volume_advance"), dict):
        try:
            import volume_score_annotate as VSA
            adv = VSA.preferred_adv(VSA.volumes_for_row(df, row))
            if adv:
                row["volume_advance"] = adv
        except Exception:  # noqa: BLE001
            pass
    brief = volume_ratio_brief(row)
    if brief and "未核到" not in brief:
        row["volume_ratio_brief"] = brief
    ensure_chart_score100(row, df, side=side)
    return row


def _score_components_missing(row: dict) -> bool:
    return any(row.get(k) is None for k in (
        "score100_pattern", "score100_volume", "score100_rsi", "score100_macd",
    ))


def ensure_chart_score100(row: dict, df=None, *, side: str | None = None) -> dict:
    """Fill missing score100 blocks for chart display only. Never culls or changes gates."""
    if not isinstance(row, dict):
        return row
    try:
        import symmetry_select_and_score100 as S100
        S100.apply_recovered_scores(row)
    except Exception:  # noqa: BLE001
        S100 = None
    if not _score_components_missing(row):
        if not row.get("score100_summary_line") and S100 is not None:
            row["score100_summary_line"] = S100.format_separated_score_line(row=row)
        return row
    if df is None or S100 is None:
        return row
    if any(row.get(k) is None for k in ("L", "H", "R", "lt", "rt", "y1", "y2")):
        return row
    side = side or side_of(row)
    try:
        L, H, R = int(row["L"]), int(row["H"]), int(row["R"])
        lt, rt = int(row["lt"]), int(row["rt"])
        y1, y2 = float(row["y1"]), float(row["y2"])
        if min(L, H, R, lt, rt) < 0 or max(L, H, R, lt, rt) >= len(df):
            return row
        if side == "long":
            ls_px = float(df["low"].iloc[L])
            head_px = float(df["low"].iloc[H])
            rs_px = float(df["low"].iloc[R])
            hgt = max(y1, y2) - head_px
            ls_prot, rs_prot = y1 - ls_px, y2 - rs_px
        else:
            ls_px = float(df["high"].iloc[L])
            head_px = float(df["high"].iloc[H])
            rs_px = float(df["high"].iloc[R])
            hgt = head_px - min(y1, y2)
            ls_prot, rs_prot = ls_px - y1, rs_px - y2
        pref = {
            "L": L, "H": H, "R": R, "y1": y1, "y2": y2,
            "peak_ratio": S100.peak_ratio(L, H, R),
            "peak_left_bars": H - L, "peak_right_bars": R - H,
        }
        pref.update(S100.vertical_metrics(
            ls_px, rs_px, head_px, hgt, side=side,
            ls_protrusion=ls_prot, rs_protrusion=rs_prot, y2=y2,
        ))
        adv = row.get("volume_advance") if isinstance(row.get("volume_advance"), dict) else {}
        # T-82: 缺分回补的跨度统一走 neck_left_intersection，不读可能错位的 row.p0 / adv.p0。
        p0 = None
        try:
            import volume_advance_observe as VAO
            probe = dict(row)
            probe.setdefault("side", side)
            p0, _meta = VAO.neck_left_origin(df, probe)
        except Exception:  # noqa: BLE001
            p0 = None
        break_i = row.get("break_i") if row.get("break_i") is not None else adv.get("break_i")
        try:
            if break_i is not None and int(break_i) < rt:
                break_i = None
        except (TypeError, ValueError):
            break_i = None
        if break_i is None:
            try:
                import volume_score_annotate as VSA
                break_i = VSA.first_close_break_index(df, dict(row, side=side))
            except Exception:  # noqa: BLE001
                break_i = None
        pref.update(S100.chart_time_span(p0, lt, rt, break_i))
        work = dict(row)
        work.setdefault("side", side)
        # 关键点 K 线评分也按统一左肩起点取 p0；无交点则不给起点位。
        if p0 is None:
            work.pop("p0", None)
        else:
            work["p0"] = int(p0)
        if break_i is None:
            work.pop("break_i", None)
        else:
            work["break_i"] = int(break_i)
        work.pop("candle_pattern_labels", None)
        scored = S100.score_100(work, pref, df=df, side=side, passed=True)
        for key in (
            "score100_pattern", "score100_volume", "score100_rsi", "score100_macd",
            "score100_summary_line", "score100_total",
        ):
            if row.get(key) is None and scored.get(key) is not None:
                row[key] = scored[key]
        if not row.get("score100_summary_line"):
            row["score100_summary_line"] = S100.format_separated_score_line(row=row)
    except Exception:  # noqa: BLE001
        return row
    return row


def separate_decision_bar_from_peaks(ax, chip_gid: str, peak_prefixes, last_gid: str | None = None) -> None:
    """Keep the top decision chip from covering LS / head / RS / last-bar labels."""
    chip = None
    labels = []
    prefixes = tuple(peak_prefixes or ())
    for t in list(ax.texts):
        gid = str(t.get_gid() or "")
        if gid == chip_gid:
            chip = t
        elif gid.startswith(prefixes) or (last_gid and gid == last_gid):
            labels.append(t)
    if chip is None or not labels:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    def _hits():
        cb = chip.get_window_extent(rend)
        return any(cb.overlaps(lb.get_window_extent(rend)) for lb in labels)

    if not _hits():
        return
    # Prefer the top-right corner when the left side is occupied by a peak label.
    chip.set_ha("right")
    chip.set_va("top")
    chip.set_position((0.99, 0.985))
    chip.set_clip_on(True)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    if not _hits():
        return
    # Last resort: sit the chip just above the price panel, under the title.
    chip.set_ha("left")
    chip.set_va("bottom")
    chip.set_position((0.01, 1.012))
    chip.set_clip_on(False)
    fig.canvas.draw()


def annotate_macd_pivot(ax, i, val, lab, *, gid=None):
    """Place MACD H/RS/LS labels off the histogram bars and the zero axis."""
    positive = float(val) >= 0
    yoff = 11 if positive else -13
    va = "bottom" if positive else "top"
    an = ax.annotate(
        f"{lab} {float(val):.3g}",
        (i, val),
        xytext=(0, yoff),
        textcoords="offset points",
        ha="center",
        va=va,
        fontsize=7,
        color="k",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
    )
    if gid:
        an.set_gid(gid)
    return an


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


# ---------------------------------------------------------------------------
# PR-1: ext 1.0 / 0.8H 与形态 TP1 / TP2 分列标注（纯文字展示；开关 HS_EXT_SPLIT_LABEL，默认 "1"）
# 不改 TP1/TP2 数值、止损公式或 50/30/10+10 主止盈骨架；不改主图决策条（避免遮挡头部标注）。
# ---------------------------------------------------------------------------
import os as _os_pr1

EXT_SPLIT_LINE_EXT = "三点扩展参考：ext 1.0 {e10} / 1.618 {e1618}（仅近端动能/预警参考，不拆主止盈）"
EXT_SPLIT_LINE_NEAR = "近端关键位：0.8H {p08}"
EXT_SPLIT_LINE_TP = "形态主止盈：TP1(1.0H) {tp1} / TP2(1.5H) {tp2}"


def ext_split_enabled(env: dict | None = None) -> bool:
    src = env if env is not None else _os_pr1.environ
    flag = str(src.get("HS_EXT_SPLIT_LABEL", "1")).strip().lower()
    return flag not in {"0", "false", "no", "off"}


def _pr1_sources(row: dict) -> list[dict]:
    out = [row]
    for k in ("row", "chart_spec"):
        v = row.get(k)
        if isinstance(v, dict):
            out.append(v)
            d = v.get("display")
            if isinstance(d, dict):
                out.append(d)
    return out


def _pr1_get(row: dict, *keys):
    for src in _pr1_sources(row):
        for k in keys:
            v = _finite_num(src.get(k))
            if v is not None:
                return v
    return None


def _pr1_fib(row: dict, key: str):
    for src in _pr1_sources(row):
        fib = src.get("fib_ext")
        if isinstance(fib, dict):
            v = _finite_num(fib.get(key))
            if v is not None:
                return v
    return None


def _pr1_px(v) -> str:
    if v is None:
        return "—"
    try:
        from render_ltf_status_chart import fmt_chart_px
        return str(fmt_chart_px(v))
    except Exception:  # noqa: BLE001
        return f"{float(v):.6g}"


def ext_split_lines(row: dict | None, env: dict | None = None) -> list[str]:
    """Three separate display lines. Empty when HS_EXT_SPLIT_LABEL=0. Never raises."""
    try:
        if not ext_split_enabled(env):
            return []
        row = row if isinstance(row, dict) else {}
        entry = _pr1_get(row, "official_entry", "entry", "neck", "break_level")
        tp1 = _pr1_get(row, "target_1h", "tp1", "t1")
        tp2 = _pr1_get(row, "target_15h", "tp2", "t2")
        e10 = _pr1_fib(row, "1.0")
        e1618 = _pr1_fib(row, "1.618")
        p08 = None
        if entry is not None and tp1 is not None:
            # TP1 = 1.0H measured move from the official entry, so 0.8H = entry + 0.8*(TP1-entry).
            p08 = entry + 0.8 * (tp1 - entry)
        return [
            EXT_SPLIT_LINE_EXT.format(e10=_pr1_px(e10), e1618=_pr1_px(e1618)),
            EXT_SPLIT_LINE_NEAR.format(p08=_pr1_px(p08)),
            EXT_SPLIT_LINE_TP.format(tp1=_pr1_px(tp1), tp2=_pr1_px(tp2)),
        ]
    except Exception:  # noqa: BLE001
        return []


def append_ext_split_text(text: str, row: dict | None, env: dict | None = None) -> str:
    """Append the split lines to a text body once. Returns text unchanged when disabled."""
    try:
        lines = ext_split_lines(row, env)
        if not lines:
            return text
        body = str(text or "")
        if "三点扩展参考：ext 1.0" in body:
            return body
        add = "\n".join(lines)
        return (body.rstrip() + "\n" + add) if body.strip() else add
    except Exception:  # noqa: BLE001
        return text
