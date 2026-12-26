#!/workspace/venv/bin/python
"""Re-draw H&S alert charts from a webhook payload (charts made on GitHub are not on the box).

Usage:
  render_from_payload.py --payload /path/payload.json [--out-dir DIR]
  cat payload.json | render_from_payload.py --payload -
Input: the full webhook payload ({"signals": [...]}), a list of signals, or one signal.
T-84: also accepts compact chart_spec (v2, side long/short) and stage-tracking
signals (chart_spec on the signal, the payload, or rebuilt from stage_chart ticket geometry);
inverse H&S long is drawn with render_ihs_long_chart.plot_ihs_long, H&S short with scan_15m.plot_setup.
If the webhook text was truncated, pass the signal_id / symbol and use --from-repo-state to rebuild
the spec from state/stage_tracking/stage_tracking_followup_state.json delivered tickets.

  render_from_payload.py --from-repo-state --signal-id '<signal_id or symbol>' [--out-dir DIR]

For every signal carrying chart_spec it re-fetches public klines from the same source the scan
used (binance_fapi / binance_fapi_web / okx_swap / okx_perp_proxy), ending at the same last bar,
and calls scan_15m.plot_setup with the same row. Prints one line per signal:
  CHART <signal_id> <png path>     or     NOCHART <signal_id> <reason>
and finally a JSON line {"charts": {signal_id: path}}. Public market data only, no keys.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

import binance_data as BD  # noqa: E402
import okx_market  # noqa: E402
import scan_15m as SC  # noqa: E402
import chart_payload_spec as CPS  # noqa: E402
from hs_backtest import add_indicators  # noqa: E402

BIN_INTERVAL = {"15m": "15m", "1h": "1h", "4h": "4h"}
OKX_BAR = {"15m": "15m", "1h": "1H", "4h": "4H"}
BAR_MS = {"15m": 15 * 60_000, "1h": 3_600_000, "4h": 4 * 3_600_000}
DEFAULT_OUT = HERE / "scan_out" / "gha"
STATUS_EN = {"已破位·等回踩": "retest", "可入场": "entry", "观察": "observe", "观望": "watch"}


def _signals(obj) -> list[dict]:
    if isinstance(obj, dict) and isinstance(obj.get("signals"), list):
        return [s for s in obj["signals"] if isinstance(s, dict)]
    if isinstance(obj, list):
        return [s for s in obj if isinstance(s, dict)]
    if isinstance(obj, dict):
        return [obj]
    return []


LTF_MAP = {"15m": "5m", "1h": "15m", "4h": "1h"}
LTF_STEP_MS = {"5m": 5 * 60_000, "15m": 15 * 60_000, "1h": 3_600_000}
LTF_OKX_BAR = {"5m": "5m", "15m": "15m", "1h": "1H"}
# Confirmed-break / LTF-timing stages attach chart 1 (main TF) + chart 2 (LTF live).
# Pure exit/terminal kinds stay out unless they were already LTF kinds.
LTF_STAGE_KINDS = frozenset({
    "valid_break_confirm",
    "stage_first_entry_hint",
    "stage_three_close_left",
    "stage_first_retest_entry",
    "stage_second_entry_hint",
    "stage_third_entry_hint",
    "stage_fourth_entry_hint",
    "stage_retest_fail_nonideal",
    "stage_rebreak_third_entry",
    "stage_rs_reject_second_entry",
    "stage_rs_reject_third_entry",
    "stage_retest_fail_after_fib",
    "stage_retest_fail_after_second",
    "stage_retest_fail_no_pullback_confirm",
    "stage_neck_reclaim_warn",
    "stage_retest_wick_only",
    "stage_retest_success_watch",
    "stage_high_vol_up_warn",
    "neckline_retest_failure",
    "stage_ltf_preentry_window",
    "stage_ltf_preentry_cancel",
    "stage_ltf_neck_retest_start",
    "stage_reclaim_warn_no_add",
    "stage_ltf_neck_reclaim_success",
    "stage_ltf_neck_reclaim_fail",
    "stage_ltf_rs_retest_start",
    "stage_ltf_rs_reclaim_success",
    "stage_ltf_rs_reclaim_fail",
    "stage_ltf_rs_strong_vol_warn",
    "stage_reclaim_early_exit",
    "stage_intrabar_rs_pierce",
    "stage_intrabar_rs_pierce_warn",
    "stage_rs_intrabar_pierce_alert",
    "stage_rs_reclaim_exit",
})


def _live_target_last(spec: dict, step: int, *, live: bool = True) -> int:
    """T-98: Always refresh right boundary to latest real-time kline unless explicitly frozen."""
    base_last = int(spec["last_open_ms"])
    if not live or spec.get("freeze_right_boundary"):
        return base_last
    now_ms = int(time.time() * 1000)
    latest_open = (now_ms // step) * step
    return max(base_last, latest_open)


def _binance_futures_frame(symbol: str, params: dict, *, prefer_web: bool = False,
                          ltf_limit: int | None = None) -> pd.DataFrame:
    """Re-fetch Binance klines from the futures chain only. Never calls spot."""
    errors = []
    hosts = (BD._fapi_www, BD._fapi) if prefer_web else (BD._fapi, BD._fapi_www)
    for fn in hosts:
        try:
            return fn(symbol, params)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{fn.__name__}: {type(e).__name__} {e}")
    interval = str(params.get("interval") or "")
    limit = int(ltf_limit or params.get("limit") or 500)
    try:
        return BD._okx_proxy(symbol, interval, limit, None, allow_okx_in_pool=True)
    except Exception as e:  # noqa: BLE001
        errors.append(f"okx: {type(e).__name__} {e}")
    raise BD.SourceUnavailable(
        f"{symbol} {interval}: no futures source for chart ({'; '.join(errors)})"
    )


def fetch_frame(sig: dict, spec: dict, *, live: bool = True) -> pd.DataFrame:
    tf = spec["tf"]
    n = int(spec.get("n_bars") or 300)
    step = BAR_MS[tf]
    last = _live_target_last(spec, step, live=live)
    # Expand window n if advancing right boundary would push earliest pattern anchor out of range
    idx_ms = spec.get("idx_ms") if isinstance(spec.get("idx_ms"), dict) else {}
    if idx_ms:
        try:
            earliest = min(int(v) for v in idx_ms.values() if v is not None)
            need_n = int((last - earliest) // step) + 45
            if need_n > n:
                n = min(need_n, 1000)
        except Exception:
            pass
    symbol = str(sig.get("symbol") or "")
    src = sig.get("data_source") or ("okx_swap" if sig.get("exchange") == "okx" else "binance_fapi")
    if src == "okx_swap" or BD.is_okx_proxy_source(src):
        inst = symbol if symbol.endswith("-SWAP") else BD.okx_inst(symbol)
        elapsed = max(0, int((time.time() * 1000 - last) // step))
        df = okx_market.fetch_okx_klines(inst, OKX_BAR[tf], min(n + elapsed + 2, 5000))
    else:
        params = {"interval": BIN_INTERVAL[tf], "limit": min(n, 1000), "endTime": last + step - 1}
        df = _binance_futures_frame(symbol, params, prefer_web=(src == BD.SRC_FAPI_WEB))
    df = df[df["open_time"].astype("int64") <= last].tail(n).copy()
    df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.reset_index(drop=True)


def fetch_ltf_frame(sig: dict, spec: dict, *, limit: int = 120, end_ms: int | None = None) -> pd.DataFrame:
    """Fetch real-time small-timeframe klines (15m->5m, 1H->15m, 4H->1H) up to now (or end_ms)."""
    htf = str(spec.get("tf") or sig.get("timeframe") or "15m").lower()
    ltf = LTF_MAP.get(htf)
    if not ltf:
        raise ValueError(f"unsupported htf for LTF status chart: {htf}")
    lstep = LTF_STEP_MS[ltf]
    symbol = str(sig.get("symbol") or "")
    src = sig.get("data_source") or ("okx_swap" if sig.get("exchange") == "okx" else "binance_fapi")
    now_ms = int(end_ms) if end_ms is not None else int(time.time() * 1000)
    if src == "okx_swap" or BD.is_okx_proxy_source(src):
        inst = symbol if symbol.endswith("-SWAP") else BD.okx_inst(symbol)
        df = okx_market.fetch_okx_klines(inst, LTF_OKX_BAR[ltf], min(limit + 10, 500))
    else:
        params = {"interval": ltf, "limit": min(limit, 500), "endTime": now_ms}
        df = _binance_futures_frame(symbol, params, prefer_web=(src == BD.SRC_FAPI_WEB),
                                    ltf_limit=limit)
    df = df[df["open_time"].astype("int64") <= now_ms].tail(limit).copy()
    return df.reset_index(drop=True)


def _needs_ltf_chart(sig: dict, *, force: bool = False) -> bool:
    if force:
        return True
    if not isinstance(sig, dict):
        return False
    kind = str(sig.get("kind") or sig.get("stage_kind") or "")
    if kind in LTF_STAGE_KINDS:
        return True
    sid = str(sig.get("signal_id") or "")
    if any(sid.startswith(k + "|") or sid == k for k in LTF_STAGE_KINDS):
        return True
    for nested in sig.get("signals") or []:
        if isinstance(nested, dict) and nested is not sig and _needs_ltf_chart(nested):
            return True
    return False


def _finite_px(v):
    try:
        if v is None or v == "":
            return None
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _shoulder_sources(sig: dict, spec: dict, layer: dict, disp: dict) -> list:
    """layer / sig / display / 票对象，按补传右肩真极值的查找顺序。"""
    out = []
    for src in (layer, sig, disp):
        if isinstance(src, dict):
            out.append(src)
    ticket_objs = []
    if isinstance(sig, dict):
        for k in ("row", "stage_chart", "ticket"):
            v = sig.get(k)
            if isinstance(v, dict):
                ticket_objs.append(v)
    if isinstance(spec, dict):
        for k in ("row", "display"):
            v = spec.get(k)
            if isinstance(v, dict):
                ticket_objs.append(v)
    for src in ticket_objs:
        if src not in out:
            out.append(src)
    return out


def resolve_ltf_rs_extreme(sig: dict, spec: dict, df_ltf=None, *, layer=None, disp=None):
    """小周期子浪用的右肩真极值。

    做多取 rs_low，做空取 rs_high。绝不回退到票面 rs：短线票的 rs 常被写成官方止损。
    对应字段为空时，若右肩周期落在已取到的小周期 K 线内，取该周期真实最低/最高价。
    """
    sig = sig if isinstance(sig, dict) else {}
    spec = spec if isinstance(spec, dict) else {}
    layer = layer if isinstance(layer, dict) else (
        sig.get("t90_reclaim_layer") if isinstance(sig.get("t90_reclaim_layer"), dict) else {}
    )
    if disp is None:
        disp = spec.get("display") if isinstance(spec.get("display"), dict) else (
            spec.get("row") if isinstance(spec.get("row"), dict) else {}
        )
    disp = disp if isinstance(disp, dict) else {}
    is_long = _is_long(sig, spec)
    key = "rs_low" if is_long else "rs_high"
    for src in _shoulder_sources(sig, spec, layer, disp):
        v = _finite_px(src.get(key))
        if v is not None:
            return v
    # 字段缺失：用 R_ms 所在主周期覆盖的小周期真实极值。不使用 meta/票面 rs。
    try:
        import chart_cst_time as CCT
        idx_ms = spec.get("idx_ms") if isinstance(spec.get("idx_ms"), dict) else {}
        rs_ms = CCT.resolve_shoulder_ms(
            {
                "R_ms": idx_ms.get("R") or sig.get("R_ms") or sig.get("rs_t"),
                "rs_t": sig.get("rs_t"),
                "chart_spec": spec,
            },
            spec,
        ).get("R")
        if rs_ms is None or df_ltf is None or getattr(df_ltf, "empty", True):
            return None
        htf = str(spec.get("tf") or sig.get("timeframe") or "15m").lower()
        step = CCT.htf_step_ms(htf)
        ot = df_ltf["open_time"].astype("int64")
        hits = df_ltf[(ot >= int(rs_ms)) & (ot < int(rs_ms) + int(step))]
        if hits.empty:
            return None
        if is_long:
            return float(hits["low"].astype(float).min())
        return float(hits["high"].astype(float).max())
    except Exception:
        return None


def render_ltf_status_for_signal(sig: dict, out_dir: Path, payload_spec=None, *, end_ms: int | None = None) -> Path:
    """Render the companion LTF real-time counter-attack status chart (2nd chart)."""
    from render_ltf_status_chart import plot_ltf_status_chart
    spec = _spec_of(sig, payload_spec)
    if not isinstance(spec, dict):
        raise ValueError("no chart_spec in payload")
    htf = str(spec.get("tf") or sig.get("timeframe") or "15m").lower()
    ltf = LTF_MAP.get(htf)
    if not ltf:
        raise ValueError(f"unsupported htf: {htf}")
    df_ltf = fetch_ltf_frame(sig, spec, limit=120, end_ms=end_ms)
    idx_ms = spec.get("idx_ms") if isinstance(spec.get("idx_ms"), dict) else {}
    disp = spec.get("display") if isinstance(spec.get("display"), dict) else (spec.get("row") if isinstance(spec.get("row"), dict) else {})
    layer = sig.get("t90_reclaim_layer") if isinstance(sig.get("t90_reclaim_layer"), dict) else {}
    ev = layer.get("evidence") if isinstance(layer.get("evidence"), dict) else {}
    meta = {
        "exchange": sig.get("exchange") or "",
        "symbol": sig.get("symbol") or "",
        "htf_tf": htf,
        "ltf_tf": ltf,
        "side": "long" if _is_long(sig, spec) else "short",
        "t1": idx_ms.get("lt"),
        "t2": idx_ms.get("rt"),
        "y1": spec.get("y1"),
        "y2": spec.get("y2"),
        "tb": idx_ms.get("break_i"),
        "entry": disp.get("official_entry") or disp.get("suggest_entry") or disp.get("entry") or sig.get("entry"),
        "stop": disp.get("stop") or sig.get("stop"),
        "rs": layer.get("rs") or disp.get("rs") or sig.get("rs"),
        "rs_extreme": resolve_ltf_rs_extreme(sig, spec, df_ltf, layer=layer, disp=disp),
        "reclaim_line": layer.get("reclaim_line") or disp.get("reclaim_line"),
        "trigger_bar_ms": layer.get("bar_ms") or sig.get("bar_open_ms"),
        "vol_ratio": ev.get("vol_ratio"),
        "judgment": layer.get("reason") or "",
        "L_ms": idx_ms.get("L") or sig.get("L_ms") or disp.get("L_ms"),
        "H_ms": idx_ms.get("H") or sig.get("H_ms") or disp.get("H_ms"),
        "R_ms": idx_ms.get("R") or sig.get("R_ms") or sig.get("rs_t") or disp.get("R_ms"),
        "chart_spec": spec,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = sig.get("signal_id") or "|".join(str(sig.get(k) or "") for k in ("exchange", "symbol", "timeframe"))
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sid)).strip("_")
    out = out_dir / f"{safe}_ltf_{ltf}.png"
    return plot_ltf_status_chart(df_ltf, meta, out)


def _is_long(sig: dict, spec: dict) -> bool:
    if spec.get("side") in ("long", "short"):
        return spec.get("side") == "long"
    if spec.get("pattern") in ("ihs", "hs"):
        return spec.get("pattern") == "ihs"
    return CPS.side_of(sig) == "long"


def _spec_of(sig: dict, payload_spec=None):
    spec = sig.get("chart_spec")
    if isinstance(spec, dict):
        return spec
    if isinstance(payload_spec, dict):
        return payload_spec
    tk = sig.get("stage_chart")
    if isinstance(tk, dict):
        return CPS.spec_from_ticket(tk)
    return None


def render_one(sig: dict, out_dir: Path, payload_spec=None) -> Path:
    spec = _spec_of(sig, payload_spec)
    if not isinstance(spec, dict):
        raise ValueError("no chart_spec in payload")
    df = fetch_frame(sig, spec)
    if df.empty:
        raise ValueError("no klines")
    dfi = add_indicators(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = sig.get("signal_id") or "|".join(str(sig.get(k) or "") for k in ("exchange", "symbol", "timeframe",
                                                                            "H_time", "status"))
    for cn, en in STATUS_EN.items():
        sid = sid.replace(cn, en)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", sid).strip("_") or "chart"
    out = out_dir / f"{safe}.png"
    if spec.get("compact"):
        row = CPS.resolve_indices(spec, dfi)
        row.setdefault("exchange", sig.get("exchange"))
        row.setdefault("symbol", sig.get("symbol"))
        CPS.hydrate_chart_display(row, dfi, side=("long" if _is_long(sig, spec) else "short"))
        if _is_long(sig, spec):
            from render_ihs_long_chart import plot_ihs_long
            return Path(plot_ihs_long(dfi, row, out, title_extra=spec.get("title_extra") or "",
                                      tf_label=spec.get("tf_label") or spec.get("tf") or "15m"))
        SC.plot_setup(dfi, row, out, title_extra=spec.get("title_extra") or "",
                      tf_label=spec.get("tf_label") or "15m")
        return out
    pos = {int(t): i for i, t in enumerate(dfi["open_time"].astype("int64"))}
    row = dict(spec.get("row") or {})
    for k, ms in spec["idx_ms"].items():
        if int(ms) not in pos:
            raise ValueError(f"bar {k} ({ms}) not in re-fetched window")
        row[k] = pos[int(ms)]
    row["y1"], row["y2"] = float(spec["y1"]), float(spec["y2"])
    CPS.hydrate_chart_display(row, dfi, side=("long" if _is_long(sig, spec) else "short"))
    if spec.get("other_idx_ms"):
        other = {k: pos[int(ms)] for k, ms in spec["other_idx_ms"].items() if int(ms) in pos}
        if len(other) == len(spec["other_idx_ms"]):
            other["y1"], other["y2"] = (float(x) for x in spec["other_y"])
            row["_nested_other"] = other
    if _is_long(sig, spec) and all(k in row for k in ("L", "H", "R", "lt", "rt")):
        from render_ihs_long_chart import plot_ihs_long
        return Path(plot_ihs_long(dfi, row, out, title_extra=spec.get("title_extra") or "",
                                  tf_label=spec.get("tf_label") or "15m"))
    SC.plot_setup(dfi, row, out, title_extra=spec.get("title_extra") or "", tf_label=spec.get("tf_label") or "15m")
    return out


def specs_from_repo_state(query: str, state_path: Path | None = None) -> list[dict]:
    """Rebuild pseudo-signals with chart_spec from committed stage-tracking delivered tickets."""
    state_path = state_path or (HERE.parent / "state" / "stage_tracking" / "stage_tracking_followup_state.json")
    st = json.loads(Path(state_path).read_text(encoding="utf-8"))
    out = []
    seen = set()
    for sect in ("delivered_tickets", "tickets"):
        d = st.get(sect) or {}
        vals = d.values() if isinstance(d, dict) else d
        for tk in vals:
            if not isinstance(tk, dict):
                continue
            sid = str(tk.get("signal_id") or "")
            if query not in sid and query != str(tk.get("symbol") or ""):
                continue
            if sid in seen:
                continue
            spec = tk.get("chart_spec") if isinstance(tk.get("chart_spec"), dict) else CPS.spec_from_ticket(tk)
            if not isinstance(spec, dict):
                continue
            seen.add(sid)
            row_tk = tk.get("row") if isinstance(tk.get("row"), dict) else {}
            item = {"signal_id": sid, "exchange": tk.get("exchange"), "symbol": tk.get("symbol"),
                    "timeframe": tk.get("tf"), "side": tk.get("side"), "pattern": tk.get("pattern"),
                    "chart_spec": spec}
            for k in ("rs_low", "rs_high", "rs", "stop", "rs_t", "R_ms"):
                if tk.get(k) is not None:
                    item[k] = tk.get(k)
                elif row_tk.get(k) is not None:
                    item[k] = row_tk.get(k)
            if row_tk:
                item["row"] = row_tk
            out.append(item)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--payload", required=False, help="payload JSON file, or - for stdin")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--from-repo-state", action="store_true",
                    help="rebuild chart_spec from state/stage_tracking delivered tickets (truncated webhook)")
    ap.add_argument("--signal-id", default="", help="signal_id (or symbol) to look up with --from-repo-state")
    ap.add_argument("--state", default=None, help="override stage tracking state path")
    ap.add_argument("--with-ltf", action="store_true", help="also render LTF real-time counter-attack status chart")
    a = ap.parse_args()
    payload_spec = None
    if a.from_repo_state:
        sigs = specs_from_repo_state(a.signal_id, Path(a.state) if a.state else None)
        if not sigs:
            print(f"NOCHART {a.signal_id} no delivered ticket in repo state")
    else:
        text = sys.stdin.read() if a.payload == "-" else Path(a.payload).read_text(encoding="utf-8")
        obj = json.loads(text)
        sigs = _signals(obj)
        if isinstance(obj, dict) and isinstance(obj.get("chart_spec"), dict):
            payload_spec = obj["chart_spec"]
    charts = {}
    ltf_charts = {}
    for s in sigs:
        sid = s.get("signal_id") or s.get("symbol")
        try:
            p = render_one(s, Path(a.out_dir), payload_spec)
            charts[sid] = str(p)
            print(f"CHART {sid} {p}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"NOCHART {sid} {type(e).__name__}: {e}", flush=True)
        if _needs_ltf_chart(s, force=bool(a.with_ltf)):
            try:
                lp = render_ltf_status_for_signal(s, Path(a.out_dir), payload_spec)
                ltf_charts[sid] = str(lp)
                print(f"LTF_CHART {sid} {lp}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"NOLTFCHART {sid} {type(e).__name__}: {e}", flush=True)
    out_obj = {"charts": charts}
    if ltf_charts:
        out_obj["ltf_charts"] = ltf_charts
    print(json.dumps(out_obj, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
