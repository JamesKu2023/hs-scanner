"""候选修法：分数板高周期 A/B/C 补齐（只标注，只写候选键 htf_board_state_filled）。

问题：
- 头肩顶 15m：scan_15m.live_v6 先调 NSAS.attach_score_and_alt_stop（带 1H 数据），
  但 notify_score_and_alt_stop.in_scope 在行级 pattern_quality_eligibility 为「不合格」时返回 False，
  _clear_fields 把 htf_align_state 清成 ""。之后 PCS.attach_cull_and_score100 才打分，只能看到空串 → 高周期缺失。
  例：IDOLUSDT 21:36，主挑紧凑左肩资格不合格，同头同右肩大浪左肩合格并据此通知。
- 1H / 4H 头肩顶：scan_htf.make_row 同样调 NSAS（高周期分别是 4H / 日线），同样会被清空；
  且 scan_htf 不调用 PCS，1H/4H 行目前根本没有 score100 分数板。
- 倒头肩 15m：ihs_long_notify_path.scan_pool 从不调用 NSAS，也不取 1H，行里根本没有 htf_align_state 键 → 缺失。
- 盘中触线：intrabar_touch_notify 只发文字 payload（无图、无分数板字段）。

修法：打分前，若 htf_align_state 为空串或缺失，用生产既有 NSAS.compute_htf_align 在对应上一周期数据、同一时刻
只读重算一次，结果只写候选专用键 htf_board_state_filled（不写回 htf_align_*，不动四维/对照止损字段）。
重算结果为「数据缺失」或没有上一周期数据时不填，分数板仍标缺失。
上一周期：15m→1H，1H→4H，4H→日线（与 NSAS.HTF_TF_LABEL_BY_PATTERN 一致）。
不改 in_scope、不改任何通知门、不改 note / notify_body。任何异常都吞掉，不影响扫描与通知。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, Path("/workspace/trading/backtest"), Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import pandas as pd  # noqa: E402

FILLED_KEY = "htf_board_state_filled"
SOURCE_KEY = "htf_board_fill_source"
VALID_STATES = ("空头排列", "多头排列", "均线缠绕", "横盘")

# 形态周期 → 上一周期（币安 interval, 欧易 bar, 周期长度, 根数）
UP_TF = {
    "15m": ("1h", "1H", pd.Timedelta(hours=1), 300),
    "1h": ("4h", "4H", pd.Timedelta(hours=4), 300),
    "4h": ("1d", "1Dutc", pd.Timedelta(days=1), 200),
}
FETCH_TIMEOUT_SEC = float(os.environ.get("HTF_BOARD_FETCH_TIMEOUT_SEC", "6"))
CACHE_TTL_SEC = 120.0
_CACHE: dict = {}


def _tf_of(row: dict) -> str:
    tf = str(row.get("timeframe") or row.get("tf") or "15m").strip().lower()
    if tf.startswith("nested-"):
        tf = tf[len("nested-"):]
    return tf or "15m"


def up_delta_for_row(row: dict):
    spec = UP_TF.get(_tf_of(row))
    return None if spec is None else spec[2]


def needs_fill(row: dict) -> bool:
    state = str(row.get("htf_align_state") or "")
    return (not state) or state in ("数据缺失", "缺失")


def fill_htf_for_board(row: dict, df_htf=None, htf_ts=None, htf_bar_delta=None) -> dict:
    """只标注。返回 row。"""
    if not isinstance(row, dict):
        return row
    if not needs_fill(row):
        row[SOURCE_KEY] = "row_htf_align_state"
        return row
    if df_htf is None or htf_ts is None or htf_bar_delta is None:
        row[SOURCE_KEY] = "no_htf_input"
        return row
    import notify_score_and_alt_stop as NSAS  # production, read-only
    res = NSAS.compute_htf_align(dict(row), df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=htf_bar_delta)
    st = str(res.get("htf_align_state") or "")
    if st in VALID_STATES:
        row[FILLED_KEY] = st
        row[SOURCE_KEY] = "recomputed_nsas_compute_htf_align"
        row["htf_board_fill_detail"] = {
            "htf_align_tf": res.get("htf_align_tf"),
            "ema20": res.get("htf_align_ema20"),
            "ema60": res.get("htf_align_ema60"),
            "bar_open": str(res.get("htf_align_bar_open")),
        }
    else:
        row[SOURCE_KEY] = "recomputed_missing"
    return row


# ------------------------------------------------------------------ 取上一周期（只读，带超时与缓存）
def _fetch_up_frame(exchange: str, sym: str, tf: str):
    up_bin, up_okx, _delta, limit = UP_TF[tf]
    try:
        import kline_cache as KC
        if exchange == "okx":
            df = KC.fetch_okx_closed(sym, up_bin, limit)
        else:
            df = KC.fetch_binance_closed(sym, up_bin, limit)
    except Exception as e:
        try:
            import kline_cache as KC
            KC.note_error(f"htf_board_fill {exchange}:{sym} {tf}", e)
        except Exception:
            print(f"  kline_cache error htf_board_fill {exchange}:{sym}: {type(e).__name__}: {e}", flush=True)
        if exchange == "okx":
            import okx_market
            df = okx_market.fetch_okx_klines(sym, up_okx, limit)
        else:
            import binance_data
            df = binance_data.fetch(sym, up_bin, limit)
    if df is None or not len(df):
        return None
    df = df.copy()
    if "dt" not in df.columns:
        df["dt"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.reset_index(drop=True)


def fetch_up_frame_cached(exchange: str, sym: str, tf: str, *, timeout: float | None = None):
    """取该币上一周期 K 线；失败/超时返回 None。同一进程内缓存 CACHE_TTL_SEC 秒。"""
    if tf not in UP_TF or not sym:
        return None
    timeout = FETCH_TIMEOUT_SEC if timeout is None else float(timeout)
    key = (exchange or "binance", sym, tf)
    hit = _CACHE.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_TTL_SEC:
        return hit[1]
    box: dict = {}

    def _work():
        try:
            box["df"] = _fetch_up_frame(exchange or "binance", sym, tf)
        except Exception as e:  # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=_work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive() or "df" not in box:
        return None
    _CACHE[key] = (time.monotonic(), box["df"])
    return box["df"]


def _now_utc():
    return pd.Timestamp.now(tz="UTC")


def fill_row_before_score(row: dict, *, df_up=None, htf_ts=None, allow_fetch: bool = False) -> dict:
    """打分前补齐分数板高周期。df_up 为扫描已有的上一周期数据时直接用；否则 allow_fetch 时按需只读取数。
    永不抛异常。"""
    try:
        if not isinstance(row, dict) or not needs_fill(row):
            return row
        if row.get(FILLED_KEY):
            return row
        tf = _tf_of(row)
        spec = UP_TF.get(tf)
        if spec is None:
            row[SOURCE_KEY] = "unsupported_tf"
            return row
        delta = spec[2]
        ts = htf_ts if htf_ts is not None else _now_utc()
        src_fetch = False
        if df_up is None and allow_fetch:
            df_up = fetch_up_frame_cached(row.get("exchange") or "binance", row.get("symbol"), tf)
            src_fetch = True
            if df_up is None:
                row[SOURCE_KEY] = "fetch_failed_or_timeout"
                return row
        fill_htf_for_board(row, df_htf=df_up, htf_ts=ts, htf_bar_delta=delta)
        if src_fetch and row.get(SOURCE_KEY) == "recomputed_nsas_compute_htf_align":
            row[SOURCE_KEY] = "fetched_up_tf_nsas_compute_htf_align"
    except Exception as e:  # noqa: BLE001
        try:
            row[SOURCE_KEY] = f"fill_error:{type(e).__name__}"
        except Exception:
            pass
    return row


def attach_board_for_chart(row: dict, df, *, side: str | None = None, htf_ts=None,
                           allow_fetch: bool = True) -> dict:
    """只给出图用：在副本上补齐高周期并用候选 PCS 打分，返回带 score100_* 的副本。
    不改传入 row（不改通知 payload、状态、淘汰判定）。失败时返回原 row。"""
    try:
        import copy
        import pattern_cull_and_score100 as PCS
        plot_row = copy.deepcopy(row)
        if side in ("long", "short"):
            plot_row["side"] = side
        fill_row_before_score(plot_row, htf_ts=htf_ts, allow_fetch=allow_fetch)
        keep = {k: plot_row.get(k) for k in ("status", "pattern_cull", "notify_blocked_by_cull",
                                             "may_enter_notify_review")}
        PCS.attach_cull_and_score100(plot_row, df, _htf_fill=False)
        for k, v in keep.items():
            if v is None:
                plot_row.pop(k, None)
            else:
                plot_row[k] = v
        return plot_row
    except Exception:  # noqa: BLE001
        return row
