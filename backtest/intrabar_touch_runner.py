"""两档 15m 收盘扫描之间的盘中触线检查（隔离候选，dry-run）。

流程：
1. 收盘扫描后，把「已认出、尚未因收盘破颈送达」的结构写进观察清单
   scan_out_candidate/intrabar_watchlist.json（本候选提供 build_watchlist_entry）。
   生产收盘扫描目前不落这份清单 —— 未接线。
2. 档间（例如每 1–3 分钟）调用 run_intrabar_check：
   - 拉**包含形成中 15m 棒**的 K 线（fetch 不丢最后一根）；
   - 做多：形成中棒 high 越过该结构外延颈线；做空：low 越过；
   - 首次触线 → 生成「盘中触线·未收盘」通知内容，写 dry-run 文件；
   - 该根后来收盘收回颈内 → 另写「触线后收回」记录；原触线通知不改成可入场；
   - 该根收盘确认破颈 → 记「收盘确认破颈」，交给现有收盘通知路径去重。
3. 账本独立：intrabar_touch_ledger.json，键 = 结构键|touch。不碰生产 pushed_state / delivery.sqlite。

入场纪律仍未回踩不追多/不追空。不加 5m 头肩。不改 SLOT_MINUTES、止损、RR_MIN。不下单。
不 POST 任何 webhook（本候选没有 post 函数）。
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in (HERE, Path("/workspace/trading/backtest"), Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import forming_bar_neck_touch as FT  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
BAR_MS = 15 * 60 * 1000
OUT_DIR = HERE.parent / "scan_out_candidate"
WATCHLIST = OUT_DIR / "intrabar_watchlist.json"
LEDGER = OUT_DIR / "intrabar_touch_ledger.json"
DRY_PAYLOAD = OUT_DIR / "intrabar_touch_dry_run_payload.json"
WATCH_TICKETS = HERE / "scan_out" / "intrabar_watch_tickets.json"

STATUS_TOUCH = FT.STATUS_TOUCH                    # 盘中触线·未收盘
STATUS_RECLAIMED = FT.STATUS_TOUCH_RECLAIMED      # 触线后收回
STATUS_CLOSE_CONFIRMED = "收盘确认破颈"
ENTRY_DISCIPLINE = {"long": "未回踩不追多", "short": "未回踩不追空"}
RR_MIN = 1.0  # 含边界；不改官方止损


def _neck_at(y1, y2, lt, rt, x) -> float:
    if rt == lt:
        return float(y1)
    return float(y1 + (y2 - y1) * (float(x) - lt) / (rt - lt))


def _rr_from_neck(entry: dict, df, nk: float) -> float | None:
    """给定破位/回踩颈线价，算官方计划盈亏比。risk<=0 返回 None。"""
    import numpy as np
    H, R = int(entry["H"]), int(entry["R"])
    lt, rt = int(entry["lt"]), int(entry["rt"])
    y1, y2 = float(entry["y1"]), float(entry["y2"])
    side = entry.get("side") or "short"
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    n = len(df)
    if n < 15 or max(H, R, lt, rt) >= n:
        return None
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr = float(np.nanmean(tr[-14:]))
    if not np.isfinite(atr) or atr <= 0:
        return None
    nk_h = _neck_at(y1, y2, lt, rt, H)
    if side == "long":
        hgt = float(nk_h - low[H])
        if hgt <= 0:
            return None
        stop = float(low[R] - 0.5 * atr)
        t1 = float(nk + hgt)
        risk = float(nk) - stop
        if risk <= 0:
            return None
        return float((t1 - float(nk)) / risk)
    hgt = float(high[H] - nk_h)
    if hgt <= 0:
        return None
    stop = float(high[R] + 0.5 * atr)
    t1 = float(nk - hgt)
    risk = stop - float(nk)
    if risk <= 0:
        return None
    return float((float(nk) - t1) / risk)


def official_plan_rr_from_entry(entry: dict, df, *, touch_i: int | None = None,
                                touch_neck: float | None = None) -> float | None:
    """观察清单结构的官方计划盈亏比（回踩颈线入场）。

    颈线口径（触线当时，不自创定义）：
    1) 行上已有触线颈线字段（touch_neck / neck_at_touch / touch_bar_neck）优先；
    2) 否则用触线那根（touch_i）的外延颈线；
    3) 再否则用右肩后一根（R+1）颈线（观望态）。
    不再用当前末棒外延颈线（会把远离后的 risk<=0 误当成「算不出」）。
    """
    try:
        L, H, R = int(entry["L"]), int(entry["H"]), int(entry["R"])
        lt, rt = int(entry["lt"]), int(entry["rt"])
        y1, y2 = float(entry["y1"]), float(entry["y2"])
        n = len(df)
        if n < 15 or max(L, H, R, lt, rt) >= n:
            return None
        # 1) 行上字段
        nk = touch_neck
        if nk is None:
            for k in ("touch_neck", "neck_at_touch", "touch_bar_neck"):
                if entry.get(k) is not None:
                    try:
                        nk = float(entry[k])
                        break
                    except (TypeError, ValueError):
                        pass
        # 2) 触线那根
        if nk is None and touch_i is not None and 0 <= int(touch_i) < n:
            nk = _neck_at(y1, y2, lt, rt, int(touch_i))
        # 3) 右肩后一根
        if nk is None:
            x = R + 1
            if x >= n:
                return None
            nk = _neck_at(y1, y2, lt, rt, x)
        return _rr_from_neck(entry, df, float(nk))
    except Exception:
        return None


def official_stop_from_entry(entry: dict, df) -> float | None:
    """T-57 只读：与 _rr_from_neck 同一官方止损口径（做空 右肩高+0.5×ATR14，做多 右肩低−0.5×ATR14）。
    只用于盘中触线通知附仓位核算；不改任何判定。算不出返回 None。"""
    try:
        import numpy as np
        H, R = int(entry["H"]), int(entry["R"])
        lt, rt = int(entry["lt"]), int(entry["rt"])
        side = entry.get("side") or "short"
        high = df["high"].to_numpy(float)
        low = df["low"].to_numpy(float)
        close = df["close"].to_numpy(float)
        n = len(df)
        if n < 15 or max(H, R, lt, rt) >= n:
            return None
        tr = np.maximum(high[1:] - low[1:],
                        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
        atr = float(np.nanmean(tr[-14:]))
        if not np.isfinite(atr) or atr <= 0:
            return None
        if side == "long":
            return float(low[R] - 0.5 * atr)
        return float(high[R] + 0.5 * atr)
    except Exception:
        return None


def official_plan_rr_both(entry: dict, df, *, touch_i: int | None = None,
                          touch_neck: float | None = None) -> dict:
    """同时给出触线当时与右肩后一根两种口径，便于审计差异。"""
    L = H = R = lt = rt = None
    try:
        R = int(entry["R"]); lt = int(entry["lt"]); rt = int(entry["rt"])
        y1, y2 = float(entry["y1"]), float(entry["y2"])
        n = len(df)
        nk_touch = touch_neck
        if nk_touch is None:
            for k in ("touch_neck", "neck_at_touch", "touch_bar_neck"):
                if entry.get(k) is not None:
                    nk_touch = float(entry[k]); break
        if nk_touch is None and touch_i is not None and 0 <= int(touch_i) < n:
            nk_touch = _neck_at(y1, y2, lt, rt, int(touch_i))
        nk_r1 = _neck_at(y1, y2, lt, rt, R + 1) if (R + 1) < n else None
        rr_touch = _rr_from_neck(entry, df, float(nk_touch)) if nk_touch is not None else None
        rr_r1 = _rr_from_neck(entry, df, float(nk_r1)) if nk_r1 is not None else None
        # 旧错误口径：末棒外延
        nk_last = _neck_at(y1, y2, lt, rt, n - 1) if n else None
        rr_last = _rr_from_neck(entry, df, float(nk_last)) if nk_last is not None else None
        return dict(neck_touch=nk_touch, rr_touch=rr_touch,
                    neck_r1=nk_r1, rr_r1=rr_r1,
                    neck_last_bar=nk_last, rr_last_bar=rr_last)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


def official_rr_blocks_touch(entry: dict, df, *, touch_i: int | None = None,
                             touch_neck: float | None = None) -> bool:
    """官方计划盈亏比 < RR_MIN → 挡盘中触线通知。

    用触线当时颈线。若触线当时算不出，再用右肩后一根复核：若其 RR < 1 则仍挡，
    避免「末棒外延算不出」把本该 <1 的触线放过去。两种都算不出才不拦（缺数据）。
    """
    both = official_plan_rr_both(entry, df, touch_i=touch_i, touch_neck=touch_neck)
    rr = both.get("rr_touch")
    if rr is None:
        rr = official_plan_rr_from_entry(entry, df, touch_i=touch_i, touch_neck=touch_neck)
    if rr is not None:
        return bool(rr < RR_MIN)
    rr_r1 = both.get("rr_r1")
    if rr_r1 is not None and rr_r1 < RR_MIN:
        return True
    return False


def _now_sh() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def _sh_ms(ms) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(TZ).strftime("%Y-%m-%d %H:%M")


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ------------------------------------------------------------------ data incl. forming bar
TF_BAR_MS = {"15m": 15 * 60 * 1000, "1h": 60 * 60 * 1000, "4h": 4 * 60 * 60 * 1000}
TF_OKX_BAR = {"15m": "15m", "1h": "1H", "4h": "4H"}
TF_DEFAULT_LIMIT = {"15m": 500, "1h": 300, "4h": 300}
TF_UP_DELTA = {"15m": pd.Timedelta(hours=1), "1h": pd.Timedelta(hours=4), "4h": pd.Timedelta(days=1)}


def _entry_tf(entry: dict | None) -> str:
    if not isinstance(entry, dict):
        return "15m"
    tf = str(entry.get("timeframe") or entry.get("tf") or "15m").strip().lower()
    return tf if tf in TF_BAR_MS else "15m"


def fetch_tf_with_forming(exchange: str, sym: str, timeframe: str = "15m", limit: int | None = None) -> pd.DataFrame:
    """Public klines for 15m/1h/4h, KEEPING the forming (unclosed) last bar. Adds `closed` column."""
    tf = str(timeframe or "15m").strip().lower()
    if tf not in TF_BAR_MS:
        tf = "15m"
    lim = int(limit) if limit is not None else TF_DEFAULT_LIMIT[tf]
    bar_ms = TF_BAR_MS[tf]
    if exchange == "okx":
        import okx_market
        df = okx_market.fetch_okx_klines(sym, TF_OKX_BAR[tf], lim)
    else:
        import binance_data
        df = binance_data.fetch(sym, tf, lim)
    if df is None or not len(df):
        return pd.DataFrame()
    df = df.copy()
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    if "close_time" in df.columns:
        df["closed"] = df["close_time"].astype("int64") < now_ms
    else:
        df["closed"] = df["open_time"].astype("int64") + bar_ms <= now_ms
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    if "atr" not in df.columns and len(df) >= 2:
        _pc = df["close"].astype(float).shift(1)
        _tr = pd.concat([
            (df["high"].astype(float) - df["low"].astype(float)).abs(),
            (df["high"].astype(float) - _pc).abs(),
            (df["low"].astype(float) - _pc).abs(),
        ], axis=1).max(axis=1)
        df["atr"] = _tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    return df.reset_index(drop=True)


def fetch_15m_with_forming(exchange: str, sym: str, limit: int = 500) -> pd.DataFrame:
    """Public 15m klines, KEEPING the forming (unclosed) last bar (backward-compatible wrapper)."""
    return fetch_tf_with_forming(exchange, sym, "15m", limit)


def df_to_bars(df: pd.DataFrame) -> list[dict]:
    out = []
    for i in range(len(df)):
        out.append(dict(
            open_time=int(df["open_time"].iloc[i]),
            open=float(df["open"].iloc[i]), high=float(df["high"].iloc[i]),
            low=float(df["low"].iloc[i]), close=float(df["close"].iloc[i]),
            closed=bool(df["closed"].iloc[i]) if "closed" in df.columns else True,
        ))
    return out


def index_of_open_ms(df: pd.DataFrame, ms) -> int | None:
    if ms is None or not len(df):
        return None
    hits = (df["open_time"].astype("int64") == int(ms)).to_numpy().nonzero()[0]
    return int(hits[0]) if len(hits) else None


# ------------------------------------------------------------------ watchlist
def build_watchlist_entry(*, exchange: str, symbol: str, side: str, pattern: str,
                          L_ms, H_ms, R_ms, lt_ms, rt_ms, y1, y2,
                          L_time=None, H_time=None, R_time=None,
                          wave_case=None, row_ls_wave=None, p0_ms=None,
                          timeframe: str = "15m",
                          close_break_delivered: bool = False, extra: dict | None = None) -> dict:
    """One recognized structure. Indices are bar OPEN times (ms) so refetch realigns."""
    tf = str(timeframe or "15m").strip().lower()
    if tf not in TF_BAR_MS:
        tf = "15m"
    key = "|".join(["touch", exchange, symbol, tf, side, str(H_time or H_ms)])
    e = dict(
        structure_key=key, exchange=exchange, symbol=symbol, side=side, pattern=pattern,
        timeframe=tf, tf=tf,
        L_ms=int(L_ms), H_ms=int(H_ms), R_ms=int(R_ms), lt_ms=int(lt_ms), rt_ms=int(rt_ms),
        y1=float(y1), y2=float(y2), L_time=L_time, H_time=H_time, R_time=R_time,
        wave_case=wave_case, row_ls_wave=row_ls_wave, p0_ms=p0_ms,
        close_break_delivered=bool(close_break_delivered),
    )
    if extra:
        e.update(extra)
    return e


def load_watchlist(path: Path = WATCHLIST) -> list[dict]:
    d = _read_json(path, {"structures": []})
    items = list(d.get("structures") or [])
    try:  # T-76：观察名单里已停盘/交割结算的合约不再做盘中触线检查
        import contract_trading_filter as CTF
        items = [e for e in items if not isinstance(e, dict) or not e.get("symbol")
                 or CTF.is_tradable(str(e.get("exchange") or "binance"), str(e.get("symbol")))]
    except Exception:  # noqa: BLE001
        pass
    return items


# ------------------------------------------------------------------ per-structure check

_HTF_1H_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame | None]] = {}
_HTF_1H_CACHE_TTL_S = 60.0


def _standard_angle_and_blocked(entry: dict, df: pd.DataFrame, ix: dict) -> tuple[float | None, bool]:
    """T-65: 盘中触线对齐收盘标准夹角硬门（做空 [-6.0°, +9.0°] / 做多镜像 [-9.0°, +6.0°]）。"""
    try:
        side = (entry.get("side") or "short").lower()
        lt, rt, H = ix.get("lt"), ix.get("rt"), ix.get("H")
        y1, y2 = entry.get("y1"), entry.get("y2")
        if None in (lt, rt, H, y1, y2) or df is None or not len(df):
            return entry.get("neck_standard_angle_deg"), False
        if side == "long":
            import ihs_notify_gate as IHG
            head_low = float(df["low"].iloc[int(H)])
            ang = IHG.rounded_standard_neck_angle_deg_ihs(lt, y1, rt, y2, head_low)
            blocked = (ang is not None) and (not IHG.standard_angle_in_band(ang))
            return ang, bool(blocked)
        import neck_slope_priority as NSP
        head_high = float(df["high"].iloc[int(H)])
        ang = NSP.rounded_standard_neck_angle_deg(lt, y1, rt, y2, head_high)
        blocked = (ang is not None) and (not NSP.standard_angle_in_priority_band(ang))
        return ang, bool(blocked)
    except Exception:
        return entry.get("neck_standard_angle_deg"), False


def _evaluate_pattern_cull_and_score(
    entry: dict, df: pd.DataFrame, ix: dict,
    *, touch_i: int | None = None, std_angle: float | None = None,
) -> tuple[bool, dict]:
    """Reuse production cull + score100 (incl. T-63 尖峰弱肩硬门 via lt/rt/y1/y2 + open_)."""
    try:
        import pattern_cull_and_score100 as PCS
        row = dict(
            side=entry.get("side"),
            pattern=entry.get("pattern"),
            exchange=entry.get("exchange"),
            symbol=entry.get("symbol"),
            timeframe=_entry_tf(entry),
            L=ix.get("L"), H=ix.get("H"), R=ix.get("R"),
            lt=ix.get("lt"), rt=ix.get("rt"),
            y1=entry.get("y1"), y2=entry.get("y2"),
            status=STATUS_TOUCH,
        )
        if touch_i is not None:
            row["break_i"] = int(touch_i)
        if std_angle is not None:
            row["neck_standard_angle_deg"] = float(std_angle)
        elif entry.get("neck_standard_angle_deg") is not None:
            row["neck_standard_angle_deg"] = float(entry["neck_standard_angle_deg"])
        PCS.attach_cull_and_score100(row, df)
        culled = bool(row.get("notify_blocked_by_cull") or row.get("pattern_cull"))
        meta = {
            # T-76：评分模块写的是 score100_total（没有 score100 键），盘中触线报文的 score100 一直为空；这里补上。
            "score100": row.get("score100") if row.get("score100") is not None else row.get("score100_total"),
            "score100_total": row.get("score100_total"),
            "score100_summary_line": row.get("score100_summary_line"),
            "sym_span_label": row.get("sym_span_label"),
            "pattern_cull_reasons": list(row.get("pattern_cull_reasons") or []),
        }
        return culled, meta
    except Exception:
        return False, {}


def _pattern_culled(entry: dict, df: pd.DataFrame, ix: dict) -> bool:
    """Reuse production cull (pattern_cull_and_score100). Thresholds unchanged.
    Evaluation error → False (do not invent a cull).
    """
    culled, _ = _evaluate_pattern_cull_and_score(entry, df, ix)
    return culled


def _block_short_touch_t516(entry, df, ix, rec, meta) -> bool:
    blocked, summary = _short_structure_gate_blocks(entry, df, ix)
    if blocked:
        rec.update(touch_recorded=True, t516_structure_blocked=True,
                   t516_structure_summary=summary, **meta)
        return True
    return False


def _short_structure_gate_blocks(entry: dict, df: pd.DataFrame, ix: dict) -> tuple[bool, dict]:
    """t516：盘中触线做空路径也要过上升五浪 + 高周期支持门。倒头肩（long）不改判定。

    返回 (blocked, audit_summary)。缺高周期数据 → 阻断（缺失不当成支持）。
    """
    if (entry.get("side") or "short") != "short":
        # T-66: 补齐倒头肩做多侧结构门校验（严格镜像做空侧）
        try:
            import ihs_notify_gate as _IHG
            if "atr" not in df.columns and len(df) >= 2:
                import pandas as _pd
                df = df.copy()
                _pc = df["close"].astype(float).shift(1)
                _tr = _pd.concat([
                    (df["high"].astype(float) - df["low"].astype(float)).abs(),
                    (df["high"].astype(float) - _pc).abs(),
                    (df["low"].astype(float) - _pc).abs(),
                ], axis=1).max(axis=1)
                df["atr"] = _tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
            _p0_idx = index_of_open_ms(df, entry.get("p0_ms")) if entry.get("p0_ms") is not None else None
            row = dict(
                side="long", pattern=entry.get("pattern") or "ihs",
                exchange=entry.get("exchange"), symbol=entry.get("symbol"),
                L=ix.get("L"), H=ix.get("H"), R=ix.get("R"),
                lt=ix.get("lt"), rt=ix.get("rt"),
                y1=entry.get("y1"), y2=entry.get("y2"),
                break_i=len(df) - 1, first_break_t=len(df) - 1,
                head_low=float(df["low"].iloc[int(ix["H"])]),
                neck_standard_angle_deg=entry.get("neck_standard_angle_deg"),
            )
            if _p0_idx is not None:
                row["p0"] = _p0_idx
                row["v6_ls_start"] = _p0_idx
            _tf = _entry_tf(entry)
            row["timeframe"] = _tf
            df_htf = None
            _htf_ts = None
            try:
                import htf_board_fill_candidate as _HBF
                df_htf = _HBF.fetch_up_frame_cached(entry.get("exchange"), entry.get("symbol"), _tf)
                if "dt" in df.columns and len(df):
                    _htf_ts = pd.Timestamp(df["dt"].iloc[-1]) + pd.Timedelta(milliseconds=TF_BAR_MS[_tf])
            except Exception:
                df_htf = None
            _IHG.attach_ihs_structure_gate(
                row, df, df_htf=df_htf, htf_ts=_htf_ts,
                htf_bar_delta=TF_UP_DELTA.get(_tf, pd.Timedelta(hours=1)),
                require_htf=(df_htf is not None),
            )
            g = row.get("notify_structure_gate") or {}
            if g.get("evaluated") and not g.get("passes"):
                return True, dict(
                    skipped=False, side="long", blocks=list(g.get("blocks") or []),
                    wave_case=g.get("wave_case"),
                )
            return False, dict(skipped=False, side="long", passes=True, wave_case=g.get("wave_case"))
        except Exception as _exc:
            return False, dict(skipped=True, side="long", reason=f"ihs_gate_err:{type(_exc).__name__}")
    try:
        import five_wave_notify_gate as FWG
        import htf_short_support as HSS
        row = dict(
            side="short", pattern=entry.get("pattern") or "hs",
            L=ix.get("L"), H=ix.get("H"), R=ix.get("R"),
            lt=ix.get("lt"), rt=ix.get("rt"),
            y1=entry.get("y1"), y2=entry.get("y2"),
            status="可入场",
            timeframe="15m",
            exchange=entry.get("exchange"),
            symbol=entry.get("symbol"),
            v6_ls_start=(index_of_open_ms(df, entry.get("p0_ms")) if entry.get("p0_ms") is not None else None),
            neck_standard_angle_deg=entry.get("neck_standard_angle_deg"),
        )
        # 五浪窗口：优先结构破位棒；否则用触线当时已收盘末棒（破位后 K 不得改判）
        if entry.get("break_i") is not None:
            row["break_i"] = int(entry["break_i"])
        elif ix.get("break_i") is not None:
            row["break_i"] = int(ix["break_i"])
        elif len(df):
            row["break_i"] = int(len(df) - 1)
        # 尝试取 1H 高周期（公共 K 线）；失败则缺失阻断
        df_htf = None
        htf_ts = None
        bar_delta = pd.Timedelta(hours=1)
        try:
            import scan_15m as SC
            exch = entry.get("exchange") or "binance"
            sym = entry.get("symbol")
            # prefer already-closed as-of = last 15m bar open + 15m
            if "dt" in df.columns and len(df):
                htf_ts = pd.Timestamp(df["dt"].iloc[-1]) + pd.Timedelta(minutes=15)
            fetch = getattr(SC, "fetch_klines", None) or getattr(SC, "fetch_1h", None)
            # T-65: 修正真实函数名（binance_data.fetch / okx_market.fetch_okx_klines）并加 60s 缓存
            _ck = (str(exch), str(sym))
            _hit = _HTF_1H_CACHE.get(_ck)
            if _hit is not None and (time.time() - _hit[0]) < _HTF_1H_CACHE_TTL_S:
                df_htf = _hit[1]
            if df_htf is None and exch == "binance":
                try:
                    import binance_data as BD
                    fn = getattr(BD, "fetch", None) or getattr(BD, "fetch_klines", None)
                    if fn is not None:
                        df_htf = fn(sym, "1h", 200)
                except Exception:
                    df_htf = None
            if df_htf is None and exch == "okx":
                try:
                    import okx_market as OM
                    fn = getattr(OM, "fetch_okx_klines", None) or getattr(OM, "fetch_klines", None)
                    if fn is not None:
                        df_htf = fn(sym, "1H", 200)
                except Exception:
                    df_htf = None
            if df_htf is not None:
                _HTF_1H_CACHE[_ck] = (time.time(), df_htf)
        except Exception:
            df_htf = None
        FWG.attach(row, df, df_htf=df_htf, htf_ts=htf_ts, htf_bar_delta=bar_delta, require_htf=True)
        audit = row.get(FWG.AUDIT_KEY) or {}
        # t516 复核：审计缺失/未评估/异常/passes=False 一律阻断
        blocked = (not isinstance(audit, dict)) or (not audit.get("evaluated")) or bool(audit.get("error")) or (not bool(audit.get("passes", False)))
        return blocked, dict(
            blocked=blocked,
            wave_case=audit.get("wave_case"),
            blocks=list(audit.get("blocks") or []),
            htf=row.get("htf_support_reason") or (row.get("htf_short_support") or {}).get("reason"),
            rising_start=(audit.get("rising_start") or {}),
        )
    except Exception as exc:  # noqa: BLE001
        # 门计算失败：按缺失处理，阻断做空触线
        return True, dict(blocked=True, error=f"{type(exc).__name__}: {exc}", reason="结构门计算失败视为不放行")




def record_intrabar_watch_ticket(
    entry: dict, df: pd.DataFrame, ix: dict, *,
    touch_i: int, touch_neck: float, ev: dict | None = None,
    tickets_path: Path | None = None,
) -> dict:
    """T-66 Item 3: 首次盘中触颈自动写入内部观察/跟踪池，供 stage_tracking_followup 无缝跟踪。"""
    path = Path(tickets_path) if tickets_path is not None else WATCH_TICKETS
    side = (entry.get("side") or "short").lower()
    lt, rt, H, R, L = int(ix["lt"]), int(ix["rt"]), int(ix["H"]), int(ix["R"]), int(ix["L"])
    y1, y2 = float(entry["y1"]), float(entry["y2"])
    t1 = int(df["open_time"].iloc[lt])
    t2 = int(df["open_time"].iloc[rt])
    tb = int(df["open_time"].iloc[int(touch_i)])
    rs_t = int(df["open_time"].iloc[R])
    L_ms = int(df["open_time"].iloc[L])
    H_ms = int(df["open_time"].iloc[H])
    nk_h = _neck_at(y1, y2, lt, rt, H)
    if side == "long":
        hgt = max(0.0, float(nk_h - float(df["low"].iloc[H])))
        rs_px = float(df["low"].iloc[R])
        tp1 = float(touch_neck + hgt) if hgt > 0 else None
        sgn = 1.0
    else:
        hgt = max(0.0, float(float(df["high"].iloc[H]) - nk_h))
        rs_px = float(df["high"].iloc[R])
        tp1 = float(touch_neck - hgt) if hgt > 0 else None
        sgn = -1.0
    stop = official_stop_from_entry(dict(entry, **ix), df)
    if stop is None:
        stop = rs_px
    fib_ext = None
    if hgt > 0:
        fib_ext = {
            "1.0": float(touch_neck + sgn * 1.0 * hgt),
            "1.272": float(touch_neck + sgn * 1.272 * hgt),
            "1.618": float(touch_neck + sgn * 1.618 * hgt),
        }
    tf = _entry_tf(entry)
    eid = f"intrabar|{entry['exchange']}|{entry['symbol']}|{tf}|{side}|{H_ms}"
    ticket = {
        "event_id": eid,
        "signal_id": f"intrabar-watch|{entry['exchange']}|{entry['symbol']}|{tf}|{side}|{_sh_ms(H_ms)}",
        "exchange": entry["exchange"],
        "symbol": entry["symbol"],
        "tf": tf,
        "timeframe": tf,
        "side": side,
        "pattern": entry.get("pattern") or ("ihs" if side == "long" else "hs"),
        "t1": t1, "y1": y1, "t2": t2, "y2": y2,
        "tb": tb, "rs_t": rs_t, "L_ms": L_ms, "H_ms": H_ms,
        "stop": float(stop), "entry": float(touch_neck), "tp1": tp1,
        "rs": float(rs_px),
        "fib_ext": fib_ext,
        "delivered_ms": int(time.time() * 1000),
        "source": "intrabar_touch",
        "structure_key": entry.get("structure_key"),
    }
    data = _read_json(path, {"tickets": {}})
    if not isinstance(data, dict) or not isinstance(data.get("tickets"), dict):
        data = {"tickets": {}}
    # Keep first delivered_ms if already recorded
    if eid in data["tickets"]:
        ticket["delivered_ms"] = data["tickets"][eid].get("delivered_ms", ticket["delivered_ms"])
    data["tickets"][eid] = ticket
    # Prune tickets older than 7 days
    cutoff = int(time.time() * 1000) - 7 * 86400 * 1000
    data["tickets"] = {
        k: v for k, v in data["tickets"].items()
        if int(v.get("delivered_ms") or 0) >= cutoff
    }
    _write_json(path, data)
    return ticket

def rs_structure_invalid_reason(
    entry: dict, df: pd.DataFrame, ix: dict, *, touch_i: int | None = None
) -> str | None:
    """Re-validate shoulder/head geometry on live bars up to touch_i (HS short & IHS long mirror).

    Blocks stale watchlist snapshots whose RS has since been superseded by a newer extreme
    between rt and touch_i, or whose head has been breached/equaled after H.
    """
    import numpy as np
    try:
        L, H, R, lt, rt = int(ix["L"]), int(ix["H"]), int(ix["R"]), int(ix["lt"]), int(ix["rt"])
    except (KeyError, TypeError, ValueError):
        return "结构锚点缺失"
    n = len(df)
    if not (0 <= L < H < R < n) or not (L <= lt <= H <= rt <= R):
        return "结构锚点顺序异常"
    end_i = min(int(touch_i) if touch_i is not None else n - 1, n - 1)
    if end_i < R:
        end_i = R
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    side = str(entry.get("side") or "short").lower()
    seg_start = rt + 1 if R > rt else R
    if side == "long":
        if low[L] <= low[H] + 1e-15:
            return "左肩低点未严格高于头部"
        if low[R] <= low[H] + 1e-15:
            return "右肩低点未严格高于头部"
        if float(np.min(low[H + 1:end_i + 1])) <= low[H] + 1e-15:
            return "右颈至破颈之间出现低于或等于头部的K线，倒头肩结构已失效"
        if seg_start <= end_i and float(np.min(low[seg_start:end_i + 1])) < low[R] - 1e-15:
            return "右颈后至破颈之间出现低于标注右肩的新低，原右肩快照已过期"
        return None
    if high[L] >= high[H] - 1e-15:
        return "左肩高点未严格低于头部"
    if high[R] >= high[H] - 1e-15:
        return "右肩高点未严格低于头部"
    if float(np.max(high[H + 1:end_i + 1])) >= high[H] - 1e-15:
        return "右颈至破颈之间出现高于或等于头部的K线，头肩顶结构已失效"
    if seg_start <= end_i and float(np.max(high[seg_start:end_i + 1])) > high[R] + 1e-15:
        return "右颈后至破颈之间出现高于标注右肩的新高，原右肩快照已过期"
    return None


def check_structure(entry: dict, df: pd.DataFrame, ledger: dict) -> list[dict]:
    """Return events for one structure (touch / reclaimed / close-confirmed). Updates ledger in place."""
    events = []
    key = entry["structure_key"]
    if entry.get("close_break_delivered"):
        return events  # 已因收盘破颈送达：不再发触线
    ix = {k: index_of_open_ms(df, entry.get(f"{k}_ms")) for k in ("L", "H", "R", "lt", "rt")}
    if any(v is None for v in ix.values()):
        return [dict(kind="skip", structure_key=key, reason="结构锚点不在本次 K 线窗口内")]
    row = dict(side=entry["side"], pattern=entry.get("pattern"), **ix,
               y1=float(entry["y1"]), y2=float(entry["y2"]))
    bars = df_to_bars(df)
    rec = ledger.setdefault(key, {})

    # --- first touch at/after RS+1, including forming last bar
    # 盘中触线通知只发：检查时该根 K 线还没收盘、且这是该结构第一次触线。
    # 触线棒在检查时已收盘：不发盘中触线；只内部记账，随后 settle。
    touch = FT.first_forming_touch(row, bars, start_i=ix["R"] + 1)
    if touch and not rec.get("touch_sent") and not rec.get("touch_recorded"):
        ti = int(touch["touch_i"])
        closed_at_check = bool(bars[ti]["closed"])
        meta = dict(touch_i_open_ms=bars[ti]["open_time"],
                    touch_bar_shanghai=_sh_ms(bars[ti]["open_time"]),
                    touch_neck=touch["neck"])
        if closed_at_check:
            # 历史触线：内部记录，不生成 kind=touch，因此不会 POST
            rec.update(touch_recorded=True, historical_closed_touch=True, **meta)
        elif (rs_invalid := rs_structure_invalid_reason(entry, df, ix, touch_i=ti)) is not None:
            # 右肩快照已过期或头部已被打破：内部记录阻断，不生成 kind=touch，不建观察票
            rec.update(touch_recorded=True, rs_structure_invalid=True,
                       rs_structure_invalid_reason=rs_invalid, **meta)
        else:
            std_angle, angle_blocked = _standard_angle_and_blocked(entry, df, ix)
            if angle_blocked:
                rec.update(touch_recorded=True, std_angle_blocked=True,
                           neck_standard_angle_deg=std_angle, **meta)
            else:
                culled, score_meta = _evaluate_pattern_cull_and_score(
                    entry, df, ix, touch_i=ti, std_angle=std_angle,
                )
                if culled:
                    # 形态淘汰（含 T-63 尖峰弱肩硬门）：形成中触线也不 POST、不通知
                    rec.update(touch_recorded=True, pattern_cull=True,
                               pattern_cull_reasons=score_meta.get("pattern_cull_reasons"), **meta)
                elif official_rr_blocks_touch(dict(entry, **ix), df, touch_i=ti, touch_neck=touch.get("neck")):
                    # t508：官方计划盈亏比 < 1 不发盘中触线（触线当时颈线；兼核右肩后一根）
                    both = official_plan_rr_both(dict(entry, **ix), df, touch_i=ti, touch_neck=touch.get("neck"))
                    rr = both.get("rr_touch")
                    if rr is None:
                        rr = both.get("rr_r1")
                    rec.update(touch_recorded=True, official_rr_blocked=True, official_plan_rr=rr,
                               official_plan_rr_detail=both, **meta)
                elif _block_short_touch_t516(
                    dict(entry, neck_standard_angle_deg=std_angle) if std_angle is not None else entry,
                    df, ix, rec, meta,
                ):
                    pass
                else:
                    both = official_plan_rr_both(dict(entry, **ix), df, touch_i=ti, touch_neck=touch.get("neck"))
                    rr_val = both.get("rr_touch") if both.get("rr_touch") is not None else both.get("rr_r1")
                    _ev_tf = _entry_tf(entry)
                    ev = dict(kind="touch", structure_key=key, status=STATUS_TOUCH,
                              side=entry["side"], pattern=entry.get("pattern"),
                              timeframe=_ev_tf, tf=_ev_tf,
                              exchange=entry["exchange"], symbol=entry["symbol"],
                              touch_bar_shanghai=meta["touch_bar_shanghai"],
                              touch_bar_closed_at_check=False,
                              neck=touch["neck"], high=touch["high"], low=touch["low"],
                              open=touch["open"], close=touch["close"],
                              entry_discipline=ENTRY_DISCIPLINE.get(entry["side"]),
                              official_entry=touch["neck"],
                              # T-57：带上官方止损，供盘中触线通知附三档综合加仓核算（只展示）
                              official_stop=official_stop_from_entry(dict(entry, **ix), df),
                              official_rr=rr_val,
                              neck_standard_angle_deg=std_angle,
                              score100=score_meta.get("score100"),
                              score100_summary_line=score_meta.get("score100_summary_line"),
                              sym_span_label=score_meta.get("sym_span_label"),
                              detected_at_shanghai=_now_sh())
                    try:  # T-84：盘中首破附图坐标（精简 chart_spec）
                        import chart_payload_spec as _CPS
                        _sp = _CPS.spec_from_touch(dict(ev, touch_i_open_ms=meta.get("touch_i_open_ms")), entry)
                        if _sp:
                            ev["chart_spec"] = _sp
                    except Exception:
                        pass
                    # 不写 touch_recorded：POST 失败会清 touch_sent，形成中仍可重试；
                    # 若重试时该根已收盘，走上面 historical 分支，不再 POST。
                    rec.update(touch_sent=True, **meta)
                    try:
                        record_intrabar_watch_ticket(entry, df, ix, touch_i=ti, touch_neck=float(touch["neck"]), ev=ev)
                    except Exception:
                        pass
                    events.append(ev)

    # --- settle the touched bar once it has closed (internal; reclaimed/close_confirmed 不另发盘中触线)
    if (rec.get("touch_sent") or rec.get("touch_recorded")) and not rec.get("settled"):
        ti = index_of_open_ms(df, rec.get("touch_i_open_ms"))
        if ti is not None and bars[ti]["closed"]:
            b = bars[ti]
            if FT.bar_close_reclaims_neck(row, b, ti):
                ev = dict(kind="reclaimed", structure_key=key, status=STATUS_RECLAIMED,
                          side=entry["side"], exchange=entry["exchange"], symbol=entry["symbol"],
                          touch_bar_shanghai=_sh_ms(b["open_time"]), neck=FT.extended_neck(row, ti),
                          close=b["close"], note="原「盘中触线·未收盘」通知不改成可入场；不构成入场",
                          detected_at_shanghai=_now_sh())
                rec["settled"] = "reclaimed"
                events.append(ev)
            elif FT.bar_close_breaks_neck(row, b, ti):
                rec["settled"] = "close_confirmed"
                events.append(dict(kind="close_confirmed", structure_key=key,
                                   status=STATUS_CLOSE_CONFIRMED, touch_bar_shanghai=_sh_ms(b["open_time"]),
                                   note="交现有收盘破颈通知路径去重", detected_at_shanghai=_now_sh()))
            else:
                rec["settled"] = "close_other"  # 例如开盘已在颈外，收盘仍在颈外
    return events


def run_intrabar_check(*, watchlist: list[dict] | None = None, fetch_fn=None,
                       ledger_path: Path = LEDGER, out_path: Path = DRY_PAYLOAD) -> dict:
    """档间一次检查（支持 15m/1h/4h）。只写候选目录 dry-run 文件，不 POST。"""
    watchlist = load_watchlist() if watchlist is None else watchlist
    use_default_fetch = fetch_fn is None
    ledger = _read_json(ledger_path, {})
    all_events, errors = [], []
    from concurrent.futures import ThreadPoolExecutor
    import inspect as _inspect
    import os as _os

    def _call_fetch(exch: str, sym: str, tf: str):
        if use_default_fetch:
            return fetch_tf_with_forming(exch, sym, tf)
        try:
            sig = _inspect.signature(fetch_fn)
            n_pos = sum(
                1 for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            )
            has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or n_pos >= 3:
                return fetch_fn(exch, sym, tf)
        except (TypeError, ValueError):
            pass
        return fetch_fn(exch, sym)

    unique_keys: list[tuple[str, str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for entry in watchlist:
        k = (entry["exchange"], entry["symbol"], _entry_tf(entry))
        if k not in seen_keys:
            seen_keys.add(k)
            unique_keys.append(k)

    cache: dict = {}
    fetch_errs: dict = {}
    workers = max(1, min(8, int(_os.environ.get("HS_INTRABAR_WORKERS", "8"))))
    if workers > 1 and len(unique_keys) > 1 and use_default_fetch:
        def _grab(key3):
            try:
                return key3, _call_fetch(*key3), None
            except Exception as exc:  # noqa: BLE001
                return key3, None, exc
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for key3, df_res, err in ex.map(_grab, unique_keys):
                if err is not None:
                    fetch_errs[key3] = err
                else:
                    cache[key3] = df_res
    else:
        for key3 in unique_keys:
            try:
                cache[key3] = _call_fetch(*key3)
            except Exception as exc:  # noqa: BLE001
                fetch_errs[key3] = exc

    for entry in watchlist:
        k = (entry["exchange"], entry["symbol"], _entry_tf(entry))
        try:
            if k in fetch_errs:
                raise fetch_errs[k]
            df = cache.get(k)
            if df is None or not len(df):
                errors.append(f"empty klines {k}")
                continue
            all_events.extend(check_structure(entry, df, ledger))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{k}: {type(e).__name__}: {e}")
    _write_json(ledger_path, ledger)
    payload = dict(dry_run=True, posted=False, checked_at_shanghai=_now_sh(),
                   n_structures=len(watchlist), events=all_events, errors=errors,
                   note="隔离候选：盘中触线检查 dry-run；未接 webhook；不下单")
    _write_json(out_path, payload)
    return payload


def loop(interval_sec: int = 60, stop_after_sec: int | None = None) -> None:
    """候选档间循环（独立进程用；本任务不启动）。"""
    t0 = time.time()
    while True:
        run_intrabar_check()
        if stop_after_sec is not None and time.time() - t0 >= stop_after_sec:
            return
        time.sleep(interval_sec)


if __name__ == "__main__":
    print(json.dumps(run_intrabar_check(), ensure_ascii=False, indent=2))
