"""Export recognized-but-not-yet-close-broken structures for档间盘中触线.

Writes scan_out/intrabar_watchlist.json. Does not POST. Does not change SLOT_MINUTES.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROD = Path("/workspace/trading/backtest")
for _p in (HERE, PROD, Path("/workspace/trading/research")):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import forming_bar_neck_touch as FT  # noqa: E402
import intrabar_touch_runner as ITR  # noqa: E402

OUT_DIR = HERE / "scan_out"
WATCHLIST_PATH = OUT_DIR / "intrabar_watchlist.json"
KILL_FLAG = HERE / "intrabar_touch_disabled"


def enabled() -> bool:
    import os
    if os.environ.get("INTRABAR_TOUCH", "1") in ("0", "false", "False"):
        return False
    return not KILL_FLAG.exists()


def _sh_series(df: pd.DataFrame):
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Shanghai")
    return [pd.Timestamp(df["dt"].iloc[i]).tz_convert(tz).strftime("%Y-%m-%d %H:%M") for i in range(len(df))]


def structures_from_short_df(df: pd.DataFrame, *, exchange: str, symbol: str, max_age_bars: int = 24) -> list[dict]:
    """Formed H&S with RS locked, not yet close-broken on last closed bar."""
    import hs_shoulder_v3_core as V
    import hs_v6_core as C6
    import same_hr_ls as SHLS
    from scan_v6 import next_greater, geo_head, v6_break_level

    n = len(df)
    if n < 100:
        return []
    high, low, opn, close = (df[c].to_numpy(float) for c in ("high", "low", "open", "close"))
    atrv = df["atr"].to_numpy(float)
    sw = V.swing_highs(high); uu = V.unit_series(atrv); nge = next_greater(high)
    times = _sh_series(df) if "dt" in df.columns else [str(i) for i in range(n)]
    # last closed index
    if "closed" in df.columns:
        closed_idx = [i for i in range(n) if bool(df["closed"].iloc[i])]
        last = closed_idx[-1] if closed_idx else n - 2
    else:
        last = n - 1
    out = []
    for H in np.nonzero(sw)[0]:
        H = int(H); u = uu[H]
        if H < 20 or not (np.isfinite(u) and u > 0):
            continue
        if last - H > 80:
            continue
        P = C6.pick_ls(high, low, sw, nge, H, u, C6.K)
        if P is None:
            continue
        L0 = int(P["L"])
        W = C6.RightWalker(high, low, H, u, C6.K)
        best = None
        head_invalidated = False
        for t in range(H + 1, last + 1):
            if high[t] >= high[H] - 1e-15:
                head_invalidated = True
                break
            W.update(t)
        R = W.rs()
        if (
            (not head_invalidated)
            and R is not None
            and (int(R) - H) <= V.MAX_SIDE
            and (last - int(R)) <= max_age_bars
            and float(np.max(high[H + 1:last + 1])) < high[H] - 1e-15
        ):
            work_L, g = L0, None
            if V.SYM_LO <= (R - H) / (H - L0) <= V.SYM_HI:
                g = geo_head(high, low, L0, H, R)
            if g is None:
                for cand in SHLS.iter_qualified_ls(high, low, sw, nge, H, u, C6.K, include_local_leg=True):
                    Lc = int(cand["L"])
                    if not (V.SYM_LO <= (R - H) / (H - Lc) <= V.SYM_HI):
                        continue
                    gc = geo_head(high, low, Lc, H, R)
                    if gc is not None:
                        work_L, g = Lc, gc
                        break
            if g is not None:
                lt, y1, rt, y2, hgt = g
                seg_start = rt + 1 if int(R) > rt else int(R)
                if float(np.max(high[seg_start:last + 1])) <= high[int(R)] + 1e-15:
                    already = False
                    for bi in range(int(R) + 1, last + 1):
                        _, brk_bi = v6_break_level(lt, y1, rt, y2, bi, atrv[bi] if bi < len(atrv) else None)
                        if close[bi] < opn[bi] and close[bi] < brk_bi:
                            already = True
                            break
                    if not already:
                        best = dict(L=work_L, H=H, R=int(R), lt=int(lt), rt=int(rt), y1=float(y1), y2=float(y2),
                                    L_ms=int(df["open_time"].iloc[work_L]), H_ms=int(df["open_time"].iloc[H]),
                                    R_ms=int(df["open_time"].iloc[R]), lt_ms=int(df["open_time"].iloc[lt]),
                                    rt_ms=int(df["open_time"].iloc[rt]),
                                    L_time=times[work_L], H_time=times[H], R_time=times[int(R)])
        if best:
            out.append(ITR.build_watchlist_entry(
                exchange=exchange, symbol=symbol, side="short", pattern="hs",
                L_ms=best["L_ms"], H_ms=best["H_ms"], R_ms=best["R_ms"],
                lt_ms=best["lt_ms"], rt_ms=best["rt_ms"], y1=best["y1"], y2=best["y2"],
                L_time=best["L_time"], H_time=best["H_time"], R_time=best["R_time"],
                close_break_delivered=False,
            ))
    return out


def structures_from_ihs_df(df: pd.DataFrame, *, exchange: str, symbol: str, max_age_bars: int = 24) -> list[dict]:
    import hs_shoulder_v3_core as V
    import ihs_v6_core as I6
    import ihs_same_hr_ls as IHLS
    from scan_ihs_long import is_ihs_break

    n = len(df)
    if n < 100:
        return []
    high, low, opn, close = (df[c].to_numpy(float) for c in ("high", "low", "open", "close"))
    atrv = df["atr"].to_numpy(float)
    sw = I6.swing_lows(low); uu = V.unit_series(atrv); nle = I6.next_lower(low)
    times = _sh_series(df) if "dt" in df.columns else [str(i) for i in range(n)]
    last = n - 1
    if "closed" in df.columns:
        closed_idx = [i for i in range(n) if bool(df["closed"].iloc[i])]
        last = closed_idx[-1] if closed_idx else n - 2
    out = []
    for H in np.nonzero(sw)[0]:
        H = int(H); u = uu[H]
        if H < 20 or not (np.isfinite(u) and u > 0):
            continue
        if last - H > 80:
            continue
        P = I6.pick_ls(high, low, sw, nle, H, u, I6.K)
        if P is None:
            continue
        L0 = int(P["L"])
        W = I6.RightWalker(high, low, H, u, I6.K)
        best = None
        head_invalidated = False
        for t in range(H + 1, last + 1):
            if low[t] <= low[H] + 1e-15:
                head_invalidated = True
                break
            W.update(t)
        R = W.rs()
        if (
            (not head_invalidated)
            and R is not None
            and (int(R) - H) <= V.MAX_SIDE
            and (last - int(R)) <= max_age_bars
            and float(np.min(low[H + 1:last + 1])) > low[H] + 1e-15
        ):
            work_L = L0
            if not IHLS.time_symmetry_ok(L0, H, R):
                promoted = None
                for cand in IHLS.iter_qualified_ls(high, low, sw, nle, H, u, I6.K, include_local_leg=True):
                    Lc = int(cand["L"])
                    if IHLS.time_symmetry_ok(Lc, H, R) and IHLS.geo_ihs(high, low, Lc, H, R):
                        promoted = Lc
                        break
                work_L = promoted if promoted is not None else None
            g = IHLS.geo_ihs(high, low, work_L, H, R) if work_L is not None else None
            if g is not None:
                lt, y1, rt, y2, hgt = g
                seg_start = rt + 1 if int(R) > rt else int(R)
                if float(np.min(low[seg_start:last + 1])) >= low[int(R)] - 1e-15:
                    already = False
                    for bi in range(int(R) + 1, last + 1):
                        _, brk_bi = IHLS.ihs_break_level(lt, y1, rt, y2, bi)
                        if is_ihs_break(float(opn[bi]), float(close[bi]), brk_bi):
                            already = True
                            break
                    if not already:
                        best = dict(L=work_L, H=H, R=int(R), lt=int(lt), rt=int(rt), y1=float(y1), y2=float(y2),
                                    L_ms=int(df["open_time"].iloc[work_L]), H_ms=int(df["open_time"].iloc[H]),
                                    R_ms=int(df["open_time"].iloc[R]), lt_ms=int(df["open_time"].iloc[lt]),
                                    rt_ms=int(df["open_time"].iloc[rt]),
                                    L_time=times[work_L], H_time=times[H], R_time=times[int(R)])
        if best:
            out.append(ITR.build_watchlist_entry(
                exchange=exchange, symbol=symbol, side="long", pattern="ihs",
                L_ms=best["L_ms"], H_ms=best["H_ms"], R_ms=best["R_ms"],
                lt_ms=best["lt_ms"], rt_ms=best["rt_ms"], y1=best["y1"], y2=best["y2"],
                L_time=best["L_time"], H_time=best["H_time"], R_time=best["R_time"],
                close_break_delivered=False,
            ))
    return out


def merge_write(entries: list[dict], path: Path = WATCHLIST_PATH) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = {}
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        prev = {"structures": []}
    by_key = {e.get("structure_key"): e for e in (prev.get("structures") or []) if e.get("structure_key")}
    for e in entries:
        k = e.get("structure_key")
        if not k:
            continue
        old = by_key.get(k) or {}
        if old.get("close_break_delivered"):
            e = dict(e)
            e["close_break_delivered"] = True
        by_key[k] = e
    payload = dict(structures=list(by_key.values()), updated=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload


def mark_close_break_delivered(structure_key: str, path: Path = WATCHLIST_PATH) -> None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    changed = False
    for e in d.get("structures") or []:
        if e.get("structure_key") == structure_key:
            e["close_break_delivered"] = True
            changed = True
    if changed:
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
