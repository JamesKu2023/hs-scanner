"""IHS long causal detector (candidate dry-run). Mirror of short scan_v6 / scan_htf.

Break (T-33): open <= extended neck AND close > neck AND first such bar.
ENTRY_FRESH mirrors short (24 bars on 15m scale; callers pass max_age).
Status after a qualifying break:
  - RR>=RR_MIN → 可入场 (still: 未回踩不追多 is entry discipline annotation, not a veto)
  - else if RR at break >= RR_MIN would be N/A; we use watch_rr_ok on packed structure
Far-from-neck after break (age=(n-1)-t > max_age_bars, 15m=24): marked
  已破位·远离·不追多 (kind=far) and must NOT enter notify review — mirrors short
  scan_15m freshness (age_bars > ENTRY_FRESH_BARS → skip). T-33 顾问复验 2026-12-08 R3.
Structure gate (five-wave 情形) written by detect is judged as of the break bar t
  (inclusive); later bars never re-judge it.

First-break lock (T-33 顾问复验阻断项, 2026-12-08), amended 2026-12-23:
  Same (H, RS) still recognizes only the first neck break of that RS — a later
  re-cross of the same RS is never a new 可入场. If price later reclaims inside
  the neckline and a new valid independent RS forms, that new (LS, H, new_RS)
  suite may emit its own first break.

Does NOT connect to scan_runner daemon. Does NOT send webhooks. Notify-only stub.
Default: returns structures; caller decides review. 观望 is never pushed.
"""
from __future__ import annotations

IHS_WATCH_BUF: list[dict] = []

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_RS = _HERE.parent / "research"
_PROD_BT = Path("/workspace/trading/backtest")
_PROD_RS = Path("/workspace/trading/research")
for _p in reversed((_HERE, _RS, _PROD_BT, _PROD_RS)):
    s = str(_p)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)

import hs_shoulder_v3_core as V  # noqa: E402
import ihs_v6_core as I6  # noqa: E402
import ihs_same_hr_ls as IHLS  # noqa: E402
import ihs_notify_gate as IG  # noqa: E402
import ihs_pattern_quality as IPQ  # noqa: E402

K = I6.K
ENTRY_FRESH_BARS = 24  # mirror scan_15m.ENTRY_FRESH_BARS
V6_RISK_PCT = 0.5
SHOULDER_HEIGHT_BAL_MAX = IHLS.SHOULDER_HEIGHT_BAL_MAX


def is_ihs_break(open_t, close_t, brk) -> bool:
    """开盘 ≤ 外延颈 且 收盘 > 颈."""
    return bool(open_t <= brk and close_t > brk)


def detect(df: pd.DataFrame, *, max_age_bars: int | None = ENTRY_FRESH_BARS) -> list[dict]:
    """Causal IHS long scan on a single timeframe frame.

    Requires columns: high, low, open, close, atr (ATR14). Optional: dt.
    Returns list of event dicts with kind in {entry, lowrr, far} and status.
    Does not filter by RSI/MACD/volume (those must not veto a passed neck break).

    First-break discipline: for each (H, RS), only the first is_ihs_break bar
    produces an event. After a reclaim inside the neckline, a new independent
    RS on the same head may produce a later event.
    """
    n = len(df)
    if n < 100:
        return []
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    opn = df["open"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    atrv = df["atr"].to_numpy(dtype=float)
    sw = I6.swing_lows(low)
    uu = V.unit_series(atrv)
    nle = I6.next_lower(low)
    out: list[dict] = []
    IHS_WATCH_BUF.clear()

    for H in np.nonzero(sw)[0]:
        H = int(H)
        u = uu[H]
        if H < 20 or not (np.isfinite(u) and u > 0 and np.isfinite(atrv[H]) and atrv[H] > 0):
            continue
        if H + 4 > n - 1:
            continue
        P = I6.pick_ls(high, low, sw, nle, H, u, K)
        if P is None:
            continue
        L = int(P["L"])
        W = I6.RightWalker(high, low, H, u, K)
        broke_once = False
        first_break_t = None
        head_invalidated = False
        broken_R = None
        broken_neck = None
        broken_geom = None
        awaiting_reclaim = False
        for t in range(H + 1, n):
            if low[t] <= low[H] + 1e-15:
                head_invalidated = True
                break
            if awaiting_reclaim:
                # Same RS stays locked. Reclaim = close back inside (below) the neck.
                reclaim_nk = broken_neck
                if broken_geom is not None:
                    reclaim_nk = float(IHLS.ihs_break_level(
                        broken_geom[0], broken_geom[1], broken_geom[2], broken_geom[3], t
                    )[1])
                # Sloped neck at t, plus the break-bar neck: a steep IHS neck can
                # project below a genuine pullback that has already reclaimed the
                # level that was actually broken.
                inside = False
                if reclaim_nk is not None and float(close[t]) <= float(reclaim_nk) + 1e-15:
                    inside = True
                if broken_neck is not None and float(close[t]) <= float(broken_neck) + 1e-15:
                    inside = True
                if inside:
                    W.release_locked_rs(t)
                    awaiting_reclaim = False
                    broke_once = False
                else:
                    W.update(t)
                continue
            R = W.rs()
            W.update(t)
            if R is None or R >= t:
                continue
            if (R - H) > V.MAX_SIDE or (t - R) > I6.MAX_RS_TO_BREAK:
                continue
            if float(np.min(low[R:t + 1])) < low[R] - 1e-15:
                continue
            if not IHLS.time_symmetry_ok(L, H, R):
                # try local-leg alternate LS
                promoted = None
                for cand in IHLS.iter_qualified_ls(
                    high, low, sw, nle, H, u, K, include_local_leg=True
                ):
                    Lc = int(cand["L"])
                    if IHLS.time_symmetry_ok(Lc, H, R) and IHLS.geo_ihs(high, low, Lc, H, R):
                        promoted = Lc
                        break
                if promoted is None:
                    continue
                work_L = promoted
            else:
                work_L = L
            g = IHLS.geo_ihs(high, low, work_L, H, R)
            if g is None:
                continue
            lt, y1, rt, y2, hgt = g
            if R > rt and float(np.min(low[rt + 1:t + 1])) < low[R] - 1e-15:
                continue
            nk, brk = IHLS.ihs_break_level(lt, y1, rt, y2, t)
            if not is_ihs_break(float(opn[t]), float(close[t]), brk):
                continue

            # --- same-(H, RS) first-break lock ---
            if broken_R is not None and int(R) == int(broken_R):
                # Same RS re-cross after its first break is never a new opportunity.
                continue
            broke_once = True
            first_break_t = int(t)
            broken_R = int(R)
            broken_neck = float(brk)
            broken_geom = (int(lt), float(y1), int(rt), float(y2))
            awaiting_reclaim = True

            packed = IHLS.pack_structure(
                high, low, work_L, H, R, t, g, atrv=atrv,
                stop_atr=IHLS.STOP_ATR, rr_min=IHLS.RR_MIN, role="primary",
            )
            theta = IG.rounded_standard_neck_angle_deg_ihs(
                lt, y1, rt, y2, float(low[H])
            )
            spans = None
            try:
                props = I6.props(high, low, dict(L=work_L, p0=P.get("p0", work_L), lt=P.get("lt", lt)), H, R, t)
                spans = {"ls": int(props["span_L"]), "head": int(props["span_H"]), "rs": int(props["span_R"])}
            except Exception:
                spans = packed.get("v6_spans")

            age = (n - 1) - t
            frame_len = n
            far = bool(max_age_bars is not None and age > max_age_bars)
            # Entry discipline annotation — never a notify veto.
            discipline = "未回踩不追多（入场纪律标注，不是扣发/否决通知的理由）"
            if far:
                status = "已破位·远离·不追多"
                kind = "far"
            elif packed["watch_rr_ok"]:
                status = "可入场"
                kind = "entry"
            else:
                status = "已破位·等回踩"
                kind = "lowrr"

            row = dict(
                packed,
                kind=kind,
                status=status,
                t=int(t),
                break_i=int(t),
                first_break_t=first_break_t,
                neck_standard_angle_deg=theta,
                v6_spans=spans,
                p0=P.get("p0"),
                v6_ls_start=P.get("p0"),
                entry_discipline=discipline,
                age=int(age),
                frame_len=int(frame_len),
                max_age_bars=max_age_bars,
                side="long",
                pattern="ihs",
                validated=False,
                suggested_risk_pct=V6_RISK_PCT,
                note="候选干跑：过门才可进入通知审核；默认不接 webhook；测试通过不是盈利验证",
            )
            hard = IPQ.hard_structure_errors_ihs(row, high=high, low=low)
            row["hard_structure_errors"] = hard
            if hard:
                # Hard left-side errors block notify eligibility (mirror short).
                row["status"] = "不合格"
                row["kind"] = "hard_fail"
                IG.attach_ihs_structure_gate(row, df)
                row["may_enter_notify_review"] = False
                # PR-3: M1-M4a/b + N1 pure shadow labels (record only; HS_HARD_M_GATES default 0).
                try:
                    import shadow_m_gates as SMG
                    SMG.attach(row, df, side="long")
                    if SMG.hard_blocked(row):
                        row["may_enter_notify_review"] = False
                except Exception as e:  # noqa: BLE001
                    print(f"  shadow m-gates skipped: {type(e).__name__} {e}", flush=True)
                out.append(row)
                continue

            # Five-wave / 情形甲乙 structure audit (writes notify_structure_gate).
            IG.attach_ihs_structure_gate(row, df)
            row["row_ls_wave"] = (row.get("notify_structure_gate") or {}).get("row_ls_wave")
            row["may_enter_notify_review"] = IG.may_enter_ihs_neck_break_notify_review(row)
            _pr2_apply_long_gates(row)
            # PR-3: M1-M4a/b + N1 pure shadow labels (record only; HS_HARD_M_GATES default 0).
            try:
                import shadow_m_gates as SMG
                SMG.attach(row, df, side="long")
                if SMG.hard_blocked(row):
                    row["may_enter_notify_review"] = False
            except Exception as e:  # noqa: BLE001
                print(f"  shadow m-gates skipped: {type(e).__name__} {e}", flush=True)
            out.append(row)
            # Keep walking this H: a later reclaim + new independent RS may emit again.
            # Same RS re-cross stays locked via broken_R / awaiting_reclaim.
            continue
        # Intrabar watch snap: export the CURRENT as-of-(n-1) RS when H is neither
        # invalidated nor waiting on an unbroken same-RS lock after a live break.
        if (not head_invalidated) and (not awaiting_reclaim) and "open_time" in df.columns:
            try:
                R_cur = W.rs()
                if (
                    R_cur is not None
                    and R_cur < n
                    and (n - 1 - int(R_cur)) <= 24
                    and (int(R_cur) - H) <= V.MAX_SIDE
                    and float(np.min(low[H + 1:n])) > low[H] + 1e-15
                ):
                    work_L = L
                    if not IHLS.time_symmetry_ok(L, H, R_cur):
                        promoted = None
                        for cand in IHLS.iter_qualified_ls(
                            high, low, sw, nle, H, u, K, include_local_leg=True
                        ):
                            Lc = int(cand["L"])
                            if IHLS.time_symmetry_ok(Lc, H, R_cur) and IHLS.geo_ihs(high, low, Lc, H, R_cur):
                                promoted = Lc
                                break
                        work_L = promoted if promoted is not None else None
                    g_cur = IHLS.geo_ihs(high, low, work_L, H, R_cur) if work_L is not None else None
                    if g_cur is not None:
                        lt, y1, rt, y2, _hgt = g_cur
                        seg_start = rt + 1 if R_cur > rt else R_cur
                        if float(np.min(low[seg_start:n])) >= low[R_cur] - 1e-15:
                            IHS_WATCH_BUF.append(dict(
                                L=int(work_L), H=int(H), R=int(R_cur), lt=int(lt), rt=int(rt),
                                y1=float(y1), y2=float(y2),
                                L_ms=int(df["open_time"].iloc[int(work_L)]),
                                H_ms=int(df["open_time"].iloc[int(H)]),
                                R_ms=int(df["open_time"].iloc[int(R_cur)]),
                                lt_ms=int(df["open_time"].iloc[int(lt)]),
                                rt_ms=int(df["open_time"].iloc[int(rt)]),
                                p0_ms=(int(df["open_time"].iloc[int(P["p0"])]) if P.get("p0") is not None else None),
                                side="long", pattern="ihs",
                            ))
            except Exception:
                pass
    return out


def _pr2_apply_long_gates(row: dict) -> None:
    """PR-2 P0 for IHS long rows (mirror of short).

    F1: RR_tp1 (rr_est at the break level) >= 3.0 blocked; F2: angle outside [-9.0, +6.0]
    inclusive or uncomputable blocked (Fail-Closed). The downstream notify path recomputes
    may_enter_notify_review, so a blocked row is also moved off the notify statuses
    (original kept in status_before_pr2). kind is left unchanged.
    """
    reasons = []
    rr = row.get("rr_est")
    if not IHLS.SHLS.rr_tp1_within_max(rr):
        reasons.append(f"rr_tp1_ge_max rr={float(rr):.3f}")
    why = IHLS.SHLS.angle_hard_gate_reason(row, side="long")
    if why:
        reasons.append(f"angle_gate {why}")
    if not reasons:
        return
    row["pr2_blocked"] = True
    row["pr2_block_reason"] = "; ".join(reasons)
    row["may_enter_notify_review"] = False
    if row.get("status") in ("可入场", "已破位·等回踩"):
        before = row.get("status")
        # F1 上限同时令 watch_rr_ok=False，使原「可入场」先被改写成「已破位·等回踩」；
        # rr_est >= RR_MIN 且超上限时，拦截前状态实为「可入场」。仅审计字段，不参与判定。
        try:
            if (before == "已破位·等回踩" and row.get("kind") == "lowrr"
                    and float(row.get("rr_est")) >= float(IHLS.RR_MIN)
                    and not IHLS.SHLS.rr_tp1_within_max(row.get("rr_est"))):
                before = "可入场"
        except (TypeError, ValueError):
            pass
        row["status_before_pr2"] = before
        row["status"] = "不合格"


def dry_run_notify_eligible(df: pd.DataFrame) -> list[dict]:
    """Return only rows that may enter notify review. Never pushes. 观望 excluded."""
    rows = detect(df)
    return [r for r in rows if r.get("may_enter_notify_review")]
