"""v6 三栋认肩 (2026-11-14) — live detector + display scores. Notify only, never places orders.

Pivots (price only, research/hs_v6_core.py, locked research/hs_v6_meta.json):
  LS = most prominent swing high (deepest independent pullback) on the rising leg into the head;
  RS = highest bar of the post-head rebound segment (from the first post-head pullback low to the
       bar before the break); neckline = the two pullback lows (lt in [LS,H], rt in [H,RS]).
Break: a bearish candle that CLOSES below the sloped v6 neckline (no band).
       Retest limit = the neckline value at the break bar.
15m hard conditions = research V6B: span 12–80, trough gap >= 3, |RS-LS| <= 0.5*hgt,
       head excess >= 0.2*hgt, RSI<50 + MACD break, 1H not clearly bullish,
       R:R >= RR_MIN (else 已破位·等回踩 when R:R at the break level >= RR_MIN).
       Break-bar volume vs 1.5x MA20 (LAM) is recorded and annotated; as of 2026-11-27
       it is not a notify veto (volume shortfall must not silently drop the signal).
Proportion score and confirmation x/3 are display only (never filters).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Candidate snapshot: prefer local copies, then production helpers. Never write production.
_PROD_BT = Path("/workspace/trading/backtest")
_PROD_RS = Path("/workspace/trading/research")
_CAND_RS = HERE.parent / "research"
_path_order = [HERE, _CAND_RS, _PROD_BT, _PROD_RS] if HERE.parent.name != "trading" else [HERE, HERE.parent / "research"]
for _p in reversed(_path_order):
    _s = str(_p)
    if _s in sys.path:
        sys.path.remove(_s)
    sys.path.insert(0, _s)


from hs_backtest import Signal, macd_break_ok, neck_at  # noqa: E402
from hs_backtest_v2_3lines import MAX_SPAN, MIN_SPAN, MIN_TROUGH_GAP, _ts, band_width, htf_bullish_at  # noqa: E402
from hs_opt_strategy import LAM, make_signal  # noqa: E402  # live R:R gate is live_measured_ok / SHLS.RR_MIN
import hs_shoulder_v3_core as V  # noqa: E402
import hs_v6_core as C6  # noqa: E402
import same_hr_ls as SHLS  # noqa: E402

TIER_V6 = "v6"
WATCH_STRUCTURES_BUF: list[dict] = []  # recognized HS not yet close-broken (intrabar)
V6_RISK_PCT = 0.5
V6_TIER_CN = {"15m": "15m·v6 三栋认肩·未验证", "1h": "1H·v6 三栋认肩·未验证", "4h": "4H·v6 三栋认肩·未验证"}
K = C6.K

def break_vol_annotation(vr, lam=LAM) -> dict:
    """Record break-bar volume vs the existing LAM (1.5 × vol_ma20).

    Authorized 2026-11-27 ~20:26 Asia/Shanghai: a volume shortfall may be
    annotated and used as a quality defect (D-VOL-LAM), but must not silently
    drop a notify-qualified break. LAM itself is unchanged. Never a veto.
    """
    try:
        v = float(vr)
        if not np.isfinite(v):
            v = 0.0
    except (TypeError, ValueError):
        v = 0.0
    lam_f = float(lam)
    ok = v > lam_f
    if ok:
        text = f"破位量能：量比 {v:.2f}，已达到 {lam_f:.1f} 倍 20 周期均量。"
    else:
        text = f"破位量能不足：量比 {v:.2f}，未达到 {lam_f:.1f} 倍 20 周期均量。"
    return dict(
        vol_ratio=v,
        vol_ratio_lam=lam_f,
        break_vol_ok=ok,
        break_vol_short=not ok,
        break_vol_text=text,
    )


def volume_vetoes_notify(vr, lam=LAM) -> bool:
    """Always False after the 2026-11-27 authorization. Explicit hook so tests
    can lock the 'record, do not veto' rule. Does not change LAM."""
    return False



def next_greater(high: np.ndarray) -> np.ndarray:
    n = len(high); out = np.full(n, n - 1, dtype=int); st: list[int] = []
    for i in range(n):
        while st and high[i] > high[st[-1]]:
            out[st.pop()] = i
        st.append(i)
    return out


def neck_level_at(lt, y1, rt, y2, t) -> float:
    """Sloped neckline projection at bar t."""
    return float(neck_at(lt, y1, rt, y2, t))


def v6_break_level(lt, y1, rt, y2, t, atr_t) -> tuple[float, float]:
    """(sloped v6 neck at t, break level). 三栋 2026-11-14: a break is a CLOSE below the v6
    neckline itself (the line through the two pullback lows) -> break level = neck, no band;
    the retest limit is the neckline value at the break bar."""
    nk = float(neck_at(lt, y1, rt, y2, t))
    return nk, nk


# Aligned with scan_htf.SHOULDER_HEIGHT_BAL_MAX (2026-12-05 t450u MYX).
SHOULDER_HEIGHT_BAL_MAX = 0.65


def geo_head(high, low, L, H, R):
    """V6B price geometry. Returns (lt, y1, rt, y2, hgt) or None."""
    if not (MIN_SPAN <= R - L <= MAX_SPAN):
        return None
    if float(np.max(high[L:R + 1])) > high[H] + 1e-15:
        return None
    if (H > L and float(np.max(high[L:H])) >= high[H] - 1e-15) or (
        R > H and float(np.max(high[H + 1:R + 1])) >= high[H] - 1e-15
    ):
        return None
    lt = L + int(np.argmin(low[L:H + 1])); rt = H + int(np.argmin(low[H:R + 1]))
    if rt - lt < MIN_TROUGH_GAP:
        return None
    y1, y2 = float(low[lt]), float(low[rt]); hgt = float(high[H] - neck_at(lt, y1, rt, y2, H))
    if hgt <= 0 or abs(high[R] - high[L]) > SHOULDER_HEIGHT_BAL_MAX * hgt or high[H] - max(high[L], high[R]) < 0.2 * hgt:
        return None
    return lt, y1, rt, y2, hgt


def _closeness(a, b) -> float:
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
        return 0.0
    return min(a, b) / max(a, b)


def prop_score(high, low, L, H, R, t, A=None) -> dict:
    """v6 proportion score 0–100 (display only). Spans/amplitudes leg to leg (hs_v6_core.props).
    4 equal parts: LS span vs RS span, mean shoulder span vs head span, LS amp vs RS amp,
    mean shoulder amplitude vs head (1.0 inside 0.5–0.9×head, linear falloff outside)."""
    try:
        if A is None:
            A = V.leg_origin(high, low, H)
        lt = L + int(np.argmin(low[L:H + 1]))
        p0 = C6.ls_start(high, low, L, A, 0.0)
        m = C6.props(high, low, dict(L=L, p0=p0, lt=lt), H, R, t)
        s1 = _closeness(m["span_L"], m["span_R"])
        s2 = _closeness((m["span_L"] + m["span_R"]) / 2, m["span_H"])
        s3 = _closeness(m["aL"], m["aR"])
        a = (m["aL"] + m["aR"]) / 2
        s4 = 1.0 if 0.5 <= a <= 0.9 else max(0.0, 1.0 - (0.5 - a) / 0.5 if a < 0.5 else 1.0 - (a - 0.9) / 0.9)
        score = int(round(100 * (s1 + s2 + s3 + s4) / 4))
        txt = (f"比例分 {score}/100（跨度 左{m['span_L']}·头{m['span_H']}·右{m['span_R']} 根，"
               f"左/头 {m['tL']:.2f}、右/头 {m['tR']:.2f}；幅度 左/头 {m['aL']:.2f}、右/头 {m['aR']:.2f}）")
        return dict(prop_score=score, prop_score_text=txt, v6_ls_start=int(p0),
                    v6_spans={"ls": int(m["span_L"]), "head": int(m["span_H"]), "rs": int(m["span_R"])},
                    v6_ratios={k: round(float(m[k]), 3) for k in ("tL", "tR", "aL", "aR")})
    except Exception:
        return dict(prop_score=None, prop_score_text="比例分 —", v6_spans=None, v6_ratios=None)


def confirm_count(conf: dict) -> dict:
    """确认项 x/3: RSI head divergence, MACD-hist head divergence, volume step-down LS>H>RS."""
    d = (conf or {}).get("div") or {}
    items = [("RSI背离", d.get("rsi")), ("MACD柱背离", d.get("hist")), ("量能递减", (conf or {}).get("vol_stepdown"))]
    n = sum(1 for _, v in items if v)
    txt = f"确认 {n}/3：" + " ".join(f"{k}{'√' if v else ('?' if v is None else '×')}" for k, v in items)
    return dict(confirm_n=n, confirm_total=3, confirm_x3_text=txt)


def decorate(row: dict, df: pd.DataFrame, t: int, tf: str, pivot_confirmation) -> dict:
    """Add v6 tier labels + proportion score + confirmation x/3. Never changes trade fields."""
    high = df["high"].to_numpy(dtype=float); low = df["low"].to_numpy(dtype=float)
    row["v6"] = True
    row["tier_cn"] = V6_TIER_CN.get(tf, f"{tf}·v6 三栋认肩·未验证")
    row["validated"] = False
    row.update(prop_score(high, low, int(row["L"]), int(row["H"]), int(row["R"]), int(t)))
    row.update(confirm_count(pivot_confirmation(df, int(row["L"]), int(row["H"]), int(row["R"]))))
    return row


def live_measured_ok(sig, rr_min=None) -> bool:
    """Live notify / execution R:R gate. Uses SHLS.RR_MIN (1.0 inclusive as of 2026-11-28).

    Historical hs_opt_* / hs_backtest.RR_MIN records stay 1.5 and are not rewritten.
    """
    if rr_min is None:
        rr_min = SHLS.RR_MIN
    if sig is None:
        return False
    if not (sig.stop > sig.entry_px > sig.target):
        return False
    if sig.rr < rr_min:
        return False
    return True





ENTRY_PROJECTED_NOTE = (
    "投影入场：破位下一根尚未开出；官方入场价=破位棒收盘价，"
    "官方入场时间=破位棒时间+15m（可审计；非静默乱取）。"
)


def make_signal_for_break(symbol, df, L, Hh, R, t, lt, y1, rt, y2, vol_ratio):
    """Official entry = next-bar open. If next bar not yet open (entry_i == n),
    use auditable projection: entry_px=close[t], entry_time=dt[t]+15m.

    Returns (sig|None, entry_projected: bool). Does not change make_signal for
    the entry_i < n path (delegates unchanged).
    """
    n = len(df)
    entry_i = int(t) + 1
    if entry_i < n:
        return make_signal(symbol, df, L, Hh, R, t, entry_i, lt, y1, rt, y2, vol_ratio), False
    # Projected path — mirror make_signal stop/target math; no IndexError.
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    atrv = df["atr"].to_numpy()
    times = df["dt"]
    height = float(high[Hh] - neck_at(lt, y1, rt, y2, Hh))
    if height <= 0:
        return None, True
    nk = float(neck_at(lt, y1, rt, y2, t))
    target = float(nk - height)
    target15 = float(nk - 1.5 * height)
    rs_high = float(high[R])
    entry_px = float(close[t])  # projection convention
    # Same slice as make_signal high[R:entry_i] with entry_i == n
    swing_hi = float(np.max(high[R:n])) if R < n else rs_high
    near = min(rs_high, swing_hi)
    stop = min(near + 0.5 * float(atrv[t]), rs_high + 0.5 * float(atrv[t]))
    if not (stop > entry_px):
        return None, True
    rr = (entry_px - target) / (stop - entry_px) if (stop > entry_px) else 0.0
    entry_time = _ts(times.iloc[t]) + pd.Timedelta(minutes=15)
    sig = Signal(
        symbol=symbol, lam=vol_ratio, L=L, H=Hh, R=R, break_i=t,
        entry_time=entry_time, entry_px=entry_px, stop=float(stop),
        target=target, target15=target15, neck=float(nk),
        head_high=float(high[Hh]), rs_high=rs_high, atr_1h=float(atrv[t]),
        height=float(height), left_high=float(high[L]), vol_ratio=vol_ratio, rr=float(rr),
    )
    return sig, True


def detect_15m(symbol: str, df: pd.DataFrame, df_htf: pd.DataFrame | None, bar=pd.Timedelta(minutes=15),
               htf_delta=pd.Timedelta(hours=1)) -> list[dict]:
    """Causal V6B scan. Per head: first qualifying break with R:R>=RR_MIN -> 'entry'; the first
    qualifying low-R:R break before it -> 'lowrr' (retest candidate).

    Break bar may be the last closed bar (t <= n-1). Official entry remains next-bar open;
    if that next bar is not yet open (entry_i == n), use auditable projection
    (entry_px=close[t], entry_time=dt[t]+15m, entry_projected=True). Hard gates unchanged.
    """
    n = len(df)
    if n < 100:
        return []
    high, low, opn, close = (df[c].to_numpy(dtype=float) for c in ("high", "low", "open", "close"))
    vol = df["volume"].to_numpy(dtype=float); atrv = df["atr"].to_numpy(dtype=float)
    rsi_ = df["rsi"].to_numpy(dtype=float); vma = df["vol_ma20"].to_numpy(dtype=float)
    ml, ms, mh = (df[c].to_numpy(dtype=float) for c in ("macd", "macd_sig", "macd_hist"))
    times = df["dt"]
    sw = V.swing_highs(high); uu = V.unit_series(atrv); nge = next_greater(high)
    out: list[dict] = []
    global WATCH_STRUCTURES_BUF
    WATCH_STRUCTURES_BUF.clear()  # per-symbol; scan_15m consumes after detect
    for H in np.nonzero(sw)[0]:
        H = int(H); u = uu[H]
        if H < 20 or not (np.isfinite(u) and u > 0 and np.isfinite(atrv[H]) and atrv[H] > 0):
            continue
        if H + 4 > n - 1:
            continue
        P = C6.pick_ls(high, low, sw, nge, H, u, K)
        if P is None:
            continue
        L = P["L"]; W = C6.RightWalker(high, low, H, u, K); combo: dict = {}; lowrr = None
        head_invalidated = False; head_broken = False
        broken_R = None; broken_neck = None; awaiting_reclaim = False
        broken_geom = None
        t_max = min(n - 1, H + V.MAX_SIDE + C6.MAX_RS_TO_BREAK)
        for t in range(H + 1, t_max + 1):
            if high[t] >= high[H] - 1e-15:
                head_invalidated = True
                break
            if awaiting_reclaim:
                # Same RS stays locked until price reclaims inside the actual broken neck.
                reclaim_nk = broken_neck
                if broken_geom is not None:
                    reclaim_nk = neck_level_at(broken_geom[0], broken_geom[1], broken_geom[2], broken_geom[3], t)
                if reclaim_nk is not None and float(close[t]) >= float(reclaim_nk) - 1e-15:
                    W.release_locked_rs(t)
                    awaiting_reclaim = False
                    head_broken = False
                    lowrr = None
                    combo = {}
                else:
                    W.update(t)
                continue
            R = W.rs(); W.update(t)
            if R is None or R >= t or t - R > C6.MAX_RS_TO_BREAK or R - H > V.MAX_SIDE:
                continue
            if float(np.max(high[R:t + 1])) > high[R] + 1e-15:
                continue
            work_L = L
            g = None
            # HS-P0-1: cache the LS that actually produced the geometry together with it.
            # A promoted local LS (Lc) must not be paired with the failed pick_ls L on the next bar.
            cached = combo.get(R)
            if isinstance(cached, tuple) and cached[1] is not None:
                work_L, g = int(cached[0]), cached[1]
            else:
                if V.SYM_LO <= (R - H) / (H - L) <= V.SYM_HI:
                    if R not in combo:
                        combo[R] = (int(L), geo_head(high, low, L, H, R))
                    work_L, g = combo[R]
                    work_L = int(work_L)
            if g is None:
                for cand in SHLS.iter_qualified_ls(high, low, sw, nge, H, u, K, include_local_leg=True):
                    Lc = int(cand["L"])
                    if Lc == int(L):
                        continue
                    if not (V.SYM_LO <= (R - H) / (H - Lc) <= V.SYM_HI):
                        continue
                    gc = geo_head(high, low, Lc, H, R)
                    if gc is None:
                        continue
                    work_L, g = Lc, gc
                    combo[R] = (int(Lc), gc)
                    break
            if g is None:
                continue
            lt, y1, rt, y2, hgt = g
            if R > rt and float(np.max(high[rt + 1:t + 1])) > high[R] + 1e-15:
                continue
            if not (np.isfinite(vma[t]) and np.isfinite(rsi_[t]) and np.isfinite(atrv[t])):
                continue
            nk, brk = v6_break_level(lt, y1, rt, y2, t, atrv[t])
            same_raw = SHLS.collect_same_hr_ls(
                high, low, sw, nge, H, u, K, work_L, R, t,
                geo_fn=lambda LL, HH, RR, _h=high, _l=low: geo_head(_h, _l, LL, HH, RR),
                atrv=atrv, stop_atr=SHLS.STOP_ATR, rr_min=SHLS.RR_MIN,
            )
            primary_break = close[t] < opn[t] and close[t] < brk
            alt_hit = SHLS.companion_break_trigger(close[t], opn[t], same_raw, work_L)
            if not (primary_break or alt_hit is not None):
                continue
            if broken_R is not None and int(R) == int(broken_R):
                continue
            head_broken = True
            broken_R = int(R)
            if primary_break:
                broken_neck = float(brk)
                broken_geom = (int(lt), float(y1), int(rt), float(y2))
            elif alt_hit is not None:
                broken_neck = float(alt_hit.get("break_level") or alt_hit.get("neck") or brk)
                broken_geom = (
                    int(alt_hit.get("lt", lt)), float(alt_hit.get("y1", y1)),
                    int(alt_hit.get("rt", rt)), float(alt_hit.get("y2", y2)),
                )
            else:
                broken_neck = float(brk)
                broken_geom = (int(lt), float(y1), int(rt), float(y2))
            awaiting_reclaim = True
            if rsi_[t] >= 50 or not macd_break_ok(ml, ms, mh, t):
                continue
            vr = float(vol[t] / vma[t]) if vma[t] > 0 else 0.0
            vol_ann = break_vol_annotation(vr)
            # LAM is recorded on the event; it is not a notify veto (2026-11-27).
            if volume_vetoes_notify(vr):
                continue
            if htf_bullish_at(df_htf, _ts(times.iloc[t]) + bar, htf_delta):
                continue
            # HS-P1-2: when only a companion left-shoulder neck broke, the event must be
            # measured on that companion's neck (mirror scan_htf companion branch).
            sig_lt, sig_y1, sig_rt, sig_y2 = lt, y1, rt, y2
            sig_neck, sig_brk, sig_hgt = nk, brk, hgt
            trigger_L = None
            if (not primary_break) and alt_hit is not None:
                try:
                    sig_lt, sig_y1 = int(alt_hit["lt"]), float(alt_hit["y1"])
                    sig_rt, sig_y2 = int(alt_hit["rt"]), float(alt_hit["y2"])
                    sig_hgt = float(alt_hit.get("head_height", hgt))
                    sig_neck = float(alt_hit.get("neck", nk))
                    sig_brk = float(alt_hit.get("break_level", brk))
                    trigger_L = int(alt_hit["L"])
                except (KeyError, TypeError, ValueError):
                    sig_lt, sig_y1, sig_rt, sig_y2 = lt, y1, rt, y2
                    sig_neck, sig_brk, sig_hgt = nk, brk, hgt
                    trigger_L = None
            sig, entry_projected = make_signal_for_break(
                symbol, df, work_L, H, R, t, sig_lt, sig_y1, sig_rt, sig_y2, vr)
            if sig is None:
                continue
            ev = dict(sig=sig, L=work_L, H=H, R=R, t=t, lt=sig_lt, y1=sig_y1, rt=sig_rt, y2=sig_y2,
                      neck=sig_neck, brk=sig_brk, hgt=sig_hgt,
                      entry_projected=bool(entry_projected),
                      entry_projected_note=(ENTRY_PROJECTED_NOTE if entry_projected else None),
                      same_hr_ls_raw=same_raw, pick_ls_L=int(L), ls_promoted=bool(int(work_L) != int(L)), **vol_ann)
            if trigger_L is not None:
                ev["same_hr_ls_trigger_L"] = trigger_L
            if live_measured_ok(sig):
                out.append(dict(ev, kind="entry"))
                continue
            if lowrr is None:
                lowrr = dict(ev, kind="lowrr")
                out.append(lowrr)
        # Intrabar watch snap: export the CURRENT as-of-(n-1) RS when H is neither
        # invalidated nor waiting on a same-RS lock after a live break.
        if (not head_invalidated) and (not awaiting_reclaim) and "open_time" in df.columns:
            try:
                R_cur = W.rs()
                if (
                    R_cur is not None
                    and R_cur < n
                    and (n - 1 - int(R_cur)) <= 24
                    and (int(R_cur) - H) <= V.MAX_SIDE
                    and float(np.max(high[H + 1:n])) < high[H] - 1e-15
                ):
                    work_L, g = L, None
                    if V.SYM_LO <= (R_cur - H) / (H - L) <= V.SYM_HI:
                        g = geo_head(high, low, L, H, R_cur)
                    if g is None:
                        for cand in SHLS.iter_qualified_ls(high, low, sw, nge, H, u, K, include_local_leg=True):
                            Lc = int(cand["L"])
                            if Lc == int(L):
                                continue
                            if not (V.SYM_LO <= (R_cur - H) / (H - Lc) <= V.SYM_HI):
                                continue
                            gc = geo_head(high, low, Lc, H, R_cur)
                            if gc is not None:
                                work_L, g = Lc, gc
                                break
                    if g is not None:
                        lt, y1, rt, y2, _hgt = g
                        seg_start = rt + 1 if R_cur > rt else R_cur
                        if float(np.max(high[seg_start:n])) <= high[R_cur] + 1e-15:
                            WATCH_STRUCTURES_BUF.append(dict(
                                L=int(work_L), H=int(H), R=int(R_cur), lt=int(lt), rt=int(rt),
                                y1=float(y1), y2=float(y2),
                                L_ms=int(df["open_time"].iloc[int(work_L)]),
                                H_ms=int(df["open_time"].iloc[int(H)]),
                                R_ms=int(df["open_time"].iloc[int(R_cur)]),
                                lt_ms=int(df["open_time"].iloc[int(lt)]),
                                rt_ms=int(df["open_time"].iloc[int(rt)]),
                                side="short", pattern="hs",
                            ))
            except Exception:
                pass
    # PR-2 P0 (F1 + F2): drop live events whose signal RR_tp1 >= 3.0 or whose neck angle is
    # outside the inclusive short band [-6.0, +9.0] / uncomputable (Fail-Closed).
    # Dropped entirely (never downgraded to lowrr / 已破位·等回踩).
    out = [ev for ev in out if not _pr2_event_block_reason(ev, high, low)]
    # PR-3: M1-M4a/b shadow labels on v6 events (record only; never drops an event).
    try:
        import shadow_m_gates as SMG
        if SMG.shadow_enabled() or SMG.hard_enabled():
            for ev in out:
                probe = dict(ev)
                probe.setdefault("symbol", symbol)
                probe.setdefault("break_i", ev.get("t"))
                sig_ = ev.get("sig")
                if sig_ is not None and probe.get("head_height") is None:
                    probe["head_height"] = getattr(sig_, "height", None)
                SMG.attach(probe, df, side="short")
                for k in SMG.SHADOW_FIELDS:
                    if k in probe and k != "signal_id":
                        ev[k] = probe[k]
    except Exception:  # noqa: BLE001
        pass
    # keep newest snap per H for intrabar watchlist
    if WATCH_STRUCTURES_BUF:
        keyed = {}
        for w in list(WATCH_STRUCTURES_BUF):
            keyed[(w.get("H"),)] = w
        WATCH_STRUCTURES_BUF[:] = list(keyed.values())
    return out


def _pr2_event_block_reason(ev: dict, high, low) -> str:
    """PR-2 P0 gates on a detect_15m event (live 15m v6 path only). "" = passes."""
    sig = ev.get("sig")
    rr = getattr(sig, "rr", None)
    if ev.get("kind") == "lowrr" and sig is not None:
        # 已破位·等回踩 is judged at the break level (limit entry = brk), as live_retest does.
        try:
            brk, stop, t1 = float(ev["brk"]), float(sig.stop), float(sig.target)
            rr = (brk - t1) / (stop - brk) if stop > brk else rr
        except (TypeError, ValueError, KeyError):
            pass
    if not SHLS.rr_tp1_within_max(rr):
        return f"rr_tp1_ge_max rr={float(rr):.3f}"
    if not SHLS.htf_angle_hard_gate_enabled():
        return ""
    row = dict(lt=ev.get("lt"), y1=ev.get("y1"), rt=ev.get("rt"), y2=ev.get("y2"),
               H=ev.get("H"), side="short")
    try:
        row["head_high"] = float(high[int(ev["H"])])
    except Exception:  # noqa: BLE001
        pass
    why = SHLS.angle_hard_gate_reason(row, side="short")
    return f"angle_gate {why}" if why else ""


def attach_pattern_quality(row, df=None, ev=None, **kwargs):
    """Overlay 形态质量三级 on an already-qualified scan row. Does not change
    recognition, notify entry, or risk numbers. Quality is unverified."""
    import pattern_quality as PQ
    return PQ.attach_to_row(row, df=df, ev=ev, already_v6_qualified=True, **kwargs)
