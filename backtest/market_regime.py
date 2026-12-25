"""Package 4 / PR #29: 方案 B 大盘门三态（单边空 / 变盘过渡 / 单边多）。

单真源纯函数。单边空 / 单边多保持既有硬门 100% 不变。
变盘过渡触发条件（须同时成立）：
  1. BTC 4H 前序头肩/倒头肩已触 fib 1.0；
  2. 反向 BTC 4H 头肩/倒头肩已破颈；
  3. 日线 EMA 尚未翻到新方向。
过渡态：原方向（原绿灯）降为黄牌 ≤5U；新方向（原红牌硬拦）放宽为黄牌试错 ≤5U，永不升绿灯/满仓。
候选门槛一律标注「未验证候选参数」。只通知、不下单。
"""
from __future__ import annotations

import math
from typing import Any

REGIME_BEAR = "单边空"
REGIME_TRANSITION = "变盘过渡"
REGIME_BULL = "单边多"
REGIMES = (REGIME_BEAR, REGIME_TRANSITION, REGIME_BULL)

YELLOW_RISK_CAP_U = 5.0  # 未验证候选参数：过渡态黄牌风险上限
YELLOW_CAP_TEXT = "逆风黄牌 4%（双所账户总净值）"
PARAM_MARK = "未验证候选参数"
AUDIT_KEY = "plan_b_regime_audit"
TRANSITION_YELLOW_MARK = "变盘过渡黄牌"

# Map 3-state regime onto the existing active-wall with_btc/counter_btc/neutral
# without changing Schema v2.2 allowed values.
WALL_REGIME_FALLBACK = "neutral"


def _finite(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def norm_side(side) -> str:
    return "long" if str(side or "").strip().lower() == "long" else "short"


def original_side_of(regime: str, *, prior_side: str | None = None, transition_to: str | None = None) -> str | None:
    if regime == REGIME_BEAR:
        return "short"
    if regime == REGIME_BULL:
        return "long"
    if regime == REGIME_TRANSITION:
        if prior_side:
            return norm_side(prior_side)
        if transition_to:
            return "short" if norm_side(transition_to) == "long" else "long"
    return None


def reverse_side_of(regime: str, *, prior_side: str | None = None, transition_to: str | None = None) -> str | None:
    orig = original_side_of(regime, prior_side=prior_side, transition_to=transition_to)
    if orig is None:
        return None
    return "long" if orig == "short" else "short"


def daily_ema_flipped(daily_stack: str | None, *, transition_to: str) -> bool:
    """Daily EMA has flipped to the new direction."""
    stack = str(daily_stack or "").strip().lower()
    dest = norm_side(transition_to)
    if dest == "long":
        return stack == "bull"
    return stack == "bear"


def classify_unilateral_regime(*, daily_stack: str | None = None, btc_4h_stack: str | None = None) -> str:
    """Non-transition 单边空 / 单边多. Range falls back to BTC 4H stack, then 单边空."""
    for stack in (daily_stack, btc_4h_stack):
        s = str(stack or "").strip().lower()
        if s == "bear":
            return REGIME_BEAR
        if s == "bull":
            return REGIME_BULL
    return REGIME_BEAR


def evaluate_transition_trigger(
    *,
    prior_reached_fib10: bool,
    reverse_broke_neckline: bool,
    daily_stack: str | None,
    prior_side: str,
) -> dict:
    prior = norm_side(prior_side)
    transition_to = "long" if prior == "short" else "short"
    flipped = daily_ema_flipped(daily_stack, transition_to=transition_to)
    triggered = bool(prior_reached_fib10) and bool(reverse_broke_neckline) and (not flipped)
    return dict(
        triggered=triggered,
        prior_side=prior,
        transition_to=transition_to,
        prior_reached_fib10=bool(prior_reached_fib10),
        reverse_broke_neckline=bool(reverse_broke_neckline),
        daily_stack=daily_stack,
        daily_ema_flipped=flipped,
        param_mark=PARAM_MARK,
    )


def evaluate_market_regime(
    *,
    daily_stack: str | None = None,
    btc_4h_stack: str | None = None,
    prior_reached_fib10: bool = False,
    reverse_broke_neckline: bool = False,
    prior_side: str | None = None,
    btc_relay_facts: dict | None = None,
) -> dict:
    facts = btc_relay_facts if isinstance(btc_relay_facts, dict) else {}
    prior_fib = bool(facts.get("prior_reached_fib10", prior_reached_fib10))
    rev_brk = bool(facts.get("reverse_broke_neckline", reverse_broke_neckline))
    prior = facts.get("prior_side", prior_side)
    daily = facts.get("daily_stack", daily_stack)
    h4 = facts.get("btc_4h_stack", btc_4h_stack)
    trigger = None
    regime = classify_unilateral_regime(daily_stack=daily, btc_4h_stack=h4)
    if prior and prior_fib and rev_brk:
        trigger = evaluate_transition_trigger(
            prior_reached_fib10=prior_fib,
            reverse_broke_neckline=rev_brk,
            daily_stack=daily,
            prior_side=prior,
        )
        if trigger.get("triggered"):
            regime = REGIME_TRANSITION
    orig = original_side_of(
        regime,
        prior_side=prior,
        transition_to=(trigger or {}).get("transition_to"),
    )
    return dict(
        regime=regime,
        plan_b_regime=regime,
        market_regime_state=regime,
        original_side=orig,
        reverse_side=("long" if orig == "short" else "short") if orig else None,
        transition=regime == REGIME_TRANSITION,
        trigger=trigger,
        daily_stack=daily,
        btc_4h_stack=h4,
        yellow_risk_cap_u=YELLOW_RISK_CAP_U if regime == REGIME_TRANSITION else None,
        param_mark=PARAM_MARK,
        read_only=True,
        notify_only=True,
    )


def _yellow_text(reason: str) -> str:
    return f"⚠️ {TRANSITION_YELLOW_MARK}：{reason}（{YELLOW_CAP_TEXT} 封顶，永不升绿灯/满仓；{PARAM_MARK}）"


def apply_regime_to_gate(audit: dict, *, side: str, regime_eval: dict | None) -> dict:
    """Overlay 变盘过渡 onto an existing Plan B audit. Non-transition is a no-op on allow/block."""
    out = dict(audit or {})
    ev = regime_eval if isinstance(regime_eval, dict) else {}
    regime = ev.get("regime") or ev.get("plan_b_regime")
    out["plan_b_regime"] = regime
    out["market_regime_state"] = regime
    out["market_regime"] = regime
    if regime != REGIME_TRANSITION:
        return out

    side_s = norm_side(side or out.get("side"))
    orig = ev.get("original_side")
    rev = ev.get("reverse_side")
    cap = YELLOW_RISK_CAP_U
    out["plan_b_yellow_cap_u"] = cap
    out["never_green"] = True

    # Direct missing / CHOCH fail stay hard-blocked: those are not the market red card.
    reason = str(out.get("reason_code") or "")
    if reason in {"direct_missing", "choch_fail"} or str(out.get("mode") or "") in {"direct_missing", "choch_fail"}:
        out["yellow"] = True
        extra = _yellow_text("变盘过渡，但直属高周期硬门仍拦截")
        prev = str(out.get("yellow_text") or "")
        out["yellow_text"] = extra if not prev else (prev + "；" + extra)
        return out

    if orig and side_s == orig:
        # Original direction: formerly green → yellow ≤5U. Already-blocked stays blocked.
        if out.get("allow") and not out.get("blocked"):
            out["yellow"] = True
            out["green_card"] = False
            out["reason_code"] = "transition_original_yellow"
            out["strict_gate"] = "transition_original_yellow"
            out["mode"] = "yellow"
            out["reason"] = "变盘过渡：原方向由绿灯降为黄牌，防范逼空/多头陷阱"
            extra = _yellow_text(out["reason"])
            prev = str(out.get("yellow_text") or "")
            out["yellow_text"] = extra if not prev else (prev + "；" + extra)
        return out

    if rev and side_s == rev:
        # Reverse direction: red card relaxes to yellow trial; never green / full size.
        if reason == "red_card" or (out.get("blocked") and reason == "red_card"):
            out["blocked"] = False
            out["allow"] = True
            out["would_block"] = False
        if out.get("allow") and not out.get("blocked"):
            out["yellow"] = True
            out["green_card"] = False
            out["reason_code"] = "transition_reverse_yellow"
            out["strict_gate"] = "transition_reverse_yellow"
            out["mode"] = "yellow"
            out["reason"] = "变盘过渡：新方向由红牌放宽为黄牌试错，永不升绿灯"
            extra = _yellow_text(out["reason"])
            prev = str(out.get("yellow_text") or "")
            out["yellow_text"] = extra if not prev else (prev + "；" + extra)
        return out

    return out


def infer_btc_4h_relay_facts(df_btc_4h, *, asof_ts=None) -> dict:
    """Best-effort BTC 4H prior/reverse H&S facts. Failure → empty (no transition)."""
    empty = dict(
        prior_reached_fib10=False,
        reverse_broke_neckline=False,
        prior_side=None,
        inferred=False,
    )
    if df_btc_4h is None or len(df_btc_4h) < 60:
        return empty
    try:
        import scan_htf as SH
        import scan_ihs_long as SIL
        from hs_backtest import add_indicators
        work = df_btc_4h
        if "atr" not in getattr(work, "columns", []):
            work = add_indicators(work.copy())
        hs = SH.detect(work) or []
        ihs = SIL.detect(work) or []
    except Exception:
        return empty

    def _broke(ev):
        return str(ev.get("kind") or "") in {"entry", "retest"}

    hs_breaks = [e for e in hs if _broke(e)]
    ihs_breaks = [e for e in ihs if _broke(e)]
    if not hs_breaks and not ihs_breaks:
        return empty

    close = work["close"].to_numpy(dtype=float)
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)

    def _fib10_short(ev) -> bool:
        t = int(ev.get("t") or 0)
        hgt = _finite(ev.get("hgt"))
        neck = _finite(ev.get("neck") or ev.get("entry") or ev.get("brk"))
        if hgt is None or neck is None or t <= 0:
            return False
        target = neck - hgt
        return bool((low[t:] <= target).any()) if t < len(low) else False

    def _fib10_long(ev) -> bool:
        t = int(ev.get("t") or 0)
        hgt = _finite(ev.get("hgt"))
        neck = _finite(ev.get("neck") or ev.get("entry") or ev.get("brk"))
        if hgt is None or neck is None or t <= 0:
            return False
        target = neck + hgt
        return bool((high[t:] >= target).any()) if t < len(high) else False

    # Prior = earlier break; reverse = later opposite break.
    candidates = []
    for e in hs_breaks:
        candidates.append(("short", int(e.get("t") or 0), e, _fib10_short(e)))
    for e in ihs_breaks:
        candidates.append(("long", int(e.get("t") or 0), e, _fib10_long(e)))
    candidates.sort(key=lambda x: x[1])
    prior = None
    reverse = None
    for side, t, ev, fib in candidates:
        if prior is None and fib:
            prior = (side, t, ev, fib)
            continue
        if prior is not None and side != prior[0] and t > prior[1]:
            reverse = (side, t, ev, fib)
    if prior is None or reverse is None:
        return empty
    return dict(
        prior_reached_fib10=True,
        reverse_broke_neckline=True,
        prior_side=prior[0],
        inferred=True,
        prior_t=prior[1],
        reverse_t=reverse[1],
    )


def stamp_regime_fields(row: dict, regime_eval: dict | None) -> dict:
    if not isinstance(row, dict):
        return row
    ev = regime_eval if isinstance(regime_eval, dict) else {}
    regime = ev.get("regime") or ev.get("plan_b_regime")
    if not regime:
        return row
    row["plan_b_regime"] = regime
    row["market_regime_state"] = regime
    # Keep active-wall market_regime (with_btc/...) untouched when already set
    # to a Schema v2.2 value; otherwise persist the 3-state label for audit.
    prev = str(row.get("market_regime") or "")
    if prev not in {"with_btc", "counter_btc", "neutral"}:
        row["market_regime"] = regime
    row[AUDIT_KEY] = {
        "regime": regime,
        "original_side": ev.get("original_side"),
        "reverse_side": ev.get("reverse_side"),
        "transition": bool(ev.get("transition")),
        "yellow_risk_cap_u": ev.get("yellow_risk_cap_u"),
        "param_mark": PARAM_MARK,
        "read_only": True,
    }
    if ev.get("transition"):
        row["plan_b_yellow_cap_u"] = YELLOW_RISK_CAP_U
        row["plan_b_never_green"] = True
    return row


def mirror_regime(regime: str) -> str:
    if regime == REGIME_BEAR:
        return REGIME_BULL
    if regime == REGIME_BULL:
        return REGIME_BEAR
    return regime
