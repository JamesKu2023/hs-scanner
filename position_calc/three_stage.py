#!/usr/bin/env python3
"""Print isolated cumulative position sizing table for one entry/stop.

2026-12-19 (三栋 t590u): 统一采用防爆仓最高安全整数杠杆新公式（1.25× 安全缓冲，
真实阶梯 MMR + 双边手续费 + 止损滑点缓冲，最大化利用资金且止损先触发、绝不爆仓）
并按周期配置四档「轻仓 / 正式仓 / 第一加仓 / 第二次重仓」累计总可亏上限：
- 15m 稳健档（默认）：10 / 20 / 35 / 50 U
- 15m 高质档（高盈亏比/高分）：10 / 30 / 50 / 70 U
- 1H 档：30 / 50 / 70 / 90 U
- 4H 档：50 / 70 / 90 / 110 U
未传 --tf / --profile / --targets 时保留旧 15/30/50 三档向后兼容（同样用 1.25× 新杠杆公式）。
只读公开合约规格，只核算、不下单。
"""
from __future__ import annotations
import argparse, json, math, runpy
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

ns = runpy.run_path(str(Path(__file__).resolve().parent / "calc.py"))

DEFAULT_BUFFER_MULT = Decimal("1.25")
MIN_LIQ_MULT = DEFAULT_BUFFER_MULT

TIER_NAMES = ("轻仓", "正式仓", "第一加仓", "第二次重仓")
LEGACY_STAGES = [("轻仓", "15"), ("加仓", "30"), ("二次加仓", "50")]
STAGES = LEGACY_STAGES  # backward-compatible alias

TIER_PRESETS = {
    "15m_steady": {
        "key": "15m_steady",
        "tf": "15m",
        "label": "15m 稳健档(10/20/35/50)",
        "targets": ("10", "20", "35", "50"),
        "names": TIER_NAMES,
    },
    "15m_high": {
        "key": "15m_high",
        "tf": "15m",
        "label": "15m 高质档(10/30/50/70)",
        "targets": ("10", "30", "50", "70"),
        "names": TIER_NAMES,
    },
    "1h": {
        "key": "1h",
        "tf": "1h",
        "label": "1H 档(30/50/70/90)",
        "targets": ("30", "50", "70", "90"),
        "names": TIER_NAMES,
    },
    "4h": {
        "key": "4h",
        "tf": "4h",
        "label": "4H 档(50/70/90/110)",
        "targets": ("50", "70", "90", "110"),
        "names": TIER_NAMES,
    },
}

# High-quality 15m thresholds (clear, deterministic)
HIGH_15M_RR_MIN = 2.0
HIGH_15M_SCORE100_MIN = 65.0
HIGH_15M_SCORE100_ONLY_MIN = 70.0


def _to_float_opt(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def normalize_tf(tf) -> str | None:
    if tf is None:
        return None
    s = str(tf).strip().lower()
    if not s:
        return None
    if s in ("15", "15m", "15min", "m15"):
        return "15m"
    if s in ("1h", "60", "60m", "h1"):
        return "1h"
    if s in ("4h", "240", "240m", "h4"):
        return "4h"
    return s


def resolve_tier_profile(tf=None, score100=None, rr=None, profile=None) -> dict | None:
    """Resolve timeframe 4-tier cumulative loss profile.

    Returns None when neither tf nor profile is given (legacy 15/30/50 compatibility).
    15m adaptive criteria:
    - Both rr & score100 present: 高质档 iff rr >= 2.0 and score100 >= 65
    - Only rr present: 高质档 iff rr >= 2.0
    - Only score100 present: 高质档 iff score100 >= 70
    - Otherwise: 稳健档(默认)
    """
    prof = (str(profile).strip().lower() if profile not in (None, "") else "")
    tf_norm = normalize_tf(tf)

    if prof in TIER_PRESETS:
        p = dict(TIER_PRESETS[prof])
        p["targets"] = list(p["targets"])
        p["names"] = list(p["names"])
        p["basis"] = f"指定 {p['label']}"
        p["is_four_tier"] = True
        return p
    if prof in ("high", "高质", "高质档"):
        p = dict(TIER_PRESETS["15m_high"])
        p["targets"] = list(p["targets"])
        p["names"] = list(p["names"])
        p["basis"] = "指定 15m 高质档"
        p["is_four_tier"] = True
        return p
    if prof in ("steady", "稳健", "稳健档"):
        p = dict(TIER_PRESETS["15m_steady"])
        p["targets"] = list(p["targets"])
        p["names"] = list(p["names"])
        p["basis"] = "指定 15m 稳健档"
        p["is_four_tier"] = True
        return p

    if tf_norm is None:
        return None
    if tf_norm == "4h":
        p = dict(TIER_PRESETS["4h"])
        p["targets"] = list(p["targets"])
        p["names"] = list(p["names"])
        p["basis"] = "4H 周期固定四档累计上限"
        p["is_four_tier"] = True
        return p
    if tf_norm == "1h":
        p = dict(TIER_PRESETS["1h"])
        p["targets"] = list(p["targets"])
        p["names"] = list(p["names"])
        p["basis"] = "1H 周期固定四档累计上限"
        p["is_four_tier"] = True
        return p

    # 15m (or any lower/other tf defaults to 15m adaptive logic)
    rr_v = _to_float_opt(rr)
    sc_v = _to_float_opt(score100)
    is_high = False
    if rr_v is not None and sc_v is not None:
        if rr_v >= HIGH_15M_RR_MIN and sc_v >= HIGH_15M_SCORE100_MIN:
            is_high = True
            basis = f"盈亏比 {rr_v:.2f} ≥ {HIGH_15M_RR_MIN:.1f} 且 100分评分 {sc_v:.0f} ≥ {HIGH_15M_SCORE100_MIN:.0f}"
        else:
            reasons = []
            if rr_v < HIGH_15M_RR_MIN:
                reasons.append(f"盈亏比 {rr_v:.2f} < {HIGH_15M_RR_MIN:.1f}")
            if sc_v < HIGH_15M_SCORE100_MIN:
                reasons.append(f"100分评分 {sc_v:.0f} < {HIGH_15M_SCORE100_MIN:.0f}")
            basis = "，".join(reasons) + "，采用默认稳健档"
    elif rr_v is not None:
        if rr_v >= HIGH_15M_RR_MIN:
            is_high = True
            basis = f"盈亏比 {rr_v:.2f} ≥ {HIGH_15M_RR_MIN:.1f}"
        else:
            basis = f"盈亏比 {rr_v:.2f} < {HIGH_15M_RR_MIN:.1f}，采用默认稳健档"
    elif sc_v is not None:
        if sc_v >= HIGH_15M_SCORE100_ONLY_MIN:
            is_high = True
            basis = f"100分评分 {sc_v:.0f} ≥ {HIGH_15M_SCORE100_ONLY_MIN:.0f}"
        else:
            basis = f"100分评分 {sc_v:.0f} < {HIGH_15M_SCORE100_ONLY_MIN:.0f}，采用默认稳健档"
    else:
        basis = "缺盈亏比与评分，采用默认稳健档"

    p = dict(TIER_PRESETS["15m_high" if is_high else "15m_steady"])
    p["targets"] = list(p["targets"])
    p["names"] = list(p["names"])
    p["basis"] = basis
    p["is_four_tier"] = True
    p["rr_used"] = rr_v
    p["score100_used"] = sc_v
    return p


def _locked_leverage(rows):
    vals = []
    for r in rows:
        if r.get("ok") and r.get("leverage") not in (None, ""):
            try:
                vals.append(int(Decimal(str(r["leverage"]))))
            except Exception:
                pass
    if not vals:
        return None
    return str(min(vals))


def _liq(exchange, side, base_qty, avg_entry, margin, mmr, fee, cum):
    if exchange == "okx":
        return ns["okx_liq_price"](side, avg_entry, base_qty, margin, mmr, fee)
    return ns["binance_liq_price_v2"](side, avg_entry, base_qty, margin, mmr, cum)


def _margin_for_liq(exchange, side, base_qty, avg_entry, target, mmr, fee, cum):
    if exchange == "okx":
        if side == "long":
            return base_qty * avg_entry + target * base_qty * (mmr + fee - 1)
        return target * base_qty * (mmr + fee + 1) - base_qty * avg_entry
    if side == "long":
        return target * base_qty * (mmr - 1) + avg_entry * base_qty - cum
    return target * base_qty * (mmr + 1) - avg_entry * base_qty - cum


def _tier_for(market, contracts_or_notional_contracts, notional):
    inst = market.instrument
    if inst.exchange == "okx":
        return ns["pick_tier_okx"](market.tiers, contracts_or_notional_contracts)
    return ns["pick_tier_binance"](market.tiers, notional)


def enrich_locked_and_combined(out, market, side, entry, stop, fee):
    """Per-stage view at the locked leverage, plus cumulative combined position check.

    Adds to each ok stage: size_display, margin_at_locked, liq_at_locked, liq_mult_at_locked.
    Adds out["combined"]: cumulative rows (prior stages assumed filled at the same entry price,
    locked leverage unchanged) with liq multiple and suggested extra isolated margin.
    Never raises: on any problem sets out["combined_error"].
    """
    try:
        entry = Decimal(str(entry)); stop = Decimal(str(stop)); fee = Decimal(str(fee))
        ex = market.instrument.exchange
        locked_s = out.get("locked_leverage")
        sd = (stop - entry) if side == "short" else (entry - stop)
        out["stop_distance_pct"] = str(sd / entry * 100) if entry > 0 else None
        if not locked_s or sd <= 0:
            return out
        locked = Decimal(str(locked_s))
        rows = out.get("stages") or []
        for r in rows:
            if not r.get("ok"):
                continue
            bq = Decimal(str(r["base_qty"]))
            sz = Decimal(str(r["size"]))
            notional = bq * entry
            t = _tier_for(market, sz, notional)
            m = notional / locked
            liq = _liq(ex, side, bq, entry, m, t.mmr, fee, t.cum_fast)
            ld = (liq - entry) if side == "short" else (entry - liq)
            r["size_display"] = (f"{r['size']} 张（{r['base_qty']} 币）" if ex == "okx" else f"{r['size']} 币")
            r["margin_at_locked"] = str(m)
            r["liq_at_locked"] = str(liq)
            r["liq_mult_at_locked"] = str(ld / sd)

        comb = []
        cum_bq = Decimal(0); cum_sz = Decimal(0); cum_loss = Decimal(0); names = []
        for i, r in enumerate(rows):
            if not r.get("ok"):
                continue
            cum_bq += Decimal(str(r["base_qty"]))
            cum_sz += Decimal(str(r["size"]))
            cum_loss += Decimal(str(r.get("estimated_stop_loss_usdt") or 0))
            names.append(r["stage"])
            notional = cum_bq * entry
            t = _tier_for(market, cum_sz, notional)
            m = notional / locked
            liq = _liq(ex, side, cum_bq, entry, m, t.mmr, fee, t.cum_fast)
            ld = (liq - entry) if side == "short" else (entry - liq)
            mult = ld / sd
            if side == "long" and liq <= 0:
                need = False
                add_m = Decimal(0)
            else:
                need = mult < MIN_LIQ_MULT
                add_m = Decimal(0)
                if need:
                    target = entry + MIN_LIQ_MULT * sd if side == "short" else entry - MIN_LIQ_MULT * sd
                    if side == "short" or target > 0:
                        req_m = _margin_for_liq(ex, side, cum_bq, entry, target, t.mmr, fee, t.cum_fast)
                        add_m = max(Decimal(0), req_m - m)
            label = "轻仓后" if i == 0 else "＋".join(names) + "后"
            comb.append({
                "upto_stage": r["stage"],
                "cash_loss": r["cash_loss"],
                "label": label,
                "size": str(cum_sz),
                "base_qty": str(cum_bq),
                "cum_size": str(cum_sz),
                "cum_base_qty": str(cum_bq),
                "cum_margin": str(m),
                "cum_loss": str(cum_loss),
                "size_display": (f"{cum_sz} 张（{cum_bq} 币）" if ex == "okx" else f"{cum_sz} 币"),
                "tier": t.tier,
                "mmr": str(t.mmr),
                "leverage": str(locked),
                "margin": str(m),
                "estimated_stop_loss_usdt": str(cum_loss),
                "estimated_liq_price": str(liq),
                "liq_mult": str(mult),
                "need_add_margin": need,
                "suggested_add_margin": str(add_m) if need else "0",
            })
        out["combined"] = comb
    except Exception as e:
        out["combined_error"] = f"{type(e).__name__}: {e}"
    return out


# --------------------------------------------------------------------------- T-57 / T-79 cumulative sizing
def _coin_per_unit(inst):
    return (inst.ct_val * inst.ct_mult) if inst.exchange == "okx" else Decimal(1)


def _size_display(inst, size, base_qty):
    return f"{size} 张（{base_qty} 币）" if inst.exchange == "okx" else f"{size} 币"


def _per_base(side, entry, stop, stop_stress, ass):
    move = (stop_stress - entry) if side == "short" else (entry - stop_stress)
    return (move + ass.taker_fee_rate * (entry + stop_stress)
            + ass.funding_rate_abs * Decimal(ass.funding_settlements) * max(entry, stop_stress))


def _rounding_loss_meta(target_cash, actual_loss, *, below_min_size: bool = False) -> dict:
    """Back-calculate real max loss after min-size floor rounding and flag >20% deviation or skip."""
    target = Decimal(str(target_cash))
    if below_min_size:
        return {
            "below_min_size": True,
            "skip_recommended": True,
            "actual_loss_usdt": "0",
            "target_loss_usdt": str(target),
            "loss_deviation_pct": "100.00",
            "loss_deviation_warn": True,
            "rounding_note": "不足最小下单张数，建议跳过",
        }
    actual = Decimal(str(actual_loss))
    dev_pct = (abs(target - actual) / target * Decimal("100")) if target > 0 else Decimal("0")
    warn = dev_pct > Decimal("20")
    note = (
        f"最小张数取整后真实可亏约 {actual:.2f}U（较上限 {target}U 偏差 {dev_pct:.1f}% > 20%，请注意风险偏差）"
        if warn else ""
    )
    return {
        "below_min_size": False,
        "skip_recommended": False,
        "actual_loss_usdt": str(actual),
        "target_loss_usdt": str(target),
        "loss_deviation_pct": f"{dev_pct:.2f}",
        "loss_deviation_warn": warn,
        "rounding_note": note,
    }


def _floor_size_for_budget(inst, budget, per_base):
    if budget <= 0 or per_base <= 0:
        return Decimal(0)
    raw = (budget / per_base) / _coin_per_unit(inst)
    sz = ns["floor_step"](raw, inst.lot_sz)
    while sz >= inst.min_sz and (sz * _coin_per_unit(inst) * per_base) > budget:
        sz -= inst.lot_sz
    return sz if sz >= inst.min_sz else Decimal(0)


def _position_view(market, side, tot_size, avg_entry, margin, stop, fee):
    inst = market.instrument; ex = inst.exchange
    tot_base = tot_size * _coin_per_unit(inst)
    notional = tot_base * avg_entry
    t = _tier_for(market, tot_size, notional)
    liq = _liq(ex, side, tot_base, avg_entry, margin, t.mmr, fee, t.cum_fast)
    sd = (stop - avg_entry) if side == "short" else (avg_entry - stop)
    ld = (liq - avg_entry) if side == "short" else (avg_entry - liq)
    mult = (ld / sd) if sd > 0 else None
    if side == "long" and liq <= 0:
        need = False
        add_m = Decimal(0)
    else:
        need = (mult is None) or (mult < MIN_LIQ_MULT)
        add_m = Decimal(0)
        if need and sd > 0:
            target = avg_entry + MIN_LIQ_MULT * sd if side == "short" else avg_entry - MIN_LIQ_MULT * sd
            if side == "short" or target > 0:
                add_m = max(Decimal(0), _margin_for_liq(ex, side, tot_base, avg_entry, target, t.mmr, fee, t.cum_fast) - margin)
    return {
        "size": str(tot_size), "base_qty": str(tot_base),
        "size_display": _size_display(inst, tot_size, tot_base),
        "avg_entry": str(avg_entry), "notional": str(notional),
        "tier": t.tier, "mmr": str(t.mmr), "margin": str(margin),
        "estimated_liq_price": str(liq), "liq_mult": str(mult) if mult is not None else None,
        "liq_before_stop": (sd <= 0), "need_add_margin": need,
        "suggested_add_margin": str(add_m) if need else "0",
    }


def _infer_stage_specs(out) -> list[tuple[str, str]]:
    prof = out.get("tier_profile")
    if isinstance(prof, dict) and prof.get("targets"):
        names = prof.get("names") or list(TIER_NAMES)
        targets = [str(t) for t in prof["targets"]]
        return [(names[i] if i < len(names) else f"第{i+1}档", t) for i, t in enumerate(targets)]
    rows = out.get("stages") or []
    if rows:
        return [(str(r.get("stage") or f"第{i+1}档"), str(r["cash_loss"])) for i, r in enumerate(rows)]
    return list(LEGACY_STAGES)


def build_cumulative_plan(out, market, side, entry, stop, ass, existing=None):
    """Build cumulative target-total-loss plan (supports 4-tier timeframe presets and legacy 3-tier).

    Populates out["cumulative_plan"], out["existing_plan"] (if existing given), out["formula"].
    Never raises: on error sets out["cumulative_error"].
    """
    try:
        inst = market.instrument; cpu = _coin_per_unit(inst)
        entry = Decimal(str(entry)); stop = Decimal(str(stop)); fee = ass.taker_fee_rate
        stop_stress = ns["stress_price"](side, stop, ass.slippage_bps, inst.tick_sz)
        pb_new = _per_base(side, entry, stop, stop_stress, ass)
        locked = Decimal(str(out["locked_leverage"])) if out.get("locked_leverage") else None
        by_cash = {str(r["cash_loss"]): r for r in (out.get("stages") or [])}
        specs = _infer_stage_specs(out)

        def standalone(cash):
            r = by_cash.get(str(cash))
            if not r or not r.get("ok"):
                err = (r or {}).get("error") or "未算出"
                is_below = ("BELOW_MIN_SIZE" in str(err)) or ("不足最小下单" in str(err)) or ("小于最小下单" in str(err))
                out_err = {"ok": False, "error": err}
                if is_below:
                    out_err.update(_rounding_loss_meta(cash, 0, below_min_size=True))
                return out_err
            size = Decimal(str(r["size"])); base = Decimal(str(r["base_qty"]))
            notional = Decimal(str(r["notional_entry"]))
            lev = locked if locked else Decimal(str(r["leverage"]))
            m = notional / lev
            v = _position_view(market, side, size, entry, m, stop, fee)
            est_loss = base * pb_new
            rmeta = _rounding_loss_meta(cash, est_loss, below_min_size=False)
            return {"ok": True, "size": str(size), "base_qty": str(base),
                    "size_display": _size_display(inst, size, base), "margin": str(m),
                    "estimated_liq_price": v["estimated_liq_price"], "liq_mult": v["liq_mult"],
                    "est_stop_loss": str(est_loss), "leverage": str(lev), **rmeta}

        def topped(target_cash, prior_size, prior_entry, prior_margin, prior_label):
            """Top up an existing position so total stop loss reaches target_cash."""
            pb_prior = _per_base(side, prior_entry, stop, stop_stress, ass)
            prior_base = prior_size * cpu
            prior_loss = prior_base * pb_prior
            target = Decimal(str(target_cash))
            remaining = target - prior_loss
            res = {"prior_label": prior_label, "prior_size": str(prior_size),
                   "prior_size_display": _size_display(inst, prior_size, prior_base),
                   "prior_entry": str(prior_entry), "prior_loss": str(prior_loss),
                   "target_total_loss": str(target_cash), "remaining_loss": str(remaining)}
            if prior_size <= 0:
                add = Decimal(standalone(target_cash).get("size") or 0)
                res["need_add"] = add > 0
            elif remaining <= 0:
                add = Decimal(0); res["need_add"] = False
            else:
                add = _floor_size_for_budget(inst, remaining, pb_new)
                res["need_add"] = add > 0
                if add == 0:
                    res["below_min_size"] = True
            add_base = add * cpu
            res["add_size"] = str(add)
            res["add_size_display"] = _size_display(inst, add, add_base)
            res["add_margin"] = str(add_base * entry / locked) if locked else None
            tot = prior_size + add
            if tot <= 0:
                return res
            avg = (prior_base * prior_entry + add_base * entry) / (tot * cpu)
            m_prior = prior_margin if prior_margin is not None else (
                prior_base * prior_entry / locked if locked else Decimal(0))
            m_add = add_base * entry / locked if locked else Decimal(0)
            v = _position_view(market, side, tot, avg, m_prior + m_add, stop, fee)
            v["total_est_stop_loss"] = str(prior_loss + add_base * pb_new)
            v["prior_margin_assumed"] = prior_margin is None
            res["combined"] = v
            return res

        plan = []
        for idx, (name, cash) in enumerate(specs):
            st = standalone(cash)
            if idx == 0:
                plan.append({
                    "tier_index": 1,
                    "stage": name,
                    "target_total_loss": cash,
                    "incremental_loss": cash,
                    "standalone": st,
                })
                continue
            prev_name, prev_cash = specs[idx - 1]
            inc = str(Decimal(cash) - Decimal(prev_cash))
            if idx == 1:
                p_prev = plan[0]["standalone"]
                prior_size = Decimal(p_prev["size"]) if p_prev.get("ok") else Decimal(0)
                prior_label = f"第1档 {prev_name}（累计上限 {prev_cash}U）已按计划入场价成交"
            else:
                prev_fill = plan[-1].get("if_prior_filled") or {}
                if prev_fill.get("combined"):
                    prior_size = Decimal(prev_fill["combined"]["size"])
                else:
                    p_prev = plan[-1]["standalone"]
                    prior_size = Decimal(p_prev["size"]) if p_prev.get("ok") else Decimal(0)
                prior_label = f"前序累计到 {prev_name}（累计上限 {prev_cash}U）"
            plan.append({
                "tier_index": idx + 1,
                "stage": name,
                "target_total_loss": cash,
                "incremental_loss": inc,
                "standalone": st,
                "if_prior_filled": topped(cash, prior_size, entry, None, prior_label),
            })

        out["cumulative_plan"] = plan
        out["unit_loss_per_base"] = str(pb_new)
        out["stop_stress"] = str(stop_stress)
        out["buffer_mult"] = str(getattr(ass, "buffer_mult", DEFAULT_BUFFER_MULT))

        if existing and Decimal(str(existing["qty"])) > 0:
            ex_sz = Decimal(str(existing["qty"]))
            ex_en = Decimal(str(existing.get("entry") or entry))
            ex_m = Decimal(str(existing["margin"])) if existing.get("margin") not in (None, "") else None
            ex_pb = _per_base(side, ex_en, stop, stop_stress, ass)
            out["existing_plan"] = {
                "existing_size": str(ex_sz), "existing_base_qty": str(ex_sz * cpu),
                "existing_size_display": _size_display(inst, ex_sz, ex_sz * cpu),
                "existing_entry": str(ex_en), "existing_margin": str(ex_m) if ex_m is not None else None,
                "existing_loss_at_stop": str(ex_sz * cpu * ex_pb),
                "targets": [topped(cash, ex_sz, ex_en, ex_m, "实际已有持仓") for _, cash in specs],
            }

        out["formula"] = [
            "① 止损压力价 = 止损 × (1 + 0.05%)（空）或 × (1 − 0.05%)（多），向不利方向按最小变动价位取整",
            "② 每 1 币含费可亏 = |止损压力价 − 入场价| + 吃单费率 × (入场价 + 止损压力价)",
            "③ 已有仓按当前止损的可亏 = 已有币数 × 每 1 币含费可亏（用已有均价算）",
            "④ 还需加仓币数 = ⌊(累计目标总可亏上限 − 已有仓可亏) ÷ 每 1 币含费可亏⌋（按最小下单步长向下取整；≤0 则无需加仓）",
            "⑤ 合并均价 = (已有币数×已有均价 + 加仓币数×加仓价) ÷ 总币数；合并保证金 = 已有保证金 + 加仓名义 ÷ 杠杆",
            "⑥ 预估强平价：" + ("欧易 空=(保证金+币数×均价)÷[币数×(维持保证金率+费率+1)]，多=(保证金−币数×均价)÷[币数×(维持保证金率+费率−1)]"
                                   if inst.exchange == "okx" else
                                   "币安 空=(保证金+币数×均价+速算额)÷[币数×(维持保证金率+1)]，多=(币数×均价−保证金−速算额)÷[币数×(1−维持保证金率)]"),
            "⑦ 最高安全整数杠杆：从交易所最高整数杠杆向下反推，要求强平价严格越过 1.25× 安全止损线（含双边费率、滑点与实时阶梯维持保证金率），止损先触发绝不爆仓",
        ]
    except Exception as e:  # never break sizing output
        out["cumulative_error"] = f"{type(e).__name__}: {e}"
    return out


def _fmt(v, d=2):
    try:
        return f"{Decimal(str(v)):.{d}f}"
    except Exception:
        return "—"


def _fp(v):
    try:
        x = Decimal(str(v))
    except Exception:
        return "—"
    a = abs(x)
    d = 2 if a >= 1000 else 5 if a >= 1 else 6 if a >= Decimal("0.01") else 8
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _margin_note(v, include_margin=True):
    if not v:
        return ""
    if v.get("liq_before_stop"):
        base = "止损已不在均价的亏损方向外侧"
    else:
        base = f"强平距离为止损距离 {_fmt(v.get('liq_mult'))} 倍"
    if not include_margin:
        if v.get("need_add_margin"):
            return base + "，强平缓冲不足（不足 1.25× 安全缓冲），建议缩减本档数量或先补足逐仓资金，禁止硬扛，请注意强平风险"
        return base
    if v.get("need_add_margin"):
        return base + f"，需追加逐仓保证金约 {_fmt(v.get('suggested_add_margin'))} USDT"
    return base + "，不需追加逐仓保证金"


_LEGACY_CASH_TO_TIER = {"15": 1, "30": 2, "50": 3, "20": 4}
_TIER_ORDINAL_CN = {1: "第一档", 2: "第二档", 3: "第三档", 4: "第四档"}


def format_cumulative_text(data, stage_cash=None, include_formula=True, include_margin=True, tier_index=None):
    """Compact Chinese text of the cumulative sizing plan.

    Supports both 4-tier timeframe presets (轻仓/正式仓/第一加仓/第二次重仓) and legacy 3-tier (15/30/50).
    """
    plan = data.get("cumulative_plan") or []
    if not plan:
        raise ValueError(data.get("cumulative_error") or "无综合加仓核算")
    locked = data.get("locked_leverage") or "—"
    side_cn = "做多" if data.get("side") == "long" else "做空"
    prof = data.get("tier_profile") if isinstance(data.get("tier_profile"), dict) else None
    is_four = bool(prof and prof.get("is_four_tier")) or len(plan) == 4

    want_idx = int(tier_index) if tier_index not in (None, "") else None
    want_cash = None if stage_cash is None else str(stage_cash)
    if is_four and want_idx is None and want_cash is not None:
        all_targets = {str(p.get("target_total_loss")) for p in plan}
        if want_cash not in all_targets and want_cash in _LEGACY_CASH_TO_TIER:
            want_idx = _LEGACY_CASH_TO_TIER[want_cash]
            want_cash = None

    if is_four:
        targets_str = "/".join(str(p.get("target_total_loss")) for p in plan)
        prof_label = (prof or {}).get("label") or f"四档({targets_str})"
        lines = [
            f"四档综合加仓核算（{prof_label}，累计总可亏上限 {targets_str} USDT，{data.get('exchange')} {data.get('symbol')} {side_cn}，"
            f"入场 {_fp(data.get('entry'))}，止损 {_fp(data.get('stop'))}）",
        ]
        if prof and prof.get("basis"):
            lines.append(f"档位方案：{prof_label}（依据：{prof['basis']}）")
        lines.append(
            f"最高安全整数杠杆（锁定）：{locked}×（防爆仓新公式：1.25× 安全缓冲，强平价严格在含滑点止损线外侧；持仓后不改杠杆，用数量控可亏）"
        )
    else:
        lines = [
            f"三档综合加仓核算（按目标总可亏 15/30/50 USDT，{data.get('exchange')} {data.get('symbol')} {side_cn}，"
            f"入场 {_fp(data.get('entry'))}，止损 {_fp(data.get('stop'))}）",
            f"锁定安全杠杆：{locked}×（防爆仓新公式：1.25× 安全缓冲；持仓后不改杠杆，用数量控可亏）",
        ]

    for idx, p in enumerate(plan):
        t_idx = int(p.get("tier_index") or (idx + 1))
        cash = str(p["target_total_loss"])
        if want_idx is not None and t_idx != want_idx:
            continue
        if want_cash is not None and cash != want_cash:
            continue
        st = p["standalone"]
        stage_name = p.get("stage") or (TIER_NAMES[idx] if idx < len(TIER_NAMES) else f"第{t_idx}档")
        ord_cn = _TIER_ORDINAL_CN.get(t_idx, f"第{t_idx}档")
        if idx == 0:
            cap_str = f"累计上限{cash}U" if is_four else f"目标总可亏{cash}"
            if st.get("ok"):
                m_seg = f"，保证金约 {_fmt(st['margin'])} USDT" if include_margin else ""
                r_seg = f"；{st['rounding_note']}" if st.get("loss_deviation_warn") and st.get("rounding_note") else ""
                lines.append(
                    f"{ord_cn} {stage_name}（{cap_str}）：单开 {st['size_display']}{m_seg}，"
                    f"预估强平价 {_fp(st['estimated_liq_price'])}（强平距离为止损距离 {_fmt(st['liq_mult'])} 倍）{r_seg}"
                )
            elif st.get("below_min_size") or st.get("skip_recommended"):
                lines.append(f"{ord_cn} {stage_name}（{cap_str}）：不足最小下单张数，建议跳过")
            else:
                lines.append(f"{ord_cn} {stage_name}（{cap_str}）：未算出（{st.get('error')}）")
            continue

        prev_p = plan[idx - 1]
        prev_name = prev_p.get("stage") or f"第{idx}档"
        prev_cash = str(prev_p["target_total_loss"])
        inc = p.get("incremental_loss") or str(Decimal(cash) - Decimal(prev_cash))
        if is_four:
            head_label = f"{ord_cn} {stage_name}（累计上限{cash}U，较{prev_name}净增+{inc}U）"
        else:
            name_old = "第二档 加仓" if cash == "30" else "第三档 二次加仓"
            head_label = f"{name_old}（目标总可亏{cash}）"
        prior_cn = "前序未成交" if idx == 1 else "前序均未成交"
        if st.get("ok"):
            m_seg = f"，保证金约 {_fmt(st['margin'])} USDT" if include_margin else ""
            r_seg = f"；{st['rounding_note']}" if st.get("loss_deviation_warn") and st.get("rounding_note") else ""
            lines.append(
                f"{head_label} ① {prior_cn}：单开 {st['size_display']}{m_seg}，"
                f"预估强平价 {_fp(st['estimated_liq_price'])}（{_fmt(st['liq_mult'])} 倍）{r_seg}"
            )
        elif st.get("below_min_size") or st.get("skip_recommended"):
            lines.append(f"{head_label} ① {prior_cn}：不足最小下单张数，建议跳过")
        else:
            lines.append(f"{head_label} ① {prior_cn}：未算出（{st.get('error')}）")
        t = p.get("if_prior_filled") or {}
        prior_short = (
            f"若前序（累计上限{prev_cash}U）已成交" if is_four
            else ("若第一档（可亏15）已成交" if cash == "30" else "若前序已成交（累计可亏约30）")
        )
        if t.get("need_add"):
            m_add = f"（加仓保证金约 {_fmt(t['add_margin'])} USDT）" if include_margin else ""
            add_s = f"需要加仓，还需加 {t['add_size_display']}{m_add}（补足至累计上限{cash}U）"
        elif t.get("below_min_size"):
            add_s = "剩余额度不足最小下单张数，建议跳过本档加仓"
        else:
            add_s = f"已有仓可亏约 {_fmt(t.get('prior_loss'))} 已 ≥ {cash}，无需加仓"
        c = t.get("combined")
        if c:
            lines.append(
                f"  ② {prior_short}：{add_s}；合并仓 {c['size_display']}，均价 {_fp(c['avg_entry'])}，"
                f"按止损总可亏约 {_fmt(c['total_est_stop_loss'])} USDT，"
                f"预估强平价 {_fp(c['estimated_liq_price'])}（{_margin_note(c, include_margin=include_margin)}）"
            )
        else:
            lines.append(f"  ② {prior_short}：{add_s}")

    ex = data.get("existing_plan")
    if ex:
        lines.append(
            f"按实际已有仓核算：已有 {ex['existing_size_display']}，均价 {_fp(ex['existing_entry'])}，"
            f"按当前止损可亏约 {_fmt(ex['existing_loss_at_stop'])} USDT"
        )
        for t in ex["targets"]:
            cash = t["target_total_loss"]
            if want_cash is not None and cash != want_cash:
                continue
            c = t.get("combined")
            if t.get("need_add"):
                act = f"需加仓 {t['add_size_display']}"
            elif t.get("below_min_size"):
                act = "剩余额度不足最小下单量，不加仓"
            else:
                act = f"已有仓可亏已 ≥ {cash}，无需加仓"
            tail = (
                f"；合并仓 {c['size_display']}，均价 {_fp(c['avg_entry'])}，强平 {_fp(c['estimated_liq_price'])}（{_margin_note(c, include_margin=include_margin)}）"
                if c else ""
            )
            lines.append(f"  目标总可亏{cash}：{act}{tail}")

    if is_four:
        lines.append("风控纪律：只做确认/顺势加仓，浮亏扛单时不触发后两档（第一加仓、第二次重仓）。")
    if include_formula and data.get("formula"):
        if include_margin:
            lines.append("手动核算公式：" + "；".join(data["formula"]))
        else:
            lines.append("手动核算公式（简化）：按含费含滑点止损可亏反推数量，在 1.25× 防爆仓安全缓冲下取最高安全整数杠杆；合并均价 = 加权平均成本，预估强平价按实时阶梯 MMR 估算。")
    if include_margin:
        lines.append("估算，实时维持保证金档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    else:
        lines.append("估算，实时档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Cumulative isolated size table (4-tier timeframe presets or legacy 3-tier).")
    p.add_argument("--exchange", required=True, choices=["okx", "binance"])
    p.add_argument("--symbol", required=True)
    p.add_argument("--side", required=True, choices=["long", "short"])
    p.add_argument("--entry", required=True)
    p.add_argument("--stop", required=True)
    p.add_argument("--tf", default=None, help="周期：15m / 1h / 4h（传则启用四档累计上限）")
    p.add_argument("--profile", default=None, help="强制指定档位方案：15m_steady / 15m_high / 1h / 4h")
    p.add_argument("--score100", default=None, help="100分形态评分（15m 自适应选稳健/高质档用）")
    p.add_argument("--rr", default=None, help="具体盈亏比数值（15m 自适应选稳健/高质档用）")
    p.add_argument("--targets", default=None, help="自定义累计可亏档位（逗号分隔，如 10,20,35,50）")
    p.add_argument("--buffer-mult", default=None, help="防爆仓强平缓冲倍数（默认 1.25）")
    p.add_argument("--json", action="store_true")
    p.add_argument("--text", action="store_true", help="输出精简中文综合加仓核算")
    p.add_argument("--stage", default=None, help="配合 --text 只输出某一目标可亏档")
    p.add_argument("--tier-index", default=None, type=int, help="配合 --text 或 --scenario 指定第几档（1..4）")
    p.add_argument("--existing-qty", default=None, help="已有持仓数量（欧易张数/币安币数）")
    p.add_argument("--existing-entry", default=None, help="已有持仓均价（缺省用 --entry）")
    p.add_argument("--scenario", default=None, help="T-57b/T-79 两情况核算：目标累计可亏（如 20/30/50/70/90/110）")
    p.add_argument("--prior-size", default=None, help="前序累计计划数量（张/币）")
    p.add_argument("--prior-avg", default=None, help="前序累计均价")
    p.add_argument("--prior-basis", default=None, help="前序基准说明")
    p.add_argument("--locked", default=None, help="沿用的锁定杠杆")
    p.add_argument("--p1", default=None, help="第一档参考价（前序无记录时估算用）")
    p.add_argument("--tight-stop", default=None, help="收紧保护止损参考（只紧不松）")
    p.add_argument("--existing-margin", default=None, help="已有持仓逐仓保证金（缺省按锁定杠杆估算）")
    args = p.parse_args()

    if args.exchange == "okx":
        market = ns["fetch_okx"](args.symbol)
    else:
        market = ns["fetch_binance"](args.symbol, fallback_price=Decimal(args.entry))

    buf_mult = Decimal(str(args.buffer_mult)) if args.buffer_mult not in (None, "") else DEFAULT_BUFFER_MULT
    ass = ns["Assumptions"](
        taker_fee_rate=ns["DEFAULT_TAKER"][args.exchange],
        slippage_bps=ns["DEFAULT_SLIPPAGE_BPS"],
        funding_settlements=0,
        funding_rate_abs=market.funding_rate_abs,
        extra_headroom_usdt=ns["DEFAULT_EXTRA_HEADROOM"],
        buffer_mult=buf_mult,
    )

    tier_profile = None
    if args.targets:
        custom_targets = [x.strip() for x in str(args.targets).split(",") if x.strip()]
        names = list(TIER_NAMES[:len(custom_targets)]) if len(custom_targets) == 4 else [f"第{i+1}档" for i in range(len(custom_targets))]
        stage_specs = list(zip(names, custom_targets))
        tier_profile = {
            "key": "custom",
            "tf": normalize_tf(args.tf) or "custom",
            "label": f"自定义四档({'/'.join(custom_targets)})" if len(custom_targets) == 4 else f"自定义({'/'.join(custom_targets)})",
            "targets": custom_targets,
            "names": names,
            "basis": "自定义累计可亏档位",
            "is_four_tier": len(custom_targets) == 4,
        }
    else:
        tier_profile = resolve_tier_profile(tf=args.tf, score100=args.score100, rr=args.rr, profile=args.profile)
        if tier_profile:
            stage_specs = list(zip(tier_profile["names"], tier_profile["targets"]))
        else:
            stage_specs = list(LEGACY_STAGES)

    rows = []
    for name, cash in stage_specs:
        try:
            res = ns["compute"](
                market, args.side, Decimal(args.entry), Decimal(args.stop), Decimal(cash), ass
            )
            rows.append({
                "stage": name,
                "cash_loss": cash,
                "ok": True,
                "base_qty": res.base_qty,
                "mmr": res.mmr,
                "tier": res.tier,
                "size": res.size,
                "size_unit": res.size_unit,
                "okx_contracts": res.okx_contracts,
                "leverage": res.leverage,
                "initial_margin": res.initial_margin,
                "notional_entry": res.notional_entry,
                "estimated_liq_price": res.estimated_liq_price,
                "liq_vs_stop_distance": res.liq_vs_stop_distance,
                "estimated_stop_loss_usdt": res.estimated_stop_loss_usdt,
                "warnings": res.warnings,
            })
        except Exception as e:
            rows.append({"stage": name, "cash_loss": cash, "ok": False, "error": str(e), "code": getattr(e, "code", None)})

    out = {
        "fetched_at_bj": market.fetched_at_bj,
        "exchange": args.exchange,
        "symbol": market.instrument.symbol,
        "side": args.side,
        "entry": args.entry,
        "stop": args.stop,
        "last_price": str(market.last_price),
        "sources": market.sources,
        "stages": rows,
        "tier_profile": tier_profile,
        "buffer_mult": str(buf_mult),
        "max_cumulative_loss": stage_specs[-1][1] if stage_specs else None,
        "sum_if_all_stopped": stage_specs[-1][1] if tier_profile else "95",
        "locked_leverage": _locked_leverage(rows),
        "leverage_rule": "按防爆仓新公式（1.25× 安全缓冲、真实阶梯 MMR、双边费率与滑点）从最高整数杠杆向下求解最高安全整数杠杆；持仓后不改杠杆，按累计总可亏上限控数量；只做确认/顺势加仓，浮亏扛单时不触发后两档。只通知不下单。",
        "note": (
            f"T-79：{tier_profile['label']} 按累计总可亏上限核算，最高安全整数杠杆 1.25× 缓冲。估算以下单预览为准。"
            if tier_profile else
            "T-57：15/30/50 为目标总可亏（综合加仓核算见 cumulative_plan），最高安全整数杠杆 1.25× 缓冲。未读账户权益。估算以下单预览为准。"
        ),
    }
    enrich_locked_and_combined(out, market, args.side, args.entry, args.stop, ass.taker_fee_rate)
    existing = None
    if args.existing_qty is not None:
        existing = {"qty": args.existing_qty, "entry": args.existing_entry, "margin": args.existing_margin}
    build_cumulative_plan(out, market, args.side, args.entry, args.stop, ass, existing=existing)

    if args.scenario:
        prior = None
        if args.prior_size is not None and args.prior_avg is not None:
            prior = {"size": args.prior_size, "avg": args.prior_avg, "basis": args.prior_basis}
        sp = scenario_plan(
            market, args.exchange, args.side, args.scenario, args.entry, args.stop,
            prior=prior, locked=args.locked or out.get("locked_leverage"), p1=args.p1,
            tight_stop=args.tight_stop, tier_profile=tier_profile, tier_index=args.tier_index,
        )
        if args.text:
            print(format_scenario_text(sp, args.exchange, market.instrument.symbol))
        else:
            print(json.dumps(sp, ensure_ascii=False, indent=2, default=str))
        return
    if args.text:
        print(format_cumulative_text(out, stage_cash=args.stage, tier_index=args.tier_index))
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


# --------------------------------------------------------------------------- T-57b / T-79 scenario
def _assumptions(market, exchange, buffer_mult=DEFAULT_BUFFER_MULT):
    return ns["Assumptions"](
        taker_fee_rate=ns["DEFAULT_TAKER"][exchange],
        slippage_bps=ns["DEFAULT_SLIPPAGE_BPS"],
        funding_settlements=0,
        funding_rate_abs=market.funding_rate_abs,
        extra_headroom_usdt=ns["DEFAULT_EXTRA_HEADROOM"],
        buffer_mult=buffer_mult,
    )


def _single(market, side, price, stop, cash, ass, locked=None):
    """Standalone position for target total loss `cash`, opened at `price`, stop `stop`."""
    inst = market.instrument
    try:
        res = ns["compute"](market, side, Decimal(str(price)), Decimal(str(stop)), Decimal(str(cash)), ass)
    except Exception as e:
        err = str(e)
        is_below = ("BELOW_MIN_SIZE" in err) or ("不足最小下单" in err) or ("小于最小下单" in err)
        d = {"ok": False, "error": err, "price": str(price), "stop": str(stop)}
        if is_below:
            d.update(_rounding_loss_meta(cash, 0, below_min_size=True))
        return d
    size = Decimal(str(res.size)); base = Decimal(str(res.base_qty))
    safe = Decimal(str(res.leverage))
    lev = Decimal(str(locked)) if locked not in (None, "") else safe
    lev_note = None
    if locked not in (None, "") and lev > safe:
        lev_note = f"沿用锁定 {lev}× 高于本价位最高安全杠杆 {safe}×，按安全 {safe}× 计"
        lev = safe
    m = Decimal(str(res.notional_entry)) / lev
    v = _position_view(market, side, size, Decimal(str(price)), m, Decimal(str(stop)), ass.taker_fee_rate)
    rmeta = _rounding_loss_meta(cash, res.estimated_stop_loss_usdt, below_min_size=False)
    return {"ok": True, "price": str(price), "stop": str(stop), "size": str(size), "base_qty": str(base),
            "size_display": _size_display(inst, size, base), "safe_leverage": str(safe), "leverage": str(lev),
            "leverage_note": lev_note, "margin": str(m), "estimated_liq_price": v["estimated_liq_price"],
            "liq_mult": v["liq_mult"], "need_add_margin": v["need_add_margin"],
            "suggested_add_margin": v["suggested_add_margin"], "est_stop_loss": res.estimated_stop_loss_usdt, **rmeta}


def _topup(market, side, price, stop, cash, ass, locked, prior_size, prior_avg):
    """Existing prior_size (exchange units) at avg prior_avg; top up at `price` to target total loss."""
    inst = market.instrument
    price = Decimal(str(price)); stop = Decimal(str(stop)); fee = ass.taker_fee_rate
    cpu = _coin_per_unit(inst)
    stress = ns["stress_price"](side, stop, ass.slippage_bps, inst.tick_sz)
    pb_new = _per_base(side, price, stop, stress, ass)
    prior_size = Decimal(str(prior_size)); prior_avg = Decimal(str(prior_avg))
    pb_prior = _per_base(side, prior_avg, stop, stress, ass)
    prior_base = prior_size * cpu
    prior_loss = prior_base * pb_prior if pb_prior > 0 else Decimal(0)
    remaining = Decimal(str(cash)) - prior_loss
    res = {"price": str(price), "stop": str(stop), "prior_size": str(prior_size),
           "prior_size_display": _size_display(inst, prior_size, prior_base), "prior_avg": str(prior_avg),
           "prior_loss": str(prior_loss), "remaining_loss": str(remaining), "target_total_loss": str(cash)}
    if remaining <= 0:
        add = Decimal(0); res["need_add"] = False
    else:
        add = _floor_size_for_budget(inst, remaining, pb_new)
        res["need_add"] = add > 0
        if add == 0:
            res["below_min_size"] = True
    add_base = add * cpu
    lev = Decimal(str(locked)) if locked not in (None, "") else Decimal(1)
    res.update(add_size=str(add), add_size_display=_size_display(inst, add, add_base),
               add_margin=str(add_base * price / lev), leverage=str(lev))
    tot = prior_size + add
    avg = (prior_base * prior_avg + add_base * price) / (tot * cpu)
    margin = prior_base * prior_avg / lev + add_base * price / lev
    v = _position_view(market, side, tot, avg, margin, stop, fee)
    tot_loss = prior_loss + add_base * pb_new
    v["total_est_stop_loss"] = str(tot_loss)
    if res.get("need_add"):
        v.update(_rounding_loss_meta(cash, tot_loss, below_min_size=False))
    elif res.get("below_min_size"):
        res["skip_recommended"] = True
        res["rounding_note"] = "剩余额度不足最小下单张数，建议跳过本档加仓"
    res["combined"] = v
    return res


def scenario_plan(market, exchange, side, stage_cash, price, stop, *, prior=None, locked=None,
                  p1=None, tight_stop=None, tier_profile=None, tier_index=None):
    """Two-scenario sizing at the real trigger price of an add-on stage (supports 4-tier & legacy 3-tier).

    prior: {"size":..., "avg":..., "basis":...} recorded earlier-stage planned position, or None.
    p1: stage-1 reference price, used to size prior stage when no record exists (fallback).
    """
    ass = _assumptions(market, exchange)
    stage_cash = str(stage_cash)
    tier_name = None
    prev_cash_fallback = None
    inc_loss = None
    if isinstance(tier_profile, dict) and tier_profile.get("targets"):
        targets = [str(t) for t in tier_profile["targets"]]
        names = list(tier_profile.get("names") or TIER_NAMES)
        t_idx = int(tier_index) if tier_index not in (None, "") else None
        if t_idx is None:
            if stage_cash in targets:
                t_idx = targets.index(stage_cash) + 1
            elif stage_cash in _LEGACY_CASH_TO_TIER:
                t_idx = _LEGACY_CASH_TO_TIER[stage_cash]
                stage_cash = targets[t_idx - 1]
        elif 1 <= t_idx <= len(targets):
            stage_cash = targets[t_idx - 1]
        if t_idx and 1 <= t_idx <= len(targets):
            tier_name = names[t_idx - 1] if (t_idx - 1) < len(names) else f"第{t_idx}档"
            if t_idx >= 2:
                prev_cash_fallback = targets[t_idx - 2]
                inc_loss = str(Decimal(stage_cash) - Decimal(prev_cash_fallback))
    out = {
        "stage_cash": stage_cash,
        "tier_index": tier_index,
        "tier_name": tier_name,
        "incremental_loss": inc_loss,
        "tier_profile": tier_profile,
        "price": str(price),
        "stop": str(stop),
        "side": side,
        "buffer_mult": str(DEFAULT_BUFFER_MULT),
    }
    basis_note = None
    if prior is None or prior.get("size") in (None, ""):
        base_p = p1 if p1 not in (None, "") else price
        if prev_cash_fallback is not None:
            s_prev = _single(market, side, base_p, stop, prev_cash_fallback, ass, locked)
            if s_prev.get("ok"):
                prior = {"size": s_prev["size"], "avg": str(base_p), "locked": s_prev["leverage"]}
                basis_note = (f"前序无记录，按{'第一档参考价 P1' if p1 not in (None, '') else '本次价'} "
                              f"{_fp(base_p)} 估算前序累计上限 {prev_cash_fallback}U 的计划数量")
        elif stage_cash == "30":
            s1 = _single(market, side, base_p, stop, "15", ass, locked)
            if s1.get("ok"):
                prior = {"size": s1["size"], "avg": str(base_p), "locked": s1["leverage"]}
                basis_note = (f"第一档无记录，按{'第一档参考价 P1' if p1 not in (None, '') else '本次价'} "
                              f"{_fp(base_p)} 估算第一档计划数量")
        else:
            s2 = _single(market, side, base_p, stop, "30", ass, locked)
            if s2.get("ok"):
                prior = {"size": s2["size"], "avg": str(base_p), "locked": s2["leverage"]}
                basis_note = f"前序无记录，按参考价 {_fp(base_p)} 单开目标总可亏30的计划数量估算已有仓"
    if locked in (None, "") and prior and prior.get("locked"):
        locked = prior.get("locked")
    if locked in (None, ""):
        s = _single(market, side, price, stop, stage_cash, ass)
        locked = s.get("leverage") if s.get("ok") else None
    out["locked_leverage"] = str(locked) if locked not in (None, "") else None

    def block(stp):
        b = {"stop": str(stp), "case2_not_entered": _single(market, side, price, stp, stage_cash, ass, locked)}
        if prior and prior.get("size") not in (None, ""):
            b["case1_entered"] = _topup(market, side, price, stp, stage_cash, ass, locked,
                                       prior["size"], prior["avg"])
        return b

    out["official"] = block(stop)
    out["prior"] = prior
    out["prior_basis_note"] = basis_note or (prior or {}).get("basis")
    if tight_stop not in (None, ""):
        ts = Decimal(str(tight_stop)); off = Decimal(str(stop)); px = Decimal(str(price))
        valid = (ts < off and ts > px) if side == "short" else (ts > off and ts < px)
        out["tight_stop"] = str(ts)
        out["tight_valid"] = bool(valid)
        if valid:
            out["tight"] = block(ts)
    return out


def _liq_line(v, include_margin=True):
    if not v:
        return ""
    if v.get("liq_before_stop"):
        s = "止损已不在均价亏损方向外侧"
    else:
        s = f"强平距离为止损距离 {_fmt(v.get('liq_mult'))} 倍"
    if not include_margin:
        if v.get("need_add_margin"):
            return s + "，强平缓冲不足（不足 1.25× 安全缓冲），建议缩减本档数量或先补足逐仓资金，禁止硬扛，请注意强平风险"
        return s
    if v.get("need_add_margin"):
        return s + f"，需追加逐仓保证金约 {_fmt(v.get('suggested_add_margin'))} USDT"
    return s + "，不需追加逐仓保证金"


def _scenario_block_text(b, stage_cash, side, price, label_stop, include_margin=False):
    lines = []
    c2 = b.get("case2_not_entered") or {}
    c1 = b.get("case1_entered")
    stop = b.get("stop")
    if c1:
        h = (f"情况一（前面已入场）：已有 {c1['prior_size_display']}，均价 {_fp(c1['prior_avg'])}，"
             f"按{label_stop} {_fp(stop)} 可亏约 {_fmt(c1['prior_loss'])} USDT；")
        if c1.get("need_add"):
            m_add = f"（加仓保证金约 {_fmt(c1['add_margin'])} USDT）" if include_margin else ""
            h += f"需要加仓，按本次价 {_fp(price)} 还需加 {c1['add_size_display']}{m_add}，把总可亏补足到累计上限 {stage_cash} USDT"
        elif c1.get("below_min_size"):
            h += "剩余额度不足最小下单张数，建议跳过本档加仓"
        else:
            h += f"已有仓可亏已 ≥ {stage_cash} USDT，无需加仓"
        lines.append(h)
        c = c1.get("combined")
        if c:
            lines.append(
                f"  合并总仓：{c['size_display']}，合并均价 {_fp(c['avg_entry'])}，"
                f"按{label_stop}总可亏约 {_fmt(c['total_est_stop_loss'])} USDT，"
                f"预估强平价 {_fp(c['estimated_liq_price'])}（{_liq_line(c, include_margin=include_margin)}）"
            )
    if c2.get("ok"):
        m_c2 = f"，保证金约 {_fmt(c2['margin'])} USDT" if include_margin else ""
        note = f"（{c2['leverage_note']}）" if c2.get("leverage_note") else ""
        r_seg = f"；{c2['rounding_note']}" if c2.get("loss_deviation_warn") and c2.get("rounding_note") else ""
        lines.append(
            f"情况二（前面未入场，本次首次单开）：按本次价 {_fp(price)} 单开 {c2['size_display']}，"
            f"杠杆 {c2['leverage']}×{note}{m_c2}，"
            f"按{label_stop}可亏约 {_fmt(c2['est_stop_loss'])} USDT，"
            f"预估强平价 {_fp(c2['estimated_liq_price'])}（{_liq_line(c2, include_margin=include_margin)}）{r_seg}"
        )
    elif c2.get("below_min_size") or c2.get("skip_recommended"):
        lines.append("情况二（前面未入场）：不足最小下单张数，建议跳过")
    else:
        lines.append(f"情况二（前面未入场）：未算出（{c2.get('error')}）")
    return lines


def format_scenario_text(sp, exchange=None, symbol=None, include_margin=False):
    stage_cash = str(sp["stage_cash"])
    side = sp.get("side") or "short"
    side_cn = "做多" if side == "long" else "做空"
    price = sp["price"]
    prof = sp.get("tier_profile") if isinstance(sp.get("tier_profile"), dict) else None
    t_idx = sp.get("tier_index")
    t_name = sp.get("tier_name")
    inc = sp.get("incremental_loss")

    if prof and t_name:
        ord_cn = _TIER_ORDINAL_CN.get(int(t_idx), f"第{t_idx}档") if t_idx else ""
        inc_str = f"，净增+{inc}U" if inc else ""
        stage_title = f"{ord_cn} {t_name}（{prof['label']}，累计上限{stage_cash}U{inc_str}）".strip()
    else:
        stage_title = "第二档 加仓（目标总可亏30）" if stage_cash == "30" else f"第三档 二次加仓（目标总可亏{stage_cash}）"

    head = f"仓位核算 · {stage_title}"
    if exchange or symbol:
        head += f"（{exchange or ''} {symbol or ''} {side_cn}，本次触发参考价 {_fp(price)}）"
    lines = [
        head,
        f"最高安全整数杠杆（锁定）：{sp.get('locked_leverage') or '—'}×（防爆仓新公式：1.25× 安全缓冲；持仓后不改杠杆，用数量控可亏）",
    ]
    if prof and prof.get("basis"):
        lines.append(f"档位方案：{prof['label']}（依据：{prof['basis']}）")
    if sp.get("prior_basis_note"):
        lines.append(f"已有仓基准：{sp['prior_basis_note']}")
    lines.append(f"【按官方止损 {_fp(sp['stop'])}】")
    lines += _scenario_block_text(sp["official"], stage_cash, side, price, "官方止损", include_margin=include_margin)

    is_tight_eligible = (t_idx in (3, 4)) if t_idx else (stage_cash == "50")
    if is_tight_eligible:
        if sp.get("tight"):
            lines.append(f"【收紧保护止损参考（只紧不松）{_fp(sp['tight_stop'])}】")
            lines += _scenario_block_text(sp["tight"], stage_cash, side, price, "收紧止损", include_margin=include_margin)
            c1 = sp["tight"].get("case1_entered") or {}
            c = c1.get("combined")
            if c:
                lines.append(f"  合并成本保本线参考：{_fp(c['avg_entry'])}（合并均价）")
            lines.append("  收紧止损仅作保护参考，绝不放宽于官方止损，只通知不下单。")
        elif sp.get("tight_stop") is not None:
            lines.append(f"收紧保护止损参考 {_fp(sp['tight_stop'])} 未比官方止损更紧或不在本次价的止损侧，不采用。")
        else:
            lines.append("收紧保护止损参考：缺回攻段高低点数据，不附。")

    lines.append("风控纪律：只做确认/顺势加仓，浮亏扛单时不触发后两档（第一加仓、第二次重仓）。逐仓同向合并持仓不拆分布止损，统一守同一止损线以锁死累计总可亏上限。")
    if include_margin:
        lines.append("估算，实时维持保证金档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    else:
        lines.append("估算，实时档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
