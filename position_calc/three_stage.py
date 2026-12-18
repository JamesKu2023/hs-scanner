#!/usr/bin/env python3
"""Print three-stage (15/30/50) isolated size table for one entry/stop.

T-57 (三栋 t546u): 三档改为按「目标总可亏 15 / 30 / 50 USDT」综合加仓核算：
- 第一档：目标总可亏 15U，单开数量、锁定安全杠杆、保证金、预估强平价。
- 第二档：目标总可亏 30U。①前序未成交的单开数量；②第一档已成交时，是否需要加仓、还需加多少
  （把总可亏补足到 30U；已有仓按当前止损的可亏 ≥ 30U 则无需加仓），合并仓预估强平价、倍数、是否需追加逐仓保证金。
- 第三档：目标总可亏 50U，同上（前序累计到 30U 时补足到 50U）。
- --existing-qty / --existing-entry：按真实已有持仓做综合加仓核算（另可 --existing-margin）。
只读公开合约规格，只核算、不下单。
"""
from __future__ import annotations
import argparse, json, runpy
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

ns = runpy.run_path(str(Path(__file__).resolve().parent / "calc.py"))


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

MIN_LIQ_MULT = Decimal("2")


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
    """T-51: per-stage view at the locked leverage, plus cumulative combined position check.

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
        cum_qty = Decimal(0); cum_notional = Decimal(0); cum_size = Decimal(0)
        combined = []
        names = {"15": "轻仓后", "30": "加仓后", "35": "分支B右肩反攻失败二仓后", "20": "分支B四仓后", "50": "三笔合并后"}
        for r in out.get("stages") or []:
            if not r.get("ok"):
                continue
            bq = Decimal(str(r["base_qty"]))
            notional = Decimal(str(r["notional_entry"]))
            mmr = Decimal(str(r["mmr"]))
            tier_cum = Decimal("0")
            try:
                t = next((t for t in market.tiers if t.tier == r.get("tier")), None)
                if t is not None:
                    tier_cum = t.cum_fast
            except Exception:
                pass
            m = notional / locked
            liq = _liq(ex, side, bq, entry, m, mmr, fee, tier_cum)
            ld = (liq - entry) if side == "short" else (entry - liq)
            r["margin_at_locked"] = str(m)
            r["liq_at_locked"] = str(liq)
            r["liq_distance_pct_at_locked"] = str(ld / entry * 100)
            r["liq_mult_at_locked"] = str(ld / sd)
            if ex == "okx":
                r["size_display"] = f"{r['size']} 张（{bq.normalize():f} 币）"
            else:
                r["size_display"] = f"{r['size']} 币"
            cum_qty += bq; cum_notional += notional; cum_size += Decimal(str(r["size"]))
            cm = cum_notional / locked
            try:
                ct = _tier_for(market, cum_size, cum_notional)
                cmmr, ccum = ct.mmr, ct.cum_fast
            except Exception:
                cmmr, ccum = mmr, tier_cum
            cliq = _liq(ex, side, cum_qty, entry, cm, cmmr, fee, ccum)
            cld = (cliq - entry) if side == "short" else (entry - cliq)
            mult = cld / sd
            add = Decimal(0)
            need = mult < MIN_LIQ_MULT
            if need:
                target = entry + MIN_LIQ_MULT * sd if side == "short" else entry - MIN_LIQ_MULT * sd
                if target > 0:
                    add = max(Decimal(0), _margin_for_liq(ex, side, cum_qty, entry, target, cmmr, fee, ccum) - cm)
            combined.append({
                "after_stage": r["stage"],
                "label": names.get(str(r["cash_loss"]), r["stage"] + "后"),
                "cum_size": str(cum_size),
                "cum_base_qty": str(cum_qty),
                "cum_margin": str(cm),
                "estimated_liq_price": str(cliq),
                "liq_mult": str(mult),
                "need_add_margin": bool(need),
                "suggested_add_margin": str(add),
                "mmr": str(cmmr),
            })
        out["combined"] = combined
        out["combined_note"] = "合并仓按前序各档均已在同一入场价成交、锁定杠杆不变估算；实际以成交均价和下单预览为准。"
    except Exception as e:  # never break sizing output
        out["combined_error"] = f"{type(e).__name__}: {e}"
    return out

STAGES = [("轻仓", "15"), ("加仓", "30"), ("二次加仓", "50")]


# --------------------------------------------------------------------------- T-57
def _per_base(side, open_price, stop, stop_stress, ass):
    """Loss per 1 base coin if stopped: price move to stress + entry fee + exit fee + funding reserve.
    Same components as calc.compute (not modified)."""
    move = (stop_stress - open_price) if side == "short" else (open_price - stop_stress)
    fee = ass.taker_fee_rate
    fund = ass.funding_rate_abs * Decimal(ass.funding_settlements) * max(open_price, stop_stress)
    return move + fee * open_price + fee * stop_stress + fund


def _coin_per_unit(inst):
    return inst.ct_val * inst.ct_mult if inst.exchange == "okx" else Decimal(1)


def _size_display(inst, size, base):
    if inst.exchange == "okx":
        return f"{size.normalize():f} 张（{base.normalize():f} 币）"
    return f"{size.normalize():f} 币"


def _floor_size_for_budget(inst, budget, per_base):
    """Largest lot-aligned size whose stop loss <= budget (floor, never round up)."""
    if budget <= 0 or per_base <= 0:
        return Decimal(0)
    cpu = _coin_per_unit(inst)
    size = ns["floor_step"](budget / per_base / cpu, inst.lot_sz)
    for _ in range(8):
        if size <= 0:
            return Decimal(0)
        if size * cpu * per_base <= budget:
            break
        size -= inst.lot_sz
    if size < inst.min_sz:
        return Decimal(0)
    return size


def _position_view(market, side, total_size, avg_entry, margin, stop, fee):
    """Liquidation view of a (combined) position."""
    inst = market.instrument
    ex = inst.exchange
    base = total_size * _coin_per_unit(inst)
    try:
        t = _tier_for(market, total_size, base * avg_entry)
        mmr, cum = t.mmr, t.cum_fast
    except Exception:
        mmr, cum = market.tiers[0].mmr, market.tiers[0].cum_fast
    liq = _liq(ex, side, base, avg_entry, margin, mmr, fee, cum)
    sd = (stop - avg_entry) if side == "short" else (avg_entry - stop)
    ld = (liq - avg_entry) if side == "short" else (avg_entry - liq)
    mult = (ld / sd) if sd > 0 else None
    need = (mult is None) or (mult < MIN_LIQ_MULT) or (side == "long" and liq <= 0)
    add = Decimal(0)
    if need and sd > 0:
        target = avg_entry + MIN_LIQ_MULT * sd if side == "short" else avg_entry - MIN_LIQ_MULT * sd
        if target > 0:
            add = max(Decimal(0), _margin_for_liq(ex, side, base, avg_entry, target, mmr, fee, cum) - margin)
    return {
        "size": str(total_size), "base_qty": str(base), "size_display": _size_display(inst, total_size, base),
        "avg_entry": str(avg_entry), "margin": str(margin), "estimated_liq_price": str(liq),
        "stop_distance": str(sd), "liq_mult": (str(mult) if mult is not None else None),
        "liq_before_stop": bool(sd <= 0),
        "need_add_margin": bool(need), "suggested_add_margin": str(add), "mmr": str(mmr),
    }


def build_cumulative_plan(out, market, side, entry, stop, ass, existing=None):
    """T-57 cumulative target-loss plan. Never raises: on error sets out["cumulative_error"]."""
    try:
        inst = market.instrument
        entry = Decimal(str(entry)); stop = Decimal(str(stop)); fee = ass.taker_fee_rate
        locked_s = out.get("locked_leverage")
        stop_stress = ns["stress_price"](side, stop, ass.slippage_bps, inst.tick_sz)
        pb_new = _per_base(side, entry, stop, stop_stress, ass)
        cpu = _coin_per_unit(inst)
        rows = {str(r.get("cash_loss")): r for r in out.get("stages") or []}
        locked = Decimal(str(locked_s)) if locked_s else None

        def standalone(cash):
            r = rows.get(cash) or {}
            if not r.get("ok"):
                return {"ok": False, "error": r.get("error") or "未算出"}
            size = Decimal(str(r["size"])); base = Decimal(str(r["base_qty"]))
            notional = Decimal(str(r["notional_entry"]))
            lev = locked if locked else Decimal(str(r["leverage"]))
            m = notional / lev
            v = _position_view(market, side, size, entry, m, stop, fee)
            return {"ok": True, "size": str(size), "base_qty": str(base),
                    "size_display": _size_display(inst, size, base), "margin": str(m),
                    "estimated_liq_price": v["estimated_liq_price"], "liq_mult": v["liq_mult"],
                    "est_stop_loss": str(base * pb_new), "leverage": str(lev)}

        def topped(target_cash, prior_size, prior_entry, prior_margin, prior_label):
            """Top up an existing position so total stop loss reaches target_cash."""
            pb_prior = _per_base(side, prior_entry, stop, stop_stress, ass)
            prior_base = prior_size * cpu
            prior_loss = prior_base * pb_prior
            target = Decimal(target_cash)
            remaining = target - prior_loss
            res = {"prior_label": prior_label, "prior_size": str(prior_size),
                   "prior_size_display": _size_display(inst, prior_size, prior_base),
                   "prior_entry": str(prior_entry), "prior_loss": str(prior_loss),
                   "target_total_loss": target_cash, "remaining_loss": str(remaining)}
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
        s1 = standalone("15")
        plan.append({"stage": "轻仓", "target_total_loss": "15", "standalone": s1})
        # stage 2 prior: stage-1 standalone (assumed filled at planned entry)
        p1_size = Decimal(s1["size"]) if s1.get("ok") else Decimal(0)
        for cash, name, prior_cash, prior_label in (
            ("30", "加仓", "15", "第一档（目标总可亏15）已按计划入场价成交"),
            ("50", "二次加仓", "30", "前序累计到目标总可亏30（第一档＋第二档加仓）"),
        ):
            if cash == "30":
                prior_size = p1_size
            else:
                # cumulative after stage 2 top-up (or stage-2 standalone if stage 1 not filled)
                prev = plan[-1]["if_prior_filled"]
                if prev.get("combined"):
                    prior_size = Decimal(prev["combined"]["size"])
                else:
                    st = standalone("30")
                    prior_size = Decimal(st["size"]) if st.get("ok") else Decimal(0)
            plan.append({"stage": name, "target_total_loss": cash, "standalone": standalone(cash),
                         "if_prior_filled": topped(cash, prior_size, entry, None, prior_label)})
        out["cumulative_plan"] = plan
        out["sizing_basis"] = "T-57 目标总可亏"
        out["per_base_loss_new"] = str(pb_new)
        out["stop_stress"] = str(stop_stress)

        if existing is not None:
            ex_size = Decimal(str(existing["qty"]))
            ex_entry = Decimal(str(existing["entry"])) if existing.get("entry") not in (None, "") else entry
            ex_margin = Decimal(str(existing["margin"])) if existing.get("margin") not in (None, "") else None
            exres = {"qty": str(ex_size), "entry": str(ex_entry),
                     "margin": (str(ex_margin) if ex_margin is not None else None), "targets": []}
            for cash in ("15", "30", "50"):
                exres["targets"].append(topped(cash, ex_size, ex_entry, ex_margin,
                                               "真实已有持仓"))
            out["existing_plan"] = exres

        unit = "张" if inst.exchange == "okx" else "币"
        face = f"，1 张 = {cpu.normalize():f} 币" if inst.exchange == "okx" else ""
        out["manual_formula"] = [
            f"① 每币止损亏损 u = |止损压力价 − 开仓价| + 开仓价×费率 + 止损压力价×费率（止损压力价≈止损价向不利方向加 0.05% 滑点）",
            f"② 单开数量(币) = 目标总可亏 ÷ u，向下取整到最小下单量{face}" + ("；张数 = 币数 ÷ 面值" if inst.exchange == "okx" else ""),
            "③ 已有仓按当前止损可亏 L = 已有币数 × u(按已有仓开仓价)；还需补 Δ = 目标总可亏 − L；Δ ≤ 0 → 无需加仓",
            "④ 需加仓币数 = Δ ÷ u(按本次加仓价)，向下取整",
            "⑤ 合并均价 = (已有币数×已有开仓价 + 加仓币数×加仓价) ÷ 合并币数；保证金 ≈ 名义 ÷ 锁定杠杆",
            "⑥ 预估强平价（逐仓）：" + ("欧易 空=(保证金+币数×均价)÷[币数×(维持保证金率+费率+1)]，多=(保证金−币数×均价)÷[币数×(维持保证金率+费率−1)]"
                                   if inst.exchange == "okx" else
                                   "币安 空=(保证金+币数×均价+速算额)÷[币数×(维持保证金率+1)]，多=(币数×均价−保证金−速算额)÷[币数×(1−维持保证金率)]"),
            "⑦ 强平距离倍数 = |强平价 − 均价| ÷ |止损 − 均价|，须 ≥ 2；不足则追加逐仓保证金",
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
            return base + "，强平距离不足止损距离 2 倍，请注意强平风险"
        return base
    if v.get("need_add_margin"):
        return base + f"，需追加逐仓保证金约 {_fmt(v.get('suggested_add_margin'))} USDT"
    return base + "，不需追加逐仓保证金"


def format_cumulative_text(data, stage_cash=None, include_formula=True, include_margin=True):
    """Compact Chinese text of the T-57 plan. stage_cash None -> all three stages."""
    plan = data.get("cumulative_plan") or []
    if not plan:
        raise ValueError(data.get("cumulative_error") or "无综合加仓核算")
    locked = data.get("locked_leverage") or "—"
    side_cn = "做多" if data.get("side") == "long" else "做空"
    lines = [f"三档综合加仓核算（按目标总可亏 15/30/50 USDT，{data.get('exchange')} {data.get('symbol')} {side_cn}，"
             f"入场 {_fp(data.get('entry'))}，止损 {_fp(data.get('stop'))}）",
             f"锁定安全杠杆：{locked}×（强平距离≥2倍止损距离；持仓后不改杠杆，用数量控可亏）"]
    want = None if stage_cash is None else str(stage_cash)
    for p in plan:
        cash = str(p["target_total_loss"])
        if want is not None and cash != want:
            continue
        st = p["standalone"]
        if cash == "15":
            if st.get("ok"):
                m_seg = f"，保证金约 {_fmt(st['margin'])} USDT" if include_margin else ""
                lines.append(f"第一档 轻仓（目标总可亏15）：单开 {st['size_display']}{m_seg}，"
                             f"预估强平价 {_fp(st['estimated_liq_price'])}（强平距离为止损距离 {_fmt(st['liq_mult'])} 倍）")
            else:
                lines.append(f"第一档 轻仓（目标总可亏15）：未算出（{st.get('error')}）")
            continue
        name = "第二档 加仓" if cash == "30" else "第三档 二次加仓"
        prior_cn = "前序未成交" if cash == "30" else "前序均未成交"
        if st.get("ok"):
            m_seg = f"，保证金约 {_fmt(st['margin'])} USDT" if include_margin else ""
            lines.append(f"{name}（目标总可亏{cash}）① {prior_cn}：单开 {st['size_display']}{m_seg}，"
                         f"预估强平价 {_fp(st['estimated_liq_price'])}（{_fmt(st['liq_mult'])} 倍）")
        else:
            lines.append(f"{name}（目标总可亏{cash}）① {prior_cn}：未算出（{st.get('error')}）")
        t = p.get("if_prior_filled") or {}
        prior_short = "若第一档（可亏15）已成交" if cash == "30" else "若前序已成交（累计可亏约30）"
        head = (f"  ② {prior_short}：已有 {t.get('prior_size_display')}，按当前止损可亏约 {_fmt(t.get('prior_loss'))} USDT；")
        if t.get("need_add"):
            head += f"需要加仓，还需加 {t.get('add_size_display')}，把总可亏补足到 {cash} USDT"
            if include_margin and t.get("add_margin"):
                head += f"（加仓保证金约 {_fmt(t.get('add_margin'))} USDT）"
        elif t.get("below_min_size"):
            head += f"剩余额度不足最小下单量，不加仓"
        else:
            head += f"已有仓可亏已 ≥ {cash} USDT，无需加仓"
        lines.append(head)
        c = t.get("combined")
        if c:
            cm_seg = f"，保证金约 {_fmt(c['margin'])} USDT" if include_margin else ""
            lines.append(f"     合并仓：{c['size_display']}，均价 {_fp(c['avg_entry'])}{cm_seg}，"
                         f"预估强平价 {_fp(c['estimated_liq_price'])}，{_margin_note(c, include_margin=include_margin)}")
    ex = data.get("existing_plan")
    if ex:
        lines.append(f"按真实已有持仓核算：已有 {ex.get('qty')} {'张' if data.get('exchange') == 'okx' else '币'}，开仓价 {_fp(ex.get('entry'))}")
        for t in ex.get("targets") or []:
            cash = t["target_total_loss"]
            s = f"  目标总可亏{cash}：已有仓按当前止损可亏约 {_fmt(t.get('prior_loss'))} USDT；"
            if t.get("need_add"):
                s += f"需要加仓，还需加 {t.get('add_size_display')}"
            elif t.get("below_min_size"):
                s += "剩余额度不足最小下单量，不加仓"
            else:
                s += "无需加仓"
            c = t.get("combined")
            if c:
                s += (f"；合并仓 {c['size_display']}，均价 {_fp(c['avg_entry'])}，预估强平价 {_fp(c['estimated_liq_price'])}，"
                      f"{_margin_note(c, include_margin=include_margin)}")
            lines.append(s)
    if include_formula:
        f_lines = data.get("manual_formula") or []
        if not include_margin:
            f_lines = [f for f in f_lines if "保证金" not in str(f)]
        if f_lines:
            lines.append("手动核算公式：")
            lines.extend("  " + f for f in f_lines)
    if include_margin:
        lines.append("估算，实时维持保证金档位与资金费以下单预览为准。只通知不下单。")
    else:
        lines.append("估算，实时档位与资金费以下单预览为准。只通知不下单。")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exchange", choices=["okx", "binance"], required=True)
    p.add_argument("--symbol", required=True)
    p.add_argument("--side", choices=["long", "short"], required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--stop", required=True)
    p.add_argument("--json", action="store_true")
    p.add_argument("--text", action="store_true", help="T-57 综合加仓核算文本")
    p.add_argument("--stage", choices=["15", "30", "50"], default=None)
    p.add_argument("--existing-qty", default=None, help="已有持仓数量（欧易=张，币安=币）")
    p.add_argument("--existing-entry", default=None, help="已有持仓开仓均价（缺省=计划入场价）")
    p.add_argument("--scenario", choices=["30", "50"], default=None,
                   help="T-57b 第二/三档双情景核算（--entry 为本次真实触发价）")
    p.add_argument("--prior-size", default=None, help="前序已入场计划数量（欧易=张，币安=币）")
    p.add_argument("--prior-avg", default=None, help="前序持仓均价")
    p.add_argument("--prior-basis", default=None)
    p.add_argument("--locked", default=None, help="沿用的锁定杠杆")
    p.add_argument("--p1", default=None, help="第一档参考价（前序无记录时估算用）")
    p.add_argument("--tight-stop", default=None, help="第三档收紧保护止损参考")
    p.add_argument("--existing-margin", default=None, help="已有持仓逐仓保证金（缺省按锁定杠杆估算）")
    args = p.parse_args()
    if args.exchange == "okx":
        market = ns["fetch_okx"](args.symbol)
    else:
        market = ns["fetch_binance"](args.symbol, fallback_price=Decimal(args.entry))
    ass = ns["Assumptions"](
        taker_fee_rate=ns["DEFAULT_TAKER"][args.exchange],
        slippage_bps=ns["DEFAULT_SLIPPAGE_BPS"],
        funding_settlements=0,
        funding_rate_abs=market.funding_rate_abs,
        extra_headroom_usdt=ns["DEFAULT_EXTRA_HEADROOM"],
    )
    rows = []
    for name, cash in STAGES:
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
        "sum_if_all_stopped": "95",
        "locked_leverage": _locked_leverage(rows),
        "leverage_rule": "第一次入场前按三档里仍安全的较低倍数定杠杆。持仓后若不能降杠杆，后面不改杠杆，改数量以控制该档可亏。加仓后按合并仓重核强平；强平距离不足止损距离2倍时，提示追加逐仓保证金。只通知不下单。",
        "note": "T-57：15/30/50 为目标总可亏（综合加仓核算见 cumulative_plan）。未读账户权益。估算以下单预览为准。",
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
        sp = scenario_plan(market, args.exchange, args.side, args.scenario, args.entry, args.stop,
                           prior=prior, locked=args.locked or out.get("locked_leverage"), p1=args.p1,
                           tight_stop=args.tight_stop)
        if args.text:
            print(format_scenario_text(sp, args.exchange, market.instrument.symbol))
        else:
            print(json.dumps(sp, ensure_ascii=False, indent=2))
        return
    if args.text:
        print(format_cumulative_text(out, stage_cash=args.stage))
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))



# --------------------------------------------------------------------------- T-57b
def _assumptions(market, exchange):
    return ns["Assumptions"](
        taker_fee_rate=ns["DEFAULT_TAKER"][exchange],
        slippage_bps=ns["DEFAULT_SLIPPAGE_BPS"],
        funding_settlements=0,
        funding_rate_abs=market.funding_rate_abs,
        extra_headroom_usdt=ns["DEFAULT_EXTRA_HEADROOM"],
    )


def _single(market, side, price, stop, cash, ass, locked=None):
    """Standalone position for target total loss `cash`, opened at `price`, stop `stop`."""
    inst = market.instrument
    try:
        res = ns["compute"](market, side, Decimal(str(price)), Decimal(str(stop)), Decimal(str(cash)), ass)
    except Exception as e:
        return {"ok": False, "error": str(e), "price": str(price), "stop": str(stop)}
    size = Decimal(str(res.size)); base = Decimal(str(res.base_qty))
    safe = Decimal(str(res.leverage))
    lev = Decimal(str(locked)) if locked not in (None, "") else safe
    lev_note = None
    if locked not in (None, "") and lev > safe:
        lev_note = f"沿用锁定 {lev}× 高于本价位安全杠杆 {safe}×，按安全 {safe}× 计"
        lev = safe
    m = Decimal(str(res.notional_entry)) / lev
    v = _position_view(market, side, size, Decimal(str(price)), m, Decimal(str(stop)), ass.taker_fee_rate)
    return {"ok": True, "price": str(price), "stop": str(stop), "size": str(size), "base_qty": str(base),
            "size_display": _size_display(inst, size, base), "safe_leverage": str(safe), "leverage": str(lev),
            "leverage_note": lev_note, "margin": str(m), "estimated_liq_price": v["estimated_liq_price"],
            "liq_mult": v["liq_mult"], "need_add_margin": v["need_add_margin"],
            "suggested_add_margin": v["suggested_add_margin"], "est_stop_loss": res.estimated_stop_loss_usdt}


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
    v["total_est_stop_loss"] = str(prior_loss + add_base * pb_new)
    res["combined"] = v
    return res


def scenario_plan(market, exchange, side, stage_cash, price, stop, *, prior=None, locked=None,
                  p1=None, tight_stop=None):
    """T-57b two-scenario sizing at the real trigger price of stage 30/50.

    prior: {"size":..., "avg":..., "basis":...} recorded earlier-stage planned position, or None.
    p1: stage-1 reference price, used to size stage 1 when no record exists (fallback).
    """
    ass = _assumptions(market, exchange)
    stage_cash = str(stage_cash)
    out = {"stage_cash": stage_cash, "price": str(price), "stop": str(stop), "side": side}
    basis_note = None
    if prior is None or prior.get("size") in (None, ""):
        if stage_cash == "30":
            base_p = p1 if p1 not in (None, "") else price
            s1 = _single(market, side, base_p, stop, "15", ass, locked)
            if s1.get("ok"):
                prior = {"size": s1["size"], "avg": str(base_p), "locked": s1["leverage"]}
                basis_note = (f"第一档无记录，按{'第一档参考价 P1' if p1 not in (None, '') else '本次价'} "
                              f"{_fp(base_p)} 估算第一档计划数量")
        else:
            base_p = p1 if p1 not in (None, "") else price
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
            return s + "，强平距离不足止损距离 2 倍，请注意强平风险"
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
            h += f"需要加仓，按本次价 {_fp(price)} 还需加 {c1['add_size_display']}{m_add}，把总可亏补足到 {stage_cash} USDT"
        elif c1.get("below_min_size"):
            h += "剩余额度不足最小下单量，不加仓"
        else:
            h += f"已有仓可亏已 ≥ {stage_cash} USDT，无需加仓"
        lines.append(h)
        c = c1.get("combined")
        if c:
            cm_seg = f"保证金约 {_fmt(c['margin'])} USDT，" if include_margin else ""
            lines.append(f"  合并仓：{c['size_display']}，合并均价 {_fp(c['avg_entry'])}，杠杆 {c1.get('leverage')}×，"
                         f"{cm_seg}止损 {_fp(stop)}，预估强平价 {_fp(c['estimated_liq_price'])}，"
                         + _liq_line(c, include_margin=include_margin))
    if c2.get("ok"):
        m2_seg = f"保证金约 {_fmt(c2['margin'])} USDT，" if include_margin else ""
        s = (f"情况二（前面未入场，本次首次单开）：入场 {_fp(price)}，单开 {c2['size_display']}（目标总可亏{stage_cash}），"
             f"安全杠杆 {c2['leverage']}×，{m2_seg}止损 {_fp(stop)}，"
             f"预估强平价 {_fp(c2['estimated_liq_price'])}（强平距离为止损距离 {_fmt(c2['liq_mult'])} 倍）")
        if include_margin:
            if c2.get("need_add_margin"):
                s += f"，需追加逐仓保证金约 {_fmt(c2.get('suggested_add_margin'))} USDT"
            else:
                s += "，不需追保"
        elif c2.get("need_add_margin"):
            s += "，强平距离不足止损距离 2 倍，请注意强平风险"
        if c2.get("leverage_note"):
            s += f"；{c2['leverage_note']}"
        lines.append(s)
    else:
        lines.append(f"情况二（前面未入场，本次首次单开）：未算出（{c2.get('error')}）")
    return lines


def format_scenario_text(sp, exchange, symbol, include_margin=False):
    stage_cash = sp["stage_cash"]; side = sp["side"]; price = sp["price"]
    name = "第二档 加仓" if stage_cash == "30" else "第三档 二次加仓"
    side_cn = "做多" if side == "long" else "做空"
    lines = [f"仓位核算 · {name}（目标总可亏{stage_cash} USDT，{exchange} {symbol} {side_cn}，本次触发参考价 {_fp(price)}）",
             f"锁定安全杠杆：{sp.get('locked_leverage') or '—'}×（沿用，不在持仓后加大杠杆）"]
    if sp.get("prior_basis_note"):
        lines.append(f"已有仓基准：{sp['prior_basis_note']}")
    lines.append(f"【按官方止损 {_fp(sp['stop'])}】")
    lines += _scenario_block_text(sp["official"], stage_cash, side, price, "官方止损", include_margin=include_margin)
    if stage_cash == "50":
        if sp.get("tight") :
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
    lines.append("纪律：逐仓同向合并持仓不拆分布止损，统一守同一止损线以锁死总可亏上限。"
                 + ("第一、二档沿用官方结构止损（右肩±0.5×ATR），不调动止损线。" if stage_cash == "30"
                    else "第三档以官方止损为底线；收紧保护止损只紧不松。"))
    if include_margin:
        lines.append("估算，实时维持保证金档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    else:
        lines.append("估算，实时档位与资金费以下单预览为准。只通知不下单。未回踩不追。")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
