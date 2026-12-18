"""Neckline-retest classifier, head-and-shoulders-top SHORT only.
Closed signal-timeframe bars only. Sends nothing.
Supports: neck touch fail, wick-only weak reject, and bounce-fail without touching neck.
Spec: /workspace/trading/coordination/20261215_neckline_retest_success_failure_spec.md
      /workspace/trading/coordination/20261216_retest_cases_after_entry.md
"""
import datetime as dt
CST = dt.timezone(dt.timedelta(hours=8))
HORIZON_BARS = 24


def fmt(t):
    return dt.datetime.fromtimestamp(t / 1000, CST).strftime("%m-%d %H:%M")


def classify(bars, c, horizon=HORIZON_BARS):
    step = c["step"]
    slope = (c["y2"] - c["y1"]) / (c["t2"] - c["t1"])
    neck = lambda t: c["y1"] + slope * (t - c["t1"])
    bi = [b[0] for b in bars].index(c["tb"])
    rs, stop, tp1 = c["rs"], c["stop"], c["tp1"]
    episodes, notes = [], []
    out = dict(id=c["id"], episodes=episodes, notes=notes, final=None, push_candidate=False)
    if not bars[bi][4] < neck(bars[bi][0]):
        out["final"] = "破位棒未收盘在颈线下"
        return out
    departed = False
    ever_departed = False
    tp1_hit = False
    ep = None
    last = min(len(bars) - 1, bi + horizon)
    n_ep = 0
    # trough after depart / between episodes (structural, no new % gate)
    trough_i = None
    trough_low = None

    def close_ep(e, label, t, detail, push=False):
        e.update(result=label, result_bar=fmt(t), detail=detail, push_candidate=push)
        episodes.append(e)

    def reset_trough():
        nonlocal trough_i, trough_low
        trough_i, trough_low = None, None

    for i in range(bi + 1, last + 1):
        t, o, h, l, cl = bars[i][:5]
        nk = neck(t)
        if ep is None:
            if tp1 is not None and l <= tp1:
                tp1_hit = True
            if not ever_departed:
                if cl >= nk:
                    out["final"] = "破位失效（离开颈线前收盘回到外延颈上方；既有规则，不通知）"
                    notes.append(f"{fmt(t)} 收盘 {cl} ≥ 外延颈 {nk:.6g}")
                    return out
                if h < nk:
                    departed = True
                    ever_departed = True
                    trough_i, trough_low = i, l
                continue
            if not departed:
                if h < nk:
                    departed = True
                    trough_i, trough_low = i, l
                continue
            # ready for a new attack / bounce while fully departed
            if trough_low is None or l < trough_low:
                trough_i, trough_low = i, l
            if h >= nk:
                n_ep += 1
                ep = dict(
                    n=n_ep, start=i, start_bar=fmt(t), high=h, high_i=i,
                    closed_above=(cl >= nk), reached_neck=True,
                    tp1_before=tp1_hit,
                    start_kind=("收盘站上颈线" if cl >= nk else "仅上影触及颈线"),
                )
                reset_trough()
            elif (
                trough_i is not None
                and i > trough_i
                and h > bars[trough_i][2]  # high above trough bar high: bounce structure
                and h < nk
            ):
                # bounce without touching neck — t528 3a / t541
                n_ep += 1
                ep = dict(
                    n=n_ep, start=i, start_bar=fmt(t), high=h, high_i=i,
                    closed_above=False, reached_neck=False,
                    tp1_before=tp1_hit,
                    start_kind="未到颈线反弹",
                )
                reset_trough()
            else:
                continue
        else:
            # episode active
            if h > ep["high"]:
                ep["high"], ep["high_i"] = h, i
            # upgrade soft bounce to neck touch
            if not ep.get("reached_neck") and h >= nk:
                ep["reached_neck"] = True
                ep["start_kind"] = "收盘站上颈线" if cl >= nk else "仅上影触及颈线"
                if cl >= nk:
                    ep["closed_above"] = True
            if cl >= nk:
                ep["closed_above"] = True

        # ---- episode active handling ----
        if h >= stop:
            close_ep(ep, "回攻成功", t, f"最高 {h} 触及官方止损 {stop}")
            ep = None
            departed = False
            break
        if cl >= rs:
            close_ep(ep, "回攻成功", t, f"收盘 {cl} 站上右肩高 {rs}")
            ep = None
            departed = False
            break

        if not ep.get("reached_neck"):
            # soft bounce: fail when close falls from bounce-high bar close, still below neck
            if i > ep["high_i"] and h < nk and cl < bars[ep["high_i"]][4]:
                push = not ep["tp1_before"]
                close_ep(
                    ep,
                    "回攻失败（未到颈线）",
                    t,
                    f"离开颈线后反弹最高 {ep['high']} 仍低于外延颈 {nk:.6g}，"
                    f"{fmt(t)} 收盘 {cl} 从反高点回落；右肩 {rs}，止损 {stop}"
                    + ("；回攻前已到 TP1，不作推送候选" if ep["tp1_before"] else ""),
                    push,
                )
                ep = None
                departed = False
            continue

        if ep["closed_above"]:
            if ep.get("pending") is None:
                if cl < nk and i > ep["start"]:
                    ep["pending"] = i
            else:
                if cl >= nk:
                    ep["pending"] = None
                elif h < nk:
                    p = ep["pending"]
                    since = p - ep["high_i"]
                    lab = (
                        "待核（回攻影线到过右肩但未收盘站上，随后整根回到颈下）"
                        if ep["high"] >= rs
                        else "回攻失败"
                    )
                    push = lab == "回攻失败" and not ep["tp1_before"]
                    close_ep(
                        ep,
                        lab,
                        t,
                        f"先在 {fmt(bars[p][0])} 收盘回到颈下，{fmt(t)} 整根回到颈下"
                        f"（高 {h} < 外延颈 {nk:.6g}）；回攻段最高 {ep['high']}，右肩 {rs}，止损 {stop}；"
                        f"第一次收盘回到颈下距回攻最高 {since} 根（只作记录，不影响判定）"
                        + ("；回攻前已到 TP1，不作推送候选" if ep["tp1_before"] else ""),
                        push,
                    )
                    ep = None
                    departed = False
                continue
        else:
            # wick-only touch so far
            if h < nk and i > ep["start"]:
                since = i - ep["high_i"]
                lab = "回攻触及后回落（仅影线触及、未收盘站上，薄弱回落）"
                # push_candidate False at classify; followup may promote to second entry when ideal
                close_ep(
                    ep,
                    lab,
                    t,
                    f"整根回到颈下：高 {h} < 外延颈 {nk:.6g}；触及段最高 {ep['high']}，右肩 {rs}；"
                    f"距触及最高 {since} 根"
                    + ("；回攻前已到 TP1，不作推送候选" if ep["tp1_before"] else ""),
                    False,
                )
                ep = None
                departed = False
                continue

    if ep is not None:
        if not ep.get("reached_neck"):
            lab = "未到颈线反弹进行中/未决（窗口结束）"
        elif ep["closed_above"]:
            lab = "回攻进行中/未决（窗口结束）"
        else:
            lab = "回攻触及未决（窗口结束，未收盘站上也未整根回落）"
        close_ep(ep, lab, bars[last][0], f"回攻段最高 {ep['high']}")
    if not episodes:
        out["final"] = "窗口内未回攻颈线" if departed else "窗口内未离开颈线"
    else:
        out["final"] = " → ".join(e["result"] for e in episodes)
        out["push_candidate"] = any(e.get("push_candidate") for e in episodes)
    return out
