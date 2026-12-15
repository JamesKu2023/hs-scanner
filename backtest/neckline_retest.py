"""Isolated neckline-retest (回攻颈线) classifier, head-and-shoulders-top SHORT only.
Not connected to production. Uses closed signal-timeframe bars only. Sends nothing.
Spec: /workspace/trading/coordination/20261215_neckline_retest_success_failure_spec.md
"""
import datetime as dt
CST = dt.timezone(dt.timedelta(hours=8))
HORIZON_BARS = 24          # tracking window: 24 signal bars after the break bar (= ENTRY_FRESH_BARS); operational choice
# No bar-count split: 三栋's earlier words '超越三根了，但是又没有止损，也失败了' (t513 plan §D) mean a late turn is still a failure.

def fmt(t):
    return dt.datetime.fromtimestamp(t / 1000, CST).strftime('%m-%d %H:%M')

def classify(bars, c, horizon=HORIZON_BARS):
    step = c['step']
    slope = (c['y2'] - c['y1']) / (c['t2'] - c['t1'])
    neck = lambda t: c['y1'] + slope * (t - c['t1'])
    bi = [b[0] for b in bars].index(c['tb'])
    rs, stop, tp1 = c['rs'], c['stop'], c['tp1']
    episodes, notes = [], []
    out = dict(id=c['id'], episodes=episodes, notes=notes, final=None, push_candidate=False)
    if not bars[bi][4] < neck(bars[bi][0]):
        out['final'] = '破位棒未收盘在颈线下'; return out
    departed = False
    ever_departed = False
    tp1_hit = False
    ep = None   # current attack episode
    last = min(len(bars) - 1, bi + horizon)
    n_ep = 0

    def close_ep(e, label, t, detail, push=False):
        e.update(result=label, result_bar=fmt(t), detail=detail, push_candidate=push)
        episodes.append(e)

    for i in range(bi + 1, last + 1):
        t, o, h, l, cl = bars[i]
        nk = neck(t)
        if ep is None:
            if tp1 is not None and l <= tp1:
                tp1_hit = True
            if not ever_departed:
                if cl >= nk:
                    out['final'] = '破位失效（离开颈线前收盘回到外延颈上方；既有规则，不通知）'
                    notes.append(f"{fmt(t)} 收盘 {cl} ≥ 外延颈 {nk:.6g}")
                    return out
                if h < nk:
                    departed = True; ever_departed = True
                continue
            if not departed:
                # between episodes: wait for a fully-below bar before a new attack can start
                if h < nk:
                    departed = True
                continue
            if h >= nk:
                n_ep += 1
                ep = dict(n=n_ep, start=i, start_bar=fmt(t), high=h, high_i=i, closed_above=(cl >= nk),
                          tp1_before=tp1_hit, start_kind=('收盘站上颈线' if cl >= nk else '仅上影触及颈线'))
            else:
                continue
        else:
            if h > ep['high']:
                ep['high'], ep['high_i'] = h, i
            if cl >= nk:
                ep['closed_above'] = True
        # ---- episode active ----
        if h >= stop:
            close_ep(ep, '回攻成功', t, f'最高 {h} 触及官方止损 {stop}'); ep = None; break
        if cl >= rs:
            close_ep(ep, '回攻成功', t, f'收盘 {cl} 站上右肩高 {rs}'); ep = None; break
        if ep['closed_above']:
            if ep.get('pending') is None:
                if cl < nk and i > ep['start']:
                    ep['pending'] = i          # closed back below; failure only confirmed by a fully-below bar
            else:
                if cl >= nk:
                    ep['pending'] = None       # recovered above neckline: same attack continues
                elif h < nk:
                    p = ep['pending']; since = p - ep['high_i']
                    lab = '待核（回攻影线到过右肩但未收盘站上，随后整根回到颈下）' if ep['high'] >= rs else '回攻失败'
                    push = lab == '回攻失败' and not ep['tp1_before']
                    close_ep(ep, lab, t, f'先在 {fmt(bars[p][0])} 收盘回到颈下，{fmt(t)} 整根回到颈下（高 {h} < 外延颈 {nk:.6g}）；回攻段最高 {ep["high"]}，右肩 {rs}，止损 {stop}；第一次收盘回到颈下距回攻最高 {since} 根（只作记录，不影响判定）'
                             + ('；回攻前已到 TP1，不作推送候选' if ep['tp1_before'] else ''), push)
                    ep = None
                continue
        else:
            # wick-only touch so far
            if h < nk and i > ep['start']:
                since = i - ep['high_i']
                lab = '回攻触及后回落（仅影线触及、未收盘站上，只记录）'
                close_ep(ep, lab, t,
                         f'整根回到颈下：高 {h} < 外延颈 {nk:.6g}；触及段最高 {ep["high"]}，右肩 {rs}；距触及最高 {since} 根（只作记录）'
                         + ('；回攻前已到 TP1，不作推送候选' if ep['tp1_before'] else ''),
                         False)
                ep = None
                continue
    if ep is not None:
        lab = '回攻进行中/未决（窗口结束）' if ep['closed_above'] else '回攻触及未决（窗口结束，未收盘站上也未整根回落）'
        close_ep(ep, lab, bars[last][0], f'回攻段最高 {ep["high"]}')
    if not episodes:
        out['final'] = '窗口内未回攻颈线' if departed else '窗口内未离开颈线'
    else:
        out['final'] = ' → '.join(e['result'] for e in episodes)
        out['push_candidate'] = any(e.get('push_candidate') for e in episodes)
    return out
