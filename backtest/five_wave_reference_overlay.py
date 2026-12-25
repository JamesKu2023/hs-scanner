"""封版可视化：已收盘真实波浪拐点用实线，右侧浅虚线画标准 1-2-3-4-5 推动五浪参考路径。

纯标注：不参与任何放行、拦截、入场、止损或评分。虚线路径画在坐标轴比例位置
（不对应价格），固定标注「假想参考·非预测/非硬门」。任何异常只跳过，不影响出图。
"""
from __future__ import annotations

HYP_LABEL = "假想参考·非预测/非硬门"
SOLID_GID = "five_wave_real_solid"
HYP_GID = "five_wave_hypothetical_path"
HYP_LABEL_GID = "five_wave_hypothetical_label"

# 参考路径在坐标轴内的纵向比例（0=底，1=顶），仅示意形态，不是价格。
_SHORT_SHAPE = (0.80, 0.60, 0.70, 0.46, 0.55, 0.34)  # 起,1,2,3,4,5 向下推动
_LONG_SHAPE = (0.34, 0.55, 0.46, 0.70, 0.60, 0.80)   # 起,1,2,3,4,5 向上推动


def mark_real_waves_solid(ax, gid: str) -> None:
    """把已有的真实五浪路径由虚线改为实线（只改线型）。"""
    try:
        for ln in ax.lines:
            if ln.get_gid() == gid:
                ln.set_linestyle("-")
                ln.set_linewidth(1.3)
                ln.set_gid(SOLID_GID)
    except Exception:
        pass


def _real_points_ltf(ax, meta: dict, ot_w, h_w, l_w, is_long: bool):
    """把主周期 wave_plot 的浪点按时间映射到小周期窗口；映射不到的点跳过。"""
    try:
        import numpy as np
        spec = meta.get("chart_spec") if isinstance(meta.get("chart_spec"), dict) else {}
        row = spec.get("row") if isinstance(spec.get("row"), dict) else {}
        gate = row.get("notify_structure_gate") or spec.get("notify_structure_gate") or meta.get("notify_structure_gate") or {}
        wp = gate.get("wave_plot") or {}
        waves = gate.get("waves") or row.get("waves") or {}
        if not wp and waves:
            wp = {"p0": waves.get("p0"), "w1": waves.get("w1"), "w2": waves.get("w1_pullback_low"),
                  "w3": waves.get("w3"), "w4": waves.get("w3_pullback_low"), "w5": waves.get("w5")}
        bars = spec.get("bars") or spec.get("ohlc") or row.get("bars")
        if not wp or not isinstance(bars, list) or not bars:
            return []
        htf = str(meta.get("htf_tf") or "15m").lower()
        step = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}.get(htf, 900_000)
        case = str(wp.get("case") or gate.get("wave_case") or "")
        # 与主图一致：做空推动浪在高点、回撤浪在低点；倒头肩镜像相反。情形甲不改变高低归属。
        if is_long:
            trough = {"w1", "w3", "w5"}
        else:
            trough = {"p0", "w2", "w4"}
        out = []
        ot = np.asarray(ot_w, dtype="int64")
        for key, lab in (("p0", "起"), ("w1", "1"), ("w2", "2"), ("w3", "3"), ("w4", "4"), ("w5", "5")):
            i = wp.get(key)
            if i is None:
                continue
            i = int(i)
            if i < 0 or i >= len(bars):
                continue
            t = int(bars[i][0])
            hit = np.where((ot >= t) & (ot < t + step))[0]
            if len(hit) == 0:
                continue
            if key in trough:
                j = int(hit[np.argmin(np.asarray(l_w)[hit])])
                y = float(l_w[j])
            else:
                j = int(hit[np.argmax(np.asarray(h_w)[hit])])
                y = float(h_w[j])
            out.append((j, y, lab))
        return out
    except Exception:
        return []


def draw_reference(ax, *, side: str, last_x: float, font=None, real_points=None) -> None:
    """右侧浅虚线标准推动五浪参考路径 + 固定标注。纯标注，不改坐标范围。"""
    try:
        from matplotlib.transforms import blended_transform_factory
        is_long = str(side or "short").lower() == "long"
        if real_points and len(real_points) >= 2:
            ax.plot([p[0] for p in real_points], [p[1] for p in real_points],
                    color="#495057", linewidth=1.3, linestyle="-", alpha=0.9, zorder=5, gid=SOLID_GID)
            for j, y, lab in real_points:
                ax.scatter([j], [y], s=18, color="#495057", zorder=6, edgecolors="white", linewidths=0.4)
        x0, x1 = ax.get_xlim()
        right_edge = float(last_x)
        span = x1 - right_edge
        if span < 4:
            return
        xa = right_edge + 0.9
        xb = x1 - 0.6
        shape = _LONG_SHAPE if is_long else _SHORT_SHAPE
        xs = [xa + (xb - xa) * k / 5.0 for k in range(6)]
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        ax.plot(xs, list(shape), transform=tr, color="#adb5bd", linewidth=1.1,
                linestyle=(0, (3, 2)), alpha=0.9, zorder=4, gid=HYP_GID, clip_on=True)
        for k, (xx, yy) in enumerate(zip(xs, shape)):
            ax.text(xx, yy, "起" if k == 0 else str(k), transform=tr, fontsize=6.2,
                    color="#868e96", ha="center", va="bottom" if (yy >= 0.5 or is_long) else "top",
                    fontproperties=font, zorder=4, alpha=0.95, gid=f"five_wave_hypothetical_node:{k}")
        top = max(shape)
        bot = min(shape)
        if is_long:
            ly, va = bot - 0.05, "top"
        else:
            ly, va = bot - 0.05, "top"
        ax.text((xa + xb) / 2.0, ly, HYP_LABEL, transform=tr, fontsize=6.4, color="#868e96",
                ha="center", va=va, fontproperties=font, zorder=4, alpha=0.95,
                gid=HYP_LABEL_GID, clip_on=True)
    except Exception:
        pass
