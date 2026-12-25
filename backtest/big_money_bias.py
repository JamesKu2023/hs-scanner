"""Lightweight Hyperliquid big-money / whale bias. Reference only.

Read-only public POST https://api.hyperliquid.xyz/info. Never blocks a signal,
never changes frozen trading gates, never raises into the scanner. On any
network / HTTP / JSON / timeout error the module degrades to 暂不可用.

HS_BIG_MONEY_ENABLED=0 disables the module with no other code change.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HTTP_TIMEOUT_SEC = 5.0
MODULE_BUDGET_SEC = 3.0
WHALE_SLOTS = 6
LIQ_WARN_PCT = 8.0
NEAR_LEVEL_PCT = 5.0
CORE_COINS = ("BTC", "ETH", "SOL")
WATCHLIST_PATH = ROOT / "state" / "hl_whale_watchlist.json"
SNAPSHOT_PATH = ROOT / "state" / "hl_whale_snapshot.json"

UNAVAILABLE = {
    "status": "unavailable",
    "label": "暂不可用",
    "summary_line": "大资金风向：暂不可用",
    "liq_warning": "",
    "big_money_bias": "暂不可用",
    "big_money_line": "大资金风向：暂不可用",
    "big_money_liq_warning": "",
}

_RUN_CACHE: dict = {"meta": None, "fetched": False}


def reset_run_cache() -> None:
    _RUN_CACHE["meta"] = None
    _RUN_CACHE["fetched"] = False


def enabled(env: dict | None = None) -> bool:
    src = os.environ if env is None else env
    flag = str(src.get("HS_BIG_MONEY_ENABLED", "1")).strip().lower()
    return flag not in {"0", "false", "no", "off"}


def unavailable_payload() -> dict:
    return dict(UNAVAILABLE)


def base_coin(symbol: str | None) -> str:
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    raw = raw.replace("_", "-")
    if raw.endswith("-SWAP"):
        raw = raw[: -len("-SWAP")]
    for sep in ("-USDT", "-USD", "/USDT", "/USD"):
        if raw.endswith(sep):
            raw = raw[: -len(sep)]
            break
    for suffix in ("USDT", "USD", "PERP"):
        if raw.endswith(suffix) and len(raw) > len(suffix):
            raw = raw[: -len(suffix)]
            break
    return raw.replace("-", "")


def _watchlist(env: dict | None = None) -> list[str]:
    src = os.environ if env is None else env
    found: list[str] = []
    raw = str(src.get("HS_HL_WHALE_ADDRESSES", "")).strip()
    if raw:
        found.extend(x.strip() for x in raw.split(",") if x.strip())
    if WATCHLIST_PATH.is_file():
        try:
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        rows = data.get("addresses") if isinstance(data, dict) else data
        if isinstance(rows, list):
            for item in rows:
                addr = item.get("address") if isinstance(item, dict) else item
                text = str(addr or "").strip()
                if text:
                    found.append(text)
    out: list[str] = []
    seen: set[str] = set()
    for addr in found:
        key = addr.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(addr)
        if len(out) >= WHALE_SLOTS:
            break
    return out


def _http_post(payload: dict, timeout: float, http_post=None) -> dict | list | None:
    if timeout <= 0:
        return None
    timeout = min(float(HTTP_TIMEOUT_SEC), float(timeout))
    if http_post is not None:
        try:
            return http_post(HL_INFO_URL, payload, timeout)
        except Exception:  # noqa: BLE001
            return None
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        HL_INFO_URL,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
        data = json.loads(raw)
        return data
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        return None
    except Exception:  # noqa: BLE001
        return None


class _Budget:
    def __init__(self, seconds: float = MODULE_BUDGET_SEC, clock=time.monotonic):
        self.clock = clock
        self.deadline = clock() + float(seconds)

    def remaining(self) -> float:
        return max(0.0, self.deadline - self.clock())


def fetch_meta_and_ctxs(*, http_post=None, budget: _Budget | None = None) -> tuple[dict, list] | None:
    if _RUN_CACHE["fetched"]:
        cached = _RUN_CACHE["meta"]
        return cached if cached else None
    bud = budget or _Budget()
    data = _http_post({"type": "metaAndAssetCtxs"}, bud.remaining(), http_post=http_post)
    _RUN_CACHE["fetched"] = True
    if not (isinstance(data, list) and len(data) >= 2):
        _RUN_CACHE["meta"] = None
        return None
    meta, ctxs = data[0], data[1]
    if not isinstance(meta, dict) or not isinstance(ctxs, list):
        _RUN_CACHE["meta"] = None
        return None
    packed = (meta, ctxs)
    _RUN_CACHE["meta"] = packed
    return packed


def _coin_index(meta: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    universe = meta.get("universe") if isinstance(meta, dict) else None
    if not isinstance(universe, list):
        return out
    for i, row in enumerate(universe):
        if isinstance(row, dict) and row.get("name"):
            out[str(row["name"]).upper()] = i
    return out


def _f(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def market_snapshot(meta_ctxs: tuple[dict, list] | None, coins: list[str]) -> dict:
    if not meta_ctxs:
        return {}
    meta, ctxs = meta_ctxs
    idx = _coin_index(meta)
    out = {}
    for coin in coins:
        i = idx.get(str(coin).upper())
        if i is None or i >= len(ctxs) or not isinstance(ctxs[i], dict):
            continue
        row = ctxs[i]
        mark = _f(row.get("markPx"))
        oracle = _f(row.get("oraclePx"))
        premium = _f(row.get("premium"))
        if premium is None and mark is not None and oracle not in (None, 0):
            premium = (mark - oracle) / oracle
        out[str(coin).upper()] = {
            "funding": _f(row.get("funding")),
            "open_interest": _f(row.get("openInterest")),
            "mark": mark,
            "oracle": oracle,
            "premium": premium,
        }
    return out


def _market_lean(snapshot: dict) -> tuple[float, str]:
    """Positive = long lean, negative = short lean. Label is a short Chinese tag."""
    votes = 0.0
    tags: list[str] = []
    for coin, row in snapshot.items():
        funding = row.get("funding")
        premium = row.get("premium")
        if funding is not None:
            # Positive funding: longs pay shorts → crowded long.
            votes += 1.0 if funding > 0 else (-1.0 if funding < 0 else 0.0)
        if premium is not None:
            votes += 0.6 if premium > 0 else (-0.6 if premium < 0 else 0.0)
        if coin in CORE_COINS and funding is not None:
            tags.append(f"{coin}{'多' if funding > 0 else ('空' if funding < 0 else '平')}")
    if votes > 0.4:
        label = "市场偏多"
    elif votes < -0.4:
        label = "市场偏空"
    else:
        label = "市场分歧"
    if tags:
        label = label + " " + "/".join(tags[:3])
    return votes, label


def fetch_whale_state(addr: str, *, http_post=None, budget: _Budget | None = None) -> dict | None:
    bud = budget or _Budget()
    if bud.remaining() <= 0.05:
        return None
    data = _http_post(
        {"type": "clearinghouseState", "user": addr},
        bud.remaining(),
        http_post=http_post,
    )
    return data if isinstance(data, dict) else None


def _positions_of(state: dict) -> list[dict]:
    rows = []
    for item in state.get("assetPositions") or []:
        pos = item.get("position") if isinstance(item, dict) else None
        if isinstance(pos, dict):
            rows.append(pos)
    return rows


def _load_snapshot() -> dict:
    try:
        data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_snapshot(data: dict) -> None:
    try:
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _delta_action(prev: dict | None, cur: dict) -> str:
    if not prev:
        return ""
    prev_szi = _f(prev.get("szi")) or 0.0
    cur_szi = _f(cur.get("szi")) or 0.0
    prev_m = _f(prev.get("margin")) or 0.0
    cur_m = _f(cur.get("margin")) or 0.0
    if prev_szi == 0 and cur_szi == 0:
        if cur_m > prev_m * 1.05:
            return "补钱"
        if prev_m > 0 and cur_m < prev_m * 0.95:
            return "抽资"
        return ""
    if prev_szi * cur_szi < 0:
        return "反手"
    if abs(cur_szi) > abs(prev_szi) * 1.05:
        return "加仓"
    if abs(cur_szi) < abs(prev_szi) * 0.95:
        return "减仓"
    if cur_m > prev_m * 1.05:
        return "补钱"
    if prev_m > 0 and cur_m < prev_m * 0.95:
        return "抽资"
    return ""


def whale_exposure(states: dict[str, dict], coins: list[str], prev_snap: dict | None = None) -> dict:
    prev_snap = prev_snap or {}
    net = {c: 0.0 for c in coins}
    actions: list[str] = []
    liq_rows: list[dict] = []
    new_snap: dict = {}
    for addr, state in states.items():
        margin_sum = 0.0
        summary = state.get("marginSummary") if isinstance(state.get("marginSummary"), dict) else {}
        account = _f(summary.get("accountValue"))
        for pos in _positions_of(state):
            coin = str(pos.get("coin") or "").upper()
            szi = _f(pos.get("szi")) or 0.0
            mark = _f(pos.get("markPx") or pos.get("entryPx"))
            liq = _f(pos.get("liquidationPx"))
            margin = _f(pos.get("marginUsed")) or 0.0
            margin_sum += margin
            if coin in net:
                net[coin] += szi
            dist = None
            if mark not in (None, 0) and liq is not None:
                dist = abs(mark - liq) / abs(mark) * 100.0
            key = f"{addr.lower()}|{coin}"
            cur = {"szi": szi, "margin": margin, "liq": liq, "mark": mark}
            new_snap[key] = cur
            action = _delta_action(prev_snap.get(key) if isinstance(prev_snap.get(key), dict) else None, cur)
            if action:
                actions.append(action)
            if dist is not None:
                liq_rows.append({
                    "coin": coin,
                    "addr": addr,
                    "dist_pct": dist,
                    "liq": liq,
                    "mark": mark,
                    "szi": szi,
                })
        if account is not None:
            new_snap[f"{addr.lower()}|ACCOUNT"] = {"szi": 0.0, "margin": account}
            prev_acc = prev_snap.get(f"{addr.lower()}|ACCOUNT")
            if isinstance(prev_acc, dict):
                acc_action = _delta_action(prev_acc, {"szi": 0.0, "margin": account})
                if acc_action in {"抽资", "补钱"}:
                    actions.append(acc_action)
    long_n = sum(1 for v in net.values() if v > 0)
    short_n = sum(1 for v in net.values() if v < 0)
    if long_n and not short_n:
        direction = "多"
    elif short_n and not long_n:
        direction = "空"
    elif long_n and short_n:
        direction = "翻向"
    else:
        direction = "平"
    return {
        "net": net,
        "direction": direction,
        "actions": actions,
        "liq_rows": liq_rows,
        "snapshot": new_snap,
        "flat": long_n == 0 and short_n == 0,
    }


def _near_level(px: float | None, level: float | None, pct: float = NEAR_LEVEL_PCT) -> bool:
    if px is None or level in (None, 0):
        return False
    return abs(px - float(level)) / abs(float(level)) * 100.0 <= pct


def _in_band(px: float | None, a: float | None, b: float | None) -> bool:
    if px is None or a is None or b is None:
        return False
    lo, hi = (a, b) if a <= b else (b, a)
    pad = abs(hi - lo) * 0.05
    return (lo - pad) <= px <= (hi + pad)


def liquidation_warning(liq_rows: list[dict], *, symbol_coin: str, official_sl, tp1, tp2) -> str:
    sl = _f(official_sl)
    t1 = _f(tp1)
    t2 = _f(tp2)
    best = None
    for row in liq_rows:
        dist = row.get("dist_pct")
        if dist is None or dist >= LIQ_WARN_PCT:
            continue
        coin = str(row.get("coin") or "").upper()
        liq = _f(row.get("liq"))
        same = coin == str(symbol_coin or "").upper()
        systemic = coin in {"BTC", "ETH"}
        near_ours = (
            _near_level(liq, sl)
            or _in_band(liq, sl, t2 if t2 is not None else t1)
            or _near_level(liq, t1)
            or _near_level(liq, t2)
        )
        if same and dist < LIQ_WARN_PCT and (near_ours or sl is None):
            if best is None or dist < best:
                best = dist
        elif systemic and dist < LIQ_WARN_PCT:
            if best is None or dist < best:
                best = dist
    if best is None:
        return ""
    return f"⚠️ 距巨鲸强平区仅 {best:.1f}%，防 1 分钟插针扫损"


def classify_bias(*, side: str, market_votes: float, whale: dict | None) -> str:
    want_long = str(side or "").strip().lower() == "long"
    whale_dir = (whale or {}).get("direction") or "平"
    whale_flat = bool((whale or {}).get("flat", True))
    lean = market_votes
    if not whale_flat:
        if whale_dir == "多":
            lean += 1.2
        elif whale_dir == "空":
            lean -= 1.2
        elif whale_dir == "翻向":
            return "分歧"
    aligned_long = lean > 0.4
    aligned_short = lean < -0.4
    if not aligned_long and not aligned_short:
        return "分歧"
    if want_long:
        return "顺风" if aligned_long else "逆风"
    return "顺风" if aligned_short else "逆风"


def _line_for(label: str, tag: str) -> str:
    tag = tag or "公开汇总"
    if label == "顺风":
        return f"大资金风向：顺风（{tag}，可按正常满档执行）"
    if label == "分歧":
        return f"大资金风向：分歧（{tag}，按常规纪律执行）"
    if label == "逆风":
        return f"大资金风向：逆风（{tag}，建议轻仓减半，逆风黄牌 4%（双所账户总净值））"
    return "大资金风向：暂不可用"


def evaluate_bias(*, side: str, symbol: str, official_sl=None, tp1=None, tp2=None,
                  env: dict | None = None, http_post=None, persist_snapshot: bool = False) -> dict:
    """Return structured bias. Never raises."""
    try:
        if not enabled(env):
            out = unavailable_payload()
            out["status"] = "disabled"
            out["label"] = "暂不可用"
            return out
        src = os.environ if env is None else env
        if str(src.get("HS_BIG_MONEY_OFFLINE", "")).strip() == "1" and http_post is None:
            return unavailable_payload()
        if os.environ.get("PYTEST_CURRENT_TEST") and http_post is None:
            return unavailable_payload()
        budget = _Budget()
        coin = base_coin(symbol)
        coins = list(CORE_COINS)
        if coin and coin not in coins:
            coins.append(coin)
        meta = fetch_meta_and_ctxs(http_post=http_post, budget=budget)
        snap = market_snapshot(meta, coins)
        watch = _watchlist(env)
        whale_states: dict[str, dict] = {}
        for addr in watch:
            if budget.remaining() <= 0.05:
                break
            st = fetch_whale_state(addr, http_post=http_post, budget=budget)
            if st:
                whale_states[addr] = st
        prev = _load_snapshot() if persist_snapshot else {}
        whales = whale_exposure(whale_states, coins, prev_snap=prev) if whale_states else {
            "net": {}, "direction": "平", "actions": [], "liq_rows": [], "snapshot": {}, "flat": True,
        }
        if persist_snapshot and whales.get("snapshot"):
            merged = dict(prev)
            merged.update(whales["snapshot"])
            _save_snapshot(merged)
        if not snap and whales.get("flat", True):
            return unavailable_payload()
        votes, market_tag = _market_lean(snap) if snap else (0.0, "公开汇总不足")
        whale_tag = ""
        if not whales.get("flat", True):
            whale_tag = f"巨鲸净{whales.get('direction')}"
            if whales.get("actions"):
                whale_tag += "/" + whales["actions"][0]
        tag = whale_tag or market_tag
        label = classify_bias(side=side, market_votes=votes, whale=whales)
        line = _line_for(label, tag)
        warn = liquidation_warning(
            whales.get("liq_rows") or [],
            symbol_coin=coin,
            official_sl=official_sl,
            tp1=tp1,
            tp2=tp2,
        )
        return {
            "status": "ok",
            "label": label,
            "summary_line": line,
            "liq_warning": warn,
            "big_money_bias": label,
            "big_money_line": line,
            "big_money_liq_warning": warn,
            "market": snap,
            "whale_direction": whales.get("direction"),
            "whale_actions": whales.get("actions") or [],
            "coin": coin,
            "side": side,
        }
    except Exception:  # noqa: BLE001
        return unavailable_payload()


def _side_of(sig: dict) -> str:
    side = str(sig.get("side") or "").strip().lower()
    if side in {"long", "short"}:
        return side
    if str(sig.get("pattern") or "").lower() == "ihs":
        return "long"
    return "short"


def _levels(sig: dict) -> tuple:
    sl = sig.get("official_sl") or sig.get("stop") or sig.get("official_stop")
    tp1 = sig.get("tp1") or sig.get("target_1h") or sig.get("official_tp1")
    tp2 = sig.get("tp2") or sig.get("target_15h") or sig.get("official_tp2")
    return sl, tp1, tp2


def attach_to_signal(sig: dict, *, env: dict | None = None, http_post=None,
                     persist_snapshot: bool = False) -> dict:
    if not isinstance(sig, dict):
        return sig
    try:
        sl, tp1, tp2 = _levels(sig)
        bias = evaluate_bias(
            side=_side_of(sig),
            symbol=str(sig.get("symbol") or sig.get("coin") or ""),
            official_sl=sl,
            tp1=tp1,
            tp2=tp2,
            env=env,
            http_post=http_post,
            persist_snapshot=persist_snapshot,
        )
        sig["big_money_bias"] = {
            "status": bias.get("status"),
            "label": bias.get("label"),
            "summary_line": bias.get("summary_line"),
            "liq_warning": bias.get("liq_warning") or "",
        }
        sig["big_money_line"] = bias.get("big_money_line") or bias.get("summary_line")
        sig["big_money_liq_warning"] = bias.get("big_money_liq_warning") or bias.get("liq_warning") or ""
        for field in ("notify_body", "notify_line", "text"):
            body = sig.get(field)
            if not isinstance(body, str) or not body:
                continue
            extra = []
            line = sig["big_money_line"]
            warn = sig["big_money_liq_warning"]
            if line and line not in body:
                extra.append(line)
            if warn and warn not in body:
                extra.append(warn)
            if extra:
                sig[field] = body.rstrip() + "\n" + "\n".join(extra)
    except Exception:  # noqa: BLE001
        sig.setdefault("big_money_line", UNAVAILABLE["big_money_line"])
        sig.setdefault("big_money_liq_warning", "")
    return sig


def attach_to_payload(payload: dict, *, env: dict | None = None, http_post=None,
                      persist_snapshot: bool = False) -> dict:
    if not isinstance(payload, dict):
        return payload
    try:
        if not enabled(env):
            payload.setdefault("big_money_line", UNAVAILABLE["big_money_line"])
            return payload
        rows = [s for s in (payload.get("signals") or []) if isinstance(s, dict)]
        if rows:
            for sig in rows:
                attach_to_signal(sig, env=env, http_post=http_post, persist_snapshot=persist_snapshot)
            first = rows[0]
            payload["big_money_bias"] = first.get("big_money_bias")
            payload["big_money_line"] = first.get("big_money_line")
            payload["big_money_liq_warning"] = first.get("big_money_liq_warning") or ""
        else:
            sl, tp1, tp2 = _levels(payload)
            bias = evaluate_bias(
                side=_side_of(payload),
                symbol=str(payload.get("symbol") or ""),
                official_sl=sl, tp1=tp1, tp2=tp2,
                env=env, http_post=http_post, persist_snapshot=persist_snapshot,
            )
            payload["big_money_bias"] = {
                "status": bias.get("status"),
                "label": bias.get("label"),
                "summary_line": bias.get("summary_line"),
                "liq_warning": bias.get("liq_warning") or "",
            }
            payload["big_money_line"] = bias.get("big_money_line")
            payload["big_money_liq_warning"] = bias.get("big_money_liq_warning") or ""
        line = payload.get("big_money_line") or ""
        warn = payload.get("big_money_liq_warning") or ""
        text = payload.get("text")
        if isinstance(text, str) and text:
            extra = []
            if line and line not in text:
                extra.append(line)
            if warn and warn not in text:
                extra.append(warn)
            if extra:
                payload["text"] = text.rstrip() + "\n" + "\n".join(extra)
        if isinstance(payload.get("notify_lines"), list) and rows:
            payload["notify_lines"] = [
                s.get("notify_line") or s.get("notify_body") or ""
                for s in rows
            ]
    except Exception:  # noqa: BLE001
        payload.setdefault("big_money_line", UNAVAILABLE["summary_line"])
        payload.setdefault("big_money_liq_warning", "")
    return payload


def annotate_scan_outputs(*, env: dict | None = None, http_post=None) -> None:
    """Attach bias onto passing rows in scan_out signals.json files. Never raises."""
    try:
        if not enabled(env):
            return
        paths = [
            HERE / "scan_out" / "signals.json",
            HERE / "scan_out" / "htf" / "1h" / "signals.json",
            HERE / "scan_out" / "htf" / "4h" / "signals.json",
            HERE / "scan_out" / "ihs_long_signals.json",
        ]
        for path in paths:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            changed = False
            for sig in data.get("signals") or []:
                if isinstance(sig, dict):
                    attach_to_signal(sig, env=env, http_post=http_post, persist_snapshot=True)
                    changed = True
            if changed:
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception:  # noqa: BLE001
        return
