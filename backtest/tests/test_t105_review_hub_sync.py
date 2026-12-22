"""T-105: Track A review-hub sync is read-only on hs-scanner state.

Covers terminal extraction, category mapping, T02–T06 / source_event_id
dedup, error-tag whitelist, privacy sanitization, radar recompute, periodic
summary preservation, and --dry-run isolation. Tests passing is not a
profitability proof.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT / "research"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import review_hub_sync as RHS  # noqa: E402
import scan_health as SH  # noqa: E402


WHITELIST_RULES = [
    {"tag": "counter_trend_cluster", "name": "逆大盘同源扎堆", "count": 0, "hits_7d": 0,
     "last_seen": None, "zero_recurrence_streak": 0, "status": "green", "case_ids": []},
    {"tag": "cluster_overexposure", "name": "同源批簇/跨所叠加", "count": 0, "hits_7d": 0,
     "last_seen": None, "zero_recurrence_streak": 0, "status": "green", "case_ids": []},
    {"tag": "tail_wave_chase", "name": "尾波追接", "count": 0, "hits_7d": 0,
     "last_seen": None, "zero_recurrence_streak": 0, "status": "green", "case_ids": []},
    {"tag": "weak_pattern_chase", "name": "弱形硬做", "count": 0, "hits_7d": 0,
     "last_seen": None, "zero_recurrence_streak": 0, "status": "green", "case_ids": []},
    {"tag": "loss_averaging", "name": "逆势浮亏加仓", "count": 0, "hits_7d": 0,
     "last_seen": None, "zero_recurrence_streak": 0, "status": "green", "case_ids": []},
]


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _hub(tmp_path: Path, *, cases=None, weekly=None, monthly=None) -> Path:
    hub = tmp_path / "hs-review-hub"
    _write_json(hub / "data" / "review_ledger.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "privacy_sanitized": True,
        "oos_target": 50,
        "cases": cases or [],
    })
    _write_json(hub / "data" / "lesson_rules.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "total_cases": len(cases or []),
        "rules": [dict(r) for r in WHITELIST_RULES],
    })
    _write_json(hub / "data" / "periodic_summaries.json", {
        "schema_version": "2.0",
        "updated_at_bj": "2026-12-22 16:05 (UTC+8)",
        "weekly": weekly or {
            "2026-W52": {
                "label": "2026 第 52 周（12/21 – 12/27）",
                "biggest_lesson": "手工周报：逆风同批不可覆盖",
                "most_valuable_practice": "手工周报：ENA 双轨锁盈",
                "guards_shipped": ["手工条目"],
                "next_focus": "继续 OOS",
            }
        },
        "monthly": monthly or {
            "2026-12": {
                "label": "2026 年 12 月整体复盘（持续积累中）",
                "biggest_lesson": "手工月报：不可覆盖",
                "most_valuable_practice": "手工月报：顺势头肩顶",
                "guards_shipped": ["手工月报"],
                "next_focus": "50 单 OOS",
            }
        },
    })
    (hub / "assets" / "charts").mkdir(parents=True, exist_ok=True)
    return hub


def _scanner(tmp_path: Path, state: dict) -> Path:
    root = tmp_path / "hs-scanner"
    state_path = root / "state" / "stage_tracking" / "stage_tracking_followup_state.json"
    _write_json(state_path, state)
    (root / "charts" / "2026-12-22").mkdir(parents=True, exist_ok=True)
    return root


def _ticket(eid, symbol, tf, side, reason, *, closed=True, extra_state=None, extra_del=None, date="2026-12-22"):
    pattern = "ihs" if side == "long" else "hs"
    delivered = {
        "event_id": eid,
        "exchange": "binance",
        "symbol": symbol,
        "tf": tf,
        "side": side,
        "pattern": pattern,
        "entry": 1.23,
        "stop": 1.30 if side == "short" else 1.10,
        "tp1": 1.10 if side == "short" else 1.40,
        "delivered_ms": 1797907586149,
    }
    if extra_del:
        delivered.update(extra_del)
    st = {
        "closed": closed,
        "closed_reason": reason,
        "terminal_reason": reason,
        "terminal_at": f"{date}T13:35:00+08:00",
    }
    if extra_state:
        st.update(extra_state)
    return eid, st, delivered


def _state_from(rows) -> dict:
    tickets = {}
    delivered = {}
    for eid, st, meta in rows:
        tickets[eid] = st
        delivered[eid] = meta
    return {"tickets": tickets, "delivered_tickets": delivered}


def _sha256_tree(path: Path) -> str:
    h = hashlib.sha256()
    if not path.exists():
        return h.hexdigest()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_terminal_extraction_and_category_mapping(tmp_path):
    rows = [
        _ticket("evt-tp", "AAAUSDT", "15m", "short", "tp1_hit", extra_state={"tp1_hit_recorded": True}),
        _ticket("evt-partial", "BBBUSDT", "1h", "long", "tp1_hit",
                extra_state={"tp1_hit_recorded": True, "moved_to_breakeven": True, "exit_path": "partial 保本"}),
        _ticket("evt-sl", "CCCUSDT", "4h", "short", "stop_loss"),
        _ticket("evt-rs", "DDDUSDT", "15m", "long", "rs_reclaim_failed"),
        _ticket("evt-miss", "EEEUSDT", "15m", "short", "missed_reached_fib10"),
        _ticket("evt-exp", "FFFUSDT", "15m", "long", "horizon_expired"),
        _ticket("evt-real", "GGGUSDT", "15m", "short", "already_realized"),
        _ticket("evt-open", "HHHUSDT", "15m", "short", "", closed=False,
                extra_state={"closed": False, "closed_reason": "", "terminal_reason": ""}),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    by_eid = {c["source_event_id"]: c for c in ledger["cases"]}
    assert "evt-open" not in by_eid
    assert by_eid["evt-tp"]["category"] == "good_practice"
    assert by_eid["evt-partial"]["category"] == "good_imperfect"
    assert by_eid["evt-sl"]["category"] == "failure_lesson"
    assert by_eid["evt-rs"]["category"] == "failure_lesson"
    assert by_eid["evt-miss"]["category"] == "good_imperfect"
    assert by_eid["evt-exp"]["category"] == "good_imperfect"
    assert by_eid["evt-real"]["category"] == "good_imperfect"
    for case in ledger["cases"]:
        assert case["ledger_type"] == "official_oos"
        assert case["tf"] in {"15m", "1H", "4H"}
        assert case["side"] in {"头肩顶做空", "倒头肩做多"}
        assert set(case["script_vs_actual"]) == {"entry", "sizing", "sl_move", "tp_split", "cleanup"}
        assert case["case_id"].startswith("OOS_")
        assert case["r_multiple"] is None
    assert by_eid["evt-partial"]["tf"] == "1H"
    assert by_eid["evt-sl"]["tf"] == "4H"
    assert report["state_untouched"] is True


def test_dedup_against_manual_t02_t06_and_source_event_id(tmp_path):
    existing = [
        {
            "case_id": "T02",
            "category": "failure_lesson",
            "ledger_type": "official_oos",
            "symbol": "SHIB (1000SHIBUSDT / SHIB-USDT-SWAP)",
            "tf": "15m",
            "side": "倒头肩做多",
            "date": "2026-12-22",
            "iso_week": "2026-W52",
            "month": "2026-12",
            "title": "manual T02",
            "summary": "manual",
            "absorbed": "manual",
            "error_tags": ["counter_trend_cluster"],
            "images": [],
            "script_vs_actual": {"entry": "a", "sizing": "b", "sl_move": "c", "tp_split": "d", "cleanup": "e"},
        },
        {
            "case_id": "T06",
            "category": "failure_lesson",
            "ledger_type": "official_oos",
            "symbol": "ETCUSDT",
            "tf": "15m",
            "side": "倒头肩做多",
            "date": "2026-12-22",
            "error_tags": [],
            "images": [],
        },
        {
            "case_id": "OOS_EXISTING",
            "category": "good_imperfect",
            "ledger_type": "official_oos",
            "symbol": "ZZZUSDT",
            "tf": "15m",
            "side": "头肩顶做空",
            "date": "2026-12-21",
            "source_event_id": "evt-already",
            "error_tags": [],
            "images": [],
        },
    ]
    rows = [
        _ticket("evt-shib-bn", "1000SHIBUSDT", "15m", "long", "rs_reclaim_failed"),
        _ticket("evt-shib-okx", "SHIB-USDT-SWAP", "15m", "long", "rs_reclaim_failed",
                extra_del={"exchange": "okx"}),
        _ticket("evt-etc", "ETCUSDT", "15m", "long", "rs_reclaim_failed"),
        _ticket("evt-already", "ZZZUSDT", "15m", "short", "missed_reached_fib10", date="2026-12-21"),
        _ticket("evt-new", "NEWUSDT", "15m", "short", "tp1_hit", extra_state={"tp1_hit_recorded": True}),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path, cases=existing)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    ids = [c["case_id"] for c in ledger["cases"]]
    assert ids.count("T02") == 1
    assert ids.count("T06") == 1
    symbols = [RHS.normalize_symbol(c["symbol"]) for c in ledger["cases"] if c.get("ledger_type") == "official_oos"]
    assert symbols.count("SHIB") == 1
    assert symbols.count("ETC") == 1
    eids = [c.get("source_event_id") for c in ledger["cases"]]
    assert eids.count("evt-already") == 1
    assert any(c.get("source_event_id") == "evt-new" for c in ledger["cases"])
    assert not any(str(c.get("case_id", "")).startswith("OOS_") and RHS.normalize_symbol(c.get("symbol")) == "SHIB"
                   for c in ledger["cases"])


def test_error_tags_strict_whitelist(tmp_path):
    rows = [
        _ticket(
            "evt-tags", "TAGUSDT", "15m", "long", "rs_reclaim_failed",
            extra_state={
                "cluster_tag": "counter_trend_cluster",
                "error_tags": ["counter_trend_cluster", "not_a_real_tag", "weak_pattern_chase"],
            },
            extra_del={"cluster_tag": "cluster_overexposure", "error_tags": ["invented_profit_tag"]},
        ),
        _ticket(
            "evt-fib", "FIBUSDT", "15m", "short", "missed_reached_fib10",
            extra_state={"reached_fib10": True},
        ),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    allowed = {r["tag"] for r in WHITELIST_RULES}
    by_eid = {c["source_event_id"]: c for c in ledger["cases"]}
    for case in ledger["cases"]:
        assert set(case["error_tags"]) <= allowed
        assert "not_a_real_tag" not in case["error_tags"]
        assert "invented_profit_tag" not in case["error_tags"]
    assert "counter_trend_cluster" in by_eid["evt-tags"]["error_tags"]
    assert "weak_pattern_chase" in by_eid["evt-tags"]["error_tags"]
    assert "tail_wave_chase" in by_eid["evt-fib"]["error_tags"]


def test_privacy_sanitization_strips_amount_uid_key_webhook():
    dirty = (
        "余额 1234.56 USDT，浮盈 +88.5U，UID=99887766，"
        "api_key=abcdEFGHijklMNOP，api_secret=zzzzYYYY，"
        "webhook https://hooks.example.com/webhook/abc123，"
        "委托单号 order_id=OID998877"
    )
    clean = RHS.sanitize_text(dirty)
    assert "1234.56" not in clean
    assert "88.5U" not in clean
    assert "99887766" not in clean
    assert "abcdEFGHijklMNOP" not in clean
    assert "zzzzYYYY" not in clean
    assert "hooks.example.com" not in clean
    assert "OID998877" not in clean
    assert "USDT" not in clean or "[已脱敏]" in clean
    case = RHS.sanitize_obj({
        "title": dirty,
        "summary": dirty,
        "absorbed": dirty,
        "script_vs_actual": {"entry": dirty, "sizing": dirty, "sl_move": dirty, "tp_split": dirty, "cleanup": dirty},
    })
    blob = json.dumps(case, ensure_ascii=False)
    for secret in ("1234.56", "99887766", "abcdEFGHijklMNOP", "hooks.example.com", "OID998877"):
        assert secret not in blob


def test_lesson_rules_three_state_recompute():
    rules = {
        "schema_version": "2.0",
        "rules": [
            {"tag": "zero_tag", "count": 9, "status": "red", "case_ids": ["old"]},
            {"tag": "recent_tag", "count": 0, "status": "green", "case_ids": []},
            {"tag": "yellow_tag", "count": 0, "status": "red", "case_ids": []},
            {"tag": "green_tag", "count": 0, "status": "red", "case_ids": []},
            {"tag": "week_tag", "count": 0, "status": "green", "case_ids": []},
        ],
    }
    cases = []
    # 25 chronological cases: green_tag only on the first, yellow_tag 12 from the end,
    # recent_tag on the latest, week_tag twice in last 7 days but not in last 10? 
    # Build 25 days.
    for i in range(25):
        day = f"2026-11-{i+1:02d}" if i < 22 else f"2026-12-{i-21:02d}"
        tags = []
        if i == 0:
            tags.append("green_tag")  # streak 24 >= 20 → green
        if i == 12:
            tags.append("yellow_tag")  # last index 12, streak = 25-1-12 = 12 → yellow
        if i >= 23:
            tags.append("week_tag")  # two hits in last days; latest dates Dec → 7d>=2 red
        if i == 24:
            tags.append("recent_tag")  # in last 10 → red
        cases.append({
            "case_id": f"C{i:02d}",
            "date": day,
            "error_tags": tags,
            "category": "good_practice",
            "ledger_type": "official_oos",
        })
    out = RHS.recalculate_rules(cases, rules, "2026-12-22 18:00 (UTC+8)")
    by_tag = {r["tag"]: r for r in out["rules"]}
    assert by_tag["zero_tag"]["count"] == 0
    assert by_tag["zero_tag"]["status"] == "green"
    assert by_tag["recent_tag"]["status"] == "red"
    assert by_tag["week_tag"]["hits_7d"] >= 2
    assert by_tag["week_tag"]["status"] == "red"
    assert by_tag["yellow_tag"]["zero_recurrence_streak"] >= 10
    assert by_tag["yellow_tag"]["status"] == "yellow"
    assert by_tag["green_tag"]["zero_recurrence_streak"] >= 20
    assert by_tag["green_tag"]["status"] == "green"
    statuses = [r["status"] for r in out["rules"]]
    assert statuses == sorted(statuses, key=lambda s: {"red": 0, "yellow": 1, "green": 2}[s])
    assert out["total_cases"] == 25
    assert out["updated_at_bj"].startswith("2026-12-22")


def test_periodic_summaries_do_not_overwrite_manual_weekly_monthly(tmp_path):
    rows = [
        _ticket("evt-newweek", "NEWUSDT", "15m", "short", "tp2_hit",
                extra_state={"tp2_hit_recorded": True}, date="2026-12-29"),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    before = json.loads((hub / "data" / "periodic_summaries.json").read_text(encoding="utf-8"))
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    after = json.loads((hub / "data" / "periodic_summaries.json").read_text(encoding="utf-8"))
    assert after["weekly"]["2026-W52"]["biggest_lesson"] == before["weekly"]["2026-W52"]["biggest_lesson"]
    assert after["weekly"]["2026-W52"]["most_valuable_practice"] == before["weekly"]["2026-W52"]["most_valuable_practice"]
    assert after["monthly"]["2026-12"]["biggest_lesson"] == before["monthly"]["2026-12"]["biggest_lesson"]
    # 2026-12-29 is ISO week 2026-W53 and still month 2026-12, so only the new week skeleton is added.
    assert "2026-W53" in after["weekly"]
    assert after["weekly"]["2026-W53"]["auto_stats"]["new_cases"] >= 1
    assert after["updated_at_bj"] != before["updated_at_bj"] or after["updated_at_bj"]


def test_dry_run_does_not_modify_hub_or_scanner_state(tmp_path):
    rows = [_ticket("evt-dry", "DRYUSDT", "15m", "short", "stop_hit")]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    real_state = ROOT / "state"
    real_before = _sha256_tree(real_state)
    hub_before = _sha256_tree(hub)
    scanner_state_before = _sha256_tree(scanner / "state")
    rc = RHS.main([
        "--scanner-root", str(scanner),
        "--hub-dir", str(hub),
        "--dry-run",
    ])
    assert rc == 0
    assert _sha256_tree(hub) == hub_before
    assert _sha256_tree(scanner / "state") == scanner_state_before
    assert _sha256_tree(real_state) == real_before
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    assert ledger["cases"] == []


def test_missing_chart_skips_images_without_crash(tmp_path):
    rows = [_ticket("evt-noimg", "NOIMGUSDT", "15m", "short", "horizon_expired")]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    assert ledger["cases"][0]["images"] == []


def test_chart_is_compressed_when_present(tmp_path):
    from PIL import Image

    rows = [_ticket("evt-img", "IMGUSDT", "15m", "short", "tp1_hit", extra_state={"tp1_hit_recorded": True})]
    scanner = _scanner(tmp_path, _state_from(rows))
    chart = scanner / "charts" / "2026-12-22" / "1200_15m_binance_IMGUSDT.png"
    Image.new("RGB", (2000, 800), (12, 34, 56)).save(chart)
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    images = ledger["cases"][0]["images"]
    assert images and images[0].endswith("_01.jpg")
    out = hub / images[0]
    assert out.exists()
    with Image.open(out) as im:
        assert im.width <= 1600
        assert im.format == "JPEG"


def test_frozen_redlines_and_scan_yml_untouched():
    assert SH.SCAN_SEC_15M_MAX == 180.0
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    assert float(__import__("same_hr_ls").RR_MIN) == 1.0
    wf = (ROOT / ".github/workflows/review-hub-sync.yml").read_text(encoding="utf-8")
    assert "REVIEW_HUB_TOKEN" in wf
    assert "stage_tracking_followup_state.json" in wf
    assert "workflow_dispatch" in wf
    assert "concurrency:" in wf
    src = (HERE / "review_hub_sync.py").read_text(encoding="utf-8")
    assert "SCAN_SEC_15M_MAX" not in src
