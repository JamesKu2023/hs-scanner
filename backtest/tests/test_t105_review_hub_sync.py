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
    assert "tail_wave_chase" not in by_eid["evt-fib"]["error_tags"]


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
    assert "--since-date 2026-12-22" in wf
    src = (HERE / "review_hub_sync.py").read_text(encoding="utf-8")
    assert "SCAN_SEC_15M_MAX" not in src


def test_review_hub_sync_auto_trigger_not_only_skip_ci_state_push():
    """State writers push [skip ci] with GITHUB_TOKEN, so push cannot auto-sync."""
    wf = (ROOT / ".github/workflows/review-hub-sync.yml").read_text(encoding="utf-8")
    chain = (ROOT / ".github/workflows/scan_chain.yml").read_text(encoding="utf-8")
    watch = (ROOT / ".github/workflows/stage-watch-fast.yml").read_text(encoding="utf-8")
    watch_py = (HERE / "gha_stage_watch.py").read_text(encoding="utf-8")
    scan_yml = (ROOT / ".github/workflows/scan.yml").read_text(encoding="utf-8")

    assert "workflow_dispatch" in wf
    assert "workflow_run:" in wf
    assert "hs-scan-chain" in wf
    assert "hs-stage-watch-fast" in wf
    assert "types: [completed]" in wf
    assert "github.event.workflow_run.conclusion == 'success'" in wf
    assert "github.event.repository.default_branch" in wf

    # Auto-run must not be reintroduced as a clock, and skip-ci must stay so
    # state commits do not start tests or other push workflows.
    assert "\nschedule:" not in wf
    assert "cron:" not in wf
    assert "[skip ci]" in chain
    assert "[skip ci]" in watch_py
    assert 'HS_PUSH_DISABLED: "1"' in scan_yml
    # GITHUB_TOKEN self-chain runs do not emit workflow_run, so each writer
    # must POST a non-blocking workflow_dispatch to review-hub-sync.yml.
    for writer in (chain, watch):
        assert "review-hub-sync.yml/dispatches" in writer
        assert "continue-on-error: true" in writer
        assert '{"ref":"main"}' in writer
        assert "|| true" in writer
        assert "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in writer
    assert "gh workflow run" not in chain
    assert "gh workflow run" not in watch


def test_duplicate_skip_does_not_write_orphan_charts(tmp_path):
    from PIL import Image

    existing = [{
        "case_id": "T02",
        "category": "failure_lesson",
        "ledger_type": "official_oos",
        "symbol": "SHIB (1000SHIBUSDT / SHIB-USDT-SWAP)",
        "tf": "15m",
        "side": "倒头肩做多",
        "date": "2026-12-22",
        "error_tags": [],
        "images": [],
    }]
    rows = [_ticket("evt-shib-bn", "1000SHIBUSDT", "15m", "long", "rs_reclaim_failed")]
    scanner = _scanner(tmp_path, _state_from(rows))
    Image.new("RGB", (800, 400), (1, 2, 3)).save(
        scanner / "charts" / "2026-12-22" / "1046_15m_binance_1000SHIBUSDT_ihs.png"
    )
    hub = _hub(tmp_path, cases=existing)
    before = list((hub / "assets" / "charts").glob("*"))
    report = RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    after = list((hub / "assets" / "charts").glob("*"))
    assert report["added"] == []
    assert after == before
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    assert [c["case_id"] for c in ledger["cases"]] == ["T02"]


def test_chart_match_is_exchange_strict_and_sorted_by_filename_time(tmp_path):
    from PIL import Image
    import os
    import time

    rows = [_ticket("evt-vvv", "VVVUSDT", "15m", "short", "missed_reached_fib10")]
    scanner = _scanner(tmp_path, _state_from(rows))
    older = scanner / "charts" / "2026-12-22" / "0817_15m_VVVUSDT_retest.png"
    newer_okx = scanner / "charts" / "2026-12-22" / "1647_15m_okx_VVV-USDT-SWAP_retest.png"
    later_bn = scanner / "charts" / "2026-12-22" / "1201_15m_binance_VVVUSDT_retest.png"
    Image.new("RGB", (640, 320), (10, 20, 30)).save(older)
    Image.new("RGB", (640, 320), (40, 50, 60)).save(newer_okx)
    Image.new("RGB", (640, 320), (70, 80, 90)).save(later_bn)
    # Make the OKX file look newest by mtime; matching must ignore mtime.
    now = time.time()
    os.utime(older, (now - 30, now - 30))
    os.utime(later_bn, (now - 20, now - 20))
    os.utime(newer_okx, (now, now))
    picked = RHS.find_chart(scanner, {"symbol": "VVVUSDT", "tf": "15m", "exchange": "binance"}, "2026-12-22")
    assert picked is not None
    assert picked.name == "1201_15m_binance_VVVUSDT_retest.png"
    okx_pick = RHS.find_chart(
        scanner, {"symbol": "VVV-USDT-SWAP", "tf": "15m", "exchange": "okx"}, "2026-12-22"
    )
    assert okx_pick is not None
    assert "okx" in okx_pick.name.lower() or "swap" in okx_pick.name.lower()
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    case = ledger["cases"][0]
    assert case["images"]
    assert "扫描期" in case["summary"]
    assert "不是终态实时抓图" in case["summary"]


def test_missed_fib10_and_already_realized_do_not_auto_tag_tail_wave(tmp_path):
    rows = [
        _ticket("evt-fib", "FIBUSDT", "15m", "short", "missed_reached_fib10", extra_state={"reached_fib10": True}),
        _ticket("evt-real", "REALUSDT", "15m", "long", "already_realized"),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    for case in ledger["cases"]:
        assert "tail_wave_chase" not in case["error_tags"]
        assert case["category"] == "good_imperfect"


def test_since_date_skips_historical_backfill_and_noop_does_not_refresh_timestamps(tmp_path):
    rows = [
        _ticket("evt-old", "OLDUSDT", "15m", "short", "horizon_expired", date="2026-12-18"),
        _ticket("evt-new", "NEWUSDT", "15m", "short", "stop_hit", date="2026-12-22"),
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    report = RHS.sync_review_hub(
        scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22"
    )
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    eids = {c.get("source_event_id") for c in ledger["cases"]}
    assert "evt-old" not in eids
    assert "evt-new" in eids
    assert report["added"]
    stamps = {
        name: json.loads((hub / "data" / name).read_text(encoding="utf-8"))["updated_at_bj"]
        for name in ("review_ledger.json", "lesson_rules.json", "periodic_summaries.json")
    }
    hashes = {name: (hub / "data" / name).read_bytes() for name in stamps}
    report2 = RHS.sync_review_hub(
        scanner_root=scanner, hub_dir=hub, dry_run=False, since_date="2026-12-22"
    )
    assert report2["added"] == []
    assert report2["wrote"] is False
    for name, blob in hashes.items():
        assert (hub / "data" / name).read_bytes() == blob
        assert json.loads((hub / "data" / name).read_text(encoding="utf-8"))["updated_at_bj"] == stamps[name]


def test_recalculate_rules_orders_by_date_not_append_order():
    rules = {
        "schema_version": "2.0",
        "rules": [{"tag": "recent_tag", "count": 0, "status": "red", "case_ids": []}],
    }
    cases = [
        {"case_id": "NEW", "date": "2026-12-22", "error_tags": ["recent_tag"]},
        {"case_id": "MID", "date": "2026-12-21", "error_tags": []},
        {"case_id": "OLD", "date": "2026-12-18", "error_tags": []},
    ]
    out = RHS.recalculate_rules(cases, rules, "2026-12-22 18:00 (UTC+8)")
    rule = out["rules"][0]
    # Chronological order is OLD, MID, NEW so the hit is last and streak is 0.
    assert rule["zero_recurrence_streak"] == 0
    assert rule["status"] == "red"


def test_chinese_fund_phrases_are_sanitized():
    dirty = "余额 1234.5，USDT 余额 500，保证金 20u，可用余额 88.8 USDT"
    clean = RHS.sanitize_text(dirty)
    for token in ("1234.5", "500", "20u", "88.8"):
        assert token not in clean
    assert "ENAUSDT" == RHS.sanitize_text("ENAUSDT")


def test_horizon_expired_after_tp1_is_imperfect_with_accurate_copy(tmp_path):
    rows = [
        _ticket(
            "evt-morpho", "MORPHOUSDT", "15m", "long", "horizon_expired",
            extra_state={"tp1_hit_recorded": True, "reached_fib10": True},
        )
    ]
    scanner = _scanner(tmp_path, _state_from(rows))
    hub = _hub(tmp_path)
    RHS.sync_review_hub(scanner_root=scanner, hub_dir=hub, dry_run=False)
    ledger = json.loads((hub / "data" / "review_ledger.json").read_text(encoding="utf-8"))
    case = ledger["cases"][0]
    assert case["category"] == "good_imperfect"
    blob = json.dumps(case, ensure_ascii=False)
    assert "已触 TP1 后到期收口（horizon_expired）" in blob
    assert "命中止盈（horizon_expired）" not in blob
