"""Telegram Bot API zero-token-log direct push (single source of truth).

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment.
Never prints, logs, embeds, or returns those secrets. Transport errors are
best-effort: callers always get a structured result and this module never raises
into the scanner / stage-watch job.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

CAPTION_LIMIT = 1024
MESSAGE_LIMIT = 4096
API_HOST = "https://api.telegram.org"
_TOKEN_IN_URL = re.compile(r"bot[^/\s]+", re.I)
_SECRET_ASSIGN = re.compile(
    r"(TELEGRAM_BOT_TOKEN|TELEGRAM_CHAT_ID|bot_token|chat_id)\s*[=:]\s*\S+",
    re.I,
)

HttpPost = Callable[..., tuple[int, str]]


def telegram_enabled(env: dict | None = None) -> bool:
    src = env if env is not None else os.environ
    flag = str(src.get("HS_TELEGRAM_ENABLED", "")).strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    token = str(src.get("TELEGRAM_BOT_TOKEN", "")).strip()
    chat = str(src.get("TELEGRAM_CHAT_ID", "")).strip()
    return bool(token and chat)


def _credentials(env: dict | None = None) -> tuple[str, str]:
    src = env if env is not None else os.environ
    return (
        str(src.get("TELEGRAM_BOT_TOKEN", "")).strip(),
        str(src.get("TELEGRAM_CHAT_ID", "")).strip(),
    )


def redact_secrets(text: str, env: dict | None = None) -> str:
    """Strip bot token, chat id, and Telegram bot URLs from any log/error text."""
    out = str(text or "")
    token, chat = _credentials(env)
    if token:
        out = out.replace(token, "[redacted-token]")
    if chat:
        out = out.replace(chat, "[redacted-chat]")
    out = _TOKEN_IN_URL.sub("bot[redacted]", out)
    out = _SECRET_ASSIGN.sub(r"\1=[redacted]", out)
    out = out.replace(API_HOST, "https://api.telegram.org")
    return out


def chunk_text(text: str, limit: int) -> list[str]:
    body = str(text or "")
    if not body:
        return [""]
    if len(body) <= limit:
        return [body]
    chunks: list[str] = []
    rest = body
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit)
        if cut < max(1, limit // 2):
            cut = limit
        chunks.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    return chunks


def concise_caption(text: str) -> str:
    body = str(text or "").strip()
    first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "头肩通知")
    suffix = "（全文见下条）"
    room = CAPTION_LIMIT - len(suffix)
    if len(first) > room:
        first = first[: max(0, room - 1)] + "…"
    caption = first + suffix
    return caption[:CAPTION_LIMIT]


def _log(log, msg: str, env: dict | None = None) -> None:
    line = redact_secrets(msg, env)
    try:
        if log:
            log(line)
        else:
            print(line, flush=True)
    except Exception:  # noqa: BLE001
        pass


def _default_http_post(url: str, *, data: bytes, headers: dict, timeout: float = 30.0) -> tuple[int, str]:
    req = Request(url, data=data, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return int(getattr(resp, "status", 200) or 200), raw
    except HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            raw = str(e.reason or "")
        return int(e.code or 0), raw
    except URLError as e:
        raise RuntimeError(f"network:{type(e).__name__}") from None


def _api_url(method: str, token: str) -> str:
    return f"{API_HOST}/bot{token}/{method}"


def _multipart(fields: dict[str, str], files: list[tuple[str, Path]]) -> tuple[bytes, str]:
    boundary = "----hs" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for field, path in files:
        filename = path.name or "chart.png"
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(b"Content-Type: image/png\r\n\r\n")
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _ok_response(status: int, body: str) -> bool:
    if not (200 <= int(status or 0) < 300):
        return False
    try:
        data = json.loads(body or "{}")
    except ValueError:
        return True
    if isinstance(data, dict) and data.get("ok") is False:
        return False
    return True


def _extract_receipt(body: str) -> tuple[list, str | None]:
    """PR-1 J5: pull Telegram message_id(s) and server date from a successful response. Never raises."""
    ids: list = []
    delivered = None
    try:
        data = json.loads(body or "{}")
        res = data.get("result") if isinstance(data, dict) else None
        items = res if isinstance(res, list) else ([res] if isinstance(res, dict) else [])
        for it in items:
            if isinstance(it, dict) and it.get("message_id") is not None:
                ids.append(it.get("message_id"))
                if delivered is None and isinstance(it.get("date"), (int, float)):
                    from datetime import datetime, timezone
                    delivered = datetime.fromtimestamp(float(it["date"]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # noqa: BLE001
        pass
    return ids, delivered


def _note_receipt(receipt: dict | None, body: str) -> None:
    if receipt is None:
        return
    try:
        ids, delivered = _extract_receipt(body)
        receipt.setdefault("message_ids", []).extend(ids)
        if delivered and not receipt.get("delivered_utc"):
            receipt["delivered_utc"] = delivered
    except Exception:  # noqa: BLE001
        pass


def _post_json(method: str, payload: dict, *, token: str, http_post: HttpPost, env: dict | None,
              receipt: dict | None = None) -> tuple[bool, str]:
    try:
        import first_break_prep as _FBP
        raw = json.dumps(payload, ensure_ascii=False, default=_FBP.json_safe_default).encode("utf-8")
    except Exception:
        raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    status, body = http_post(
        _api_url(method, token),
        data=raw,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        timeout=30.0,
    )
    if _ok_response(status, body):
        _note_receipt(receipt, body)
        return True, ""
    excerpt = redact_secrets((body or "").replace("\n", " ")[:160], env)
    return False, f"http={status} body={excerpt}"


def _post_multipart(
    method: str,
    fields: dict[str, str],
    files: list[tuple[str, Path]],
    *,
    token: str,
    http_post: HttpPost,
    env: dict | None,
    receipt: dict | None = None,
) -> tuple[bool, str]:
    data, content_type = _multipart(fields, files)
    status, body = http_post(
        _api_url(method, token),
        data=data,
        headers={"Content-Type": content_type, "Accept": "application/json"},
        timeout=30.0,
    )
    if _ok_response(status, body):
        _note_receipt(receipt, body)
        return True, ""
    excerpt = redact_secrets((body or "").replace("\n", " ")[:160], env)
    return False, f"http={status} body={excerpt}"


def _existing_images(images) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for item in images or []:
        try:
            path = Path(item)
        except TypeError:
            continue
        if not path.is_file():
            continue
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _attach_receipt(result: dict, receipt: dict) -> None:
    """PR-1 J5: add message_id / delivered_utc keys. Existing keys are unchanged."""
    try:
        from datetime import datetime, timezone
        ids = list(receipt.get("message_ids") or [])
        result["message_ids"] = ids
        result["message_id"] = ids[0] if ids else None
        result["delivered_utc"] = receipt.get("delivered_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # noqa: BLE001
        pass


def send_telegram_notification(
    text: str,
    images=None,
    *,
    env: dict | None = None,
    http_post: HttpPost | None = None,
    log=None,
) -> dict:
    """Send Chinese text + optional chart PNG(s). Never raises. Never logs secrets."""
    result = {
        "ok": False,
        "skipped": False,
        "method": "",
        "chunks": 0,
        "images": 0,
        "error": "",
    }
    receipt: dict = {"message_ids": []}
    try:
        if not telegram_enabled(env):
            result["skipped"] = True
            result["error"] = "telegram_disabled_or_unconfigured"
            return result
        # T-132：最终 Telegram 出口 Fail-Closed。只看文案中的「形态淘汰」或四项评分全 0；
        # 无形态评分的系统健康自检 / 心跳 / 告警文案不受影响。
        try:
            import notify_guard as _NG
            _cull_why = _NG.telegram_text_cull_reason(str(text or ""))
        except Exception:  # noqa: BLE001
            _cull_why = ""
        if _cull_why:
            result["skipped"] = True
            result["error"] = f"tg_cull_guard:{_cull_why}"
            _log(log, f"[tg-cull-guard] telegram exit blocked reason={_cull_why}", env)
            return result
        token, chat_id = _credentials(env)
        poster = http_post or _default_http_post
        body = str(text or "").strip() or "头肩通知"
        paths = _existing_images(images)
        result["images"] = len(paths)

        if not paths:
            chunks = chunk_text(body, MESSAGE_LIMIT)
            result["method"] = "sendMessage"
            result["chunks"] = len(chunks)
            for chunk in chunks:
                ok, err = _post_json(
                    "sendMessage",
                    {"chat_id": chat_id, "text": chunk},
                    token=token,
                    http_post=poster,
                    env=env,
                    receipt=receipt,
                )
                if not ok:
                    result["error"] = err or "sendMessage_failed"
                    _log(log, f"[telegram] send_failed method=sendMessage err={result['error']}", env)
                    return result
            result["ok"] = True
            _attach_receipt(result, receipt)
            return result

        overflow = len(body) > CAPTION_LIMIT
        caption = concise_caption(body) if overflow else body

        if len(paths) == 1:
            result["method"] = "sendPhoto"
            ok, err = _post_multipart(
                "sendPhoto",
                {"chat_id": chat_id, "caption": caption},
                [("photo", paths[0])],
                token=token,
                http_post=poster,
                env=env,
                receipt=receipt,
            )
            if not ok:
                result["error"] = err or "sendPhoto_failed"
                _log(log, f"[telegram] send_failed method=sendPhoto err={result['error']}", env)
                return result
        else:
            result["method"] = "sendMediaGroup"
            media = []
            files = []
            for i, path in enumerate(paths[:10]):
                item = {"type": "photo", "media": f"attach://photo{i}"}
                if i == 0:
                    item["caption"] = caption
                media.append(item)
                files.append((f"photo{i}", path))
            ok, err = _post_multipart(
                "sendMediaGroup",
                {"chat_id": chat_id, "media": json.dumps(media, ensure_ascii=False)},
                files,
                token=token,
                http_post=poster,
                env=env,
                receipt=receipt,
            )
            if not ok:
                result["error"] = err or "sendMediaGroup_failed"
                _log(log, f"[telegram] send_failed method=sendMediaGroup err={result['error']}", env)
                return result

        if overflow:
            chunks = chunk_text(body, MESSAGE_LIMIT)
            result["chunks"] = len(chunks)
            for chunk in chunks:
                ok, err = _post_json(
                    "sendMessage",
                    {"chat_id": chat_id, "text": chunk},
                    token=token,
                    http_post=poster,
                    env=env,
                    receipt=receipt,
                )
                if not ok:
                    result["error"] = err or "caption_overflow_sendMessage_failed"
                    _log(log, f"[telegram] send_failed method=sendMessage err={result['error']}", env)
                    return result
        result["ok"] = True
        _attach_receipt(result, receipt)
        return result
    except Exception as e:  # noqa: BLE001
        result["error"] = redact_secrets(f"{type(e).__name__}", env)
        _log(log, f"[telegram] send_failed method={result.get('method') or 'unknown'} err={result['error']}", env)
        return result
