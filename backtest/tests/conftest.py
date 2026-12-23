"""Keep unit tests offline: live re-fetch and stage flush are production-only defaults."""
from __future__ import annotations

import os

os.environ.setdefault("HS_LIVE_VERIFY", "0")
os.environ.setdefault("HS_STAGE_FLUSH", "0")
os.environ.setdefault("HS_KLINE_CACHE", "0")
os.environ.setdefault("HS_TELEGRAM_ENABLED", "0")
os.environ.setdefault("HS_BIG_MONEY_ENABLED", "0")
os.environ.setdefault("HS_BIG_MONEY_OFFLINE", "1")
