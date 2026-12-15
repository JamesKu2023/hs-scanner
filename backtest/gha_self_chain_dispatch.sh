#!/usr/bin/env bash
# Self-chain entrypoint. Does not read or send webhook secrets.
# Usage: gha_self_chain_dispatch.sh {dispatch|wait|guard}
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmd="${1:-dispatch}"
exec python backtest/gha_self_chain.py "$cmd"
