"""Official constants the hashed five-wave notify gate imports.

``five_wave_notify_gate.py`` (情形甲) reads ``RR_MIN`` and ``STOP_ATR`` from this
module. Those values are the already-cutover production constants and must not
be retuned:

  RR_MIN = 1.0
  STOP_ATR = 0.5   # official stop uses right-shoulder high + 0.5 × break-bar ATR

The production same-bar collector (companion neck breaks, ``finalize_row``,
``collect_same_hr_ls``) is not in this GitHub sync. It was not part of the
2026-12-05 情形乙 notify-gate delivery set. Do not stub those functions: a
silent no-op would change the same-bar hard errors. Callers that need them
are not wired on this branch.
"""
from __future__ import annotations

RR_MIN = 1.0
STOP_ATR = 0.5
