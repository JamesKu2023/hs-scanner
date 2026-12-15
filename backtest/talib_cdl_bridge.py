"""Call vendored libta-lib CDL_* (exact TA-Lib 0.6.x semantics). Soft-gap is NOT applied here."""
from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_CAND = _HERE.parent
_LIB_CANDIDATES = [
    _CAND / "lib" / "libta-lib.so",
    Path("/usr/lib/libta-lib.so"),
    Path("/usr/lib/libta-lib.so.0.6.4"),
]

# Default optInPenetration in TA-Lib abstract / Python binding is 0.3
_PENETRATION_DEFAULT = 0.3
_PENETRATION_FUNCS = {
    "CDLABANDONEDBABY",
    "CDLDARKCLOUDCOVER",
    "CDLEVENINGDOJISTAR",
    "CDLEVENINGSTAR",
    "CDLMATHOLD",
    "CDLMORNINGDOJISTAR",
    "CDLMORNINGSTAR",
}

_CDL_NAMES = [
    "CDL2CROWS","CDL3BLACKCROWS","CDL3INSIDE","CDL3LINESTRIKE","CDL3OUTSIDE",
    "CDL3STARSINSOUTH","CDL3WHITESOLDIERS","CDLABANDONEDBABY","CDLADVANCEBLOCK",
    "CDLBELTHOLD","CDLBREAKAWAY","CDLCLOSINGMARUBOZU","CDLCONCEALBABYSWALL",
    "CDLCOUNTERATTACK","CDLDARKCLOUDCOVER","CDLDOJI","CDLDOJISTAR","CDLDRAGONFLYDOJI",
    "CDLENGULFING","CDLEVENINGDOJISTAR","CDLEVENINGSTAR","CDLGAPSIDESIDEWHITE",
    "CDLGRAVESTONEDOJI","CDLHAMMER","CDLHANGINGMAN","CDLHARAMI","CDLHARAMICROSS",
    "CDLHIGHWAVE","CDLHIKKAKE","CDLHIKKAKEMOD","CDLHOMINGPIGEON","CDLIDENTICAL3CROWS",
    "CDLINNECK","CDLINVERTEDHAMMER","CDLKICKING","CDLKICKINGBYLENGTH","CDLLADDERBOTTOM",
    "CDLLONGLEGGEDDOJI","CDLLONGLINE","CDLMARUBOZU","CDLMATCHINGLOW","CDLMATHOLD",
    "CDLMORNINGDOJISTAR","CDLMORNINGSTAR","CDLONNECK","CDLPIERCING","CDLRICKSHAWMAN",
    "CDLRISEFALL3METHODS","CDLSEPARATINGLINES","CDLSHOOTINGSTAR","CDLSHORTLINE",
    "CDLSPINNINGTOP","CDLSTALLEDPATTERN","CDLSTICKSANDWICH","CDLTAKURI","CDLTASUKIGAP",
    "CDLTHRUSTING","CDLTRISTAR","CDLUNIQUE3RIVER","CDLUPSIDEGAP2CROWS","CDLXSIDEGAP3METHODS",
]

_lib = None
_fns = {}
_SERIES_CACHE: dict = {}


def available() -> bool:
    return _load() is not None

# TALIB_REQUIRE_HARD_FAIL_T509

class TalibLibraryMissing(RuntimeError):
    """候选缺 vendored libta-lib 时明确失败，禁止静默退回纯 Python。"""


def require(path_hint: str | None = None) -> None:
    """Raise TalibLibraryMissing if vendored/system libta-lib cannot load."""
    if available():
        return
    tried = ", ".join(str(p) for p in _LIB_CANDIDATES)
    hint = path_hint or str(_CAND / "lib" / "libta-lib.so")
    raise TalibLibraryMissing(
        "缺 libta-lib，禁止静默退回纯 Python。"
        f"切产必须带上候选 lib（期望 {hint}）；已尝试: {tried}"
    )



def _load():
    global _lib
    if _lib is not None:
        return _lib
    for p in _LIB_CANDIDATES:
        if not p.exists():
            continue
        try:
            _lib = ctypes.CDLL(str(p))
            break
        except OSError:
            _lib = None
    if _lib is None:
        return None
    if hasattr(_lib, "TA_Initialize"):
        _lib.TA_Initialize.restype = ctypes.c_int
        _lib.TA_Initialize()
    for name in _CDL_NAMES:
        fn = getattr(_lib, f"TA_{name}", None)
        if fn is None:
            continue
        if name in _PENETRATION_FUNCS:
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
        else:
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
        fn.restype = ctypes.c_int
        _fns[name] = fn
    return _lib


def cdl_series(name: str, o, h, l, c, *, penetration: float = _PENETRATION_DEFAULT) -> np.ndarray:
    require()
    o = np.ascontiguousarray(o, dtype=np.float64)
    h = np.ascontiguousarray(h, dtype=np.float64)
    l = np.ascontiguousarray(l, dtype=np.float64)
    c = np.ascontiguousarray(c, dtype=np.float64)
    cache_key = (name, o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, o.shape[0], float(penetration))
    hit = _SERIES_CACHE.get(cache_key)
    if hit is not None:
        return hit
    out = _cdl_series_uncached(name, o, h, l, c, penetration=penetration)
    _SERIES_CACHE[cache_key] = out
    if len(_SERIES_CACHE) > 512:
        _SERIES_CACHE.clear()
    return out


def _cdl_series_uncached(name: str, o, h, l, c, *, penetration: float) -> np.ndarray:
    n = len(c)
    out = np.zeros(n, dtype=np.int32)
    fn = _fns.get(name)
    if fn is None or n == 0:
        return out
    out_beg = ctypes.c_int(0)
    out_n = ctypes.c_int(0)
    buf = (ctypes.c_int * n)()
    op = o.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    hp = h.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lp = l.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cp = c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    if name in _PENETRATION_FUNCS:
        rc = fn(0, n - 1, op, hp, lp, cp, float(penetration),
                ctypes.byref(out_beg), ctypes.byref(out_n), buf)
    else:
        rc = fn(0, n - 1, op, hp, lp, cp,
                ctypes.byref(out_beg), ctypes.byref(out_n), buf)
    if rc != 0:
        return out
    beg = int(out_beg.value)
    nb = int(out_n.value)
    for j in range(nb):
        out[beg + j] = int(buf[j])
    return out


def all_cdl_series(o, h, l, c) -> dict[str, np.ndarray]:
    require()
    return {name: cdl_series(name, o, h, l, c) for name in _CDL_NAMES}


def value_at(name: str, o, h, l, c, i: int) -> int:
    require()
    if i < 0 or i >= len(c):
        return 0
    return int(cdl_series(name, o, h, l, c)[i])
