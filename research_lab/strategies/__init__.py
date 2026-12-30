"""Strategy plugin registry. Discovers modules that declare NAME + generate_signals."""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Any

from research_lab.strategies.base import SignalIntent

_SKIP = {"base"}


def _iter_plugin_modules() -> list[ModuleType]:
    package = importlib.import_module("research_lab.strategies")
    modules: list[ModuleType] = []
    for info in pkgutil.iter_modules(package.__path__):
        if info.name in _SKIP or info.name.startswith("_"):
            continue
        modules.append(importlib.import_module(f"research_lab.strategies.{info.name}"))
    return modules


def list_strategies() -> dict[str, ModuleType]:
    found: dict[str, ModuleType] = {}
    for mod in _iter_plugin_modules():
        name = getattr(mod, "NAME", None)
        if not name or not hasattr(mod, "generate_signals"):
            continue
        found[str(name)] = mod
        found[mod.__name__.rsplit(".", 1)[-1]] = mod
    return found


def get_strategy(name: str) -> ModuleType:
    registry = list_strategies()
    if name not in registry:
        known = sorted({getattr(m, "NAME", k) for k, m in registry.items()})
        raise KeyError(f"unknown strategy {name!r}; known: {known}")
    return registry[name]


def resolve_params(mod: ModuleType, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    params = dict(getattr(mod, "DEFAULT_PARAMS", {}) or {})
    if overrides:
        params.update(overrides)
    return params


__all__ = [
    "SignalIntent",
    "get_strategy",
    "list_strategies",
    "resolve_params",
]
