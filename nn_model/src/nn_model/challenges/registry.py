"""Optional challenge name registry for CLIs."""

from __future__ import annotations

from typing import Callable

_RUNNERS: dict[str, Callable[..., object]] = {}


def register(name: str, fn: Callable[..., object]) -> None:
    _RUNNERS[name] = fn


def get(name: str) -> Callable[..., object]:
    if name not in _RUNNERS:
        raise KeyError(f"unknown challenge {name!r}; known={sorted(_RUNNERS)}")
    return _RUNNERS[name]
