"""Resolve frozen cortical reference runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_NN_MODEL_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REFS = _NN_MODEL_ROOT / "runs" / "benchmark" / "refs.json"


def load_refs(path: Path | None = None) -> dict[str, str]:
    p = Path(path or DEFAULT_REFS).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"missing refs file {p}")
    raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for k, v in raw.items():
        if k == "notes" or not isinstance(v, str):
            continue
        rel = Path(v)
        resolved = ( _NN_MODEL_ROOT / rel).resolve() if not rel.is_absolute() else rel.resolve()
        out[k] = str(resolved)
    return out


def resolve_cortical_ref(key: str, refs: dict[str, str] | None = None) -> Path:
    refs = refs or load_refs()
    if key not in refs:
        raise KeyError(f"unknown ref key {key!r}; have {list(refs)}")
    p = Path(refs[key])
    if not (p / "config.json").is_file():
        raise FileNotFoundError(f"cortical ref missing config.json: {p}")
    return p
