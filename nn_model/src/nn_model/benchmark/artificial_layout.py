"""Path layout for artificial benchmark runs (PC2 / thesis suites).

Final H512 BIO/ART comparisons use ``nn_model.run_layout`` (canonical
``runs/artificial/{gru|rnn}/H512/p*/{B}/<run_id>/``), not this suite layout.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

MatchLabel = Literal["A", "B"]

_NN_MODEL_ROOT = Path(__file__).resolve().parents[3]
_SUITE_DIR_RE = re.compile(r"^p(\d+)_(A|B)(?:_(?P<date>\d{8}))?$")

MATCH_FROM_TARGET = {
    "trainable_A": "A",
    "gradient_active_B": "B",
}


def match_label(param_match_target: str) -> MatchLabel:
    label = MATCH_FROM_TARGET.get(str(param_match_target))
    if label is None:
        raise ValueError(f"unknown param_match_target for layout: {param_match_target!r}")
    return label  # type: ignore[return-value]


def suite_tag(pixels_per_step: int, match: MatchLabel, suite_date: str) -> str:
    return f"p{pixels_per_step}_{match}_{suite_date}"


def suite_dir(
    pixels_per_step: int,
    match: MatchLabel,
    suite_date: str,
    *,
    root: Path | None = None,
) -> Path:
    """Aggregate folder: manifest, eval, reports, run.log."""
    base = (root or _NN_MODEL_ROOT) / "runs" / "artificial" / "suites"
    return base / suite_tag(pixels_per_step, match, suite_date)


def checkpoint_root(
    family: str,
    match: MatchLabel,
    pixels_per_step: int,
    suite_date: str,
    *,
    root: Path | None = None,
) -> Path:
    """Per-family checkpoint tree: runs/artificial/{gru|rnn}/{A|B}/p{p}_{date}/."""
    if family not in ("gru", "rnn"):
        raise ValueError(f"checkpoint_root expects gru or rnn, got {family!r}")
    base = (root or _NN_MODEL_ROOT) / "runs" / "artificial" / family / match
    return base / f"p{pixels_per_step}_{suite_date}"


def parse_suite_dir(path: Path) -> tuple[int, MatchLabel, str] | None:
    """Parse runs/artificial/suites/p16_A_20260525 -> (16, A, 20260525)."""
    m = _SUITE_DIR_RE.match(path.name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2), m.group(3) or ""  # type: ignore[return-value]


def uses_artificial_v2(protocol) -> bool:
    return getattr(protocol, "output_layout", "benchmark") == "artificial_v2"
