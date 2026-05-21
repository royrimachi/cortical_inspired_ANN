"""Minimal protocol for future challenges (extend per task)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass
class ChallengeRunResult:
    """Lightweight result bag from a challenge training run."""

    output_dir: Path
    metrics: dict[str, Any]


class ChallengeRunner(Protocol):
    def run(self, output_dir: Path) -> ChallengeRunResult: ...
