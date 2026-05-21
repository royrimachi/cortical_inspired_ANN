"""nn_model_artificial must not import nn_model.v2."""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "src" / "nn_model_artificial"


def test_no_imports_from_nn_model_v2() -> None:
    forbidden = ("nn_model.v2", "from nn_model import")
    for path in PKG.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        "nn_model.v2"
                    ), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("nn_model.v2"), f"{path.name} imports from {mod}"
