import ast
import inspect

from nn_model_biological.common.dense_gates import DenseGateStack
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell


def _has_for_over_blocks(source: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and child.value == 92:
                    return True
    return False


def test_dense_gate_forward_no_block_key_loop():
    src = inspect.getsource(DenseGateStack.project)
    assert "for s in" not in src
    assert "w_bio_blocks" not in src


def test_cell_forward_no_block_dict_loop():
    src = inspect.getsource(CorticallyGatedResidualGRUCell.forward)
    assert "w_bio_blocks" not in src
    assert "for s in range" not in src
