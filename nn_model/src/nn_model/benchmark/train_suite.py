"""Train parameter-matched artificial baselines for a benchmark suite."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nn_model.benchmark.artificial_layout import (
    checkpoint_root,
    match_label,
    parse_suite_dir,
    uses_artificial_v2,
)
from nn_model.benchmark.param_ledger import ledger_cortical, match_target_count
from nn_model.benchmark.protocol import BenchmarkProtocol
from nn_model.benchmark.refs import resolve_cortical_ref

_NN_MODEL_ROOT = Path(__file__).resolve().parents[3]


def suite_output_root(protocol: BenchmarkProtocol) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d")
    return _NN_MODEL_ROOT / "runs" / "benchmark" / f"{protocol.suite_id}_{ts}"


def run_train_suite(
    protocol: BenchmarkProtocol,
    *,
    suite_dir: Path | None = None,
    refs_path: Path | None = None,
) -> dict[str, Any]:
    """Train GRU/RNN matched to cortical ref; record cortical path in manifest."""
    from nn_model_artificial.config import RunSpec
    from nn_model_artificial.device import resolve_device
    from nn_model_artificial.experiment import run_experiment
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
    from nn_model_artificial.param_match import ModelType, solve_hidden_size
    from nn_model.benchmark.param_ledger import ledger_artificial
    from nn_model_biological.common.eval import load_run_config
    from nn_model_biological.common.task_model import PMNISTBioModel

    out = Path(suite_dir or suite_output_root(protocol)).resolve()
    out.mkdir(parents=True, exist_ok=True)

    from nn_model.benchmark.refs import load_refs

    refs = load_refs(Path(refs_path) if refs_path else None)
    cortical_dir = resolve_cortical_ref(protocol.cortical_ref_key, refs)
    cortical_link = out / "cortical"
    if not cortical_link.exists():
        cortical_link.symlink_to(cortical_dir, target_is_directory=True)

    ref_cfg = json.loads((cortical_dir / "config.json").read_text(encoding="utf-8"))
    v2_cfg, _ = load_run_config(cortical_dir)
    v2_model = PMNISTBioModel.from_artifacts(v2_cfg.cell.artifacts_dir, v2_cfg, device="cpu")
    ref_ledger = ledger_cortical(v2_model)
    match_target = str(protocol.param_match_target)
    target = match_target_count(ref_ledger, match_target)
    cortical_epochs = int(ref_cfg.get("epochs", 50))

    p_step = int(ref_cfg.get("pixels_per_step", protocol.pixels_per_step))
    cache_path = Path(ref_cfg.get("cache_path", "")).resolve()
    if not cache_path.is_file():
        cache_path = Path(ref_cfg["cell"]["artifacts_dir"]) / f"pmnist_cache_p{p_step}.pt"

    input_dim = int(ref_cfg.get("input_dim", p_step))
    num_classes = int(ref_cfg.get("num_classes", 10))
    dev = resolve_device(protocol.device)

    family_runs: dict[str, str] = {"cortical": str(cortical_dir)}
    baseline_ledgers: dict[str, dict] = {}
    checkpoint_roots: dict[str, str] = {}
    layout_v2 = uses_artificial_v2(protocol)
    parsed = parse_suite_dir(out) if layout_v2 else None
    suite_date = parsed[2] if parsed and parsed[2] else None
    match_lbl = match_label(match_target) if layout_v2 else None

    for fam in protocol.train_families:
        if fam not in ("gru", "rnn"):
            continue
        model_type: ModelType = fam
        h, actual, delta = solve_hidden_size(
            target,
            model_type=model_type,
            input_dim=input_dim,
            num_classes=num_classes,
        )
        if model_type == "gru":
            art_probe = BaselineGRUModel(input_dim, h, num_classes=num_classes)
        else:
            art_probe = BaselineRNNModel(input_dim, h, num_classes=num_classes)
        art_ledger = ledger_artificial(art_probe, family=fam)

        if layout_v2:
            if parsed is None or not suite_date:
                raise ValueError(
                    f"artificial_v2 layout requires suite_dir name p{{p}}_{{A|B}}_{{YYYYMMDD}}, got {out.name!r}"
                )
            fam_root = checkpoint_root(fam, match_lbl, p_step, suite_date)
        else:
            fam_root = out / fam
        fam_root.mkdir(parents=True, exist_ok=True)
        checkpoint_roots[fam] = str(fam_root)
        spec = RunSpec(
            run_id=f"bench_{fam}",
            pixels_per_step=p_step,
            lr=float(ref_cfg.get("lr", 1e-3)),
            epochs=int(
                protocol.epochs_override
                if protocol.epochs_override is not None
                else ref_cfg.get("epochs", 50)
            ),
            batch_size=int(ref_cfg.get("batch_size", 64)),
            weight_decay=float(ref_cfg.get("weight_decay", 0.01)),
            grad_clip_max=float(ref_cfg.get("grad_clip_max", 0.0)),
            seed=int(ref_cfg.get("seed", 0)),
            max_train_batches=protocol.max_train_batches,
            max_val_batches=protocol.max_val_batches,
            reference_run_dir=cortical_dir,
            target_trainable=target,
            run_name=f"EXP_bench_{protocol.suite_id}_{fam}",
        )
        result = run_experiment(
            spec,
            cache_path=cache_path,
            hidden_size=h,
            reference_trainable=target,
            model_type=model_type,
            runs_root=fam_root,
            device=dev,
            param_ledger={
                "reference": ref_ledger.to_ab_dict(),
                "baseline": art_ledger.to_ab_dict(),
            },
        )
        baseline_ledgers[fam] = {
            **art_ledger.to_ab_dict(),
            "hidden_size": h,
            "param_match_delta": int(result.baseline_trainable - result.reference_trainable),
        }
        family_runs[fam] = str(result.output_dir)
        print(f"[train_suite] {fam} -> {result.output_dir} best_val={result.best_val_acc:.4f}")

    art_epochs = int(
        protocol.epochs_override
        if protocol.epochs_override is not None
        else ref_cfg.get("epochs", 50)
    )
    manifest: dict[str, Any] = {
        "suite_id": protocol.suite_id,
        "pixels_per_step": p_step,
        "cortical_ref": str(cortical_dir),
        "param_match_target": match_target,
        "output_layout": protocol.output_layout,
        "param_ledger_reference": ref_ledger.to_ab_dict(),
        "param_ledger_baselines": baseline_ledgers,
        "family_runs": family_runs,
        "target_trainable_A": int(ref_ledger.trainable),
        "target_gradient_active_B": int(ref_ledger.gradient_active),
        "match_target_count": target,
        "cortical_epochs_trained": cortical_epochs,
        "artificial_epochs_trained": art_epochs,
        "epochs": art_epochs,
    }
    if layout_v2 and parsed and suite_date:
        manifest["suite_tag"] = out.name
        manifest["match_label"] = match_lbl
        manifest["suite_date"] = suite_date
        manifest["checkpoint_roots"] = checkpoint_roots
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
