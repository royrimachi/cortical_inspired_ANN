"""Tests for Slurm multi-GPU support, shard isolation, preflight, finalizer, and MPS."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = NN_MODEL_ROOT / "scripts"
MANIFEST_PATH = NN_MODEL_ROOT / "grids" / "thesis_suite" / "thesis_manifest.json"
REF_TABLES_PATH = NN_MODEL_ROOT / "docs" / "generated" / "results_synthesis" / "tables.tex"


def _load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_mod_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_print_manifest_table_lists_all_45_runs(capsys: pytest.CaptureFixture[str]) -> None:
    tgm = _load_script("train_grid_manifest")
    rc = tgm.main(["--manifest", str(MANIFEST_PATH), "--print-manifest-table"])
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    expected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    assert len(lines) == len(expected) == 45
    assert lines[0].startswith("0\tart_gru_H512_p14_B8871\t")
    assert lines[44].startswith("44\trnn_bio_full_H512_p28_trainaug_noise020\t")


def test_shard_output_isolates_parallel_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tgm = _load_script("train_grid_manifest")
    manifest = tmp_path / "manifest.json"
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    manifest.write_text(json.dumps({"runs": rows[:2]}), encoding="utf-8")

    grid_dir = tmp_path / "grid"

    monkeypatch.setattr(tgm, "_validate_manifest_row", lambda r: None)
    monkeypatch.setattr(
        tgm,
        "_train_art",
        lambda r, out_dir, device_override=None: {
            "status": "ok",
            "best_val_acc": 0.9123,
            "best_epoch": 12,
            "device_override": device_override,
        },
    )

    rc0 = tgm.main(
        [
            "--manifest",
            str(manifest),
            "--grid-dir",
            str(grid_dir),
            "--index",
            "0",
            "--shard-output",
            "--force-retrain",
        ]
    )
    rc1 = tgm.main(
        [
            "--manifest",
            str(manifest),
            "--grid-dir",
            str(grid_dir),
            "--index",
            "1",
            "--shard-output",
            "--force-retrain",
        ]
    )
    assert rc0 == 0
    assert rc1 == 0
    assert not (grid_dir / "grid_summary.csv").exists()

    shard0 = grid_dir / "task_results" / f"{rows[0]['run_id']}.json"
    shard1 = grid_dir / "task_results" / f"{rows[1]['run_id']}.json"
    assert shard0.is_file()
    assert shard1.is_file()
    assert json.loads(shard0.read_text(encoding="utf-8"))["manifest_index"] == 0
    assert json.loads(shard1.read_text(encoding="utf-8"))["manifest_index"] == 1


def test_require_cuda_fails_fast_when_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tgm = _load_script("train_grid_manifest")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rc = tgm.main(
        [
            "--manifest",
            str(MANIFEST_PATH),
            "--grid-dir",
            str(tmp_path),
            "--index",
            "0",
            "--require-cuda",
        ]
    )
    assert rc == 4
    assert "torch.cuda.is_available() is False" in capsys.readouterr().err


def test_preflight_needs_tracks_pure_and_random_p28_independently() -> None:
    rts = _load_script("run_thesis_suite")
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    all_ids = [str(r["run_id"]) for r in rows]

    needs = rts._preflight_needs(all_ids)
    assert needs["pure"] is True
    assert needs["random"] is True
    assert needs["pmnist_pure"] == {14, 28}
    assert needs["pmnist_random"] == {28}
    assert needs["pfashion"] == {14, 28}


def test_finalize_merges_shards_and_parses_reference_tables(tmp_path: Path) -> None:
    fin = _load_script("finalize_thesis_suite")

    ref_entries = fin.parse_reference_tables(REF_TABLES_PATH)
    assert len(ref_entries) >= 16
    by_id = {e.run_id: e.ref_val_acc for e in ref_entries}
    assert by_id["gru_bio_H512_p28_fixedk_pure_builtin_baseline"] == pytest.approx(0.9454)
    assert by_id["art_gru_H512_p28_B11951"] == pytest.approx(0.9478)

    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"][:2]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": rows}), encoding="utf-8")

    grid_dir = tmp_path / "grid"
    shard_dir = grid_dir / "task_results"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(rows):
        (shard_dir / f"{r['run_id']}.json").write_text(
            json.dumps(
                {
                    "manifest_index": idx,
                    "run_id": r["run_id"],
                    "status": "ok",
                    "best_val_acc": 0.90 + 0.01 * idx,
                    "best_epoch": 10 + idx,
                    "stop_reason": "early_stop_patience",
                }
            ),
            encoding="utf-8",
        )

    rc = fin.finalize_suite(
        manifest_path=manifest,
        grid_dir=grid_dir,
        reference_tables=REF_TABLES_PATH,
        allow_partial=True,
    )
    assert rc == 0

    summary_csv = grid_dir / "grid_summary.csv"
    assert summary_csv.is_file()
    with summary_csv.open(encoding="utf-8") as fp:
        csv_rows = list(csv.DictReader(fp))
    assert [r["run_id"] for r in csv_rows] == [r["run_id"] for r in rows]

    comp_md = grid_dir / "reproduction_comparison.md"
    comp_json = grid_dir / "reproduction_comparison.json"
    assert comp_md.is_file()
    assert comp_json.is_file()
    assert "art_gru_H512_p14_B8871" in comp_md.read_text(encoding="utf-8")


def test_resolve_figures_dir_env_override_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tsf = _load_script("thesis_suite_figures")
    custom = tmp_path / "custom_figs"
    monkeypatch.setenv("THESIS_FIGURES_OUT", str(custom))
    assert tsf.resolve_figures_dir() == custom.resolve()

    monkeypatch.delenv("THESIS_FIGURES_OUT", raising=False)
    fake_root = tmp_path / "standalone_clone" / "nn_model"
    fake_root.mkdir(parents=True)
    monkeypatch.setattr(tsf, "ROOT", fake_root)
    assert tsf.resolve_figures_dir() == (fake_root / "docs" / "figures" / "thesis_suite").resolve()


def test_device_helpers_support_mps_and_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    from nn_model_artificial import device as art_dev
    from nn_model_biological.common import device as bio_dev

    for mod in (bio_dev, art_dev):
        assert mod.resolve_device(None).type in ("cuda", "cpu")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(mod, "mps_available", lambda: True)
        assert mod.resolve_device("auto").type == "mps"
        assert mod.resolve_device("mps").type == "mps"
        assert mod.resolve_device("cuda").type == "cpu"

        monkeypatch.setattr(mod, "mps_available", lambda: False)
        assert mod.resolve_device("auto").type == "cpu"
        assert mod.resolve_device("mps").type == "cpu"

        assert mod._device_matches(torch.device("cpu"), torch.device("cpu"))
        assert mod._device_matches(torch.device("mps:0"), torch.device("mps"))
        assert not mod._device_matches(torch.device("cpu"), torch.device("mps"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_artificial_models_mps_forward_backward_smoke() -> None:
    from nn_model_artificial.device import assert_model_on_device, resolve_device, seed_all
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel

    dev = resolve_device("mps")
    assert dev.type == "mps"
    seed_all(0)

    x = torch.randn(4, 28, 28, device=dev)
    y = torch.randint(0, 10, (4,), device=dev)

    for model in (
        BaselineGRUModel(28, 16, num_classes=10).to(dev),
        BaselineRNNModel(28, 16, num_classes=10).to(dev),
    ):
        assert_model_on_device(model, dev)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        assert torch.isfinite(loss).item()


def test_partition_runs_into_shards_covers_and_balances_45_runs() -> None:
    tgm = _load_script("train_grid_manifest")
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    indexed = list(enumerate(rows))

    for k in (4, 6):
        shards = tgm.partition_runs_into_shards(indexed, k)
        assert len(shards) == k
        flat_indices = [idx for shard in shards for idx, _ in shard]
        assert len(flat_indices) == 45
        assert set(flat_indices) == set(range(45))

        # All 4 BIO p=14 runs (heaviest) must land on 4 distinct shards when k >= 4
        bio_p14_shards = {
            sid
            for sid, shard in enumerate(shards)
            for _, r in shard
            if r["phase"] == "BIO" and int(r["pixels_per_step"]) == 14
        }
        assert len(bio_p14_shards) == 4


def test_cli_indices_and_sharded_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tgm = _load_script("train_grid_manifest")
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    grid_dir = tmp_path / "grid"

    # Verify --print-shards outputs K shard headers cleanly
    rc_print = tgm.main(["--manifest", str(MANIFEST_PATH), "--print-shards", "4"])
    assert rc_print == 0
    out = capsys.readouterr().out
    for sid in range(4):
        assert f"Shard {sid} (" in out

    monkeypatch.setattr(tgm, "_validate_manifest_row", lambda r: None)
    monkeypatch.setattr(
        tgm,
        "_train_art",
        lambda r, out_dir, device_override=None: {"status": "ok", "best_val_acc": 0.9},
    )
    monkeypatch.setattr(
        tgm,
        "_train_bio",
        lambda r, out_dir, device_override=None: {"status": "ok", "best_val_acc": 0.9},
    )

    # Indices 0 (ART p=14), 2 (ART p=28), 14 (BIO p=14), 17 (BIO p=28) across 2 shards
    for sid in (0, 1):
        rc = tgm.main(
            [
                "--manifest",
                str(MANIFEST_PATH),
                "--grid-dir",
                str(grid_dir),
                "--indices",
                "0,2,14,17",
                "--num-shards",
                "2",
                "--shard-id",
                str(sid),
                "--shard-output",
                "--force-retrain",
            ]
        )
        assert rc == 0

    shard_files = sorted((grid_dir / "task_results").glob("*.json"))
    expected_ids = {rows[i]["run_id"] for i in (0, 2, 14, 17)}
    assert {p.stem for p in shard_files} == expected_ids


def test_multigpu_pool_gpu_detection_ordering_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = _load_script("run_multigpu_pool")

    assert pool.detect_gpu_ids("0, 2,3") == ["0", "2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert pool.detect_gpu_ids(None) == ["1", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "NoDevFiles")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pool.detect_gpu_ids(None) == []

    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runs"]
    ordered = pool.order_runs_heaviest_first(list(enumerate(rows)))
    # Top 4 heaviest runs must be the 4 BIO p=14 runs (weight=6)
    top4 = ordered[:4]
    assert all(r["phase"] == "BIO" and int(r["pixels_per_step"]) == 14 for _, r in top4)

    # Dry-run exits 0 without touching GPUs
    assert (
        pool.main(
            [
                "--manifest",
                str(MANIFEST_PATH),
                "--grid-dir",
                str(tmp_path / "grid_dry"),
                "--gpus",
                "0,1,2,3",
                "--dry-run",
            ]
        )
        == 0
    )

    # End-to-end mocked dispatch across 2 GPUs for 4 selected runs
    recorded: list[tuple[list[str], str, str]] = []

    class _FakeProc:
        def __init__(self, cmd, cwd=None, env=None, stdout=None, stderr=None):
            recorded.append(
                (
                    list(cmd),
                    env.get("CUDA_VISIBLE_DEVICES", ""),
                    env.get("OMP_NUM_THREADS", ""),
                )
            )
            if stdout is not None:
                stdout.write("mock train ok\n")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(pool.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")

    log_dir = tmp_path / "logs"
    rc = pool.run_pool(
        manifest_path=MANIFEST_PATH,
        grid_dir=tmp_path / "grid",
        log_dir=log_dir,
        indices="0,2,14,17",
        gpus="0,1",
        force_retrain=True,
        require_cuda=True,
    )
    assert rc == 0
    assert len(recorded) == 4
    dispatched_indices = {cmd[cmd.index("--index") + 1] for cmd, _, _ in recorded}
    assert dispatched_indices == {"0", "2", "14", "17"}
    assert all(cvd in ("0", "1") for _, cvd, _ in recorded)
    assert all(omp == "4" for _, _, omp in recorded)
    assert len(list(log_dir.glob("run_*.log"))) == 4


def test_render_h512_progress_report_handles_all_45_art_runs(tmp_path: Path) -> None:
    rep = _load_script("render_h512_progress_report")
    rep._MANIFEST_BY_ID = None
    rep._SOURCE_BY_ID = None
    rep._load_lookups()

    # Fashion & trainaug art runs (not in legacy master_manifest.json) must resolve cleanly
    assert rep.trainable_for_run("art_gru_H512_p28_fashion_B11951", None) > 0
    assert rep.trainable_for_run("art_rnn_H512_p28_trainaug_noise020_B10927", None) > 0

    # Custom run with config.json baseline_trainable must be honored directly
    run_dir = tmp_path / "art_custom_test"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(
        json.dumps(
            {"baseline_trainable": 12345, "hidden_size": 41, "model_type": "artificial_gru"}
        ),
        encoding="utf-8",
    )
    assert rep.trainable_for_run("art_custom_test", run_dir) == 12345

    # _match_groups_table must remain scoped to the 4 clean-MNIST p=28 art controls
    mg = rep._match_groups_table()
    assert len(mg) == 4


def test_tfg_compare_populates_bio_to_art_and_delta_pp(tmp_path: Path) -> None:
    lib_dir = str((NN_MODEL_ROOT / "notebooks" / "lib").resolve())
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import tfg_compare as tc

    paths = tc.init_paths(NN_MODEL_ROOT)
    cases = [
        (
            "gru",
            "art_gru_H512_p28_B11951",
            "art_gru_H512_p14_B8871",
            "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
            "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
        ),
        (
            "rnn",
            "art_rnn_H512_p28_B10927",
            "art_rnn_H512_p14_B7847",
            "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
            "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
        ),
    ]
    gru_ctx = None
    for family, art_p28, art_p14, bio_p28, bio_p14 in cases:
        ctx = tc.build_study(family, paths)
        assert ctx.bio_to_art[bio_p28] == art_p28
        assert ctx.bio_to_art[bio_p14] == art_p14
        assert tc._baseline_art_p28_id(ctx) == art_p28
        if family == "gru":
            gru_ctx = ctx

    assert gru_ctx is not None

    def _make_fake_run(rid: str, val_acc: float) -> Path:
        d = tmp_path / rid
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(
            json.dumps(
                {"run_id": rid, "stop_reason": "early_stop_patience", "epochs_completed": 5}
            ),
            encoding="utf-8",
        )
        (d / "best_meta.json").write_text(
            json.dumps({"epoch": 5, "val_acc": val_acc}),
            encoding="utf-8",
        )
        (d / "metrics.csv").write_text(
            f"epoch,train_loss,train_acc,val_loss,val_acc\n5,0.2,0.95,0.2,{val_acc}\n",
            encoding="utf-8",
        )
        return d

    gru_ctx.bio_dirs["gru_bio_H512_p28_fixedk_pure_builtin_baseline"] = _make_fake_run(
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline", 0.9454
    )
    gru_ctx.bio_dirs["gru_bio_H512_p14_fixedk_pure_builtin_baseline"] = _make_fake_run(
        "gru_bio_H512_p14_fixedk_pure_builtin_baseline", 0.9040
    )
    gru_ctx.art_dirs["art_gru_H512_p28_B11951"] = _make_fake_run("art_gru_H512_p28_B11951", 0.9478)
    gru_ctx.art_dirs["art_gru_H512_p14_B8871"] = _make_fake_run("art_gru_H512_p14_B8871", 0.9360)

    df = tc.delta_pp_table(gru_ctx)
    assert len(df) == 2
    assert set(df["paradigm"]) == {"biological", "artificial"}
