#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIO = ROOT / "runs" / "biological" / "bio_sparse_p28_full_summary.json"
ART = ROOT / "runs" / "artificial" / "artificial_C_p28_full_summary.json"
CT = ROOT / "runs" / "biological" / "c_trainable_nnz_targets_p28_full.json"
OUT_MD = ROOT / "runs" / "sparse_p28_full_comparison_report.md"
OUT_JSON = ROOT / "runs" / "sparse_p28_full_comparison_report.json"


def main() -> int:
    bio = json.loads(BIO.read_text(encoding="utf-8"))["rows"]
    art = json.loads(ART.read_text(encoding="utf-8"))["rows"]
    ct = json.loads(CT.read_text(encoding="utf-8"))["rows"]

    lines: list[str] = []
    lines.append("# Sparse p=28 full comparison report")
    lines.append("")
    lines.append("C_trainable_nnz definition:")
    lines.append(
        "- GRU: nnz(M&col_pv)+nnz(M&col_sst)+nnz(M&col_vip)+nnz(M&col_pc)+3H+thal_active+readout"
    )
    lines.append("- RNN_FULL: nnz(M&col_rec_full)+H+thal_active+readout")
    lines.append("")
    lines.append("## C targets")
    lines.append("| family | H | target C_trainable_nnz |")
    lines.append("|---|---|---:|")
    for r in ct:
        lines.append(f"| {r['family']} | {r['H_tag']} | {r['C_trainable_nnz']} |")
    lines.append("")
    lines.append("## Biological full runs")
    lines.append(
        "| family | H | tau_mode | lr | batch | best_val_acc | best_epoch | final_val_acc | stop_reason | epochs_completed |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for r in bio:
        lines.append(
            f"| {r['family']} | {r['H_tag']} | {r['tau_mode']} | {r['lr']} | {r['batch_size']} | {r['best_val_acc']:.4f} | {r['best_epoch']} | {r['final_val_acc']:.4f} | {r['stop_reason']} | {r['epochs_completed']} |"
        )
    lines.append("")
    lines.append("## Artificial C-matched full runs")
    lines.append(
        "| family | source_target_family | H | target_C | hidden_size | baseline_trainable | delta | best_val_acc | stop_reason | epochs_completed |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for r in art:
        lines.append(
            f"| {r['family']} | {r['source_target_family']} | {r['H_tag']} | {r['target_C_trainable_nnz']} | {r['hidden_size']} | {r['baseline_trainable']} | {r['param_match_delta']} | {r['best_val_acc']:.4f} | {r['stop_reason']} | {r['epochs_completed']} |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "c_targets": ct,
        "biological": bio,
        "artificial": art,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
