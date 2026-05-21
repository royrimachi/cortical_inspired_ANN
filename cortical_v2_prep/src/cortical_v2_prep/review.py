"""Generate human-reviewable REVIEW.md from artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from cortical_v2_prep.config import PrepConfig


def generate_review(cfg: PrepConfig, verify_lines: list[str] | None = None) -> Path:
    art = cfg.artifacts_dir
    manifest_path = art / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}; run extract first")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    topo = torch.load(art / "topology.pt", map_location="cpu", weights_only=True)
    n_raw = topo["N_raw"].numpy()
    n_b = topo["n_per_bin"].numpy()
    labels = manifest["src_labels"]
    H = int(manifest["H_ceiling"])

    lines = [
        "# Cortical V2 prep — human review",
        "",
        "Pre-model phase only: frozen topology + MNIST cache. No GRU / training here.",
        "",
        "## Linus / V2 mapping",
        "",
        "| Concept | Prep artifact |",
        "|---------|---------------|",
        "| Fixed scaffold `W_bio` | `artifacts/w_bio_blocks.pt` |",
        "| Mask `M` | `artifacts/topology.pt` → `M` |",
        "| Dale `Σ` (per source bin) | `topology.pt` → `dale_sign` |",
        "| Trainable `ΔW` / `softplus(ΔΘ)⊙Σ` | **Not in prep** (nn_model/v2/) |",
        "| PV/SST/VIP gate wiring | **Model phase** |",
        "| Thalamic routing L4/L6 PC | **Model phase** (`W_in` mask) |",
        "| Readout L23+L5 PC | **Model phase** |",
        "",
        "## Locked conventions",
        "",
        "- **Column state** `h_t ∈ R^{H×1}`; block multiply `z_tgt += W_st @ h_src`.",
        "- **Block shape** on disk: `(n_tgt, n_src)` keyed `s_SS_t_TT`.",
        "- **`W_bio` pre-signed** at extract; `w_bio_presigned=true`, do not re-apply Dale in V2 forward.",
        "- **`n_b` policy:** floor + proportional largest-remainder (not V1 `lambda_scale` + cap).",
        "",
        "## Hyperparameters (manifest)",
        "",
        f"- `H_ceiling` = {H}",
        f"- `N_native` = {manifest['N_native']} (pathway-level `max_t n_src[b,t]` per bin)",
        f"- Compression ≈ {manifest['compression_ratio']:.1f}×",
        f"- `tau_mask` = {manifest['tau_mask']}",
        f"- Active blocks = {manifest['active_blocks']}",
        f"- `csv_mu_sign_convention` = {manifest.get('csv_mu_sign_convention', '?')}",
        f"- Blueprint SHA256: `{manifest['csv_sha256'][:16]}…`",
        "",
        "## Native vs capped bin widths",
        "",
        "| Bin | N_raw | n_b | % of H |",
        "|-----|------:|----:|-------:|",
    ]
    for b, lab in enumerate(labels):
        pct = 100.0 * int(n_b[b]) / H
        lines.append(f"| {lab} | {int(n_raw[b])} | {int(n_b[b])} | {pct:.2f}% |")
    lines.append(f"| **TOTAL** | **{int(n_raw.sum())}** | **{H}** | 100% |")
    lines.extend(
        [
            "",
            "## Artifact paths",
            "",
            f"- `{art / 'topology.pt'}`",
            f"- `{art / 'w_bio_blocks.pt'}`",
            f"- `{art / 'manifest.json'}`",
            f"- `{art / 'summary.txt'}`",
            f"- `{art / 'bin_widths.png'}`",
            f"- `{art / f'pmnist_cache_p{cfg.pixels_per_step}.pt'}` (gitignored)",
            "",
            "## V1 vs V2 width policy (do not mix experiments)",
            "",
            "V1 `biological_n_per_bin` uses `lambda_scale * n_src` then iterative cap.",
            "This prep uses **H_ceiling=512** with floor=4 and proportional allocation.",
            "Old capped dev runs (~800 units) are a different scale.",
            "",
        ]
    )
    if verify_lines:
        lines.append("## Verification log")
        lines.append("")
        lines.extend(verify_lines)

    out = Path(__file__).resolve().parents[2] / "REVIEW.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return out
