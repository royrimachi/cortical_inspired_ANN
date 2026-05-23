"""Aggregate benchmark results into thesis-ready reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from nn_model.benchmark.protocol import BenchmarkProtocol


def _verdict(
    cortical: float | None,
    artificial_best: float | None,
    *,
    epsilon_pp: float,
    higher_is_better: bool = True,
) -> str:
    if cortical is None or artificial_best is None:
        return "incomplete"
    diff = (cortical - artificial_best) * 100.0
    if higher_is_better:
        if diff > epsilon_pp:
            return "cortical_better"
        if diff < -epsilon_pp:
            return "artificial_better"
    else:
        if diff < -epsilon_pp:
            return "cortical_better"
        if diff > epsilon_pp:
            return "artificial_better"
    return "tie"


def build_report(
    suite_dir: Path,
    protocol: BenchmarkProtocol,
    *,
    eval_clean: dict[str, Any] | None = None,
    eval_stress: dict[str, Any] | None = None,
) -> Path:
    suite_dir = Path(suite_dir).resolve()
    if eval_clean is None:
        eval_clean = json.loads((suite_dir / "eval_clean.json").read_text(encoding="utf-8"))
    if eval_stress is None:
        eval_stress = json.loads((suite_dir / "eval_stress.json").read_text(encoding="utf-8"))

    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    eps = protocol.verdict_epsilon_pp
    families = eval_clean.get("families", {})

    cortical_val = families.get("cortical", {}).get("best_val_acc")
    cortical_test = families.get("cortical", {}).get("test_acc")
    art_vals = [
        families.get("gru", {}).get("best_val_acc"),
        families.get("rnn", {}).get("best_val_acc"),
    ]
    art_tests = [
        families.get("gru", {}).get("test_acc"),
        families.get("rnn", {}).get("test_acc"),
    ]
    best_art_val = max((v for v in art_vals if v is not None), default=None)
    best_art_test = max((v for v in art_tests if v is not None), default=None)

    h1 = _verdict(cortical_val, best_art_val, epsilon_pp=eps)
    h2 = _verdict(cortical_test, best_art_test, epsilon_pp=eps)

    rows: list[dict[str, Any]] = []
    for fam, data in families.items():
        rows.append(
            {
                "family": fam,
                "best_val_acc": data.get("best_val_acc"),
                "best_epoch": data.get("best_epoch"),
                "test_acc": data.get("test_acc"),
            }
        )

    csv_path = suite_dir / "comparison_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["family", "best_val_acc", "best_epoch", "test_acc"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    ref_ledger = manifest.get("param_ledger_reference", {})
    baseline_ledgers = manifest.get("param_ledger_baselines", {})

    match_target = manifest.get("param_match_target", protocol.param_match_target)
    match_count = manifest.get("match_target_count")
    cortical_epochs = manifest.get("cortical_epochs_trained")
    art_epochs = manifest.get("artificial_epochs_trained", manifest.get("epochs"))

    md_lines = [
        f"# Benchmark report: {protocol.suite_id}",
        "",
        f"**p** = {protocol.pixels_per_step}, **T** = {protocol.seq_len}",
        f"**Parameter match target:** `{match_target}`"
        + (f" ({match_count:,})" if match_count is not None else ""),
        f"**Artificial epoch budget:** {art_epochs} (cortical ref trained {cortical_epochs} epochs)",
        "",
        "## Parameter ledger (A = trainable, B = gradient-active)",
        "",
        "| Family | A (trainable) | B (gradient-active) | A − B |",
        "|--------|---------------|---------------------|-------|",
    ]
    for fam_key, led in [("cortical", ref_ledger), *baseline_ledgers.items()]:
        if not led:
            continue
        a = int(led.get("trainable_A", led.get("trainable", 0)))
        b = int(led.get("gradient_active_B", led.get("gradient_active", 0)))
        md_lines.append(f"| {fam_key} | {a:,} | {b:,} | {a - b:,} |")
    if protocol.show_storage_ledger:
        md_lines.extend(["", "### Storage (C, optional)", "", "```json"])
        md_lines.append(json.dumps({"reference": ref_ledger}, indent=2))
        md_lines.append("```")
    md_lines.extend(
        [
            "",
            f"Target A (cortical trainable): **{manifest.get('target_trainable_A', '?'):,}**",
            f"Target B (cortical gradient-active): **{manifest.get('target_gradient_active_B', '?'):,}**",
            "",
            "## Clean metrics",
            "",
            "| Family | Epochs trained | Best val @ epoch | Best val | Test acc |",
            "|--------|----------------|------------------|----------|----------|",
        ]
    )
    for r in rows:
        va = r["best_val_acc"]
        ta = r["test_acc"]
        va_s = f"{100*va:.2f}%" if va is not None else "N/A"
        ta_s = f"{100*ta:.2f}%" if ta is not None else "N/A"
        if r["family"] == "cortical":
            ep_trained = cortical_epochs if cortical_epochs is not None else "ref"
        else:
            ep_trained = art_epochs if art_epochs is not None else "?"
        be = r["best_epoch"]
        md_lines.append(
            f"| {r['family']} | {ep_trained} | {be} | {va_s} | {ta_s} |"
        )

    md_lines.extend(
        [
            "",
            "## Verdicts",
            "",
            f"- **H1 (validation):** `{h1}` (ε = {eps} pp)",
            f"- **H2 (test):** `{h2}`",
            "",
            "## Stress (test accuracy)",
            "",
        ]
    )

    plots_dir = suite_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for cond in eval_stress.get("conditions", []):
        ctype = cond.get("type", "?")
        md_lines.append(f"### {ctype}")
        md_lines.append("")
        md_lines.append("| Family | Test acc |")
        md_lines.append("|--------|----------|")
        for fam, res in cond.get("families", {}).items():
            acc = res.get("test_acc")
            md_lines.append(f"| {fam} | {100*acc:.2f}% |" if acc is not None else f"| {fam} | N/A |")
        md_lines.append("")

    clean_cort = families.get("cortical", {}).get("test_acc")
    if clean_cort is not None:
        fig, ax = plt.subplots(figsize=(8, 4))
        for cond in eval_stress.get("conditions", []):
            if cond.get("type") != "noise":
                continue
            sigma = cond.get("sigma", 0)
            xs, ys = [], []
            for fam in ("cortical", "gru", "rnn"):
                res = cond.get("families", {}).get(fam, {})
                acc = res.get("test_acc")
                if acc is not None:
                    xs.append(fam)
                    ys.append(acc)
            if xs:
                ax.plot(xs, ys, marker="o", label=f"sigma={sigma}")
        ax.axhline(clean_cort, color="gray", linestyle="--", label="clean cortical")
        ax.set_ylabel("test accuracy")
        ax.set_title("Noise robustness")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / "robustness_curves.png", dpi=150)
        plt.close(fig)
        md_lines.append(f"![robustness](plots/robustness_curves.png)")
        md_lines.append("")

    h3 = "incomplete"
    if clean_cort is not None:
        drops = []
        for cond in eval_stress.get("conditions", []):
            if cond.get("type") != "noise" or cond.get("sigma", 0) <= 0:
                continue
            c_acc = cond.get("families", {}).get("cortical", {}).get("test_acc")
            best_art = max(
                (
                    cond.get("families", {}).get(f, {}).get("test_acc")
                    for f in ("gru", "rnn")
                ),
                key=lambda x: x if x is not None else -1,
            )
            if c_acc is not None and best_art is not None:
                drops.append((c_acc - clean_cort, best_art - clean_cort))
        if drops:
            cort_drop = sum(d[0] for d in drops) / len(drops)
            art_drop = sum(d[1] for d in drops) / len(drops)
            h3 = _verdict(cort_drop, art_drop, epsilon_pp=eps, higher_is_better=True)

    md_lines.append(f"- **H3 (robustness, mean noise drop):** `{h3}`")
    md_lines.append("")

    md_path = suite_dir / "comparison_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return md_path
