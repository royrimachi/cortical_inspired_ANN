#!/usr/bin/env python3
"""Generate master comparison notebooks 08 (RNN) and 10 (GRU). Run once from notebooks/."""

from __future__ import annotations

import json
from pathlib import Path


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_cells(family: str, title: str) -> list[dict]:
    fc = "gru" if family == "gru" else "rnn"
    manifest = "final_h512/master_manifest.json"
    return [
        md(
            f"""# {title} — master comparison (p=28 + p=14)

**TFG research notebook.** Compares biological `{fc}_bio` (H512 cortical footprint) against **B-matched** dense artificial baselines.

## Comparison contract

| Type | Rule |
|------|------|
| **Bio ↔ Art (fair)** | Same `p`, same cache; paired only when bio **B** equals art `reference_target_B` (manifest). Dense art: **A = B**. |
| **Bio ↔ Bio (intra)** | Same cell family & H512 artifacts; axes may differ in **B** — always labelled. |
| **Forbidden** | Cross-`p` bio↔art pairing; implying capacity parity when **B** differs. |

**Run All** runs: capacity audit → p28 axes → p14 stress → plots → asserts.

Sources: [`FINAL_H512_RUNBOOK.md`](../runs/FINAL_H512_RUNBOOK.md), [`{manifest}`](../grids/{manifest}), canonical layout [`runs/README.md`](../runs/README.md).
"""
        ),
        code(
            f"""from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, display

NOTEBOOK_DIR = Path('.').resolve()
sys.path.insert(0, str(NOTEBOOK_DIR / 'lib'))
sys.path.insert(0, str(NOTEBOOK_DIR.parent / 'src'))

import tfg_compare as tc

FAMILY = '{fc}'
PATHS = tc.init_paths(NOTEBOOK_DIR)
CTX = tc.build_study(FAMILY, PATHS)

bio_p28 = {{k: v for k, v in CTX.bio_dirs.items() if tc.pixels_from_run_id(k) == 28}}
bio_p14 = {{k: v for k, v in CTX.bio_dirs.items() if tc.pixels_from_run_id(k) == 14}}
art_p28 = {{k: v for k, v in CTX.art_dirs.items() if tc.pixels_from_run_id(k) == 28}}
art_p14 = {{k: v for k, v in CTX.art_dirs.items() if tc.pixels_from_run_id(k) == 14}}

print('bio p28:', len(bio_p28), '| bio p14:', len(bio_p14))
print('art p28:', len(art_p28), '| art p14:', len(art_p14))
display(tc.pairing_table(CTX))
"""
        ),
        md(
            "## Section 1 — Theoretical sizing & capacity match\n\nClosed forms for dense artificial models (`nn.Linear` input projection + recurrent core + readout):\n\n- **RNN:** $2H^2 + (p+13)H + 10$ → p=28: $41H$; p=14: $27H$\n- **GRU:** $6H^2 + (p+17)H + 10$ → p=28: $45H$; p=14: $31H$\n\nBio **B** (gradient-active) comes from sparse plasticity ledgers; art **H** from `solve_hidden_size(target_B, input_dim=p)`."
        ),
        code(
            """from nn_model_artificial.param_match import solve_hidden_size

model_type = CTX.cfg['model_type']
for p in (28, 14):
    coef = tc.art_linear_coef(p, model_type)
    print(f'p={p}: linear coef = input_dim+{13 if model_type==\"rnn\" else 17} = {coef}')
    for art_id, art_row in sorted(CTX.art_rows.items()):
        if tc.pixels_from_run_id(art_id) != p:
            continue
        h = int(art_row['hidden_size'])
        tb = int(art_row['reference_target_B'])
        h_s, actual, delta = solve_hidden_size(tb, model_type=model_type, input_dim=p)
        v = tc.verify_art_params(model_type, h, input_dim=p, paths=PATHS)
        print(f'  {art_id}: target_B={tb} manifest_H={h} solve_H={h_s}')
        print(f'    formula={v[\"formula\"]} pytorch={v[\"pytorch_trainable\"]} grad_active={v[\"gradient_active\"]}')
        assert v['formula'] == v['pytorch_trainable'] == v['count_baseline_params']
        assert h == h_s or abs(actual - tb) == abs(int(art_row.get('abs_delta_vs_B', delta)))

display(tc.pairing_table(CTX))
"""
        ),
        md(
            "## Section 2 — p=28 nominal regime\n\nProtocol audit, telemetry recomputation from `metrics.csv`, intra-bio axis sweep (7 variants), and **fair** bio↔art rows (manifest-linked, B-matched)."
        ),
        code(
            """protocol_rows = []
for rid, d in CTX.bio_dirs.items():
    if tc.pixels_from_run_id(rid) != 28:
        continue
    protocol_rows.append(tc.protocol_row(d, 'biological'))
for rid, d in CTX.art_dirs.items():
    if tc.pixels_from_run_id(rid) != 28:
        continue
    protocol_rows.append(tc.protocol_row(d, 'artificial'))
protocol_df = pd.DataFrame(protocol_rows)
display(protocol_df)

audit_rows = []
for rid, d in list(CTX.bio_dirs.items()) + list(CTX.art_dirs.items()):
    if tc.pixels_from_run_id(rid) != 28:
        continue
    paradigm = 'biological' if rid in CTX.bio_dirs else 'artificial'
    audit_rows.append(tc.audit_metrics(d, paradigm))
audit_df = pd.DataFrame(audit_rows)
display(audit_df)
print('telemetry failures:', audit_df[audit_df['telemetry_status'] != 'ok']['run_id'].tolist())

intra_p28 = tc.intra_bio_table(CTX, p=28)
display(intra_p28)

fair_p28 = tc.fair_pairing_rows(CTX, p=28)
display(fair_p28)
if not fair_p28.empty:
    fair_p28['B_ok'] = fair_p28['bio_B'] == fair_p28['target_B']
    display(fair_p28[['axis', 'bio_run_id', 'art_run_id', 'bio_B', 'target_B', 'bio_val_acc', 'art_val_acc', 'delta_bio_minus_art', 'B_ok']])
"""
        ),
        md(
            "### Early stopping (p=28)\n\nEpoch at CSV argmax vs `epochs_completed` / `stop_reason`."
        ),
        code(
            """if not fair_p28.empty:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(fair_p28))
    w = 0.35
    ax.bar([i - w/2 for i in x], fair_p28['bio_best_epoch'], width=w, label='bio best epoch')
    ax.bar([i + w/2 for i in x], fair_p28['art_best_epoch'], width=w, label='art best epoch')
    ax.set_xticks(list(x))
    ax.set_xticklabels(fair_p28['axis'].astype(str), rotation=45, ha='right')
    ax.set_ylabel('epoch')
    ax.set_title('Best epoch (p=28 fair pairs)')
    ax.legend()
    plt.tight_layout()
    plt.show()
"""
        ),
        md(
            "## Section 3 — p=14 long-horizon stress test\n\n"
            "Sequence length $T = 784/p$: **28** steps at p=28 vs **56** at p=14. "
            "Fair bio↔art comparisons use **baseline only** (one art row per family). "
            "Intra-bio p28 vs p14 baselines are shown with **different B** — temporal stress, not capacity-matched."
        ),
        code(
            """fair_p14 = tc.fair_pairing_rows(CTX, p=14)
display(fair_p14)

delta_pp = tc.delta_pp_table(CTX)
display(delta_pp)

bio_p28_id = f"{{CTX.cfg['bio_prefix']}}_H512_p28_fixedk_pure_builtin_baseline"
bio_p14_id = CTX.cfg['bio_p14_baseline_id']
rows = []
for label, rid in [('p28 baseline', bio_p28_id), ('p14 baseline', bio_p14_id)]:
    d = CTX.bio_dirs.get(rid)
    if d is None:
        continue
    raw = tc.load_json(d / 'config.json')
    rows.append({'regime': label, 'run_id': rid, 'B': tc.bio_b_from_config(raw), 'seq_len': 784 // tc.pixels_from_run_id(rid),
                 'val_acc': tc.best_val_from_audit(tc.audit_metrics(d, 'biological'))})
display(pd.DataFrame(rows))
"""
        ),
        md("## Section 4 — Integrated visualizations"),
        code(
            """# p28: bio axes + art controls by B bucket
plot_rows = []
for rid, d in CTX.bio_dirs.items():
    if tc.pixels_from_run_id(rid) != 28:
        continue
    a = tc.audit_metrics(d, 'biological')
    plot_rows.append({'axis': tc.axis_from_run_id(rid), 'paradigm': 'biological', 'val_acc': tc.best_val_from_audit(a),
                      'target_B': tc.bio_b_from_config(tc.load_json(d/'config.json'))})
for rid, d in CTX.art_dirs.items():
    if tc.pixels_from_run_id(rid) != 28:
        continue
    ar = CTX.art_rows[rid]
    a = tc.audit_metrics(d, 'artificial')
    plot_rows.append({'axis': f"art_B{ar['reference_target_B']}", 'paradigm': 'artificial', 'val_acc': tc.best_val_from_audit(a),
                      'target_B': ar['reference_target_B']})
plot_df = pd.DataFrame(plot_rows)
if not plot_df.empty:
    fig, ax = plt.subplots(figsize=(12, 5))
    bio_df = plot_df[plot_df['paradigm'] == 'biological'].copy()
    order = [a for a in tc.AXIS_ORDER if a in set(bio_df['axis'])]
    bio_df['_ord'] = bio_df['axis'].map({a: i for i, a in enumerate(order)})
    bio_df = bio_df.sort_values('_ord')
    ax.bar(bio_df['axis'].tolist(), bio_df['val_acc'], alpha=0.85, label='biological')
    for _, r in plot_df[plot_df['paradigm'] == 'artificial'].iterrows():
        ax.axhline(r['val_acc'], linestyle='--', alpha=0.7, label=r['axis'])
    ax.set_ylabel('best val acc')
    ax.set_title(f'p=28 — {FAMILY.upper()} biological axes vs art B-controls')
    ax.set_ylim(0, 1.0)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=8)
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    plt.show()

# p28 vs p14 baselines
if not delta_pp.empty:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(delta_pp['paradigm'], delta_pp['delta_pp'], color=['#4c72b0', '#dd8452'])
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_ylabel('Δ_pp = val(p14) − val(p28)')
    ax.set_title('Temporal stress: baseline Δ_pp')
    plt.tight_layout()
    plt.show()
"""
        ),
        md("## Section 5 — Verification & interpretation"),
        code(
            """# Final asserts
assert len(bio_p28) == 7, f'expected 7 bio p28, got {len(bio_p28)}'
assert len(art_p28) == 2, f'expected 2 art p28, got {len(art_p28)}'
assert len(bio_p14) >= 1, 'missing bio p14 baseline'
assert len(art_p14) >= 1, 'missing art p14 baseline'
assert (PATHS.artifacts_dir / 'topology.pt').is_file()

p28_audits = [tc.audit_metrics(d, 'biological' if rid in CTX.bio_dirs else 'artificial')
              for rid, d in {**CTX.bio_dirs, **CTX.art_dirs}.items() if tc.pixels_from_run_id(rid)==28]
failed = [a['run_id'] for a in p28_audits if a['telemetry_status'] != 'ok']
assert not failed, f'telemetry drift: {failed}'

if not fair_p28.empty:
    assert (fair_p28['bio_B'] == fair_p28['target_B']).all(), 'fair p28 rows must match B'
    assert fair_p28['p'].nunique() == 1 and int(fair_p28['p'].iloc[0]) == 28

if not fair_p14.empty:
    assert (fair_p14['bio_B'] == fair_p14['target_B']).all()
    assert int(fair_p14['p'].iloc[0]) == 14

print('All verification asserts passed.')
"""
        ),
        code(
            """display(HTML(f'''
<h3>Interpretation ({FAMILY.upper()})</h3>
<ul>
<li><strong>Structural difference:</strong> Biological models use sparse cortical plasticity on a fixed H512 topology;
artificial baselines are dense {CTX.cfg["model_type"].upper()} networks sized to match gradient-active <em>B</em> only.</li>
<li><strong>p=28 regime:</strong> Seven one-factor axes probe lr, plasticity scaling, pooling, tau, and readout geometry
at nominal sequence length T=28.</li>
<li><strong>p=14 stress:</strong> Doubled horizon (T=56) with different bio B; compare baselines cautiously —
intra-bio p28↔p14 is temporal, not capacity-matched.</li>
<li><strong>Metrics:</strong> Validation accuracy recomputed from metrics.csv; see telemetry table for best_meta agreement.</li>
</ul>
<p><em>Test-set numbers (optional below) require loadable best_model.pt checkpoints.</em></p>
'''))
"""
        ),
        md("### Optional — test-set evaluation"),
        code(
            """test_rows, test_errors = [], []
for paradigm, dirs in [('biological', CTX.bio_dirs), ('artificial', CTX.art_dirs)]:
    for rid, d in sorted(dirs.items()):
        r = tc.evaluate_test_if_possible(d, paradigm, PATHS)
        if r.get('error') and r['test_acc'] is None:
            test_errors.append(r)
        else:
            test_rows.append(r)
if test_rows:
    display(pd.DataFrame(test_rows))
if test_errors:
    display(HTML('<p>Test eval skipped/failed for some runs (val comparison above remains valid):</p>'))
    display(pd.DataFrame(test_errors))
"""
        ),
    ]


def main() -> None:
    nb_dir = Path(__file__).resolve().parent
    specs = [
        (
            "08_rnnfull_bio_vs_art_comparison.ipynb",
            "rnn",
            "RNN-full biological vs artificial Elman",
        ),
        ("10_gru_bio_vs_artificial_p28_bmatch.ipynb", "gru", "GRU-bio vs artificial GRU"),
    ]
    for fname, family, title in specs:
        path = nb_dir / fname
        nb = notebook(build_cells(family, title))
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
