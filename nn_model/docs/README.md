# nn_model documentation

## H512 progress report (for sharing)

External-audience deliverable: defines $p$, trainable-parameter counting, per-variation capacity table, then GRU/RNN qualifications (green highlight when bio $>$ art).

```bash
cd PartI/nn_model
python scripts/render_h512_progress_report.py
cd docs && pdflatex h512_progress_report.tex
```

Output: `docs/h512_progress_report.pdf` (tables in `docs/generated/h512_progress/`, figures in `docs/figures/h512_progress/`).

## H512 bio vs art results synthesis

Research memo summarizing trainability, fair comparisons, Fashion/random-conn/trainaug regimes, limitations, and future work.

```bash
cd PartI/nn_model
PYTHONPATH=src python scripts/export_results_synthesis_tables.py
cd docs && pdflatex H512_bio_art_results_synthesis.tex
```

Output: `docs/H512_bio_art_results_synthesis.pdf` (tables in `docs/generated/results_synthesis/`). Re-run the export script when pending runs (e.g.\ Fashion-$p{=}14$) finish.

## Other docs

- Biological architecture: [`biological_architecture.md`](biological_architecture.md)
- TikZ pipeline diagrams: [`explanation_diagrams.tex`](explanation_diagrams.tex)
