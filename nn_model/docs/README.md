# nn_model documentation

## H512 progress report (for sharing)

External-audience deliverable: defines $p$, trainable-parameter counting, per-variation capacity table, then GRU/RNN qualifications (green highlight when bio $>$ art).

```bash
cd PartI/nn_model
python scripts/render_h512_progress_report.py
cd docs && pdflatex h512_progress_report.tex
```

Output: `docs/h512_progress_report.pdf` (tables in `docs/generated/h512_progress/`, figures in `docs/figures/h512_progress/`).

## Other docs

- Biological architecture: [`biological_architecture.md`](biological_architecture.md)
- TikZ pipeline diagrams: [`explanation_diagrams.tex`](explanation_diagrams.tex)
