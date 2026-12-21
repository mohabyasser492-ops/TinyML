# Rebuilding the TinyML paper

Use pdfLaTeX with BibTeX in Overleaf. Select main.tex for the named course version, anonymous.tex for the anonymous PDF, or proposal.tex for the original one-page proposal. A local TeX Live installation can use `latexmk -pdf main.tex` and `latexmk -pdf anonymous.tex`.

The course layout was reconstructed from the provided template PDF. Confirm it against the official template. The named version identifies all four students and their university. The CRediT lines in team.tex are assignments. Replace them with confirmed individual work after review. Keep a truthful AI disclosure. Only the anonymous PDF removes identities. This ZIP contains the named source.

## Reproducing the exhibits

Use the companion TinyML_Cortex_M4.ipynb on a Linux CPU runtime. Run all cells in order. The final cell packages a fresh set of results. The notebook is separate from this LaTeX-only project. The manuscript compiles without Python, external downloads or model files. The following paths are relative to the results ZIP generated in the notebook.

| Exhibit | Notebook section | Generated evidence |
| --- | --- | --- |
| Figures M1 and M2 | 3.1a | figures/architecture.pdf and figures/pipeline.pdf |
| Tables R1 to R4 | 19 | authored comparisons in sections/comparison.tex |
| Table 1 | 11 | results/table_1.csv |
| Table 2 | 11 | results/table_2.csv |
| Table 3 | 11 | results/table_3.csv |
| Table 4 | 12 | results/table_4.csv and results/contrasts.json |
| Table 5 | 5 | results/table_5.csv |
| Table 6 | 14 | results/table_6.csv |
| Table 7 | 16.8 | cortex_m4/memory.csv |
| Table 8 | 16.6 | cortex_m4/traces.csv |
| Figure 1 | 13 | figures/columns.pdf |
| Figure 2 | 13 | figures/examples.pdf |
| Figure 3 | 14 | figures/confusion.pdf |
| Figure 4 | 5 | figures/learning_curves.pdf |
| Figure 5 | 6.3 | figures/weight_rounding.pdf |
| Figure 6 | 16.8 | figures/arm_memory.pdf |

Table 1 and Table 2 predictions are independently checked in Section 16.7. The emulator checks 90 primary exports while the host C implementation checks 270 integer exports including controls. The 90 are a subset. Host wall time depends on the run and does not measure device latency. The manuscript keeps the initial results and the later emulation run distinct.

Section 19 of the notebook writes all LaTeX inputs and generates the report. After editing manuscript text, keep the source in the notebook in sync. Keep the named PDF and sources private. Share the anonymous PDF only under the applicable venue rules.
