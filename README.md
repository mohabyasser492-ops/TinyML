# TinyML digit recognition with missing columns

This is the private Alamein International University course project. The names and student IDs in this repository belong in the course submission. The team has an assigned review plan in docs/TinyML_Team_Guide.pdf. Each student should update the credit statement to reflect work actually performed. The review tag is local.

## Start here

- For the 19-page manuscript, open paper/main.pdf. The conclusion is on page 8. Limitations and contributions start on page 9. The four related-work tables are in Appendix F.
- Upload TinyML_Cortex_M4.ipynb to Google Colab on a CPU runtime. Run all cells, in order. The implementation needs no upload of this ZIP, dataset, stored weights or project library. The first emulator run downloads its tools. Section 19 builds all manuscript sources, PDFs and a ZIP. If TeX cannot be installed automatically, compile its source ZIP in Overleaf.
- For a demo with no setup, open TinyML_Demo.html. Use image 1424, first intact and then missing column 3. Open TinyML_Test_Explorer.html to inspect the archived simulation. The browser explorer shows saved outputs. Run the notebook for actual CPU emulation.
- For the presentation, open talk/talk.pdf. Notes are in talk/SPEAKER_GUIDE.md and the editable Beamer source is talk/talk.tex.
- For evidence, see evidence/current, which contains the executed notebook's outputs, including the 90 emulated model runs, 9 selected traces and all predictions. The root models, results and study folders preserve the initial independent host run. They are not inputs to notebook training.
- For the exact hand-in steps, see docs/Submission.md.

## What the comparison establishes

All three primary exports use 1,952 bytes of parameters. For the mixed model, training with column erasure raised mean masked accuracy from 87.05% to 94.54% over ten seeds. Scattered erasure reached 89.33%. The narrow model averaged 94.80% after column training and had the smallest linked image at 2,408 bytes with 172 observed bytes of working memory. On the emulator, 2,916,000 scores matched Python. Matching implementations can still give an incorrect prediction. Physical latency, battery use and application memory remain open.

## Reproduce the full run locally

Use 64-bit Linux or WSL with Python 3.12, pip, GCC and G++. For typesetting, install TeX Live with pdfLaTeX, BibTeX, recommended fonts, LaTeX extras and Latin Modern. Poppler provides the page preview. Node.js runs the separate offline demo parity test. The notebook obtains only the raw digits file from scikit-learn.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-course.txt
    python reproduce_course.py all

This command runs the notebook's exact Python source in a fresh folder under build. It ignores the saved cell outputs. It uses no pre-existing model. It checks the eight experimental CSV tables against a digest of the reference run. A different platform can alter floating-point training or the compiled image. Investigate differences before reusing the manuscript narrative. A successful run writes build/last-run.txt. Timings can vary. The output ZIP includes an Overleaf project. The adjacent review folder contains the four literature tables extracted from their authored text.

## One command for each exhibit

Every command creates a fresh run. After running the full experiment once, append --last to retrieve just the relevant path without retraining. All paths in the right column are relative to that run. The literature comparison uses authored evidence from the cited records. It is independent of the training measurements.

| Exhibit | Run | File |
| --- | --- | --- |
| Table 1 | python reproduce_course.py table1 | results/table_1.csv |
| Table 2 | python reproduce_course.py table2 | results/table_2.csv |
| Table 3 | python reproduce_course.py table3 | results/table_3.csv |
| Table 4 | python reproduce_course.py table4 | results/table_4.csv |
| Table 5 | python reproduce_course.py table5 | results/table_5.csv |
| Table 6 | python reproduce_course.py table6 | results/table_6.csv |
| Table 7 | python reproduce_course.py table7 | cortex_m4/memory.csv |
| Table 8 | python reproduce_course.py table8 | cortex_m4/traces.csv |
| Figure M1 | python reproduce_course.py figurem1 | figures/architecture.pdf |
| Figure M2 | python reproduce_course.py figurem2 | figures/pipeline.pdf |
| Figure 1 | python reproduce_course.py figure1 | figures/columns.pdf |
| Figure 2 | python reproduce_course.py figure2 | figures/examples.pdf |
| Figure 3 | python reproduce_course.py figure3 | figures/confusion.pdf |
| Figure 4 | python reproduce_course.py figure4 | figures/learning_curves.pdf |
| Figure 5 | python reproduce_course.py figure5 | figures/weight_rounding.pdf |
| Figure 6 | python reproduce_course.py figure6 | figures/arm_memory.pdf |
| Table R1 | python reproduce_course.py review1 | review/table_R1.csv |
| Table R2 | python reproduce_course.py review2 | review/table_R2.csv |
| Table R3 | python reproduce_course.py review3 | review/table_R3.csv |
| Table R4 | python reproduce_course.py review4 | review/table_R4.csv |

## Check the saved study without training

    python audit.py
    python -m unittest discover -s tests -v
    python -m study.verify_demo
    python -m study.predict --index 1424 --column 3 --training clean
    python -m study.predict --index 1424 --column 3 --training column

The two example predictions are 3 and 9. The demo uses the seed-11 checkpoints. The embedded source and optional hardware test instructions are in firmware. Its serial clock simulation is separate from the Cortex-M4 emulator.

## Source and environment

The notebook records its environment in evidence/current/experiment.json. Training uses seeded random initialization, forward and backward propagation, Adam, packing and integer inference implemented directly. The emulator and compilers supply the execution environment. Initial host code uses config/experiment.json, PROTOCOL.md and requirements.txt. For that original host path only, run python reproduce.py --verify-c in a separate clone. It rewrites the original host exhibits. Use reproduce_course.py for the whole paper.

To compile the included sources without training, run these commands on TeX Live.

    cd paper
    latexmk -pdf main.tex
    latexmk -pdf anonymous.tex
    latexmk -pdf proposal.tex
    cd ../talk
    latexmk -pdf talk.tex

The anonymous PDF omits names and roles. The named source and Git history identify students. Keep them private. The source ZIP for Overleaf is included in the distribution. If you change a section, also update the corresponding text cell in Section 19. For the latest academic links see docs/TinyML_Research_Links.pdf. See docs/NOTICES.md for data credit and software notes.
