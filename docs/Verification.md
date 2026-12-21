# Technical verification record

## Scope

This review covers local execution on a Linux CPU. The notebook runs from raw counts, random initialization and the listed seeds. No pre-existing model is read by the course notebook. The Python runner was checked from a separate directory with only its script and the notebook source. The supplied outputs come from the primary notebook execution. Timings vary across runs. Physical hardware and the course LMS were outside this test.

## Measured and checked

- The notebook completed 64 code cells with outputs and no captured errors. It produced 180 fits, 90 selected checkpoints and 270 integer exports.
- The host C check compared 8,748,000 scores with Python. The emulated Arm core compared 2,916,000 scores on a subset of those exports. Neither comparison recorded a score mismatch. The audit also checked each of the 291,600 labels against the saved host predictions.
- A second run from the command line reproduced all six numerical model tables and both hardware CSV tables. Its host times are recorded in evidence/independent_run. The initial host and earlier notebooks supplied the timing comparisons in Appendix D.
- The eight figure PDFs use the same generated files as the notebook. The notebook also displays matching PNG images. The four literature tables summarize academic sources and are not training outputs.
- The five tests in tests/test_pipeline.py exercise data splitting, masks, gradients, packing and predictions. The offline JavaScript demo reproduced all 29,160 checked predictions.
- Bibliography titles, ordered author names, posting years and arXiv identifiers were checked against 28 source records. The research links PDF and both manuscript versions point to the same 28 records. Tables R1 to R4 distinguish the published results from this experiment. These checks are not a substitute for the students reading their sources.
- The live notebook generated both manuscript PDFs, the one-page proposal and a 32-file source ZIP. Each report ends its conclusion on page 8. The anonymous PDF was checked for student names, IDs, affiliation and the contributions heading.
- The layout uses the supplied example's letter page and 5.5-inch text width. Access to the original template source is still needed to certify exact equivalence.

The accompanying snapshot records AI-assisted preparation. The distribution of review tasks is a plan. The individual student work record, authorship approval and confidential peer feedback must come from the students.
