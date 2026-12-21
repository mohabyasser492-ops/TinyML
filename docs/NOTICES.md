# Data, software and attribution

## Handwritten digit data

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. The [dataset record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) provides the data under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

This study uses the 1,797 images bundled with [scikit-learn's load_digits](https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_digits.html). The original UCI test subset has been repartitioned. Training scales counts and may zero eight inputs. Testing masks one column at a time. The demo embeds the 360 held-out images and labels. Figures, the notebook and firmware samples include transformed examples. Data credit remains with the original authors. No endorsement is implied.

## Software

- [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/about/license/) and [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) provide array, numerical and dataset tools under their respective BSD-style licenses.
- [Matplotlib](https://matplotlib.org/stable/project/license.html) provides plots under its own license.
- Python, a C99 compiler, a C++11 compiler, Node.js, the notebook environment and TeX are external tools. The project does not distribute the toolchains. See `requirements.txt` for the core package versions.
- The neural networks were trained from scratch. No pretrained third-party models or hosted inference service are required. The literature notes paraphrase the cited records and link to the papers. Paper PDFs from third parties are not included.

The teaching materials, the submitted code and the named authorship files are for private course review. This archive does not grant a public redistribution license for the team's work. The dataset retains its own license.

## Emulation and manuscript

The full notebook uses the Zig compiler through ziglang, Unicorn for Arm CPU emulation and pyelftools to inspect the linked sections. The three tools are installed separately and retain their own licenses. The output includes project-specific binaries, test inputs and traces. IPython executes cells in the local runner. Paper generation requires an external TeX distribution.

OpenAI ChatGPT (Codex) assisted with design, source review, code, execution, verification, analysis, writing and presentation materials. Student review and documentation of actual work remain necessary.
