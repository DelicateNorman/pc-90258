# PC-90258 · Exact output majorization for four qubits

Xinglang Zhang (Independent Researcher) and Zhiqing Cui (HKUST), equal contributions.

[Question #2541](https://github.com/OpenRSI-Foundation/physics-commons/issues/2541) · [Four-page proof](proof.pdf) · [Full text with sources](submission/proof.md) · [Log](log.md) · [Selected technical actions, drafts and output excerpts with UTC timestamps](trace/actions.jsonl)

**Partial result on the general conjecture.** For d=2, n=4, every input and every physical noise parameter, the product output majorizes the actual output. The key bound is (1) for the three-body layer. It applies to every test projection at the three missing ranks, with the same projection on both sides of the deficit inequality. Earlier work on the pair layer and our prior, smaller noise interval are identified in the proof.

### Exact verification

Run with assertions enabled and without any optimizer. Versions used: Python 3.12.3, NumPy 2.5.5, SymPy 1.14.0.

```sh
python3 -m pip install numpy==2.5.5 sympy==1.14.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB submission/verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB submission/operators.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B submission/controls.py
```

- [verify.py](submission/verify.py) solves for the multipliers independently and compares them to [weights.json](submission/weights.json).
- [operators.py](submission/operators.py) verifies the integer operator identity (5) directly. It needs only the weights, the three files [cert2](submission/cert2.json), [cert3](submission/cert3.json), [cert4](submission/cert4.json) and the stated Python packages. No coordinate reduction or numerical tolerance.
- [controls.py](submission/controls.py) tests corruptions and one valid modification, plus finite numerical checks. [Recorded output](check_output.txt).

### Optional search

[core.py](submission/core.py) and [make.py](submission/make.py) document the numerical search. With SciPy 1.18.1 and Clarabel 0.11.1 also installed, run the latter as a script with arguments 3 2 4 from an empty scratch directory. It writes candidate cert files in the working directory. Floating-point choices can vary. The proof uses only the included integers.

Build the PDF with Pandoc and TeX Live:

```sh
pandoc submission/proof.md -o proof.pdf -H style.tex -V geometry:margin=20mm -V papersize:a4 -V fontsize=11pt -V fontfamily:newtxtext -V colorlinks=true
```

OpenAI Codex (gpt-6.3-astra xhigh) assisted with research, derivation, code, checks and writing. Text and data: CC BY 4.0. Code: Apache-2.0. External materials retain their terms.
