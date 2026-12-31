# CAFES workshop (2 hours, JupyterLab)

Hands-on introduction to strong correlation and
[CAFES](https://github.com/lith0419/CAFES) (*Correlation-Aware Agentic Framework
for Electronic Structure*) for graduate students in computational chemistry. No prior experience with multireference methods is
assumed. All calculations run on one CPU core in seconds to about two minutes.

Students start in the browser, without writing code, and use the notebooks to look inside and to
check the results. Both work on the same saved Studies.

## Contents

| Notebook | Topic | Time slot | Compute time* |
| --- | --- | --- | --- |
| `00_setup.ipynb` | Environment check; first adaptive Study (H<sub>2</sub>) in the Web interface: plan, run, approve, plot; where results go | 10 min | 15 s |
| `01_why_strong_correlation.ipynb` | H<sub>2</sub> and N<sub>2</sub> bond breaking with plain PySCF: RHF/UHF/FCI, CCSD(T) failure against published FCI, cheap probe calculations | 15 min | 10 s |
| `02_cafes_adaptive_scan.ipynb` | Adaptive N<sub>2</sub> Study: diagnostics → routing → active-space review → CASSCF + NEVPT2. Run and approve in the browser; evidence and spot check against PySCF in the notebook | 25 min | 35 s |
| `03_pes_correlation_map.ipynb` | The core case: 5 × 5 H<sub>2</sub>O double-dissociation surface, checked by symmetry, against FCI reference energies (mean error, largest error, nonparallelity error) and at held-out geometries (interpolation error) | 25 min | 80 s |
| `04_bonus_avoided_crossing_lif.ipynb` | Diabatization of the LiF ionic–covalent avoided crossing: SA-CASSCF states, dipoles, diabatic curves and their coupling | exploration | 4 s |
| `05_model_hamiltonians.ipynb` | Hubbard dimer vs exact result; 6-site extended Hubbard ring U–V scan with automatic grid refinement; two saved honeycomb DMET Studies with different starting guesses, compared by energy; optional: build benzene in the Web Model Builder | 20 min | 90–140 s |

\* Measured on one core (`OMP_NUM_THREADS=1`) of a laptop. Older laptops may need
about twice as long.

Suggested schedule:

| Minutes | Activity | What students decide or check |
| --- | --- | --- |
| 0–20 | Introduction, notebook 00: H<sub>2</sub> in the browser | Which points changed their method, and why did CAFES stop for me? |
| 20–35 | Notebook 01 | Which part of the CCSD(T) curve is unreliable, and how do I notice? |
| 35–60 | Notebook 02: N<sub>2</sub> in the browser, evidence in the notebook | Would I approve these active spaces? (Write one sentence; notebook 03 returns to it.) |
| 60–65 | Break (leave the kernels running) | |
| 65–90 | Notebook 03 | Vote: smaller average error or more consistent error? Where would one more calculation help most? |
| 90–110 | Notebook 05 | Where did the refinement spend its points, and what is still unresolved? |
| 110–120 | Closing discussion | see below |

**Closing question.** A calculation can converge, pass every automated check, and still
give the wrong answer. What evidence would make you trust it?

To save time in notebook 05, run the cells up to the scan and discuss the Hubbard dimer
while the scan runs. The saved DMET Studies (part 3) can be left for later.

Notebook 04 is for exploration after the workshop.

`cafes_workshop.py` holds small helpers the notebooks import (waiting for a
background Study, approving active spaces, stripping units, printing tables, starting the Web interface).
`check_env.py` is the environment check that notebook 00 runs,
`execute_notebooks.py` refreshes the executed copies, and `requirements.txt` lists what pip installs.
`data/` holds the FCI reference energies of H<sub>2</sub>O for notebook 03 and the script that calculated them,
and for notebook 01 the script that draws the orbital diagrams and the published FCI energies of N<sub>2</sub>
(`n2_fci_ccpvdz.csv`: cc-pVDZ, all electrons, bond length in bohr, energy in Ha; Tables 7 and 8 of Z. Wang,
Y. Li and J. Lu, *J. Chem. Theory Comput.* 2019, [doi:10.1021/acs.jctc.9b00138](https://doi.org/10.1021/acs.jctc.9b00138)).
`examples/` holds two saved DMET Studies from CAFES: notebook 05 compares them, and the
Web interface can open them.
`executed/` contains copies of all notebooks with their outputs, as a fallback if a
calculation fails or runs too slowly during the session.

## Setup

Everything runs on the student's own laptop; no cluster or server account is
needed. Install before the session: the download is about 150 MB (installed size
about 450 MB), which is slow when a whole room downloads at once.

1. Get this repository:

   ```bash
   git clone https://github.com/lith0419/CAFES-workshop.git
   cd CAFES-workshop
   ```

2. Install CAFES and JupyterLab with pip into a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   `requirements.txt` names the CAFES version these notebooks were tested with.

3. Check the environment and start JupyterLab:

   ```bash
   OMP_NUM_THREADS=1 python check_env.py
   OMP_NUM_THREADS=1 python -m jupyterlab
   ```

   `check_env.py` should end with `SUMMARY: ALL CHECKS PASSED`. If it does not,
   ask the instructors for help before the session.

   Use `python -m jupyterlab` rather than `jupyter lab`: if you installed Jupyter before,
   the shorter command can start that older copy, which does not contain CAFES.

Results go to `runs/` in this folder, or to `$PYSCF_AGENT_RUNS_DIR` if set.

**Web interface.** `start_web_ui()` in notebooks 00, 02 and 05 starts the CAFES Web interface on the
student's laptop and shows a link that opens it. Each notebook starts its own copy, which stops
together with the notebook kernel; all of them show the Studies in `runs/`.

**Python version.** CAFES needs Python 3.10 or newer, and 3.12 works on every
platform (Intel Macs have no prebuilt packages for 3.14 yet); `python3 --version`
shows yours. The `python3` that comes with macOS (Xcode command-line tools) is
3.9 and too old. Install a newer one from [python.org](https://www.python.org/downloads/),
with Homebrew (`brew install python@3.12`), or with
[Miniforge](https://github.com/conda-forge/miniforge)
(`conda create -n py312 python=3.12`, then `conda activate py312`), and run
step 2 with that Python. Conda is used here only to provide Python; CAFES
itself is still installed with pip.

PySCF does not run natively on Windows; Windows users need WSL2.

## For instructors: enabling the language model

The language model is optional. All workshop calculations run locally without an API key.

1. Choose how students get access. Check the rules of your provider first: OpenAI, for example,
   [does not support sharing API keys](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety).
   - *Demonstrate it yourself*: use your own key on the projector. Students skip the step.
   - *One key per student*: with OpenAI, create a separate project, set a monthly spending limit with
     hard enforcement, and invite the students to it. Each student creates their own key there.
   - *University gateway*: if your university offers an OpenAI-compatible service, students use the
     credentials that it gives them.
2. Set the provider URL and model name in `cafes_workshop.py`. The provider must accept OpenAI-style
   `chat/completions` requests. Check that its rate limits allow the whole class to send a request at
   the same time; otherwise let students take turns.
3. Test the Planner exercise in notebook 02 before the session, with a key like the ones students get.
4. After the workshop, revoke the keys that were created for it.

Students paste their key into the optional cell of notebook 02, which hides the input and does not save
it; `clear_llm()` removes it from the running notebook. Do not put a key into a notebook, a slide or a
repository. A student's sentence and Study draft are sent to the provider that you choose.

## After the workshop: your own server

The workshop needs no server. CAFES can also send calculations to any Slurm
server that you can reach over SSH: put your public key on the server and fill in
its address, your username and the CAFES installation there. The steps are in the
CAFES documentation under
[Remote and Slurm execution](https://github.com/lith0419/CAFES/blob/main/docs/guides/remote-execution.md#ssh-to-slurm).

## Known issues

* **Mirror-equivalent H<sub>2</sub>O points.** In notebook 03, geometries related by
  r<sub>1</sub> ↔ r<sub>2</sub> should have identical energies, but in one or two of the ten pairs the CASSCF
  energies differ by up to about 1.4 mHa (about 2.5 mHa after NEVPT2). The fifth
  active orbital is O 2s on one side and the O 2p<sub>x</sub> lone pair on the other; both
  calculations converge. Part 3 of the notebook lets students find this
  themselves. Which pairs differ depends on the
  computer: 1.9/2.4 Å in our macOS runs, also 1.5/1.9 Å in a Linux run.

## Changing the notebooks

The notebooks in this folder are kept without outputs. After editing one,
refresh its executed copy:

```bash
OMP_NUM_THREADS=1 python execute_notebooks.py 02_cafes_adaptive_scan.ipynb
```

For notebook 00, first do its browser steps, so that its last cell has a Study to list.

The script removes the personal link of the Web interface from the copy. Do not
publish a copy saved from JupyterLab, which still contains it.

To move to a new CAFES version, change it in `requirements.txt`, install it, and
refresh all copies (`0*.ipynb`). Then check that the text still fits the results.

## License and citation

Apache License 2.0, as CAFES itself (see `LICENSE`). If you use CAFES, please cite
[arXiv:2610.00943](https://arxiv.org/abs/2610.00943).
