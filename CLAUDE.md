# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research compendium for the paper "Rupture Nucleation and Slow-Slip Bifurcations on Finite-Width Mollified Faults". `code/` holds the analytical and spectral-PDE Python that checks every closed-form result and draws the figures. `paper/` holds the LaTeX manuscript. The only dependencies are numpy and matplotlib. There is no requirements file and no test framework: `code/verify_all.py` is the test suite, with hard numerical tolerances in `assert` statements.

## Commands

```bash
make verify     # run Checks 1-5 (about 50 s here; Checks 4-5 are long PDE integrations)
make figures    # run the checks, then overwrite paper/figures/figure{1,2,3}.{pdf,png}
make pdf        # pdflatex -> bibtex -> pdflatex x3 in paper/
make clean      # remove LaTeX aux files
```

- **Python interpreter:** the Makefile tries macOS paths first (Homebrew `python3.14`, MacTeX `pdflatex`/`bibtex`), then falls back to `python3`. On this Linux machine `/usr/bin/python3` has no numpy, so pass an interpreter that does: `make verify PYTHON=/home/meade/miniforge3/bin/python3.13`.
- **Run one check:** `cd code && python -c "import verify_all; verify_all.check_3_stuart_landau_rational_and_full_duality()"`. Each `check_N_*` function is independent.
- **Regenerate one figure:** `python code/make_figure2.py`.

## Architecture

- **Flat imports:** modules in `code/` import each other by bare name (`from medt_stability import ...`), not as a package, despite `__init__.py`. Run scripts as `python code/<script>.py` or from inside `code/`.
- **`medt_stability.py` is the mathematical core.** It contains:
  - the exact MEDT spectral multipliers `M_II`/`M_III`, checked against Bessel-quadrature `M_quadrature`;
  - the rational real-space kernels;
  - the fault-zone stiffness `S(q; chi) = q M(q) + chi q^2`, with `q = |k| eps`;
  - the cusp constants and fold curves;
  - the Stuart–Landau coefficients `stuart_landau_c1_c2` (center-manifold reduction for any radiation damping eta), and their closed-form quasistatic (eta -> 0) counterparts `re_c1_rational`/`re_c2_rational`.
- **PDE integrator:** `run_1d_rate_state_pde` integrates the 1D rate-and-state PDE on a periodic domain with pseudo-spectral RK4.
  - Variables are `v = ln(V/V0)` and `w = ln(V0 theta/dc)`, in dimensionless time.
  - `K_modes` holds the stiffness Fourier multipliers in `np.fft.fftfreq` order.
  - It raises `ValueError` when `max(K)*dt/(a+eta) > 2.5` (explicit RK4 stability limit), so pick `dt` to suit the stiffest mode.
  - It returns status `"BOUNDED"` or `"BLOWUP"`; `"BLOWUP"` means `|v|` exceeded `blowup_cap`.
- **Stiffness-spectrum builders live in the figure scripts:**
  - `build_dispersion_modes` in `make_figure2.py` builds a synthetic D0/D2 dispersion.
  - `build_true_medt_modes` in `make_figure3.py` builds the exact Mode II MEDT spectrum, with `kappa(0) = D0*kc`.
  - `numerical_cosine_kernel` is in `make_figure1.py`.

  `verify_all.py` imports all three from the figure scripts, so editing these helpers changes the verification checks too.
- **Notation used throughout:** `kc = b - a - eta` (critical stiffness), `D0 = kappa(0)/kappa_crit`, `D2 = kappa(2k_c)/kappa_crit`, `chi` = fault-core gradient-stiffness parameter, `Pi` = stiffness threshold. The law is selected by `law="aging"` (Dieterich) or `law="slip"` (Ruina).
- **Figure scripts:** each one sets `MPLCONFIGDIR` to a temp dir and selects the Agg backend before importing pyplot. Output paths resolve relative to the script file. Style comes from `plot_style.apply_clean_style()` and `label_panel()`: no gridlines, inward ticks on all four sides, frameless legends.

## Keeping the repository consistent

- **Generated outputs are committed:** `paper/figures/*.pdf|png` and `paper/manuscript.pdf`. Past commits rebuild `manuscript.pdf` whenever `manuscript.tex` changes, and regenerate figures whenever figure-affecting code changes.
- **Hand-copied numbers:** `manuscript.tex` contains numbers taken from code output:
  - cusp constants such as `chi_* = 0.0379`, `Pi_* = 0.420`, `q_c = 2.2695`;
  - simulation parameters in figure captions and text, such as `a, b, eta`, `chi = 0.018`, `Pi = 0.319`, `L/eps = 4.65`, `D0`, `D2`.

  If parameters change in `verify_all.py` or the `make_figure*.py` scripts, update the matching text.
- **Title and author list:** these appear in `manuscript.tex`, `CITATION.cff`, `.zenodo.json` and `README.md`. Change them together.
- **Code file list:** the manuscript's "Code Availability and Provenance" section and the README's repository tree both list the code files by name.
- **Bibliography:** `references.bib` is described as DOI-verified (recent commits fixed journal/DOI errors), so check the DOI and venue when adding entries. The bibliography uses `apacite`, so citations use its syntax, e.g. `\cite<for example,>{key}`.
