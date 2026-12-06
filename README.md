# Rupture Nucleation and Slow-Slip Bifurcations on Finite-Width Mollified Faults

Analytical linear stability, finite-width fault-zone stiffness phase diagrams, closed-form weakly nonlinear Stuart–Landau bifurcation criteria (including exact full-complex cross-wave duality for arbitrary radiation damping $\tilde{\eta} \ge 0$), and CFL-resolved 1D spectral rate-and-state PDE simulations for faults of finite half-width $\epsilon > 0$ governed by three-dimensional Mollified Elastic Dislocation Theory (MEDT) coupled with internal strain-gradient fault-core elasticity.

---

## Repository Structure

```text
mollified_fault_nucleation/
├── code/
│   ├── verify_all.py             # Single-command verification suite (Checks 1-5) + --figures
│   ├── medt_stability.py         # Exact MEDT multipliers, cusp constants, SL normal form & 1D PDE
│   ├── plot_style.py             # Clean minimalist publication plotting conventions
│   ├── make_figure1.py           # Generates paper/figures/figure1.{pdf,png} (stiffness & phase diagram)
│   ├── make_figure2.py           # Generates paper/figures/figure2.{pdf,png} (nonlinear switch & ETS regime map)
│   └── make_figure3.py           # Generates paper/figures/figure3.{pdf,png} (MEDT space-time slow-slip evolution)
├── paper/
│   ├── manuscript.tex            # Standard LaTeX manuscript (\documentclass[12pt]{article})
│   ├── manuscript.pdf            # Compiled manuscript PDF
│   ├── references.bib            # DOI-verified BibTeX bibliography
│   └── figures/
│       ├── figure1.pdf / .png
│       ├── figure2.pdf / .png
│       └── figure3.pdf / .png
├── CITATION.cff                  # GitHub / Zenodo citation metadata
├── .zenodo.json                  # Zenodo archive metadata
├── Makefile                      # Convenience targets: verify, figures, pdf, all
└── LICENSE                       # MIT License
```

---

## Quickstart

```bash
# 1. Run all 5 analytical & PDE verification checks (~8s):
make verify

# 2. Regenerate vector PDF & PNG figures from scratch:
make figures

# 3. Compile paper/manuscript.pdf:
make pdf
```
