r"""
Generates Figure 1 (paper/figures/figure1.pdf and figure1.png):
  Finite-width mollified fault stiffness & linear nucleation regimes:
  (a) Two-sided non-singular real-space MEDT traction kernels vs. singular planar kernel
  (b) Mode II dimensionless spectral stiffness S_II(q; \chi) & detached slow-slip band
  (c) Exact (\Pi, \chi) cusp phase diagram for Mode II and Mode III
  (d) Bounded-segment stability map in (W / L_{b-a}, \epsilon / L_{b-a}) showing unconditional stabilization
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache_qsdem"
os.makedirs("/tmp/mpl_cache_qsdem", exist_ok=True)

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from medt_stability import (
    K_realspace_rational,
    M_II_exact,
    M_III_exact,
    S_stiffness,
    cusp_constants,
    fold_curve_parametric,
)
from plot_style import add_zero_axes, apply_clean_style, label_panel

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CODE_DIR)
FIG_DIR = os.path.join(REPO_DIR, "paper", "figures")

lag64_k, lag64_w = np.polynomial.laguerre.laggauss(64)


def numerical_cosine_kernel(x_val: float, mode: str = "II") -> float:
    """Computes +(1/2pi) int_0^inf k M(k) cos(k x) dk via Gauss-Laguerre quadrature."""
    k = lag64_k
    poly = 1.0 if mode == "II" else (1.0 + 0.5 * k)
    return float((1.0 / (2.0 * np.pi)) * np.sum(lag64_w * k * poly * np.cos(k * x_val)))


def generate_figure1():
    os.makedirs(FIG_DIR, exist_ok=True)
    apply_clean_style()

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0))
    fig.subplots_adjust(hspace=0.33, wspace=0.27)

    # Panel (a): Two-sided non-singular MEDT traction kernels in space
    ax = axes[0, 0]
    add_zero_axes(ax)
    x_grid = np.linspace(-5.0, 5.0, 1001)
    k_ii = K_realspace_rational(x_grid, eps=1.0, mode="II")
    k_iii = K_realspace_rational(x_grid, eps=1.0, mode="III")

    x_pl_pos = np.linspace(0.65, 5.0, 200)
    k_pl_pos = -1.0 / (2.0 * np.pi * (x_pl_pos**2))

    x_pts = np.array([-4.0, -2.5, -1.4, -0.6, 0.0, 0.6, 1.4, 2.5, 4.0])
    k_ii_pts = np.array([numerical_cosine_kernel(xv, "II") for xv in x_pts])
    k_iii_pts = np.array([numerical_cosine_kernel(xv, "III") for xv in x_pts])

    ax.plot(x_grid, k_iii, color="#21578a", lw=1.8, ls="--", label="Mode III MEDT")
    ax.plot(x_grid, k_ii, color="#c44e52", lw=1.9, label="Mode II MEDT")
    ax.plot(x_pl_pos, k_pl_pos, color="0.52", lw=1.35, ls=":", label=r"Planar ($\epsilon \to 0$)")
    ax.plot(-x_pl_pos, k_pl_pos, color="0.52", lw=1.35, ls=":")
    ax.plot(x_pts, k_ii_pts, "o", color="#c44e52", ms=4.2, mfc="white", mew=1.15, label="Fourier check")
    ax.plot(x_pts, k_iii_pts, "o", color="#21578a", ms=4.0, mfc="white", mew=1.1)

    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-0.085, 0.355)
    ax.set_xlabel(r"Along-fault distance $x / \epsilon$")
    ax.set_ylabel(r"Traction kernel $\epsilon\,K_\epsilon(x) / \mu'$")
    label_panel(ax, "a", "Spatial traction kernels")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel (b): Mode II spectral fault-zone stiffness S_II(q; \chi)
    ax = axes[0, 1]
    q_arr = np.linspace(0.0, 6.0, 600)
    qc_ii, chi_s_ii, Pi_s_ii = cusp_constants("II")
    chi_dmg = 0.018
    Pi_line = 0.345
    S_dmg = S_stiffness(q_arr, chi_dmg, "II")

    ax.plot(q_arr, q_arr, color="0.55", lw=1.3, ls=":", label=r"Planar ($\epsilon \to 0$)")
    ax.plot(q_arr, S_stiffness(q_arr, 0.055, "II"), color="#21578a", lw=1.7, label=r"Stiff core ($\chi = 0.055$)")
    ax.plot(q_arr, S_stiffness(q_arr, chi_s_ii, "II"), color="#e08244", lw=1.75,
            label=rf"Critical cusp ($\chi_* = {chi_s_ii:.3f}$)")
    ax.plot(q_arr, S_dmg, color="#c44e52", lw=1.95, label=r"Compliant core ($\chi = 0.018$)")
    ax.plot(q_arr, S_stiffness(q_arr, 0.0, "II"), color="0.40", lw=1.35, ls="-.", label=r"Pure MEDT ($\chi = 0$)")
    ax.plot([qc_ii], [Pi_s_ii], "*", color="#e08244", ms=9.0, mec="black", mew=0.65, zorder=5)

    # Highlight detached instability band (q_b, q_c) at Pi = 0.345:
    roots_mask = np.where((q_arr > 1.2) & (S_dmg < Pi_line))[0]
    qb_v, qc_v = float(q_arr[roots_mask[0]]), float(q_arr[roots_mask[-1]])
    ax.axhline(Pi_line, color="#c44e52", lw=1.0, ls="--", alpha=0.75)
    ax.fill_between(
        q_arr[roots_mask], S_dmg[roots_mask], Pi_line,
        color="#c44e52", alpha=0.14, label="Detached unstable band",
    )

    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel(r"Dimensionless wavenumber $q = |k|\epsilon$")
    ax.set_ylabel(r"Stiffness $\mathcal{S}_{\mathrm{II}}(q; \chi) = 2\epsilon K_\epsilon(k) / \mu'$")
    label_panel(ax, "b", "Spectral fault-zone stiffness")
    ax.legend(loc="upper left", bbox_to_anchor=(0.17, 0.99), fontsize=7.0, labelspacing=0.22)

    # Panel (c): Exact (\Pi, \chi) cusp phase diagram
    ax = axes[1, 0]
    (Pi_up2, chi_up2), (Pi_lo2, chi_lo2) = fold_curve_parametric("II")
    (Pi_up3, chi_up3), (Pi_lo3, chi_lo3) = fold_curve_parametric("III")
    _, chi_s_iii, Pi_s_iii = cusp_constants("III")

    chi_fill = np.linspace(0.0, chi_s_ii, 250)
    Pi_lo_i = np.interp(chi_fill, chi_lo2[::-1], Pi_lo2[::-1])
    Pi_up_i = np.interp(chi_fill, chi_up2, Pi_up2)
    ax.fill_betweenx(chi_fill, Pi_lo_i, Pi_up_i, color="#c44e52", alpha=0.13, label="Mode II detached-band wedge")

    ax.plot(Pi_up2, chi_up2, color="#c44e52", lw=1.85, label=r"Mode II $\Pi_{\max}(\chi)$")
    ax.plot(Pi_lo2, chi_lo2, color="#c44e52", lw=1.65, ls="--", label=r"Mode II $\Pi_{\min}(\chi)$")
    ax.plot([Pi_s_ii], [chi_s_ii], "*", color="#e08244", ms=9.0, mec="black", mew=0.65, zorder=5,
            label=r"Mode II cusp ($q_c = \varphi$)")

    ax.plot(Pi_up3, chi_up3, color="#21578a", lw=1.6, ls="-.", label="Mode III fold boundary")
    ax.plot(Pi_lo3, chi_lo3, color="#21578a", lw=1.6, ls="-.")
    ax.plot([Pi_s_iii], [chi_s_iii], "D", color="#21578a", ms=5.5, mec="black", mew=0.65, zorder=5,
            label="Mode III cusp")

    ax.set_xlim(0.0, 0.76)
    ax.set_ylim(0.0, 0.055)
    ax.set_xlabel(r"Dimensionless fault-zone thickness $\Pi = \epsilon / L_{b-a}$")
    ax.set_ylabel(r"Core-to-host modulus ratio $\chi = 2\alpha_g\mu_{\mathrm{fz}} / \mu'$")
    label_panel(ax, "c", "Cusp phase diagram")
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel (d): Bounded-segment stability map in (W / L_{b-a}, \epsilon / L_{b-a}) for Mode II
    ax = axes[1, 1]
    W_arr = np.linspace(0.8, 12.0, 360)
    eps_arr = np.linspace(0.005, 2.8, 360)
    WW, EE = np.meshgrid(W_arr, eps_arr, indexing="ij")

    # On segment of width W, admissible modes have q_m = m * pi * eps / W (m = 1, 2, ...).
    # Segment is unstable iff min_{m >= 1} S_II(q_m; chi) < eps / L_{b-a}.
    for chi_v, col, ls, lbl in [
        (0.018, "#c44e52", "-", r"Compliant core ($\chi = 0.018$)"),
        (0.038, "#e08244", "--", r"Cusp core ($\chi = 0.038$)"),
        (0.075, "#21578a", "-.", r"Stiff core ($\chi = 0.075$)"),
    ]:
        min_S = np.full_like(WW, np.inf)
        for m_harm in range(1, 14):
            qm = m_harm * np.pi * EE / WW
            min_S = np.minimum(min_S, S_stiffness(qm, chi_v, "II"))
        diff_field = min_S - EE  # < 0 unstable, > 0 unconditionally stable
        if chi_v < 0.02:
            ax.contourf(WW, EE, diff_field, levels=[-10.0, 0.0], colors=["#c44e52"], alpha=0.11)
        cs = ax.contour(WW, EE, diff_field, levels=[0.0], colors=[col], linestyles=[ls], linewidths=1.8)
        ax.plot([], [], color=col, ls=ls, lw=1.8, label=lbl)

    ax.axvline(np.pi, color="0.55", lw=1.15, ls=":", label=r"Planar cutoff $W = \pi L_{b-a}$")
    ax.text(7.6, 2.18, "Unconditionally stable\n(steady creep)", fontsize=8.3, ha="center", va="center", color="0.22")
    ax.text(8.3, 0.42, "Unstable\n(slow slip / earthquakes)", fontsize=8.3, ha="center", va="center", color="#7a1f24")

    ax.set_xlim(0.8, 12.0)
    ax.set_ylim(0.0, 2.8)
    ax.set_xlabel(r"Normalized fault-segment width $W / L_{b-a}$")
    ax.set_ylabel(r"Normalized half-width $\epsilon / L_{b-a}$")
    label_panel(ax, "d", "Bounded-fault stabilization")
    ax.legend(loc="upper left", fontsize=7.4)

    pdf_path = os.path.join(FIG_DIR, "figure1.pdf")
    png_path = os.path.join(FIG_DIR, "figure1.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 1 to {pdf_path} and {png_path}")


if __name__ == "__main__":
    generate_figure1()
