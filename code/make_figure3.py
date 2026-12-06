r"""
Generates Figure 3 (paper/figures/figure3.pdf and figure3.png):
  Direct nonlinear 1D spectral rate-and-state simulations on a genuine Mode II MEDT
  finite-width fault zone (S_II(q; \chi) = q e^{-q} + \chi q^2, \chi = 0.018 < \chi_*):
  (a) Space-time evolution of standing slow-slip cycles in the detached MEDT band (D_0 = 1.25)
  (b) Two-sided spatial slip-velocity profiles \ln(V(x, \hat{t}) / V_0) through a standing cycle
  (c) Space-time evolution of spontaneously migrating slow-slip waves (ETS, D_0 = 2.80)
  (d) Two-sided spatial slip-velocity profiles \ln(V(x, \hat{t}) / V_0) as the slow-slip wave migrates
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache_qsdem"
os.makedirs("/tmp/mpl_cache_qsdem", exist_ok=True)

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from medt_stability import S_stiffness, run_1d_rate_state_pde
from plot_style import add_zero_axes, apply_clean_style, label_panel, make_spacetime_cmap

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CODE_DIR)
FIG_DIR = os.path.join(REPO_DIR, "paper", "figures")


def build_true_medt_modes(N: int, L_over_eps: float, chi: float, Pi: float, kc: float, D0: float) -> np.ndarray:
    """
    Constructs exact Mode II MEDT stiffness kappa(k_m) = (kc / Pi) * S_II(|k_m| * eps; chi)
    for all nonzero harmonics m != 0 on a periodic fault of length L, with uniform loading
    stiffness kappa(0) = D0 * kc.
    """
    m_arr = np.fft.fftfreq(N, d=1.0 / N)
    q1 = 2.0 * np.pi / L_over_eps
    K_modes = np.zeros(N)
    for idx, m in enumerate(m_arr):
        am = abs(int(round(m)))
        if am == 0:
            K_modes[idx] = D0 * kc
        else:
            qm = am * q1
            K_modes[idx] = (kc / Pi) * float(S_stiffness(qm, chi, mode="II"))
    return K_modes


def generate_figure3():
    os.makedirs(FIG_DIR, exist_ok=True)
    apply_clean_style()
    cmap = make_spacetime_cmap()

    # Physical MEDT valley parameters:
    #   chi = 0.018 < chi_* = 0.0379; L / eps = 4.65 => q_1 = 1.351 (STABLE: S = 0.383 > Pi),
    #   q_2 = 2.702 (DETACHED VALLEY MINIMUM: S_min = 0.3128 < Pi = 0.319, ~2% supercritical!),
    #   q_3 = 4.054 (STABLE: S = 0.366 > Pi), q_4 = 5.405 (STIFF WALL: S = 0.550, D_2 = 1.76 > 4/3!).
    N = 64
    L_eps = 4.65
    chi_v = 0.018
    Pi_v = 0.319
    a_v, b_v, eta_v = 0.010, 0.014, 4e-4
    kc_v = b_v - a_v - eta_v
    w0 = math.sqrt(kc_v / (a_v + eta_v))

    x_eps = np.linspace(-0.5 * L_eps, 0.5 * L_eps, N, endpoint=False)
    kx2 = 2.0 * (2.0 * np.pi / L_eps) * x_eps
    q_state = -1.0 / (1.0 + 1j * w0)

    # 1. Standing slow-slip simulation (D_0 = 1.25 => Re(c_2) < Re(c_1))
    # Initialize with mixed m=1 (long-wavelength) + asymmetric m=2 perturbation: m=1 decays while m=2 locks onto standing SSE!
    K_stand = build_true_medt_modes(N, L_eps, chi_v, Pi_v, kc_v, D0=1.25)
    v0_s = 0.04 * np.cos(0.5 * kx2) + np.real(0.055 * np.exp(1j * kx2) + 0.035 * np.exp(-1j * kx2))
    w0_s = -0.02 * np.cos(0.5 * kx2) + np.real(q_state * (0.055 * np.exp(1j * kx2) + 0.035 * np.exp(-1j * kx2)))
    ts_s, vh_s, _ = run_1d_rate_state_pde(
        K_stand, a=a_v, b=b_v, eta=eta_v, law="aging", v0=v0_s, w0_field=w0_s,
        tmax=2200.0, dt=0.02, save_stride=5,
    )

    # 2. Migrating slow-slip wave simulation (D_0 = 2.80 => Re(c_2) > Re(c_1) > 0)
    # Initialize with nearly standing perturbation (0.048 right + 0.038 left) + m=1 noise: spontaneously selects pure traveling ETS wave!
    K_trav = build_true_medt_modes(N, L_eps, chi_v, Pi_v, kc_v, D0=2.80)
    v0_t = 0.03 * np.sin(0.5 * kx2) + np.real(0.052 * np.exp(1j * kx2) + 0.036 * np.exp(-1j * kx2))
    w0_t = -0.015 * np.sin(0.5 * kx2) + np.real(q_state * (0.052 * np.exp(1j * kx2) + 0.036 * np.exp(-1j * kx2)))
    ts_t, vh_t, _ = run_1d_rate_state_pde(
        K_trav, a=a_v, b=b_v, eta=eta_v, law="aging", v0=v0_t, w0_field=w0_t,
        tmax=2200.0, dt=0.02, save_stride=5,
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0))
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # Periodic wrap endpoint so x/eps spans [-L/2, +L/2] cleanly:
    x_wrap = np.append(x_eps, 0.5 * L_eps)

    def wrap_cols(arr2d):
        return np.concatenate([arr2d, arr2d[:, :1]], axis=1)

    # Panel (a): Standing slow-slip space-time diagram (last ~60 time units)
    ax = axes[0, 0]
    mask_ts = ts_s >= 2140.0
    t_win_s = ts_s[mask_ts] - 2140.0
    field_s = wrap_cols(vh_s[mask_ts])
    XX, TT = np.meshgrid(x_wrap, t_win_s, indexing="xy")
    vmax_st = 0.38
    im1 = ax.pcolormesh(XX, TT, field_s, cmap=cmap, vmin=-vmax_st, vmax=vmax_st, shading="gouraud", rasterized=True)
    ax.contour(XX, TT, field_s, levels=[-0.20, -0.08, 0.08, 0.20], colors="k", linestyles="solid", linewidths=0.42, alpha=0.5)
    ax.set_xlim(-0.5 * L_eps, 0.5 * L_eps)
    ax.set_ylim(0.0, 60.0)
    ax.set_xlabel(r"Along-strike position $x / \epsilon$")
    ax.set_ylabel(r"Dimensionless time $\Delta\hat{t}$")
    label_panel(ax, "a", r"Standing slow slip ($D_0 = 1.25$)")
    cbar1 = fig.colorbar(im1, ax=ax, pad=0.025, fraction=0.046, ticks=[-0.3, -0.15, 0.0, 0.15, 0.3])
    cbar1.set_label(r"$\ln(V / V_0)$", fontsize=8.5)
    cbar1.ax.tick_params(labelsize=7.8, direction="in")

    # Panel (b): Spatial slip-rate profiles through a standing slow-slip cycle
    ax = axes[0, 1]
    add_zero_axes(ax)
    period_est = 2.0 * np.pi / w0
    t_base_s = 2160.0
    prof_colors = ["#21578a", "#2ca2c2", "#4d9260", "#e08244", "#c44e52"]
    for idx_p, frac in enumerate([0.0, 0.15, 0.30, 0.45, 0.60]):
        t_q = t_base_s + frac * period_est
        k_i = int(np.argmin(np.abs(ts_s - t_q)))
        prof_w = np.append(vh_s[k_i], vh_s[k_i, 0])
        ax.plot(x_wrap, prof_w, color=prof_colors[idx_p], lw=1.65, label=rf"$\Delta\hat{{t}} / T = {frac:.2f}$")

    ax.set_xlim(-0.5 * L_eps, 0.5 * L_eps)
    ax.set_ylim(-0.36, 0.68)
    ax.set_xlabel(r"Along-strike position $x / \epsilon$")
    ax.set_ylabel(r"Log slip speed $\ln(V / V_0)$")
    label_panel(ax, "b", "Standing slow-slip profiles")
    ax.legend(loc="upper right", fontsize=7.3, ncol=2, columnspacing=0.7)

    # Panel (c): Migrating slow-slip wave space-time diagram (last ~60 time units)
    ax = axes[1, 0]
    mask_tt = ts_t >= 2140.0
    t_win_t = ts_t[mask_tt] - 2140.0
    field_t = wrap_cols(vh_t[mask_tt])
    XXt, TTt = np.meshgrid(x_wrap, t_win_t, indexing="xy")
    vmax_tr = 0.30
    im2 = ax.pcolormesh(XXt, TTt, field_t, cmap=cmap, vmin=-vmax_tr, vmax=vmax_tr, shading="gouraud", rasterized=True)
    ax.contour(XXt, TTt, field_t, levels=[-0.16, -0.06, 0.06, 0.16], colors="k", linestyles="solid", linewidths=0.42, alpha=0.5)
    ax.set_xlim(-0.5 * L_eps, 0.5 * L_eps)
    ax.set_ylim(0.0, 60.0)
    ax.set_xlabel(r"Along-strike position $x / \epsilon$")
    ax.set_ylabel(r"Dimensionless time $\Delta\hat{t}$")
    label_panel(ax, "c", r"Migrating slow-slip waves ($D_0 = 2.80$)")
    cbar2 = fig.colorbar(im2, ax=ax, pad=0.025, fraction=0.046, ticks=[-0.3, -0.15, 0.0, 0.15, 0.3])
    cbar2.set_label(r"$\ln(V / V_0)$", fontsize=8.5)
    cbar2.ax.tick_params(labelsize=7.8, direction="in")

    # Panel (d): Spatial slip-rate profiles through time as slow-slip wave migrates
    ax = axes[1, 1]
    add_zero_axes(ax)
    t_base_t = 2160.0
    for idx_p, frac in enumerate([0.0, 0.18, 0.36, 0.54, 0.72]):
        t_q = t_base_t + frac * period_est
        k_i = int(np.argmin(np.abs(ts_t - t_q)))
        prof_w = np.append(vh_t[k_i], vh_t[k_i, 0])
        ax.plot(x_wrap, prof_w, color=prof_colors[idx_p], lw=1.65, label=rf"$\Delta\hat{{t}} / T = {frac:.2f}$")

    ax.set_xlim(-0.5 * L_eps, 0.5 * L_eps)
    ax.set_ylim(-0.32, 0.52)
    ax.set_xlabel(r"Along-strike position $x / \epsilon$")
    ax.set_ylabel(r"Log slip speed $\ln(V / V_0)$")
    label_panel(ax, "d", "Migrating slow-slip profiles")
    ax.legend(loc="upper right", fontsize=7.3, ncol=2, columnspacing=0.7)

    pdf_path = os.path.join(FIG_DIR, "figure3.pdf")
    png_path = os.path.join(FIG_DIR, "figure3.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 3 to {pdf_path} and {png_path}")


if __name__ == "__main__":
    generate_figure3()
