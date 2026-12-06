r"""
Generates Figure 2 (paper/figures/figure2.pdf and figure2.png):
  Weakly nonlinear mechanical switch: dynamic runaway vs. slow-slip limit cycles:
  (a) Closed-form cubic saturation Re(c_1) vs. harmonic dispersion ratio D_2 = K_\epsilon(2k_c) / K_\epsilon(k_c)
  (b) Slow-slip regime selection in (D_0, D_2) for D_0 >= 1: runaway, standing slow slip, and migrating waves
  (c) Saturated slow-slip amplitude vs. supercriticality: Stuart-Landau formula vs. 1D spectral PDE
  (d) Time-domain Mode II MEDT PDE comparison: softening-slope blowup (D_2 = 0.62) vs. valley saturation (D_2 = 1.76)
"""

import os
import tempfile

_mpl_dir = os.path.join(tempfile.gettempdir(), "mpl_cache_qsdem")
os.environ.setdefault("MPLCONFIGDIR", _mpl_dir)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from medt_stability import S_stiffness, re_c1_rational, re_c2_rational, run_1d_rate_state_pde, stuart_landau_c1_c2
from plot_style import add_zero_axes, apply_clean_style, label_panel

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CODE_DIR)
FIG_DIR = os.path.join(REPO_DIR, "paper", "figures")


def build_dispersion_modes(N: int, kc: float, dk_frac: float, D0: float, D2: float) -> np.ndarray:
    m_arr = np.fft.fftfreq(N, d=1.0 / N)
    K_arr = np.zeros(N)
    for idx, m in enumerate(m_arr):
        am = abs(int(round(m)))
        if am == 0:
            K_arr[idx] = D0 * kc
        elif am == 1:
            K_arr[idx] = kc * (1.0 - dk_frac)
        elif am == 2:
            K_arr[idx] = D2 * kc
        else:
            K_arr[idx] = D2 * kc * ((am / 2.0) ** 2)
    return K_arr


def generate_figure2():
    os.makedirs(FIG_DIR, exist_ok=True)
    apply_clean_style()

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0))
    fig.subplots_adjust(hspace=0.33, wspace=0.27)

    # Panel (a): Closed-form Re(c_1) across D_2 (b/a = 1.5 => \omega_0^2 = 0.5)
    ax = axes[0, 0]
    add_zero_axes(ax, x_zero=False, y_zero=True)
    w0sq_a = 0.50
    D2_grid = np.linspace(0.05, 4.5, 500)
    c1_ag = re_c1_rational(w0sq_a, D2_grid, "aging")
    c1_sl = re_c1_rational(w0sq_a, D2_grid, "slip")

    ax.axhspan(-0.12, 0.0, color="#c44e52", alpha=0.09)
    ax.axvline(1.0, color="0.62", lw=1.0, ls=":")
    ax.axvline(4.0 / 3.0, color="#4d9260", lw=1.0, ls=":")

    ax.plot(D2_grid, c1_ag, color="#c44e52", lw=1.95, label=r"Dieterich Aging ($b/a = 1.5$)")
    ax.plot(D2_grid, c1_sl, color="#4d9260", lw=1.8, ls="--", label=r"Ruina Slip ($b/a = 1.5$)")
    c1_planar = float(re_c1_rational(w0sq_a, 2.0, "aging"))
    ax.plot([2.0], [c1_planar], "o", color="#111111", ms=5.0, zorder=5, label=r"Planar $\epsilon = 0$ ($D_2 = 2$)")

    ax.text(3.15, 0.14, "Supercritical\n(slow-slip cycles)", fontsize=8.0, ha="center", color="0.22")
    ax.text(0.55, -0.075, "Subcritical", fontsize=7.6, ha="center", color="#7a1f24")

    ax.set_xlim(0.05, 4.5)
    ax.set_ylim(-0.10, 1.04)
    ax.set_xlabel(r"Harmonic stiffness ratio $D_2 = K_\epsilon(2k_c) / K_\epsilon(k_c)$")
    ax.set_ylabel(r"Cubic saturation $\mathrm{Re}\,c_1$")
    label_panel(ax, "a", "Nonlinear slow-slip criticality")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel (b): Pattern selection in (D_0, D_2) on center-manifold-valid domain D_0 >= 1 (b/a = 1.4 => \omega_0^2 = 0.4)
    ax = axes[0, 1]
    w0sq_b = 0.40
    d0_arr = np.linspace(1.0, 4.4, 360)
    d2_arr = np.linspace(0.1, 4.4, 360)
    D0M, D2M = np.meshgrid(d0_arr, d2_arr, indexing="ij")
    C1M = re_c1_rational(w0sq_b, D2M, "aging")
    C2M = re_c2_rational(w0sq_b, D0M, "aging")

    # For D_0 >= 1, C2M >= 0 everywhere, so C1M > 0 automatically implies C1M + C2M > 0:
    regime = np.zeros_like(D0M)
    standing = (C1M > 0.0) & (C1M >= C2M)
    traveling = (C1M > 0.0) & (C2M > C1M)
    regime[standing] = 1.0
    regime[traveling] = 2.0

    ax.contourf(
        D0M, D2M, regime,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=["#f6d9d9", "#dce9f5", "#d9ede0"],
        alpha=0.72,
    )
    ax.axhline(1.0, color="#7a1f24", lw=1.5)
    diff_c = np.where(D2M >= 1.0, C2M - C1M, np.nan)
    ax.contour(D0M, D2M, diff_c, levels=[0.0], colors=["#21578a"], linewidths=1.6, linestyles="--")

    ax.text(2.70, 0.52, "Subcritical runaway\n(dynamic earthquakes)", fontsize=8.0, ha="center", va="center", color="#7a1f24")
    ax.text(1.42, 3.05, "Standing\nslow slip", fontsize=8.2, ha="center", va="center", color="#1b4370")
    ax.text(3.22, 2.50, "Migrating\nslow-slip waves\n(ETS)", fontsize=8.2, ha="center", va="center", color="#225b34")

    ax.set_xlim(1.0, 4.4)
    ax.set_ylim(0.1, 4.4)
    ax.set_xlabel(r"Uniform-mode stiffness ratio $D_0 = K_0 / K_\epsilon(k_c)$")
    ax.set_ylabel(r"Second-harmonic ratio $D_2 = K_\epsilon(2k_c) / K_\epsilon(k_c)$")
    label_panel(ax, "b", "Standing vs. migrating slow slip")

    # Panel (c): Traveling slow-slip wave amplitude vs. supercriticality (1D PDE vs. exact SL)
    ax = axes[1, 0]
    a_v, b_v, eta_v = 0.010, 0.014, 5e-4
    kc_v = b_v - a_v - eta_v
    D0_c, D2_c = 2.6, 3.0
    dk_dense = np.linspace(0.0, 0.015, 200)
    sig_dense = kc_v * dk_dense / (2.0 * (a_v + eta_v))

    w0_ag, c1_ag_e, _ = stuart_landau_c1_c2(a_v, b_v, eta_v, D0_c * kc_v, D2_c * kc_v, "aging")
    w0_sl, c1_sl_e, _ = stuart_landau_c1_c2(a_v, b_v, eta_v, D0_c * kc_v, D2_c * kc_v, "slip")

    ax.plot(100.0 * dk_dense, 2.0 * np.sqrt(sig_dense / np.real(c1_ag_e)), color="#c44e52", lw=1.9,
            label=r"Stuart–Landau (Aging)")
    ax.plot(100.0 * dk_dense, 2.0 * np.sqrt(sig_dense / np.real(c1_sl_e)), color="#4d9260", lw=1.8, ls="--",
            label=r"Stuart–Landau (Slip)")

    dk_pts = [0.0015, 0.004, 0.008, 0.0125]
    N_p = 16
    x_p = np.linspace(0.0, 2.0 * np.pi, N_p, endpoint=False)
    for law, col, mk, w0_l, c1_l, lbl in [
        ("aging", "#c44e52", "o", w0_ag, c1_ag_e, "1D PDE (Aging)"),
        ("slip", "#4d9260", "s", w0_sl, c1_sl_e, "1D PDE (Slip)"),
    ]:
        amps = []
        for dk in dk_pts:
            sig = kc_v * dk / (2.0 * (a_v + eta_v))
            A_est = math.sqrt(sig / float(np.real(c1_l)))
            K_m = build_dispersion_modes(N_p, kc_v, dk, D0_c, D2_c)
            q2 = -1.0 / (1.0 + 1j * w0_l)
            v_init = np.real(2.0 * (0.85 * A_est) * np.exp(1j * x_p))
            w_init = np.real(2.0 * (0.85 * A_est) * q2 * np.exp(1j * x_p))
            _, vh, st_c = run_1d_rate_state_pde(
                K_m, a=a_v, b=b_v, eta=eta_v, law=law, v0=v_init, w0_field=w_init,
                tmax=3200.0, dt=0.025, save_stride=400,
            )
            assert st_c == "BOUNDED"
            A_num = float(np.abs(np.fft.fft(vh[-1])[1]) / N_p)
            amps.append(2.0 * A_num)
        ax.plot(100.0 * np.array(dk_pts), amps, mk, color=col, ms=4.8, mfc="white", mew=1.25, label=lbl)

    ax.set_xlim(0.0, 1.5)
    ax.set_ylim(0.0, 0.135)
    ax.set_xlabel(r"Supercriticality $(\kappa_{\mathrm{crit}} - \kappa(k_c)) / \kappa_{\mathrm{crit}}$ (%)")
    ax.set_ylabel(r"Peak amplitude $\max|\ln(V / V_0)|$")
    label_panel(ax, "c", "Slow-slip amplitude verification")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel (d): True Mode II MEDT softening-slope runaway vs. stiffness-valley saturation
    # Both share identical friction parameters (a=0.010, b=0.014, eta_d=1e-5 => kc_d=0.00399),
    # identical 1.8% supercriticality, identical initial perturbation, and CFL-resolved dt = 0.004!
    ax = axes[1, 1]
    N_d = 64
    m_d = np.abs(np.round(np.fft.fftfreq(N_d, d=1.0 / N_d))).astype(int)
    x_d = np.linspace(0.0, 2.0 * np.pi, N_d, endpoint=False)
    eta_d = 1e-5
    kc_d = b_v - a_v - eta_d
    w0_d = math.sqrt(kc_d / (a_v + eta_d))
    q2_d = -1.0 / (1.0 + 1j * w0_d)
    v_seed = np.real(2.0 * 0.035 * np.exp(1j * x_d))
    w_seed = np.real(2.0 * 0.035 * q2_d * np.exp(1j * x_d))

    # 1. MEDT stiffness-valley mode (\chi = 0.018, q_fund = 2.70 => D_2 = 1.76 > 4/3): saturates smoothly!
    Pi_val = float(S_stiffness(2.70, 0.018, "II")) / (1.0 - 0.018)
    K_val = np.where(m_d == 0, 2.8 * kc_d, (kc_d / Pi_val) * S_stiffness(m_d * 2.70, 0.018, "II"))
    ts_val, vh_val, st_val = run_1d_rate_state_pde(
        K_val, a=a_v, b=b_v, eta=eta_d, law="aging", v0=v_seed, w0_field=w_seed,
        tmax=850.0, dt=0.004, save_stride=25,
    )

    # 2. MEDT softening-slope mode (\chi = 0.002, q_fund = 1.25 => D_2 = 0.62 < 1): physical dynamic runaway!
    Pi_sub = float(S_stiffness(1.25, 0.002, "II")) / (1.0 - 0.018)
    K_sub = np.where(m_d == 0, 2.8 * kc_d, (kc_d / Pi_sub) * S_stiffness(m_d * 1.25, 0.002, "II"))
    ts_sub, vh_sub, st_sub = run_1d_rate_state_pde(
        K_sub, a=a_v, b=b_v, eta=eta_d, law="aging", v0=v_seed, w0_field=w_seed,
        tmax=850.0, dt=0.004, save_stride=10, blowup_cap=6.0,
    )
    assert st_val == "BOUNDED" and st_sub == "BLOWUP"

    vmax_sub = np.max(vh_sub, axis=1)
    idx_exit = np.where(vmax_sub > 2.35)[0]
    cut_sub = int(idx_exit[0]) + 1 if len(idx_exit) > 0 else len(ts_sub)
    ax.plot(ts_val, np.max(vh_val, axis=1), color="#21578a", lw=2.0, label=r"Stiffness valley ($D_2 = 1.76$)")
    ax.plot(ts_sub[:cut_sub], vmax_sub[:cut_sub], color="#c44e52", lw=1.9, label=r"Softening slope ($D_2 = 0.62$)")

    ax.set_xlim(0.0, 850.0)
    ax.set_ylim(0.0, 2.2)
    ax.set_xlabel(r"Dimensionless time $\hat{t} = V_0 t / d_c$")
    ax.set_ylabel(r"Peak log slip speed $\max_x \ln(V / V_0)$")
    label_panel(ax, "d", "Slow-slip saturation vs. dynamic blowup")
    ax.legend(loc="upper right", fontsize=7.6)

    pdf_path = os.path.join(FIG_DIR, "figure2.pdf")
    png_path = os.path.join(FIG_DIR, "figure2.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 2 to {pdf_path} and {png_path}")


if __name__ == "__main__":
    generate_figure2()
