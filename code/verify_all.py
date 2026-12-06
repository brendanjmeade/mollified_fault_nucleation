r"""
Master Verification & Figure Generation Suite for:
  Meade, B. (2026), "Rupture Nucleation and Slow-Slip Bifurcations on Finite-Width Mollified Faults"

Usage:
  python3 verify_all.py            # Runs all 5 analytical & PDE verification checks (~8s)
  python3 verify_all.py --figures  # Also regenerates paper/figures/figure{1..3}.{pdf,png}
"""

import math
import sys
import numpy as np

from medt_stability import (
    K_realspace_rational,
    M_II_exact,
    M_III_exact,
    M_quadrature,
    cusp_constants,
    re_c1_rational,
    re_c2_rational,
    run_1d_rate_state_pde,
    stuart_landau_c1_c2,
)
from make_figure1 import generate_figure1, numerical_cosine_kernel
from make_figure2 import build_dispersion_modes, generate_figure2
from make_figure3 import build_true_medt_modes, generate_figure3


def check_1_medt_multipliers_and_kernels():
    print("\n[Check 1] Elementary 3D-to-2D MEDT Spectral Multipliers & Rational Real-Space Kernels")
    max_err_m = 0.0
    for qv in [0.2, 0.5, 1.0, 1.8, 3.2]:
        e2 = abs(float(M_II_exact(qv)) - M_quadrature(qv, "II"))
        e3 = abs(float(M_III_exact(qv)) - M_quadrature(qv, "III"))
        max_err_m = max(max_err_m, e2, e3)

    max_err_k = 0.0
    for xv in [0.0, 0.5, 1.2, 2.5]:
        e2k = abs(float(K_realspace_rational(xv, 1.0, "II")) - numerical_cosine_kernel(xv, "II"))
        e3k = abs(float(K_realspace_rational(xv, 1.0, "III")) - numerical_cosine_kernel(xv, "III"))
        max_err_k = max(max_err_k, e2k, e3k)

    print(f"  max |M_exact(q) - M_Bessel_quad(q)| = {max_err_m:.3e}  (target < 1e-13)")
    print(f"  max |K_rational(x) - K_Fourier_quad(x)| = {max_err_k:.3e}  (target < 1e-11)")
    assert max_err_m < 1e-13 and max_err_k < 1e-11
    print("  --> PASS")


def check_2_cusp_catastrophe():
    print("\n[Check 2] Mode II Golden-Ratio Cusp & Mode III Cubic Cusp Identities")
    qc2, chi2, Pi2 = cusp_constants("II")
    s2_p = (1.0 - qc2) * math.exp(-qc2) + 2.0 * chi2 * qc2
    s2_pp = (qc2 - 2.0) * math.exp(-qc2) + 2.0 * chi2

    qc3, chi3, Pi3 = cusp_constants("III")
    s3_p = (1.0 - 0.5 * (qc3**2)) * math.exp(-qc3) + 2.0 * chi3 * qc3
    s3_pp = (0.5 * (qc3**2) - qc3 - 1.0) * math.exp(-qc3) + 2.0 * chi3

    print(f"  Mode II : q_c = {qc2:.10f} (phi), chi_* = {chi2:.8f}, Pi_* = {Pi2:.8f}, |S'|+|S''| = {abs(s2_p)+abs(s2_pp):.2e}")
    print(f"  Mode III: q_c = {qc3:.10f},       chi_* = {chi3:.8f}, Pi_* = {Pi3:.8f}, |S'|+|S''| = {abs(s3_p)+abs(s3_pp):.2e}")
    assert abs(qc2 - 0.5 * (1.0 + math.sqrt(5.0))) < 1e-15
    assert abs(s2_p) + abs(s2_pp) < 1e-15 and abs(s3_p) + abs(s3_pp) < 1e-14
    print("  --> PASS")


def check_3_stuart_landau_rational_and_duality():
    print("\n[Check 3] Closed-Form Stuart-Landau Rational Formulas & Cross-Wave Duality Re(c_2) = 2 Re(c_1(D_0))")
    max_diff = 0.0
    a = 0.010
    for b in [0.012, 0.015, 0.022]:
        w0sq = (b - a) / a
        kc = b - a
        for D0 in [0.4, 1.5, 3.0]:
            for D2 in [0.3, 1.0, 4.0 / 3.0, 2.5]:
                for law in ["aging", "slip"]:
                    _, c1, c2 = stuart_landau_c1_c2(a, b, 0.0, D0 * kc, D2 * kc, law=law)
                    c1_f = float(re_c1_rational(w0sq, D2, law=law))
                    c2_f = float(re_c2_rational(w0sq, D0, law=law))
                    max_diff = max(max_diff, abs(c1.real - c1_f), abs(c2.real - c2_f))
    print(f"  max |center-manifold - closed-form rational (c_1, c_2)| = {max_diff:.3e}  (target < 1e-14)")
    assert max_diff < 1e-14
    print("  --> PASS")


def check_4_pde_limit_cycle_amplitude():
    print("\n[Check 4] 1D Nonlinear Spectral Rate-and-State PDE vs. Analytical Stuart-Landau Limit Cycle")
    a_v, b_v, eta_v = 0.010, 0.014, 5e-4
    kc_v = b_v - a_v - eta_v
    dk = 0.004
    sig = kc_v * dk / (2.0 * (a_v + eta_v))
    N = 16
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    for law in ["aging", "slip"]:
        w0, c1, _ = stuart_landau_c1_c2(a_v, b_v, eta_v, 2.6 * kc_v, 3.0 * kc_v, law=law)
        A_exact = math.sqrt(sig / c1.real)
        K_m = build_dispersion_modes(N, kc_v, dk, 2.6, 3.0)
        q2 = -1.0 / (1.0 + 1j * w0)
        v_init = np.real(2.0 * (0.85 * A_exact) * np.exp(1j * x))
        w_init = np.real(2.0 * (0.85 * A_exact) * q2 * np.exp(1j * x))
        _, vh, status = run_1d_rate_state_pde(
            K_m, a=a_v, b=b_v, eta=eta_v, law=law, v0=v_init, w0_field=w_init,
            tmax=3200.0, dt=0.025, save_stride=400,
        )
        A_pde = float(np.abs(np.fft.fft(vh[-1])[1]) / N)
        rel_err = abs(A_pde - A_exact) / A_exact
        print(f"  {law:5s} (dk=0.4%): 2|A|_PDE = {2*A_pde:.5f}, 2|A|_SL = {2*A_exact:.5f}, rel_err = {rel_err:.3%}")
        assert status == "BOUNDED" and rel_err < 0.015
    print("  --> PASS")


def check_5_medt_detached_band_selection():
    print("\n[Check 5] Full Mode II MEDT Detached-Band Selection (Standing vs. Migrating Slow Slip)")
    N = 64
    L_eps, chi_v, Pi_v = 4.65, 0.018, 0.319
    a_v, b_v, eta_v = 0.010, 0.014, 4e-4
    kc_v = b_v - a_v - eta_v
    w0 = math.sqrt(kc_v / (a_v + eta_v))
    x_eps = np.linspace(-0.5 * L_eps, 0.5 * L_eps, N, endpoint=False)
    kx2 = 2.0 * (2.0 * np.pi / L_eps) * x_eps
    q_s = -1.0 / (1.0 + 1j * w0)

    K_trav = build_true_medt_modes(N, L_eps, chi_v, Pi_v, kc_v, D0=2.80)
    v0 = 0.04 * np.sin(0.5 * kx2) + np.real(0.052 * np.exp(1j * kx2) + 0.036 * np.exp(-1j * kx2))
    w0_f = -0.02 * np.sin(0.5 * kx2) + np.real(q_s * (0.052 * np.exp(1j * kx2) + 0.036 * np.exp(-1j * kx2)))
    _, vh, status = run_1d_rate_state_pde(
        K_trav, a=a_v, b=b_v, eta=eta_v, law="aging", v0=v0, w0_field=w0_f,
        tmax=2200.0, dt=0.02, save_stride=200,
    )
    spec_end = np.abs(np.fft.fft(vh[-1])) / N
    m1_amp, m2_amp = float(spec_end[1]), float(spec_end[2])
    print(f"  Final MEDT harmonic amplitudes: |v_hat(m=1, long)| = {m1_amp:.2e}, |v_hat(m=2, valley)| = {m2_amp:.4f}")
    assert status == "BOUNDED" and m1_amp < 1e-4 and m2_amp > 0.05
    print("  --> PASS")


if __name__ == "__main__":
    build_figs = "--figures" in sys.argv
    check_1_medt_multipliers_and_kernels()
    check_2_cusp_catastrophe()
    check_3_stuart_landau_rational_and_duality()
    check_4_pde_limit_cycle_amplitude()
    check_5_medt_detached_band_selection()
    if build_figs:
        print("\n[Figures] Generating vector PDFs and PNGs in paper/figures/...")
        generate_figure1()
        generate_figure2()
        generate_figure3()
    print("\nALL VERIFICATION CHECKS PASSED.")
