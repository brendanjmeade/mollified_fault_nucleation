r"""
Master Verification & Figure Generation Suite for:
  Meade, B. (2026), "Rupture Nucleation and Slow-Slip Bifurcations on Finite-Width Mollified Faults"

Usage:
  python3 verify_all.py            # Runs all 5 analytical & PDE verification checks (~10s)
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
    S_stiffness,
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


def check_3_stuart_landau_rational_and_full_duality():
    print("\n[Check 3] Closed-Form Quasistatic Rational Formulas & Full-Complex Arbitrary-eta Duality")
    max_diff_qs = 0.0
    max_diff_dual = 0.0
    a = 0.010
    for b in [0.012, 0.015, 0.022]:
        w0sq = (b - a) / a
        kc0 = b - a
        for D0 in [1.2, 2.0, 3.2]:
            for D2 in [0.3, 1.0, 4.0 / 3.0, 2.5]:
                for law in ["aging", "slip"]:
                    _, c1, c2 = stuart_landau_c1_c2(a, b, 0.0, D0 * kc0, D2 * kc0, law=law)
                    c1_f = float(re_c1_rational(w0sq, D2, law=law))
                    c2_f = float(re_c2_rational(w0sq, D0, law=law))
                    max_diff_qs = max(max_diff_qs, abs(c1.real - c1_f), abs(c2.real - c2_f))

                    # Test full complex duality c_2(eta; D_0) == 2 * c_1(eta; D_2 <- D_0) for eta > 0:
                    for eta_v in [1e-4, 8e-4, 1.5e-3]:
                        kc_e = b - a - eta_v
                        _, c1_at_D0, _ = stuart_landau_c1_c2(a, b, eta_v, 1.5 * kc_e, D0 * kc_e, law=law)
                        _, _, c2_at_D0 = stuart_landau_c1_c2(a, b, eta_v, D0 * kc_e, D2 * kc_e, law=law)
                        max_diff_dual = max(max_diff_dual, abs(c2_at_D0 - 2.0 * c1_at_D0))

    print(f"  max |center-manifold - rational (c_1, c_2)| (eta=0) = {max_diff_qs:.3e}  (target < 1e-14)")
    print(f"  max |c_2(eta; D_0) - 2 c_1(eta; D_0)| (eta > 0, full complex) = {max_diff_dual:.3e}  (target < 1e-14)")
    assert max_diff_qs < 1e-14 and max_diff_dual < 1e-14
    print("  --> PASS")


def check_4_pde_limit_cycles_and_switch():
    print("\n[Check 4] 1D Nonlinear Spectral PDE vs. Stuart-Landau (Traveling, Standing, & Valley/Slope Switch)")
    a_v, b_v, eta_v = 0.010, 0.014, 5e-4
    kc_v = b_v - a_v - eta_v
    dk = 0.004
    sig = kc_v * dk / (2.0 * (a_v + eta_v))
    N = 16
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)

    # 4a. Traveling-wave amplitude (D_0 = 2.6, D_2 = 3.0)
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
        print(f"  Traveling [{law:5s}] (D0=2.6, D2=3.0): 2|A|_PDE={2*A_pde:.5f}, 2|A|_SL={2*A_exact:.5f}, err={rel_err:.3%}")
        assert status == "BOUNDED" and rel_err < 0.015

    # 4b. Standing-wave amplitude (D_0 = 1.25, D_2 = 3.0 => Re(c_2) < Re(c_1))
    w0_s, c1_s, c2_s = stuart_landau_c1_c2(a_v, b_v, eta_v, 1.25 * kc_v, 3.0 * kc_v, law="aging")
    A_st_exact = math.sqrt(sig / (c1_s.real + c2_s.real))
    K_st = build_dispersion_modes(N, kc_v, dk, 1.25, 3.0)
    q2_s = -1.0 / (1.0 + 1j * w0_s)
    v_st0 = np.real(2.0 * (0.9 * A_st_exact) * (np.exp(1j * x) + np.exp(-1j * x)))
    w_st0 = np.real(2.0 * (0.9 * A_st_exact) * q2_s * (np.exp(1j * x) + np.exp(-1j * x)))
    _, vh_st, status_st = run_1d_rate_state_pde(
        K_st, a=a_v, b=b_v, eta=eta_v, law="aging", v0=v_st0, w0_field=w_st0,
        tmax=3200.0, dt=0.025, save_stride=2,
    )
    # Peak real-space standing amplitude over the final oscillation cycle is 4 |A_stand|:
    pk_st_pde = float(np.max(vh_st[-400:]))
    pk_st_sl = 4.0 * A_st_exact
    err_st = abs(pk_st_pde - pk_st_sl) / pk_st_sl
    print(f"  Standing  [aging] (D0=1.25, D2=3.0): max(v)_PDE={pk_st_pde:.5f}, 4|A|_SL={pk_st_sl:.5f}, err={err_st:.3%}")
    assert status_st == "BOUNDED" and err_st < 0.03

    # 4c. True Mode II MEDT stiffness-valley saturation vs. softening-slope physical blowup (CFL-resolved!)
    N_d = 64
    m_d = np.abs(np.round(np.fft.fftfreq(N_d, d=1.0 / N_d))).astype(int)
    x_d = np.linspace(0.0, 2.0 * np.pi, N_d, endpoint=False)
    eta_d = 1e-5
    kc_d = b_v - a_v - eta_d
    w0_d = math.sqrt(kc_d / (a_v + eta_d))
    q2_d = -1.0 / (1.0 + 1j * w0_d)
    v_seed = np.real(2.0 * 0.035 * np.exp(1j * x_d))
    w_seed = np.real(2.0 * 0.035 * q2_d * np.exp(1j * x_d))

    Pi_val = float(S_stiffness(2.70, 0.018, "II")) / (1.0 - 0.018)
    K_val = np.where(m_d == 0, 2.8 * kc_d, (kc_d / Pi_val) * S_stiffness(m_d * 2.70, 0.018, "II"))
    _, vh_val, st_val = run_1d_rate_state_pde(
        K_val, a=a_v, b=b_v, eta=eta_d, law="aging", v0=v_seed, w0_field=w_seed,
        tmax=900.0, dt=0.004, save_stride=50,
    )

    Pi_sub = float(S_stiffness(1.25, 0.002, "II")) / (1.0 - 0.018)
    K_sub = np.where(m_d == 0, 2.8 * kc_d, (kc_d / Pi_sub) * S_stiffness(m_d * 1.25, 0.002, "II"))
    _, _, st_sub = run_1d_rate_state_pde(
        K_sub, a=a_v, b=b_v, eta=eta_d, law="aging", v0=v_seed, w0_field=w_seed,
        tmax=900.0, dt=0.004, save_stride=20, blowup_cap=6.0,
    )
    print(f"  MEDT switch check: valley (D2=1.76) -> {st_val} (max v={np.max(vh_val[-1]):.3f}); slope (D2=0.62) -> {st_sub}")
    assert st_val == "BOUNDED" and st_sub == "BLOWUP"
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
        tmax=2200.0, dt=0.008, save_stride=200,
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
    check_3_stuart_landau_rational_and_full_duality()
    check_4_pde_limit_cycles_and_switch()
    check_5_medt_detached_band_selection()
    if build_figs:
        print("\n[Figures] Generating vector PDFs and PNGs in paper/figures/...")
        generate_figure1()
        generate_figure2()
        generate_figure3()
    print("\nALL VERIFICATION CHECKS PASSED.")
