r"""
Core Analytical & Spectral PDE Module for Finite-Width Mollified Faults:
  1. Exact 3D Cortez MEDT spectral stiffness multipliers M_II(q) = e^{-q} and
     M_III(q) = (1 + q/2) e^{-q}, plus smooth rational real-space kernels.
  2. Exact dimensionless fault-zone stiffness S(q; \chi) = q M(q) + \chi q^2,
     Mode II Golden-Ratio cusp (q_c = \varphi) and Mode III cubic cusp.
  3. Exact O(2) center-manifold Stuart-Landau coefficients (c_1, c_2) for
     Dieterich Aging and Ruina Slip laws, including closed-form rational
     expressions in the quasistatic limit (\tilde{\eta} -> 0).
  4. Nonlinear 1D spectral rate-and-state PDE integrator for MEDT fault zones.
"""

import math
import numpy as np

gl140_n, gl140_w = np.polynomial.legendre.leggauss(140)


def M_II_exact(q):
    q_arr = np.asarray(q, dtype=float)
    return np.exp(-np.abs(q_arr))


def M_III_exact(q):
    q_arr = np.abs(np.asarray(q, dtype=float))
    return (1.0 + 0.5 * q_arr) * np.exp(-q_arr)


def _hat_phi_cortez(R: float) -> float:
    """Evaluates (1/2) R^2 K_2(R) via exact Schwinger integral int_0^inf t exp(-t - R^2/(4t)) dt."""
    u = 8.5 * gl140_n
    wu = 8.5 * gl140_w
    t = 0.5 * R * np.exp(u)
    dt = 0.5 * R * np.exp(u)
    return float(np.sum(wu * dt * t * np.exp(-t - (R**2) / (4.0 * t))))


def M_quadrature(q: float, mode: str = "II") -> float:
    """Direct numerical Fourier-Bessel projection of 3D Cortez MEDT traction onto y = 0."""
    if q == 0.0:
        return 1.0
    th = 0.25 * np.pi * (1.0 + gl140_n)
    wth = 0.25 * np.pi * gl140_w
    u = q * np.tan(th)
    du = q / (np.cos(th) ** 2)
    R = np.hypot(q, u)
    hp = np.array([_hat_phi_cortez(float(rv)) for rv in R])
    if mode == "III":
        return float((2.0 * q / np.pi) * np.sum(wth * du * hp / (R**2)))
    if mode == "II":
        return float((4.0 * q / np.pi) * np.sum(wth * du * (u**2) * hp / (R**4)))
    raise ValueError(f"Unknown mode: {mode}")


def K_realspace_rational(x, eps: float = 1.0, mode: str = "II"):
    """Exact non-singular 1D real-space MEDT traction kernels (normalized by mu')."""
    x_arr = np.asarray(x, dtype=float)
    r2 = x_arr**2 + eps**2
    if mode == "II":
        return (eps**2 - x_arr**2) / (2.0 * np.pi * (r2**2))
    if mode == "III":
        return (2.0 * (eps**4) - 3.0 * (eps**2) * (x_arr**2) - (x_arr**4)) / (2.0 * np.pi * (r2**3))
    raise ValueError(f"Unknown mode: {mode}")


def S_stiffness(q, chi: float, mode: str = "II"):
    q_arr = np.abs(np.asarray(q, dtype=float))
    if mode == "II":
        return q_arr * np.exp(-q_arr) + chi * (q_arr**2)
    if mode == "III":
        return (q_arr + 0.5 * (q_arr**2)) * np.exp(-q_arr) + chi * (q_arr**2)
    raise ValueError(f"Unknown mode: {mode}")


def cusp_constants(mode: str = "II") -> tuple[float, float, float]:
    """Returns exact (q_c, chi_*, Pi_*) at the inflection cusp S'(q_c) = S''(q_c) = 0."""
    if mode == "II":
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        chi_s = 0.25 * (3.0 - math.sqrt(5.0)) * math.exp(-phi)
        Pi_s = 0.5 * (2.0 + math.sqrt(5.0)) * math.exp(-phi)
        return phi, chi_s, Pi_s
    if mode == "III":
        roots = np.roots([1.0, -1.0, -2.0, -2.0])
        qc = float(np.real(roots[np.isreal(roots)][0]))
        chi_s = 0.5 * (1.0 + qc - 0.5 * (qc**2)) * math.exp(-qc)
        Pi_s = (qc + 0.5 * (qc**2)) * math.exp(-qc) + chi_s * (qc**2)
        return qc, chi_s, Pi_s
    raise ValueError(f"Unknown mode: {mode}")


def fold_curve_parametric(mode: str = "II", n_pts: int = 400):
    """Returns exact parametric fold curve (Pi_fold, chi_fold, q_fold) where S'(q; chi) = 0."""
    qc, _, _ = cusp_constants(mode)
    if mode == "II":
        # S_II'(q) = (1 - q) e^{-q} + 2 chi q = 0 => chi(q) = (q - 1) e^{-q} / (2q) for q >= 1
        q_up = np.linspace(1.0, qc, n_pts)
        q_lo = np.linspace(qc, 9.5, n_pts)
        chi_up = (q_up - 1.0) * np.exp(-q_up) / (2.0 * q_up)
        chi_lo = (q_lo - 1.0) * np.exp(-q_lo) / (2.0 * q_lo)
        Pi_up = S_stiffness(q_up, chi_up, mode="II")
        Pi_lo = S_stiffness(q_lo, chi_lo, mode="II")
        return (Pi_up, chi_up), (Pi_lo, chi_lo)
    if mode == "III":
        # S_III'(q) = (1 - 0.5 q^2) e^{-q} + 2 chi q = 0 => chi(q) = (0.5 q^2 - 1) e^{-q} / (2q) for q >= sqrt(2)
        q0 = math.sqrt(2.0)
        q_up = np.linspace(q0, qc, n_pts)
        q_lo = np.linspace(qc, 11.0, n_pts)
        chi_up = (0.5 * (q_up**2) - 1.0) * np.exp(-q_up) / (2.0 * q_up)
        chi_lo = (0.5 * (q_lo**2) - 1.0) * np.exp(-q_lo) / (2.0 * q_lo)
        Pi_up = S_stiffness(q_up, chi_up, mode="III")
        Pi_lo = S_stiffness(q_lo, chi_lo, mode="III")
        return (Pi_up, chi_up), (Pi_lo, chi_lo)
    raise ValueError(f"Unknown mode: {mode}")


def re_c1_rational(w0sq: float, D2, law: str = "aging"):
    """Exact closed-form Stuart-Landau self-saturation Re(c_1) in the quasistatic limit (eta -> 0)."""
    D = np.asarray(D2, dtype=float)
    den = (D - 4.0) ** 2 + 4.0 * w0sq * ((D - 1.0) ** 2)
    if law == "aging":
        return 2.0 * w0sq * D * (D - 1.0) / den
    if law == "slip":
        return w0sq * (1.0 + w0sq) * (D - 1.0) * (3.0 * D - 4.0) / den
    raise ValueError(f"Unknown law: {law}")


def re_c2_rational(w0sq: float, D0, law: str = "aging"):
    """Exact closed-form cross-wave coupling Re(c_2) = 2 Re(c_1(w0, D_0)) in the quasistatic limit."""
    return 2.0 * re_c1_rational(w0sq, D0, law=law)


def stuart_landau_c1_c2(a: float, b: float, eta: float, kappa0: float, kappa2: float, law: str = "aging"):
    """
    Exact center-manifold projection for arbitrary radiation damping eta >= 0:
      dA_+/dt = sigma A_+ - (c_1 |A_+|^2 + c_2 |A_-|^2) A_+
    """
    ap = a + eta
    kc = b - ap
    if kc <= 0.0:
        raise ValueError("Velocity-weakening instability requires b > a + eta.")
    w0 = math.sqrt(kc / ap)
    r = eta / ap

    def g2(u1, u2):
        v1, w1 = u1
        v2, w2 = u2
        if law == "aging":
            return 0.5 * (-v1 * v2 + w1 * w2)
        if law == "slip":
            return -0.5 * (v1 * (v2 + w2) + v2 * (v1 + w1))
        raise ValueError(f"Unknown law: {law}")

    def g3(u1, u2, u3):
        v1, w1 = u1
        v2, w2 = u2
        v3, w3 = u3
        if law == "aging":
            return -(1.0 / 6.0) * (v1 * v2 * v3 + w1 * w2 * w3)
        return -(1.0 / 6.0) * (v1 * v2 * (v3 + w3) + v2 * v3 * (v1 + w1) + v3 * v1 * (v2 + w2))

    def L_mat(km):
        return np.array([[(b - km) / ap, b / ap], [-1.0, -1.0]], dtype=complex)

    def f1_val(u, km):
        return ((b - km) / ap) * u[0] + (b / ap) * u[1]

    def f2_val(u1, u2, km_prod):
        return -b * g2(u1, u2) - 0.5 * km_prod * u1[0] * u2[0]

    def B_vec(u1, km1, u2, km2, km_out):
        bv = (1.0 / ap) * f2_val(u1, u2, km_out) - 0.5 * r * (u1[0] * f1_val(u2, km2) + u2[0] * f1_val(u1, km1))
        return np.array([bv, g2(u1, u2)], dtype=complex)

    q = np.array([1.0, -1.0 / (1.0 + 1j * w0)], dtype=complex)
    qbar = np.conj(q)
    l_raw = np.array([1.0, b / (ap * (1.0 + 1j * w0))], dtype=complex)
    l_row = l_raw / (l_raw @ q)

    # Self-interaction c_1:
    h22 = np.linalg.solve(2j * w0 * np.eye(2) - L_mat(kappa2), B_vec(q, kc, q, kc, kappa2))
    h00 = np.linalg.solve(-L_mat(kappa0), 2.0 * B_vec(q, kc, qbar, kc, kappa0))

    g3_self = 3.0 * g3(q, q, qbar)
    N3_self = -b * g3_self - 0.5 * kc * (q[0] ** 2) * qbar[0]
    N2_2 = f2_val(q, q, kappa2)
    N2_0 = 2.0 * f2_val(q, qbar, kappa0)
    N1_p = ap * f1_val(q, kc)
    N1_m = np.conj(N1_p)
    t2_self = -(r / ap) * (qbar[0] * N2_2 + q[0] * N2_0)
    t3_self = ((r**2 - 0.5 * r) / ap) * ((q[0] ** 2) * N1_m + 2.0 * (abs(q[0]) ** 2) * N1_p)
    C_self = np.array([N3_self / ap + t2_self + t3_self, g3_self], dtype=complex)
    c1 = -(l_row @ (2.0 * B_vec(qbar, kc, h22, kappa2, kc) + 2.0 * B_vec(q, kc, h00, kappa0, kc) + C_self))

    # Cross-interaction c_2:
    h02 = np.linalg.solve(2j * w0 * np.eye(2) - L_mat(kappa0), 2.0 * B_vec(q, kc, q, kc, kappa0))
    h20 = np.linalg.solve(-L_mat(kappa2), 2.0 * B_vec(q, kc, qbar, kc, kappa2))

    g3_cr = 6.0 * g3(q, q, qbar)
    N3_cr = -b * g3_cr - 1.0 * kc * (q[0] ** 2) * qbar[0]
    N2_02 = 2.0 * f2_val(q, q, kappa0)
    N2_20 = 2.0 * f2_val(q, qbar, kappa2)
    t2_cr = -(r / ap) * (qbar[0] * N2_02 + q[0] * N2_20 + q[0] * N2_0)
    t3_cr = ((r**2 - 0.5 * r) / ap) * (2.0 * (q[0] ** 2) * N1_m + 4.0 * (abs(q[0]) ** 2) * N1_p)
    C_cr = np.array([N3_cr / ap + t2_cr + t3_cr, g3_cr], dtype=complex)
    c2 = -(
        l_row
        @ (
            2.0 * B_vec(qbar, kc, h02, kappa0, kc)
            + 2.0 * B_vec(q, kc, h20, kappa2, kc)
            + 2.0 * B_vec(q, kc, h00, kappa0, kc)
            + C_cr
        )
    )
    return w0, complex(c1), complex(c2)


def run_1d_rate_state_pde(
    K_modes: np.ndarray,
    a: float = 0.010,
    b: float = 0.014,
    eta: float = 5e-4,
    law: str = "aging",
    v0: np.ndarray = None,
    w0_field: np.ndarray = None,
    tmax: float = 2000.0,
    dt: float = 0.02,
    save_stride: int = 25,
    blowup_cap: float = 18.0,
):
    """
    Integrates the dimensionless 1D periodic rate-and-state PDE:
      (a + eta e^v) v_t + b w_t = -K[e^v - 1],   w_t = g(v, w)
    using 4th-order Runge-Kutta in Fourier space, with explicit Nyquist CFL verification.
    """
    N = len(K_modes)
    max_lin_rate = float(np.max(K_modes)) / (a + eta)
    if max_lin_rate * dt > 2.50:
        raise ValueError(
            f"Explicit RK4 linear CFL exceeded: max(K)*dt/(a+eta) = {max_lin_rate * dt:.3f} > 2.50. "
            f"Use dt <= {2.20 / max_lin_rate:.5f}."
        )
    v = v0.copy() if v0 is not None else np.zeros(N)
    w = w0_field.copy() if w0_field is not None else np.zeros(N)

    def rhs(vv, ww):
        ev = np.exp(np.clip(vv, -30.0, 30.0))
        wt = (np.exp(np.clip(-ww, -30.0, 30.0)) - ev) if law == "aging" else (-ev * (vv + ww))
        K_ev = np.real(np.fft.ifft(K_modes * np.fft.fft(ev - 1.0)))
        vt = (-b * wt - K_ev) / (a + eta * ev)
        return vt, wt

    nsteps = int(round(tmax / dt))
    ts_out = [0.0]
    v_out = [v.copy()]
    status = "BOUNDED"
    for step in range(1, nsteps + 1):
        k1v, k1w = rhs(v, w)
        k2v, k2w = rhs(v + 0.5 * dt * k1v, w + 0.5 * dt * k1w)
        k3v, k3w = rhs(v + 0.5 * dt * k2v, w + 0.5 * dt * k2w)
        k4v, k4w = rhs(v + dt * k3v, w + dt * k3w)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        w = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        if np.max(np.abs(v)) > blowup_cap:
            ts_out.append(step * dt)
            v_out.append(v.copy())
            status = "BLOWUP"
            break
        if step % save_stride == 0 or step == nsteps:
            ts_out.append(step * dt)
            v_out.append(v.copy())
    return np.array(ts_out), np.array(v_out), status
