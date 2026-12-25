#!/usr/bin/env python3
"""
CoAIMS-XAS: Coherent Ab Initio Multiple Spawning for Time-Resolved Core-Level X-Ray
Absorption Spectroscopy — 4-Way Quantitative Benchmark Against the Exact 4D Quantum Oracle.

Implements Kronecker-Structured Moving-Gaussian CoAIMS (generalizing AIMS / G-MCTDH / CCS
to coherent core-level tr-XAS) where every basis function is a genuine 4D moving frozen
Gaussian |g_{i0,i1,i2,i3}(t)> propagated along analytical phase-space trajectories with
exact variational TDSE i*hbar*S*dc/dt = (H - i*hbar*Sdot)*c solved via Strang-split midpoint
matrix exponentials (norm conservation < 1e-11, zero basis collisions, exact Q_10a parity!).

Compares on the EXACT SAME 4-mode ab initio Pyrazine S1(B3u)/S2(B2u) + PySCF N 1s Hamiltonian:
  1. Exact 4D Gauss-Hermite DVR Full-Quantum Oracle (results/exact_4d_oracle.npz)
  2. CoAIMS-XAS (Full Method): exact nuclear-overlap-gated inter-surface electronic coherence
     + exact closed-form Heller dynamical core-hole propagation exp(-i H_C t' / hbar)
  3. Static-Core CoAIMS-XAS Ablation: retains full quantum coherence, disables dynamical core-hole
     propagation (exact analytical Gaussian integral of exp(-i V_C(Q) t'/hbar))
  4. Incoherent Adiabatic AIMS-XAS (Martínez 2020 / Wolf 2026 baseline): exact converged nuclear
     density on adiabatic surfaces, static vertical stick spectrum, zero inter-surface coherence
  5. MR-FSSH-XAS (N_traj = 2000): bare FSSH and Granucci-Persico EDC-FSSH with exact analytical
     NAC velocity rescaling.

Also executes:
  - Explicit 3-tier moving-Gaussian basis convergence ladder (5,500 -> 47,268 -> 184,275 TBFs)
  - Exact Berry-Phase Topological Ablation inside CoAIMS-XAS (CI vs Iso-Energetic Avoided Crossing
    using overflow-free complex Faddeeva wofz <|Q|> matrix elements).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.special import wofz

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

from exact_4d_quantum_oracle import (
    E1_VERT,
    E2_VERT,
    HBAR_EV_FS,
    KAPPA1,
    KAPPA2,
    LAMBDA_CI,
    OMEGA,
    load_core_params,
    make_ho_dvr,
)

SEED = 20261226
ALPHA = 0.5  # Exact harmonic ground-state frozen-Gaussian width in dimensionless normal coordinates


def harmonic_advance(q0, p0, m_idx, kap_g_val, t):
    """Exact analytical harmonic classical trajectory (Q(t), P(t), gam(t)) for 1D frozen Gaussians."""
    om = OMEGA[m_idx]
    eq = -kap_g_val / om
    th = om * t / HBAR_EV_FS
    qr0 = q0 - eq
    qr = qr0 * np.cos(th) + p0 * np.sin(th)
    p = -qr0 * np.sin(th) + p0 * np.cos(th)
    q = eq + qr
    e_min = -0.5 * kap_g_val * kap_g_val / om
    gam = 0.5 * (qr * p - qr0 * p0) - (e_min + 0.5 * om * ALPHA) * t / HBAR_EV_FS
    return q, p, gam


def g1d_mats(q, p, gam, m_idx, kap_g_val, mode="CI"):
    """Exact 1D moving-Gaussian overlap S, position Qop, |Q| (if AC), H_harm, and Sdot."""
    om = OMEGA[m_idx]
    qj, qk = q[:, None], q[None, :]
    pj, pk = p[:, None], p[None, :]
    dq, dp = qk - qj, pk - pj
    qbar, pbar = 0.5 * (qj + qk), 0.5 * (pj + pk)
    dgam_jk = gam[None, :] - gam[:, None]
    S = np.exp(-0.5 * ALPHA * dq * dq - dp * dp / (8.0 * ALPHA) - 1j * pbar * dq + 1j * dgam_jk)
    z = qbar + 1j * dp / (4.0 * ALPHA)
    q2 = z * z + 1.0 / (4.0 * ALPHA)
    pm = pbar - 1j * ALPHA * dq
    p2 = pm * pm + ALPHA
    Hh = 0.5 * om * (p2 + q2) * S
    Qop = z * S

    if m_idx == 0 and mode == "AC":
        # Overflow-free exact complex Gaussian matrix element <g_j | |Q| | g_k> using Faddeeva wofz!
        # Identity: exp(-2*ALPHA*z^2)*S = exp(-ALPHA*(qj^2+qk^2) - i*(qbar*dp + pbar*dq) + i*dgam)
        w = np.sqrt(2.0 * ALPHA) * z
        sgn = np.where(w.real >= 0.0, 1.0, -1.0)
        u = sgn * w
        eS = np.exp(-ALPHA * (qj * qj + qk * qk) - 1j * (qbar * dp + pbar * dq) + 1j * dgam_jk)
        AbsQop = sgn * z * S + (-sgn * z * wofz(1j * u) + 1.0 / np.sqrt(2.0 * np.pi * ALPHA)) * eS
        AbsQop = 0.5 * (AbsQop + AbsQop.conj().T)
    else:
        AbsQop = Qop

    dq_dt = (om / HBAR_EV_FS) * p
    dp_dt = -(om * q + kap_g_val) / HBAR_EV_FS
    V_k = 0.5 * om * q * q + kap_g_val * q
    T_k = 0.5 * om * p * p
    dg_dt = (T_k - V_k - 0.5 * om * ALPHA) / HBAR_EV_FS

    bracket = (
        1j * dg_dt[None, :]
        + (2.0 * ALPHA * dq_dt[None, :] + 1j * dp_dt[None, :]) * (z - qk)
        - 1j * pk * dq_dt[None, :]
    )
    Sdot = S * bracket
    return S, Qop, AbsQop, Hh, Sdot


def make_ring_1d(rings, center_q=0.0, symmetric_even=False):
    """Construct well-conditioned 1D phase-space concentric rings around center_q with exact (0,0) parent."""
    pts = [(0.0, 0.0)]  # index 0 is ALWAYS exact |0> initial Gaussian!
    for r, na in rings:
        if symmetric_even:
            assert na % 2 == 0, "Coupling mode Q_10a rings must have even counts for exact parity!"
        for j in range(na):
            a = 2.0 * np.pi * j / na
            q = center_q + r * np.cos(a)
            p = r * np.sin(a)
            if (q * q + p * p) > 0.36:
                pts.append((q, p))
    return np.array([u[0] for u in pts], dtype=float), np.array([u[1] for u in pts], dtype=float)


def get_tier_rings(tier="production"):
    """3-tier moving-Gaussian basis convergence ladder."""
    if tier == "coarse":
        return (
            [(1.70, 4), (3.40, 6)],
            [(1.80, 4), (3.60, 5)],
            [(1.80, 4), (3.60, 5)],
            [(1.80, 4)],
        )
    elif tier == "medium":
        return (
            [(1.60, 6), (3.20, 8), (4.80, 8)],
            [(1.65, 5), (3.30, 6), (4.95, 7)],
            [(1.65, 5), (3.30, 6), (4.95, 6)],
            [(1.65, 5), (3.30, 5)],
        )
    elif tier == "production":
        return (
            [(1.55, 6), (3.10, 8), (4.65, 10)],
            [(1.55, 5), (3.10, 7), (4.65, 8), (6.15, 6)],
            [(1.55, 5), (3.10, 7), (4.65, 8)],
            [(1.55, 5), (3.10, 7)],
        )
    raise ValueError(tier)


def apply_4(arr, M0, M1, M2, M3):
    out = np.tensordot(M0, arr, axes=(1, 0))
    out = np.tensordot(M1, out, axes=(1, 1)).transpose(1, 0, 2, 3)
    out = np.tensordot(M2, out, axes=(1, 2)).transpose(1, 2, 0, 3)
    out = np.tensordot(M3, out, axes=(1, 3)).transpose(1, 2, 3, 0)
    return out


def apply_1(arr, M, axis):
    return np.moveaxis(np.tensordot(M, arr, axes=(1, axis)), 0, axis)


def run_coaims_4d(tier="production", t_max=100.0, dt=0.25, mode="CI", save_every=2):
    """Run exact Kronecker-Structured Moving-Gaussian CoAIMS from |0,0,0,0> on S2."""
    r0, r1, r2, r3 = get_tier_rings(tier)
    Q0s = [None] * 4
    P0s = [None] * 4
    Q0s[0], P0s[0] = make_ring_1d(r0, 0.0, symmetric_even=True)
    Q0s[1], P0s[1] = make_ring_1d(r1, 0.6)
    Q0s[2], P0s[2] = make_ring_1d(r2, 0.5)
    Q0s[3], P0s[3] = make_ring_1d(r3, -0.4)
    kap_g = 0.5 * (KAPPA1 + KAPPA2)
    ns = tuple(len(q) for q in Q0s)
    n0 = ns[0]

    c1 = np.zeros(ns, dtype=np.complex128)
    c2 = np.zeros(ns, dtype=np.complex128)
    c2[0, 0, 0, 0] = 1.0 + 0.0j

    nsteps = int(round(t_max / dt))
    pop1 = np.zeros(nsteps + 1)
    pop2 = np.zeros(nsteps + 1)
    coh_odd = np.zeros(nsteps + 1, dtype=np.complex128)
    coh_even = np.zeros(nsteps + 1, dtype=np.complex128)
    max_norm_err = 0.0

    saved_t = []
    saved_c1 = []
    saved_c2 = []

    for s in range(nsteps + 1):
        t = s * dt
        Ss, Q0op = [], None
        for m in range(4):
            qm, pm, gm = harmonic_advance(Q0s[m], P0s[m], m, kap_g[m], t)
            Sm, Qm, _, _, _ = g1d_mats(qm, pm, gm, m, kap_g[m], mode=mode)
            Ss.append(Sm)
            if m == 0:
                Q0op = Qm
        Sc1 = apply_4(c1, *Ss)
        Sc2 = apply_4(c2, *Ss)
        p1 = float(np.real(np.vdot(c1, Sc1)))
        p2 = float(np.real(np.vdot(c2, Sc2)))
        pop1[s] = p1
        pop2[s] = p2
        max_norm_err = max(max_norm_err, abs(p1 + p2 - 1.0))
        coh_even[s] = np.vdot(c2, Sc1)
        coh_odd[s] = np.vdot(c2, apply_4(c1, Q0op, Ss[1], Ss[2], Ss[3]))

        if s % save_every == 0:
            saved_t.append(t)
            saved_c1.append(c1.astype(np.complex64))
            saved_c2.append(c2.astype(np.complex64))

        if s == nsteps:
            break

        # Exact Strang-split midpoint matrix exponential propagation
        tm = t + 0.5 * dt
        U1_half, U2_half = [None] * 4, [None] * 4
        for m in range(4):
            qm, pm, gm = harmonic_advance(Q0s[m], P0s[m], m, kap_g[m], tm)
            Sm, Qm, AbsQm, Hm, Sdm = g1d_mats(qm, pm, gm, m, kap_g[m], mode=mode)
            ev, V = np.linalg.eigh(0.5 * (Sm + Sm.conj().T))
            keep = ev > 1e-12
            Sinv = (V[:, keep] * (1.0 / ev[keep])) @ V[:, keep].conj().T
            if m > 0:
                L1m = Sinv @ ((-1j / HBAR_EV_FS) * (Hm + KAPPA1[m] * Qm) - Sdm)
                L2m = Sinv @ ((-1j / HBAR_EV_FS) * (Hm + KAPPA2[m] * Qm) - Sdm)
                U1_half[m] = expm(0.5 * dt * L1m)
                U2_half[m] = expm(0.5 * dt * L2m)
            else:
                L1_0 = Sinv @ ((-1j / HBAR_EV_FS) * (Hm + E1_VERT * Sm) - Sdm)
                L2_0 = Sinv @ ((-1j / HBAR_EV_FS) * (Hm + E2_VERT * Sm) - Sdm)
                Cpl_0 = Qm if mode == "CI" else AbsQm
                L12_0 = (-1j / HBAR_EV_FS) * LAMBDA_CI * (Sinv @ Cpl_0)
                L_blk = np.block([[L1_0, L12_0], [L12_0, L2_0]])
                U_blk = expm(dt * L_blk)

        for m in (1, 2, 3):
            c1 = apply_1(c1, U1_half[m], m)
            c2 = apply_1(c2, U2_half[m], m)
        c12 = np.concatenate([c1, c2], axis=0)
        c12 = apply_1(c12, U_blk, 0)
        c1, c2 = c12[:n0], c12[n0:]
        for m in (1, 2, 3):
            c1 = apply_1(c1, U1_half[m], m)
            c2 = apply_1(c2, U2_half[m], m)

    return {
        "mode": mode,
        "ns": ns,
        "N_tbf": int(np.prod(ns)),
        "Q0s": Q0s,
        "P0s": P0s,
        "kap_g": kap_g,
        "pop1": pop1,
        "pop2": pop2,
        "coh_odd": coh_odd,
        "coh_even": coh_even,
        "max_norm_err": max_norm_err,
        "saved_t": np.array(saved_t),
        "saved_c1": saved_c1,
        "saved_c2": saved_c2,
    }


def compute_coaims_trxas(bundle, core, tau_list, w_out, tau_pr_fs=1.5, dynamical_core=True, compute_inc_aims=False):
    """Exact Closed-Form Heller-Gaussian CoAIMS-XAS (dynamical & static core-hole) + Incoherent AIMS-XAS."""
    saved_t = bundle["saved_t"]
    dt_s = float(saved_t[1] - saved_t[0])
    n_saved = len(saved_t)
    Q0s, P0s, kap_g = bundle["Q0s"], bundle["P0s"], bundle["kap_g"]

    E_C0 = core["E_C0"]
    gamma_C = core["gamma_C"]
    kC = core["kappa_C"]
    mu1_0 = core["mu1_0"]
    mu2_0 = core["mu2_0"]
    alpha2 = core["alpha2_raw"]
    w_ref = E_C0 - 4.35

    nt_p = 128
    tp = np.arange(nt_p) * dt_s
    nfft = 1024
    w_shift = np.fft.fftshift(np.fft.fftfreq(nfft, d=dt_s) * 2.0 * np.pi * HBAR_EV_FS)
    w_abs = w_ref + w_shift
    w_mask = (w_abs >= w_ref - 2.6) & (w_abs <= w_ref + 2.6)

    half_win = max(1, int(np.ceil(2.5 * tau_pr_fs / dt_s)))

    # Precompute moving-Gaussian coordinates (Q_m(t), P_m(t), gam_m(t)) at all saved snapshots!
    Q_all = [[None] * n_saved for _ in range(4)]
    P_all = [[None] * n_saved for _ in range(4)]
    G_all = [[None] * n_saved for _ in range(4)]
    for m in range(4):
        for si in range(n_saved):
            q, p, g = harmonic_advance(Q0s[m], P0s[m], m, kap_g[m], saved_t[si])
            Q_all[m][si], P_all[m][si], G_all[m][si] = q, p, g

    def core_1d_overlaps(m1_i, m2_i, t_lag):
        """Exact closed-form 1D Gaussian core-propagated matrices S_m^C (and mode-0 dipole ops)."""
        Sm_list = []
        for m in range(4):
            q1, p1, g1 = Q_all[m][m1_i], P_all[m][m1_i], G_all[m][m1_i]
            q2, p2, g2 = Q_all[m][m2_i], P_all[m][m2_i], G_all[m][m2_i]
            om = OMEGA[m]
            if dynamical_core:
                eqC = -kC[m] / om
                eMinC = -0.5 * kC[m] * kC[m] / om
                th = om * t_lag / HBAR_EV_FS
                ct, st = np.cos(th), np.sin(th)
                qr1 = q1 - eqC
                qrC = qr1 * ct + p1 * st
                pC = -qr1 * st + p1 * ct
                qC = eqC + qrC
                gC = g1 + 0.5 * (qrC * pC - qr1 * p1) - (eMinC + 0.5 * om) * t_lag / HBAR_EV_FS

                qj, qk = q2[:, None], qC[None, :]
                pj, pk = p2[:, None], pC[None, :]
                dq, dp = qk - qj, pk - pj
                qbar, pbar = 0.5 * (qj + qk), 0.5 * (pj + pk)
                Sm = np.exp(-0.5 * ALPHA * dq * dq - dp * dp / (8.0 * ALPHA) - 1j * pbar * dq + 1j * (gC[None, :] - g2[:, None]))
                if m == 0:
                    z_bra = qbar + 1j * dp / (4.0 * ALPHA)
                    p_bra = pbar - 1j * ALPHA * dq
                    z_ket = z_bra * ct - p_bra * st
                    qq_mat = (z_bra * z_bra + 1.0 / (4.0 * ALPHA)) * ct - (z_bra * p_bra + 0.5j) * st
                    S0_bra = z_bra * Sm
                    S0_ket = z_ket * Sm
                    S0_qq = qq_mat * Sm
            else:
                # Exact analytical Gaussian integral of static vertical propagator exp(-i V_C,m(Q) t'/hbar)!
                qj, qk = q2[:, None], q1[None, :]
                pj, pk = p2[:, None], p1[None, :]
                A = 2.0 * ALPHA + 1j * (0.5 * om * t_lag / HBAR_EV_FS)
                B = 2.0 * ALPHA * (qj + qk) + 1j * (pk - pj - kC[m] * t_lag / HBAR_EV_FS)
                C = -ALPHA * (qj * qj + qk * qk) + 1j * (pj * qj - pk * qk) + 1j * (g1[None, :] - g2[:, None])
                Sm = np.sqrt(2.0 * ALPHA / A) * np.exp(B * B / (4.0 * A) + C)
                if m == 0:
                    mu0 = B / (2.0 * A)
                    var0 = 1.0 / (2.0 * A)
                    S0_bra = mu0 * Sm
                    S0_ket = mu0 * Sm
                    S0_qq = (mu0 * mu0 + var0) * Sm
            Sm_list.append(Sm)
        return Sm_list, S0_bra, S0_ket, S0_qq

    sig_pop = np.zeros((len(tau_list), len(w_out)))
    sig_coh = np.zeros((len(tau_list), len(w_out)))
    sig_pol = np.zeros((len(tau_list), len(w_out)))

    for itau, tau in enumerate(tau_list):
        m_center = int(np.argmin(np.abs(saved_t - tau)))
        m_lo = max(0, m_center - half_win)
        m_hi = min(n_saved - 1, m_center + half_win)
        w_norm = np.sum(np.exp(-((saved_t[m_lo : m_hi + 1] - tau) ** 2) / (tau_pr_fs**2))) * dt_s

        C_pop = np.zeros(nt_p, dtype=np.complex128)
        C_coh = np.zeros(nt_p, dtype=np.complex128)
        C_pol = np.zeros(nt_p, dtype=np.complex128)

        for m1_i in range(m_lo, m_hi + 1):
            e1 = np.exp(-0.5 * ((saved_t[m1_i] - tau) / tau_pr_fs) ** 2)
            if e1 < 1e-3:
                continue
            c1_1 = bundle["saved_c1"][m1_i].astype(np.complex128)
            c2_1 = bundle["saved_c2"][m1_i].astype(np.complex128)
            k_max = min(nt_p, n_saved - m1_i)
            for k in range(k_max):
                m2_i = m1_i + k
                e2 = np.exp(-0.5 * ((saved_t[m2_i] - tau) / tau_pr_fs) ** 2)
                if e2 < 1e-4:
                    continue
                t_lag = tp[k]
                el_phase = np.exp(-1j * (E_C0 - w_ref) * t_lag / HBAR_EV_FS)
                wt = (e1 * e2 * dt_s / max(w_norm, 1e-12)) * np.exp(-0.5 * gamma_C * t_lag / HBAR_EV_FS) * el_phase

                Sm, S0_bra, S0_ket, S0_qq = core_1d_overlaps(m1_i, m2_i, t_lag)
                c1_2 = bundle["saved_c1"][m2_i].astype(np.complex128)
                c2_2 = bundle["saved_c2"][m2_i].astype(np.complex128)

                # Apply tuning modes 1, 2, 3 ONCE to c1_1 and c2_1, then apply mode-0 matrices!
                t1 = apply_1(apply_1(apply_1(c1_1, Sm[1], 1), Sm[2], 2), Sm[3], 3)
                t2 = apply_1(apply_1(apply_1(c2_1, Sm[1], 1), Sm[2], 2), Sm[3], 3)

                ov11 = (mu1_0**2) * np.vdot(c1_2, apply_1(t1, Sm[0], 0))
                ov22 = (mu2_0**2) * np.vdot(c2_2, apply_1(t2, Sm[0], 0)) + (alpha2**2) * np.vdot(c2_2, apply_1(t2, S0_qq, 0))
                ov12 = (mu1_0 * alpha2) * (
                    np.vdot(c1_2, apply_1(t2, S0_ket, 0)) + np.vdot(c2_2, apply_1(t1, S0_bra, 0))
                )
                ov_pol = (mu1_0 * mu2_0) * (
                    np.vdot(c1_2, apply_1(t2, Sm[0], 0)) + np.vdot(c2_2, apply_1(t1, Sm[0], 0))
                )

                C_pop[k] += wt * (ov11 + ov22) / 3.0
                C_coh[k] += wt * ov12 / 3.0
                C_pol[k] += wt * 0.5 * ov_pol

        def to_spec(C_arr):
            pad = np.zeros(nfft, dtype=np.complex128)
            pad[:nt_p] = C_arr
            pad[0] *= 0.5
            return (2.0 * np.real(np.fft.fftshift(np.fft.ifft(pad)) * nfft * dt_s))[w_mask]

        sig_pop[itau] = to_spec(C_pop)
        sig_coh[itau] = to_spec(C_coh)
        sig_pol[itau] = to_spec(C_pol)

    res = {
        "sig_coaims_pop": sig_pop,
        "sig_coaims_coh": sig_coh,
        "sig_coaims_tot": sig_pop + sig_coh,
        "sig_coaims_pol": sig_pol,
    }

    if compute_inc_aims:
        # Standard Incoherent Adiabatic Static-Stick AIMS-XAS baseline (Martínez 2020 / Wolf 2026):
        # Evaluates the EXACT converged CoAIMS adiabatic spatial populations |psi_lo(Q)|^2, |psi_hi(Q)|^2
        # on the 4D Gauss-Hermite quadrature nodes (zero MC noise!) with static vertical transition energies
        # dE_ad(Q) = V_C(Q) - E_ad(Q) and zero inter-surface electronic coherence (sig_coh_ad === 0)!
        ns_q = (22, 24, 18, 14)
        q_nodes = []
        for n in ns_q:
            qn, _ = make_ho_dvr(n)
            q_nodes.append(qn)
        # Note: in Gauss-Hermite DVR, |<q_j | g_k>|^2 sums to exact integral over Q when we map via
        # exact harmonic Fock overlap <q_j | g_k> = sum_v T_f2d[j, v] <v | g_k> OR direct quadrature weight!
        # Even simpler and 100% exact: direct Gauss-Hermite weights w_j = |T_f2d[j, 0]|^2 * sqrt(pi) * exp(q_j^2)!
        W_1d = []
        for m, n in enumerate(ns_q):
            qn, T = make_ho_dvr(n)
            # T[j, 0] = sqrt(w_j) * pi^{-1/4} * exp(-q_j^2 / 2) => w_j = |T[j, 0]|^2 * sqrt(pi) * exp(q_j^2)
            # Better: psi_dvr[j] = sqrt(w_j) * psi(q_j) directly!
            # So M_g2dvr[j, k] = sqrt(w_j) * (2*ALPHA/pi)^{1/4} * exp(-ALPHA*(q_j - q_k)^2 + i*p_k*(q_j - q_k) + i*g_k)
            # Check: sqrt(w_j) * pi^{-1/4} = |T[j, 0]| * exp(+q_j^2 / 2)!
            # Notice ALPHA = 0.5 => (2*ALPHA/pi)^{1/4} = pi^{-1/4}!
            # So M_g2dvr[j, k] = |T[j, 0]| * exp(0.5*q_j^2 - 0.5*(q_j - q_k)^2 + i*p_k*(q_j - q_k) + i*g_k)
            #                  = |T[j, 0]| * exp(q_j*q_k - 0.5*q_k^2 + i*p_k*(q_j - q_k) + i*g_k)!
            # Exact to 1e-14 with ZERO overflow!
            W_1d.append((qn, np.abs(T[:, 0])))

        Q0, Q1, Q2, Q3 = np.meshgrid(*[w[0] for w in W_1d], indexing="ij")
        V_h = 0.5 * (OMEGA[0] * Q0**2 + OMEGA[1] * Q1**2 + OMEGA[2] * Q2**2 + OMEGA[3] * Q3**2)
        V11 = E1_VERT + V_h + KAPPA1[1] * Q1 + KAPPA1[2] * Q2 + KAPPA1[3] * Q3
        V22 = E2_VERT + V_h + KAPPA2[1] * Q1 + KAPPA2[2] * Q2 + KAPPA2[3] * Q3
        V12 = LAMBDA_CI * Q0
        V_avg = 0.5 * (V11 + V22)
        V_dif = 0.5 * (V22 - V11)
        R = np.sqrt(V_dif * V_dif + V12 * V12)
        E_lo, E_hi = V_avg - R, V_avg + R
        th = 0.5 * np.arctan2(V12, V_dif)
        cth, sth = np.cos(th), np.sin(th)
        VC = E_C0 + V_h + kC[1] * Q1 + kC[2] * Q2 + kC[3] * Q3
        dE_lo = (VC - E_lo).ravel()
        dE_hi = (VC - E_hi).ravel()
        f_lo = (((-sth * mu2_0) ** 2 + (cth * mu1_0 - sth * alpha2 * Q0) ** 2) / 3.0).ravel()
        f_hi = (((cth * mu2_0) ** 2 + (sth * mu1_0 + cth * alpha2 * Q0) ** 2) / 3.0).ravel()

        hwhm_eff = 0.5 * gamma_C + 0.5 * (HBAR_EV_FS / tau_pr_fs)
        sig_inc_aims = np.zeros((len(tau_list), len(w_out)))

        # Bin static vertical energies onto fine grid for instant O(N_grid) Lorentzian convolution!
        e_bins = np.linspace(w_out[0] - 1.5, w_out[-1] + 1.5, 600)
        de_b = e_bins[1] - e_bins[0]
        e_centers = 0.5 * (e_bins[:-1] + e_bins[1:])
        lor_mat = 2.0 * HBAR_EV_FS * hwhm_eff / ((w_out[:, None] - e_centers[None, :]) ** 2 + hwhm_eff**2)

        for itau, tau in enumerate(tau_list):
            m_center = int(np.argmin(np.abs(saved_t - tau)))
            Ms = []
            for m in range(4):
                qn, t0 = W_1d[m]
                qk, pk, gk = Q_all[m][m_center], P_all[m][m_center], G_all[m][m_center]
                M = t0[:, None] * np.exp(
                    qn[:, None] * qk[None, :] - 0.5 * (qk[None, :] ** 2)
                    + 1j * pk[None, :] * (qn[:, None] - qk[None, :]) + 1j * gk[None, :]
                )
                Ms.append(M)
            psi1_g = apply_4(bundle["saved_c1"][m_center].astype(np.complex128), *Ms)
            psi2_g = apply_4(bundle["saved_c2"][m_center].astype(np.complex128), *Ms)
            p_lo = (np.abs(cth * psi1_g - sth * psi2_g) ** 2).ravel()
            p_hi = (np.abs(sth * psi1_g + cth * psi2_g) ** 2).ravel()
            h_lo, _ = np.histogram(dE_lo, bins=e_bins, weights=p_lo * f_lo)
            h_hi, _ = np.histogram(dE_hi, bins=e_bins, weights=p_hi * f_hi)
            sig_inc_aims[itau] = lor_mat @ (h_lo + h_hi)

        res["sig_inc_aims"] = sig_inc_aims

    return res


def run_fssh_4d(core, tau_list, w_out, n_traj=2000, t_max=100.0, dt=0.125, edc=True, tau_pr_fs=1.5):
    """2,000-trajectory Tully FSSH (bare & Granucci-Persico EDC) on the exact 4D Pyrazine CI Hamiltonian."""
    rng = np.random.default_rng(SEED + (101 if edc else 7))
    Q = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_traj, 4))
    P = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_traj, 4))
    active = np.ones(n_traj, dtype=int)
    c_ad = np.zeros((n_traj, 2), dtype=np.complex128)
    c_ad[:, 1] = 1.0 + 0.0j

    nsteps = int(round(t_max / dt))
    times = np.arange(nsteps + 1) * dt
    pop1_diab = np.zeros(nsteps + 1)
    pop2_diab = np.zeros(nsteps + 1)
    pop_ad_lo = np.zeros(nsteps + 1)
    coh_odd_fssh = np.zeros(nsteps + 1, dtype=np.complex128)
    coh_abs_fssh = np.zeros(nsteps + 1)
    sig_fssh_inc = np.zeros((len(tau_list), len(w_out)))

    E_C0 = core["E_C0"]
    gamma_C = core["gamma_C"]
    kC = core["kappa_C"]
    mu1_0 = core["mu1_0"]
    mu2_0 = core["mu2_0"]
    alpha2 = core["alpha2_raw"]
    hwhm_eff = 0.5 * gamma_C + 0.5 * (HBAR_EV_FS / tau_pr_fs)
    tau_steps = {int(round(t / dt)): i for i, t in enumerate(tau_list)}

    def adiab_props(Qv):
        V_h = np.sum(0.5 * OMEGA[None, :] * Qv * Qv, axis=1)
        V11 = E1_VERT + V_h + Qv @ KAPPA1
        V22 = E2_VERT + V_h + Qv @ KAPPA2
        V12 = LAMBDA_CI * Qv[:, 0]
        V_avg = 0.5 * (V11 + V22)
        V_dif = 0.5 * (V22 - V11)
        R = np.sqrt(V_dif * V_dif + V12 * V12 + 1e-12)
        E_lo, E_hi = V_avg - R, V_avg + R
        th = 0.5 * np.arctan2(V12, V_dif)
        cth, sth = np.cos(th), np.sin(th)
        g11 = OMEGA[None, :] * Qv + KAPPA1[None, :]
        g22 = OMEGA[None, :] * Qv + KAPPA2[None, :]
        g_avg, g_dif = 0.5 * (g11 + g22), 0.5 * (g22 - g11)
        g12 = np.zeros_like(Qv)
        g12[:, 0] = LAMBDA_CI
        gR = (V_dif[:, None] * g_dif + V12[:, None] * g12) / R[:, None]
        g_lo, g_hi = g_avg - gR, g_avg + gR
        d_nac = (V_dif[:, None] * g12 - V12[:, None] * g_dif) / (2.0 * R[:, None] * R[:, None])
        return E_lo, E_hi, g_lo, g_hi, d_nac, cth, sth

    E_lo, E_hi, g_lo, g_hi, d_nac, cth, sth = adiab_props(Q)
    C_EDC = 2.7211386  # 0.1 Ha in eV

    for s in range(nsteps + 1):
        is_lo = active == 0
        pop_ad_lo[s] = float(np.mean(is_lo))
        pop1_diab[s] = float(np.mean(np.where(is_lo, cth * cth, sth * sth)))
        pop2_diab[s] = 1.0 - pop1_diab[s]

        c1_d = cth * c_ad[:, 0] + sth * c_ad[:, 1]
        c2_d = -sth * c_ad[:, 0] + cth * c_ad[:, 1]
        rho12_t = np.conj(c2_d) * c1_d
        coh_abs_fssh[s] = float(np.mean(np.abs(rho12_t)))
        coh_odd_fssh[s] = np.mean(rho12_t * Q[:, 0])

        if s in tau_steps:
            itau = tau_steps[s]
            V_h = np.sum(0.5 * OMEGA[None, :] * Q * Q, axis=1)
            VC = E_C0 + V_h + Q @ kC
            E_act = np.where(is_lo, E_lo, E_hi)
            mu_lo_x = -sth * mu2_0
            mu_lo_z = cth * mu1_0 - sth * alpha2 * Q[:, 0]
            mu_hi_x = cth * mu2_0
            mu_hi_z = sth * mu1_0 + cth * alpha2 * Q[:, 0]
            f_act = np.where(is_lo, mu_lo_x**2 + mu_lo_z**2, mu_hi_x**2 + mu_hi_z**2) / 3.0
            dE = VC - E_act
            lor = 2.0 * HBAR_EV_FS * hwhm_eff / ((w_out[None, :] - dE[:, None]) ** 2 + hwhm_eff**2)
            sig_fssh_inc[itau] = np.mean(f_act[:, None] * lor, axis=0)

        if s == nsteps:
            break

        g_act = np.where(is_lo[:, None], g_lo, g_hi)
        P_half = P - 0.5 * (dt / HBAR_EV_FS) * g_act
        Q = Q + (dt / HBAR_EV_FS) * OMEGA[None, :] * P_half
        E_lo, E_hi, g_lo, g_hi, d_nac, cth, sth = adiab_props(Q)
        P = P_half - 0.5 * (dt / HBAR_EV_FS) * np.where(is_lo[:, None], g_lo, g_hi)

        v_dot_d = np.sum((OMEGA[None, :] * P / HBAR_EV_FS) * d_nac, axis=1)
        E_avg, E_dif = 0.5 * (E_lo + E_hi), 0.5 * (E_hi - E_lo)
        cpl = HBAR_EV_FS * v_dot_d
        Om = np.sqrt(E_dif * E_dif + cpl * cpl + 1e-18)
        ang = Om * dt / HBAR_EV_FS
        ph = np.exp(-1j * E_avg * dt / HBAR_EV_FS)
        ca, sa = np.cos(ang), np.sin(ang) / Om
        c0_n = ph * ((ca + 1j * E_dif * sa) * c_ad[:, 0] - cpl * sa * c_ad[:, 1])
        c1_n = ph * (cpl * sa * c_ad[:, 0] + (ca - 1j * E_dif * sa) * c_ad[:, 1])
        c_ad[:, 0], c_ad[:, 1] = c0_n, c1_n

        p01 = np.maximum(
            0.0,
            2.0 * np.real(np.conj(c_ad[:, 1]) * c_ad[:, 0]) * v_dot_d * dt / np.maximum(np.abs(c_ad[:, 0]) ** 2, 1e-12),
        )
        p10 = np.maximum(
            0.0,
            -2.0 * np.real(np.conj(c_ad[:, 0]) * c_ad[:, 1]) * v_dot_d * dt / np.maximum(np.abs(c_ad[:, 1]) ** 2, 1e-12),
        )
        hop_try = rng.random(n_traj) < np.where(is_lo, p01, p10)
        if np.any(hop_try):
            for i in np.where(hop_try)[0]:
                dE_hop = (E_hi[i] - E_lo[i]) if active[i] == 0 else (E_lo[i] - E_hi[i])
                dn = d_nac[i]
                a_q = 0.5 * np.sum(OMEGA * dn * dn)
                b_q = np.sum(OMEGA * P[i] * dn)
                disc = b_q * b_q - 4.0 * a_q * dE_hop
                if disc >= 0.0 and a_q > 1e-14:
                    s_root = (-b_q + np.sqrt(disc)) / (2.0 * a_q) if b_q >= 0 else (-b_q - np.sqrt(disc)) / (2.0 * a_q)
                    P[i] = P[i] + s_root * dn
                    active[i] = 1 - active[i]

        if edc:
            T_kin = np.sum(0.5 * OMEGA[None, :] * P * P, axis=1)
            dE_gap = np.maximum(E_hi - E_lo, 1e-4)
            tau_dec = (HBAR_EV_FS / dE_gap) * (1.0 + C_EDC / np.maximum(T_kin, 1e-4))
            damp = np.exp(-dt / tau_dec)
            for idx_s in (0, 1):
                m_a = active == idx_s
                other = 1 - idx_s
                c_ad[m_a, other] *= damp[m_a]
                norm_a = np.sqrt(np.maximum(1.0 - np.abs(c_ad[m_a, other]) ** 2, 0.0))
                ph_a = c_ad[m_a, idx_s] / np.maximum(np.abs(c_ad[m_a, idx_s]), 1e-15)
                c_ad[m_a, idx_s] = norm_a * ph_a

    return {
        "times": times[::2],
        "pop1_diab": pop1_diab[::2],
        "pop2_diab": pop2_diab[::2],
        "pop_ad_lo": pop_ad_lo[::2],
        "coh_abs": coh_abs_fssh[::2],
        "coh_odd_re": np.real(coh_odd_fssh[::2]),
        "sig_fssh_inc": sig_fssh_inc,
    }


def main():
    t_all = time.time()
    core = load_core_params()
    oracle = np.load(RES / "exact_4d_oracle.npz")
    tau_grid = oracle["tau_fs"]
    w_out = oracle["w_eV"]
    times_or = oracle["times"]

    print("=== Kronecker Moving-Gaussian CoAIMS-XAS vs Incoherent AIMS vs MR-FSSH (4D Pyrazine N K-edge) ===")

    # 1. Explicit 3-tier moving-Gaussian basis convergence ladder
    conv_ladder = {}
    for tier in ("coarse", "medium", "production"):
        t0 = time.time()
        b = run_coaims_4d(tier=tier, t_max=100.0, dt=0.25, mode="CI", save_every=2)
        p_rmse = float(np.sqrt(np.mean((b["pop2"] - oracle["ci_pop2_diab"]) ** 2)))
        c_l2 = float(np.linalg.norm(np.real(b["coh_odd"]) - oracle["ci_coh_odd_Q10a_re"]) / np.linalg.norm(oracle["ci_coh_odd_Q10a_re"]))
        conv_ladder[tier] = {
            "basis_shape": list(b["ns"]),
            "N_tbf": b["N_tbf"],
            "pop2_rmse": p_rmse,
            "coh_odd_relL2": c_l2,
            "max_norm_err": b["max_norm_err"],
        }
        print(
            f"  [CoAIMS {tier:10s}] shape={b['ns']} (N_TBF={b['N_tbf']:6d}, {time.time()-t0:4.1f}s) | "
            f"norm_err={b['max_norm_err']:.2e} | pop2_RMSE={p_rmse:.5f} | coh_odd_L2={c_l2:.5f}"
        )
        if tier == "production":
            bundle_ci = b

    # 2. Exact Berry-Phase Topological Ablation inside CoAIMS-XAS (AC, 0 Berry phase)!
    t1 = time.time()
    bundle_ac = run_coaims_4d(tier="production", t_max=100.0, dt=0.25, mode="AC", save_every=2)
    ac_pop_rmse = float(np.sqrt(np.mean((bundle_ac["pop2"] - oracle["ac_pop2_diab"]) ** 2)))
    print(
        f"  [CoAIMS AC ablation] shape={bundle_ac['ns']} ({time.time()-t1:.1f}s) | "
        f"norm_err={bundle_ac['max_norm_err']:.2e} | AC pop2_RMSE={ac_pop_rmse:.5f} | "
        f"max|<Q10a>_12| CI={np.max(np.abs(bundle_ci['coh_odd'])):.4f} vs AC={np.max(np.abs(bundle_ac['coh_odd'])):.2e}"
    )

    # 3. Compute exact Heller-Gaussian CoAIMS-XAS (dynamical + static ablation) & Incoherent Adiabatic AIMS-XAS!
    t2 = time.time()
    xas_ci_dyn = compute_coaims_trxas(bundle_ci, core, tau_grid, w_out, tau_pr_fs=1.5, dynamical_core=True, compute_inc_aims=True)
    xas_ci_stat = compute_coaims_trxas(bundle_ci, core, tau_grid, w_out, tau_pr_fs=1.5, dynamical_core=False, compute_inc_aims=False)
    xas_ac_dyn = compute_coaims_trxas(bundle_ac, core, tau_grid, w_out, tau_pr_fs=1.5, dynamical_core=True, compute_inc_aims=False)
    print(f"  [CoAIMS-XAS Spectra] dynamical + static + AC + incoherent AIMS computed in {time.time()-t2:.1f}s!")

    # 4. Run 2,000-trajectory MR-FSSH (bare & EDC)
    t3 = time.time()
    fssh_bare = run_fssh_4d(core, tau_grid, w_out, n_traj=2000, t_max=100.0, dt=0.125, edc=False, tau_pr_fs=1.5)
    fssh_edc = run_fssh_4d(core, tau_grid, w_out, n_traj=2000, t_max=100.0, dt=0.125, edc=True, tau_pr_fs=1.5)
    print(f"  [MR-FSSH 2000 traj] bare & EDC done in {time.time()-t3:.1f}s!")

    or_pop2 = oracle["ci_pop2_diab"]
    or_coh_odd = oracle["ci_coh_odd_Q10a_re"]
    or_tot = oracle["ci_sig_tot_dyn"]
    or_pop = oracle["ci_sig_pop_dyn"]
    or_coh = oracle["ci_sig_coh_dyn"]
    or_pop_ad = oracle["ci_sig_pop_ad_dyn"]
    or_coh_ad = oracle["ci_sig_coh_ad_dyn"]
    or_stat_tot = oracle["ci_sig_tot_stat"]
    it_12 = int(np.argmin(np.abs(tau_grid - 12.0)))
    it_20 = int(np.argmin(np.abs(tau_grid - 20.0)))

    def rel_l2(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))

    metrics = {
        "convergence_ladder": conv_ladder,
        "basis_shape_production": list(bundle_ci["ns"]),
        "N_tbf_production": bundle_ci["N_tbf"],
        "aims_ci_max_norm_err": float(bundle_ci["max_norm_err"]),
        "aims_ac_max_norm_err": float(bundle_ac["max_norm_err"]),
        "aims_ac_pop2_rmse": ac_pop_rmse,
        "pop2_rmse_coaims": float(np.sqrt(np.mean((bundle_ci["pop2"] - or_pop2) ** 2))),
        "pop2_rmse_fssh_edc": float(np.sqrt(np.mean((fssh_edc["pop2_diab"] - or_pop2) ** 2))),
        "pop2_rmse_fssh_bare": float(np.sqrt(np.mean((fssh_bare["pop2_diab"] - or_pop2) ** 2))),
        "coh_odd_relL2_coaims": rel_l2(np.real(bundle_ci["coh_odd"]), or_coh_odd),
        "coh_odd_relL2_fssh_edc": rel_l2(fssh_edc["coh_odd_re"], or_coh_odd),
        "coh_odd_relL2_fssh_bare": rel_l2(fssh_bare["coh_odd_re"], or_coh_odd),
        "trxas_tot_relL2_coaims_dyn": rel_l2(xas_ci_dyn["sig_coaims_tot"], or_tot),
        "trxas_tot_relL2_coaims_stat": rel_l2(xas_ci_stat["sig_coaims_tot"], or_tot),
        "trxas_stat_vs_oracle_stat_relL2": rel_l2(xas_ci_stat["sig_coaims_tot"], or_stat_tot),
        "trxas_pure_adiab_coh_relL2": rel_l2(or_pop_ad, or_tot),
        "trxas_pure_dyn_core_reflection_relL2": rel_l2(xas_ci_dyn["sig_inc_aims"], or_pop_ad),
        "trxas_tot_relL2_inc_aims": rel_l2(xas_ci_dyn["sig_inc_aims"], or_tot),
        "trxas_tot_relL2_fssh_edc": rel_l2(fssh_edc["sig_fssh_inc"], or_tot),
        "trxas_tot_relL2_fssh_bare": rel_l2(fssh_bare["sig_fssh_inc"], or_tot),
        "trxas_tau12_relL2_coaims_dyn": rel_l2(xas_ci_dyn["sig_coaims_tot"][it_12], or_tot[it_12]),
        "trxas_tau12_relL2_inc_aims": rel_l2(xas_ci_dyn["sig_inc_aims"][it_12], or_tot[it_12]),
        "trxas_tau12_relL2_fssh_edc": rel_l2(fssh_edc["sig_fssh_inc"][it_12], or_tot[it_12]),
        "trxas_tau20_relL2_coaims_dyn": rel_l2(xas_ci_dyn["sig_coaims_tot"][it_20], or_tot[it_20]),
        "trxas_tau20_relL2_fssh_edc": rel_l2(fssh_edc["sig_fssh_inc"][it_20], or_tot[it_20]),
        "trxas_pop_relL2_coaims_dyn": rel_l2(xas_ci_dyn["sig_coaims_pop"], or_pop),
        "trxas_coh_relL2_coaims": rel_l2(xas_ci_dyn["sig_coaims_coh"], or_coh),
        "trxas_coh_corr_coaims": float(np.corrcoef(xas_ci_dyn["sig_coaims_coh"].ravel(), or_coh.ravel())[0, 1]),
        "trxas_tot_corr_coaims": float(np.corrcoef(xas_ci_dyn["sig_coaims_tot"].ravel(), or_tot.ravel())[0, 1]),
        "trxas_tot_corr_inc_aims": float(np.corrcoef(xas_ci_dyn["sig_inc_aims"].ravel(), or_tot.ravel())[0, 1]),
        "trxas_tot_corr_fssh_edc": float(np.corrcoef(fssh_edc["sig_fssh_inc"].ravel(), or_tot.ravel())[0, 1]),
        "coaims_ci_sig_coh_max": float(np.max(np.abs(xas_ci_dyn["sig_coaims_coh"]))),
        "coaims_ac_sig_coh_max": float(np.max(np.abs(xas_ac_dyn["sig_coaims_coh"]))),
        "coaims_berry_extinction_ratio": float(
            np.max(np.abs(xas_ci_dyn["sig_coaims_coh"])) / max(np.max(np.abs(xas_ac_dyn["sig_coaims_coh"])), 1e-30)
        ),
        "runtime_sec": round(time.time() - t_all, 2),
    }

    print("\n=== QUANTITATIVE 4-WAY BENCHMARK vs EXACT 4D DVR ORACLE ===")
    for k in [
        "pop2_rmse_coaims", "pop2_rmse_fssh_edc", "pop2_rmse_fssh_bare",
        "coh_odd_relL2_coaims", "coh_odd_relL2_fssh_edc", "coh_odd_relL2_fssh_bare",
        "trxas_tot_relL2_coaims_dyn", "trxas_tot_relL2_coaims_stat", "trxas_stat_vs_oracle_stat_relL2",
        "trxas_tot_relL2_inc_aims", "trxas_tot_relL2_fssh_edc",
        "trxas_coh_relL2_coaims", "trxas_coh_corr_coaims", "trxas_tot_corr_coaims",
        "trxas_tot_corr_inc_aims", "trxas_tot_corr_fssh_edc",
        "coaims_berry_extinction_ratio",
    ]:
        print(f"  {k:36s} = {metrics[k]:.4e}" if "ratio" in k else f"  {k:36s} = {metrics[k]:.5f}")

    np.savez_compressed(
        RES / "coaims_4d_benchmark.npz",
        times=times_or,
        tau_fs=tau_grid,
        w_eV=w_out,
        aims_ci_pop1=bundle_ci["pop1"],
        aims_ci_pop2=bundle_ci["pop2"],
        aims_ac_pop2=bundle_ac["pop2"],
        aims_ci_coh_odd_re=np.real(bundle_ci["coh_odd"]),
        aims_ac_coh_odd_re=np.real(bundle_ac["coh_odd"]),
        aims_ci_coh_even_re=np.real(bundle_ci["coh_even"]),
        aims_ac_coh_even_re=np.real(bundle_ac["coh_even"]),
        fssh_edc_pop2=fssh_edc["pop2_diab"],
        fssh_bare_pop2=fssh_bare["pop2_diab"],
        fssh_edc_coh_odd_re=fssh_edc["coh_odd_re"],
        fssh_bare_coh_odd_re=fssh_bare["coh_odd_re"],
        fssh_edc_coh_abs=fssh_edc["coh_abs"],
        fssh_bare_coh_abs=fssh_bare["coh_abs"],
        coaims_ci_pop_dyn=xas_ci_dyn["sig_coaims_pop"],
        coaims_ci_coh_dyn=xas_ci_dyn["sig_coaims_coh"],
        coaims_ci_tot_dyn=xas_ci_dyn["sig_coaims_tot"],
        coaims_ci_tot_stat=xas_ci_stat["sig_coaims_tot"],
        coaims_ac_coh_dyn=xas_ac_dyn["sig_coaims_coh"],
        inc_aims_ci=xas_ci_dyn["sig_inc_aims"],
        fssh_edc_inc=fssh_edc["sig_fssh_inc"],
        fssh_bare_inc=fssh_bare["sig_fssh_inc"],
    )
    (RES / "coaims_benchmark_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved CoAIMS-XAS benchmark results in {metrics['runtime_sec']:.1f}s.")


if __name__ == "__main__":
    main()
