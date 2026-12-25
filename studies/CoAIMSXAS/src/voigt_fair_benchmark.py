#!/usr/bin/env python3
"""
Fair Voigt-Matched 4D Pyrazine Quantitative Benchmark (answering the exact Lorentzian-vs-Voigt
lineshape control): compares Kronecker-Structured Moving-Gaussian CoAIMS-XAS directly against:
  1. Exact 4D Gauss-Hermite DVR Full-Quantum Oracle
  2. Exact Dynamical Adiabatic Population (pure loss of adiabatic coherence)
  3. Pulse-Matched VOIGT Incoherent Adiabatic AIMS-XAS (exact Gaussian probe + Lorentzian Auger!)
  4. Naive Lorentzian Incoherent Adiabatic AIMS-XAS
  5. 2,000-Trajectory MR-FSSH-EDC (both Voigt-matched & Lorentzian) and Bare MR-FSSH.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import wofz

ROOT = Path(__file__).resolve().parent.parent
V1_RES = ROOT.parent / "coaims_xas" / "results"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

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


def voigt_profile_normalized(dw, sigma_g, gamma_l):
    """Exact unit-area Voigt profile V(dw; sigma_g, gamma_l) via Faddeeva wofz.
    Matches the exact Fourier transform of exp(-t^2/(4*tau_pr^2)) * exp(-gamma_C * t / (2*hbar))!
    Wait: check exact normalization of our time-domain Fourier integral!
      I(dw) = 2 Re int_0^inf exp(i*dw*t/hbar) * exp(-gamma_l*t/hbar) * exp(-sigma_g^2 * t^2 / (2*hbar^2)) dt
    Check: for sigma_g = 0: 2 Re [ hbar / (gamma_l - i dw) ] = 2 * hbar * gamma_l / (dw^2 + gamma_l^2)!
    Its integral over dw is 2 * pi * hbar!
    So exact time-domain-matched Voigt response = (2 * pi * hbar) * Re[ wofz((dw + i*gamma_l)/(sqrt(2)*sigma_g)) ] / (sqrt(2*pi)*sigma_g)!
    """
    z = (dw + 1j * gamma_l) / (np.sqrt(2.0) * sigma_g)
    return (2.0 * np.pi * HBAR_EV_FS) * np.real(wofz(z)) / (np.sqrt(2.0 * np.pi) * sigma_g)


def compute_fair_voigt_controls():
    t0 = time.time()
    core = load_core_params()
    # Load converged 4D exact oracle & Kronecker CoAIMS-XAS benchmark (copying into v2/results for self-containment)
    or_src = V1_RES / "exact_4d_oracle.npz"
    bm_src = V1_RES / "coaims_4d_benchmark.npz"
    bm_m_src = V1_RES / "coaims_benchmark_metrics.json"
    or_s_src = V1_RES / "exact_4d_summary.json"
    for p in (or_src, bm_src, bm_m_src, or_s_src):
        dst = RES / p.name
        if not dst.exists():
            dst.write_bytes(p.read_bytes())

    or_d = np.load(RES / "exact_4d_oracle.npz")
    bm_d = np.load(RES / "coaims_4d_benchmark.npz")
    bm_m = json.loads((RES / "coaims_benchmark_metrics.json").read_text())

    w_out = or_d["w_eV"]
    tau_grid = or_d["tau_fs"]
    tau_pr_fs = 1.5
    gamma_C = core["gamma_C"]  # 0.115 eV FWHM -> HWHM = 0.0575 eV
    gamma_l = 0.5 * gamma_C
    # Check exact Gaussian spectral sigma of the probe window integral!
    # In exact_4d_quantum_oracle.py:
    #   int dt1 exp(-0.5*((t1-tau)/tau_pr)^2) * exp(-0.5*((t1+t'-tau)/tau_pr)^2) / w_norm
    #   = exp(-t'^2 / (4 * tau_pr^2))!
    # Comparing exp(-t'^2 / (4*tau_pr^2)) == exp(-sigma_g^2 * t'^2 / (2*hbar^2)) => sigma_g = hbar / (sqrt(2) * tau_pr)!
    sigma_g = HBAR_EV_FS / (np.sqrt(2.0) * tau_pr_fs)

    # Re-evaluate the exact converged 4D oracle adiabatic spatial density (or CoAIMS spatial density) with
    # EXACT Voigt kernel V(dw; sigma_g, gamma_l) AND run 2,000-traj Voigt MR-FSSH-EDC!
    # Wait: even cleaner — re-propagate the exact 4D DVR wavepacket on (22, 24, 18, 14) (~4s) to get
    # exact adiabatic densities p_lo(Q, tau), p_hi(Q, tau) directly, AND evaluate BOTH Lorentzian and Voigt!
    from exact_4d_quantum_oracle import propagate_4d_valence

    prop = propagate_4d_valence(ns=(22, 24, 18, 14), t_max=100.0, dt=0.25, mode="CI", save_every=2)
    Q0, Q1, Q2, Q3 = np.meshgrid(*prop["q_list"], indexing="ij")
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
    VC = core["E_C0"] + V_h + core["kappa_C"][1] * Q1 + core["kappa_C"][2] * Q2 + core["kappa_C"][3] * Q3
    dE_lo = (VC - E_lo).ravel()
    dE_hi = (VC - E_hi).ravel()
    mu1_0, mu2_0, alpha2 = core["mu1_0"], core["mu2_0"], core["alpha2_raw"]
    f_lo = (((-sth * mu2_0) ** 2 + (cth * mu1_0 - sth * alpha2 * Q0) ** 2) / 3.0).ravel()
    f_hi = (((cth * mu2_0) ** 2 + (sth * mu1_0 + cth * alpha2 * Q0) ** 2) / 3.0).ravel()

    e_bins = np.linspace(w_out[0] - 1.5, w_out[-1] + 1.5, 700)
    e_cen = 0.5 * (e_bins[:-1] + e_bins[1:])
    voigt_mat = voigt_profile_normalized(w_out[:, None] - e_cen[None, :], sigma_g, gamma_l)
    hwhm_lor = gamma_l + 0.5 * (HBAR_EV_FS / tau_pr_fs)
    lor_mat = 2.0 * HBAR_EV_FS * hwhm_lor / ((w_out[:, None] - e_cen[None, :]) ** 2 + hwhm_lor**2)

    sig_inc_voigt = np.zeros((len(tau_grid), len(w_out)))
    sig_inc_lor = np.zeros((len(tau_grid), len(w_out)))
    saved_t = prop["saved_t"]
    for itau, tau in enumerate(tau_grid):
        mc = int(np.argmin(np.abs(saved_t - tau)))
        p1 = prop["saved_psi1"][mc].astype(np.complex128)
        p2 = prop["saved_psi2"][mc].astype(np.complex128)
        p_lo = (np.abs(cth * p1 - sth * p2) ** 2).ravel()
        p_hi = (np.abs(sth * p1 + cth * p2) ** 2).ravel()
        h_tot, _ = np.histogram(dE_lo, bins=e_bins, weights=p_lo * f_lo)
        h_hi, _ = np.histogram(dE_hi, bins=e_bins, weights=p_hi * f_hi)
        h_tot = h_tot + h_hi
        sig_inc_voigt[itau] = voigt_mat @ h_tot
        sig_inc_lor[itau] = lor_mat @ h_tot

    # Also run 2,000-trajectory Voigt-matched MR-FSSH-EDC for completely symmetric comparison!
    rng = np.random.default_rng(20261226 + 101)
    n_traj = 2000
    Q = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_traj, 4))
    P = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_traj, 4))
    active = np.ones(n_traj, dtype=int)
    c_ad = np.zeros((n_traj, 2), dtype=np.complex128)
    c_ad[:, 1] = 1.0 + 0.0j
    dt = 0.125
    nsteps = int(round(100.0 / dt))
    tau_steps = {int(round(t / dt)): i for i, t in enumerate(tau_grid)}
    sig_fssh_voigt = np.zeros((len(tau_grid), len(w_out)))
    C_EDC = 2.7211386

    def adiab_p(Qv):
        Vh = np.sum(0.5 * OMEGA[None, :] * Qv * Qv, axis=1)
        V1 = E1_VERT + Vh + Qv @ KAPPA1
        V2 = E2_VERT + Vh + Qv @ KAPPA2
        V12v = LAMBDA_CI * Qv[:, 0]
        Va, Vd = 0.5 * (V1 + V2), 0.5 * (V2 - V1)
        Rv = np.sqrt(Vd * Vd + V12v * V12v + 1e-12)
        thv = 0.5 * np.arctan2(V12v, Vd)
        g1 = OMEGA[None, :] * Qv + KAPPA1[None, :]
        g2 = OMEGA[None, :] * Qv + KAPPA2[None, :]
        ga, gd = 0.5 * (g1 + g2), 0.5 * (g2 - g1)
        g12 = np.zeros_like(Qv); g12[:, 0] = LAMBDA_CI
        gR = (Vd[:, None] * gd + V12v[:, None] * g12) / Rv[:, None]
        dn = (Vd[:, None] * g12 - V12v[:, None] * gd) / (2.0 * Rv[:, None] ** 2)
        return Va - Rv, Va + Rv, ga - gR, ga + gR, dn, np.cos(thv), np.sin(thv)

    El, Eh, gl, gh, dn, ct, st = adiab_p(Q)
    for s in range(nsteps + 1):
        is_lo = active == 0
        if s in tau_steps:
            itau = tau_steps[s]
            Vh = np.sum(0.5 * OMEGA[None, :] * Q * Q, axis=1)
            VCv = core["E_C0"] + Vh + Q @ core["kappa_C"]
            Eact = np.where(is_lo, El, Eh)
            fact = np.where(is_lo, (-st * mu2_0) ** 2 + (ct * mu1_0 - st * alpha2 * Q[:, 0]) ** 2,
                            (ct * mu2_0) ** 2 + (st * mu1_0 + ct * alpha2 * Q[:, 0]) ** 2) / 3.0
            dEv = VCv - Eact
            ht, _ = np.histogram(dEv, bins=e_bins, weights=fact / n_traj)
            sig_fssh_voigt[itau] = voigt_mat @ ht
        if s == nsteps:
            break
        Ph = P - 0.5 * (dt / HBAR_EV_FS) * np.where(is_lo[:, None], gl, gh)
        Q = Q + (dt / HBAR_EV_FS) * OMEGA[None, :] * Ph
        El, Eh, gl, gh, dn, ct, st = adiab_p(Q)
        P = Ph - 0.5 * (dt / HBAR_EV_FS) * np.where(is_lo[:, None], gl, gh)
        vd = np.sum((OMEGA[None, :] * P / HBAR_EV_FS) * dn, axis=1)
        Ea, Ed = 0.5 * (El + Eh), 0.5 * (Eh - El)
        cp = HBAR_EV_FS * vd
        Om = np.sqrt(Ed * Ed + cp * cp + 1e-18)
        ang = Om * dt / HBAR_EV_FS
        ph = np.exp(-1j * Ea * dt / HBAR_EV_FS)
        ca, sa = np.cos(ang), np.sin(ang) / Om
        c0n = ph * ((ca + 1j * Ed * sa) * c_ad[:, 0] - cp * sa * c_ad[:, 1])
        c1n = ph * (cp * sa * c_ad[:, 0] + (ca - 1j * Ed * sa) * c_ad[:, 1])
        c_ad[:, 0], c_ad[:, 1] = c0n, c1n
        p01 = np.maximum(0.0, 2.0 * np.real(np.conj(c_ad[:, 1]) * c_ad[:, 0]) * vd * dt / np.maximum(np.abs(c_ad[:, 0]) ** 2, 1e-12))
        p10 = np.maximum(0.0, -2.0 * np.real(np.conj(c_ad[:, 0]) * c_ad[:, 1]) * vd * dt / np.maximum(np.abs(c_ad[:, 1]) ** 2, 1e-12))
        htry = rng.random(n_traj) < np.where(is_lo, p01, p10)
        if np.any(htry):
            for i in np.where(htry)[0]:
                dEh = (Eh[i] - El[i]) if active[i] == 0 else (El[i] - Eh[i])
                aq = 0.5 * np.sum(OMEGA * dn[i] ** 2)
                bq = np.sum(OMEGA * P[i] * dn[i])
                disc = bq * bq - 4.0 * aq * dEh
                if disc >= 0.0 and aq > 1e-14:
                    sr = (-bq + np.sqrt(disc)) / (2.0 * aq) if bq >= 0 else (-bq - np.sqrt(disc)) / (2.0 * aq)
                    P[i] += sr * dn[i]
                    active[i] = 1 - active[i]
        Tk = np.sum(0.5 * OMEGA[None, :] * P * P, axis=1)
        tdec = (HBAR_EV_FS / np.maximum(Eh - El, 1e-4)) * (1.0 + C_EDC / np.maximum(Tk, 1e-4))
        dmp = np.exp(-dt / tdec)
        for idx_s in (0, 1):
            ma = active == idx_s; ot = 1 - idx_s
            c_ad[ma, ot] *= dmp[ma]
            na = np.sqrt(np.maximum(1.0 - np.abs(c_ad[ma, ot]) ** 2, 0.0))
            c_ad[ma, idx_s] = na * c_ad[ma, idx_s] / np.maximum(np.abs(c_ad[ma, idx_s]), 1e-15)

    or_tot = or_d["ci_sig_tot_dyn"]
    or_pop_ad = or_d["ci_sig_pop_ad_dyn"]
    co_tot = bm_d["coaims_ci_tot_dyn"]
    it12 = int(np.argmin(np.abs(tau_grid - 12.0)))

    def rl2(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))

    fair = {
        "coaims_full_2d_L2": rl2(co_tot, or_tot),
        "exact_adiab_pop_no_coh_2d_L2": rl2(or_pop_ad, or_tot),
        "voigt_inc_aims_2d_L2": rl2(sig_inc_voigt, or_tot),
        "voigt_inc_aims_pure_dyncore_L2": rl2(sig_inc_voigt, or_pop_ad),
        "lor_inc_aims_2d_L2": rl2(sig_inc_lor, or_tot),
        "voigt_fssh_edc_2d_L2": rl2(sig_fssh_voigt, or_tot),
        "lor_fssh_edc_2d_L2": bm_m["trxas_tot_relL2_fssh_edc"],
        "fair_gain_coaims_over_voigt_aims": rl2(sig_inc_voigt, or_tot) / rl2(co_tot, or_tot),
        "fair_gain_coaims_over_voigt_fssh": rl2(sig_fssh_voigt, or_tot) / rl2(co_tot, or_tot),
        "tau12_coaims_L2": rl2(co_tot[it12], or_tot[it12]),
        "tau12_voigt_aims_L2": rl2(sig_inc_voigt[it12], or_tot[it12]),
        "tau12_voigt_fssh_L2": rl2(sig_fssh_voigt[it12], or_tot[it12]),
        "runtime_sec": round(time.time() - t0, 2),
    }

    print("=== FAIR VOIGT-MATCHED 4D PYRAZINE QUANTITATIVE BENCHMARK ===")
    for k, v in fair.items():
        if "gain" in k:
            print(f"  {k:36s} = {v:.2f}x")
        elif "L2" in k:
            print(f"  {k:36s} = {100*v:.2f}%")
    np.savez_compressed(
        RES / "voigt_fair_benchmark.npz",
        w_eV=w_out,
        tau_fs=tau_grid,
        sig_inc_voigt=sig_inc_voigt,
        sig_inc_lor=sig_inc_lor,
        sig_fssh_voigt=sig_fssh_voigt,
    )
    (RES / "voigt_fair_benchmark_summary.json").write_text(json.dumps(fair, indent=2))


if __name__ == "__main__":
    compute_fair_voigt_controls()
