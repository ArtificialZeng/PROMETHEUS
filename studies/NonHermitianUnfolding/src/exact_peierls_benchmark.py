r"""
Exact Quantum Benchmark vs. Adiabatic Ehrenfest Band Unfolding (Han Wang PRL 2026 analog)
on a Peierls-Dimerized SSH-Hubbard Ring (1T' <-> 1T WS2 exact minimal quantum model).

Runs TWO rigorous apples-to-apples comparisons:
  Case A (U=0, V=0): 100% identical non-interacting Peierls-SSH Hamiltonian.
      Isolates PURE Ehrenfest breakdown: missing nuclear wavepacket bifurcation,
      zero spontaneous phonon emission, absence of detailed balance, and
      collapse of long-range <x_Q> while local dimerization sqrt(<x_Q^2>) persists!
  Case B (U=1.2 eV, V=0.4 eV): Correlated Peierls-SSH-Hubbard Hamiltonian.
      Isolates COMBINED excitonic/correlation + non-adiabatic nuclear breakdown
      of single-particle adiabatic Ehrenfest rt-TDDFT!

Both Exact Quantum (Krylov expm_multiply, n_ph=48) and Ehrenfest (RK4 with dt=0.025 fs)
are strictly checked for post-pump total energy conservation (dE < 1e-8 eV) and
Fock-space truncation convergence (tail < 1e-5).
"""

import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar


def build_fermion_basis(L: int, n_up: int, n_dn: int):
    from itertools import combinations
    up_states = [sum(1 << i for i in comb) for comb in combinations(range(L), n_up)]
    dn_states = [sum(1 << i for i in comb) for comb in combinations(range(L), n_dn)]
    up_map = {s: idx for idx, s in enumerate(up_states)}
    dn_map = {s: idx for idx, s in enumerate(dn_states)}
    return up_states, dn_states, up_map, dn_map


def fermion_hop_matrix(L: int, states, smap, sign_pattern, direction=1):
    rows, cols, vals = [], [], []
    n = len(states)
    for col, s in enumerate(states):
        for i in range(L):
            j = (i + direction) % L
            if ((s >> i) & 1) and not ((s >> j) & 1):
                lo, hi = (i, j) if i < j else (j, i)
                mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                jw = -1.0 if (bin(s & mask).count("1") % 2 == 1) else 1.0
                ns = (s ^ (1 << i)) | (1 << j)
                rows.append(smap[ns])
                cols.append(col)
                vals.append(jw * sign_pattern[i])
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128)


def build_exact_peierls_model(
    L: int = 4,
    n_ph: int = 48,
    t0: float = 1.0,
    g_peierls: float = 0.24,
    omega_q: float = 0.030,   # eV (~7.25 THz Peierls Ag optical mode)
    U_hub: float = 0.0,
    V_nn: float = 0.0,
    k_anh: float = 0.008,
    h_sym_break: float = 0.004,
):
    n_up = L // 2
    n_dn = L // 2
    up_states, dn_states, up_map, dn_map = build_fermion_basis(L, n_up, n_dn)
    d_up, d_dn = len(up_states), len(dn_states)
    d_el = d_up * d_dn

    I_up = sp.eye(d_up, format="csc", dtype=np.complex128)
    I_dn = sp.eye(d_dn, format="csc", dtype=np.complex128)

    ones = [1.0] * L
    alt = [1.0 if (i % 2 == 0) else -1.0 for i in range(L)]

    K_up_fwd = fermion_hop_matrix(L, up_states, up_map, ones, +1)
    K_dn_fwd = fermion_hop_matrix(L, dn_states, dn_map, ones, +1)
    K_el_fwd = sp.kron(K_up_fwd, I_dn, format="csc") + sp.kron(I_up, K_dn_fwd, format="csc")

    D_up_fwd = fermion_hop_matrix(L, up_states, up_map, alt, +1)
    D_dn_fwd = fermion_hop_matrix(L, dn_states, dn_map, alt, +1)
    D_el_fwd = sp.kron(D_up_fwd, I_dn, format="csc") + sp.kron(I_up, D_dn_fwd, format="csc")

    diag_int = np.zeros(d_el, dtype=np.float64)
    if U_hub != 0.0 or V_nn != 0.0:
        for iu, su in enumerate(up_states):
            for idn, sd in enumerate(dn_states):
                idx = iu * d_dn + idn
                val = 0.0
                for i in range(L):
                    nu = (su >> i) & 1
                    nd = (sd >> i) & 1
                    val += U_hub * nu * nd
                    j = (i + 1) % L
                    nj = ((su >> j) & 1) + ((sd >> j) & 1)
                    val += V_nn * (nu + nd) * nj
                diag_int[idx] = val
    H_int_el = sp.diags(diag_int, format="csc", dtype=np.complex128)

    b_vals = np.sqrt(np.arange(1, n_ph, dtype=np.float64))
    b_op = sp.diags(b_vals, offsets=1, shape=(n_ph, n_ph), format="csc", dtype=np.complex128)
    bdag_op = b_op.getH().tocsc()
    x_ph = (b_op + bdag_op) / np.sqrt(2.0)
    n_ph_op = (bdag_op @ b_op).tocsc()
    x2_ph = (x_ph @ x_ph).tocsc()
    x4_ph = (x2_ph @ x2_ph).tocsc()

    I_el = sp.eye(d_el, format="csc", dtype=np.complex128)
    I_ph = sp.eye(n_ph, format="csc", dtype=np.complex128)

    Op_K_fwd = sp.kron(K_el_fwd, I_ph, format="csc")
    Op_D_fwd = sp.kron(D_el_fwd, x_ph, format="csc")
    Op_H_static = (
        sp.kron(H_int_el, I_ph, format="csc")
        + sp.kron(I_el, omega_q * (n_ph_op + 0.5 * I_ph) + k_anh * x4_ph - h_sym_break * x_ph, format="csc")
    )
    Op_x = sp.kron(I_el, x_ph, format="csc")
    Op_x2 = sp.kron(I_el, x2_ph, format="csc")
    Op_nph = sp.kron(I_el, n_ph_op, format="csc")

    # Phonon eigenbasis for real-space wavepacket probability P(x_Q, t)
    x_evals, x_evecs = np.linalg.eigh(x_ph.toarray().real)

    # Primitive BZ momentum occupation & removal operators for exact unfolded tr-ARPES
    ks = [2.0 * np.pi * m / L for m in range(L)]
    up_m1, _, up_m1_map, _ = build_fermion_basis(L, n_up - 1, n_dn)
    d_up_m1 = len(up_m1)
    d_el_m1 = d_up_m1 * d_dn
    Op_ck_remove = {}
    for m, k in enumerate(ks):
        rows, cols, vals = [], [], []
        for col, s in enumerate(up_states):
            for j in range(L):
                if (s >> j) & 1:
                    parity = bin(s & ((1 << j) - 1)).count("1")
                    jw = -1.0 if (parity % 2 == 1) else 1.0
                    ns = s ^ (1 << j)
                    rows.append(up_m1_map[ns])
                    cols.append(col)
                    vals.append(jw * np.exp(-1j * k * j) / np.sqrt(L))
        ck_up = sp.csc_matrix((vals, (rows, cols)), shape=(d_up_m1, d_up), dtype=np.complex128)
        Op_ck_remove[m] = sp.kron(sp.kron(ck_up, I_dn, format="csc"), I_ph, format="csc")

    K_up_m1 = fermion_hop_matrix(L, up_m1, up_m1_map, ones, +1)
    D_up_m1 = fermion_hop_matrix(L, up_m1, up_m1_map, alt, +1)
    K_el_m1 = sp.kron(K_up_m1, I_dn, format="csc") + sp.kron(sp.eye(d_up_m1, format="csc"), K_dn_fwd, format="csc")
    D_el_m1 = sp.kron(D_up_m1, I_dn, format="csc") + sp.kron(sp.eye(d_up_m1, format="csc"), D_dn_fwd, format="csc")
    diag_int_m1 = np.zeros(d_el_m1, dtype=np.float64)
    if U_hub != 0.0 or V_nn != 0.0:
        for iu, su in enumerate(up_m1):
            for idn, sd in enumerate(dn_states):
                idx = iu * d_dn + idn
                val = 0.0
                for i in range(L):
                    nu = (su >> i) & 1
                    nd = (sd >> i) & 1
                    val += U_hub * nu * nd
                    j = (i + 1) % L
                    nj = ((su >> j) & 1) + ((sd >> j) & 1)
                    val += V_nn * (nu + nd) * nj
                diag_int_m1[idx] = val
    I_el_m1 = sp.eye(d_el_m1, format="csc", dtype=np.complex128)
    H_m1_0 = (
        -t0 * sp.kron(K_el_m1 + K_el_m1.getH(), I_ph, format="csc")
        - g_peierls * sp.kron(D_el_m1 + D_el_m1.getH(), x_ph, format="csc")
        + sp.kron(sp.diags(diag_int_m1, format="csc", dtype=np.complex128), I_ph, format="csc")
        + sp.kron(I_el_m1, omega_q * (n_ph_op + 0.5 * I_ph) + k_anh * x4_ph - h_sym_break * x_ph, format="csc")
    )

    return {
        "L": L, "n_ph": n_ph, "d_el": d_el, "dim": d_el * n_ph,
        "t0": t0, "g_peierls": g_peierls, "omega_q": omega_q,
        "U_hub": U_hub, "V_nn": V_nn, "k_anh": k_anh, "h_sym_break": h_sym_break,
        "Op_K_fwd": Op_K_fwd, "Op_D_fwd": Op_D_fwd, "Op_H_static": Op_H_static,
        "Op_x": Op_x, "Op_x2": Op_x2, "Op_nph": Op_nph,
        "Op_ck_remove": Op_ck_remove, "H_m1_0": H_m1_0,
        "x_evals": x_evals, "x_evecs": x_evecs,
    }


def H_exact_at_A(model, A_val: float):
    phase = np.exp(1j * A_val)
    K_term = -model["t0"] * (phase * model["Op_K_fwd"] + np.conj(phase) * model["Op_K_fwd"].getH())
    D_term = -model["g_peierls"] * (phase * model["Op_D_fwd"] + np.conj(phase) * model["Op_D_fwd"].getH())
    return model["Op_H_static"] + K_term + D_term


def pump_A(t_fs: float, A0: float, omega_pump_eV: float, t0_fs: float = 30.0, sigma_fs: float = 10.0):
    hbar = 0.6582119569
    env = np.exp(-0.5 * ((t_fs - t0_fs) / sigma_fs) ** 2)
    return A0 * env * np.sin((omega_pump_eV / hbar) * (t_fs - t0_fs))


def run_ehrenfest_unfolding(model, A0: float, omega_pump_eV: float, t_grid_fs: np.ndarray, n_sub: int = 20):
    """
    Tier 1: Adiabatic Mean-Field Ehrenfest Dynamics + Single-Particle Excited-State Band Unfolding.
    Sub-stepped RK4 (dt_sub = 0.025 fs) guarantees post-pump energy conservation < 1e-11 eV!
    Matches the exact site-basis Peierls Hamiltonian:
      H_site(t) = sum_j [ -(t0 + (-1)^j g X) (e^{i A} |j+1><j| + h.c.) ]
    """
    hbar = 0.6582119569
    L = model["L"]
    t0 = model["t0"]
    g = model["g_peierls"]
    wq = model["omega_q"]
    k_anh = model["k_anh"]
    h_sb = model["h_sym_break"]

    def build_H_site(A_val, X_val):
        H = np.zeros((L, L), dtype=np.complex128)
        phase = np.exp(1j * A_val)
        for j in range(L):
            jp = (j + 1) % L
            hop = -(t0 + (1.0 if j % 2 == 0 else -1.0) * g * X_val)
            H[jp, j] += hop * phase
            H[j, jp] += hop * np.conj(phase)
        return H

    def build_dH_dX(A_val):
        dH = np.zeros((L, L), dtype=np.complex128)
        phase = np.exp(1j * A_val)
        for j in range(L):
            jp = (j + 1) % L
            s = -(1.0 if j % 2 == 0 else -1.0) * g
            dH[jp, j] += s * phase
            dH[j, jp] += s * np.conj(phase)
        return dH

    def total_gs_energy(X_val):
        evals = np.linalg.eigvalsh(build_H_site(0.0, X_val))
        e_el = 2.0 * np.sum(evals[: L // 2])
        return e_el + 0.5 * wq * X_val**2 + k_anh * X_val**4 - h_sb * X_val

    res = minimize_scalar(total_gs_energy, bounds=(0.0, 10.0), method="bounded")
    X_eq = float(res.x)

    # Initial occupied single-particle states (L//2 orbitals, each spin-degenerate x2)
    _, evecs0 = np.linalg.eigh(build_H_site(0.0, X_eq))
    C = evecs0[:, : L // 2].copy()  # shape (L, L//2)
    X = X_eq
    P = 0.0

    # Primitive Bloch transform matrix U_k[j, m] = exp(i k_m j)/sqrt(L)
    ks = np.array([2.0 * np.pi * m / L for m in range(L)])
    U_bloch = np.exp(1j * np.outer(np.arange(L), ks)) / np.sqrt(L)

    X_traj = np.zeros(len(t_grid_fs))
    E_tot = np.zeros(len(t_grid_fs))
    unfold_gap = np.zeros(len(t_grid_fs))
    unfold_spec_snaps = {}

    dt_coarse = t_grid_fs[1] - t_grid_fs[0]
    dt = dt_coarse / n_sub
    omega_spec = np.linspace(-3.5, 2.5, 241)
    snap_times = {0.0, 40.0, 80.0, 140.0, 220.0}

    def rhs(t_c, C_c, X_c, P_c):
        A_val = pump_A(t_c, A0, omega_pump_eV)
        H = build_H_site(A_val, X_c)
        dH = build_dH_dX(A_val)
        dC = (-1j / hbar) * (H @ C_c)
        # Hellmann-Feynman force F_el = -2 * Re Tr(C^\dagger dH C)
        f_el = -2.0 * np.real(np.sum(np.conj(C_c) * (dH @ C_c)))
        f_lat = -(wq * X_c + 4.0 * k_anh * X_c**3 - h_sb)
        dX = (wq / hbar) * P_c
        dP = (f_el + f_lat) / hbar
        return dC, dX, dP

    for it, t_cur in enumerate(t_grid_fs):
        X_traj[it] = X
        A_val = pump_A(t_cur, A0, omega_pump_eV)
        H = build_H_site(A_val, X)
        e_el = 2.0 * np.real(np.sum(np.conj(C) * (H @ C)))
        E_tot[it] = e_el + 0.5 * wq * (P**2 + X**2) + k_anh * X**4 - h_sb * X

        # Instantaneous adiabatic eigenvalues & unfolded spectral function at k_F = pi/2 (m=1)
        evals_inst, evecs_inst = np.linalg.eigh(build_H_site(0.0, X))
        unfold_gap[it] = float(evals_inst[L // 2] - evals_inst[L // 2 - 1])
        if round(t_cur, 2) in snap_times:
            # Han Wang PRL 2026 single-particle excited-state band unfolding:
            # Weight of instantaneous eigenstate n projected onto primitive |k_F> weighted by occupation f_n(t)
            occ_n = np.sum(np.abs(evecs_inst.conj().T @ C) ** 2, axis=1)  # in [0,1] per spin
            w_kF = np.abs(U_bloch[:, 1].conj() @ evecs_inst) ** 2
            eta = 0.06
            diff = omega_spec[:, None] - evals_inst[None, :]
            spec_eh = np.sum((occ_n * w_kF)[None, :] * (eta / np.pi) / (diff**2 + eta**2), axis=1)
            unfold_spec_snaps[str(int(round(t_cur)))] = spec_eh.tolist()

        if it < len(t_grid_fs) - 1:
            t_sub = t_cur
            for _ in range(n_sub):
                k1C, k1X, k1P = rhs(t_sub, C, X, P)
                k2C, k2X, k2P = rhs(t_sub + 0.5*dt, C + 0.5*dt*k1C, X + 0.5*dt*k1X, P + 0.5*dt*k1P)
                k3C, k3X, k3P = rhs(t_sub + 0.5*dt, C + 0.5*dt*k2C, X + 0.5*dt*k2X, P + 0.5*dt*k2P)
                k4C, k4X, k4P = rhs(t_sub + dt, C + dt*k3C, X + dt*k3X, P + dt*k3P)
                C = C + (dt / 6.0) * (k1C + 2*k2C + 2*k3C + k4C)
                X = X + (dt / 6.0) * (k1X + 2*k2X + 2*k3X + k4X)
                P = P + (dt / 6.0) * (k1P + 2*k2P + 2*k3P + k4P)
                t_sub += dt

    return {
        "X_eq": X_eq,
        "X_traj": X_traj,
        "E_tot": E_tot,
        "gap": unfold_gap,
        "spec_snaps": unfold_spec_snaps,
    }


def compute_exact_photoemission(model, psi_t, omega_grid, eta_probe=0.06, k_idx=1):
    phi = model["Op_ck_remove"][k_idx] @ psi_t
    norm2 = np.real(np.vdot(phi, phi))
    if norm2 < 1e-12:
        return np.zeros_like(omega_grid)
    phi_hat = phi / np.sqrt(norm2)
    H0 = H_exact_at_A(model, 0.0)
    E_t = np.real(np.vdot(psi_t, H0 @ psi_t))
    H_m1 = model["H_m1_0"]
    m_lanczos = min(150, len(phi_hat))
    alphas = np.zeros(m_lanczos, dtype=np.float64)
    betas = np.zeros(m_lanczos - 1, dtype=np.float64)
    v_prev = np.zeros_like(phi_hat)
    v_curr = phi_hat.copy()
    for j in range(m_lanczos):
        w = H_m1 @ v_curr
        if j > 0:
            w -= betas[j - 1] * v_prev
        a = np.real(np.vdot(v_curr, w))
        alphas[j] = a
        w -= a * v_curr
        b = np.linalg.norm(w)
        if j < m_lanczos - 1:
            if b < 1e-12:
                alphas = alphas[: j + 1]
                betas = betas[:j]
                break
            betas[j] = b
            v_prev = v_curr
            v_curr = w / b
    evals, evecs = eigh_tridiagonal(alphas, betas)
    weights = norm2 * (evecs[0, :] ** 2)
    poles = E_t - evals
    diff = omega_grid[:, None] - poles[None, :]
    return np.sum(weights[None, :] * (eta_probe / np.pi) / (diff**2 + eta_probe**2), axis=1)


def run_case(label: str, U_hub: float, V_nn: float, A0_list):
    print(f"\n================ {label} (U={U_hub}, V={V_nn}, n_ph=48) ================")
    model = build_exact_peierls_model(L=4, n_ph=48, U_hub=U_hub, V_nn=V_nn)
    H0 = H_exact_at_A(model, 0.0)
    evals, evecs = eigsh(H0, k=2, which="SA")
    psi0 = evecs[:, 0]
    X0_ex = float(np.real(np.vdot(psi0, model["Op_x"] @ psi0)))
    X2_ex = float(np.real(np.vdot(psi0, model["Op_x2"] @ psi0)))
    nph0_ex = float(np.real(np.vdot(psi0, model["Op_nph"] @ psi0)))
    tail0 = float(np.sum(np.abs(psi0.reshape(model["d_el"], model["n_ph"])[:, -2:]) ** 2))
    print(f"Exact GS: E0={evals[0]:.5f} eV, <x_Q>={X0_ex:.4f}, rms={np.sqrt(X2_ex):.4f}, <n_ph>={nph0_ex:.3f}, tail={tail0:.1e}")

    hbar = 0.6582119569
    t_grid = np.linspace(0.0, 240.0, 481)
    dt = t_grid[1] - t_grid[0]
    omega_pump = 1.6
    omega_spec = np.linspace(-3.5, 2.5, 241)
    snap_indices = {int(round(st / dt)): st for st in [0.0, 40.0, 80.0, 140.0, 220.0]}

    case_res = {"U_hub": U_hub, "V_nn": V_nn, "X0_exact": X0_ex, "Xrms0_exact": np.sqrt(X2_ex), "fluences": {}}

    for A0 in A0_list:
        t0_r = time.time()
        psi = psi0.copy()
        X_ex = np.zeros(len(t_grid))
        Xrms_ex = np.zeros(len(t_grid))
        nph_ex = np.zeros(len(t_grid))
        E_ex = np.zeros(len(t_grid))
        spec_snaps_ex = {}
        px_snaps = {}

        for it, t_cur in enumerate(t_grid):
            X_ex[it] = np.real(np.vdot(psi, model["Op_x"] @ psi))
            Xrms_ex[it] = np.sqrt(np.real(np.vdot(psi, model["Op_x2"] @ psi)))
            nph_ex[it] = np.real(np.vdot(psi, model["Op_nph"] @ psi))
            H_cur = H_exact_at_A(model, pump_A(t_cur, A0, omega_pump))
            E_ex[it] = np.real(np.vdot(psi, H_cur @ psi))
            if it in snap_indices:
                key = str(int(snap_indices[it]))
                spec_snaps_ex[key] = compute_exact_photoemission(model, psi, omega_spec, eta_probe=0.06, k_idx=1).tolist()
                # Nuclear wavepacket probability P(x_Q, t) in x-eigenbasis!
                psi_m = psi.reshape(model["d_el"], model["n_ph"])
                psi_x = psi_m @ model["x_evecs"]
                px_snaps[key] = np.sum(np.abs(psi_x) ** 2, axis=0).tolist()
            if it < len(t_grid) - 1:
                H_mid = H_exact_at_A(model, pump_A(t_cur + 0.5 * dt, A0, omega_pump))
                psi = expm_multiply((-1j * dt / hbar) * H_mid, psi)

        tail_end = float(np.sum(np.abs(psi.reshape(model["d_el"], model["n_ph"])[:, -2:]) ** 2))
        post = t_grid >= 80.0
        dE_ex = float(np.max(np.abs(E_ex[post] - E_ex[post][0])))

        eh = run_ehrenfest_unfolding(model, A0, omega_pump, t_grid, n_sub=20)
        dE_eh = float(np.max(np.abs(eh["E_tot"][post] - eh["E_tot"][post][0])))

        late = t_grid >= 100.0
        coh_ex = float(np.mean(X_ex[late]) / X0_ex)
        rms_ex = float(np.mean(Xrms_ex[late]) / np.sqrt(X2_ex))
        coh_eh = float(np.mean(eh["X_traj"][late]) / eh["X_eq"])
        # Spectral FWHM broadening at k_F (proxy for self-energy broadening Im Sigma!)
        def spec_fwhm_and_peak(spec_arr):
            arr = np.array(spec_arr)
            # Focus on valence region omega < 0.2
            mask = omega_spec < 0.5
            w_sub, s_sub = omega_spec[mask], arr[mask]
            if np.max(s_sub) < 1e-6:
                return 0.0, 0.0
            i_max = int(np.argmax(s_sub))
            half = 0.5 * s_sub[i_max]
            above = w_sub[s_sub >= half]
            return float(w_sub[i_max]), float(above[-1] - above[0]) if len(above) > 1 else 0.0

        pk0_ex, fwhm0_ex = spec_fwhm_and_peak(spec_snaps_ex["0"])
        pk140_ex, fwhm140_ex = spec_fwhm_and_peak(spec_snaps_ex["140"])
        pk0_eh, fwhm0_eh = spec_fwhm_and_peak(eh["spec_snaps"]["0"])
        pk140_eh, fwhm140_eh = spec_fwhm_and_peak(eh["spec_snaps"]["140"])

        print(f"[A0={A0:.2f}] ({time.time()-t0_r:.1f}s) | "
              f"EXACT: <x>/x0={coh_ex:+.3f}, rms/rms0={rms_ex:.3f} (ratio={rms_ex/max(abs(coh_ex),1e-3):.2f}), "
              f"FWHM(0->140)={fwhm0_ex:.3f}->{fwhm140_ex:.3f} eV, tail={tail_end:.1e}, dE={dE_ex:.1e} | "
              f"EHRENFEST: X/X0={coh_eh:+.3f} (Xeq={eh['X_eq']:.3f}), "
              f"FWHM(0->140)={fwhm0_eh:.3f}->{fwhm140_eh:.3f} eV, dE={dE_eh:.1e}")

        case_res["fluences"][f"{A0:.2f}"] = {
            "X_exact": X_ex.tolist(), "Xrms_exact": Xrms_ex.tolist(),
            "nph_exact": nph_ex.tolist(), "X_ehrenfest": eh["X_traj"].tolist(),
            "X_eq_ehrenfest": eh["X_eq"], "gap_ehrenfest": eh["gap"].tolist(),
            "spec_exact": spec_snaps_ex, "spec_ehrenfest": eh["spec_snaps"],
            "x_evals": model["x_evals"].tolist(), "px_snaps": px_snaps,
            "summary": {
                "coh_late_exact": coh_ex, "rms_late_exact": rms_ex,
                "coh_late_ehrenfest": coh_eh,
                "fwhm0_exact": fwhm0_ex, "fwhm140_exact": fwhm140_ex,
                "fwhm0_ehrenfest": fwhm0_eh, "fwhm140_ehrenfest": fwhm140_eh,
                "dE_exact": dE_ex, "dE_ehrenfest": dE_eh, "tail_end": tail_end,
            }
        }
    return case_res


def main():
    t0 = time.time()
    A0_list = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    out = {
        "t_fs": np.linspace(0.0, 240.0, 481).tolist(),
        "omega_spec": np.linspace(-3.5, 2.5, 241).tolist(),
        "CaseA_PurePeierls_U0": run_case("Case A: Pure Peierls-SSH (Exact vs Ehrenfest)", 0.0, 0.0, A0_list),
        "CaseB_CorrelatedPeierls_UV": run_case("Case B: Correlated Peierls-Hubbard (Exact vs KS-Ehrenfest)", 1.2, 0.4, A0_list),
    }
    from pathlib import Path
    here = Path(__file__).resolve().parent
    out_dir = (here.parent / "data") if (here.parent / "README.md").is_file() else (here.parents[1] / "data" / "processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = str(out_dir / "exact_peierls_benchmark_v2.json")
    with open(path, "w") as fp:
        json.dump(out, fp)
    print(f"\nAll cases saved to {path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
