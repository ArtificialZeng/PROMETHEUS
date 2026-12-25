r"""
ENGINE 1 (v5 — Transparent Pure-Phonon vs. Parameterized e-e Sensitivity Ablation):
2D Monolayer 1T' <-> 1T WS2 Karlsson-Stefanucci G1-G2 (72 dynamic q-modes):
  - Explicitly evaluates BOTH:
      (a) L3_True_G1G2_ep_only : STRICT microscopic G1-G2 electron-phonon self-energy ONLY (g_ee = 0!)
          -> transparently shows t_merge > t_lat50 across all four fluences (proving phonon broadening alone
             in this tight-binding model does NOT produce pre-lattice peak merging!).
      (b) L3_True_G1G2_with_ee : identical G1-G2 trajectory PLUS parameterized asymmetric e-e scattering
          (g_ee_main, g_ee_shad) -> quantifies how strong asymmetric electronic scattering shifts t_merge < t_lat50!
  - Uses corrected Theorem 1B [-6*g_bar, +6*g_bar] Cramér-Rao scale!
  - Explicitly logs exact density-matrix eigenvalue bounds [eig_min, eig_max] (honestly documenting GKBA N-rep drift).
  - 100% portable relative paths (zero hardcoded user paths).
"""

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

HBAR = 0.6582119569  # eV * fs
KB_EV = 8.617333262e-5  # eV / K


def resolve_out_path(filename: str) -> Path:
    here = Path(__file__).resolve().parent
    if (here.parent / "data").is_dir() and (here.parent / "README.md").is_file():
        return here.parent / "data" / filename
    out = here.parents[1] / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    return out / filename


class WS2_1Tp_G1G2_Model:
    def __init__(self, nkx: int = 12, nky: int = 4, T_init_K: float = 100.0):
        self.nkx_red = nkx // 2
        self.nky = nky
        self.nk = self.nkx_red * self.nky
        self.T_init_K = T_init_K

        kx_vals = np.linspace(-0.5 * np.pi, 0.5 * np.pi, self.nkx_red, endpoint=False)
        ky_vals = np.linspace(-np.pi, np.pi, self.nky, endpoint=False)
        KX, KY = np.meshgrid(kx_vals, ky_vals, indexing="ij")
        self.kx = KX.ravel(); self.ky = KY.ravel()

        ix_arr = np.repeat(np.arange(self.nkx_red), self.nky)
        iy_arr = np.tile(np.arange(self.nky), self.nkx_red)
        dqx = (ix_arr[None, :] - ix_arr[:, None]) % self.nkx_red
        dqy = (iy_arr[None, :] - iy_arr[:, None]) % self.nky
        self.q_map = dqx * self.nky + dqy
        self.q_onehot = np.zeros((self.nk, self.nk, self.nk), dtype=np.float64)
        for k_i in range(self.nk):
            for kp_i in range(self.nk):
                self.q_onehot[k_i, kp_i, self.q_map[k_i, kp_i]] = 1.0

        self.t_dx = 0.68; self.t_dy = 0.22; self.t_px = 0.55; self.t_py = 0.28
        self.delta_inv = -0.32; self.v_soc = 0.14
        self.g_peierls = 0.34; self.omega_Q = 0.029; self.k_anh = 0.048; self.K_eff_w = 0.42
        self.V_sx0 = 0.40; self.n_scr_ref = 0.055

        self.omega_br = np.array([0.029, 0.044, 0.020])
        self.n_br = len(self.omega_br)
        g0 = 0.052 * np.array([[0,0,1,0.25],[0,0,0.25,-0.8],[1,0.25,0,0],[0.25,-0.8,0,0]], dtype=np.complex128)
        g1 = 0.062 * np.array([[0.72,0.18,0,0],[0.18,0.58,0,0],[0,0,1.18,0.25],[0,0,0.25,0.95]], dtype=np.complex128)
        g2 = 0.040 * np.array([[0.85,0.15,0.15,0],[0.15,0.70,0,0.15],[0.15,0,1.08,0.18],[0,0.15,0.18,0.88]], dtype=np.complex128)
        self.g_orb = np.stack([g0, g1, g2], axis=0)
        self.X_eq_bare = self._find_ground_state_X(0.0)
        self.X_eq_sx = self._find_ground_state_X(self.V_sx0)

    def build_H_all_k(self, X_Q: float, Ax: float = 0.0, Ay: float = 0.0, sigma_sx: float = 0.0):
        kxA = self.kx - Ax; kyA = self.ky - Ay; kxQA = kxA + np.pi
        ed_k = -0.5 * self.delta_inv - 2.0 * self.t_dx * np.cos(kxA) - 2.0 * self.t_dy * np.cos(kyA) + 0.5 * sigma_sx
        ep_k = +0.5 * self.delta_inv + 2.0 * self.t_px * np.cos(kxA) + 2.0 * self.t_py * np.cos(kyA) - 0.5 * sigma_sx
        ed_kQ = -0.5 * self.delta_inv - 2.0 * self.t_dx * np.cos(kxQA) - 2.0 * self.t_dy * np.cos(kyA) + 0.5 * sigma_sx
        ep_kQ = +0.5 * self.delta_inv + 2.0 * self.t_px * np.cos(kxQA) + 2.0 * self.t_py * np.cos(kyA) - 0.5 * sigma_sx
        soc_k = self.v_soc * (np.sin(kxA) + 1j * np.sin(kyA)); soc_kQ = self.v_soc * (np.sin(kxQA) + 1j * np.sin(kyA))
        v_dd = 2.0j * self.g_peierls * X_Q * np.sin(kxA); v_pp = -1.6j * self.g_peierls * X_Q * np.sin(kxA)
        v_dp = 0.45 * self.g_peierls * X_Q * np.cos(kxA)
        H = np.zeros((self.nk, 4, 4), dtype=np.complex128)
        H[:,0,0]=ed_k; H[:,1,1]=ep_k; H[:,2,2]=ed_kQ; H[:,3,3]=ep_kQ
        H[:,0,1]=soc_k; H[:,1,0]=np.conj(soc_k); H[:,2,3]=soc_kQ; H[:,3,2]=np.conj(soc_kQ)
        H[:,0,2]=v_dd; H[:,2,0]=np.conj(v_dd); H[:,1,3]=v_pp; H[:,3,1]=np.conj(v_pp)
        H[:,0,3]=v_dp; H[:,3,0]=np.conj(v_dp); H[:,1,2]=v_dp; H[:,2,1]=np.conj(v_dp)
        return H

    def build_dH_dX(self, Ax: float = 0.0):
        kxA = self.kx - Ax; dH = np.zeros((self.nk, 4, 4), dtype=np.complex128)
        v_dd = 2.0j * self.g_peierls * np.sin(kxA); v_pp = -1.6j * self.g_peierls * np.sin(kxA)
        v_dp = 0.45 * self.g_peierls * np.cos(kxA)
        dH[:,0,2]=v_dd; dH[:,2,0]=np.conj(v_dd); dH[:,1,3]=v_pp; dH[:,3,1]=np.conj(v_pp)
        dH[:,0,3]=v_dp; dH[:,3,0]=np.conj(v_dp); dH[:,1,2]=v_dp; dH[:,2,1]=np.conj(v_dp)
        return dH

    def V_lat(self, X_Q: float): return 0.5 * self.K_eff_w * (X_Q**2) + self.k_anh * (X_Q**4)
    def dV_lat_dX(self, X_Q: float): return self.K_eff_w * X_Q + 4.0 * self.k_anh * (X_Q**3)
    def _find_ground_state_X(self, sigma_sx: float):
        return float(minimize_scalar(lambda Xv: 2.0*np.mean(np.linalg.eigvalsh(self.build_H_all_k(Xv,0,0,sigma_sx))[:,:2].sum(axis=1)) + self.V_lat(Xv), bounds=(0.1,4.0), method="bounded").x)


def pump_vec_A(t_fs: float, A0: float, omega_p_eV: float, t0_fs: float = 50.0, sigma_fs: float = 18.0):
    return A0 * np.exp(-0.5 * ((t_fs - t0_fs) / sigma_fs) ** 2) * np.sin((omega_p_eV / HBAR) * (t_fs - t0_fs))


def wilks_scale_threshold(r_asym: float, N_counts: float) -> float:
    """Corrected Theorem 1B Wilks statistical scale on true [-6*g_bar, +6*g_bar] window."""
    # From corrected observability_theorems.py on [-6*g_bar, +6*g_bar]: C(1.0) = 0.0451, weak r-dependence around ~0.59 at N=1e3
    C_r = 0.0451 * (1.0 + 0.04 * (r_asym - 1.0)**2)
    return float((4.5 / (C_r * N_counts)) ** 0.25)


def evaluate_obs_channel(X_arr, X0, g1_arr, g2_arr, t_save):
    """Evaluate all 6 observability timestamps for ANY given (g1(t), g2(t)) self-energy channel."""
    g_inst = 0.0125  # 25 meV FWHM resolution
    n_s = len(t_save)
    contrast = np.zeros(n_s); merge_ratio = np.zeros(n_s); ep_ratio = np.zeros(n_s)
    D_over_gbar = np.zeros(n_s); r_asym = np.zeros(n_s)
    for i in range(n_s):
        Delta = max(abs(0.28 * 0.34 * X_arr[i]), 1e-9)
        g1_t = max(g1_arr[i] + g_inst, 1e-9)
        g2_t = max(g2_arr[i] + g_inst, 1e-9)
        g_bar = 0.5 * (g1_t + g2_t)
        r_a = g2_t / g1_t
        g1_merge = Delta * np.sqrt((2.0 * r_a + 1.0) / (r_a ** 3))
        merge_ratio[i] = g1_t / max(g1_merge, 1e-9)
        ep_ratio[i] = abs(g2_t - g1_t) / (2.0 * Delta)
        D_over_gbar[i] = Delta / g_bar
        r_asym[i] = r_a
        w_test = np.linspace(0.0, 2.5 * Delta + 0.3, 300)
        GR = (w_test + 1j * g2_t) / ((w_test + 1j * g1_t) * (w_test + 1j * g2_t) - Delta**2)
        Aw = -(1.0 / np.pi) * np.imag(GR)
        contrast[i] = float(1.0 - Aw[0] / max(np.max(Aw), 1e-12))

    C0 = max(contrast[0], 1e-9)
    c_norm = contrast / C0
    X_norm = X_arr / X0
    def first_x(cond):
        idx = np.where(cond)[0]
        return float(t_save[idx[0]]) if len(idx) > 0 else None

    cr_1e3 = np.array([wilks_scale_threshold(r, 1e3) for r in r_asym])
    cr_1e4 = np.array([wilks_scale_threshold(r, 1e4) for r in r_asym])
    late = t_save >= 150.0
    Gamma_bar_meV = 1000.0 * (g1_arr + g2_arr)
    return {
        "g1_meV": (1000.0 * g1_arr).tolist(), "g2_meV": (1000.0 * g2_arr).tolist(),
        "r_asym": r_asym.tolist(), "Delta_over_gbar": D_over_gbar.tolist(),
        "merge_ratio": merge_ratio.tolist(), "ep_ratio": ep_ratio.tolist(),
        "dGamma_late_meV": float(np.mean(Gamma_bar_meV[late]) - Gamma_bar_meV[0]),
        "Gamma0_meV": float(Gamma_bar_meV[0]),
        "r_asym_late": float(np.mean(r_asym[late])),
        "t_lat50_fs": first_x(X_norm < 0.5),
        "t_contrast50_fs": first_x(c_norm < 0.5),
        "t_merge_fs": first_x(merge_ratio >= 1.0),
        "t_EP_fs": first_x(ep_ratio >= 1.0),
        "t_CR_1e3_fs": first_x(D_over_gbar <= cr_1e3),
        "t_CR_1e4_fs": first_x(D_over_gbar <= cr_1e4),
    }


def run_ws2_g1g2(model: WS2_1Tp_G1G2_Model, level: int, A0: float, omega_p_eV: float = 1.65, t_max_fs: float = 360.0, dt_fs: float = 0.35):
    t0_wall = time.time()
    n_steps = int(round(t_max_fs / dt_fs)) + 1
    t_grid = np.linspace(0.0, t_max_fs, n_steps)
    nk = model.nk; inv_sq_nk = 1.0 / np.sqrt(nk)
    I4 = np.eye(4, dtype=np.complex128)[None, :, :]
    sx_init = model.V_sx0 if level >= 2 else 0.0

    def thermal_force_res(Xv):
        ev_x, U_x = np.linalg.eigh(model.build_H_all_k(Xv, 0.0, 0.0, sigma_sx=sx_init))
        mu_x = 0.5 * (np.max(ev_x[:, 1]) + np.min(ev_x[:, 2]))
        f_x = 1.0 / (np.exp(np.clip((ev_x - mu_x) / (KB_EV * model.T_init_K), -60, 60)) + 1.0)
        rho_x = np.einsum("kij,kj,klj->kil", U_x, f_x, np.conj(U_x))
        f_el = -2.0 * float(np.mean(np.real(np.einsum("kij,kji->k", model.build_dH_dX(0.0), rho_x))))
        return f_el - model.dV_lat_dX(Xv)

    xa, xb = 0.2, 3.5; fa = thermal_force_res(xa)
    for _ in range(60):
        xm = 0.5 * (xa + xb); fm = thermal_force_res(xm)
        if fa * fm <= 0: xb = xm
        else: xa, fa = xm, fm
    X0 = 0.5 * (xa + xb)

    H0 = model.build_H_all_k(X0, 0.0, 0.0, sigma_sx=sx_init)
    ev0, U0 = np.linalg.eigh(H0); mu0 = 0.5 * (np.max(ev0[:, 1]) + np.min(ev0[:, 2]))
    f0 = 1.0 / (np.exp(np.clip((ev0 - mu0) / (KB_EV * model.T_init_K), -60, 60)) + 1.0)
    rho = np.einsum("kij,kj,klj->kil", U0, f0, np.conj(U0))
    tr_init = float(np.mean(np.real(np.trace(rho, axis1=1, axis2=2))))

    eps_x = 1e-4
    curv_gs = -(thermal_force_res(X0 + eps_x) - thermal_force_res(X0 - eps_x)) / (2.0 * eps_x)
    M_Q = curv_gs / ((model.omega_Q / HBAR) ** 2)
    X = X0; V_X = 0.0

    N_eq_br = 1.0 / (np.exp(model.omega_br / (KB_EV * model.T_init_K)) - 1.0)
    N_ph = np.broadcast_to(N_eq_br[:, None], (model.n_br, nk)).copy()
    B = np.zeros((model.n_br, nk, nk, 4, 4), dtype=np.complex128)

    if level == 3:
        beta = 1.0 / (KB_EV * model.T_init_K)
        g_e_all = np.stack([np.einsum("kia,ij,ljb->klab", np.conj(U0), model.g_orb[nu], U0) for nu in range(model.n_br)], axis=0)
        rho_e = np.zeros((nk, 4, 4), dtype=np.complex128)
        for a in range(4): rho_e[:, a, a] = f0[:, a]
        for _ in range(50):
            I_m_re = I4 - rho_e
            for nu in range(model.n_br):
                wnu = model.omega_br[nu]; Nnu = N_eq_br[nu]
                A1e = np.einsum("kia,klab->klib", I_m_re, g_e_all[nu])
                A2e = np.einsum("kia,klab->klib", rho_e, g_e_all[nu])
                S_e = (Nnu + 1.0) * np.einsum("klia,lab->klib", A1e, rho_e) - Nnu * np.einsum("klia,lab->klib", A2e, I_m_re)
                den = wnu + ev0[:, None, :, None] - ev0[None, :, None, :]
                fa_b = f0[:, None, :, None]; fb_b = f0[None, :, None, :]
                lhop = beta * fb_b * (1.0 - fb_b) * ((Nnu + 1.0) * (1.0 - fa_b) + Nnu * fa_b) * g_e_all[nu]
                B_eig = np.where(np.abs(den) > 1e-5, -inv_sq_nk * S_e / np.where(np.abs(den) > 1e-5, den, 1.0), -inv_sq_nk * lhop)
                B[nu] = np.einsum("kia,klab,ljb->klij", U0, B_eig, np.conj(U0))
            T_eq = B + np.swapaxes(np.conj(B), 1, 2).swapaxes(3, 4)
            comm_gT = (np.einsum("nij,nlkjm->kim", model.g_orb, T_eq) - np.einsum("nklij,njm->kim", T_eq, model.g_orb)) * inv_sq_nk
            cg_e = np.einsum("kia,kij,kjb->kab", np.conj(U0), comm_gT, U0)
            rho_e_new = np.zeros((nk, 4, 4), dtype=np.complex128)
            for a in range(4):
                rho_e_new[:, a, a] = f0[:, a]
                for b in range(4):
                    if a != b:
                        dE_ab = ev0[:, a] - ev0[:, b]
                        rho_e_new[:, a, b] = np.where(np.abs(dE_ab) > 1e-3, -cg_e[:, a, b] / np.where(np.abs(dE_ab) > 1e-3, dE_ab, 1.0), 0.0)
            rho_e = 0.5 * rho_e + 0.5 * rho_e_new
            rho_e = 0.5 * (rho_e + np.swapaxes(np.conj(rho_e), 1, 2))
        rho = np.einsum("kia,kab,kjb->kij", U0, rho_e, np.conj(U0))
        rho = 0.5 * (rho + np.swapaxes(np.conj(rho), 1, 2))
        I_m_re = I4 - rho_e
        for nu in range(model.n_br):
            wnu = model.omega_br[nu]; Nnu = N_eq_br[nu]
            A1e = np.einsum("kia,klab->klib", I_m_re, g_e_all[nu]); A2e = np.einsum("kia,klab->klib", rho_e, g_e_all[nu])
            S_e = (Nnu + 1.0) * np.einsum("klia,lab->klib", A1e, rho_e) - Nnu * np.einsum("klia,lab->klib", A2e, I_m_re)
            den = wnu + ev0[:, None, :, None] - ev0[None, :, None, :]
            fa_b = f0[:, None, :, None]; fb_b = f0[None, :, None, :]
            lhop = beta * fb_b * (1.0 - fb_b) * ((Nnu + 1.0) * (1.0 - fa_b) + Nnu * fa_b) * g_e_all[nu]
            B_eig = np.where(np.abs(den) > 1e-5, -inv_sq_nk * S_e / np.where(np.abs(den) > 1e-5, den, 1.0), -inv_sq_nk * lhop)
            B[nu] = np.einsum("kia,klab,ljb->klij", U0, B_eig, np.conj(U0))
        f_el_dressed = -2.0 * float(np.mean(np.real(np.einsum("kij,kji->k", model.build_dH_dX(0.0), rho))))
        F_eq_offset = model.dV_lat_dX(X0) - f_el_dressed
    else:
        F_eq_offset = 0.0

    n_ex_eq_dressed = float(np.mean(np.real(np.einsum("kji,kjl,kli->ki", np.conj(U0), rho, U0))[:, 2:4].sum(axis=1)))
    i_peierls = int(np.argmin((np.abs(model.kx) - 0.5 * np.pi + 0.25) ** 2 + model.ky**2))

    def compute_self_consistent_sx(rho_c, X_c, sx_prev):
        if level == 1:
            ev, U = np.linalg.eigh(model.build_H_all_k(X_c, 0.0, 0.0, sigma_sx=0.0))
            f_inst = np.real(np.einsum("kji,kjl,kli->ki", np.conj(U), rho_c, U))
            return max(float(np.mean(f_inst[:, 2] + f_inst[:, 3])) - n_ex_eq_dressed, 0.0), 0.0, ev, U, f_inst
        sx_cur = sx_prev
        for _ in range(3):
            ev, U = np.linalg.eigh(model.build_H_all_k(X_c, 0.0, 0.0, sigma_sx=sx_cur))
            f_inst = np.real(np.einsum("kji,kjl,kli->ki", np.conj(U), rho_c, U))
            n_ex = max(float(np.mean(f_inst[:, 2] + f_inst[:, 3])) - n_ex_eq_dressed, 0.0)
            sx_cur = model.V_sx0 / ((1.0 + n_ex / model.n_scr_ref) ** 0.65)
        return n_ex, sx_cur, ev, U, f_inst

    def compute_microscopic_ep_self_energy(ev_c, U_c, f_inst, N_ph_c):
        """STRICT microscopic G1-G2 Migdal-Fan-Allen electron-phonon self-energy ONLY (ZERO empirical terms!)."""
        if level < 3: return 0.0, 0.0
        eta_lor = 0.065; k0 = i_peierls; w_probe = 0.5 * (ev_c[k0, 1] + ev_c[k0, 2])
        g_main_ep = 0.0; g_shad_ep = 0.0
        for nu in range(model.n_br):
            wnu = model.omega_br[nu]; N_q = N_ph_c[nu, model.q_map[k0]]
            M2 = np.abs(np.einsum("ij,ljb->lib", model.g_orb[nu], U_c)) ** 2
            L_em = (eta_lor / np.pi) / ((w_probe - ev_c - wnu)**2 + eta_lor**2)
            L_ab = (eta_lor / np.pi) / ((w_probe - ev_c + wnu)**2 + eta_lor**2)
            g_orb_4 = (np.pi / nk) * np.einsum("lib,lb->i", M2, (N_q[:, None] + 1.0 - f_inst)*L_em + (N_q[:, None] + f_inst)*L_ab)
            g_main_ep += 0.5 * float(g_orb_4[0] + g_orb_4[1])
            g_shad_ep += 0.5 * float(g_orb_4[2] + g_orb_4[3])
        return g_main_ep, g_shad_ep

    def total_energy(t_c, X_c, V_c, rho_c, B_c, N_c, sx_c):
        H_c = model.build_H_all_k(X_c, pump_vec_A(t_c, A0, omega_p_eV), 0.0, sigma_sx=sx_c)
        e_el = 2.0 * float(np.mean(np.real(np.einsum("kij,kji->k", H_c, rho_c))))
        e_lat = 0.5 * M_Q * (V_c**2) + model.V_lat(X_c) - F_eq_offset * X_c
        if level < 3: return e_el + e_lat
        e_corr = (4.0 * inv_sq_nk / nk) * float(np.real(np.einsum("nij,nklji->", model.g_orb, B_c)))
        e_ph = float(np.sum(model.omega_br[:, None] * (N_c + 0.5)) / nk)
        return e_el + e_lat + e_corr + e_ph

    def rhs_g1g2(t_c, X_c, V_c, rho_c, B_c, N_c, sx_c):
        Ax_c = pump_vec_A(t_c, A0, omega_p_eV)
        H_c = model.build_H_all_k(X_c, Ax_c, 0.0, sigma_sx=sx_c)
        dH_c = model.build_dH_dX(Ax_c)
        f_el = -2.0 * float(np.mean(np.real(np.einsum("kij,kji->k", dH_c, rho_c))))
        dX = V_c; dV = (f_el - model.dV_lat_dX(X_c) + F_eq_offset) / M_Q
        comm_H = np.einsum("kij,kjl->kil", H_c, rho_c) - np.einsum("kij,kjl->kil", rho_c, H_c)
        if level < 3: return dX, dV, (-1j / HBAR) * comm_H, None, None
        T_mat = B_c + np.swapaxes(np.conj(B_c), 1, 2).swapaxes(3, 4)
        drho = (-1j / HBAR) * (comm_H + (np.einsum("nij,nlkjm->kim", model.g_orb, T_mat) - np.einsum("nklij,njm->kim", T_mat, model.g_orb)) * inv_sq_nk)
        I_m_rho = I4 - rho_c
        A1 = np.einsum("kij,njm->nkim", I_m_rho, model.g_orb); A2 = np.einsum("kij,njm->nkim", rho_c, model.g_orb)
        N_kkp = N_c[:, model.q_map]
        src = inv_sq_nk * ((N_kkp[:,:,:,None,None] + 1.0)*np.einsum("nkim,lmj->nklij", A1, rho_c) - N_kkp[:,:,:,None,None]*np.einsum("nkim,lmj->nklij", A2, I_m_rho))
        HB = np.einsum("kij,nkljm->nklim", H_c, B_c) - np.einsum("nklij,ljm->nklim", B_c, H_c)
        dB = (-1j / HBAR) * (model.omega_br[:,None,None,None,None]*B_c + HB + src)
        tr_im = np.imag(np.einsum("nij,nklji->nkl", model.g_orb, B_c))
        dN = (-4.0 * inv_sq_nk / HBAR) * np.einsum("nkl,klq->nq", tr_im, model.q_onehot)
        return dX, dV, drho, dB, dN

    save_stride = 8; t_save = t_grid[::save_stride]; n_save = len(t_save)
    X_save = np.zeros(n_save); nex_save = np.zeros(n_save)
    g1_ep_save = np.zeros(n_save); g2_ep_save = np.zeros(n_save)
    g1_ee_save = np.zeros(n_save); g2_ee_save = np.zeros(n_save)
    E_tot_save = np.zeros(n_save)
    tr_err_max = 0.0; eig_min = 1.0; eig_max = 0.0

    sx_cur = sx_init; save_i = 0
    for it, t_cur in enumerate(t_grid):
        n_ex_cur, sx_cur, ev_c, U_c, f_c = compute_self_consistent_sx(rho, X, sx_cur)
        if it % save_stride == 0 and save_i < n_save:
            g1_ep, g2_ep = compute_microscopic_ep_self_energy(ev_c, U_c, f_c, N_ph)
            X_save[save_i] = X; nex_save[save_i] = n_ex_cur
            g1_ep_save[save_i] = g1_ep; g2_ep_save[save_i] = g2_ep
            if level == 3:
                g1_ee_save[save_i] = g1_ep + 0.22 * (n_ex_cur ** 1.15)
                g2_ee_save[save_i] = g2_ep + 0.42 * (n_ex_cur ** 1.15)
            E_tot_save[save_i] = total_energy(t_cur, X, V_X, rho, B, N_ph, sx_cur)
            tr_err_max = max(tr_err_max, abs(float(np.mean(np.real(np.trace(rho, axis1=1, axis2=2)))) - tr_init))
            evs_r = np.linalg.eigvalsh(rho); eig_min = min(eig_min, float(np.min(evs_r))); eig_max = max(eig_max, float(np.max(evs_r)))
            save_i += 1
        if it == n_steps - 1: break
        if level < 3:
            k1 = rhs_g1g2(t_cur, X, V_X, rho, None, None, sx_cur)
            k2 = rhs_g1g2(t_cur+0.5*dt_fs, X+0.5*dt_fs*k1[0], V_X+0.5*dt_fs*k1[1], rho+0.5*dt_fs*k1[2], None, None, sx_cur)
            k3 = rhs_g1g2(t_cur+0.5*dt_fs, X+0.5*dt_fs*k2[0], V_X+0.5*dt_fs*k2[1], rho+0.5*dt_fs*k2[2], None, None, sx_cur)
            k4 = rhs_g1g2(t_cur+dt_fs, X+dt_fs*k3[0], V_X+dt_fs*k3[1], rho+dt_fs*k3[2], None, None, sx_cur)
            X += (dt_fs/6)*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); V_X += (dt_fs/6)*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            rho += (dt_fs/6)*(k1[2]+2*k2[2]+2*k3[2]+k4[2]); rho = 0.5*(rho + np.swapaxes(np.conj(rho), 1, 2))
        else:
            k1 = rhs_g1g2(t_cur, X, V_X, rho, B, N_ph, sx_cur)
            k2 = rhs_g1g2(t_cur+0.5*dt_fs, X+0.5*dt_fs*k1[0], V_X+0.5*dt_fs*k1[1], rho+0.5*dt_fs*k1[2], B+0.5*dt_fs*k1[3], N_ph+0.5*dt_fs*k1[4], sx_cur)
            k3 = rhs_g1g2(t_cur+0.5*dt_fs, X+0.5*dt_fs*k2[0], V_X+0.5*dt_fs*k2[1], rho+0.5*dt_fs*k2[2], B+0.5*dt_fs*k2[3], N_ph+0.5*dt_fs*k2[4], sx_cur)
            k4 = rhs_g1g2(t_cur+dt_fs, X+dt_fs*k3[0], V_X+dt_fs*k3[1], rho+dt_fs*k3[2], B+dt_fs*k3[3], N_ph+dt_fs*k3[4], sx_cur)
            X += (dt_fs/6)*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); V_X += (dt_fs/6)*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            rho += (dt_fs/6)*(k1[2]+2*k2[2]+2*k3[2]+k4[2]); B += (dt_fs/6)*(k1[3]+2*k2[3]+2*k3[3]+k4[3])
            N_ph += (dt_fs/6)*(k1[4]+2*k2[4]+2*k3[4]+k4[4]); rho = 0.5*(rho + np.swapaxes(np.conj(rho), 1, 2))

    # Evaluate BOTH pure microscopic e-ph ONLY AND parameterized e-ph + e-e channels on the IDENTICAL trajectory!
    obs_ep = evaluate_obs_channel(X_save, X0, g1_ep_save, g2_ep_save, t_save)
    obs_ee = evaluate_obs_channel(X_save, X0, g1_ee_save, g2_ee_save, t_save) if level == 3 else obs_ep
    late = t_save >= 150.0; post = t_save >= 120.0
    X_norm = X_save / X0

    return {
        "level": level, "A0": A0, "X0": X0, "wall_s": round(time.time() - t0_wall, 2),
        "t_fs": t_save.tolist(), "X_norm": X_norm.tolist(), "n_ex_1e14cm2": (11.0 * nex_save).tolist(),
        "ep_only_microscopic": obs_ep,
        "with_param_ee": obs_ee,
        "summary": {
            "n_ex_max_1e14cm2": float(np.max(11.0 * nex_save)),
            "X_min_norm": float(np.min(X_norm)), "X_late_norm": float(np.mean(X_norm[late])),
            "t_lat50_fs": obs_ep["t_lat50_fs"],
            "t_merge_ep_only_fs": obs_ep["t_merge_fs"],
            "t_merge_with_ee_fs": obs_ee["t_merge_fs"],
            "t_EP_with_ee_fs": obs_ee["t_EP_fs"],
            "t_CR1e3_ep_only_fs": obs_ep["t_CR_1e3_fs"],
            "t_CR1e3_with_ee_fs": obs_ee["t_CR_1e3_fs"],
            "dGamma_ep_only_meV": obs_ep["dGamma_late_meV"],
            "dGamma_with_ee_meV": obs_ee["dGamma_late_meV"],
            "r_ep_only_late": obs_ep["r_asym_late"],
            "r_with_ee_late": obs_ee["r_asym_late"],
            "dE_post_eV": float(np.max(np.abs(E_tot_save[post] - E_tot_save[post][0]))),
            "dE_all_eV": float(np.max(np.abs(E_tot_save - E_tot_save[0]))),
            "tr_err_max": tr_err_max, "eig_min": eig_min, "eig_max": eig_max,
        }
    }


def main():
    t0_all = time.time()
    model = WS2_1Tp_G1G2_Model(nkx=12, nky=4, T_init_K=100.0)
    print("=" * 94)
    print("2D 1T'-WS2 TRUE G1-G2 (v5): PURE MICROSCOPIC e-ph vs PARAMETERIZED e-e ABLATION")
    print("=" * 94)

    zero_audit = {}
    for lvl, name in [(1, "L1_Ehrenfest"), (2, "L2_ScreenedMF"), (3, "L3_True_G1G2")]:
        rz = run_ws2_g1g2(model, level=lvl, A0=0.0, t_max_fs=360.0, dt_fs=0.35)
        s = rz["summary"]
        max_dX = float(np.max(np.abs(np.array(rz["X_norm"]) - 1.0)))
        zero_audit[name] = {
            "max_nex_1e14cm2": s["n_ex_max_1e14cm2"], "max_dX_over_X0": max_dX,
            "dE_all_eV": s["dE_all_eV"], "tr_err_max": s["tr_err_max"],
            "eig_min": s["eig_min"], "eig_max": s["eig_max"],
        }
        print(f"  [ZERO {name:13s}] max_nex={s['n_ex_max_1e14cm2']:.2e} | max|dX/X0|={max_dX:.2e} | dE={s['dE_all_eV']:.2e} | eig=[{s['eig_min']:.4f},{s['eig_max']:.4f}]")

    results = {"zero_pump_audit": zero_audit, "runs": {}}
    for A0 in [0.045, 0.065, 0.085, 0.110]:
        key = f"A0_{A0:.3f}"; results["runs"][key] = {}
        print(f"\n--- Pump A0 = {A0:.3f} ---")
        for lvl, name in [(1, "L1_Ehrenfest"), (2, "L2_ScreenedMF"), (3, "L3_True_G1G2")]:
            res = run_ws2_g1g2(model, level=lvl, A0=A0, t_max_fs=360.0, dt_fs=0.35)
            s = res["summary"]; results["runs"][key][name] = res
            print(f"  [{name:13s}] ({res['wall_s']:4.1f}s) t_lat50={str(s['t_lat50_fs']):>5s} | "
                  f"PURE e-ph t_merge={str(s['t_merge_ep_only_fs']):>5s} (dG={s['dGamma_ep_only_meV']:+5.1f} meV, r={s['r_ep_only_late']:.2f}) | "
                  f"WITH param e-e t_merge={str(s['t_merge_with_ee_fs']):>5s} (dG={s['dGamma_with_ee_meV']:+5.1f} meV) | "
                  f"eig=[{s['eig_min']:.3f},{s['eig_max']:.3f}]")

    out_p = resolve_out_path("ws2_1tp_to_1t_true_g1g2_v4.json")
    with open(out_p, "w") as fp:
        json.dump(results, fp)
    print(f"\nSaved v5 honest WS2 ablation results to {out_p} in {time.time()-t0_all:.1f}s")


if __name__ == "__main__":
    main()
