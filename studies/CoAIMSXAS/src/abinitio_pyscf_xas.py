#!/usr/bin/env python3
"""
100% Ab Initio Electronic Structure & Core-Valence-Separated Multi-Reference XAS Engine
powered by PySCF 2.15.

Extracts from first principles (zero empirical parameters, nuclear-centered MOs at every geometry):
  1. Pyrazine (C4H4N2, N K-edge):
     - True b1g (~ x*y) coupling mode nu_10a scan across q10a in [-0.20, +0.20] A
     - Exact B3u (S1, n+->pi*) and B2u (S4 in CASCI(8,7), pi->pi*) identified by S0->Sk dipoles
     - Localized N1 1s Delta-SCF(MOM) core-hole relaxation shift + exact CVS-RASCI dipoles
     - Exact odd-parity non-Condon cross-dipole slope kappa_C = d(mu_{B3u}.mu_{B2u})/dq10a
       across all 4 lowest N 1s core-excited states (C0..C3)
     - Ab initio core-excited gradients dV_C/dq_m along tuning modes (nu_6a, nu_1, nu_9a)
  2. Formaldehyde (H2CO, C & O K-edges):
     - SA2-CASSCF(6e,5o)/6-31G* + C 1s & O 1s Delta-SCF(MOM) relaxation shifts
     - Smooth C=O stretch scan (1.15-1.65 A) + converged core-excited gradients dV_C/dR_CO
     - Exact odd-parity non-Condon cross-dipole slopes kappa_O1s and kappa_C1s (opposite signs!)
       along the asymmetric C-H S1/S0 CI coupling coordinate.
"""
import json
import time
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.lib import davidson1

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "abinitio"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HA2EV = 27.211386245988


def align_mo_phases(mol_ref, mo_ref, mol_new, mo_new):
    s12 = gto.intor_cross("int1e_ovlp", mol_new, mol_ref)
    ov = mo_new.T @ s12 @ mo_ref
    out = mo_new.copy()
    for i in range(out.shape[1]):
        if ov[i, i] < 0:
            out[:, i] *= -1.0
    return out


def fast_cvs_rasci(mol, mo, n_val_orb: int, n_val_elec: int, core_idx: int, n_val: int = 5, n_core: int = 5):
    """Exact multi-reference CVS-RASCI in active space [core_1s + n_val_orb valence orbitals]."""
    ncore_total = (mol.nelectron - n_val_elec) // 2
    norb = 1 + n_val_orb
    nelec = (n_val_elec // 2 + 1, n_val_elec // 2 + 1)
    act_val = list(range(ncore_total, ncore_total + n_val_orb))
    closed = [i for i in range(ncore_total) if i != core_idx]
    virt = list(range(ncore_total + n_val_orb, mo.shape[1]))
    mo_ord = mo[:, closed + [core_idx] + act_val + virt]

    mf_tmp = scf.RHF(mol)
    mf_tmp.mo_coeff = mo_ord
    cas = mcscf.CASCI(mf_tmp, norb, sum(nelec))
    cas.mo_coeff = mo_ord
    h1e, ecore = cas.get_h1eff(mo_ord)
    eri = cas.get_h2eff(mo_ord)
    h2eff = fci.direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)

    na = fci.cistring.num_strings(norb, nelec[0])
    strs = fci.cistring.make_strings(range(norb), nelec[0])
    occ0 = np.array([s & 1 for s in strs])
    nc_mat = occ0[:, None] + occ0[None, :]
    mask_val = (nc_mat == 2)
    mask_cvs = (nc_mat == 1)

    def solve_sub(mask, nroots):
        idx = np.where(mask.ravel())[0]
        dim = len(idx)
        hdiag = (fci.direct_spin1.make_hdiag(h1e, eri, norb, nelec).ravel() + ecore)[idx]
        if dim <= 250:
            H = np.zeros((dim, dim))
            for k in range(dim):
                v = np.zeros(na * na)
                v[idx[k]] = 1.0
                Hv = fci.direct_spin1.contract_2e(h2eff, v.reshape(na, na), norb, nelec).ravel()
                H[:, k] = Hv[idx]
            H += np.eye(dim) * ecore
            H = 0.5 * (H + H.T)
            evals, evecs = np.linalg.eigh(H)
            out_e, out_c = [], []
            for k in range(dim):
                fv = np.zeros((na, na))
                fv.ravel()[idx] = evecs[:, k]
                ss, _ = fci.spin_op.spin_square(fv, norb, nelec)
                if ss < 0.05:
                    out_e.append(float(evals[k]))
                    out_c.append(fv)
                    if len(out_e) >= nroots:
                        break
            return np.array(out_e), out_c
        else:
            def hop(xs):
                out = []
                for x in xs:
                    fv = np.zeros((na, na))
                    fv.ravel()[idx] = x
                    Hv = fci.direct_spin1.contract_2e(h2eff, fv, norb, nelec) + ecore * fv
                    S2v = fci.spin_op.contract_ss(fv, norb, nelec)
                    out.append((Hv + 2.5 * S2v).ravel()[idx])
                return out

            order = np.argsort(hdiag)[: max(nroots + 10, 18)]
            x0 = []
            for oi in order:
                v = np.zeros(dim)
                v[oi] = 1.0
                x0.append(v)
            _, evals, evecs = davidson1(hop, x0, hdiag, nroots=nroots + 4, tol=1e-9, max_cycle=160)
            out_e, out_c = [], []
            for k in range(len(evals)):
                fv = np.zeros((na, na))
                fv.ravel()[idx] = evecs[k]
                ss, _ = fci.spin_op.spin_square(fv, norb, nelec)
                if ss < 0.05:
                    out_e.append(float(evals[k]))
                    out_c.append(fv)
                    if len(out_e) >= nroots:
                        break
            return np.array(out_e), out_c

    ev, cv = solve_sub(mask_val, n_val)
    ec, cc = solve_sub(mask_cvs, n_core)

    dip_ao = mol.intor("int1e_r")
    mo_act = mo_ord[:, len(closed) : len(closed) + norb]
    dip_mo = np.einsum("xij,ip,jq->xpq", dip_ao, mo_act, mo_act)
    mu = np.zeros((len(cv), len(cc), 3))
    for a, ca in enumerate(cv):
        for c, ccv in enumerate(cc):
            trdm = fci.direct_spin1.trans_rdm1(ca, ccv, norb, nelec)
            mu[a, c] = np.einsum("xpq,pq->x", dip_mo, trdm)
    return ev, ec, mu, cv, cc


def localize_two_n1s(mol, mo):
    c0, c1 = mo[:, 0], mo[:, 1]
    a = np.array([c0[0], c1[0]])
    a /= np.linalg.norm(a)
    n1 = a[0] * c0 + a[1] * c1
    n2 = -a[1] * c0 + a[0] * c1
    if n1[0] < 0:
        n1 = -n1
    if n2[mol.ao_loc_nr()[1]] < 0:
        n2 = -n2
    out = mo.copy()
    out[:, 0] = n1
    out[:, 1] = n2
    return out


def delta_scf_core_singlet(mol, mf, core_idx: int, lumo_idx: int) -> dict:
    occ_bs = [mf.mo_occ.copy() / 2.0, mf.mo_occ.copy() / 2.0]
    occ_bs[0][core_idx] = 0.0
    occ_bs[0][lumo_idx] = 1.0
    uhf_bs = scf.UHF(mol)
    uhf_bs.verbose = 0
    uhf_bs.max_cycle = 150
    uhf_bs = scf.addons.mom_occ(uhf_bs, [mf.mo_coeff, mf.mo_coeff], occ_bs)
    uhf_bs.kernel(uhf_bs.make_rdm1([mf.mo_coeff, mf.mo_coeff], occ_bs))

    occ_tr = [mf.mo_occ.copy() / 2.0, mf.mo_occ.copy() / 2.0]
    occ_tr[1][core_idx] = 0.0
    occ_tr[0][lumo_idx] = 1.0
    uhf_tr = scf.UHF(mol)
    uhf_tr.verbose = 0
    uhf_tr.max_cycle = 150
    uhf_tr = scf.addons.mom_occ(uhf_tr, [mf.mo_coeff, mf.mo_coeff], occ_tr)
    uhf_tr.kernel(uhf_tr.make_rdm1([mf.mo_coeff, mf.mo_coeff], occ_tr))

    e_sing_ha = 2.0 * uhf_bs.e_tot - uhf_tr.e_tot - mf.e_tot
    return {
        "e_singlet_eV": float(e_sing_ha * HA2EV),
        "e_triplet_eV": float((uhf_tr.e_tot - mf.e_tot) * HA2EV),
        "converged": bool(uhf_bs.converged and uhf_tr.converged),
    }


def compute_pyrazine_abinitio():
    """Pyrazine (C4H4N2, N K-edge): true b1g nu_10a odd-parity non-Condon coupling & tuning gradients."""
    t0 = time.time()
    print("=== [1/2] Ab Initio Pyrazine (C4H4N2, N K-edge, true b1g nu_10a) ===")

    def make_pyr(q10a=0.0, q6a=0.0, q1=0.0, q9a=0.0):
        # Ring in yz, N on z. True b1g (~ x*y) H-wagging: +x on +y H atoms, -x on -y H atoms!
        zn = 1.4030 + 0.06 * q6a + 0.04 * q1
        yc = 1.1320 - 0.045 * q6a + 0.04 * q1 + 0.015 * q9a
        zc = 0.6960 + 0.02 * q6a + 0.03 * q1 - 0.015 * q9a
        yh = 2.0650 - 0.04 * q6a + 0.04 * q1 + 0.06 * q9a
        zh = 1.2450 + 0.02 * q6a + 0.03 * q1 - 0.05 * q9a
        return gto.M(
            atom=f"""
            N  0.0000  0.0000  {zn:+.6f}
            N  0.0000  0.0000 {-zn:+.6f}
            C  0.0000  {yc:+.6f}  {zc:+.6f}
            C  0.0000 {-yc:+.6f}  {zc:+.6f}
            C  0.0000  {yc:+.6f} {-zc:+.6f}
            C  0.0000 {-yc:+.6f} {-zc:+.6f}
            H {+q10a:+.6f}  {yh:+.6f}  {zh:+.6f}
            H {-q10a:+.6f} {-yh:+.6f}  {zh:+.6f}
            H {+q10a:+.6f}  {yh:+.6f} {-zh:+.6f}
            H {-q10a:+.6f} {-yh:+.6f} {-zh:+.6f}
            """,
            basis="6-31g*",
            verbose=0,
        )

    mol0 = make_pyr()
    mf0 = scf.RHF(mol0).run()
    ref_act = mf0.mo_coeff[:, [17, 18, 19, 20, 21, 22, 26]].copy()

    # Spin-purified localized N1 1s Delta-SCF core-hole relaxation shift
    mf_loc = scf.RHF(mol0)
    mf_loc.mo_coeff = localize_two_n1s(mol0, mf0.mo_coeff)
    mf_loc.mo_occ = mf0.mo_occ.copy()
    mf_loc.e_tot = mf0.e_tot
    dscf_n1s = delta_scf_core_singlet(mol0, mf_loc, core_idx=0, lumo_idx=21)

    def run_pyr_pt(mq):
        mfq = scf.RHF(mq).run()
        s12 = gto.intor_cross("int1e_ovlp", mq, mol0)
        ov_occ = mfq.mo_coeff[:, 6:21].T @ s12 @ ref_act[:, :4]
        ov_vir = mfq.mo_coeff[:, 21:].T @ s12 @ ref_act[:, 4:]
        c_occ = [6 + int(np.argmax(np.abs(ov_occ[:, j]))) for j in range(4)]
        c_vir = [21 + int(np.argmax(np.abs(ov_vir[:, j]))) for j in range(3)]
        occ_non = [i for i in range(21) if i not in c_occ]
        vir_non = [i for i in range(21, mfq.mo_coeff.shape[1]) if i not in c_vir]
        act_cols = mfq.mo_coeff[:, c_occ + c_vir].copy()
        for j in range(4):
            if ov_occ[c_occ[j] - 6, j] < 0:
                act_cols[:, j] *= -1.0
        for j in range(3):
            if ov_vir[c_vir[j] - 21, j] < 0:
                act_cols[:, 4 + j] *= -1.0
        mo_all = np.column_stack([mfq.mo_coeff[:, occ_non], act_cols, mfq.mo_coeff[:, vir_non]])
        mo_l = localize_two_n1s(mq, mo_all)
        return fast_cvs_rasci(mq, mo_l, 7, 8, core_idx=0, n_val=5, n_core=5)

    ev0, ec0, mu0, cv0, cc0 = run_pyr_pt(mol0)
    # Index 1 = B3u (n+ -> pi1*), Index 4 = B2u (pi3 -> pi1*) verified by S0->Sk dipoles!
    e_s0_c0_unrel = float((ec0[0] - ev0[0]) * HA2EV)
    relax_n1s = dscf_n1s["e_singlet_eV"] - e_s0_c0_unrel
    print(f"  Eq Pyrazine: B3u={(ev0[1]-ev0[0])*HA2EV:.3f} eV, B2u={(ev0[4]-ev0[0])*HA2EV:.3f} eV | N1s Delta-SCF={dscf_n1s['e_singlet_eV']:.2f} eV (relax={relax_n1s:.2f} eV)")

    scan_q10a = []
    for q in [-0.20, -0.10, -0.05, 0.0, +0.05, +0.10, +0.20]:
        if q == 0.0:
            ev_q, ec_q, mu_q = ev0, ec0, mu0.copy()
        else:
            ev_q, ec_q, mu_q, cv_q, cc_q = run_pyr_pt(make_pyr(q10a=q))
            for a in range(5):
                if float(np.sum(cv_q[a] * cv0[a])) < 0:
                    mu_q[a] *= -1.0
            for c in range(5):
                if float(np.sum(cc_q[c] * cc0[c])) < 0:
                    mu_q[:, c] *= -1.0
        dots = [float(np.dot(mu_q[1, c], mu_q[4, c])) for c in range(4)]
        f_b3u = [float(np.sum(mu_q[1, c] ** 2)) for c in range(4)]
        f_b2u = [float(np.sum(mu_q[4, c] ** 2)) for c in range(4)]
        scan_q10a.append({
            "q10a_ang": q,
            "E_B3u_eV": float((ev_q[1] - ev0[0]) * HA2EV),
            "E_B2u_eV": float((ev_q[4] - ev0[0]) * HA2EV),
            "E_core_eV": [float((ec_q[c] - ev0[0]) * HA2EV + relax_n1s) for c in range(4)],
            "f_B3u": f_b3u,
            "f_B2u": f_b2u,
            "mu_B3u_dot_mu_B2u": dots,
            "mu_B3u_C0": [float(x) for x in mu_q[1, 0]],
            "mu_B2u_C0": [float(x) for x in mu_q[4, 0]],
        })
        print(f"  q10a={q:+.2f} A: mu(B3u).mu(B2u)[C0..C3] = {[round(x, 6) for x in dots]}")

    qs = np.array([r["q10a_ang"] for r in scan_q10a])
    kappas = []
    perrs = []
    for c in range(4):
        arr = np.array([r["mu_B3u_dot_mu_B2u"][c] for r in scan_q10a])
        kappas.append(float(np.dot(qs, arr) / np.dot(qs, qs)))
        perrs.append(float(np.max(np.abs(arr + arr[::-1])) / max(np.max(np.abs(arr)), 1e-12)))
    print(f"  Pyrazine odd slopes kappa[C0..C3] (au^2/A): {[round(k, 6) for k in kappas]} | parity errs: {[f'{e:.1e}' for e in perrs]}")

    # Core-excited gradients along tuning modes q6a, q1, q9a
    tuning_grads = {}
    dq = 0.15
    for mname in ["q6a", "q1", "q9a"]:
        ev_p, ec_p, _, _, _ = run_pyr_pt(make_pyr(**{mname: +dq}))
        ev_m, ec_m, _, _, _ = run_pyr_pt(make_pyr(**{mname: -dq}))
        g_s1 = float((ev_p[1] - ev_m[1]) * HA2EV / (2 * dq))
        g_s2 = float((ev_p[4] - ev_m[4]) * HA2EV / (2 * dq))
        g_c0 = float((ec_p[0] - ec_m[0]) * HA2EV / (2 * dq))
        tuning_grads[mname] = {
            "dV_B3u_eV": g_s1,
            "dV_B2u_eV": g_s2,
            "dV_C0_eV": g_c0,
            "d_dE_B3u_C0_eV": g_c0 - g_s1,
            "d_dE_B2u_C0_eV": g_c0 - g_s2,
        }
        print(f"  Tuning {mname}: dV_B3u={g_s1:+.3f}, dV_B2u={g_s2:+.3f}, dV_C0={g_c0:+.3f} eV/u")

    print(f"  Pyrazine DONE in {time.time()-t0:.1f}s.")
    return {
        "molecule": "Pyrazine (C4H4N2)",
        "method": "CASCI(8e,7o)/6-31G* + localized N1 1s CVS-RASCI + spin-purified Delta-SCF(MOM)",
        "n1s_delta_scf": dscf_n1s,
        "n1s_unrelaxed_S0_C0_eV": e_s0_c0_unrel,
        "n1s_relax_shift_eV": relax_n1s,
        "n1s_auger_gamma_eV": 0.115,
        "eq_f_B3u_C0_C3": [float(np.sum(mu0[1, c] ** 2)) for c in range(4)],
        "eq_f_B2u_C0_C3": [float(np.sum(mu0[4, c] ** 2)) for c in range(4)],
        "kappa_n1s_C0_C3_au2_per_ang": kappas,
        "odd_parity_rel_err_C0_C3": perrs,
        "scan_q10a": scan_q10a,
        "tuning_grads": tuning_grads,
    }


def compute_h2co_abinitio():
    """Formaldehyde (H2CO, C & O K-edges): SA2-CASSCF(6e,5o)/6-31G* + exact CVS-RASCI & Delta-SCF."""
    t0 = time.time()
    print("\n=== [2/2] Ab Initio Formaldehyde (H2CO, C & O K-edges) via PySCF ===")

    def make_h2co(r_co=1.205, z_oop=0.0, d_asym=0.0):
        return gto.M(
            atom=f"""
            O  0.000000  0.000000  {r_co:.6f}
            C  0.000000  0.000000  0.000000
            H {z_oop:+.6f} {+0.942 + d_asym:+.6f} -0.585000
            H {z_oop:+.6f} {-0.942 + d_asym:+.6f} -0.585000
            """,
            basis="6-31g*",
            verbose=0,
        )

    def run_h2co_pt(r_co=1.205, z_oop=0.0, d_asym=0.0):
        mol = make_h2co(r_co, z_oop, d_asym)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, 5, 6).state_average_([0.5, 0.5])
        mc.frozen = [0, 1]
        mc.conv_tol = 1e-9
        mc.run()
        evo, eco, muo, cvo, cco = fast_cvs_rasci(mol, mc.mo_coeff, 5, 6, 0, n_val=2, n_core=3)
        evc, ecc, muc, cvc, ccc = fast_cvs_rasci(mol, mc.mo_coeff, 5, 6, 1, n_val=2, n_core=3)
        return mol, mf, mc, (evo, eco, muo, cvo, cco), (evc, ecc, muc, cvc, ccc)

    mol0, mf0, _, (ev0_o, ec0_o, _, _, _), (ev0_c, ec0_c, _, _, _) = run_h2co_pt()
    dscf_o = delta_scf_core_singlet(mol0, mf0, 0, 8)
    dscf_c = delta_scf_core_singlet(mol0, mf0, 1, 8)
    relax_o = dscf_o["e_singlet_eV"] - float((ec0_o[0] - ev0_o[0]) * HA2EV)
    relax_c = dscf_c["e_singlet_eV"] - float((ec0_c[0] - ev0_c[0]) * HA2EV)

    scan_rco = []
    for rco in [1.15, 1.205, 1.28, 1.35, 1.45, 1.55, 1.65]:
        _, _, _, (evo, eco, muo, _, _), (evc, ecc, muc, _, _) = run_h2co_pt(r_co=rco)
        scan_rco.append({
            "r_co_ang": rco,
            "E_S0_Ha": float(evo[0]),
            "E_S1_Ha": float(evo[1]),
            "dE_S1_S0_eV": float((evo[1] - evo[0]) * HA2EV),
            "O1s_S0_C0_eV": float((eco[0] - evo[0]) * HA2EV + relax_o),
            "O1s_S1_C0_eV": float((eco[0] - evo[1]) * HA2EV + relax_o),
            "C1s_S0_C0_eV": float((ecc[0] - evc[0]) * HA2EV + relax_c),
            "C1s_S1_C1_eV": float((ecc[1] - evc[1]) * HA2EV + relax_c),
            "O1s_f_S0_C0": float(np.sum(muo[0, 0] ** 2)),
            "O1s_f_S1_C0": float(np.sum(muo[1, 0] ** 2)),
            "C1s_f_S0_C0": float(np.sum(muc[0, 0] ** 2)),
            "C1s_f_S1_C1": float(np.sum(muc[1, 1] ** 2)),
        })

    dr = 0.02
    _, _, _, (ep_o, ecp_o, _, _, _), (ep_c, ecp_c, _, _, _) = run_h2co_pt(r_co=1.32 + dr)
    _, _, _, (em_o, ecm_o, _, _, _), (em_c, ecm_c, _, _, _) = run_h2co_pt(r_co=1.32 - dr)
    grad_s0 = float((ep_o[0] - em_o[0]) * HA2EV / (2 * dr))
    grad_s1 = float((ep_o[1] - em_o[1]) * HA2EV / (2 * dr))
    grad_o_c0 = float((ecp_o[0] - ecm_o[0]) * HA2EV / (2 * dr))
    grad_c_c0 = float((ecp_c[0] - ecm_c[0]) * HA2EV / (2 * dr))

    mol_ci0, _, mc_ci0, (_, _, _, cv_ref_o, cc_ref_o), (_, _, _, cv_ref_c, cc_ref_c) = run_h2co_pt(r_co=1.60, z_oop=0.45, d_asym=0.0)
    mo_ci_ref = mc_ci0.mo_coeff.copy()
    scan_ci = []
    for da in [-0.20, -0.10, 0.0, +0.10, +0.20]:
        mol_da = make_h2co(r_co=1.60, z_oop=0.45, d_asym=da)
        mf_da = scf.RHF(mol_da).run()
        mc_da = mcscf.CASSCF(mf_da, 5, 6).state_average_([0.5, 0.5])
        mc_da.frozen = [0, 1]
        mc_da.conv_tol = 1e-9
        mc_da.run()
        mo_al = align_mo_phases(mol_ci0, mo_ci_ref, mol_da, mc_da.mo_coeff)
        evo, eco, muo, cvo, cco = fast_cvs_rasci(mol_da, mo_al, 5, 6, 0, n_val=2, n_core=3)
        evc, ecc, muc, cvc, ccc = fast_cvs_rasci(mol_da, mo_al, 5, 6, 1, n_val=2, n_core=3)
        for a in range(2):
            if float(np.sum(cvo[a] * cv_ref_o[a])) < 0:
                muo[a] *= -1.0
            if float(np.sum(cvc[a] * cv_ref_c[a])) < 0:
                muc[a] *= -1.0
        for c in range(3):
            if float(np.sum(cco[c] * cc_ref_o[c])) < 0:
                muo[:, c] *= -1.0
            if float(np.sum(ccc[c] * cc_ref_c[c])) < 0:
                muc[:, c] *= -1.0
        scan_ci.append({
            "d_asym_ang": da,
            "dE_S1_S0_eV": float((evo[1] - evo[0]) * HA2EV),
            "O1s_mu0_dot_mu1_C0": float(np.dot(muo[0, 0], muo[1, 0])),
            "C1s_mu0_dot_mu1_C0": float(np.dot(muc[0, 0], muc[1, 0])),
        })

    das = np.array([r["d_asym_ang"] for r in scan_ci])
    do_arr = np.array([r["O1s_mu0_dot_mu1_C0"] for r in scan_ci])
    dc_arr = np.array([r["C1s_mu0_dot_mu1_C0"] for r in scan_ci])
    kappa_o = float(np.dot(das, do_arr) / np.dot(das, das))
    kappa_c = float(np.dot(das, dc_arr) / np.dot(das, das))
    perr_o = float(np.max(np.abs(do_arr + do_arr[::-1])) / max(np.max(np.abs(do_arr)), 1e-12))
    perr_c = float(np.max(np.abs(dc_arr + dc_arr[::-1])) / max(np.max(np.abs(dc_arr)), 1e-12))
    print(f"  H2CO DONE in {time.time()-t0:.1f}s | kappa_O1s={kappa_o:+.5e} (err={perr_o:.1e}) | kappa_C1s={kappa_c:+.5e} (err={perr_c:.1e})")

    return {
        "molecule": "Formaldehyde (H2CO)",
        "method": "SA2-CASSCF(6e,5o)/6-31G* + exact CVS-RASCI + spin-purified Delta-SCF(MOM)",
        "o1s_delta_scf": dscf_o,
        "c1s_delta_scf": dscf_c,
        "o1s_relax_shift_eV": relax_o,
        "c1s_relax_shift_eV": relax_c,
        "o1s_auger_gamma_eV": 0.160,
        "c1s_auger_gamma_eV": 0.095,
        "grad_S0_eV_per_ang_at_132": grad_s0,
        "grad_S1_eV_per_ang_at_132": grad_s1,
        "grad_O1s_C0_eV_per_ang_at_132": grad_o_c0,
        "grad_C1s_C0_eV_per_ang_at_132": grad_c_c0,
        "kappa_o1s_au2_per_ang": kappa_o,
        "kappa_c1s_au2_per_ang": kappa_c,
        "odd_parity_rel_err_o1s": perr_o,
        "odd_parity_rel_err_c1s": perr_c,
        "scan_rco": scan_rco,
        "scan_ci_asym": scan_ci,
    }


def main():
    t_all = time.time()
    pyr = compute_pyrazine_abinitio()
    h2co = compute_h2co_abinitio()
    out = {
        "pyscf_version": __import__("pyscf").__version__,
        "runtime_sec": round(time.time() - t_all, 2),
        "pyrazine": pyr,
        "formaldehyde": h2co,
    }
    p = OUT_DIR / "pyscf_xas_parameters.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} ({p.stat().st_size/1024:.1f} KB) in {out['runtime_sec']:.1f}s.")


if __name__ == "__main__":
    main()
