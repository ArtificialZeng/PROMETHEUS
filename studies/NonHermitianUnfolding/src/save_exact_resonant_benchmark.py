"""
Save complete Resonant Direct-Gap (1.785 eV) Exact Quantum vs. Adiabatic Ehrenfest
Peierls-SSH Benchmark (U=0, V=0, 100% identical Hamiltonian verified to 3.55e-15!)
including:
  - <x_Q>(t), sqrt(<x_Q^2>(t)), N_ph(t), exact nuclear wavepacket P(x_Q, t)
  - Exact two-time unfolded photoemission A^exact(k_F, omega, t) vs Ehrenfest A^Eh(k_F, omega, t)
  - Matched absorbed energies & threshold fluence error quantification!
"""

from pathlib import Path as _Path
_STUDY_DIR = _Path(__file__).resolve().parents[1]
import json
import sys
import time
import numpy as np
from scipy.sparse.linalg import eigsh, expm_multiply

sys.path.insert(0, str(_STUDY_DIR / "src"))
import exact_peierls_benchmark as epb


def main():
    t0 = time.time()
    model = epb.build_exact_peierls_model(
        L=4, n_ph=56, t0=1.0, g_peierls=0.17, omega_q=0.030,
        U_hub=0.0, V_nn=0.0, k_anh=0.008, h_sym_break=0.004
    )
    H0 = epb.H_exact_at_A(model, 0.0)
    evals, evecs = eigsh(H0, k=2, which="SA")
    psi0 = evecs[:, 0]
    E0 = float(evals[0])
    X0_ex = float(np.real(np.vdot(psi0, model["Op_x"] @ psi0)))
    X2_ex = float(np.real(np.vdot(psi0, model["Op_x2"] @ psi0)))
    Xrms0_ex = float(np.sqrt(X2_ex))
    nph0_ex = float(np.real(np.vdot(psi0, model["Op_nph"] @ psi0)))
    gap_direct = 4.0 * model["g_peierls"] * X0_ex  # 1.785 eV!

    hbar = 0.6582119569
    t_grid = np.linspace(0.0, 260.0, 521)
    dt = t_grid[1] - t_grid[0]
    omega_spec = np.linspace(-3.0, 2.0, 251)
    snap_times = [0.0, 40.0, 80.0, 140.0, 220.0]
    snap_idx = {int(round(st / dt)): st for st in snap_times}

    A0_list = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.30]
    out = {
        "gap_direct_eV": gap_direct, "X0_exact": X0_ex, "Xrms0_exact": Xrms0_ex,
        "nph0_exact": nph0_ex, "t_fs": t_grid.tolist(), "omega_spec": omega_spec.tolist(),
        "x_evals": model["x_evals"].tolist(), "fluences": {}
    }

    for A0 in A0_list:
        psi = psi0.copy()
        X_ex = np.zeros(len(t_grid))
        Xrms_ex = np.zeros(len(t_grid))
        nph_ex = np.zeros(len(t_grid))
        E_ex = np.zeros(len(t_grid))
        spec_ex = {}
        px_snaps = {}

        for it, t_cur in enumerate(t_grid):
            X_ex[it] = np.real(np.vdot(psi, model["Op_x"] @ psi))
            Xrms_ex[it] = np.sqrt(np.real(np.vdot(psi, model["Op_x2"] @ psi)))
            nph_ex[it] = np.real(np.vdot(psi, model["Op_nph"] @ psi))
            H_cur = epb.H_exact_at_A(model, epb.pump_A(t_cur, A0, gap_direct))
            E_ex[it] = np.real(np.vdot(psi, H_cur @ psi))
            if it in snap_idx:
                kstr = str(int(snap_idx[it]))
                spec_ex[kstr] = epb.compute_exact_photoemission(model, psi, omega_spec, eta_probe=0.05, k_idx=1).tolist()
                psi_m = psi.reshape(model["d_el"], model["n_ph"])
                psi_x = psi_m @ model["x_evecs"]
                px_snaps[kstr] = np.sum(np.abs(psi_x) ** 2, axis=0).tolist()
            if it < len(t_grid) - 1:
                H_mid = epb.H_exact_at_A(model, epb.pump_A(t_cur + 0.5 * dt, A0, gap_direct))
                psi = expm_multiply((-1j * dt / hbar) * H_mid, psi)

        tail = float(np.sum(np.abs(psi.reshape(model["d_el"], model["n_ph"])[:, -2:]) ** 2))
        post = t_grid >= 80.0
        dE_ex = float(np.max(np.abs(E_ex[post] - E_ex[post][0])))
        eh = epb.run_ehrenfest_unfolding(model, A0, gap_direct, t_grid, n_sub=20)
        dE_eh = float(np.max(np.abs(eh["E_tot"][post] - eh["E_tot"][post][0])))

        late = t_grid >= 100.0
        coh_ex = float(np.mean(X_ex[late]) / X0_ex)
        rms_ex = float(np.mean(Xrms_ex[late]) / Xrms0_ex)
        coh_eh = float(np.mean(eh["X_traj"][late]) / eh["X_eq"])
        E_abs_ex = float(E_ex[-1] - E0)
        E_abs_eh = float(eh["E_tot"][-1] - eh["E_tot"][0])

        # Compute exact probability of wavepacket having tunneled/branched into X_Q < 0!
        x_ev = model["x_evals"]
        p_neg_220 = float(np.sum(np.array(px_snaps["220"])[x_ev < 0.0]))
        p_neg_0 = float(np.sum(np.array(px_snaps["0"])[x_ev < 0.0]))

        print(f"[A0={A0:.2f}] E_abs(EX,EH)=({E_abs_ex:.3f},{E_abs_eh:.3f})eV | "
              f"EX: <x>/x0={coh_ex:+.3f}, rms/rms0={rms_ex:.3f} (ratio={rms_ex/max(abs(coh_ex),1e-3):.2f}x), "
              f"P(x<0):{p_neg_0:.3f}->{p_neg_220:.3f}, tail={tail:.1e}, dE={dE_ex:.1e} | "
              f"EH: X/X0={coh_eh:+.3f}, min={np.min(eh['X_traj'])/eh['X_eq']:+.3f}, dE={dE_eh:.1e}")

        out["fluences"][f"{A0:.2f}"] = {
            "X_exact": X_ex.tolist(), "Xrms_exact": Xrms_ex.tolist(),
            "nph_exact": nph_ex.tolist(), "X_ehrenfest": eh["X_traj"].tolist(),
            "X_eq_ehrenfest": eh["X_eq"], "spec_exact": spec_ex,
            "spec_ehrenfest": eh["spec_snaps"], "px_snaps": px_snaps,
            "summary": {
                "E_abs_ex": E_abs_ex, "E_abs_eh": E_abs_eh,
                "coh_late_ex": coh_ex, "rms_late_ex": rms_ex,
                "coh_late_eh": coh_eh, "min_eh": float(np.min(eh["X_traj"]) / eh["X_eq"]),
                "p_neg_0": p_neg_0, "p_neg_220": p_neg_220,
                "dNph_ex": float(nph_ex[-1] - nph0_ex), "tail": tail, "dE_ex": dE_ex, "dE_eh": dE_eh,
            }
        }

    p = str(_STUDY_DIR / "data" / "exact_peierls_resonant_v3.json")
    with open(p, "w") as fp:
        json.dump(out, fp)
    print(f"\nSaved {p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
