import sys
import math
import hashlib
import platform
import numpy as np
import scipy
from scipy.stats import norm
from scipy.optimize import linprog, root


class Interval:
    def __init__(self, lo, hi, pad=1e-13):
        self.lo = np.asarray(lo, dtype=float) - pad
        self.hi = np.asarray(hi, dtype=float) + pad

    def __add__(self, other):
        if isinstance(other, Interval):
            return Interval(self.lo + other.lo, self.hi + other.hi)
        return Interval(self.lo + other, self.hi + other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, Interval):
            return Interval(self.lo - other.hi, self.hi - other.lo)
        return Interval(self.lo - other, self.hi - other)

    def __rsub__(self, other):
        return Interval(other - self.hi, other - self.lo)

    def __neg__(self):
        return Interval(-self.hi, -self.lo, pad=0.0)

    def __mul__(self, other):
        if isinstance(other, Interval):
            p1 = self.lo * other.lo
            p2 = self.lo * other.hi
            p3 = self.hi * other.lo
            p4 = self.hi * other.hi
            lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
            hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
            return Interval(lo, hi)
        arr = np.asarray(other, dtype=float)
        p1 = self.lo * arr
        p2 = self.hi * arr
        return Interval(np.minimum(p1, p2), np.maximum(p1, p2))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, Interval):
            if not np.all((other.lo > 0.0) | (other.hi < 0.0)):
                raise ValueError("Interval division by zero")
            q1 = self.lo / other.lo
            q2 = self.lo / other.hi
            q3 = self.hi / other.lo
            q4 = self.hi / other.hi
            lo = np.minimum(np.minimum(q1, q2), np.minimum(q3, q4))
            hi = np.maximum(np.maximum(q1, q2), np.maximum(q3, q4))
            return Interval(lo, hi)
        return self.__mul__(1.0 / other)

    def sqrt(self):
        if not np.all(self.lo > 0.0):
            raise ValueError("Interval sqrt domain error")
        return Interval(np.sqrt(self.lo), np.sqrt(self.hi))

    def pow_pos(self, alpha):
        if not np.all(self.lo > 0.0):
            raise ValueError("Interval pow_pos domain error")
        if alpha >= 0.0:
            return Interval(self.lo ** alpha, self.hi ** alpha)
        return Interval(self.hi ** alpha, self.lo ** alpha)

    def abs_max(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


def parse_dm02_file(filepath):
    with open(filepath, "rb") as f:
        raw_b = f.read()
    if not raw_b.endswith(b"\n") or raw_b.endswith(b"\n\n"):
        raise ValueError("Input file must end with a single LF")
    digest = hashlib.sha256(raw_b).hexdigest()
    lines = raw_b.decode("utf-8").split("\n")[:-1]
    begin_idx = lines.index("BEGIN DM02")
    end_idx = lines.index("END DM02")
    block = lines[begin_idx + 1:end_idx]

    frame = None
    y_vals = []
    y_coords = []
    x_ticks = []
    d_rows = []
    for line in block:
        if line.startswith("FIG2_FRAME"):
            inside = line.split("matrix(")[1].split(")")[0]
            frame = [float(v.strip()) for v in inside.split(",")]
        elif line.startswith("Y "):
            parts = line.split()
            y_vals.append(float(parts[1]))
            y_coords.append(float(parts[2]))
        elif line.startswith("X D "):
            parts = line.split()
            x_ticks = [float(v) for v in parts[2:]]
        elif line.startswith("D "):
            parts = line.split()
            row = (
                int(parts[1]),
                int(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
                float(parts[6]),
                float(parts[7]),
            )
            d_rows.append(row)
    if frame is None or len(y_vals) != 5 or len(x_ticks) != 7 or len(d_rows) != 10:
        raise ValueError("Incomplete DM02 data block")
    d_rows.sort(key=lambda r: r[0])
    return len(raw_b), digest, frame, np.array(y_vals), np.array(y_coords), np.array(x_ticks), d_rows


def sigma_D_val(t):
    return 0.488 * np.sqrt(t) + 0.0091 * t


def sigma_A_val(t):
    return -0.08 + 0.378 * np.sqrt(t)


def sigma_D_deriv(t):
    return sigma_D_val(t), 0.244 / np.sqrt(t) + 0.0091


def sigma_A_deriv(t):
    return sigma_A_val(t), 0.189 / np.sqrt(t)


def q_na_pardo(e_nr, p0=0.072, p1=0.007):
    x = p1 * e_nr
    g = 3.0 * (x ** 0.15) + 0.7 * (x ** 0.6) + x
    return (p0 * g) / (1.0 + p0 * g)


def q_i_pardo(e_nr):
    e_arr = np.asarray(e_nr, dtype=float)
    q_lin = 0.04 + (0.04 / 66.0) * (e_arr - 14.0)
    return np.where(e_arr > 80.0, 0.08, q_lin)


def bin_resp(t, sig, a, b):
    return (norm.cdf((b - t) / sig) - norm.cdf((a - t) / sig)) / (b - a)


def bin_resp_deriv(t, sig_fn, a, b):
    s, ds = sig_fn(t)
    zb = (b - t) / s
    za = (a - t) / s
    dzb = (-s - (b - t) * ds) / (s * s)
    dza = (-s - (a - t) * ds) / (s * s)
    val = (norm.cdf(zb) - norm.cdf(za)) / (b - a)
    dval = (norm.pdf(zb) * dzb - norm.pdf(za) * dza) / (b - a)
    return val, dval


def ta_na_deriv_wrt_td(td, p0=0.072, p1=0.007):
    e_nr = td / 0.30
    de = 1.0 / 0.30
    x = p1 * e_nr
    dx = p1 * de
    g = 3.0 * (x ** 0.15) + 0.7 * (x ** 0.6) + x
    dg = (0.45 * (x ** -0.85) + 0.42 * (x ** -0.4) + 1.0) * dx
    q = (p0 * g) / (1.0 + p0 * g)
    dq = (p0 * dg) / ((1.0 + p0 * g) ** 2)
    return e_nr * q, de * q + e_nr * dq


def iv_norm_pdf(z_iv):
    cross_zero = (z_iv.lo <= 0.0) & (z_iv.hi >= 0.0)
    abs_lo = np.where(cross_zero, 0.0, np.minimum(np.abs(z_iv.lo), np.abs(z_iv.hi)))
    abs_hi = np.maximum(np.abs(z_iv.lo), np.abs(z_iv.hi))
    return Interval(norm.pdf(abs_hi), norm.pdf(abs_lo), pad=1e-13)


def iv_dresp_dt(t_iv, sig_kind, a, b):
    sq_t = t_iv.sqrt()
    if sig_kind == "D":
        s_iv = 0.488 * sq_t + 0.0091 * t_iv
        ds_iv = 0.244 * t_iv.pow_pos(-0.5) + 0.0091
    else:
        s_iv = -0.08 + 0.378 * sq_t
        ds_iv = 0.189 * t_iv.pow_pos(-0.5)
    if not np.all(s_iv.lo > 0.0):
        raise ValueError("Non-positive resolution width in interval check")
    s2_iv = Interval(s_iv.lo * s_iv.lo, s_iv.hi * s_iv.hi)
    zb = (b - t_iv) / s_iv
    za = (a - t_iv) / s_iv
    dzb = (-s_iv - (b - t_iv) * ds_iv) / s2_iv
    dza = (-s_iv - (a - t_iv) * ds_iv) / s2_iv
    return (iv_norm_pdf(zb) * dzb - iv_norm_pdf(za) * dza) * (1.0 / (b - a))


def solve_main_kkt(low_b, up_b, bins_a, bins_b):
    def kkt_sys(v):
        t1, t2, t3 = v[0:3]
        w1, w2, w3, w4 = v[3:7]
        l1, l3, l4, l6, l9 = v[7:12]
        lam = np.zeros(10)
        lam[1] = l1
        lam[3] = l3
        lam[4] = l4
        lam[6] = l6
        lam[9] = l9
        ts = np.array([t1, t2, t3, 7.0])
        ws = np.array([w1, w2, w3, w4])
        kd_mat = np.array([
            [bin_resp(t, sigma_D_val(t), bins_a[i], bins_b[i]) for t in ts]
            for i in range(10)
        ])
        d_pred = kd_mat @ ws
        eqs = [
            d_pred[1] - up_b[1],
            d_pred[3] - low_b[3],
            d_pred[4] - low_b[4],
            d_pred[6] - low_b[6],
            d_pred[9] - low_b[9],
        ]
        active_idx = [1, 3, 4, 6, 9]
        for t in [t1, t2, t3]:
            ta, dta = ta_na_deriv_wrt_td(t)
            ka, dka_dta = bin_resp_deriv(ta, sigma_A_deriv, 1.0, 6.0)
            ka_ton = 1000.0 * ka
            dka_ton = 1000.0 * dka_dta * dta
            w_sum = 0.0
            dw_sum = 0.0
            for idx in active_idx:
                kd, dkd = bin_resp_deriv(t, sigma_D_deriv, bins_a[idx], bins_b[idx])
                w_sum += lam[idx] * kd
                dw_sum += lam[idx] * dkd
            eqs.append(ka_ton - w_sum)
            eqs.append(dka_ton - dw_sum)
        e_i7 = 7.0 / 0.09
        ta_i7 = e_i7 * float(q_i_pardo(e_i7))
        ka_i7 = 1000.0 * bin_resp(ta_i7, sigma_A_val(ta_i7), 1.0, 6.0)
        w_sum7 = sum(
            lam[idx] * bin_resp(7.0, sigma_D_val(7.0), bins_a[idx], bins_b[idx])
            for idx in active_idx
        )
        eqs.append(ka_i7 - w_sum7)
        return np.array(eqs)

    x0 = np.array([
        1.5131315, 3.1206039, 4.7924719,
        0.040647426, 0.022740321, 0.007897023, 0.009010381,
        -6.1219750, 90.5898257, 230.4051058, 184.2627892, 417.7520190,
    ])
    sol = root(kkt_sys, x0, tol=1e-15)
    if np.max(np.abs(sol.fun)) > 1e-11:
        raise RuntimeError("KKT solver did not reach required precision")
    return sol.x, float(np.max(np.abs(sol.fun)))


def certify_dual_continuum(
    lam, low_b, up_b, bins_a, bins_b,
    td_min=1.0, td_max=7.0, m_sub=24000,
    p0=0.072, p1=0.007, na_mode="pardo", i_mode="pardo", a_win=(1.0, 6.0)
):
    if td_min < 7.2 < td_max:
        m1 = int(round(m_sub * (7.2 - td_min) / (td_max - td_min)))
        m2 = m_sub - m1
        edges = np.concatenate([
            np.linspace(td_min, 7.2, m1 + 1)[:-1],
            np.linspace(7.2, td_max, m2 + 1),
        ])
    else:
        edges = np.linspace(td_min, td_max, m_sub + 1)
    t_lo = edges[:-1]
    t_hi = edges[1:]
    t_mid = 0.5 * (t_lo + t_hi)
    half_w = 0.5 * (t_hi - t_lo) + 1e-15

    sd_m = sigma_D_val(t_mid)
    w_m = np.zeros_like(t_mid)
    for i in range(10):
        if lam[i] != 0.0:
            w_m += lam[i] * bin_resp(t_mid, sd_m, bins_a[i], bins_b[i])

    ena_m = t_mid / 0.30
    qna_m = q_na_pardo(ena_m, p0, p1) if na_mode == "pardo" else np.full_like(ena_m, 0.20)
    tana_m = ena_m * qna_m
    kana_m = 1000.0 * bin_resp(tana_m, sigma_A_val(tana_m), a_win[0], a_win[1])

    ei_m = t_mid / 0.09
    qi_m = q_i_pardo(ei_m) if i_mode == "pardo" else np.full_like(ei_m, 0.06)
    tai_m = ei_m * qi_m
    kai_m = 1000.0 * bin_resp(tai_m, sigma_A_val(tai_m), a_win[0], a_win[1])

    t_iv = Interval(t_lo, t_hi)
    dw_iv = Interval(np.zeros_like(t_lo), np.zeros_like(t_hi), pad=0.0)
    for i in range(10):
        if lam[i] != 0.0:
            dw_iv = dw_iv + lam[i] * iv_dresp_dt(t_iv, "D", bins_a[i], bins_b[i])

    ena_iv = t_iv * (1.0 / 0.30)
    if na_mode == "pardo":
        x_iv = ena_iv * p1
        g_iv = 3.0 * x_iv.pow_pos(0.15) + 0.7 * x_iv.pow_pos(0.6) + x_iv
        dg_de = (0.45 * x_iv.pow_pos(-0.85) + 0.42 * x_iv.pow_pos(-0.4) + 1.0) * p1
        denom = 1.0 + p0 * g_iv
        qna_iv = (p0 * g_iv) / denom
        dqna_de = (p0 * dg_de) / (denom * denom)
        tana_iv = ena_iv * qna_iv
        dtana_dtd = (qna_iv + ena_iv * dqna_de) * (1.0 / 0.30)
    else:
        tana_iv = ena_iv * 0.20
        dtana_dtd = Interval(np.full_like(t_lo, 0.20 / 0.30), np.full_like(t_hi, 0.20 / 0.30))
    dkana_dtd = 1000.0 * iv_dresp_dt(tana_iv, "A", a_win[0], a_win[1]) * dtana_dtd
    ddelta_na_max = (dkana_dtd - dw_iv).abs_max()

    ei_iv = t_iv * (1.0 / 0.09)
    if i_mode == "pardo":
        above_80 = t_lo >= (7.2 - 1e-14)
        slope_qi = 0.04 / 66.0
        qi_lo = np.where(above_80, 0.08, 0.04 + slope_qi * (ei_iv.lo - 14.0))
        qi_hi = np.where(above_80, 0.08, 0.04 + slope_qi * (ei_iv.hi - 14.0))
        qi_iv = Interval(qi_lo, qi_hi)
        dqi_val = np.where(above_80, 0.0, slope_qi)
        dqi_de = Interval(dqi_val, dqi_val)
        tai_iv = ei_iv * qi_iv
        dtai_dtd = (qi_iv + ei_iv * dqi_de) * (1.0 / 0.09)
    else:
        tai_iv = ei_iv * 0.06
        dtai_dtd = Interval(np.full_like(t_lo, 0.06 / 0.09), np.full_like(t_hi, 0.06 / 0.09))
    dkai_dtd = 1000.0 * iv_dresp_dt(tai_iv, "A", a_win[0], a_win[1]) * dtai_dtd
    ddelta_i_max = (dkai_dtd - dw_iv).abs_max()

    eps_eval = 1e-10
    lb_na = (kana_m - w_m) - half_w * ddelta_na_max - eps_eval
    lb_i = (kai_m - w_m) - half_w * ddelta_i_max - eps_eval
    b_dual = float(np.sum(np.where(lam >= 0.0, lam * low_b, lam * up_b)))
    return b_dual, edges, lb_na, lb_i


def solve_primal_and_certified_dual(
    low_b, up_b, bins_a, bins_b,
    td_min=1.0, td_max=7.0, n_grid=20001, m_sub=24000,
    p0=0.072, p1=0.007, na_mode="pardo", i_mode="pardo",
    a_win=(1.0, 6.0), tau=1e-4
):
    tg = np.linspace(td_min, td_max, n_grid)
    sd = sigma_D_val(tg)
    kd_s = np.array([bin_resp(tg, sd, bins_a[i], bins_b[i]) for i in range(10)])
    kd_full = np.hstack([kd_s, kd_s])

    ena = tg / 0.30
    qna = q_na_pardo(ena, p0, p1) if na_mode == "pardo" else np.full_like(ena, 0.20)
    tana = ena * qna
    sana = sigma_A_val(tana)
    kana = 1000.0 * bin_resp(tana, sana, a_win[0], a_win[1])

    ei = tg / 0.09
    qi = q_i_pardo(ei) if i_mode == "pardo" else np.full_like(ei, 0.06)
    tai = ei * qi
    sai = sigma_A_val(tai)
    kai = 1000.0 * bin_resp(tai, sai, a_win[0], a_win[1])

    res_feas = linprog(
        np.zeros(2 * n_grid),
        A_ub=np.vstack([kd_full, -kd_full]),
        b_ub=np.concatenate([up_b, -low_b]),
        bounds=(0.0, None),
        method="highs",
    )
    dama_feasible = bool(res_feas.success)
    if not dama_feasible:
        raise RuntimeError("DAMA 10-bin constraint set itself is infeasible")

    res_p = linprog(
        np.concatenate([kana, kai]),
        A_ub=np.vstack([kd_full, -kd_full]),
        b_ub=np.concatenate([up_b, -low_b]),
        bounds=(0.0, None),
        method="highs",
    )
    if not res_p.success:
        raise RuntimeError("Primal LP optimization failed")

    res_d = linprog(
        np.concatenate([-low_b, up_b]),
        A_ub=np.hstack([kd_s.T, -kd_s.T]),
        b_ub=np.minimum(kana, kai) - tau,
        bounds=(0.0, None),
        method="highs",
    )
    if not res_d.success:
        raise RuntimeError("Dual LP optimization failed")
    lam_cert = np.round(res_d.x[:10] - res_d.x[10:], 10)
    b_dual, edges, lb_na, lb_i = certify_dual_continuum(
        lam_cert, low_b, up_b, bins_a, bins_b,
        td_min=td_min, td_max=td_max, m_sub=m_sub,
        p0=p0, p1=p1, na_mode=na_mode, i_mode=i_mode, a_win=a_win
    )
    min_margin = float(min(np.min(lb_na), np.min(lb_i)))
    if min_margin <= 0.0:
        raise RuntimeError(f"Continuous dual margin not strictly positive: {min_margin}")
    return dama_feasible, float(res_p.fun), b_dual, min_margin, lam_cert, edges, lb_na, lb_i, res_p, tg


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "dm02_raw.txt"
    n_bytes, digest, frame, y_vals, y_coords, x_ticks, d_rows = parse_dm02_file(in_path)

    print("=== DM02 OFFLINE VERIFICATION LOG ===")
    print(f"Python: {platform.python_version()} | NumPy: {np.__version__} | SciPy: {scipy.__version__}")
    print(f"Input file: {in_path} ({n_bytes} bytes, SHA256={digest})")

    ay = np.vstack([y_coords, np.ones_like(y_coords)]).T
    slope_y, intercept_y = np.linalg.lstsq(ay, y_vals, rcond=None)[0]
    y_resid = np.max(np.abs(y_vals - (slope_y * y_coords + intercept_y)))

    x_ints = np.arange(1, 8, dtype=float)
    ax = np.vstack([x_ticks, np.ones_like(x_ticks)]).T
    slope_x, intercept_x = np.linalg.lstsq(ax, x_ints, rcond=None)[0]
    x_resid = np.max(np.abs(x_ints - (slope_x * x_ticks + intercept_x)))

    print("\n--- 1. VECTOR COORDINATE CALIBRATION & DAMA 10-BIN EXTRACTION ---")
    print(f"Y-axis OLS: val = {slope_y:.12e} * y_in + ({intercept_y:.12f}), max_abs_resid = {y_resid:.3e} cpd/kg/keVee")
    print(f"X-axis OLS: keV = {slope_x:.12e} * x_in + ({intercept_x:.12f}), max_abs_resid = {x_resid:.3e} keVee")

    a_m, b_m, c_m, d_m, e_m, f_m = frame
    if b_m != 0.0 or c_m != 0.0:
        raise ValueError("Expected diagonal affine frame matrix")

    d_mid = np.zeros(10)
    d_se = np.zeros(10)
    d_dot = np.zeros(10)
    x_bar = np.zeros(10)
    x_dot = np.zeros(10)
    for idx, pid, xin, y1, y2, xpage, ypage in d_rows:
        ymid = 0.5 * (y1 + y2)
        yhalf = 0.5 * abs(y2 - y1)
        xin_dot = (xpage - e_m) / a_m
        yin_dot = (ypage - f_m) / d_m
        d_mid[idx] = slope_y * ymid + intercept_y
        d_se[idx] = abs(slope_y) * yhalf
        d_dot[idx] = slope_y * yin_dot + intercept_y
        x_bar[idx] = slope_x * xin + intercept_x
        x_dot[idx] = slope_x * xin_dot + intercept_x

    low_b = d_mid - 2.0 * d_se
    up_b = d_mid + 2.0 * d_se
    bins_a = 1.0 + 0.5 * np.arange(10)
    bins_b = 1.5 + 0.5 * np.arange(10)

    print("Bin | Path | Window(keVee) | x_bar | x_dot | mid(cpd/kg/keV) | se(cpd/kg/keV) | dot-mid(cpd/kg/keV) | L_2sigma | U_2sigma")
    for i in range(10):
        print(
            f"D{i:d} | {d_rows[i][1]:4d} | {bins_a[i]:4.1f} - {bins_b[i]:4.1f} | "
            f"{x_bar[i]:7.5f} | {x_dot[i]:7.5f} | {d_mid[i]:15.8f} | {d_se[i]:14.8f} | "
            f"{d_dot[i] - d_mid[i]:+19.3e} | {low_b[i]:10.8f} | {up_b[i]:10.8f}"
        )
    print(f"Max |dot - mid| read-off discrepancy: {np.max(np.abs(d_dot - d_mid)):.3e} cpd/kg/keVee")
    ivw = 1.0 / (d_se ** 2)
    avg_16 = float(np.sum(ivw * d_mid) / np.sum(ivw))
    err_16 = float(1.0 / math.sqrt(float(np.sum(ivw))))
    avg_26 = float(np.sum(ivw[2:] * d_mid[2:]) / np.sum(ivw[2:]))
    err_26 = float(1.0 / math.sqrt(float(np.sum(ivw[2:]))))
    print(f"Inverse-variance weighted mean (diagnostic only): 1-6 keVee = {avg_16:.5f} +/- {err_16:.5f}, 2-6 keVee = {avg_26:.5f} +/- {err_26:.5f} cpd/kg/keVee")

    print("\n--- 2. QUENCHING & GAUSSIAN PROXY DOMAIN AUDIT ---")
    ta_crit = (0.08 / 0.378) ** 2
    qi_zero_e = 14.0 - 0.04 * (66.0 / 0.04)
    tana_1 = (1.0 / 0.30) * float(q_na_pardo(1.0 / 0.30))
    tai_1 = (1.0 / 0.09) * float(q_i_pardo(1.0 / 0.09))
    tana_05 = (0.5 / 0.30) * float(q_na_pardo(0.5 / 0.30))
    tai_05 = (0.5 / 0.09) * float(q_i_pardo(0.5 / 0.09))
    print(f"ANAIS sigma_A(tA) = 0 critical visible energy: tA_crit = {ta_crit:.6f} keVee")
    print(f"Extrapolated Q_I(E) = 0 algebraic root: E = {qi_zero_e:.2f} keVnr (strictly positive for all E > 0; Q_I(0) = {float(q_i_pardo(0.0)):.6f})")
    print(f"Main support tD in (1, 7): min tA_Na = {tana_1:.6f} keVee (sigma_A = {sigma_A_val(tana_1):.6f}), min tA_I = {tai_1:.6f} keVee (sigma_A = {sigma_A_val(tai_1):.6f})")
    print(f"Expanded tD in (0.5, 10): min tA_Na = {tana_05:.6f} keVee (sigma_A = {sigma_A_val(tana_05):.6f}), min tA_I = {tai_05:.6f} keVee (sigma_A = {sigma_A_val(tai_05):.6f})")

    print("\n--- 3. MAIN HYPOTHESIS TEST: EXTREMAL SPECTRUM (COUNTEREXAMPLE ATTEMPT) ---")
    kkt_vec, kkt_res = solve_main_kkt(low_b, up_b, bins_a, bins_b)
    t1, t2, t3 = kkt_vec[0:3]
    w1, w2, w3, w4 = kkt_vec[3:7]
    lam_exact = np.zeros(10)
    lam_exact[1] = kkt_vec[7]
    lam_exact[3] = kkt_vec[8]
    lam_exact[4] = kkt_vec[9]
    lam_exact[6] = kkt_vec[10]
    lam_exact[9] = kkt_vec[11]

    atoms = [
        ("Na", 0.30, t1, w1),
        ("Na", 0.30, t2, w2),
        ("Na", 0.30, t3, w3),
        ("I", 0.09, 7.0, w4),
    ]
    p_exact = 0.0
    print(f"KKT exact stationarity max residual: {kkt_res:.3e}")
    print("Line | Species | E_nr(keVnr) | tD(keVee) | tA(keVee) | Weight(cpd/kg) | KA_1_6(cpd/ton/keV per cpd/kg) | ANAIS_contrib(cpd/ton/keV)")
    for idx_a, (sp, qd, td_v, w_v) in enumerate(atoms, start=1):
        e_v = td_v / qd
        ta_v = e_v * (float(q_na_pardo(e_v)) if sp == "Na" else float(q_i_pardo(e_v)))
        ka_v = 1000.0 * bin_resp(ta_v, sigma_A_val(ta_v), 1.0, 6.0)
        contrib = w_v * ka_v
        p_exact += contrib
        print(f"  {idx_a:d} | {sp:2s} | {e_v:13.9f} | {td_v:12.9f} | {ta_v:12.9f} | {w_v:14.10f} | {ka_v:30.8f} | {contrib:26.10f}")

    d_exact = float(np.sum(np.where(lam_exact >= 0.0, lam_exact * low_b, lam_exact * up_b)))
    print(f"Exact Primal Minimum ANAIS (1-6 keVee): P_star = {p_exact:.12f} cpd/ton/keV")
    print(f"Exact Unrounded KKT Dual Objective    : D_star = {d_exact:.12f} cpd/ton/keV (gap = {abs(p_exact - d_exact):.3e})")

    ts_opt = np.array([t1, t2, t3, 7.0])
    ws_opt = np.array([w1, w2, w3, w4])
    kd_opt = np.array([[bin_resp(t, sigma_D_val(t), bins_a[i], bins_b[i]) for t in ts_opt] for i in range(10)])
    d_pred = kd_opt @ ws_opt
    max_box_viol = float(max(np.max(low_b - d_pred), np.max(d_pred - up_b), 0.0))
    print(f"Primal 10-bin DAMA feasibility max violation: {max_box_viol:.3e} cpd/kg/keVee")
    print("Bin | D_pred(cpd/kg/keV) | D_mid(cpd/kg/keV) | Residual(cpd/kg/keV) | NormResid(sigma) | ActiveBound")
    for i in range(10):
        nres = (d_pred[i] - d_mid[i]) / d_se[i]
        btag = "UPPER +2s" if abs(nres - 2.0) < 1e-7 else ("LOWER -2s" if abs(nres + 2.0) < 1e-7 else "interior")
        print(f"D{i:d} | {d_pred[i]:18.10f} | {d_mid[i]:17.10f} | {d_pred[i] - d_mid[i]:+20.10f} | {nres:+16.8f} | {btag}")

    print("\n--- 4. CONTINUOUS-INTERVAL DUAL CERTIFICATE & 12-SEGMENT MARGIN AUDIT ---")
    dama_ok, p_grid, b_cert, min_m, lam_cert, edges, lb_na, lb_i, _, _ = solve_primal_and_certified_dual(
        low_b, up_b, bins_a, bins_b, td_min=1.0, td_max=7.0, n_grid=20001, m_sub=24000, tau=1e-4
    )
    print(f"DAMA 10-bin constraint self-feasibility: {dama_ok}")
    print("Explicit 10-term Dual Weights lambda_cert (ton/kg):")
    for i in range(10):
        print(f"  lambda_{i:d} = {lam_cert[i]:+16.10f}")
    print(f"Certified Continuous Lower Bound B_cert = {b_cert:.12f} cpd/ton/keV (threshold = 4.600000000000 cpd/ton/keV)")
    print(f"Strict excess over 4.6 threshold        = +{b_cert - 4.6:.12f} cpd/ton/keV")
    print(f"Global minimum interval margin across 24,000 subintervals: {min_m:.8e} cpd/ton/keV (> 0)")
    print("Segment (tD keVee) | Na E_nr range (keVnr) | I E_nr range (keVnr) | Rigorous min(KA_Na - W) | Rigorous min(KA_I - W)")
    for seg in range(12):
        j0 = seg * 2000
        j1 = (seg + 1) * 2000
        t_a_seg = edges[j0]
        t_b_seg = edges[j1]
        print(
            f"  {t_a_seg:4.1f} to {t_b_seg:4.1f} | "
            f"{t_a_seg / 0.30:7.4f} - {t_b_seg / 0.30:7.4f} | "
            f"{t_a_seg / 0.09:7.4f} - {t_b_seg / 0.09:7.4f} | "
            f"{float(np.min(lb_na[j0:j1])):23.8f} | {float(np.min(lb_i[j0:j1])):22.8f}"
        )

    _, _, lb_na_sub, lb_i_sub = certify_dual_continuum(
        lam_cert, low_b, up_b, bins_a, bins_b, td_min=0.5, td_max=1.0, m_sub=4000
    )
    print(
        f"Bonus check of SAME lambda_cert on sub-threshold tD in (0.5, 1.0): "
        f"min_Na = {float(np.min(lb_na_sub)):.8f}, min_I = {float(np.min(lb_i_sub)):.8f} cpd/ton/keV (> 0)"
    )
    verdict = "CONFIRMED (B_cert > 4.6 cpd/ton/keV and non-empty feasible set)" if (dama_ok and b_cert > 4.6 and max_box_viol < 1e-9) else "REFUTED_OR_UNDECIDED"
    print(f"PRE-FROZEN MAIN VERDICT: {verdict}")

    print("\n--- 5. SECONDARY SENSITIVITY TESTS (PRIMAL + RIGOROUS CONTINUOUS DUAL) ---")
    sec_cases = [
        ("S1a: Read-off & SE each +/-1e-5 (box +/-3e-5)", low_b - 3e-5, up_b + 3e-5, 1.0, 7.0, 0.072, 0.007, "pardo", "pardo", (1.0, 6.0)),
        ("S1b: Box edges directly relaxed +/-1e-5", low_b - 1e-5, up_b + 1e-5, 1.0, 7.0, 0.072, 0.007, "pardo", "pardo", (1.0, 6.0)),
        ("S2a: Na corner (p0=0.065, p1=0.005)", low_b, up_b, 1.0, 7.0, 0.065, 0.005, "pardo", "pardo", (1.0, 6.0)),
        ("S2b: Na corner (p0=0.065, p1=0.009)", low_b, up_b, 1.0, 7.0, 0.065, 0.009, "pardo", "pardo", (1.0, 6.0)),
        ("S2c: Na corner (p0=0.079, p1=0.005)", low_b, up_b, 1.0, 7.0, 0.079, 0.005, "pardo", "pardo", (1.0, 6.0)),
        ("S2d: Na corner (p0=0.079, p1=0.009)", low_b, up_b, 1.0, 7.0, 0.079, 0.009, "pardo", "pardo", (1.0, 6.0)),
        ("S3 : Iodine constant Q_I = 0.06", low_b, up_b, 1.0, 7.0, 0.072, 0.007, "pardo", "const0.06", (1.0, 6.0)),
        ("S4 : Old ANAIS constant 0.20 / 0.06", low_b, up_b, 1.0, 7.0, 0.072, 0.007, "const0.20", "const0.06", (1.0, 6.0)),
        ("S5 : Expanded support tD in (0.5, 10.0)", low_b, up_b, 0.5, 10.0, 0.072, 0.007, "pardo", "pardo", (1.0, 6.0)),
        ("S5a: Lower-only expansion tD in (0.5, 7.0)", low_b, up_b, 0.5, 7.0, 0.072, 0.007, "pardo", "pardo", (1.0, 6.0)),
        ("S5b: Upper-only expansion tD in (1.0, 10.0)", low_b, up_b, 1.0, 10.0, 0.072, 0.007, "pardo", "pardo", (1.0, 6.0)),
        ("S6 : Combined (0.5,10) + Na(0.065,0.005)", low_b, up_b, 0.5, 10.0, 0.065, 0.005, "pardo", "pardo", (1.0, 6.0)),
    ]
    print("Case | DAMA_OK | PrimalMin(cpd/ton/keV) | CertifiedDual(cpd/ton/keV) | MinMargin | >4.6?")
    s5_details = None
    for label, lb_c, ub_c, tmin_c, tmax_c, p0_c, p1_c, nam_c, im_c, aw_c in sec_cases:
        m_cnt = 38000 if (tmax_c - tmin_c) > 7.0 else 24000
        d_ok, p_c, d_c, mm_c, _, _, _, _, res_pc, tg_c = solve_primal_and_certified_dual(
            lb_c, ub_c, bins_a, bins_b,
            td_min=tmin_c, td_max=tmax_c, n_grid=25001, m_sub=m_cnt,
            p0=p0_c, p1=p1_c, na_mode=nam_c, i_mode=im_c, a_win=aw_c, tau=1e-4
        )
        flag = "YES" if d_c > 4.6 else "NO"
        print(f"{label:44s} | {str(d_ok):7s} | {p_c:22.8f} | {d_c:26.8f} | {mm_c:12.4e} | {flag}")
        if label.startswith("S5 :"):
            s5_details = (res_pc, tg_c)

    b_fixed_s1 = float(np.sum(np.where(lam_cert >= 0.0, lam_cert * (low_b - 3e-5), lam_cert * (up_b + 3e-5))))
    print(f"Conservative S1a bound keeping fixed Main lambda_cert: {b_fixed_s1:.8f} cpd/ton/keV (> 4.6)")
    if s5_details is not None:
        res_s5, tg_s5 = s5_details
        n_s5 = len(tg_s5)
        nz_s5 = np.where(res_s5.x > 1e-10)[0]
        print("Extremal grid lines for S5 Expanded support tD in (0.5, 10.0):")
        for idx_s5 in nz_s5:
            if idx_s5 < n_s5:
                td_v = tg_s5[idx_s5]
                e_v = td_v / 0.30
                ta_v = e_v * float(q_na_pardo(e_v))
                print(f"  Na: E_nr={e_v:9.4f} keVnr, tD={td_v:7.4f} keVee, tA={ta_v:7.4f} keVee, w={res_s5.x[idx_s5]:.8f} cpd/kg")
            else:
                td_v = tg_s5[idx_s5 - n_s5]
                e_v = td_v / 0.09
                ta_v = e_v * float(q_i_pardo(e_v))
                print(f"  I : E_nr={e_v:9.4f} keVnr, tD={td_v:7.4f} keVee, tA={ta_v:7.4f} keVee, w={res_s5.x[idx_s5]:.8f} cpd/kg")

    print("\n--- 6. RESOLUTION PROXY & PRINTED KERNEL DIAGNOSTICS ---")
    tg_b = np.linspace(1.0, 7.0, 601)
    kd_bus = np.zeros((10, len(tg_b)))
    for i in range(10):
        u_pts = np.linspace(bins_a[i], bins_b[i], 201)
        su = sigma_D_val(u_pts)[:, None]
        dens = np.exp(-0.5 * ((u_pts[:, None] - tg_b[None, :]) / su) ** 2) / (math.sqrt(2.0 * math.pi) * su)
        kd_bus[i] = np.trapezoid(dens, u_pts, axis=0) / 0.5
    ua_pts = np.linspace(1.0, 6.0, 1001)
    sua = sigma_A_val(ua_pts)[:, None]
    tana_b = (tg_b / 0.30) * q_na_pardo(tg_b / 0.30)
    tai_b = (tg_b / 0.09) * q_i_pardo(tg_b / 0.09)
    kana_bus = 1000.0 * np.trapezoid(
        np.exp(-0.5 * ((ua_pts[:, None] - tana_b[None, :]) / sua) ** 2) / (math.sqrt(2.0 * math.pi) * sua),
        ua_pts, axis=0
    ) / 5.0
    kai_bus = 1000.0 * np.trapezoid(
        np.exp(-0.5 * ((ua_pts[:, None] - tai_b[None, :]) / sua) ** 2) / (math.sqrt(2.0 * math.pi) * sua),
        ua_pts, axis=0
    ) / 5.0
    kd_bus_f = np.hstack([kd_bus, kd_bus])
    r_bus = linprog(
        np.concatenate([kana_bus, kai_bus]),
        A_ub=np.vstack([kd_bus_f, -kd_bus_f]),
        b_ub=np.concatenate([up_b, -low_b]),
        bounds=(0.0, None),
        method="highs",
    )
    print(f"Busoni printed sigma(E_ee) kernel on tD in (1, 7) (grid LP): min ANAIS = {float(r_bus.fun):.8f} cpd/ton/keV")

    for s_d, s_a in [(0.95, 1.00), (1.05, 1.00), (1.00, 0.95), (1.00, 1.05), (0.95, 1.05), (1.05, 0.95)]:
        tg_r = np.linspace(1.0, 7.0, 10001)
        kd_r = np.hstack([np.array([bin_resp(tg_r, s_d * sigma_D_val(tg_r), bins_a[i], bins_b[i]) for i in range(10)])] * 2)
        tana_r = (tg_r / 0.30) * q_na_pardo(tg_r / 0.30)
        tai_r = (tg_r / 0.09) * q_i_pardo(tg_r / 0.09)
        c_r = np.concatenate([
            1000.0 * bin_resp(tana_r, s_a * sigma_A_val(tana_r), 1.0, 6.0),
            1000.0 * bin_resp(tai_r, s_a * sigma_A_val(tai_r), 1.0, 6.0),
        ])
        res_r = linprog(c_r, A_ub=np.vstack([kd_r, -kd_r]), b_ub=np.concatenate([up_b, -low_b]), bounds=(0.0, None), method="highs")
        print(f"Width scaling (sigma_D * {s_d:.2f}, sigma_A * {s_a:.2f}): min ANAIS = {float(res_r.fun):.8f} cpd/ton/keV")

    print("\n--- 7. THEORETICAL PROJECTION: FUTURE 0.5 keVee THRESHOLD (NOT MEASURED DATA) ---")
    a_05_60_main = 0.0
    a_05_10_main = 0.0
    for sp, qd, td_v, w_v in atoms:
        e_v = td_v / qd
        ta_v = e_v * (float(q_na_pardo(e_v)) if sp == "Na" else float(q_i_pardo(e_v)))
        a_05_60_main += w_v * 1000.0 * bin_resp(ta_v, sigma_A_val(ta_v), 0.5, 6.0)
        a_05_10_main += w_v * 1000.0 * bin_resp(ta_v, sigma_A_val(ta_v), 0.5, 1.0)
    _, p_f1, d_f1, _, _, _, _, _, _, _ = solve_primal_and_certified_dual(
        low_b, up_b, bins_a, bins_b, td_min=1.0, td_max=7.0, a_win=(0.5, 6.0), tau=1e-4
    )
    _, p_f2, d_f2, _, _, _, _, _, _, _ = solve_primal_and_certified_dual(
        low_b, up_b, bins_a, bins_b, td_min=0.5, td_max=10.0, m_sub=38000, a_win=(0.5, 6.0), tau=1e-4
    )
    print(f"Main 4-line extremal spectrum transferred to (0.5, 6.0) keVee: {a_05_60_main:.8f} cpd/ton/keV")
    print(f"Main 4-line extremal spectrum transferred to (0.5, 1.0) keVee: {a_05_10_main:.8f} cpd/ton/keV")
    print(f"Re-minimized (0.5, 6.0) keVee over tD in (1.0, 7.0) : Primal = {p_f1:.8f}, CertifiedDual = {d_f1:.8f} cpd/ton/keV")
    print(f"Re-minimized (0.5, 6.0) keVee over tD in (0.5, 10.0): Primal = {p_f2:.8f}, CertifiedDual = {d_f2:.8f} cpd/ton/keV")


if __name__ == "__main__":
    main()
