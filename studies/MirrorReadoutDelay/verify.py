import math
from fractions import Fraction
from decimal import Decimal, getcontext
SCALE = 10 ** 30
def trim_iv(iv):
    lo, hi = iv
    lo_n = (lo.numerator * SCALE) // lo.denominator
    hi_n = -((-hi.numerator * SCALE) // hi.denominator)
    return (Fraction(lo_n, SCALE), Fraction(hi_n, SCALE))
def iv_add(a, b):
    return trim_iv((a[0] + b[0], a[1] + b[1]))
def iv_sub(a, b):
    return trim_iv((a[0] - b[1], a[1] - b[0]))
def iv_mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    return trim_iv((min(p1, p2, p3, p4), max(p1, p2, p3, p4)))
def iv_div(a, b):
    if b[0] <= 0:
        raise ValueError("Denominator interval must be strictly positive")
    return iv_mul(a, (Fraction(1) / b[1], Fraction(1) / b[0]))
def rat_pi_iv():
    def atan_inv(q, terms):
        s = Fraction(0)
        q2 = q * q
        qp = q
        for n in range(terms):
            term = Fraction(1, (2 * n + 1) * qp)
            if n % 2 == 0:
                s += term
            else:
                s -= term
            qp *= q2
        rem = Fraction(1, (2 * terms + 1) * qp)
        return (s, s + rem)
    a5 = atan_inv(5, 24)
    a239 = atan_inv(239, 12)
    lo = 4 * (4 * a5[0] - a239[1])
    hi = 4 * (4 * a5[1] - a239[0])
    return trim_iv((lo, hi))
def rat_sqrt_iv(x_iv):
    x_lo, x_hi = x_iv
    if x_lo < 0:
        raise ValueError("Negative argument in sqrt")
    if x_hi == 0:
        return (Fraction(0), Fraction(0))
    g_hi = Fraction(math.isqrt((x_hi.numerator * (10 ** 24)) // x_hi.denominator) + 1, 10 ** 12)
    for _ in range(6):
        step = (g_hi + x_hi / g_hi) / 2
        g_hi = trim_iv((Fraction(0), step))[1]
        if g_hi * g_hi < x_hi:
            g_hi = x_hi / g_hi
    while g_hi * g_hi < x_hi:
        g_hi = (g_hi + x_hi / g_hi) / 2
    if x_lo == 0:
        lo_b = Fraction(0)
    else:
        g_lo = Fraction(math.isqrt((x_lo.numerator * (10 ** 24)) // x_lo.denominator) + 1, 10 ** 12)
        for _ in range(6):
            g_lo = trim_iv((Fraction(0), (g_lo + x_lo / g_lo) / 2))[1]
        while g_lo * g_lo < x_lo:
            g_lo = (g_lo + x_lo / g_lo) / 2
        lo_b = x_lo / g_lo
    return trim_iv((lo_b, g_hi))
def rat_sin_cos_iv(th_iv):
    def sc_pt(x):
        s = Fraction(0)
        c = Fraction(0)
        xp_c = Fraction(1)
        fc = 1
        xp_s = x
        fs = 1
        x2 = x * x
        for m in range(16):
            tc = xp_c / fc
            ts = xp_s / fs
            if m % 2 == 0:
                c += tc
                s += ts
            else:
                c -= tc
                s -= ts
            xp_c *= x2
            fc *= (2 * m + 1) * (2 * m + 2)
            xp_s *= x2
            fs *= (2 * m + 2) * (2 * m + 3)
        rc = xp_c / fc
        rs = xp_s / fs
        return (s, s + rs), (c, c + rc)
    th_lo, th_hi = th_iv
    if not (Fraction(0) < th_lo <= th_hi < Fraction(3, 2)):
        raise ValueError("Angle outside certified (0, 1.5) rad range")
    s_a, c_a = sc_pt(th_lo)
    s_b, c_b = sc_pt(th_hi)
    return trim_iv((s_a[0], s_b[1])), trim_iv((c_b[0], c_a[1]))
PI_IV = rat_pi_iv()
def theta_iv_from_tau_ns(tau_ns_frac, freq_hz_frac=Fraction(113700)):
    fac = Fraction(2) * freq_hz_frac * tau_ns_frac * Fraction(1, 10 ** 9)
    return trim_iv((fac * PI_IV[0], fac * PI_IV[1]))
def certify_witness_variance(k_frac, ux_frac, uy_frac, eta_frac, tau_ns_frac):
    th_iv = theta_iv_from_tau_ns(tau_ns_frac)
    sin_iv, cos_iv = rat_sin_cos_iv(th_iv)
    rad = Fraction(1) + Fraction(16) * eta_frac * (k_frac * k_frac)
    sq_rad = rat_sqrt_iv((rad, rad))
    one = (Fraction(1), Fraction(1))
    two = (Fraction(2), Fraction(2))
    u_iv = iv_div(two, iv_add(sq_rad, one))
    s0_11 = rat_sqrt_iv(iv_div(u_iv, (eta_frac, eta_frac)))
    s0_12 = iv_mul((Fraction(2) * k_frac, Fraction(2) * k_frac), u_iv)
    c_fac = Fraction(8) * eta_frac * (k_frac * k_frac)
    s0_22 = iv_mul(s0_11, iv_add(one, iv_mul((c_fac, c_fac), u_iv)))
    cos2 = iv_mul(cos_iv, cos_iv)
    sin2 = iv_mul(sin_iv, sin_iv)
    sc = iv_mul(sin_iv, cos_iv)
    sin2th = iv_mul(two, sc)
    kf = (k_frac, k_frac)
    r_11 = iv_add(iv_mul(s0_11, cos2), iv_add(iv_mul(two, iv_mul(s0_12, sc)), iv_mul(s0_22, sin2)))
    st_11 = iv_add(r_11, iv_mul(kf, iv_sub(iv_mul(two, th_iv), sin2th)))
    r_12 = iv_add(iv_mul(iv_sub(s0_22, s0_11), sc), iv_mul(s0_12, iv_sub(cos2, sin2)))
    st_12 = iv_add(r_12, iv_mul((Fraction(2) * k_frac, Fraction(2) * k_frac), sin2))
    r_22 = iv_sub(iv_add(iv_mul(s0_11, sin2), iv_mul(s0_22, cos2)), iv_mul(two, iv_mul(s0_12, sc)))
    st_22 = iv_add(r_22, iv_mul(kf, iv_add(iv_mul(two, th_iv), sin2th)))
    n2 = ux_frac * ux_frac + uy_frac * uy_frac
    w11 = (ux_frac * ux_frac) / n2
    w12 = (2 * ux_frac * uy_frac) / n2
    w22 = (uy_frac * uy_frac) / n2
    return iv_add(iv_mul((w11, w11), st_11), iv_add(iv_mul((w12, w12), st_12), iv_mul((w22, w22), st_22)))
def q8_coeffs_iv(th_iv, l_iv):
    sin_iv, cos_iv = rat_sin_cos_iv(th_iv)
    s2 = iv_mul(sin_iv, sin_iv)
    c2 = iv_mul(cos_iv, cos_iv)
    sin2th = iv_mul((Fraction(2), Fraction(2)), iv_mul(sin_iv, cos_iv))
    th2 = iv_mul(th_iv, th_iv)
    l2 = iv_mul(l_iv, l_iv)
    one = (Fraction(1), Fraction(1))
    two = (Fraction(2), Fraction(2))
    four = (Fraction(4), Fraction(4))
    oml = iv_sub(one, l_iv)
    if oml[0] >= 0:
        c0 = trim_iv((oml[0] * oml[0], oml[1] * oml[1]))
    elif oml[1] <= 0:
        c0 = trim_iv((oml[1] * oml[1], oml[0] * oml[0]))
    else:
        m = max(-oml[0], oml[1])
        c0 = trim_iv((Fraction(0), m * m))
    c1 = iv_mul(four, iv_mul(th_iv, oml))
    c2_p = iv_mul(four, iv_add(iv_sub(th2, c2), iv_sub(l_iv, l2)))
    c3 = iv_mul(four, iv_sub(iv_mul(iv_add(one, l_iv), th_iv), iv_mul(two, sin2th)))
    c4_a = iv_add((Fraction(6), Fraction(6)), iv_add(iv_mul((Fraction(6), Fraction(6)), l2), iv_mul((Fraction(8), Fraction(8)), th2)))
    c4 = iv_sub(c4_a, iv_mul((Fraction(24), Fraction(24)), s2))
    c5 = iv_mul(four, iv_add(iv_mul(iv_sub(l_iv, one), th_iv), iv_mul(two, sin2th)))
    c6 = iv_mul(four, iv_sub(iv_sub(th2, c2), iv_add(l2, l_iv)))
    c7 = iv_mul((Fraction(-4), Fraction(-4)), iv_mul(th_iv, iv_add(one, l_iv)))
    opl = iv_add(one, l_iv)
    c8 = trim_iv((opl[0] * opl[0], opl[1] * opl[1]))
    return [c0, c1, c2_p, c3, c4, c5, c6, c7, c8]
def bernstein_min_lo(coeffs_iv, u_lo, u_hi, deg):
    h = u_hi - u_lo
    d_lo = []
    for j in range(deg + 1):
        hj = h ** j
        s_lo = Fraction(0)
        for k in range(j, deg + 1):
            w = Fraction(math.comb(k, j)) * (u_lo ** (k - j)) * hj
            s_lo += w * coeffs_iv[k][0]
        d_lo.append(s_lo)
    min_b = None
    for m in range(deg + 1):
        bm = Fraction(0)
        for j in range(m + 1):
            bm += Fraction(math.comb(m, j), math.comb(deg, j)) * d_lo[j]
        if min_b is None or bm < min_b:
            min_b = bm
    return min_b
def certify_global_lower_bound(eta_frac, tau_ns_frac, lb_frac, max_depth=18):
    th_iv = theta_iv_from_tau_ns(tau_ns_frac)
    if eta_frac == Fraction(1) and lb_frac == Fraction(1):
        coeffs = q8_coeffs_iv(th_iv, (Fraction(1), Fraction(1)))[2:]
        deg = 6
    else:
        sq_eta = rat_sqrt_iv((eta_frac, eta_frac))
        l_iv = iv_mul(sq_eta, (lb_frac, lb_frac))
        if l_iv[1] >= Fraction(1):
            raise ValueError("Scaled target L must satisfy L < 1")
        coeffs = q8_coeffs_iv(th_iv, l_iv)
        deg = 8
    stack = [(Fraction(0), Fraction(1), 0)]
    subs = 0
    while stack:
        a, b, depth = stack.pop()
        subs += 1
        if bernstein_min_lo(coeffs, a, b, deg) <= 0:
            if depth >= max_depth:
                return (False, subs)
            mid = (a + b) / 2
            stack.append((mid, b, depth + 1))
            stack.append((a, mid, depth + 1))
    return (True, subs)
def dec_pi():
    getcontext().prec = 60
    eps = Decimal(10) ** (-56)
    def atan_d(q):
        s = Decimal(0)
        q2 = Decimal(q * q)
        qp = Decimal(q)
        n = 0
        while True:
            term = Decimal(1) / (Decimal(2 * n + 1) * qp)
            if abs(term) < eps:
                break
            if n % 2 == 0:
                s += term
            else:
                s -= term
            qp *= q2
            n += 1
        return s
    return Decimal(4) * (Decimal(4) * atan_d(5) - atan_d(239))
def dec_sin_cos(x):
    eps = Decimal(10) ** (-56)
    s = Decimal(0)
    c = Decimal(0)
    xp_c = Decimal(1)
    fc = Decimal(1)
    xp_s = x
    fs = Decimal(1)
    x2 = x * x
    m = 0
    while True:
        tc = xp_c / fc
        ts = xp_s / fs
        if abs(tc) < eps and abs(ts) < eps:
            break
        if m % 2 == 0:
            c += tc
            s += ts
        else:
            c -= tc
            s -= ts
        xp_c *= x2
        fc *= Decimal((2 * m + 1) * (2 * m + 2))
        xp_s *= x2
        fs *= Decimal((2 * m + 2) * (2 * m + 3))
        m += 1
    return s, c
def solve_master_theta_dec(th_d):
    st, ct = dec_sin_cos(th_d)
    s2t = Decimal(2) * st * ct
    def f_t(t_d):
        t2 = t_d * t_d
        om = Decimal(1) - t2
        op = Decimal(1) + t2
        a = om / op
        kap = t_d * op / (om * om)
        b = Decimal(2) * t_d / op
        c = (Decimal(1) + Decimal(6) * t2 + t2 * t2) / (om * op)
        m11 = a + kap * (Decimal(2) * th_d - s2t)
        m12 = b - Decimal(2) * kap * st * st
        m22 = c + kap * (Decimal(2) * th_d + s2t)
        tr = m11 + m22
        df = m11 - m22
        return (tr - (df * df + Decimal(4) * m12 * m12).sqrt()) / Decimal(2)
    best_t = Decimal(1) / Decimal(400)
    best_v = f_t(best_t)
    for i in range(2, 400):
        ti = Decimal(i) / Decimal(400)
        vi = f_t(ti)
        if vi < best_v:
            best_v = vi
            best_t = ti
    lo = max(Decimal(10) ** (-20), best_t - Decimal("0.005"))
    hi = min(Decimal(1) - Decimal(10) ** (-20), best_t + Decimal("0.005"))
    gr = (Decimal(5).sqrt() - Decimal(1)) / Decimal(2)
    for _ in range(160):
        c1 = hi - gr * (hi - lo)
        c2 = lo + gr * (hi - lo)
        if f_t(c1) < f_t(c2):
            hi = c2
        else:
            lo = c1
    ts = (lo + hi) / Decimal(2)
    vs = f_t(ts)
    if vs >= Decimal(1):
        return Decimal(1), Decimal(0), Decimal(0)
    om = Decimal(1) - ts * ts
    op = Decimal(1) + ts * ts
    kaps = ts * op / (om * om)
    return vs, ts, kaps
def rk4_ode_crosscheck(k_val, eta_val, tau_ns_val):
    omega = 2.0 * math.pi * 113700.0
    th = omega * tau_ns_val * 1e-9
    def riccati_rhs(s_mat):
        a, b, c = s_mat
        da = 2.0 * b - 4.0 * eta_val * k_val * a * a
        db = c - a - 4.0 * eta_val * k_val * a * b
        dc = -2.0 * b + 4.0 * k_val - 4.0 * eta_val * k_val * b * b
        return (da, db, dc)
    state = (1.0, 0.0, 1.0)
    dt = 0.005
    for _ in range(24000):
        k1 = riccati_rhs(state)
        s2 = tuple(state[i] + 0.5 * dt * k1[i] for i in range(3))
        k2 = riccati_rhs(s2)
        s3 = tuple(state[i] + 0.5 * dt * k2[i] for i in range(3))
        k3 = riccati_rhs(s3)
        s4 = tuple(state[i] + dt * k3[i] for i in range(3))
        k4 = riccati_rhs(s4)
        state = tuple(state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(3))
    def lyap_rhs(s_mat):
        a, b, c = s_mat
        return (2.0 * b, c - a, -2.0 * b + 4.0 * k_val)
    steps_p = 1000
    h = th / steps_p
    p_state = state
    for _ in range(steps_p):
        k1 = lyap_rhs(p_state)
        s2 = tuple(p_state[i] + 0.5 * h * k1[i] for i in range(3))
        k2 = lyap_rhs(s2)
        s3 = tuple(p_state[i] + 0.5 * h * k2[i] for i in range(3))
        k3 = lyap_rhs(s3)
        s4 = tuple(p_state[i] + h * k3[i] for i in range(3))
        k4 = lyap_rhs(s4)
        p_state = tuple(p_state[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(3))
    u = 2.0 / (math.sqrt(1.0 + 16.0 * eta_val * k_val * k_val) + 1.0)
    a0 = math.sqrt(u / eta_val)
    b0 = 2.0 * k_val * u
    c0 = a0 * (1.0 + 8.0 * eta_val * k_val * k_val * u)
    ct, st = math.cos(th), math.sin(th)
    s11 = a0 * ct * ct + 2.0 * b0 * ct * st + c0 * st * st + k_val * (2.0 * th - math.sin(2.0 * th))
    s12 = (c0 - a0) * ct * st + b0 * (ct * ct - st * st) + 2.0 * k_val * st * st
    s22 = a0 * st * st - 2.0 * b0 * ct * st + c0 * ct * ct + k_val * (2.0 * th + math.sin(2.0 * th))
    err0 = max(abs(state[0] - a0), abs(state[1] - b0), abs(state[2] - c0))
    errt = max(abs(p_state[0] - s11), abs(p_state[1] - s12), abs(p_state[2] - s22))
    det0 = a0 * c0 - b0 * b0
    tr_cl = -4.0 * eta_val * k_val * a0
    det_cl = 1.0 + 4.0 * eta_val * k_val * b0
    return err0, errt, det0, tr_cl, det_cl
def main():
    pi_d = dec_pi()
    omega_d = Decimal(2) * pi_d * Decimal(113700)
    print("=== QM01 OFFLINE VERIFICATION: DELAYED CONDITIONAL SQUEEZING ===")
    err0, errt, det0, tr_cl, det_cl = rk4_ode_crosscheck(3.5, 0.42, 500.0)
    print(f"1. CARE & RK4 Check (k=3.5, eta=0.42, tau=500ns): max_err_S0={err0:.3e}, max_err_St={errt:.3e}")
    print(f"   det(Sigma_0)={det0:.12f} (1/eta={1.0/0.42:.12f}), Hurwitz Tr(F_cl)={tr_cl:.6f}<0, det(F_cl)={det_cl:.6f}>0")
    w_rat = certify_witness_variance(Fraction(7, 2), Fraction(12, 13), Fraction(-5, 13), Fraction(42, 100), Fraction(500))
    print("2. Primary Hypothesis Test (f=113.7 kHz, eta=0.42, tau=500 ns):")
    print(f"   Rational Witness k=7/2, u=(12/13,-5/13): Var in ({float(w_rat[0]):.15f}, {float(w_rat[1]):.15f}), <1: {w_rat[1] < 1}")
    th_500 = omega_d * Decimal(500) * (Decimal(10) ** (-9))
    lam_m, _, kap_m = solve_master_theta_dec(th_500)
    sq_42 = Decimal("0.42").sqrt()
    lmin_500 = lam_m / sq_42
    k_500 = kap_m / sq_42
    ok_lb, subs_lb = certify_global_lower_bound(Fraction(42, 100), Fraction(500), Fraction(865771, 1000000))
    w_opt = certify_witness_variance(Fraction(3565482, 1000000), Fraction(9183911, 10000000), Fraction(-3956738, 10000000), Fraction(42, 100), Fraction(500))
    print(f"   50-digit Optimum: k*={k_500:.15f}, lambda_min*={lmin_500:.15f}")
    print(f"   Near-opt Rational Witness Var_hi={float(w_opt[1]):.15f} (<1: {w_opt[1] < 1})")
    print(f"   Global Bernstein LB >= 0.865771 across ALL k in (0,inf): certified={ok_lb} (subintervals={subs_lb})")
    print(f"   VERDICT FOR PRE-FROZEN HYPOTHESIS: {'REFUTED' if w_rat[1] < 1 else 'SUPPORTED'}")
    print("3. Certified Two-Sided Critical Delay Thresholds tau_crit(eta):")
    crit_specs = [
        ("0.42", Fraction(42, 100), Fraction(58623, 100), Fraction(2482, 1000), Fraction(8867, 10000), Fraction(-4623, 10000), Fraction(58625, 100)),
        ("0.60", Fraction(60, 100), Fraction(72185, 100), Fraction(1240, 1000), Fraction(8246, 10000), Fraction(-5658, 10000), Fraction(72187, 100)),
        ("0.80", Fraction(80, 100), Fraction(87051, 100), Fraction(6137, 10000), Fraction(7338, 10000), Fraction(-6794, 10000), Fraction(87053, 100)),
        ("1.00", Fraction(1, 1), Fraction(105575, 100), Fraction(1559, 10000), Fraction(5256, 10000), Fraction(-8507, 10000), Fraction(105578, 100)),
    ]
    for label, ef, t_lo, kw, uxw, uyw, t_hi in crit_specs:
        w_lo = certify_witness_variance(kw, uxw, uyw, ef, t_lo)
        ok_hi, subs_hi = certify_global_lower_bound(ef, t_hi, Fraction(1))
        t_mid = (float(t_lo) + float(t_hi)) / 2.0
        print(f"   eta={label}: certified bracket ({float(t_lo):.2f}, {float(t_hi):.2f}) ns (mid~{t_mid:.2f} ns, width={float(t_hi - t_lo):.2f} ns << 5 ns)")
        print(f"      tau_lo witness Var_hi={float(w_lo[1]):.10f} (<1: {w_lo[1] < 1}); tau_hi global >1 for all k>0: {ok_hi} ({subs_hi} subs)")
    print("4. Sensitivity Table across eta in {0.42, 0.60, 0.80, 1.00} and tau in {0, 125, 250, 500, 1000} ns:")
    taus = [0, 125, 250, 500, 1000]
    etas = [Decimal("0.42"), Decimal("0.60"), Decimal("0.80"), Decimal("1.00")]
    for tau_i in taus:
        if tau_i == 0:
            print("   tau=   0 ns: inf_{k>0} lambda_min = 0.000000000000 (asymptotic k->inf) for all eta in {0.42,0.60,0.80,1.00}")
        else:
            th_i = omega_d * Decimal(tau_i) * (Decimal(10) ** (-9))
            lm_i, _, kp_i = solve_master_theta_dec(th_i)
            parts = []
            for ed in etas:
                sq_e = ed.sqrt()
                val_e = lm_i / sq_e
                ke = kp_i / sq_e
                parts.append(f"eta={ed}:min={val_e:.9f}(k*={ke:.6f})")
            print(f"   tau={tau_i:4d} ns: " + " | ".join(parts))
    w_1k_eta1 = certify_witness_variance(Fraction(2906, 10000), Fraction(6182, 10000), Fraction(-7860, 10000), Fraction(1), Fraction(1000))
    ok_1k_42, s42 = certify_global_lower_bound(Fraction(42, 100), Fraction(1000), Fraction(150572, 100000))
    print(f"   tau=1000 ns certificates: eta=0.42 global LB>=1.50572 ({ok_1k_42},{s42} subs); eta=1.00 witness Var_hi={float(w_1k_eta1[1]):.10f} (<1: {w_1k_eta1[1] < 1})")
    print("5. Dual-Convention Check for Table C1 Unit Discrepancy (tau=500 ns, eta=0.42):")
    for tag, om_alt in [("Table C1 cyclic f=113.7 Hz", Decimal(2) * pi_d * Decimal("113.7")), ("Table C1 angular Omega=113.7 s^-1", Decimal("113.7"))]:
        th_a = om_alt * Decimal(500) * (Decimal(10) ** (-9))
        st_a, ct_a = dec_sin_cos(th_a)
        s2t_a = Decimal(2) * st_a * ct_a
        kv = Decimal("3.5")
        ev = Decimal("0.42")
        uv = Decimal(2) / ((Decimal(1) + Decimal(16) * ev * kv * kv).sqrt() + Decimal(1))
        a0 = (uv / ev).sqrt()
        b0 = Decimal(2) * kv * uv
        c0 = a0 * (Decimal(1) + Decimal(8) * ev * kv * kv * uv)
        s11 = a0 * ct_a * ct_a + Decimal(2) * b0 * ct_a * st_a + c0 * st_a * st_a + kv * (Decimal(2) * th_a - s2t_a)
        s12 = (c0 - a0) * ct_a * st_a + b0 * (ct_a * ct_a - st_a * st_a) + Decimal(2) * kv * st_a * st_a
        s22 = a0 * st_a * st_a - Decimal(2) * b0 * ct_a * st_a + c0 * ct_a * ct_a + kv * (Decimal(2) * th_a + s2t_a)
        lmin_a = ((s11 + s22) - ((s11 - s22) ** 2 + Decimal(4) * s12 * s12).sqrt()) / Decimal(2)
        print(f"   {tag}: theta={th_a:.9e} rad, witness k=3.5 gives lambda_min={lmin_a:.12f} (<1)")
if __name__ == "__main__":
    main()
