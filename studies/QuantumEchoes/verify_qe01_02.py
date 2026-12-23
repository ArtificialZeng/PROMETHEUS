import math
from fractions import Fraction

# ==============================================================================
# verify_qe01_02.py
# Standalone Pure-Python-3 Verification Script for [Research QE01 / 02]
# Dependencies: Python 3 standard library ONLY (fractions, math)
# ==============================================================================

W_STRS = [
    "-0.0197823419", "-0.0062374553", "-0.000405516024", "-0.00238081877", "-0.00134015717",
    "-0.00612329196", "-0.000549156639", "-0.00900327001", "-0.0230144186", "-0.0163965274",
    "-0.002767769", "-0.0112212309", "-0.00391379963", "-0.000742306038", "-0.00236779015",
    "-0.000951741222", "0.00134846292", "-0.00258031963", "-0.00489176096", "-0.014772509",
    "-0.00102828441", "-0.0118990453", "0.00219630084", "-0.0122767126", "-0.00227919548",
    "-0.00357863819", "-0.0136587242", "-0.000225883825", "-0.0194146089", "-0.00264578848",
    "-0.00281841779", "-0.00302589868", "0.000138917738", "-0.00414522062", "7.94746263e-05",
    "0.00197237131", "-0.0107854234", "-0.0134290947", "-0.00590620245", "-0.00317409932",
    "-0.0148773895", "-0.000767874719", "-0.0228698009", "-0.00227088973", "0.000920635374",
    "-0.00304251018", "-0.0197917877", "-0.0115630696", "-0.00343092613", "-0.00808524036",
]

GRID_Y_RAW = {
    -10: "295.531269",
    -20: "275.715204",
    -30: "255.895238",
      0: "315.351235",
}
TRANSFORM_MATRIX = ("1.0012", "0", "0", "-1.0012", "54", "390.882")

BLACK_D = (
    "M 52.031312 276.144377 L 55.105748 302.991067 L 58.176282 314.547512 L 61.246816 310.634239 "
    "L 64.321252 312.694267 L 67.391786 303.217358 L 70.46232 314.262697 L 73.536756 297.509364 "
    "L 76.60729 269.738002 L 79.681726 282.855074 L 82.75226 309.86563 L 85.822794 293.112296 "
    "L 88.89723 307.594917 L 91.967764 313.880344 L 95.038298 310.657648 L 98.112733 313.466777 "
    "L 101.183268 318.023809 L 104.257703 310.240181 L 107.328237 305.655838 L 110.398771 286.073868 "
    "L 113.473207 313.314616 L 116.543741 291.770157 L 119.614275 319.705385 L 122.688711 291.021056 "
    "L 125.759245 310.833219 L 128.833681 308.258184 L 131.904215 288.282155 L 134.974749 314.906456 "
    "L 138.049185 276.87397 L 141.119719 310.107527 L 144.190253 309.768091 L 147.264689 309.354525 "
    "L 150.335223 315.628246 L 153.409658 307.138434 L 156.480193 315.511199 L 159.550727 319.260606 "
    "L 162.625162 293.974543 L 165.695696 288.734737 L 168.766231 303.64653 L 171.840666 309.061907 "
    "L 174.9112 285.867084 L 177.985636 313.829623 L 181.05617 270.026718 L 184.126704 310.852727 "
    "L 187.20114 317.177169 L 190.271674 309.323312 L 193.342208 276.124869 L 196.416644 292.433424 "
    "L 199.487178 308.550802 L 202.561614 299.327495"
)

RED_D = (
    "M 52.031312 260.787805 L 55.105748 303.166638 L 58.176282 313.661856 L 61.246816 309.834417 "
    "L 64.321252 313.915458 L 67.391786 302.542387 L 70.46232 315.226385 L 73.536756 291.70383 "
    "L 76.60729 280.88088 L 79.681726 270.011112 L 82.75226 313.029802 L 85.822794 290.3851 "
    "L 88.89723 304.333206 L 91.967764 312.908853 L 95.038298 298.461346 L 98.112733 312.112933 "
    "L 101.183268 314.602134 L 104.257703 299.584998 L 107.328237 300.497965 L 110.398771 278.594562 "
    "L 113.473207 314.687968 L 116.543741 274.263821 L 119.614275 312.744987 L 122.688711 279.015931 "
    "L 125.759245 312.936164 L 128.833681 300.501867 L 131.904215 285.703219 L 134.974749 310.029496 "
    "L 138.049185 260.120636 L 141.119719 313.962277 L 144.190253 314.81672 L 147.264689 310.361129 "
    "L 150.335223 311.566714 L 153.409658 290.790863 L 156.480193 313.509695 L 159.550727 313.884245 "
    "L 162.625162 293.720941 L 165.695696 283.924104 L 168.766231 305.878227 L 171.840666 310.501586 "
    "L 174.9112 280.003028 L 177.985636 312.924459 L 181.05617 279.901587 L 184.126704 310.852727 "
    "L 187.20114 313.74769 L 190.271674 315.292711 L 193.342208 252.707657 L 196.416644 288.875194 "
    "L 199.487178 309.612028 L 202.561614 301.235361"
)

def check(cond, msg):
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + msg)

def parse_svg_path_exact(d_str, matrix_tuple):
    a_m, b_m, c_m, d_m, e_m, f_m = [Fraction(s) for s in matrix_tuple]
    tokens = d_str.replace("M", " ").replace("L", " ").split()
    check(len(tokens) == 100, f"expected 100 tokens, got {len(tokens)}")
    xs_raw = [Fraction(tokens[2*i]) for i in range(50)]
    ys_raw = [Fraction(tokens[2*i + 1]) for i in range(50)]
    xs_svg = [a_m * x + c_m * y + e_m for x, y in zip(xs_raw, ys_raw)]
    ys_svg = [b_m * x + d_m * y + f_m for x, y in zip(xs_raw, ys_raw)]
    return xs_raw, ys_raw, xs_svg, ys_svg

def rational_sqrt_bounds(q, denom=10**9):
    check(q >= 0, "negative argument to rational_sqrt_bounds")
    scaled = (q.numerator * (denom * denom)) // q.denominator
    k = math.isqrt(scaled)
    low = Fraction(k, denom)
    while low * low > q:
        k -= 1
        low = Fraction(k, denom)
    k_up = k
    up = Fraction(k_up, denom)
    while up * up < q:
        k_up += 1
        up = Fraction(k_up, denom)
    check(low * low <= q <= up * up, "sqrt outward bound failure")
    return low, up

print("=== [1] SVG VECTOR DECODING & ZENODO WILLOW ALIGNMENT CHECK ===")
w_exact = [Fraction(s) for s in W_STRS]
N = 50
check(len(w_exact) == N, "Willow array length != 50")

a_m, _, _, d_m, _, f_m = [Fraction(s) for s in TRANSFORM_MATRIX]
grid_Y = {k: d_m * Fraction(v) + f_m for k, v in GRID_Y_RAW.items()}
xb_raw, yb_raw, xb_svg, yb_svg = parse_svg_path_exact(BLACK_D, TRANSFORM_MATRIX)
xr_raw, yr_raw, xr_svg, yr_svg = parse_svg_path_exact(RED_D, TRANSFORM_MATRIX)

check(xb_svg == xr_svg, "Black and red x-coordinates differ")
check(all(xb_svg[i] < xb_svg[i+1] for i in range(N - 1)), "x-coordinates not strictly increasing")

for k in [0, -10, -20, -30]:
    y256 = float(grid_Y[k] * 256)
    print(f"  Grid {k:3d}e-3: y_raw={GRID_Y_RAW[k]}, Y_svg={float(grid_Y[k]):.6f} pt (256*Y_svg={y256:.4f})")

Y0, Ym30 = grid_Y[0], grid_Y[-30]
scale_0_30 = Fraction(-30, 1000) / (Ym30 - Y0)
w_dec_0_30 = [(Y - Y0) * scale_0_30 for Y in yb_svg]
a_dec_0_30 = [(Y - Y0) * scale_0_30 for Y in yr_svg]

grid_keys = [0, -10, -20, -30]
a_all_calibs = []
max_black_err_any_pair = Fraction(0)
for idx1 in range(len(grid_keys)):
    for idx2 in range(idx1 + 1, len(grid_keys)):
        k1, k2 = grid_keys[idx1], grid_keys[idx2]
        val1, val2 = Fraction(k1, 1000), Fraction(k2, 1000)
        Y1, Y2 = grid_Y[k1], grid_Y[k2]
        slope_12 = (val2 - val1) / (Y2 - Y1)
        w_c = [val1 + (Y - Y1) * slope_12 for Y in yb_svg]
        a_c = [val1 + (Y - Y1) * slope_12 for Y in yr_svg]
        err_c = max(abs(wc - w) for wc, w in zip(w_c, w_exact))
        if err_c > max_black_err_any_pair:
            max_black_err_any_pair = err_c
        a_all_calibs.append(a_c)

max_black_err_0_30 = max(abs(wd - w) for wd, w in zip(w_dec_0_30, w_exact))
max_calib_spread_a = max(
    max(ac[i] for ac in a_all_calibs) - min(ac[i] for ac in a_all_calibs)
    for i in range(N)
)
print(f"  x-axis alignment: 50/50 exact match, strictly ordered Circuit IDs 0..49")
print(f"  Max |w_decoded - w_zenodo| (0..-30 span): {float(max_black_err_0_30):.8e} raw ({float(max_black_err_0_30*1000):.6f} x 10^-3)")
print(f"  Max |w_decoded - w_zenodo| (all 6 grid pairs): {float(max_black_err_any_pair):.8e} raw ({float(max_black_err_any_pair*1000):.6f} x 10^-3)")
print(f"  Max red-line spread across all 6 grid pairs: {float(max_calib_spread_a):.8e} raw ({float(max_calib_spread_a*1000):.6f} x 10^-3)")
mu_a_0_30 = sum(a_dec_0_30) / N
sd_a_0_30 = math.sqrt(float(sum((x - mu_a_0_30)**2 for x in a_dec_0_30) / N))
print(f"  Decoded RQR Nq=43 (0..-30 span): mean={float(mu_a_0_30)*1e3:.4f}e-3, pop_sd={sd_a_0_30*1e3:.4f}e-3, L2_norm={math.sqrt(float(sum(x*x for x in a_dec_0_30)))*1e3:.4f}e-3")
print("  Decoded a_i (x 10^-3) [0..49]:")
for row_start in range(0, N, 10):
    vals_str = ", ".join(f"{float(a_dec_0_30[i])*1e3:7.4f}" for i in range(row_start, row_start + 10))
    print(f"    [{row_start:2d}..{row_start+9:2d}]: {vals_str}")

def get_a_up_sq(eps_raw):
    out = []
    for i in range(N):
        lo = min(ac[i] for ac in a_all_calibs) - eps_raw
        hi = max(ac[i] for ac in a_all_calibs) + eps_raw
        m = max(abs(lo), abs(hi))
        out.append(m * m)
    return out

print("\n=== [2] WILLOW MOMENTS & THREE ENVELOPES STRICT-INTERIOR FEASIBILITY ===")
mu_w_exact = sum(w_exact) / N
w_tilde = [wi - mu_w_exact for wi in w_exact]
S_ww = sum(wt * wt for wt in w_tilde)
pop_sd_w_flt = math.sqrt(float(S_ww) / N)
sample_sd_w_flt = math.sqrt(float(S_ww) / (N - 1))
rmse_a_w = math.sqrt(float(sum((a_dec_0_30[i] - w_exact[i])**2 for i in range(N)) / N))
rho_a_w = float(sum((a_dec_0_30[i] - mu_a_0_30) * w_tilde[i] for i in range(N))) / (N * sd_a_0_30 * pop_sd_w_flt)
snr_a_w = 1.0 / math.sqrt(2.0 * (1.0 - rho_a_w))
print(f"  Willow mean*1000 = {float(mu_w_exact)*1e3:.6f} (Table S3: -6.40)")
print(f"  Willow pop_sd*1000 (denom 50) = {pop_sd_w_flt*1e3:.6f} (Table S3: 6.85)")
print(f"  Willow sample_sd*1000 (denom 49) = {sample_sd_w_flt*1e3:.6f} (confirms denom 50)")
print(f"  Decoded RQR Nq=43 vs Willow: rho={rho_a_w:.6f}, SNR={snr_a_w:.4f}, RMSE={rmse_a_w*1e3:.4f}e-3")

w_flt = [float(x) for x in w_exact]
a_flt = [float(x) for x in a_dec_0_30]
mu_w_f = float(mu_w_exact)
sd_w_f = pop_sd_w_flt
u1 = [1.0 / math.sqrt(N)] * N
u2 = [(x - mu_w_f) / (math.sqrt(N) * sd_w_f) for x in w_flt]

def dot(u, v):
    return sum(x * y for x, y in zip(u, v))

def norm2(u):
    return math.sqrt(dot(u, u))

def proj_perp_1_w(v):
    d1 = dot(v, u1)
    d2 = dot(v, u2)
    return [v[i] - d1 * u1[i] - d2 * u2[i] for i in range(N)]

def build_b(mu_b, sd_b, snr, dir_vec):
    rho = 1.0 - 1.0 / (2.0 * snr * snr)
    z_raw = proj_perp_1_w(dir_vec)
    zn = norm2(z_raw)
    z_hat = [x / zn for x in z_raw]
    R = math.sqrt(N) * sd_b * math.sqrt(1.0 - rho * rho)
    return [
        math.sqrt(N) * mu_b * u1[i] + math.sqrt(N) * sd_b * rho * u2[i] + R * z_hat[i]
        for i in range(N)
    ]

def stats_vs_w(b):
    mu = sum(b) / N
    sd = math.sqrt(sum((x - mu)**2 for x in b) / N)
    rho = sum((b[i] - mu) * (w_flt[i] - mu_w_f) for i in range(N)) / (N * sd * sd_w_f)
    snr = 1.0 / math.sqrt(2.0 * (1.0 - rho))
    rmse = math.sqrt(sum((b[i] - w_flt[i])**2 for i in range(N)) / N)
    return mu, sd, snr, rmse

b_S3 = build_b(-0.023220, 0.017820, 2.2400, a_flt)
b_TabI = build_b(-0.0232235, 0.0178235, 2.23965, a_flt)
for label, b_vec, rmse_lo, rmse_hi in [
    ("Envelope 1 (Table S3: 20.68e-3)", b_S3, 20.675, 20.685),
    ("Envelope 2 (Table I : 2.069e-2)", b_TabI, 20.685, 20.695),
    ("Envelope 3 (Joint [20.675,20.695]e-3, pt 1)", b_S3, 20.675, 20.695),
    ("Envelope 3 (Joint [20.675,20.695]e-3, pt 2)", b_TabI, 20.675, 20.695),
]:
    mu, sd, snr, rmse = stats_vs_w(b_vec)
    check(-23.225 < mu*1e3 < -23.215, f"{label} mean out of bounds")
    check(17.815 < sd*1e3 < 17.825, f"{label} sd out of bounds")
    check(2.2395 < snr < 2.2405, f"{label} snr out of bounds")
    check(rmse_lo < rmse*1e3 < rmse_hi, f"{label} rmse {rmse*1e3} not in ({rmse_lo},{rmse_hi})")
    margin_min = min(
        mu*1e3 - (-23.225), (-23.215) - mu*1e3,
        sd*1e3 - 17.815, 17.825 - sd*1e3,
        (snr - 2.2395)*10, (2.2405 - snr)*10,
        rmse*1e3 - rmse_lo, rmse_hi - rmse*1e3
    )
    print(f"  PASS {label}: mean={mu*1e3:.5f}e-3, sd={sd*1e3:.5f}e-3, SNR={snr:.5f}, RMSE={rmse*1e3:.5f}e-3 (min interior margin={margin_min:.5f} > 0)")

print("\n=== [3] EXACT RATIONAL CERTIFICATE A (ALL 50 CIRCUITS, THRESHOLD > 1/3) ===")
mu_b_abs_min = Fraction("0.023215")
sd_b_min = Fraction("0.017815")
norm_b_sq_min = N * (mu_b_abs_min**2 + sd_b_min**2)
Lb, _ = rational_sqrt_bounds(norm_b_sq_min)

for eps_str in ["0.00010", "0.00020", "0.00050"]:
    eps_raw = Fraction(eps_str)
    a_up_sq = get_a_up_sq(eps_raw)
    norm_a_sq_max = sum(a_up_sq)
    check(norm_b_sq_min > 4 * norm_a_sq_max, f"Cert A failed at eps={eps_str}")
    _, Ua = rational_sqrt_bounds(norm_a_sq_max)
    check(Lb * Lb <= norm_b_sq_min and norm_a_sq_max <= Ua * Ua, "Cert A sqrt bounds")
    r_A_cert = (Lb - Ua) / (Lb + Ua)
    check(r_A_cert > Fraction(1, 3), "Cert A ratio <= 1/3")
    print(f"  PASS eps=+/-{eps_str} raw (+/-{float(eps_raw)*1e3:.2f} axis units): "
          f"||b||_2^2 >= {float(norm_b_sq_min):.8f} > 4*||a||_2^2 <= {float(4*norm_a_sq_max):.8f}; "
          f"certified rational lower bound = {float(r_A_cert):.6f} > 1/3 (0.333333)")

print("\n=== [4] EXACT RATIONAL NON-ENUMERATION CERTIFICATE B (ANY 45 CIRCUITS, THRESHOLD > 1/4) ===")
W_low, W_up = rational_sqrt_bounds(S_ww)
K_low, K_up = rational_sqrt_bounds(Fraction(N))

mu_b_min, mu_b_max = Fraction("-0.023225"), Fraction("-0.023215")
sd_b_max = Fraction("0.017825")
snr_min, snr_max = Fraction("2.2395"), Fraction("2.2405")

rho_min = 1 - Fraction(1, 2) / (snr_min * snr_min)
rho_max = 1 - Fraction(1, 2) / (snr_max * snr_max)
check(0 < rho_min < rho_max < 1, "rho bounds invalid")

R_max_sq = N * (sd_b_max ** 2) * (1 - rho_min ** 2)
_, R_up = rational_sqrt_bounds(R_max_sq)

gamma_min = (K_low * sd_b_min * rho_min) / W_up
gamma_max = (K_up * sd_b_max * rho_max) / W_low

mu_nom = Fraction("-0.02322")
gamma_nom = Fraction(2342, 1000)
q_vec = [-(mu_nom + gamma_nom * wt) for wt in w_tilde]
q_sq = [qi * qi for qi in q_vec]
Q2 = sum(q_sq)
Q_low, Q_up = rational_sqrt_bounds(Q2)

d_mu_max = max(abs(mu_b_min - mu_nom), abs(mu_b_max - mu_nom))
d_gamma_max = max(abs(gamma_min - gamma_nom), abs(gamma_max - gamma_nom))
delta_b0_sq_max = N * (d_mu_max ** 2) + (d_gamma_max ** 2) * S_ww
_, Delta_up = rational_sqrt_bounds(delta_b0_sq_max)

Y_min = sum(sorted(q_sq)[:45])
check(Y_min > 0, "Y_min <= 0")
s1, _ = rational_sqrt_bounds(Y_min)
s2 = Q_low
check(s1 * s1 <= Y_min and s2 * s2 <= Q2, "Secant endpoint check failed")
k_sec = (s2 - s1) / (Q2 - Y_min)
c_sec = s1 - k_sec * Y_min
kappa_up = R_up / Q_low
v0 = Fraction(9, 100)
x0 = Fraction(6, 100)

print(f"  Rational constants (raw physical units): ||q||_2 >= {float(Q_low):.6f}, R_up = {float(R_up):.6f}, "
      f"Delta_up = {float(Delta_up):.8f}, sqrt(Y_min) >= {float(s1):.6f}, v0 = {v0}, x0 = {x0}")

for eps_str, r0_list in [
    ("0.00010", [Fraction(1, 4), Fraction(269, 1000)]),
    ("0.00020", [Fraction(1, 4)]),
    ("0.00050", [Fraction(1, 4)]),
]:
    eps_raw = Fraction(eps_str)
    a_up_sq = get_a_up_sq(eps_raw)
    for r0 in r0_list:
        c0 = (1 + r0) / (1 - r0)
        alpha = k_sec + kappa_up / (2 * v0)
        beta = c0 / (2 * x0)
        C_const = (
            c_sec
            - Delta_up
            - kappa_up * (v0 / 2 + Q2 / (2 * v0))
            - c0 * (x0 / 2)
        )
        weights = [alpha * q_sq[i] - beta * a_up_sq[i] for i in range(N)]
        idx_sorted = sorted(range(N), key=lambda i: weights[i])
        kept_45 = idx_sorted[:45]
        top_5 = idx_sorted[45:]
        min_sum_45 = sum(weights[i] for i in kept_45)
        cert_margin = C_const + min_sum_45
        check(cert_margin > 0, f"Cert B margin <= 0 for eps={eps_str}, r0={r0}: {float(cert_margin)}")
        print(f"  PASS eps=+/-{eps_str} raw, threshold r0={r0} ({float(r0):.4f}): "
              f"exact rational margin(||b_I||_2 - ({c0})*||a_I||_2) >= +{float(cert_margin):.8f} raw > 0 "
              f"(5 largest weight IDs={top_5})")

print("\n=== [5] COMPATIBLE COUNTEREXAMPLES: CCS30 (q=30) & INDEPENDENT RESCALING ===")
D_30 = [8, 42, 26, 40, 0]
e1_perp = proj_perp_1_w(a_flt)
e1_perp = [x / norm2(e1_perp) for x in e1_perp]
ind_D = [-1.0 if i in D_30 else 0.0 for i in range(N)]
e2_perp = proj_perp_1_w(ind_D)
d12 = dot(e2_perp, e1_perp)
e2_perp = [e2_perp[i] - d12 * e1_perp[i] for i in range(N)]
e2_perp = [x / norm2(e2_perp) for x in e2_perp]

best_phi_deg = None
for phi_deg in range(-90, 91, 5):
    phi = math.radians(float(phi_deg))
    comb = [math.cos(phi) * e1_perp[i] + math.sin(phi) * e2_perp[i] for i in range(N)]
    b30_cand = build_b(-0.014930, 0.015020, 2.0300, comb)
    na, nb = norm2(a_flt), norm2(b30_cand)
    r_all = norm2([b30_cand[i] - a_flt[i] for i in range(N)]) / (na + nb)
    I_30 = [i for i in range(N) if i not in D_30]
    a_I = [a_flt[i] for i in I_30]
    b_I = [b30_cand[i] for i in I_30]
    r_45 = norm2([b_I[j] - a_I[j] for j in range(45)]) / (norm2(a_I) + norm2(b_I))
    if r_all < 1.0/3.0 and r_45 < 0.25:
        best_phi_deg = phi_deg
        break

check(best_phi_deg is not None, "No joint closed-form angle found for CCS30")
phi_star = math.radians(float(best_phi_deg))
comb_star = [math.cos(phi_star) * e1_perp[i] + math.sin(phi_star) * e2_perp[i] for i in range(N)]
b30_star = build_b(-0.014930, 0.015020, 2.0300, comb_star)
mu30, sd30, snr30, rmse30 = stats_vs_w(b30_star)
check(-14.935 < mu30*1e3 < -14.925 and 15.015 < sd30*1e3 < 15.025 and 2.0295 < snr30 < 2.0305 and 12.825 < rmse30*1e3 < 12.835, "CCS30 moments")

na, nb = norm2(a_flt), norm2(b30_star)
r30_all = norm2([b30_star[i] - a_flt[i] for i in range(N)]) / (na + nb)
t30_all = [(nb * a_flt[i] + na * b30_star[i]) / ((1.0 - r30_all**2) * (na + nb)) for i in range(N)]
ea30_all = norm2([a_flt[i] - t30_all[i] for i in range(N)]) / norm2(t30_all)
eb30_all = norm2([b30_star[i] - t30_all[i] for i in range(N)]) / norm2(t30_all)

I_30 = [i for i in range(N) if i not in D_30]
a_I = [a_flt[i] for i in I_30]
b30_I = [b30_star[i] for i in I_30]
naI, nbI = norm2(a_I), norm2(b30_I)
r30_45 = norm2([b30_I[j] - a_I[j] for j in range(45)]) / (naI + nbI)
t30_45 = [(nbI * a_I[j] + naI * b30_I[j]) / ((1.0 - r30_45**2) * (naI + nbI)) for j in range(45)]
ea30_45 = norm2([a_I[j] - t30_45[j] for j in range(45)]) / norm2(t30_45)
eb30_45 = norm2([b30_I[j] - t30_45[j] for j in range(45)]) / norm2(t30_45)

check(max(ea30_all, eb30_all) < 1.0/3.0, f"CCS30 A counterexample failed: {max(ea30_all, eb30_all)}")
check(max(ea30_45, eb30_45) < 0.25, f"CCS30 B counterexample failed: {max(ea30_45, eb30_45)}")

print(f"  PASS CCS30 explicit compatible vector (phi={best_phi_deg} deg): mean={mu30*1e3:.5f}e-3, sd={sd30*1e3:.5f}e-3, SNR={snr30:.5f}, RMSE={rmse30*1e3:.5f}e-3")
print(f"       All 50 circuits : e(a)={ea30_all:.6f}, e(b30)={eb30_all:.6f}, max={max(ea30_all,eb30_all):.6f} < 1/3 (0.333333)")
print(f"       45 circuits (-D): e(a)={ea30_45:.6f}, e(b30)={eb30_45:.6f}, max={max(ea30_45,eb30_45):.6f} < 1/4 (0.250000), D={D_30}")

beta_scale = norm2(a_flt) / norm2(b_S3)
b_S3_scaled = [beta_scale * x for x in b_S3]
na_s, nb_s = norm2(a_flt), norm2(b_S3_scaled)
r_scaled = norm2([b_S3_scaled[i] - a_flt[i] for i in range(N)]) / (na_s + nb_s)
t_scaled = [(nb_s * a_flt[i] + na_s * b_S3_scaled[i]) / ((1.0 - r_scaled**2) * (na_s + nb_s)) for i in range(N)]
ea_sc = norm2([a_flt[i] - t_scaled[i] for i in range(N)]) / norm2(t_scaled)
eb_sc = norm2([b_S3_scaled[i] - t_scaled[i] for i in range(N)]) / norm2(t_scaled)
check(max(ea_sc, eb_sc) < 0.25, "Independent rescaling counterexample failed")
print(f"  PASS Independent rescaling on NestedCCS24 (beta={beta_scale:.6f}): "
      f"all-50 max(e(a), e(beta*b)) = {max(ea_sc, eb_sc):.6f} < 1/4 < 1/3")

print("\n=== ALL VERIFICATION CHECKS PASSED ===")
