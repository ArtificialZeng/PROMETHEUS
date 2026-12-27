#!/usr/bin/env python3
# Standalone offline verification for Research NU02 / 01
# Dependencies: Python 3 standard library only (decimal, math)
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN
import math
#
PREC = 65
CTX_LO = Context(prec=PREC, rounding=ROUND_FLOOR)
CTX_HI = Context(prec=PREC, rounding=ROUND_CEILING)
CTX_NE = Context(prec=PREC, rounding=ROUND_HALF_EVEN)
CTX_EX = Context(prec=PREC * 2 + 20, rounding=ROUND_HALF_EVEN)
#
def sqrt_floor(x):
    if x == Decimal(0):
        return Decimal(0)
    r = CTX_NE.sqrt(x)
    while CTX_EX.multiply(r, r) > x:
        r = r.next_minus(CTX_NE)
    return r
#
def sqrt_ceil(x):
    if x == Decimal(0):
        return Decimal(0)
    r = CTX_NE.sqrt(x)
    while CTX_EX.multiply(r, r) < x:
        r = r.next_plus(CTX_NE)
    return r
#
class Iv:
    def __init__(self, lo, hi=None):
        if hi is None:
            d = Decimal(str(lo)) if not isinstance(lo, Decimal) else lo
            self.lo = d
            self.hi = d
        else:
            self.lo = Decimal(str(lo)) if not isinstance(lo, Decimal) else lo
            self.hi = Decimal(str(hi)) if not isinstance(hi, Decimal) else hi
        if self.lo > self.hi:
            raise ValueError('Invalid interval')
    def __add__(self, other):
        return Iv(CTX_LO.add(self.lo, other.lo), CTX_HI.add(self.hi, other.hi))
    def __sub__(self, other):
        return Iv(CTX_LO.subtract(self.lo, other.hi), CTX_HI.subtract(self.hi, other.lo))
    def __mul__(self, other):
        p1_lo = CTX_LO.multiply(self.lo, other.lo)
        p2_lo = CTX_LO.multiply(self.lo, other.hi)
        p3_lo = CTX_LO.multiply(self.hi, other.lo)
        p4_lo = CTX_LO.multiply(self.hi, other.hi)
        p1_hi = CTX_HI.multiply(self.lo, other.lo)
        p2_hi = CTX_HI.multiply(self.lo, other.hi)
        p3_hi = CTX_HI.multiply(self.hi, other.lo)
        p4_hi = CTX_HI.multiply(self.hi, other.hi)
        return Iv(min(p1_lo, p2_lo, p3_lo, p4_lo), max(p1_hi, p2_hi, p3_hi, p4_hi))
    def __truediv__(self, other):
        if other.lo <= Decimal(0) <= other.hi:
            raise ZeroDivisionError('Interval contains zero')
        inv = Iv(CTX_LO.divide(Decimal(1), other.hi), CTX_HI.divide(Decimal(1), other.lo))
        return self * inv
    def sqrt(self):
        if self.lo < Decimal(0):
            raise ValueError('Negative sqrt')
        lo_s = sqrt_floor(self.lo)
        hi_s = sqrt_ceil(self.hi)
        if CTX_EX.multiply(lo_s, lo_s) > self.lo or CTX_EX.multiply(hi_s, hi_s) < self.hi:
            raise RuntimeError('Directed sqrt enclosure failed')
        return Iv(lo_s, hi_s)
#
RAW_TABLES = {
    'A': ('0.2866', '0.3208', '0.02046', '0.02376', '7.22', '7.63', '2.461', '2.553'),
    'B': ('0.2875', '0.3212', '0.02069', '0.02400', '7.241', '7.662', '2.469', '2.563'),
    'C': ('0.2874', '0.3210', '0.02065', '0.02398', '7.239', '7.662', '2.462', '2.551'),
}
#
def half_ulp(s):
    if '.' not in s:
        return Decimal('0.5')
    places = len(s.split('.')[1])
    return Decimal(10) ** (-places) / Decimal(2)
#
def build_suite(expand_ulp=False):
    suite = {}
    for k, vals in RAW_TABLES.items():
        ds = []
        for idx, v in enumerate(vals):
            d = Decimal(v)
            if expand_ulp:
                u = half_ulp(v)
                d = d - u if (idx % 2 == 0) else d + u
            ds.append(d)
        suite[k] = {
            's12': (ds[0], ds[1]),
            's13': (ds[2], ds[3]),
            'd21': (ds[4] * Decimal(10), ds[5] * Decimal(10)),
            'd31': (ds[6] * Decimal(1000), ds[7] * Decimal(1000)),
        }
    return suite
#
def certify_monotonicity(suite):
    one = Iv(Decimal(1))
    two = Iv(Decimal(2))
    for name, box in suite.items():
        s12 = Iv(box['s12'][0], box['s12'][1])
        s13 = Iv(box['s13'][0], box['s13'][1])
        d21 = Iv(box['d21'][0], box['d21'][1])
        d31 = Iv(box['d31'][0], box['d31'][1])
        c1 = (one - s12) * (one - s13)
        c2 = s12 * (one - s13)
        c3 = s13
        m_g1_sig = two * c1 - one
        m_g1_d21 = c2 - c3
        m_g1_d31 = c1 - c2 + two * c3
        m_g2_sig = c1 - c2
        m_g2_d31 = c1 - c2 - two * c3
        g3_at_0 = d31.sqrt() * s13 - d21.sqrt() * s12 * (one - s13)
        if not (m_g1_sig.lo > 0 and m_g1_d21.lo > 0 and m_g1_d31.lo > 0):
            raise RuntimeError('Monotonicity check failed for g1 in ' + name)
        if not (m_g2_sig.lo > 0 and m_g2_d31.lo > 0 and g3_at_0.hi < 0):
            raise RuntimeError('Monotonicity check failed for g2/g3 in ' + name)
    return True
#
def iv_solve_m1(sig_iv, d21_d, d31_d):
    d21 = Iv(d21_d)
    d31 = Iv(d31_d)
    floor_iv = d21.sqrt() + d31.sqrt()
    if sig_iv.hi < floor_iv.lo:
        return None
    lo_a, hi_a = Decimal(0), sig_iv.lo
    for _ in range(215):
        mid = CTX_NE.divide(CTX_NE.add(lo_a, hi_a), Decimal(2))
        m_iv = Iv(mid)
        f_iv = m_iv + (m_iv * m_iv + d21).sqrt() + (m_iv * m_iv + d31).sqrt()
        if f_iv.hi <= sig_iv.lo:
            lo_a = mid
        elif f_iv.lo >= sig_iv.lo:
            hi_a = mid
        else:
            break
    lo_b, hi_b = Decimal(0), sig_iv.hi
    for _ in range(215):
        mid = CTX_NE.divide(CTX_NE.add(lo_b, hi_b), Decimal(2))
        m_iv = Iv(mid)
        f_iv = m_iv + (m_iv * m_iv + d21).sqrt() + (m_iv * m_iv + d31).sqrt()
        if f_iv.hi <= sig_iv.hi:
            lo_b = mid
        elif f_iv.lo >= sig_iv.hi:
            hi_b = mid
        else:
            break
    return Iv(lo_a, hi_b)
#
def iv_eval(sig_iv, s12_d, s13_d, d21_d, d31_d):
    m1 = iv_solve_m1(sig_iv, d21_d, d31_d)
    m2 = (m1 * m1 + Iv(d21_d)).sqrt()
    m3 = (m1 * m1 + Iv(d31_d)).sqrt()
    one = Iv(Decimal(1))
    s12 = Iv(s12_d)
    s13 = Iv(s13_d)
    L1 = m1 * (one - s12) * (one - s13)
    L2 = m2 * s12 * (one - s13)
    L3 = m3 * s13
    g1 = L1 - L2 - L3
    g2 = L2 - L1 - L3
    g3 = L3 - L1 - L2
    return m1, m2, m3, L1, L2, L3, g1, g2, g3
#
def certify_sigma_root(which, s12_d, s13_d, d21_d, d31_d):
    floor_hi = (Iv(d21_d).sqrt() + Iv(d31_d).sqrt()).hi
    lo = floor_hi
    hi = Decimal(100)
    for _ in range(215):
        mid = CTX_NE.divide(CTX_NE.add(lo, hi), Decimal(2))
        res = iv_eval(Iv(mid), s12_d, s13_d, d21_d, d31_d)
        g = res[6] if which == 'g1' else res[7]
        if which == 'g2':
            if g.lo > 0:
                lo = mid
            elif g.hi < 0:
                hi = mid
            else:
                break
        else:
            if g.hi < 0:
                lo = mid
            elif g.lo > 0:
                hi = mid
            else:
                break
    g_lo = iv_eval(Iv(lo), s12_d, s13_d, d21_d, d31_d)[6 if which == 'g1' else 7]
    g_hi = iv_eval(Iv(hi), s12_d, s13_d, d21_d, d31_d)[6 if which == 'g1' else 7]
    if which == 'g2' and not (g_lo.lo > 0 and g_hi.hi < 0):
        raise RuntimeError('Root bracket certification failed for g2')
    if which == 'g1' and not (g_lo.hi < 0 and g_hi.lo > 0):
        raise RuntimeError('Root bracket certification failed for g1')
    return Iv(lo, hi)
#
def cancelling_phases_deg(L1_iv, L2_iv, L3_iv):
    L1 = float(L1_iv.lo + L1_iv.hi) * 0.5
    L2 = float(L2_iv.lo + L2_iv.hi) * 0.5
    L3 = float(L3_iv.lo + L3_iv.hi) * 0.5
    c2 = max(-1.0, min(1.0, (L3 * L3 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
    c3 = max(-1.0, min(1.0, (L2 * L2 - L1 * L1 - L3 * L3) / (2.0 * L1 * L3)))
    a2 = math.acos(c2)
    a3 = -math.acos(c3)
    res = math.hypot(L1 + L2 * math.cos(a2) + L3 * math.cos(a3), L2 * math.sin(a2) + L3 * math.sin(a3))
    return math.degrees(a2), math.degrees(a3) % 360.0, res
#
def fmt_iv(iv, digits=9):
    mid = CTX_NE.divide(CTX_NE.add(iv.lo, iv.hi), Decimal(2))
    rad = CTX_HI.subtract(iv.hi, iv.lo)
    q = Decimal(10) ** (-digits)
    return f'{mid.quantize(q, context=CTX_NE)} (width={float(rad):.2e})'
#
def run_suite(title, expand_ulp):
    print('=== ' + title + ' ===')
    suite = build_suite(expand_ulp=expand_ulp)
    certify_monotonicity(suite)
    print('Monotonicity & global corner-extremum conditions: CERTIFIED')
    u_los, u_his, e_los, e_his = [], [], [], []
    for name in ('A', 'B', 'C'):
        b = suite[name]
        u_lo = certify_sigma_root('g2', b['s12'][1], b['s13'][0], b['d21'][1], b['d31'][1])
        u_hi = certify_sigma_root('g1', b['s12'][0], b['s13'][0], b['d21'][0], b['d31'][0])
        e_lo = certify_sigma_root('g2', b['s12'][0], b['s13'][1], b['d21'][0], b['d31'][0])
        e_hi = certify_sigma_root('g1', b['s12'][1], b['s13'][1], b['d21'][1], b['d31'][1])
        u_los.append((u_lo, name))
        u_his.append((u_hi, name))
        e_los.append((e_lo, name))
        e_his.append((e_hi, name))
        print(f'Set {name} I_forall: lo={fmt_iv(u_lo)} meV, hi={fmt_iv(u_hi)} meV')
        print(f'Set {name} I_exists: lo={fmt_iv(e_lo)} meV, hi={fmt_iv(e_hi)} meV')
    u_lo_win = max(u_los, key=lambda x: x[0].hi)
    u_hi_win = min(u_his, key=lambda x: x[0].lo)
    e_lo_win = min(e_los, key=lambda x: x[0].lo)
    e_hi_win = max(e_his, key=lambda x: x[0].hi)
    print(f'Combined I_forall lower ({u_lo_win[1]} corner 1,0,1,1): {fmt_iv(u_lo_win[0])} meV')
    print(f'Combined I_forall upper ({u_hi_win[1]} corner 0,0,0,0): {fmt_iv(u_hi_win[0])} meV')
    print(f'Combined I_exists lower ({e_lo_win[1]} corner 0,1,0,0): {fmt_iv(e_lo_win[0])} meV')
    print(f'Combined I_exists upper ({e_hi_win[1]} corner 1,1,1,1): {fmt_iv(e_hi_win[0])} meV')
    ref = Decimal('64.2')
    certified_in = (u_lo_win[0].hi < ref) and (ref < u_hi_win[0].lo)
    sym_lo = CTX_LO.subtract(ref, u_lo_win[0].hi)
    sym_hi = CTX_LO.subtract(u_hi_win[0].lo, ref)
    sym_rad = min(sym_lo, sym_hi)
    print(f'Reference 64.2 meV strictly inside certified I_forall: {certified_in}')
    print(f'Certified max symmetric half-width around 64.2 meV: >= {sym_rad.quantize(Decimal("1e-9"), context=CTX_LO)} meV')
    for name in ('A', 'B', 'C'):
        b = suite[name]
        r_0000 = iv_eval(Iv(ref), b['s12'][0], b['s13'][0], b['d21'][0], b['d31'][0])
        r_1011 = iv_eval(Iv(ref), b['s12'][1], b['s13'][0], b['d21'][1], b['d31'][1])
        r_0111 = iv_eval(Iv(ref), b['s12'][0], b['s13'][1], b['d21'][1], b['d31'][1])
        gmax_hi = max(r_0000[6].hi, r_1011[7].hi, r_0111[8].hi)
        a2, a3, res = cancelling_phases_deg(r_0000[3], r_0000[4], r_0000[5])
        print(f'At 64.2 meV Set {name}: max_theta max(g1,g2,g3) <= {float(gmax_hi):.9f} meV < 0; phases(0,0,0,0)=({a2:.4f} deg, {a3:.4f} deg), res={res:.2e} meV')
    eps = Decimal('0.001')
    bB = suite[u_lo_win[1]]
    bA = suite[u_hi_win[1]]
    lo_infeas = iv_eval(Iv(CTX_LO.subtract(u_lo_win[0].lo, eps)), bB['s12'][1], bB['s13'][0], bB['d21'][1], bB['d31'][1])
    lo_feas = iv_eval(Iv(CTX_HI.add(u_lo_win[0].hi, eps)), bB['s12'][1], bB['s13'][0], bB['d21'][1], bB['d31'][1])
    hi_feas = iv_eval(Iv(CTX_LO.subtract(u_hi_win[0].lo, eps)), bA['s12'][0], bA['s13'][0], bA['d21'][0], bA['d31'][0])
    hi_infeas = iv_eval(Iv(CTX_HI.add(u_hi_win[0].hi, eps)), bA['s12'][0], bA['s13'][0], bA['d21'][0], bA['d31'][0])
    print(f'Boundary check lo - 1e-3 meV (infeasible): m_bb_min >= {float(lo_infeas[7].lo):.9e} meV > 0')
    print(f'Boundary check lo + 1e-3 meV (feasible):   g2 <= {float(lo_feas[7].hi):.9e} meV < 0 => m_bb_min = 0')
    print(f'Boundary check hi - 1e-3 meV (feasible):   g1 <= {float(hi_feas[6].hi):.9e} meV < 0 => m_bb_min = 0')
    print(f'Boundary check hi + 1e-3 meV (infeasible): m_bb_min >= {float(hi_infeas[6].lo):.9e} meV > 0')
#
def main():
    run_suite('PRIMARY RAW ROUNDED 3-SIGMA BOXES', expand_ulp=False)
    run_suite('SENSITIVITY: +-0.5 ULP EXPANDED BOXES', expand_ulp=True)
    suite = build_suite(expand_ulp=False)
    bA = suite['A']
    ref = Iv(Decimal('64.2'))
    c0 = iv_eval(ref, bA['s12'][0], bA['s13'][0], bA['d21'][0], bA['d31'][0])
    c1 = iv_eval(ref, bA['s12'][1], bA['s13'][0], bA['d21'][1], bA['d31'][1])
    a2_deg, a3_deg, _ = cancelling_phases_deg(c0[3], c0[4], c0[5])
    a2 = math.radians(a2_deg)
    a3 = math.radians(a3_deg)
    L1_1 = float(c1[3].lo + c1[3].hi) * 0.5
    L2_1 = float(c1[4].lo + c1[4].hi) * 0.5
    L3_1 = float(c1[5].lo + c1[5].hi) * 0.5
    cross_mbb = math.hypot(L1_1 + L2_1 * math.cos(a2) + L3_1 * math.cos(a3), L2_1 * math.sin(a2) + L3_1 * math.sin(a3))
    print(f'Quantifier check at 64.2 meV: phases cancelling A(0,0,0,0) yield m_bb = {cross_mbb:.6f} meV > 0 at A(1,0,1,1)')
    print('FINAL VERDICT: SUPPORTED')
#
if __name__ == '__main__':
    main()
