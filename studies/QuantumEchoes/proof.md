# Checking the two error bounds

[English](README.md) · [简体中文](README.zh-CN.md) · [Python implementation](verify_qe01_02.py) · [Reported output](reported-output.txt)

This is the technical argument supplied by Gemini, edited for notation. The numerical inequalities are conditional on the reported inputs and checks. The script uses rational arithmetic with outward bounds for the two tests. The descriptive statistics, feasibility examples and alternative settings also use floating point.

## Inputs and uncertainty

All lengths are Euclidean. Use the same order of circuits, 0 through 49, throughout.

- `w` is the Willow measurement array archived by [Google](https://doi.org/10.5281/zenodo.15640503). See `OTOC2_circuits/fig4a_otoc2_65q23c/run.py` and its array `otoc2_subtracted_experiment`. Only the array is used.
- `a` is the red curve from [RQR Figure 2a](https://arxiv.org/pdf/2612.25068v1#page=4). The embedded coordinates come from page 4 via `pdftocairo -f 4 -l 4 -svg rqr.pdf fig.svg`. The script applies the printed affine transform and uses all six pairs of gridlines at 0, −10, −20 and −30 in units of 0.001. Each component gets the range of those decodings, expanded on both sides by 0.00010 in raw units. Write `a_{i,up}` for its maximum absolute value. The black curve checks grid calibration against `w`. The bound assumes this interval contains the original red value.
- `b` varies over all vectors consistent with the required [nested CCS statistics](https://arxiv.org/pdf/2612.17283v1#page=19). Use half a last printed unit of uncertainty. The proof works on an enlarged set that drops the RMSE constraint.

```text
mu_b in [-0.023225, -0.023215]
sigma_b in [0.017815, 0.017825]            (population SD, divisor 50)
SNR in [2.2395, 2.2405]
rho = corr(b, w) = 1 - 1 / (2 * SNR^2)    (CCS equation 10)
```

Table S3 prints RMSE 0.02068 and Table I prints 0.02069. The script constructs separate examples for the two rounding intervals and checks both against the wider interval [0.020675, 0.020695]. Their shared boundary does not explain how a single deterministic rounding rule could yield both values. Neither primary bound needs that explanation.

## A common necessary condition

```text
For any u, v, t in R^m with t != 0, let r = max(||u-t||_2/||t||_2, ||v-t||_2/||t||_2).

By the triangle inequality,
If 0 <= r < 1 and ||v||_2 > ||u||_2 >= 0, then

||u||_2 >= ||t||_2 - ||u - t||_2 >= (1 - r) * ||t||_2 > 0,
||v||_2 <= ||t||_2 + ||v - t||_2 <= (1 + r) * ||t||_2.
Dividing yields ||v||_2 / ||u||_2 <= (1 + r) / (1 - r), i.e.,
r >= (||v||_2 - ||u||_2) / (||v||_2 + ||u||_2).
In particular,
* ||v||_2^2 > 4 * ||u||_2^2  (||v||_2 > 2 * ||u||_2)    ==>  r > 1/3.
* ||v||_2 > (5/3) * ||u||_2                             ==>  r > 1/4.
```

For errors of at least one, both thresholds already hold. The common target can change with the retained subset.

## A · All 50 circuits

```text
||b||_2^2 = 50 * (mu_b^2 + sigma_b^2)
          >= 50 * (0.023215^2 + 0.017815^2)
           > 4 * sum_i a_{i,up}^2
          >= 4 * ||a||_2^2.
```

Section 3 of the script checks the strict comparison of squared lengths. This gives the one-third threshold without relying on an exact ideal vector.

## B · Any 45 circuits

The missing individual predictions could concentrate substantial error in the five omitted circuits. The reported correlation with `w` limits that freedom. The argument below bounds the contribution orthogonal to both the constant vector and the centered measurements.

```text
Step B1 (Orthogonal Decomposition of Unknown b):
Set exact rationals mu_w = (1/50) * sum_{i=0}^{49} w_i, w_tilde_i = w_i - mu_w,
and S_ww = sum_{i=0}^{49} w_tilde_i^2 = 50 * sigma_w^2. Each b in the enlarged set has the decomposition
b = b^(0) + z,   b_i^(0) = mu_b + gamma * w_tilde_i,
gamma = sqrt(50) * sigma_b * rho / sqrt(S_ww),   rho = 1 - 1 / (2 * SNR^2),
with <1, z> = <w_tilde, z> = 0 and ||z||_2 = sqrt(50) * sigma_b * sqrt(1 - rho^2) <= R_up
(exact outward rational R_up rounding to 0.054861 raw).

Step B2 (Fixed Rational Projection Vector q & Cauchy-Schwarz on the two subsets):
Fix the explicit rational vector q in span(1, w_tilde):
q_i = -( mu_nom + gamma_nom * w_tilde_i ),
mu_nom = -2322 / 100000,   gamma_nom = 2342 / 1000,   Q^2 = sum_{i=0}^{49} q_i^2,
with outward rational Q_low <= sqrt(Q^2). Over the entire
rounding box,
||-b^(0) - q||_2^2 = 50*(mu_b - mu_nom)^2 + (gamma - gamma_nom)^2 * S_ww
<= Delta_up^2 (outward rational Delta_up rounding to 0.00006214 raw).

For any 5 deleted circuits D and 45 kept circuits I = {0..49} \ D, orthogonality
<q, z> = 0 implies xi := <q_I, -z_I> = <q_D, z_D>. Applying Cauchy-Schwarz on I and D:
xi^2 / ||q_I||_2^2 + xi^2 / ||q_D||_2^2 <= ||z_I||_2^2 + ||z_D||_2^2 <= R_up^2
==> |<q_I, z_I>| / ||q_I||_2 <= (R_up / sqrt(Q^2)) * ||q_D||_2 <= kappa_up * sqrt(Q^2 - Y),
where Y = sum{i in I} q_i^2 and kappa_up = R_up / Q_low. Projecting -b_I onto q_I gives

||b_I||_2 >= <q_I, -b_I> / ||q_I||_2 >= sqrt(Y) - Delta_up - kappa_up * sqrt(Q^2 - Y).

Step B3 (Concave Secant + AM-GM Tangent Linearization & Top-5 Weights Rule):
Let Y_min = sum of the 45 smallest q_i^2 > 0 (s1 <= sqrt(Y_min)),
so Y in [Y_min, Q^2] for every 45-circuit subset I.

1. Concavity of sqrt on [Y_min, Q^2] with s2 = Q_low <= sqrt(Q^2):
sqrt(Y) >= c_sec + k_sec * Y,
k_sec = (s2 - s1) / (Q^2 - Y_min) > 0,   c_sec = s1 - k_sec * Y_min.

2. AM-GM upper bound on sqrt(Q^2 - Y) at exact rational v0 = 9/100:
sqrt(Q^2 - Y) <= v0 / 2 + (Q^2 - Y) / (2 * v0).

3. AM-GM upper bound on ||a_I||_2 <= sqrt(X) (X = sum{i in I} a_{i,up}^2) at x0 = 3/50:

||a_I||_2 <= x0 / 2 + X / (2 * x0).

For threshold r0 in (0, 1) and c0 = (1 + r0) / (1 - r0) (c0 = 5/3 when r0 = 1/4):

||b_I||_2 - c0 * ||a_I||_2 >= C_const + sum{i in I} u_i,
with exact rational per-circuit weights u_i = alpha * q_i^2 - beta * a_{i,up}^2, where
alpha = k_sec + kappa_up / (2 * v0),   beta = c0 / (2 * x0),
C_const = c_sec - Delta_up - kappa_up * (v0/2 + Q^2/(2*v0)) - c0 * x0 / 2.

Across all 2,118,760 subsets I of size 45, min_{|I|=45} sum_{i in I} u_i equals the sum
of the 45 smallest weights. Section 4 of the script verifies

    C_const + sum(45 smallest weights) > 0

for r0 = 1/4, including the wider reading errors 0.00020 and 0.00050.
```

In step B2, if the norm on the deleted subset is zero, its inner product is zero directly. The projection and triangle inequality then give the same bound. The constants `R_up` and `Delta_up` use the extreme allowed standard deviations, correlations and deviations from the nominal coefficients. The script rounds square roots outward, with exact squared comparisons. Printed decimals are for orientation.

The sorting step minimizes a linear lower bound. Its five omitted indices need not minimize the actual error. Neither result identifies which estimate has the larger error.

## What breaks the conclusion

Section 5 builds example vectors for the 30-qubit core and for a separately rescaled 24-qubit prediction. Each example includes a nonzero target and checks both errors directly. These are compatibility examples in the enlarged vector space. They are neither recovered unpublished predictions nor claims about physically attainable circuits.
