# -*- coding: utf-8 -*-
"""
benchmarks.py
=============
Benchmark definitions and vectorized evaluators for JINGO and FGES-JINGO.

    prob = get_problem(suite, key, dim=None)        # e.g. get_problem('cec2006', 5)
    f, cv = prob.evaluate(X)                         # X: (n, D) -> f: (n,), cv: (n,)

`cv` is the total constraint violation used by the algorithms,
    cv(x) = sum_j max(0, g_j(x)) + sum_j max(0, |h_j(x)| - delta),      delta = 1e-4,
so x is (strictly) feasible iff cv(x) = 0.

Suites
  * 'cec2006'  : 24 problems g01-g24, NumPy port of the official Matlab-64-bits.m
                 (A. Kumar, https://github.com/P-N-Suganthan/CEC2006); bounds from the
                 technical report of Liang et al. (2006).
  * 'cec2010'  : 18 problems C01-C18 (10D / 30D), official C implementation fcnsuite.c
                 (R. Mallipeddi) compiled to build/cec2010.dll, see README.md.
  * 'cec2017'  : 30 problems F1-F30 (30D, F2 is not used), official C++ implementation
                 cec17_test_func.cpp (N.H. Awad et al.) compiled to build/cec2017.dll.
  * 'cec2020'  : 57 real-world constrained problems RC01-RC57, official C++
                 implementation (V. Stanovov) compiled to build/cec2020.dll.
"""
import os
import ctypes
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
# cec17_test_func reads "input_data/*.txt" relative to the current directory
# (input_data = the official shift / rotation / shuffle files, taken from https://github.com/dmolina/cec2017real)
DATA17_DIR = os.path.join(HERE, "cec2017")

DELTA = 1e-4          # equality-constraint tolerance (CEC2006 / CEC2010 evaluation criteria)
BIG = 1e30            # replacement for non-finite values


# ----------------------------------------------------------------------------- CEC2006 (NumPy)
def _g01(p):
    f = 5 * p[:, 0:4].sum(1) - 5 * (p[:, 0:4] ** 2).sum(1) - p[:, 4:13].sum(1)
    g = np.column_stack([
        2 * p[:, 0] + 2 * p[:, 1] + p[:, 9] + p[:, 10] - 10,
        2 * p[:, 0] + 2 * p[:, 2] + p[:, 9] + p[:, 11] - 10,
        2 * p[:, 1] + 2 * p[:, 2] + p[:, 10] + p[:, 11] - 10,
        -8 * p[:, 0] + p[:, 9], -8 * p[:, 1] + p[:, 10], -8 * p[:, 2] + p[:, 11],
        -2 * p[:, 3] - p[:, 4] + p[:, 9], -2 * p[:, 5] - p[:, 6] + p[:, 10],
        -2 * p[:, 7] - p[:, 8] + p[:, 11]])
    return f, g, None


def _g02(p):
    n = p.shape[1]
    c = np.cos(p)
    f = -np.abs((c ** 4).sum(1) - 2 * (c ** 2).prod(1)) / (np.sqrt((np.arange(1, n + 1) * p ** 2).sum(1)) + 1e-17)
    g = np.column_stack([0.75 - p.prod(1), p.sum(1) - 7.5 * n])
    return f, g, None


def _g03(p):
    f = -((10.0 ** 0.5) ** 10) * p.prod(1)
    h = (p ** 2).sum(1, keepdims=True) - 1
    return f, None, h


def _g04(p):
    x1, x2, x3, x4, x5 = (p[:, i] for i in range(5))
    u1 = 85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 0.0022053 * x3 * x5
    u2 = 80.51249 + 0.0071317 * x2 * x5 + 0.0029955 * x1 * x2 + 0.0021813 * x3 ** 2
    u3 = 9.300961 + 0.0047026 * x3 * x5 + 0.0012547 * x1 * x3 + 0.0019085 * x3 * x4
    f = 5.3578547 * x3 ** 2 + 0.8356891 * x1 * x5 + 37.293239 * x1 - 40792.141
    g = np.column_stack([u1 - 92, -u1, u2 - 110, -u2 + 90, u3 - 25, -u3 + 20])
    return f, g, None


def _g05(p):
    x1, x2, x3, x4 = (p[:, i] for i in range(4))
    f = 3 * x1 + 0.000001 * x1 ** 3 + 2 * x2 + 0.000002 / 3 * x2 ** 3
    g = np.column_stack([-x4 + x3 - 0.55, -x3 + x4 - 0.55])
    h = np.column_stack([
        1000 * np.sin(-x3 - 0.25) + 1000 * np.sin(-x4 - 0.25) + 894.8 - x1,
        1000 * np.sin(x3 - 0.25) + 1000 * np.sin(x3 - x4 - 0.25) + 894.8 - x2,
        1000 * np.sin(x4 - 0.25) + 1000 * np.sin(x4 - x3 - 0.25) + 1294.8])
    return f, g, h


def _g06(p):
    f = (p[:, 0] - 10) ** 3 + (p[:, 1] - 20) ** 3
    g = np.column_stack([-(p[:, 0] - 5) ** 2 - (p[:, 1] - 5) ** 2 + 100,
                         (p[:, 0] - 6) ** 2 + (p[:, 1] - 5) ** 2 - 82.81])
    return f, g, None


def _g07(p):
    x = [p[:, i] for i in range(10)]
    f = (x[0] ** 2 + x[1] ** 2 + x[0] * x[1] - 14 * x[0] - 16 * x[1] + (x[2] - 10) ** 2 + 4 * (x[3] - 5) ** 2
         + (x[4] - 3) ** 2 + 2 * (x[5] - 1) ** 2 + 5 * x[6] ** 2 + 7 * (x[7] - 11) ** 2
         + 2 * (x[8] - 10) ** 2 + (x[9] - 7) ** 2 + 45)
    g = np.column_stack([
        -105 + 4 * x[0] + 5 * x[1] - 3 * x[6] + 9 * x[7],
        10 * x[0] - 8 * x[1] - 17 * x[6] + 2 * x[7],
        -8 * x[0] + 2 * x[1] + 5 * x[8] - 2 * x[9] - 12,
        3 * (x[0] - 2) ** 2 + 4 * (x[1] - 3) ** 2 + 2 * x[2] ** 2 - 7 * x[3] - 120,
        5 * x[0] ** 2 + 8 * x[1] + (x[2] - 6) ** 2 - 2 * x[3] - 40,
        x[0] ** 2 + 2 * (x[1] - 2) ** 2 - 2 * x[0] * x[1] + 14 * x[4] - 6 * x[5],
        0.5 * (x[0] - 8) ** 2 + 2 * (x[1] - 4) ** 2 + 3 * x[4] ** 2 - x[5] - 30,
        -3 * x[0] + 6 * x[1] + 12 * (x[8] - 8) ** 2 - 7 * x[9]])
    return f, g, None


def _g08(p):
    x1, x2 = p[:, 0], p[:, 1]
    f = -(np.sin(2 * np.pi * x1) ** 3) * np.sin(2 * np.pi * x2) / (x1 ** 3 * (x1 + x2) + 1e-17)
    g = np.column_stack([x1 ** 2 - x2 + 1, 1 - x1 + (x2 - 4) ** 2])
    return f, g, None


def _g09(p):
    x = [p[:, i] for i in range(7)]
    f = ((x[0] - 10) ** 2 + 5 * (x[1] - 12) ** 2 + x[2] ** 4 + 3 * (x[3] - 11) ** 2 + 10 * x[4] ** 6
         + 7 * x[5] ** 2 + x[6] ** 4 - 4 * x[5] * x[6] - 10 * x[5] - 8 * x[6])
    g = np.column_stack([
        -127 + 2 * x[0] ** 2 + 3 * x[1] ** 4 + x[2] + 4 * x[3] ** 2 + 5 * x[4],
        -282 + 7 * x[0] + 3 * x[1] + 10 * x[2] ** 2 + x[3] - x[4],
        -196 + 23 * x[0] + x[1] ** 2 + 6 * x[5] ** 2 - 8 * x[6],
        4 * x[0] ** 2 + x[1] ** 2 - 3 * x[0] * x[1] + 2 * x[2] ** 2 + 5 * x[5] - 11 * x[6]])
    return f, g, None


def _g10(p):
    x = [p[:, i] for i in range(8)]
    f = x[0] + x[1] + x[2]
    g = np.column_stack([
        -1 + 0.0025 * (x[3] + x[5]), -1 + 0.0025 * (x[4] + x[6] - x[3]), -1 + 0.01 * (x[7] - x[4]),
        -x[0] * x[5] + 833.33252 * x[3] + 100 * x[0] - 83333.333,
        -x[1] * x[6] + 1250 * x[4] + x[1] * x[3] - 1250 * x[3],
        -x[2] * x[7] + 1250000 + x[2] * x[4] - 2500 * x[4]])
    return f, g, None


def _g11(p):
    f = p[:, 0] ** 2 + (p[:, 1] - 1) ** 2
    h = (p[:, 1] - p[:, 0] ** 2)[:, None]
    return f, None, h


_A12 = np.array(np.meshgrid(np.arange(1, 10), np.arange(1, 10), np.arange(1, 10))).reshape(3, -1).T.astype(float)


def _g12(p):
    f = -(100 - ((p - 5.0) ** 2).sum(1)) / 100
    d = ((p[:, None, :] - _A12[None, :, :]) ** 2).sum(2)        # (n, 729)
    g = (d.min(1) - 0.0625)[:, None]
    return f, g, None


def _g13(p):
    x = [p[:, i] for i in range(5)]
    f = np.exp(x[0] * x[1] * x[2] * x[3] * x[4])
    h = np.column_stack([sum(v ** 2 for v in x) - 10, x[1] * x[2] - 5 * x[3] * x[4], x[0] ** 3 + x[1] ** 3 + 1])
    return f, None, h


_C14 = np.array([-6.089, -17.164, -34.054, -5.914, -24.721, -14.986, -24.1, -10.708, -26.662, -22.179])


def _g14(p):
    s = p.sum(1, keepdims=True)
    f = (p * (_C14 + np.log(p / s))).sum(1)
    x = [p[:, i] for i in range(10)]
    h = np.column_stack([x[0] + 2 * x[1] + 2 * x[2] + x[5] + x[9] - 2,
                         x[3] + 2 * x[4] + x[5] + x[6] - 1,
                         x[2] + x[6] + x[7] + 2 * x[8] + x[9] - 1])
    return f, None, h


def _g15(p):
    x1, x2, x3 = (p[:, i] for i in range(3))
    f = 1000 - x1 ** 2 - 2 * x2 ** 2 - x3 ** 2 - x1 * x2 - x1 * x3
    h = np.column_stack([x1 ** 2 + x2 ** 2 + x3 ** 2 - 25, 8 * x1 + 14 * x2 + 7 * x3 - 56])
    return f, None, h


def _g16(p):
    x1, x2, x3, x4, x5 = (p[:, i] for i in range(5))
    y1 = x2 + x3 + 41.6
    c1 = 0.024 * x4 - 4.62
    y2 = 12.5 / c1 + 12
    c2 = 0.0003535 * x1 ** 2 + 0.5311 * x1 + 0.08705 * y2 * x1
    c3 = 0.052 * x1 + 78 + 0.002377 * y2 * x1
    y3 = c2 / c3
    y4 = 19 * y3
    c4 = 0.04782 * (x1 - y3) + 0.1956 * (x1 - y3) ** 2 / x2 + 0.6376 * y4 + 1.594 * y3
    c5 = 100 * x2
    c6 = x1 - y3 - y4
    c7 = 0.950 - c4 / c5
    y5 = c6 * c7
    y6 = x1 - y5 - y4 - y3
    c8 = (y5 + y4) * 0.995
    y7 = c8 / y1
    y8 = c8 / 3798
    c9 = y7 - 0.0663 * y7 / y8 - 0.3153
    y9 = 96.82 / c9 + 0.321 * y1
    y10 = 1.29 * y5 + 1.258 * y4 + 2.29 * y3 + 1.71 * y6
    y11 = 1.71 * x1 - 0.452 * y4 + 0.580 * y3
    c10 = 12.3 / 752.3
    c11 = 1.75 * y2 * 0.995 * x1
    c12 = 0.995 * y10 + 1998.0
    y12 = c10 * x1 + c11 / c12
    y13 = c12 - 1.75 * y2
    y14 = 3623.0 + 64.4 * x2 + 58.4 * x3 + 146312.0 / (y9 + x5)
    c13 = 0.995 * y10 + 60.8 * x2 + 48 * x4 - 0.1121 * y14 - 5095.0
    y15 = y13 / c13
    y16 = 148000.0 - 331000.0 * y15 + 40.0 * y13 - 61.0 * y15 * y13
    c14 = 2324 * y10 - 28740000 * y2
    y17 = 14130000 - 1328.0 * y10 - 531.0 * y11 + c14 / c12
    c15 = y13 / y15 - y13 / 0.52
    c16 = 1.104 - 0.72 * y15
    c17 = y9 + x5
    f = (0.000117 * y14 + 0.1365 + 0.00002358 * y13 + 0.000001502 * y16 + 0.0321 * y12 + 0.004324 * y5
         + 0.0001 * c15 / c16 + 37.48 * y2 / c12 - 0.0000005843 * y17)
    g = np.column_stack([
        0.28 / 0.72 * y5 - y4, x3 - 1.5 * x2, 3496 * y2 / c12 - 21, 110.6 + y1 - 62212 / c17,
        213.1 - y1, y1 - 405.23, 17.505 - y2, y2 - 1053.6667, 11.275 - y3, y3 - 35.03,
        214.228 - y4, y4 - 665.585, 7.458 - y5, y5 - 584.463, 0.961 - y6, y6 - 265.916,
        1.612 - y7, y7 - 7.046, 0.146 - y8, y8 - 0.222, 107.99 - y9, y9 - 273.366,
        922.693 - y10, y10 - 1286.105, 926.832 - y11, y11 - 1444.046, 18.766 - y12, y12 - 537.141,
        1072.163 - y13, y13 - 3247.039, 8961.448 - y14, y14 - 26844.086, 0.063 - y15, y15 - 0.386,
        71084.33 - y16, -140000 + y16, 2802713 - y17, y17 - 12146108])
    return f, g, None


def _g17(p):
    x = [p[:, i] for i in range(6)]
    a = x[2] * x[3] / 131.078
    b = 0.90798 * x[2] ** 2 / 131.078
    c = 0.90798 * x[3] ** 2 / 131.078
    h = np.column_stack([
        -x[0] + 300 - a * np.cos(1.48477 - x[5]) + b * np.cos(1.47588),
        -x[1] - a * np.cos(1.48477 + x[5]) + c * np.cos(1.47588),
        -x[4] - a * np.sin(1.48477 + x[5]) + c * np.sin(1.47588),
        200 - a * np.sin(1.48477 - x[5]) + b * np.sin(1.47588)])
    f = (30 * x[0] * (x[0] < 300) + 31 * x[0] * (x[0] >= 300) + 28 * x[1] * (x[1] < 100)
         + 29 * x[1] * ((x[1] >= 100) & (x[1] < 200)) + 30 * x[1] * (x[1] >= 200))
    return f, None, h


def _g18(p):
    x = [p[:, i] for i in range(9)]
    f = -0.5 * (x[0] * x[3] - x[1] * x[2] + x[2] * x[8] - x[4] * x[8] + x[4] * x[7] - x[5] * x[6])
    g = np.column_stack([
        x[2] ** 2 + x[3] ** 2 - 1, x[8] ** 2 - 1, x[4] ** 2 + x[5] ** 2 - 1,
        x[0] ** 2 + (x[1] - x[8]) ** 2 - 1, (x[0] - x[4]) ** 2 + (x[1] - x[5]) ** 2 - 1,
        (x[0] - x[6]) ** 2 + (x[1] - x[7]) ** 2 - 1, (x[2] - x[4]) ** 2 + (x[3] - x[5]) ** 2 - 1,
        (x[2] - x[6]) ** 2 + (x[3] - x[7]) ** 2 - 1, x[6] ** 2 + (x[7] - x[8]) ** 2 - 1,
        x[1] * x[2] - x[0] * x[3], -x[2] * x[8], x[4] * x[8], x[5] * x[6] - x[4] * x[7]])
    return f, g, None


_A19 = np.array([[-16, 2, 0, 1, 0], [0, -2, 0, 0.4, 2], [-3.5, 0, 2, 0, 0], [0, -2, 0, -4, -1],
                 [0, -9, -2, 1, -2.8], [2, 0, -4, 0, 0], [-1, -1, -1, -1, -1], [-1, -2, -3, -2, -1],
                 [1, 2, 3, 4, 5], [1, 1, 1, 1, 1]], dtype=float)
_B19 = np.array([-40, -2, -0.25, -4, -4, -1, -40, -60, 5, 1], dtype=float)
_C19 = np.array([[30, -20, -10, 32, -10], [-20, 39, -6, -31, 32], [-10, -6, 10, -6, -10],
                 [32, -31, -6, 39, -20], [-10, 32, -10, -20, 30]], dtype=float)
_D19 = np.array([4, 8, 10, 6, 2], dtype=float)
_E19 = np.array([-15, -27, -36, -18, -12], dtype=float)


def _g19(p):
    y = p[:, 10:15]
    # Fixed row-wise summation avoids BLAS switching between matrix-vector
    # and matrix-matrix kernels when a strictly active constraint is evaluated
    # alone or as a batch. The benchmark equations and constants are unchanged.
    cy = np.sum(y[:, :, None] * _C19[None, :, :], axis=1)
    ax = np.sum(p[:, :10, None] * _A19[None, :, :], axis=1)
    g = -2 * cy - 3 * _D19 * y ** 2 - _E19 + ax
    f = (cy * y).sum(1) + 2 * (_D19 * y ** 3).sum(1) - (p[:, :10] * _B19).sum(1)
    return f, g, None


_A20 = np.array([0.0693, 0.0577, 0.05, 0.2, 0.26, 0.55, 0.06, 0.1, 0.12, 0.18, 0.1, 0.09] * 2)
_B20 = np.array([44.094, 58.12, 58.12, 137.4, 120.9, 170.9, 62.501, 84.94, 133.425, 82.507, 46.07, 60.097,
                 44.094, 58.12, 58.12, 137.4, 120.9, 170.9, 62.501, 84.94, 133.425, 82.507, 46.07, 60.079])
_C20 = np.array([123.7, 31.7, 45.7, 14.7, 84.7, 27.7, 49.7, 7.1, 2.1, 17.7, 0.85, 0.64])
_D20 = np.array([31.244, 36.12, 34.784, 92.7, 82.7, 91.6, 56.708, 82.7, 80.8, 64.517, 49.4, 49.1])
_E20 = np.array([0.1, 0.3, 0.4, 0.3, 0.6, 0.3])


def _g20(p):
    s = p.sum(1)
    k = [0, 1, 2, 6, 7, 8]
    g = np.column_stack([(p[:, i] + p[:, i + 12]) / (s + _E20[j]) for j, i in enumerate(k)])
    s1 = (p[:, 0:12] / _B20[0:12]).sum(1)
    s2 = (p[:, 12:24] / _B20[12:24]).sum(1)
    h = np.column_stack([p[:, 12 + j] / (_B20[12 + j] * s2) - _C20[j] * p[:, j] / (40 * _B20[j] * s1)
                         for j in range(12)]
                        + [s - 1,
                           (p[:, 0:12] / _D20).sum(1) + 0.7302 * 530 * 14.7 / 40 * s2 - 1.671])
    f = p @ _A20
    return f, g, h


def _g21(p):
    x = [p[:, i] for i in range(7)]
    g = np.column_stack([-x[0] + 35 * x[1] ** 0.6 + 35 * x[2] ** 0.6,
                         -300 * x[2] + 7500 * x[4] - 7500 * x[5] - 25 * x[3] * x[4] + 25 * x[3] * x[5] + x[2] * x[3]])
    h = np.column_stack([
        100 * x[1] + 155.365 * x[3] + 2500 * x[6] - x[1] * x[3] - 25 * x[3] * x[6] - 15536.5,
        -x[4] + np.log(-x[3] + 900), -x[5] + np.log(x[3] + 300), -x[6] + np.log(-2 * x[3] + 700)])
    return x[0], g, h


def _g22(p):
    x = [p[:, i] for i in range(22)]
    g = (-x[0] + x[1] ** 0.6 + x[2] ** 0.6 + x[3] ** 0.6)[:, None]
    h = np.column_stack([
        x[4] - 100000 * x[7] + 1e7, x[5] + 100000 * x[7] - 100000 * x[8],
        x[6] + 100000 * x[8] - 5e7, x[4] + 100000 * x[9] - 3.3e7,
        x[5] + 100000 * x[10] - 4.4e7, x[6] + 100000 * x[11] - 6.6e7,
        x[4] - 120 * x[1] * x[12], x[5] - 80 * x[2] * x[13], x[6] - 40 * x[3] * x[14],
        x[7] - x[10] + x[15], x[8] - x[11] + x[16],
        -x[17] + np.log(x[9] - 100), -x[18] + np.log(-x[7] + 300), -x[19] + np.log(x[15]),
        -x[20] + np.log(-x[8] + 400), -x[21] + np.log(x[16]),
        -x[7] - x[9] + x[12] * x[17] - x[12] * x[18] + 400,
        x[7] - x[8] - x[10] + x[13] * x[19] - x[13] * x[20] + 400,
        x[8] - x[11] - 4.60517 * x[14] + x[14] * x[21] + 100])
    return x[0], g, h


def _g23(p):
    x = [p[:, i] for i in range(9)]
    g = np.column_stack([x[8] * x[2] + 0.02 * x[5] - 0.025 * x[4],
                         x[8] * x[3] + 0.02 * x[6] - 0.015 * x[7]])
    h = np.column_stack([
        x[0] + x[1] - x[2] - x[3], 0.03 * x[0] + 0.01 * x[1] - x[8] * (x[2] + x[3]),
        x[2] + x[5] - x[4], x[3] + x[6] - x[7]])
    f = -9 * x[4] - 15 * x[7] + 6 * x[0] + 16 * x[1] + 10 * (x[5] + x[6])
    return f, g, h


def _g24(p):
    x1, x2 = p[:, 0], p[:, 1]
    g = np.column_stack([-2 * x1 ** 4 + 8 * x1 ** 3 - 8 * x1 ** 2 + x2 - 2,
                         -4 * x1 ** 4 + 32 * x1 ** 3 - 88 * x1 ** 2 + 96 * x1 + x2 - 36])
    return -x1 - x2, g, None


_CEC06_FN = [_g01, _g02, _g03, _g04, _g05, _g06, _g07, _g08, _g09, _g10, _g11, _g12,
             _g13, _g14, _g15, _g16, _g17, _g18, _g19, _g20, _g21, _g22, _g23, _g24]


def _b(*pairs):
    lb, ub = [], []
    for lo, hi, k in pairs:
        lb += [lo] * k
        ub += [hi] * k
    return np.array(lb, float), np.array(ub, float)


CEC2006_BOUNDS = {
    1: _b((0, 1, 9), (0, 100, 3), (0, 1, 1)),
    2: _b((0, 10, 20)), 3: _b((0, 1, 10)),
    4: _b((78, 102, 1), (33, 45, 1), (27, 45, 3)),
    5: _b((0, 1200, 2), (-0.55, 0.55, 2)),
    6: _b((13, 100, 1), (0, 100, 1)),
    7: _b((-10, 10, 10)), 8: _b((0, 10, 2)), 9: _b((-10, 10, 7)),
    10: _b((100, 10000, 3), (10, 1000, 5)),
    11: _b((-1, 1, 2)), 12: _b((0, 10, 3)),
    13: _b((-2.3, 2.3, 2), (-3.2, 3.2, 3)),
    14: _b((1e-12, 10, 10)), 15: _b((0, 10, 3)),
    16: _b((704.4148, 906.3855, 1), (68.6, 288.88, 1), (0, 134.75, 1), (193, 287.0966, 1), (25, 84.1988, 1)),
    17: _b((0, 400, 1), (0, 1000, 1), (340, 420, 2), (-1000, 1000, 1), (0, 0.5236, 1)),
    18: _b((-10, 10, 8), (0, 20, 1)),
    19: _b((0, 10, 15)), 20: _b((0, 10, 24)),
    21: _b((0, 1000, 1), (0, 40, 2), (100, 300, 1), (6.3, 6.7, 1), (5.9, 6.4, 1), (4.5, 6.25, 1)),
    22: _b((0, 20000, 1), (0, 1e6, 3), (0, 4e7, 3), (100, 299.99, 1), (100, 399.99, 1), (100.01, 300, 1),
           (100, 400, 1), (100, 600, 1), (0, 500, 3), (0.01, 300, 1), (0.01, 400, 1), (-4.7, 6.25, 5)),
    23: _b((0, 300, 2), (0, 100, 1), (0, 200, 1), (0, 100, 1), (0, 300, 1), (0, 100, 1), (0, 200, 1),
           (0.01, 0.03, 1)),
    24: _b((0, 3, 1), (0, 4, 1)),
}
# best known feasible objective values (Liang et al., 2006); None: no feasible solution known
CEC2006_BEST = {1: -15.0, 2: -0.80361910412559, 3: -1.00050010001000, 4: -30665.538671783326,
                5: 5126.49671400711, 6: -6961.81387558015, 7: 24.30620906818, 8: -0.0958250414180359,
                9: 680.630057374402, 10: 7049.24802528567, 11: 0.7499, 12: -1.0, 13: 0.053398989879946,
                14: -47.7648884594915, 15: 961.715022289961, 16: -1.905155258626, 17: 8853.53967480648,
                18: -0.866025403784439, 19: 32.6555929502463, 20: None, 21: 193.724510070035, 22: None,
                23: -400.055099999999584, 24: -5.50801327159536}


# ------------------------------------------------------------------------- shared-library suites
_dp = ctypes.POINTER(ctypes.c_double)
_dll_cache = {}


def _dll(name):
    if name not in _dll_cache:
        d = ctypes.CDLL(os.path.join(BUILD, name + ".dll"))
        if name == "cec2010":
            d.cec10_eval.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp, _dp]
            d.cec10_eval.restype = None
            d.cec10_counts.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
            d.cec10_counts.restype = None
        elif name == "cec2017":
            d.cec17_batch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _dp, _dp]
            d.cec17_batch.restype = None
        elif name == "cec2020":
            d.rwc_batch.argtypes = [ctypes.c_int, ctypes.c_int, _dp, _dp, _dp, _dp]
            d.rwc_batch.restype = None
            d.rwc_counts.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 2
            d.rwc_counts.restype = None
            d.rwc_bounds.argtypes = [ctypes.c_int, _dp, _dp]
            d.rwc_bounds.restype = None
        _dll_cache[name] = d
    return _dll_cache[name]


def _ptr(a):
    return a.ctypes.data_as(_dp)


CEC2010_RANGE = {1: (0, 10), 2: (-5.12, 5.12), 3: (-1000, 1000), 4: (-50, 50), 5: (-600, 600), 6: (-600, 600),
                 7: (-140, 140), 8: (-140, 140), 9: (-500, 500), 10: (-500, 500), 11: (-100, 100),
                 12: (-1000, 1000), 13: (-500, 500), 14: (-1000, 1000), 15: (-1000, 1000), 16: (-10, 10),
                 17: (-10, 10), 18: (-50, 50)}


class Problem(object):
    """minimisation problem with box bounds; evaluate(X) -> (f, cv)."""

    def __init__(self, suite, name, dim, lb, ub, n_ineq, n_eq, evaluator, best=None, components=None):
        self.suite, self.name, self.dim = suite, name, dim
        self.lb, self.ub = np.asarray(lb, float), np.asarray(ub, float)
        self.n_ineq, self.n_eq = n_ineq, n_eq
        self.best = best
        self._eval = evaluator
        self._components = components
        self.integer_indices = ()

    @property
    def constrained(self):
        return (self.n_ineq + self.n_eq) > 0

    def evaluate(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        return self._eval(X)

    def evaluate_components(self, X):
        """Evaluate objective and individual constraint residuals in one batch."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if self._components is None:
            f, _ = self._eval(X)
            return f, None, None
        return self._components(X)

    def __repr__(self):
        return "%s(%s, D=%d, ni=%d, ne=%d)" % (self.suite, self.name, self.dim, self.n_ineq, self.n_eq)


def _cv_from(G, H, n):
    cv = np.zeros(n)
    if G is not None and G.size:
        cv = cv + np.maximum(G, 0.0).sum(1)
    if H is not None and H.size:
        cv = cv + np.maximum(np.abs(H) - DELTA, 0.0).sum(1)
    return cv


def _clean(a, val):
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), a, val)


# ------------------------------------------------------------------ problem factories / registry
def cec2006(k):
    lb, ub = CEC2006_BOUNDS[k]
    fn = _CEC06_FN[k - 1]

    def components(X):
        with np.errstate(all="ignore"):
            f, G, H = fn(X)
        f = _clean(f, BIG)
        if G is not None:
            G = _clean(G, BIG)
        if H is not None:
            H = _clean(H, BIG)
        return f, G, H

    def ev(X):
        f, G, H = components(X)
        return f, _cv_from(G, H, X.shape[0])

    # constraint counts (official definition)
    counts = {1: (9, 0), 2: (2, 0), 3: (0, 1), 4: (6, 0), 5: (2, 3), 6: (2, 0), 7: (8, 0), 8: (2, 0),
              9: (4, 0), 10: (6, 0), 11: (0, 1), 12: (1, 0), 13: (0, 3), 14: (0, 3), 15: (0, 2),
              16: (38, 0), 17: (0, 4), 18: (13, 0), 19: (5, 0), 20: (6, 14), 21: (2, 4), 22: (1, 19),
              23: (2, 4), 24: (2, 0)}
    return Problem("cec2006", "g%02d" % k, len(lb), lb, ub, counts[k][0], counts[k][1], ev, CEC2006_BEST[k], components=components)


def cec2010(k, dim):
    lo, hi = CEC2010_RANGE[k]
    d = _dll("cec2010")
    ng, nh = ctypes.c_int(0), ctypes.c_int(0)
    d.cec10_counts(k, ctypes.byref(ng), ctypes.byref(nh))
    ng, nh = ng.value, nh.value

    def components(X):
        n = X.shape[0]
        F = np.empty(n)
        G = np.empty((n, max(ng, 1)))
        H = np.empty((n, max(nh, 1)))
        d.cec10_eval(k, n, dim, _ptr(X), _ptr(F), _ptr(G), _ptr(H))
        G = G[:, :ng] if ng else None
        H = H[:, :nh] if nh else None
        return _clean(F, BIG), _clean(G, BIG) if G is not None else None, _clean(H, BIG) if H is not None else None

    def ev(X):
        f, G, H = components(X)
        return f, _cv_from(G, H, X.shape[0])

    return Problem("cec2010", "C%02d" % k, dim, np.full(dim, lo), np.full(dim, hi), ng, nh, ev, components=components)


def cec2017(k, dim=30):
    if k not in F17_KEYS or dim != 30:
        raise ValueError("Use F1 or F3–F30 in 30 dimensions.")
    lib = _dll("cec2017")
    names = [f"M_{k}_D30.txt", f"shift_data_{k}.txt"]
    if 11 <= k <= 20 or k in (29, 30):
        names.append(f"shuffle_data_{k}_D30.txt")
    for name in names:
        path = os.path.join(DATA17_DIR, "input_data", name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    def ev(X):
        n = X.shape[0]
        F = np.empty(n)
        # The native code loads its matrices by relative path on function changes.
        cwd = os.getcwd()
        try:
            os.chdir(DATA17_DIR)
            lib.cec17_batch(k, dim, n, _ptr(X), _ptr(F))
        finally:
            os.chdir(cwd)
        return _clean(F, BIG), np.zeros(n)

    return Problem("cec2017", "F%d" % k, dim, np.full(dim, -100.0), np.full(dim, 100.0), 0, 0, ev, 100.0 * k)


def cec2020(k):
    d = _dll("cec2020")
    D, ng, nh = (ctypes.c_int(0) for _ in range(3))
    d.rwc_counts(k, ctypes.byref(D), ctypes.byref(ng), ctypes.byref(nh))
    D, ng, nh = D.value, ng.value, nh.value
    lb, ub = np.zeros(D), np.zeros(D)
    d.rwc_bounds(k, _ptr(lb), _ptr(ub))

    def components(X):
        n = X.shape[0]
        F = np.empty(n)
        G = np.empty((n, max(ng, 1)))
        H = np.empty((n, max(nh, 1)))
        X_eval = X.copy()  # native mixed-integer evaluator modifies its input in-place
        d.rwc_batch(k, n, _ptr(X_eval), _ptr(F), _ptr(G), _ptr(H))
        G = G[:, :ng] if ng else None
        H = H[:, :nh] if nh else None
        return _clean(F, BIG), _clean(G, BIG) if G is not None else None, _clean(H, BIG) if H is not None else None

    def ev(X):
        f, G, H = components(X)
        return f, _cv_from(G, H, X.shape[0])

    problem = Problem("cec2020", "RC%02d" % k, D, lb.copy(), ub.copy(), ng, nh, ev, components=components)
    # Encoded integer coordinates from the benchmark evaluator. The native
    # transformation remains authoritative; this metadata is used by optional
    # discrete-aware elite refinement.
    discrete = {8:(1,),9:(2,),10:(2,),11:(4,5),12:(3,4,5,6),
                13:(3,4),14:(0,1,2),18:(0,1),22:tuple(range(D)),28:(2,)}
    problem.integer_indices=discrete.get(k,())
    return problem


def get_problem(suite, key, dim=None):
    if suite in ("cec2010_10", "cec2010_30"):
        suite, dim = "cec2010", int(suite[-2:])
    if suite == "cec2006":
        return cec2006(key)
    if suite == "cec2010":
        return cec2010(key, dim)
    if suite == "cec2017":
        return cec2017(key)
    if suite == "cec2020":
        return cec2020(key)
    raise ValueError(suite)


# problems used in the manuscript
RC_KEYS = [4, 8, 9, 10, 12, 13, 15, 16, 17, 18, 21, 22, 23, 24, 27, 28, 29, 32, 33]
F17_KEYS = [k for k in range(1, 31) if k != 2]
