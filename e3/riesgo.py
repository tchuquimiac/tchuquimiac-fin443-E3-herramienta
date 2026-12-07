"""Pieza D4: VaR, ES, backtest (Kupiec, Christoffersen, Z2) y comparación con el mercado.
Reglas de riesgo 1 a 9 del enunciado del Desafío 4, con los parámetros de parametros_riesgo.csv."""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

METRICAS_D4 = ["VAR_HIST", "ES_HIST", "VAR_NORMAL", "ES_NORMAL", "VAR_RM_SIGUIENTE", "VAR_GARCH_SIGUIENTE",
               "VAR_FHS_SIGUIENTE", "N_DIAS", "RET_ACUM", "BT_N_OBS", "BT_INCUMPL_HIST", "BT_INCUMPL_NORMAL",
               "BT_INCUMPL_RM", "BT_INCUMPL_GARCH", "KUPIEC_LR", "KUPIEC_PVALOR", "CHRIST_LR_IND",
               "CHRIST_PVALOR_IND", "CHRIST_LR_CC", "CHRIST_PVALOR_CC", "KUPIEC_PVALOR_RM", "CHRIST_PVALOR_CC_RM",
               "KUPIEC_PVALOR_GARCH", "CHRIST_PVALOR_CC_GARCH", "BT_N_OBS_FHS", "BT_INCUMPL_FHS",
               "KUPIEC_PVALOR_FHS", "ES_BT_Z2", "RET_ACUM_MERCADO", "BETA_MERCADO", "VAR_HIST_ACTIVO"]


def xlnx(a, b):
    """a * ln(b) con 0 * ln 0 = 0."""
    return 0.0 if a == 0 else a * math.log(b)


def kupiec(I, p):
    """LR de cobertura incondicional; p = probabilidad de incumplimiento esperada (1 - alfa)."""
    T, N = len(I), int(np.sum(I))
    if T == 0:
        return 0.0
    ph = N / T
    return max(-2 * (xlnx(T - N, 1 - p) + xlnx(N, p) - xlnx(T - N, 1 - ph) - xlnx(N, ph)), 0.0)


def christoffersen(I):
    """LR de independencia (cadena de Markov de primer orden)."""
    I = np.asarray(I, int)
    if len(I) < 2:
        return 0.0
    a, b = I[:-1], I[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = xlnx(n00 + n10, 1 - pi) + xlnx(n01 + n11, pi)
    l1 = xlnx(n00, 1 - p01) + xlnx(n01, p01) + xlnx(n10, 1 - p11) + xlnx(n11, p11)
    return max(-2 * (l0 - l1), 0.0)


def pv1(lr):
    return math.erfc(math.sqrt(lr / 2))            # P(chi2 con 1 gl > lr)


def pv2(lr):
    return math.exp(-lr / 2)                       # P(chi2 con 2 gl > lr)


def riesgo_d4(fechas, rp, rm, par):
    """fechas, rp (retorno total de la cartera) y rm (mercado) ya cortados desde 'inicio'."""
    ALFA, V = float(par["alfa"]), int(par["ventana"])
    LAMBDA, GA, GB = float(par["lambda"]), float(par["garch_alfa"]), float(par["garch_beta"])
    L = -rp
    n = len(L)
    z = NormalDist().inv_cdf(ALFA)
    phi_z = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    p = 1 - ALFA

    # Regla 1: toda la muestra
    VAR_HIST = float(np.quantile(L, ALFA))
    ES_HIST = float(L[L >= VAR_HIST].mean())
    media, sd = rp.mean(), rp.std(ddof=1)
    VAR_NORMAL = float(-media + sd * z)
    ES_NORMAL = float(-media + sd * phi_z / (1 - ALFA))

    # Regla 2: backtest t = v+1..n (índices V..n-1) con las V pérdidas anteriores
    T = max(n - V, 0)
    ventanas = np.lib.stride_tricks.sliding_window_view(L, V)[:T]
    L_bt = L[V:]
    var_h = np.quantile(ventanas, ALFA, axis=1)
    es_h = np.array([w[w >= q].mean() for w, q in zip(ventanas, var_h)])
    var_n = -(-ventanas).mean(axis=1) + (-ventanas).std(axis=1, ddof=1) * z

    # Reglas 3 y 4: RiskMetrics y GARCH con parámetros dados, desde sigma2_{v+1} = var(r_1..r_v)
    rr = rp
    s2_ini = rr[:V].var(ddof=1)
    omega = (1 - GA - GB) * s2_ini
    s2_rm, s2_g = np.empty(T), np.empty(T)
    if T > 0:
        s2_rm[0] = s2_g[0] = s2_ini
    for i in range(1, T):
        ra = rr[V + i - 1]
        s2_rm[i] = LAMBDA * s2_rm[i - 1] + (1 - LAMBDA) * ra ** 2
        s2_g[i] = omega + GA * ra ** 2 + GB * s2_g[i - 1]
    sig_rm, sig_g = np.sqrt(s2_rm), np.sqrt(s2_g)
    var_rm, var_g = z * sig_rm, z * sig_g

    # Regla 5: FHS con pérdidas estandarizadas por el sigma de RiskMetrics
    e = L_bt / sig_rm
    var_fhs = np.full(T, np.nan)
    if n - 2 * V > 0:
        q_e = np.quantile(np.lib.stride_tricks.sliding_window_view(e, V)[: n - 2 * V], ALFA, axis=1)
        var_fhs[V:] = sig_rm[V:] * q_e

    I_h, I_n, I_rm, I_g = L_bt > var_h, L_bt > var_n, L_bt > var_rm, L_bt > var_g
    I_f = L_bt[V:] > var_fhs[V:]

    # Regla 6: día siguiente
    if T > 0:
        s2_sig = LAMBDA * s2_rm[-1] + (1 - LAMBDA) * rr[-1] ** 2
        VAR_RM_SIG = z * math.sqrt(s2_sig)
        VAR_G_SIG = z * math.sqrt(omega + GA * rr[-1] ** 2 + GB * s2_g[-1])
        VAR_FHS_SIG = math.sqrt(s2_sig) * float(np.quantile(e[-V:], ALFA)) if len(e) >= V else float("nan")
    else:
        VAR_RM_SIG = VAR_G_SIG = VAR_FHS_SIG = float("nan")

    # Reglas 7 y 8: Kupiec, Christoffersen y Z2
    K_h, C_h = kupiec(I_h, p), christoffersen(I_h)
    CC_rm = kupiec(I_rm, p) + christoffersen(I_rm)
    CC_g = kupiec(I_g, p) + christoffersen(I_g)
    Z2 = float(np.sum(L_bt * I_h / es_h) / (T * p) - 1) if T > 0 else float("nan")

    # Regla 9: contra el mercado
    res = dict(zip(METRICAS_D4, [
        VAR_HIST, ES_HIST, VAR_NORMAL, ES_NORMAL, VAR_RM_SIG, VAR_G_SIG, VAR_FHS_SIG, n,
        float(np.prod(1 + rp) - 1), T, int(I_h.sum()), int(I_n.sum()), int(I_rm.sum()), int(I_g.sum()),
        K_h, pv1(K_h), C_h, pv1(C_h), K_h + C_h, pv2(K_h + C_h),
        pv1(kupiec(I_rm, p)), pv2(CC_rm), pv1(kupiec(I_g, p)), pv2(CC_g),
        max(n - 2 * V, 0), int(I_f.sum()), pv1(kupiec(I_f, p)), Z2,
        float(np.prod(1 + rm) - 1), float(np.cov(rp, rm, ddof=1)[0, 1] / rm.var(ddof=1)),
        float(np.quantile(rm - rp, ALFA))]))

    I_f_col = np.full(T, np.nan)
    I_f_col[V:] = I_f
    bt = pd.DataFrame({"fecha": fechas[V:].astype("datetime64[D]").astype(str), "perdida": L_bt,
                       "var_hist": var_h, "es_hist": es_h, "var_normal": var_n, "var_rm": var_rm,
                       "var_garch": var_g, "var_fhs": var_fhs, "incumpl_hist": I_h.astype(int),
                       "incumpl_normal": I_n.astype(int), "incumpl_rm": I_rm.astype(int),
                       "incumpl_garch": I_g.astype(int), "incumpl_fhs": pd.array(I_f_col, dtype="Int64")})
    return res, bt
