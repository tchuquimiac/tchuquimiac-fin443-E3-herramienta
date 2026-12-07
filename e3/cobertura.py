"""Pieza D5: curva Nelson-Siegel-Svensson, put protectora y collar sobre la cuota de la cartera de acciones,
y riesgo de tasas de la cartera de bonos. Reglas A a D del enunciado del Desafío 5 (parametros_D5.csv)."""
import datetime as dt
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .lector import a_dias, formato

METRICAS_D5 = ["NSS_B0", "NSS_B1", "NSS_B2", "NSS_B3", "NSS_TAU1", "NSS_TAU2", "NSS_RMSE_PB", "R_T",
               "N_DIAS_HIST", "Q_DIVIDENDOS", "SIGMA_HIST", "SIGMA_EWMA", "SIGMA_GARCH_T",
               "BS_PUT", "BS_CALL", "PARIDAD", "BIN_PUT", "MC_PUT", "MC_SE", "PUT_DELTA", "PUT_GAMMA", "PUT_VEGA",
               "PROB_EJERCICIO", "BS_PUT_SIGMA_HIST", "BS_PUT_SIGMA_EWMA", "PERDIDA_MAX_CUBIERTA", "COLLAR_K_CALL",
               "N_BONOS_VIGENTES", "VALOR_BONOS", "DURACION_MOD", "CONVEXIDAD", "DV01",
               "CAMBIO_SHOCK_REAL", "CAMBIO_SHOCK_DURACION", "CAMBIO_SHOCK_DUR_CONV"]
CALIDAD_D5 = ["FILAS_TASAS", "FILAS_VERSION_ANTIGUA", "FILAS_STALE", "TASAS_USADAS", "TASAS_EN_PORCENTAJE",
              "PLAZOS_EN_DIAS", "PLAZOS_EN_MESES", "TASAS_CONTINUAS", "TASAS_EFECTIVAS", "TASAS_NOMINAL_SEMESTRAL",
              "BONOS_VENCIDOS"]
N = NormalDist()


# ----------------------------------------------------------------------------- A. la curva
def nss_base(m, t1, t2):
    m = np.atleast_1d(np.asarray(m, float))
    f1 = (1 - np.exp(-m / t1)) / (m / t1)
    f2 = (1 - np.exp(-m / t2)) / (m / t2)
    return np.column_stack([np.ones_like(m), f1, f1 - np.exp(-m / t1), f2 - np.exp(-m / t2)])


def curva(carpeta):
    arch = f"{carpeta}/tasas_mercado.csv"
    sep, dec = formato(arch)
    d = pd.read_csv(arch, sep=sep, decimal=dec, comment="#", encoding="utf-8-sig",
                    dtype={"instrumento": str, "unidad": str, "convencion": str, "estado": str})
    d.columns = [c.strip().lower() for c in d.columns]
    d["instrumento"] = d["instrumento"].astype(str).str.strip()
    for c in ("unidad", "convencion", "estado"):
        d[c] = d[c].astype(str).str.strip().str.lower()
    filas = len(d)
    # la versión más alta de cada instrumento (empate: la primera del archivo)
    d = d.iloc[np.lexsort((-d["version"].to_numpy(float), pd.Categorical(d["instrumento"]).codes))]
    antiguas = int(d["instrumento"].duplicated().sum())
    d = d[~d["instrumento"].duplicated()]
    stale = int((d["estado"] != "ok").sum())
    d = d[d["estado"] == "ok"]
    tasa = d["tasa"].to_numpy(float)
    pct = tasa > 0.3                                   # ninguna tasa del Tesoro supera 30 %: si no, viene en %
    y = np.where(pct, tasa / 100, tasa)
    un = d["unidad"].to_numpy()
    m = np.where(un == "dias", d["plazo"] / 365, np.where(un == "meses", d["plazo"] / 12, d["plazo"])).astype(float)
    conv = d["convencion"].to_numpy()                  # la nota del proveedor ("todas continuas") no es cierta
    z = np.where(conv == "continua", y, np.where(conv == "efectiva_anual", np.log1p(y), 2 * np.log1p(y / 2)))
    mejor = {"sse": math.inf}
    for t1 in np.arange(1, 21) * 0.25:
        for t2 in 5.5 + np.arange(0, 30) * 0.5:
            X = nss_base(m, t1, t2)
            b = np.linalg.lstsq(X, z, rcond=None)[0]
            sse = float(np.sum((z - X @ b) ** 2))
            if sse < mejor["sse"] - 1e-18:
                mejor = {"sse": sse, "b": b, "t1": float(t1), "t2": float(t2)}
    mejor["rmse_pb"] = math.sqrt(mejor["sse"] / len(z)) * 1e4
    mejor["z"] = lambda t, c=mejor: nss_base(t, c["t1"], c["t2"]) @ c["b"]
    mejor["calidad"] = [filas, antiguas, stale, len(z), int(pct.sum()), int((un == "dias").sum()),
                        int((un == "meses").sum()), int((conv == "continua").sum()),
                        int((conv == "efectiva_anual").sum()), int((conv == "nominal_semestral").sum())]
    mejor["tabla"] = pd.DataFrame({"instrumento": d["instrumento"].to_numpy(), "plazo_anos": m, "z": z})
    return mejor


# ----------------------------------------------------------------------------- D. los bonos
def mover_meses(f, meses):
    """Como seq.Date de R: suma meses y normaliza un día que no existe (31-feb -> 3-mar)."""
    a, mes = divmod(f.month - 1 + meses, 12)
    return dt.date(f.year + a, mes + 1, 1) + dt.timedelta(days=f.day - 1)


def bonos(carpeta, cv, fv_txt, shock_pb):
    b = pd.read_csv(f"{carpeta}/bonos_fondo.csv", dtype={"bono": str, "vencimiento": str})
    b.columns = [c.strip().lower() for c in b.columns]
    fv = dt.date.fromisoformat(fv_txt)
    venc = [dt.date.fromisoformat(str(x).strip()) for x in b["vencimiento"]]
    vig = np.array([v > fv for v in venc])
    t, cf = [], []
    for i in np.where(vig)[0]:
        f = int(b["frecuencia"].iloc[i])
        cup = float(b["nominal_usd_mm"].iloc[i]) * float(b["cupon_anual_pct"].iloc[i]) / 100 / f
        for j in range(400):
            fe = mover_meses(venc[i], -j * 12 // f)
            if fe <= fv:
                break
            t.append((fe - fv).days / 365)
            cf.append(cup + (float(b["nominal_usd_mm"].iloc[i]) if j == 0 else 0.0))
    t, cf = np.array(t), np.array(cf)
    zt = cv["z"](t)
    P = lambda s: float(np.sum(cf * np.exp(-(zt + s) * t)))
    h = 1e-4
    P0, Pu, Pd = P(0), P(h), P(-h)
    sh = shock_pb / 1e4
    D = (Pd - Pu) / (2 * P0 * h)
    C = (Pu + Pd - 2 * P0) / (P0 * h ** 2)
    val = [int(vig.sum()), P0, D, C, (Pd - Pu) / 2, P(sh) / P0 - 1, -D * sh, -D * sh + 0.5 * C * sh ** 2]
    return val, int((~vig).sum())


# ----------------------------------------------------------------------------- B y C. subyacente y opciones
def bs(S, K, r, q, s, T):
    d1 = (math.log(S / K) + (r - q + s * s / 2) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    put = K * math.exp(-r * T) * N.cdf(-d2) - S * math.exp(-q * T) * N.cdf(-d1)
    call = S * math.exp(-q * T) * N.cdf(d1) - K * math.exp(-r * T) * N.cdf(d2)
    return put, call, d1, d2


def raiz(f, a, b, tol=1e-13):
    """Bisección: f(a) y f(b) con signos opuestos."""
    fa = f(a)
    for _ in range(300):
        c = (a + b) / 2
        fc = f(c)
        if (fc > 0) == (fa > 0):
            a, fa = c, fc
        else:
            b = c
        if b - a < tol:
            break
    return (a + b) / 2


def opciones(fechas, r_tot, r_pre, par, r):
    usar = (fechas >= a_dias([par["inicio"]])[0]) & (fechas <= a_dias([par["fecha_valoracion"]])[0])
    rp = r_pre[usar]                                   # cuota sin dividendos: sigmas con el retorno de precio
    dv = (r_tot - r_pre)[usar]                         # parte del retorno que viene de dividendos
    n, v = len(rp), int(par["ventana"])
    lam, a, b, h = float(par["lambda"]), float(par["garch_alfa"]), float(par["garch_beta"]), int(par["horizonte_dias"])
    s_hist = rp[n - v:].std(ddof=1) * math.sqrt(252)
    s0 = rp[:v].var(ddof=1)
    om = (1 - a - b) * s0
    s2 = g2 = s0                                       # sigma2 del día v+1 (índice v)
    for t in range(v + 1, n):
        s2 = lam * s2 + (1 - lam) * rp[t - 1] ** 2
        g2 = om + a * rp[t - 1] ** 2 + b * g2
    s2n = lam * s2 + (1 - lam) * rp[n - 1] ** 2        # día siguiente a la valoración
    g2n = om + a * rp[n - 1] ** 2 + b * g2
    phi = a + b
    vbar = s0 + (g2n - s0) * (1 - phi ** h) / (h * (1 - phi))   # varianza diaria promedio de los próximos h días
    s_ewma, s_g = math.sqrt(252 * s2n), math.sqrt(252 * vbar)
    q = math.log(1 + dv[n - 252:].sum())

    S, K, T, Nb = float(par["S0"]), float(par["k_put"]) * float(par["S0"]), float(par["T"]), int(par["N_binomial"])
    put, call, d1, d2 = bs(S, K, r, q, s_g, T)
    # binomial CRR
    dt_ = T / Nb
    u = math.exp(s_g * math.sqrt(dt_)); d = 1 / u
    p = (math.exp((r - q) * dt_) - d) / (u - d)
    j = np.arange(Nb + 1)
    lpmf = (np.array([math.lgamma(Nb + 1) - math.lgamma(x + 1) - math.lgamma(Nb - x + 1) for x in j])
            + j * math.log(p) + (Nb - j) * math.log(1 - p))
    binp = math.exp(-r * T) * float(np.sum(np.exp(lpmf) * np.maximum(K - S * u ** j * d ** (Nb - j), 0)))
    # Monte Carlo antitético (Python y R generan normales distintas con la misma semilla)
    Z = np.random.default_rng(int(par["semilla_mc"])).standard_normal(int(par["n_mc"]) // 2)
    mu, sT = (r - q - s_g ** 2 / 2) * T, s_g * math.sqrt(T)
    pay = 0.5 * (np.maximum(K - S * np.exp(mu + sT * Z), 0) + np.maximum(K - S * np.exp(mu - sT * Z), 0))
    mc, mc_se = math.exp(-r * T) * pay.mean(), math.exp(-r * T) * pay.std(ddof=1) / math.sqrt(len(pay))
    kc = raiz(lambda k: bs(S, k, r, q, s_g, T)[1] - put, S, 10 * S)     # collar de costo cero
    return [n, q, s_hist, s_ewma, s_g, put, call, call - put - (S * math.exp(-q * T) - K * math.exp(-r * T)), binp,
            mc, mc_se, -math.exp(-q * T) * N.cdf(-d1),
            math.exp(-q * T) * N.pdf(d1) / (S * s_g * math.sqrt(T)),
            S * math.exp(-q * T) * N.pdf(d1) * math.sqrt(T) / 100, N.cdf(-d2),
            bs(S, K, r, q, s_hist, T)[0], bs(S, K, r, q, s_ewma, T)[0], (S - K + put * math.exp(r * T)) / S, kc]


def cobertura_d5(carpeta, fechas, r_tot, r_pre, par):
    """fechas, r_tot y r_pre: todos los días del fondo (la función corta en inicio y fecha_valoracion)."""
    cv = curva(carpeta)
    r = float(cv["z"](float(par["T"]))[0])
    bo, vencidos = bonos(carpeta, cv, str(par["fecha_valoracion"]).strip(), float(par["shock_pb"]))
    val = list(cv["b"]) + [cv["t1"], cv["t2"], cv["rmse_pb"], r] + opciones(fechas, r_tot, r_pre, par, r) + bo
    return dict(zip(METRICAS_D5, val)), dict(zip(CALIDAD_D5, cv["calidad"] + [vencidos])), cv
