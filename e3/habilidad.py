"""Pieza D6: ¿habilidad o suerte? (t clásico y Newey-West, alfa y beta contra el mercado) y ¿qué modelo de
volatilidad pronostica mejor? (GARCH estimado por grilla, QLIKE fuera de muestra). Reglas A a E del
enunciado del Desafío 6, con parametros_D6.csv y tbill_3m.csv."""
import math
import re
from statistics import NormalDist

import numpy as np

from .lector import a_dias
from .riesgo import kupiec, pv1

METRICAS_D6 = ["N_IS", "MEDIA_EXCESO", "T_CLASICO", "NW_LAGS", "T_NW", "ALFA_ANUAL", "BETA", "T_ALFA_CLASICO",
               "T_ALFA_NW", "T_BETA_NW", "GARCH_ALFA", "GARCH_BETA", "GARCH_PERSISTENCIA", "GARCH_VIDA_MEDIA",
               "GARCH_LOGVER", "LOGVER_D4", "LOGVER_RM", "N_OOS", "QLIKE_HIST", "QLIKE_EWMA", "QLIKE_GARCH",
               "MEJOR_MODELO", "INCUMPL_GARCH_OOS", "KUPIEC_PVALOR_GARCH_OOS", "VOL_GARCH_SIGUIENTE"]
CALIDAD_D6 = ["FILAS_TBILL", "TBILL_FALTANTES", "DIAS_FONDO_SIN_TBILL", "RF_PROMEDIO_PCT"]
LN2PI = math.log(2 * math.pi)


# ----------------------------------------------------------------------------- lector del T-bill (proveedor)
def fechas_tbill(textos):
    """Fechas del proveedor a días desde 1970. Acepta aaaa-mm-dd, aaaammdd y dd/mm/aaaa o mm/dd/aaaa (también
    con '-' o '.'). El orden día/mes se decide con los datos: si algún primer número es > 12 es día/mes; si
    algún segundo número es > 12 es mes/día; si ninguno lo aclara, '/' es mes/día (FRED) y '-' o '.' día-mes.
    Devuelve -1 en las fechas que no se pueden leer."""
    out = np.full(len(textos), -1, dtype=np.int64)
    iso = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
    compacta = re.compile(r"(\d{4})(\d{2})(\d{2})")
    final = re.compile(r"(\d{1,2})([-/.])(\d{1,2})[-/.](\d{4})")
    grupos, ymd = {}, []
    for i, t in enumerate(textos):
        t = t.strip().strip('"').strip().split(" ")[0].split("T")[0]
        m = iso.fullmatch(t) or compacta.fullmatch(t)
        if m:
            ymd.append((i, int(m.group(1)), int(m.group(2)), int(m.group(3))))
            continue
        m = final.fullmatch(t)
        if m:
            grupos.setdefault(m.group(2), []).append((i, int(m.group(1)), int(m.group(3)), int(m.group(4))))
    for sep, filas in grupos.items():
        a = np.array([f[1] for f in filas]); b = np.array([f[2] for f in filas])
        dia_primero = True if (a > 12).any() else False if (b > 12).any() else sep != "/"
        for (i, x, y, an) in filas:
            ymd.append((i, an, y, x) if dia_primero else (i, an, x, y))
    for (i, an, me, di) in ymd:
        try:
            out[i] = (np.datetime64(f"{an:04d}-{me:02d}-{di:02d}", "D") - np.datetime64("1970-01-01", "D")).astype(np.int64)
        except ValueError:
            out[i] = -1
    return out


def numero(t, dec):
    """Texto a número; '.', '', 'NA', 'ND', '#N/A' quedan como NaN (sin dato)."""
    t = t.strip().strip('"').strip().replace("%", "").strip()
    if dec == ",":
        t = t.replace(".", "").replace(",", ".") if t.count(",") == 1 else t
    try:
        x = float(t)
    except ValueError:
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def leer_tbill(archivo):
    with open(archivo, "rb") as f:
        crudo = f.read()
    try:
        texto = crudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = crudo.decode("latin-1")
    lineas = [l for l in texto.splitlines() if not l.startswith("#")]
    cab, datos = lineas[0], [l for l in lineas[1:] if l.strip() != ""]
    sep = max([";", ",", "\t"], key=cab.count)
    dec = "," if sep == ";" else "."
    partes = [l.split(sep) for l in datos]
    dias = fechas_tbill([p[0] for p in partes])
    val = np.array([numero(p[1] if len(p) > 1 else "", dec) for p in partes])
    faltan = int((np.isnan(val) | (dias < 0)).sum())
    ok = ~np.isnan(val) & (dias >= 0)
    dias, val = dias[ok], val[ok]
    o = np.argsort(dias, kind="stable")                 # el archivo viene desordenado
    dias, val = dias[o], val[o]
    ultimo = np.ones(len(dias), bool)                   # fechas repetidas: vale la última del archivo
    ultimo[:-1] = dias[1:] != dias[:-1]
    return dias[ultimo], val[ultimo], len(datos), faltan


# ----------------------------------------------------------------------------- GARCH
def logver_garch(r, om, al, be, s_ini):
    """Log-verosimilitud normal con sigma2_1 = s_ini y sigma2_t = om + al r_{t-1}^2 + be sigma2_{t-1}.
    al, be y om pueden ser vectores (toda la grilla de una vez)."""
    s2 = np.full(np.broadcast(np.asarray(al, float), np.asarray(be, float)).shape, s_ini, dtype=float)
    ll = np.zeros_like(s2)
    for t in range(len(r)):
        if t > 0:
            s2 = om + al * r[t - 1] ** 2 + be * s2
        ll += LN2PI + np.log(s2) + r[t] ** 2 / s2
    return -0.5 * ll


def habilidad_d6(carpeta, fechas_todas, rt_todas, rm_todas, par):
    INICIO = a_dias([str(par["inicio"]).strip()])[0]
    FIN = a_dias([str(par["fin_estimacion"]).strip()])[0]
    ALFA, V, LAMBDA = float(par["alfa"]), int(par["ventana"]), float(par["lambda"])
    GA4, GB4 = float(par["garch_alfa_d4"]), float(par["garch_beta_d4"])
    m = fechas_todas >= INICIO
    fechas, rt, rmt = fechas_todas[m], rt_todas[m], rm_todas[m]
    dm = fechas <= FIN
    n, Ntot = int(dm.sum()), len(rt)

    # B. tasa libre de riesgo: última cotización válida en o antes de cada día; rf = DTB3/100/252
    tb_d, tb_v, filas, faltan = leer_tbill(f"{carpeta}/tbill_3m.csv")
    if len(tb_d) == 0:
        raise SystemExit("tbill_3m.csv no tiene ninguna cotización válida.")
    j = np.searchsorted(tb_d, fechas, side="right") - 1
    tasa = tb_v[np.maximum(j, 0)]
    rf = tasa / 100 / 252
    e, em = rt - rf, rmt - rf
    cal = dict(zip(CALIDAD_D6, [filas, faltan, int((~np.isin(fechas, tb_d)).sum()), float(tasa[dm].mean())]))

    # C. ¿habilidad o suerte? (dentro de muestra)
    eD, emD = e[dm], em[dm]
    L = int(math.floor(4 * (n / 100) ** (2 / 9)))
    w = 1 - np.arange(1, L + 1) / (L + 1)                # pesos de Bartlett
    media = float(eD.mean())
    t_cl = media / (eD.std(ddof=1) / math.sqrt(n))
    c = eD - media
    gam = np.array([np.dot(c[k:], c[:n - k]) / n for k in range(L + 1)])
    t_nw = media / math.sqrt((gam[0] + 2 * np.sum(w * gam[1:])) / n)
    X = np.column_stack([np.ones(n), emD])
    XtX_inv = np.linalg.inv(X.T @ X)
    a, b = XtX_inv @ (X.T @ eD)
    u = eD - X @ np.array([a, b])
    cov_cl = (u @ u / (n - 2)) * XtX_inv
    xu = X * u[:, None]
    S = xu.T @ xu
    for k in range(1, L + 1):
        G = xu[k:].T @ xu[:-k]
        S += w[k - 1] * (G + G.T)
    cov_nw = XtX_inv @ S @ XtX_inv

    # D. GARCH(1,1) por grilla (sobre r_t, media cero, varianza objetivo s0)
    rD = rt[dm]
    s0 = float(rD.var(ddof=1))
    ga_i, gb_i = np.meshgrid(np.arange(1, 31), np.arange(50, 99), indexing="ij")   # alfa y luego beta crecientes
    vale = (ga_i + gb_i) < 99.5                          # sin alfa + beta >= 0,995
    ga_v, gb_v = ga_i[vale] / 100, gb_i[vale] / 100
    ll = logver_garch(rD, (1 - ga_v - gb_v) * s0, ga_v, gb_v, s0)
    k = int(np.argmax(ll))                               # empate: el primero
    GA, GB = float(ga_v[k]), float(gb_v[k])

    # E. fuera de muestra: pronósticos con información hasta t-1
    h_rm, h_g = np.empty(Ntot + 1), np.empty(Ntot + 1)
    h_rm[0] = h_g[0] = s0
    om = (1 - GA - GB) * s0
    for t in range(1, Ntot + 1):
        h_rm[t] = LAMBDA * h_rm[t - 1] + (1 - LAMBDA) * rt[t - 1] ** 2
        h_g[t] = om + GA * rt[t - 1] ** 2 + GB * h_g[t - 1]
    fm = np.arange(n, Ntot)
    h_hist = np.array([rt[max(t - V, 0):t].var(ddof=1) for t in fm])
    rF = rt[fm]
    qlike = lambda h: float(np.mean(np.log(h) + rF ** 2 / h)) if len(fm) else float("nan")
    Q = [qlike(h_hist), qlike(h_rm[fm]), qlike(h_g[fm])]
    I = -rF > NormalDist().inv_cdf(ALFA) * np.sqrt(h_g[fm])

    res = dict(zip(METRICAS_D6, [
        n, media, t_cl, L, t_nw, 252 * a, b, a / math.sqrt(cov_cl[0, 0]), a / math.sqrt(cov_nw[0, 0]),
        b / math.sqrt(cov_nw[1, 1]), GA, GB, GA + GB, math.log(0.5) / math.log(GA + GB), float(ll[k]),
        float(logver_garch(rD, (1 - GA4 - GB4) * s0, GA4, GB4, s0)),
        float(logver_garch(rD, 0.0, 1 - LAMBDA, LAMBDA, s0)),          # RiskMetrics = GARCH con omega 0
        len(fm), Q[0], Q[1], Q[2], int(np.argmin(Q)) + 1, int(I.sum()), pv1(kupiec(I, 1 - ALFA)),
        math.sqrt(252 * h_g[Ntot])]))
    series = {"fecha": fechas, "r": rt, "rm": rmt, "rf": rf, "h_hist": None, "h_rm": h_rm[:Ntot], "h_garch": h_g[:Ntot]}
    return res, cal, series
