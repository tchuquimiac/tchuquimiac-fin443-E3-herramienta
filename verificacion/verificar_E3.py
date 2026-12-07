"""Verificación independiente de la herramienta (segunda implementación, escrita aparte y sin importar e3/).

- Lector: con pandas (merge y groupby), traducción directa del lector de la pauta publicada del D5 (R),
  pero con todo el mercado para el índice.
- D4: bucles simples día a día (sin ventanas deslizantes vectorizadas).
- D5: traducción línea a línea de pauta_desafio5.R (curva, bonos y opciones).
- D6: fórmulas del enunciado con bucles; GARCH evaluado par a par.
Uso: python verificacion/verificar_E3.py <carpeta_datos> <RUT> <resultados_E3.csv a comparar>
"""
import math
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

datos, rut, archivo = sys.argv[1:4]
f = lambda a: f"{datos}/{a}"
N01 = NormalDist()

# ----------------------------------------------------------------------------- lector (pauta D5, todo el mercado)
mae = pd.read_csv(f("maestro_emisores.csv"), dtype=str)
scl = pd.read_csv(f("precios_SCL.csv"), sep=";", decimal=",", dtype={"fecha": str, "ticker": str})
nyc = pd.read_csv(f("precios_NYC.csv"), dtype={"date": str, "ticker": str})
tc = pd.read_csv(f("tipo_cambio.csv"), sep=";", decimal=",", dtype={"fecha": str})
eve = pd.read_csv(f("eventos_corporativos.csv"), dtype={"ticker": str, "fecha": str, "tipo": str})
sal = pd.read_csv(f("salidas_de_bolsa.csv"), sep=";", decimal=",", dtype={"id": str, "ultimo_dia": str})
carts = pd.read_csv(f("carteras_E3.csv"), dtype=str)
cart = carts[carts.rut == rut][["id", "peso"]].copy()
cart["peso"] = cart.peso.astype(float)

scl["fecha"] = pd.to_datetime(scl.fecha, format="%d/%m/%Y")
nyc["fecha"] = pd.to_datetime(nyc.date, format="%Y-%m-%d")
tc["fecha"] = pd.to_datetime(tc.fecha, format="%d-%m-%Y")
x = pd.concat([pd.DataFrame({"fecha": scl.fecha, "ticker": scl.ticker, "precio": scl.cierre, "version": scl.version, "bolsa": "SCL"}),
               pd.DataFrame({"fecha": nyc.fecha, "ticker": nyc.ticker, "precio": nyc.close, "version": nyc.version, "bolsa": "NYC"})],
              ignore_index=True)
FE = np.sort(x.fecha.unique())
x = x.sort_values(["fecha", "ticker", "version"], ascending=[True, True, False], kind="stable")
x = x.drop_duplicates(["fecha", "ticker"], keep="first")
mae["desde"] = pd.to_datetime(mae.desde)
mae["hasta"] = pd.to_datetime(mae.hasta.replace("9999-12-31", "2262-04-01"))


def a_id(df):
    m = df.merge(mae[["id", "ticker", "desde", "hasta"]], on="ticker", how="left")
    m = m[(m.fecha >= m.desde) & (m.fecha <= m.hasta)]
    return m.drop(columns=["desde", "hasta"])


x = a_id(x)
sal["ultimo_dia"] = pd.to_datetime(sal.ultimo_dia)
x = x.merge(sal[["id", "ultimo_dia"]], on="id", how="left")
x = x[x.ultimo_dia.isna() | (x.fecha <= x.ultimo_dia)].drop(columns="ultimo_dia")
tc = tc.dropna().sort_values("fecha")
x = x.sort_values("fecha")
x = pd.merge_asof(x, tc.rename(columns={"clp_por_usd": "tcv"}), on="fecha", direction="backward")
x["fx"] = np.where(x.bolsa == "SCL", x.tcv, 1.0)
eve["fecha"] = pd.to_datetime(eve.fecha)
ev = a_id(eve)
spl = ev[ev.tipo == "SPLIT"].groupby(["id", "fecha"]).valor.prod().rename("k")
div = ev[ev.tipo == "DIVIDENDO"].groupby(["id", "fecha"]).valor.sum().rename("D")
x = x.merge(spl, on=["id", "fecha"], how="left").merge(div, on=["id", "fecha"], how="left")
x["k"] = x.k.fillna(1.0); x["D"] = x.D.fillna(0.0)
x = x.sort_values(["id", "fecha"]).reset_index(drop=True)
ant = (x.precio / x.fx).groupby(x.id).shift(1)
x["rt"] = ((x.precio * x.k + x.D) / x.fx) / ant - 1
x["rp"] = (x.precio * x.k / x.fx) / ant - 1
x = x.dropna(subset=["rt"])
pos_fe = {d: i for i, d in enumerate(FE)}
x["t"] = x.fecha.map(pos_fe)
fin = []                                                    # retorno final: primer día del fondo después de ultimo_dia
for _, s in sal.iterrows():
    t = int(np.searchsorted(FE, np.datetime64(s.ultimo_dia), side="right"))
    if t < len(FE):
        fin.append((s.id, t, s.retorno_final))
fin = pd.DataFrame(fin, columns=["id", "t", "rf"])

# índice de mercado
suma = x.groupby("t").rt.sum().reindex(range(len(FE)), fill_value=0.0) + fin.groupby("t").rf.sum().reindex(range(len(FE)), fill_value=0.0)
cnt = x.groupby("t").rt.count().reindex(range(len(FE)), fill_value=0) + fin.groupby("t").rf.count().reindex(range(len(FE)), fill_value=0)
RM = np.where(cnt > 0, suma / cnt.replace(0, 1), 0.0).astype(float)


def serie(col):
    w = dict(zip(cart.id, cart.peso))
    xc = x[x.id.isin(w)]
    s = (xc[col] * xc.id.map(w)).groupby(xc.t).sum().reindex(range(len(FE)), fill_value=0.0).to_numpy().copy()
    for _, r in fin[fin.id.isin(w)].iterrows():
        s[r.t] += w[r.id] * r.rf
    return s


RT, RP = serie("rt"), serie("rp")
FE = pd.to_datetime(FE)

# ----------------------------------------------------------------------------- D4 con bucles
p4 = pd.read_csv(f("parametros_riesgo.csv")).iloc[0]
a4, v4 = float(p4.alfa), int(p4.ventana)
m = FE >= pd.Timestamp(p4.inicio)
rp, rm = RT[m], RM[m]
L = -rp; n = len(L); z = N01.inv_cdf(a4)


def cuantil(v, a):                                          # tipo 7 (interpolación lineal), escrito a mano
    s = sorted(v); h = (len(s) - 1) * a; lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def sd(v):
    mu = sum(v) / len(v)
    return math.sqrt(sum((u - mu) ** 2 for u in v) / (len(v) - 1))


VH = cuantil(L, a4); ES = np.mean([l for l in L if l >= VH])
VN = -np.mean(rp) + sd(rp) * z; ESN = -np.mean(rp) + sd(rp) * N01.pdf(z) / (1 - a4)
I = []
for t in range(v4, n):
    I.append(1 if L[t] > cuantil(L[t - v4:t], a4) else 0)


def lr_uc(I, p):
    T, N = len(I), sum(I); ph = N / T
    ll = lambda q: (T - N) * math.log(1 - q) + (N * math.log(q) if N else 0)
    return -2 * (ll(p) - ll(ph)) if 0 < N < T else -2 * ll(p)


def lr_ind(I):
    c = {(i, j): 0 for i in (0, 1) for j in (0, 1)}
    for a, b in zip(I[:-1], I[1:]):
        c[(a, b)] += 1
    xl = lambda a, b: a * math.log(b) if a else 0.0
    p01 = c[0, 1] / (c[0, 0] + c[0, 1]); p11 = c[1, 1] / (c[1, 0] + c[1, 1]) if c[1, 0] + c[1, 1] else 0
    pi = (c[0, 1] + c[1, 1]) / (len(I) - 1)
    l0 = xl(c[0, 0] + c[1, 0], 1 - pi) + xl(c[0, 1] + c[1, 1], pi)
    l1 = xl(c[0, 0], 1 - p01) + xl(c[0, 1], p01) + xl(c[1, 0], 1 - p11) + xl(c[1, 1], p11)
    return -2 * (l0 - l1)


K = lr_uc(I, 1 - a4); C = lr_ind(I)
beta = np.cov(rp, rm)[0, 1] / np.var(rm, ddof=1)
ver = {"N_DIAS": n, "RET_ACUM": np.prod(1 + rp) - 1, "VAR_HIST": VH, "ES_HIST": ES, "VAR_NORMAL": VN, "ES_NORMAL": ESN,
       "BT_INCUMPL_HIST": sum(I), "KUPIEC_PVALOR": math.erfc(math.sqrt(K / 2)), "CHRIST_PVALOR_CC": math.exp(-(K + C) / 2),
       "BETA_MERCADO": beta}

# ----------------------------------------------------------------------------- D5: pauta_desafio5.R traducida
p5 = pd.read_csv(f("parametros_D5.csv"), dtype={"fecha_valoracion": str, "inicio": str}).iloc[0]
d = pd.read_csv(f("tasas_mercado.csv"), comment="#")
d = d.sort_values(["instrumento", "version"], ascending=[True, False], kind="stable")
d = d[~d.instrumento.duplicated()]
d = d[d.estado == "ok"]
y = np.where(d.tasa > 0.3, d.tasa / 100, d.tasa)
mm = np.where(d.unidad == "dias", d.plazo / 365, np.where(d.unidad == "meses", d.plazo / 12, d.plazo)).astype(float)
zz = np.where(d.convencion == "continua", y, np.where(d.convencion == "efectiva_anual", np.log(1 + y), 2 * np.log(1 + y / 2)))


def base(m, t1, t2):
    m = np.atleast_1d(np.asarray(m, float)); f1 = (1 - np.exp(-m / t1)) / (m / t1)
    return np.column_stack([np.ones_like(m), f1, f1 - np.exp(-m / t1), (1 - np.exp(-m / t2)) / (m / t2) - np.exp(-m / t2)])


best = (math.inf,)
for t1 in [0.25 * i for i in range(1, 21)]:
    for t2 in [5.5 + 0.5 * i for i in range(30)]:
        Xb = base(mm, t1, t2); Q, R = np.linalg.qr(Xb); b = np.linalg.solve(R, Q.T @ zz)
        sse = float(np.sum((zz - Xb @ b) ** 2))
        if sse < best[0] - 1e-18:
            best = (sse, b, t1, t2)
zf = lambda t: base(t, best[2], best[3]) @ best[1]
r = float(zf(float(p5["T"]))[0])
bo = pd.read_csv(f("bonos_fondo.csv"))
fv = pd.Timestamp(p5.fecha_valoracion)
fl = []
for _, b in bo.iterrows():
    venc = pd.Timestamp(b.vencimiento)
    if venc <= fv:
        continue
    k = 0
    while True:
        fe = venc - pd.DateOffset(months=int(12 / b.frecuencia) * k)   # ojo: en días 29-31 difiere de R (no ocurre en la base E3)
        if fe <= fv:
            break
        fl.append(((fe - fv).days / 365, b.nominal_usd_mm * b.cupon_anual_pct / 100 / b.frecuencia + (b.nominal_usd_mm if k == 0 else 0)))
        k += 1
tt = np.array([a for a, _ in fl]); cf = np.array([c for _, c in fl]); zt = zf(tt)
P = lambda s: float(np.sum(cf * np.exp(-(zt + s) * tt)))
h = 1e-4; P0, Pu, Pd = P(0), P(h), P(-h); sh = float(p5.shock_pb) / 1e4
Dm = (Pd - Pu) / (2 * P0 * h); Cx = (Pu + Pd - 2 * P0) / (P0 * h * h)

usar = (FE >= pd.Timestamp(p5.inicio)) & (FE <= fv)
rpp = RP[usar]; dv = (RT - RP)[usar]; n5 = len(rpp); v = int(p5.ventana)
lam, ga, gb, H = float(p5["lambda"]), float(p5.garch_alfa), float(p5.garch_beta), int(p5.horizonte_dias)
s_hist = sd(list(rpp[n5 - v:])) * math.sqrt(252)
s0 = float(np.var(rpp[:v], ddof=1)); om = (1 - ga - gb) * s0
g2 = [None] * n5; g2[v] = s0
for t in range(v + 1, n5):
    g2[t] = om + ga * rpp[t - 1] ** 2 + gb * g2[t - 1]
g2n = om + ga * rpp[-1] ** 2 + gb * g2[-1]
fc = []; g = g2n                                            # promedio de los pronósticos día a día (no fórmula cerrada)
for k in range(H):
    fc.append(g); g = om + (ga + gb) * g
s_g = math.sqrt(252 * np.mean(fc))
q = math.log(1 + sum(dv[n5 - 252:]))
S, Kp, T = float(p5.S0), float(p5.k_put) * float(p5.S0), float(p5["T"])


def bsf(Kx, s):
    d1 = (math.log(S / Kx) + (r - q + s * s / 2) * T) / (s * math.sqrt(T)); d2 = d1 - s * math.sqrt(T)
    return (Kx * math.exp(-r * T) * N01.cdf(-d2) - S * math.exp(-q * T) * N01.cdf(-d1),
            S * math.exp(-q * T) * N01.cdf(d1) - Kx * math.exp(-r * T) * N01.cdf(d2), d1)


put, call, d1 = bsf(Kp, s_g)
lo, hi = S, 10 * S                                          # collar por secante/bisección propia
for _ in range(200):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if bsf(mid, s_g)[1] - put > 0 else (lo, mid)
ver.update({"R_T": r, "Q_DIVIDENDOS": q, "SIGMA_HIST": s_hist, "BS_PUT": put, "PUT_DELTA": -math.exp(-q * T) * N01.cdf(-d1),
            "COLLAR_K_CALL": (lo + hi) / 2, "VALOR_BONOS": P0, "DURACION_MOD": Dm, "CONVEXIDAD": Cx,
            "CAMBIO_SHOCK_REAL": P(sh) / P0 - 1})
ver5_extra = {"SIGMA_GARCH_T": s_g, "PARIDAD": call - put - (S * math.exp(-q * T) - Kp * math.exp(-r * T))}

# ----------------------------------------------------------------------------- D6 con bucles
p6 = pd.read_csv(f("parametros_D6.csv"), dtype={"inicio": str, "fin_estimacion": str}).iloc[0]
tb = pd.read_csv(f("tbill_3m.csv"), dtype=str)
tb["d"] = pd.to_datetime(tb.DATE, format="%m/%d/%Y")
tb["v"] = pd.to_numeric(tb.DTB3, errors="coerce")
tb = tb.dropna().sort_values("d")
m6 = FE >= pd.Timestamp(p6.inicio)
F6 = FE[m6]; r6 = RT[m6]; rm6 = RM[m6]
rf = pd.merge_asof(pd.DataFrame({"d": F6}), tb[["d", "v"]], on="d").v.to_numpy() / 100 / 252
dm = F6 <= pd.Timestamp(p6.fin_estimacion); n6 = int(dm.sum())
e = (r6 - rf)[dm]; em = (rm6 - rf)[dm]
Lg = int(4 * (n6 / 100) ** (2 / 9)); eb = e.mean()
gam = lambda j: sum((e[t] - eb) * (e[t - j] - eb) for t in range(j, n6)) / n6
Vnw = gam(0) + 2 * sum((1 - j / (Lg + 1)) * gam(j) for j in range(1, Lg + 1))
X = np.column_stack([np.ones(n6), em]); bb = np.linalg.lstsq(X, e, rcond=None)[0]; u = e - X @ bb
Sm = sum(u[t] ** 2 * np.outer(X[t], X[t]) for t in range(n6))
for j in range(1, Lg + 1):
    wj = 1 - j / (Lg + 1)
    for t in range(j, n6):
        Sm = Sm + wj * u[t] * u[t - j] * (np.outer(X[t], X[t - j]) + np.outer(X[t - j], X[t]))
Bi = np.linalg.inv(X.T @ X); Vb = Bi @ Sm @ Bi
rD = r6[dm]; s0 = float(np.var(rD, ddof=1))


def ll(al, be):
    s2 = s0; tot = 0.0; om_ = (1 - al - be) * s0
    for t in range(n6):
        if t:
            s2 = om_ + al * rD[t - 1] ** 2 + be * s2
        tot += math.log(2 * math.pi) + math.log(s2) + rD[t] ** 2 / s2
    return -tot / 2


best = (-math.inf,)
for ia in range(1, 31):
    for ib in range(50, 99):
        if ia + ib >= 99.5:
            continue
        val = ll(ia / 100, ib / 100)
        if val > best[0]:
            best = (val, ia / 100, ib / 100)
GA, GB = best[1], best[2]
lam6, V6 = float(p6["lambda"]), int(p6.ventana)
hr, hg = s0, s0; qq = [[], [], []]
for t in range(len(r6)):
    if t >= n6:
        hh = float(np.var(r6[max(t - V6, 0):t], ddof=1))
        for i, hx in enumerate((hh, hr, hg)):
            qq[i].append(math.log(hx) + r6[t] ** 2 / hx)
    hr = lam6 * hr + (1 - lam6) * r6[t] ** 2
    hg = (1 - GA - GB) * s0 + GA * r6[t] ** 2 + GB * hg
Ql = [float(np.mean(a)) for a in qq]
ver.update({"T_CLASICO": eb / (sd(list(e)) / math.sqrt(n6)), "T_NW": eb / math.sqrt(Vnw / n6), "ALFA_ANUAL": 252 * bb[0],
            "T_ALFA_NW": bb[0] / math.sqrt(Vb[0, 0]), "GARCH_ALFA": GA, "GARCH_BETA": GB, "QLIKE_HIST": Ql[0],
            "QLIKE_EWMA": Ql[1], "QLIKE_GARCH": Ql[2], "MEJOR_MODELO": int(np.argmin(Ql)) + 1})

# ----------------------------------------------------------------------------- comparación
her = pd.read_csv(archivo).set_index("metrica").valor
peor = 0.0
print(f"{'métrica':22s}{'herramienta':>22s}{'verificación':>22s}{'dif. relativa':>16s}")
for k in her.index:
    a, b = float(her[k]), float(ver[k])
    dr = abs(a - b) / max(abs(b), 1e-300) if b != 0 else abs(a)
    peor = max(peor, dr)
    print(f"{k:22s}{a:22.12g}{b:22.12g}{dr:16.2e}{'  <-- REVISAR' if dr > 1e-6 else ''}")
print(f"\nDiferencia relativa máxima: {peor:.2e} (tolerancia del examen: 1e-4)")
print(f"Extra D5: sigma GARCH horizonte {ver5_extra['SIGMA_GARCH_T']:.10f} (suma día a día), paridad {ver5_extra['PARIDAD']:.2e}")
