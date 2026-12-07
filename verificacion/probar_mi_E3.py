"""Traducción a Python de probar_mi_E3.R (el revisor del curso), para correrlo sin R.
Ejecuta la herramienta en una carpeta de salida NUEVA, mide el tiempo y revisa el formato y las propiedades
que toda respuesta correcta cumple. Pasarlo no garantiza cifras correctas.
Uso: python verificacion/probar_mi_E3.py <carpeta_datos> <RUT>   (desde la carpeta del repositorio)
"""
import math
import os
import subprocess
import sys
import tempfile
import time

import pandas as pd

datos, rut = sys.argv[1], sys.argv[2]
sal = os.path.join(tempfile.mkdtemp(), "salida_E3_" + time.strftime("%H%M%S"))
aqui = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cmd = [sys.executable, os.path.join(aqui, "herramienta_E3.py"), datos, rut, sal]
n_fallas = 0


def ok(c, m):
    global n_fallas
    n_fallas += not c
    print("[OK]   " if c else "[FALLA]", m)


t0 = time.time()
st = subprocess.run(cmd).returncode
seg = time.time() - t0
ok(st == 0, f"el comando termina sin error (código {st})")
ok(seg < 1800, f"tarda menos de 30 minutos ({seg:.0f} s)")
f = os.path.join(sal, "resultados_E3.csv")
ok(os.path.exists(f), "escribe resultados_E3.csv en la carpeta de salida")
if not os.path.exists(f):
    sys.exit(1)
x = pd.read_csv(f, dtype=str)
ok(list(x.columns) == ["metrica", "valor"], "columnas: metrica,valor")
esp = ["N_DIAS", "RET_ACUM", "VAR_HIST", "ES_HIST", "VAR_NORMAL", "ES_NORMAL", "BT_INCUMPL_HIST", "KUPIEC_PVALOR",
       "CHRIST_PVALOR_CC", "BETA_MERCADO", "R_T", "Q_DIVIDENDOS", "SIGMA_HIST", "BS_PUT", "PUT_DELTA", "COLLAR_K_CALL",
       "VALOR_BONOS", "DURACION_MOD", "CONVEXIDAD", "CAMBIO_SHOCK_REAL", "T_CLASICO", "T_NW", "ALFA_ANUAL", "T_ALFA_NW",
       "GARCH_ALFA", "GARCH_BETA", "QLIKE_HIST", "QLIKE_EWMA", "QLIKE_GARCH", "MEJOR_MODELO"]
ok(list(x["metrica"]) == esp, "las 30 métricas, con esos nombres y en ese orden")
v = dict(zip(x["metrica"], pd.to_numeric(x["valor"], errors="coerce")))
ok(all(math.isfinite(v.get(k, float("nan"))) for k in esp), "todos los valores son números (punto decimal, sin %, sin NA)")
p = v.get
ok(p("ES_HIST") >= p("VAR_HIST") and p("ES_NORMAL") >= p("VAR_NORMAL"), "ES >= VaR")
ok(0 < p("VAR_HIST") < 0.2, "VAR_HIST positivo y en fracción (no en %)")
ok(all(0 <= p(k) <= 1 for k in ("KUPIEC_PVALOR", "CHRIST_PVALOR_CC")), "valores p entre 0 y 1")
ok(-0.05 < p("R_T") < 0.2, "R_T en fracción")
ok(p("BS_PUT") > 0 and -1 < p("PUT_DELTA") < 0, "put positiva con delta entre -1 y 0")
ok(p("COLLAR_K_CALL") > 100, "strike de la call del collar sobre S0 = 100")
ok(p("DURACION_MOD") > 0 and p("CONVEXIDAD") > 0 and p("CAMBIO_SHOCK_REAL") < 0,
   "duración y convexidad positivas; un alza de tasas hace perder")
ok(p("GARCH_ALFA") + p("GARCH_BETA") < 1, "GARCH estacionario (alfa + beta < 1)")
q = [p("QLIKE_HIST"), p("QLIKE_EWMA"), p("QLIKE_GARCH")]
ok(p("MEJOR_MODELO") == q.index(min(q)) + 1, "MEJOR_MODELO = el de menor QLIKE")
print("\nSalida en:", sal)
sys.exit(1 if n_fallas else 0)
