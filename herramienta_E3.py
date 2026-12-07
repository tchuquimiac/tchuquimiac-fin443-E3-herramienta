"""Herramienta de riesgo FIN443 - Examen E3, Parte B.
Autor: Tomás Chuquimia (RUT 21749187-8). Programación en Finanzas, UAI Magíster en Finanzas 2026.

Uso:
    python herramienta_E3.py <carpeta_datos> <RUT> <carpeta_salida>

Lee las bases crudas de <carpeta_datos> (no la modifica), toma la cartera de <RUT> desde carteras_E3.csv y
escribe en <carpeta_salida> (la crea si no existe):
    resultados_E3.csv   las 30 métricas del examen (metrica,valor), en el orden de metricas_E3.csv
    riesgo.csv, calidad_datos.csv, backtest.csv          salidas completas del D4
    resultados_D5.csv, calidad_tasas.csv, curva_D5.csv   salidas completas del D5
    resultados_D6.csv, calidad_D6.csv, series_D6.csv     salidas completas del D6
    cartera.csv, resumen.txt
Requiere Python 3.9+ con numpy y pandas (nada más).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from e3.cobertura import cobertura_d5
from e3.habilidad import habilidad_d6
from e3.lector import a_dias, a_texto, leer_mercado, leer_parametros, series_cartera
from e3.riesgo import riesgo_d4

METRICAS_E3 = ["N_DIAS", "RET_ACUM", "VAR_HIST", "ES_HIST", "VAR_NORMAL", "ES_NORMAL", "BT_INCUMPL_HIST",
               "KUPIEC_PVALOR", "CHRIST_PVALOR_CC", "BETA_MERCADO",
               "R_T", "Q_DIVIDENDOS", "SIGMA_HIST", "BS_PUT", "PUT_DELTA", "COLLAR_K_CALL", "VALOR_BONOS",
               "DURACION_MOD", "CONVEXIDAD", "CAMBIO_SHOCK_REAL",
               "T_CLASICO", "T_NW", "ALFA_ANUAL", "T_ALFA_NW", "GARCH_ALFA", "GARCH_BETA", "QLIKE_HIST",
               "QLIKE_EWMA", "QLIKE_GARCH", "MEJOR_MODELO"]


def norm_rut(r):
    return str(r).strip().upper().replace(".", "").replace("-", "").replace(" ", "")


def valor_txt(x):
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return repr(float(x))                              # punto decimal y todos los dígitos


def escribir(ruta, cab, d):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        f.write(cab + "\n")
        for k, x in d.items():
            f.write(f"{k},{valor_txt(x)}\n")


def main(argv):
    if len(argv) != 3:
        sys.exit("Uso: python herramienta_E3.py <carpeta_datos> <RUT> <carpeta_salida>")
    datos, rut, salida = argv
    datos = os.path.abspath(datos)
    salida = os.path.abspath(salida)
    if not os.path.isdir(datos):
        sys.exit(f"No existe la carpeta de datos: {datos}")
    os.makedirs(salida, exist_ok=True)
    t0 = time.time()

    # 1. Cartera del RUT
    cart = pd.read_csv(os.path.join(datos, "carteras_E3.csv"), dtype=str)
    cart.columns = [c.strip().lower() for c in cart.columns]
    cart = cart[cart["rut"].map(norm_rut) == norm_rut(rut)][["id", "peso"]].copy()
    if cart.empty:
        sys.exit(f"El RUT {rut} no está en carteras_E3.csv")
    cart["id"] = cart["id"].str.strip()
    cart["peso"] = cart["peso"].astype(float)
    cart.to_csv(os.path.join(salida, "cartera.csv"), index=False)

    # 2. Datos crudos -> retornos (lector del D4: reglas 1 a 8)
    base = leer_mercado(datos)
    F = base["FECHAS"]
    r_tot, r_pre, cal_cart = series_cartera(base, cart)
    rm = base["rm"]

    # 3. Riesgo (D4)
    par4 = leer_parametros(os.path.join(datos, "parametros_riesgo.csv"))
    m = F >= a_dias([str(par4["inicio"]).strip()])[0]
    d4, bt = riesgo_d4(F[m], r_tot[m], rm[m], par4)
    cal4 = {k: base["calidad"][k] for k in ["FILAS_SCL", "FILAS_NYC", "DIAS_FONDO", "PARES_DUPLICADOS",
                                            "EMISORES_CON_CAMBIO_TICKER", "DIAS_FONDO_SIN_TC", "FILAS_POST_SALIDA"]}
    cal4.update(cal_cart)

    # 4. Cobertura y tasas (D5)
    par5 = leer_parametros(os.path.join(datos, "parametros_D5.csv"))
    d5, cal5, cv = cobertura_d5(datos, F, r_tot, r_pre, par5)

    # 5. Habilidad o suerte y pronóstico de volatilidad (D6)
    par6 = leer_parametros(os.path.join(datos, "parametros_D6.csv"))
    d6, cal6, ser6 = habilidad_d6(datos, F, r_tot, rm, par6)

    # 6. Escribir
    todo = {**d4, **d5, **d6}
    escribir(os.path.join(salida, "resultados_E3.csv"), "metrica,valor", {k: todo[k] for k in METRICAS_E3})
    escribir(os.path.join(salida, "riesgo.csv"), "metrica,valor", d4)
    escribir(os.path.join(salida, "calidad_datos.csv"), "indicador,valor", cal4)
    bt.to_csv(os.path.join(salida, "backtest.csv"), index=False, float_format="%.17g")
    escribir(os.path.join(salida, "resultados_D5.csv"), "metrica,valor", d5)
    escribir(os.path.join(salida, "calidad_tasas.csv"), "indicador,valor", cal5)
    cv["tabla"].assign(z_nss=cv["z"](cv["tabla"]["plazo_anos"].to_numpy())).to_csv(
        os.path.join(salida, "curva_D5.csv"), index=False, float_format="%.10g")
    escribir(os.path.join(salida, "resultados_D6.csv"), "metrica,valor", d6)
    escribir(os.path.join(salida, "calidad_D6.csv"), "indicador,valor", cal6)
    pd.DataFrame({"fecha": a_texto(ser6["fecha"]), "r_cartera": ser6["r"], "r_mercado": ser6["rm"],
                  "rf": ser6["rf"], "h_riskmetrics": ser6["h_rm"], "h_garch": ser6["h_garch"]}).to_csv(
        os.path.join(salida, "series_D6.csv"), index=False, float_format="%.12g")

    nombres = {1: "histórica", 2: "RiskMetrics", 3: "GARCH"}
    resumen = [
        f"Herramienta de riesgo FIN443 - RUT {rut} - {len(cart)} emisores - datos: {datos}",
        f"Panel: {a_texto([F[0]])[0]} a {a_texto([F[-1]])[0]} ({len(F)} días del fondo)",
        f"[D4] {d4['N_DIAS']} días desde {par4['inicio']}: VaR hist {d4['VAR_HIST']:.4%}, ES hist {d4['ES_HIST']:.4%}, "
        f"VaR normal {d4['VAR_NORMAL']:.4%} (alfa {par4['alfa']}); backtest {d4['BT_INCUMPL_HIST']} incumplimientos en "
        f"{d4['BT_N_OBS']} días, Kupiec p {d4['KUPIEC_PVALOR']:.3f}, Christoffersen cc p {d4['CHRIST_PVALOR_CC']:.3f}; "
        f"beta {d4['BETA_MERCADO']:.3f}",
        f"[D5] r = {d5['R_T']:.4%}, q = {d5['Q_DIVIDENDOS']:.4%}, sigma hist {d5['SIGMA_HIST']:.2%}, sigma GARCH "
        f"{d5['SIGMA_GARCH_T']:.2%}; put {d5['BS_PUT']:.4f} (delta {d5['PUT_DELTA']:.3f}), collar K call "
        f"{d5['COLLAR_K_CALL']:.3f}; bonos {d5['VALOR_BONOS']:.3f} MM USD, D {d5['DURACION_MOD']:.3f}, "
        f"+{par5['shock_pb']} pb -> {d5['CAMBIO_SHOCK_REAL']:.3%}",
        f"[D6] exceso medio t {d6['T_CLASICO']:.3f} (NW {d6['T_NW']:.3f}); alfa anual {d6['ALFA_ANUAL']:.4f} "
        f"(t NW {d6['T_ALFA_NW']:.3f}), beta {d6['BETA']:.3f}; GARCH {d6['GARCH_ALFA']:.2f}/{d6['GARCH_BETA']:.2f}; "
        f"QLIKE {d6['QLIKE_HIST']:.4f} / {d6['QLIKE_EWMA']:.4f} / {d6['QLIKE_GARCH']:.4f} -> mejor "
        f"{nombres[d6['MEJOR_MODELO']]}",
        f"Listo en {time.time() - t0:.1f} s. Salida: {salida}",
    ]
    with open(os.path.join(salida, "resumen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(resumen) + "\n")
    print("\n".join(resumen))


if __name__ == "__main__":
    main(sys.argv[1:])
