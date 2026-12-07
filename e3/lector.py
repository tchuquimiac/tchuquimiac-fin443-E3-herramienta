"""Lector de datos crudos (reglas 1 a 8 del Desafío 4).

Lee las siete bases del mercado una sola vez y deja, para todo el mercado, las filas limpias de precios
(emisor, fecha, precio, tipo de cambio, factor de split y dividendo del día). Con eso se arma:
  - el índice de mercado equiponderado (regla 8), con retornos totales;
  - las series diarias de cualquier cartera: retorno total (D4 y D6) y retorno de precio (la cuota sin
    dividendos del D5).
Fechas internas: número de días desde 1970-01-01 (enteros), para ordenar y cruzar rápido.
"""
import math
import re

import numpy as np
import pandas as pd

GRANDE = 10_000_000          # mayor que cualquier fecha en días (9999-12-31 = 2.932.896): llave emisor*GRANDE + fecha


# ----------------------------------------------------------------------------- utilidades de lectura
def formato(archivo):
    """Separador y decimal según la primera línea con datos: ';' => formato chileno (coma decimal)."""
    with open(archivo, encoding="utf-8-sig") as f:
        cab = f.readline()
        while cab.startswith("#"):
            cab = f.readline()
    return (";", ",") if cab.count(";") > cab.count(",") else (",", ".")


def texto(col):
    """Columna como arreglo de textos sin espacios (igual en pandas 2 y 3)."""
    return np.array([str(x).strip() for x in col], dtype=object)


def leer(archivo, **kw):
    sep, dec = formato(archivo)
    df = pd.read_csv(archivo, sep=sep, decimal=dec, encoding="utf-8-sig", comment="#", **kw)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def leer_parametros(archivo):
    """Una fila de parámetros; los nombres de columna se respetan (S0, T) y los textos quedan como texto."""
    sep, dec = formato(archivo)
    df = pd.read_csv(archivo, sep=sep, decimal=dec, encoding="utf-8-sig", comment="#", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df.iloc[0].map(lambda x: str(x).strip())


def a_dias(textos):
    """Fechas en texto (aaaa-mm-dd, dd/mm/aaaa o dd-mm-aaaa) a días desde 1970-01-01."""
    txt = [str(t).strip() for t in np.asarray(textos, dtype=object)]
    if len(txt) == 0:
        return np.array([], dtype=np.int64)
    if all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", t) for t in txt):          # ISO (numpy acepta 9999-12-31)
        return np.array(txt, dtype="datetime64[D]").astype(np.int64)
    s = pd.Series(txt, dtype=object)
    fmt = "%d/%m/%Y" if "/" in txt[0] else "%d-%m-%Y"
    try:
        f = pd.to_datetime(s, format=fmt)
    except (ValueError, TypeError):
        f = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if f.isna().any():
        raise SystemExit("Fecha no reconocida: " + str(s[f.isna()].iloc[0]))
    return f.values.astype("datetime64[D]").astype(np.int64)


def a_texto(dias):
    return np.asarray(dias, dtype=np.int64).astype("datetime64[D]").astype(str)


def leer_precios(archivo):
    """Columnas por posición: fecha, ticker, cierre, volumen, version. Fecha y ticker como categorías:
    cada fecha distinta se convierte una vez, no por fila."""
    sep, dec = formato(archivo)
    cab = pd.read_csv(archivo, sep=sep, nrows=0, encoding="utf-8-sig").columns
    df = pd.read_csv(archivo, sep=sep, decimal=dec, encoding="utf-8-sig", usecols=[0, 1, 2, 4],
                     dtype={cab[0]: "category", cab[1]: "category", cab[2]: "float64", cab[4]: "float64"})
    fecha, tick, cierre, ver = (df[c] for c in (cab[0], cab[1], cab[2], cab[4]))
    d = a_dias(fecha.cat.categories)[fecha.cat.codes.values]
    tk_txt = texto(tick.cat.categories)
    return d, tk_txt, tick.cat.codes.values.astype(np.int64), cierre.values.astype(float), ver.values.astype(float)


# ----------------------------------------------------------------------------- base del mercado
def leer_mercado(carpeta):
    """Lee y limpia las 7 bases del D4. Devuelve un diccionario con las filas limpias de todo el mercado,
    el calendario del fondo, el índice de mercado y los indicadores de calidad."""
    f = lambda a: f"{carpeta}/{a}"
    maestro = leer(f("maestro_emisores.csv"), dtype=str)
    for c in maestro.columns:
        maestro[c] = maestro[c].str.strip()
    salidas = leer(f("salidas_de_bolsa.csv"), dtype={"id": str, "ultimo_dia": str})
    salidas["id"] = salidas["id"].str.strip()
    tc = leer(f("tipo_cambio.csv"), dtype=str)
    eventos = leer(f("eventos_corporativos.csv"), dtype={"ticker": str, "fecha": str, "tipo": str})
    eventos["ticker"] = eventos["ticker"].str.strip()

    d_s, tk_s, cod_s, p_s, v_s = leer_precios(f("precios_SCL.csv"))
    d_n, tk_n, cod_n, p_n, v_n = leer_precios(f("precios_NYC.csv"))
    cal = {"FILAS_SCL": len(d_s), "FILAS_NYC": len(d_n)}

    # vocabulario común de tickers -> entero
    vocab = pd.Index(pd.unique(np.concatenate([texto(maestro["ticker"]), tk_s, tk_n, texto(eventos["ticker"])])),
                     dtype=object)
    tk = np.concatenate([vocab.get_indexer(tk_s)[cod_s], vocab.get_indexer(tk_n)[cod_n]]).astype(np.int64)
    d = np.concatenate([d_s, d_n])
    precio = np.concatenate([p_s, p_n])
    version = np.concatenate([v_s, v_n])
    es_scl = np.concatenate([np.ones(len(d_s), bool), np.zeros(len(d_n), bool)])

    # Regla 1: días hábiles del fondo = todas las fechas de cualquiera de los dos archivos
    FECHAS = np.unique(d)
    cal["DIAS_FONDO"] = len(FECHAS)

    # Regla 2: filas corregidas -> vale la versión más alta (empate: la primera del archivo, como la pauta)
    orden = np.lexsort((-version, d, tk))                    # estable: respeta el orden del archivo en empates
    tk, d, precio, es_scl = tk[orden], d[orden], precio[orden], es_scl[orden]
    primera = np.ones(len(tk), bool)
    primera[1:] = (tk[1:] != tk[:-1]) | (d[1:] != d[:-1])
    cal["PARES_DUPLICADOS"] = int(len(tk) - primera.sum())
    tk, d, precio, es_scl = tk[primera], d[primera], precio[primera], es_scl[primera]

    # Regla 3: ticker -> id vigente en la fecha (desde <= fecha <= hasta)
    ids = pd.Index(pd.unique(np.concatenate([texto(maestro["id"]), texto(salidas["id"])])), dtype=object)
    m_tk = vocab.get_indexer(texto(maestro["ticker"])).astype(np.int64)
    m_id = ids.get_indexer(texto(maestro["id"]))
    m_desde, m_hasta = a_dias(texto(maestro["desde"])), a_dias(texto(maestro["hasta"]))
    om = np.lexsort((m_desde, m_tk))
    m_tk, m_id, m_desde, m_hasta = m_tk[om], m_id[om], m_desde[om], m_hasta[om]
    llave_m = m_tk * GRANDE + m_desde
    cal["EMISORES_CON_CAMBIO_TICKER"] = int((maestro.groupby("id")["ticker"].nunique() > 1).sum())

    def id_vigente(tick, dia):
        j = np.searchsorted(llave_m, tick.astype(np.int64) * GRANDE + dia, side="right") - 1
        jj = np.maximum(j, 0)
        ok = (j >= 0) & (m_tk[jj] == tick) & (dia <= m_hasta[jj])
        return np.where(ok, m_id[jj], -1)

    emi = id_vigente(tk, d)
    v = emi >= 0
    cal["FILAS_SIN_ID"] = int((~v).sum())
    emi, d, precio, es_scl = emi[v], d[v], precio[v], es_scl[v]

    # Regla 4: salidas de bolsa -> no cuentan las filas posteriores a ultimo_dia
    NID = len(ids)
    ult_dia = np.full(NID, np.iinfo(np.int64).max)
    ret_final = np.zeros(NID)
    s_id = ids.get_indexer(texto(salidas["id"]))
    ult_dia[s_id] = a_dias(texto(salidas["ultimo_dia"]))
    ret_final[s_id] = pd.to_numeric(salidas["retorno_final"]).to_numpy(dtype=float)
    post = d > ult_dia[emi]
    cal["FILAS_POST_SALIDA"] = int(post.sum())
    emi, d, precio, es_scl = emi[~post], d[~post], precio[~post], es_scl[~post]

    # Regla 5: tipo de cambio -> último valor disponible en o antes de la fecha
    tc_d = a_dias(texto(tc.iloc[:, 0]))
    tc_txt = pd.Series(texto(tc.iloc[:, 1]))
    if formato(f("tipo_cambio.csv"))[1] == ",":                # chileno: punto de miles, coma decimal
        tc_txt = tc_txt.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    tc_v = pd.to_numeric(tc_txt, errors="coerce").to_numpy(dtype=float)
    ok = ~np.isnan(tc_v)
    tc_d, tc_v = tc_d[ok], tc_v[ok]
    o = np.argsort(tc_d, kind="stable")
    tc_d, tc_v = tc_d[o], tc_v[o]
    cal["DIAS_FONDO_SIN_TC"] = int((~np.isin(FECHAS, tc_d)).sum())
    X = np.ones(len(d))
    j = np.searchsorted(tc_d, d[es_scl], side="right") - 1
    X[es_scl] = np.where(j >= 0, tc_v[np.maximum(j, 0)], np.nan)

    # Eventos: al id vigente en su fecha; k = producto de splits del día, D = suma de dividendos del día
    ev_d = a_dias(texto(eventos["fecha"]))
    ev_id = id_vigente(vocab.get_indexer(texto(eventos["ticker"])).astype(np.int64), ev_d)
    tipo = np.array([str(t).strip().upper() for t in eventos["tipo"]], dtype=object)
    valor = pd.to_numeric(eventos["valor"]).to_numpy(dtype=float)

    o = np.lexsort((d, emi))                                  # filas por emisor y fecha
    emi, d, precio, X = emi[o], d[o], precio[o], X[o]
    llave_p = emi.astype(np.int64) * GRANDE + d
    k = np.ones(len(d))
    D = np.zeros(len(d))
    ve = ev_id >= 0
    llave_e = ev_id[ve].astype(np.int64) * GRANDE + ev_d[ve]
    pos = np.searchsorted(llave_p, llave_e)
    pos_c = np.minimum(pos, len(llave_p) - 1)
    calza = (pos < len(llave_p)) & (llave_p[pos_c] == llave_e)
    pc, va, tp = pos_c[calza], valor[ve][calza], tipo[ve][calza]
    np.multiply.at(k, pc[tp == "SPLIT"], va[tp == "SPLIT"])
    np.add.at(D, pc[tp == "DIVIDENDO"], va[tp == "DIVIDENDO"])

    # Regla 6: retorno total en USD entre filas consecutivas del mismo emisor, asignado al día t;
    # también el retorno de precio (sin el dividendo), que es el de la cuota del D5
    mismo = np.zeros(len(d), bool)
    mismo[1:] = emi[1:] == emi[:-1]
    ant = np.full(len(d), np.nan)
    ant[1:] = precio[:-1] / X[:-1]
    r_tot = ((precio * k + D) / X) / ant - 1
    r_pre = (precio * k / X) / ant - 1
    con_r = mismo & ~np.isnan(r_tot)
    dia = np.searchsorted(FECHAS, d)

    # día del retorno_final de cada salida: primer día hábil del fondo después de ultimo_dia
    s_pos = np.searchsorted(FECHAS, ult_dia[s_id], side="right")
    s_ok = s_pos < len(FECHAS)

    # Regla 8: índice de mercado equiponderado (todos los emisores con retorno ese día + salidas del día)
    nF = len(FECHAS)
    suma = np.bincount(dia[con_r], weights=r_tot[con_r], minlength=nF)
    cuenta = np.bincount(dia[con_r], minlength=nF).astype(float)
    suma += np.bincount(s_pos[s_ok], weights=ret_final[s_id][s_ok], minlength=nF)
    cuenta += np.bincount(s_pos[s_ok], minlength=nF)
    rm = np.divide(suma, cuenta, out=np.zeros(nF), where=cuenta > 0)

    return {"FECHAS": FECHAS, "ids": ids, "emi": emi[con_r], "dia": dia[con_r], "r_tot": r_tot[con_r],
            "r_pre": r_pre[con_r], "s_id": s_id[s_ok], "s_pos": s_pos[s_ok], "ret_final": ret_final,
            "rm": rm, "calidad": cal, "ev_id": ev_id, "ev_tipo": tipo}


def series_cartera(base, cart):
    """Regla 7: pesos fijos (rebalanceo diario). Devuelve (retorno total, retorno de precio) de la cartera
    en todos los días del fondo; 0 los días sin fila del emisor y retorno_final el día de su salida."""
    ids, nF = base["ids"], len(base["FECHAS"])
    pos = ids.get_indexer(texto(cart["id"]))
    if (pos < 0).any():
        faltan = list(np.asarray(cart["id"])[pos < 0])
        raise SystemExit(f"Emisores de la cartera que no están en el maestro: {faltan}")
    w = np.zeros(len(ids))
    np.add.at(w, pos, cart["peso"].astype(float).to_numpy())
    emi, dia = base["emi"], base["dia"]
    salida = np.bincount(base["s_pos"], weights=(base["ret_final"] * w)[base["s_id"]], minlength=nF)
    tot = np.bincount(dia, weights=base["r_tot"] * w[emi], minlength=nF) + salida
    pre = np.bincount(dia, weights=base["r_pre"] * w[emi], minlength=nF) + salida
    en_cart = np.isin(base["ev_id"], pos)
    cal = {"SPLITS_CARTERA": int((en_cart & (base["ev_tipo"] == "SPLIT")).sum()),
           "DIVIDENDOS_CARTERA": int((en_cart & (base["ev_tipo"] == "DIVIDENDO")).sum())}
    return tot, pre, cal
