# Herramienta de riesgo de una cartera regional (FIN443, examen E3, Parte B)

Tomás Chuquimia · RUT 21749187-8 · Programación en Finanzas (FIN443), UAI Magíster en Finanzas 2026

Con un solo comando, la herramienta toma los archivos crudos de un mercado (dos bolsas, tipo de cambio, eventos corporativos, salidas de bolsa, tasas y bonos) y la cartera de cualquier RUT. Entrega la evidencia para las preguntas del comité de inversiones. Une en un programa las piezas de los desafíos 4, 5 y 6.

## Qué preguntas responde

| Pieza | Pregunta del comité | Qué calcula |
|---|---|---|
| D4 | ¿Cuánto puede perder la cartera en un día y qué modelo de VaR es confiable? | Retornos diarios en USD desde datos crudos; VaR y ES histórico y normal; *backtest* (histórico, normal, RiskMetrics, GARCH y FHS) con Kupiec, Christoffersen y Z2; retorno acumulado y beta contra el índice de mercado equiponderado |
| D5 | ¿Conviene proteger la cartera con una *put* o un *collar*? ¿Cuánto riesgo de tasas tienen los bonos? | Curva Nelson–Siegel–Svensson; q, σ histórica, EWMA y GARCH del horizonte; *put* y *call* (Black–Scholes–Merton, binomial y Monte Carlo); griegas; *collar* de costo cero; valor, duración, convexidad y DV01 de los bonos; shock de tasas |
| D6 | ¿El retorno es habilidad o suerte? ¿Qué modelo de volatilidad pronostica mejor? | Exceso sobre la letra del Tesoro con t clásico y Newey–West; alfa y beta (MCO, errores estándar clásicos y Newey–West); GARCH(1,1) estimado por grilla; QLIKE fuera de muestra (histórica, RiskMetrics y GARCH) |

## Instalación

Basta con Python 3.9 o más nuevo, con `numpy` y `pandas`. No usa scipy ni R.

```
git clone https://github.com/tchuquimiac/tchuquimiac-fin443-E3-herramienta.git
cd tchuquimiac-fin443-E3-herramienta
pip install -r requirements.txt
```

## Comando exacto

Desde la carpeta del repositorio:

```
python herramienta_E3.py <carpeta_datos> <RUT> <carpeta_salida>
```

Por ejemplo, con la base del examen descomprimida en `base_E3`, al lado de esta carpeta:

```
python herramienta_E3.py ../base_E3 21749187-8 salida_E3
```

(En Mac o Linux puede ser `python3` en vez de `python`.) Sirve para cualquier RUT de `carteras_E3.csv`; acepta el RUT con o sin puntos y con o sin guion. Las rutas pueden ser relativas o absolutas: el programa no usa rutas fijas, no cambia de directorio y no modifica la carpeta de datos. Crea la carpeta de salida si no existe. Con la base del examen tarda unos 2 segundos.

## Dónde poner los datos

`<carpeta_datos>` es cualquier carpeta con estos 13 archivos, con los mismos nombres y formatos de los desafíos:

- Del D4: `maestro_emisores.csv`, `precios_SCL.csv`, `precios_NYC.csv`, `tipo_cambio.csv`, `eventos_corporativos.csv`, `salidas_de_bolsa.csv`, `parametros_riesgo.csv`.
- Del D5: `tasas_mercado.csv`, `bonos_fondo.csv`, `parametros_D5.csv`.
- Del D6: `tbill_3m.csv`, `parametros_D6.csv`.
- La cartera: `carteras_E3.csv` (rut, id, peso).

Los datos del curso **no** están en este repositorio: `.gitignore` excluye `base_E3/`, `datos/` y `salida*/`.

## Qué produce

En `<carpeta_salida>`:

| Archivo | Contenido |
|---|---|
| `resultados_E3.csv` | **Las 30 métricas del examen** (`metrica,valor`), en el orden de `metricas_E3.csv`, en fracciones y con punto decimal |
| `riesgo.csv`, `calidad_datos.csv`, `backtest.csv` | Salidas completas del D4 (31 métricas, 9 indicadores de calidad y el *backtest* día a día) |
| `resultados_D5.csv`, `calidad_tasas.csv`, `curva_D5.csv` | Salidas completas del D5 (35 métricas, 11 indicadores y la curva: tasa observada y ajustada por plazo) |
| `resultados_D6.csv`, `calidad_D6.csv`, `series_D6.csv` | Salidas completas del D6 (25 métricas, 4 indicadores y las series diarias de retornos, tasa libre de riesgo y varianzas pronosticadas) |
| `cartera.csv`, `resumen.txt` | La cartera usada y un resumen de una página con las cifras clave |

## El recorrido: datos crudos → retornos → riesgo → cobertura y tasas → habilidad

```
herramienta_E3.py      punto de entrada: argumentos, cartera del RUT, llama a las piezas y escribe las salidas
e3/lector.py           datos crudos -> retornos (reglas 1 a 8 del D4)
e3/riesgo.py           VaR, ES, backtest, Kupiec, Christoffersen, Z2, beta (D4)
e3/cobertura.py        curva NSS, put/call/collar, bonos y shock de tasas (D5)
e3/habilidad.py        T-bill, t clásico y Newey-West, alfa/beta, GARCH por grilla, QLIKE (D6)
verificacion/          segunda implementación y revisor del contrato (ver abajo)
```

1. **Datos crudos → retornos** (`lector.py`). Los días del fondo son todas las fechas de las dos bolsas. Si un par fecha–ticker está corregido, vale la versión más alta. Cada fila y cada evento van al `id` cuyo ticker estaba vigente ese día, porque hay cambios de ticker. Las filas posteriores a una salida de bolsa no cuentan: el emisor entrega su `retorno_final` el primer día hábil siguiente. Para el tipo de cambio se usa el último valor disponible. El retorno es r = ((P·k + D)/X) / (P′/X′) − 1, con split k, dividendo D y tipo de cambio X. La cartera tiene pesos fijos. El índice de mercado es el promedio simple de todos los emisores. Se arman dos series de la cartera: el **retorno total**, para el D4 y el D6, y el **retorno de precio** (la cuota sin dividendos), para las σ del D5.
2. **Riesgo** (`riesgo.py`). Calcula el VaR y el ES en toda la muestra desde `inicio`. El *backtest* usa ventanas móviles de `ventana` días, con incumplimiento cuando L_t > VaR_t, y sigue con los tests de Kupiec y Christoffersen, el Z2 de Acerbi–Székely y la beta contra el índice.
3. **Cobertura y tasas** (`cobertura.py`). La curva toma la versión más alta de cada instrumento, descarta las cotizaciones *stale*, lleva las tasas de % a fracción, los plazos a años y cada convención a tasa continua. Después ajusta Nelson–Siegel–Svensson por grilla de τ con MCO, y la tasa r de la opción es z(T). Con los retornos hasta la fecha de valoración salen q, las σ y las opciones. Para los bonos vigentes, la curva valoriza cada flujo y la duración y la convexidad son efectivas (±1 pb).
4. **Habilidad y volatilidad** (`habilidad.py`). La tasa libre de riesgo es DTB3/100/252, con la última cotización válida. El exceso se prueba con t clásico y Newey–West (Bartlett, L = ⌊4(n/100)^(2/9)⌋), y alfa y beta con errores estándar clásicos y Newey–West. El GARCH(1,1) se estima por grilla con varianza objetivo. Fuera de muestra, los pronósticos usan solo información hasta t−1 y se comparan con QLIKE.

**Trampas que trae la base del examen, y cómo las trata la herramienta.**

- 20.298 filas de precios corregidas.
- 24 emisores con cambio de ticker.
- 1.799 filas posteriores a una salida de bolsa.
- 162 días del fondo sin tipo de cambio.
- En `tasas_mercado.csv` hay 9 tasas en porcentaje, 3 versiones antiguas y 3 cotizaciones *stale*, plazos en días, meses y años, y tres convenciones. La nota del proveedor dice que todas son continuas, pero no es cierto: manda la columna `convencion`.
- Un bono ya vencido.
- En `tbill_3m.csv`, fechas mm/dd/aaaa desordenadas y 148 filas sin dato (`.`).

## Cómo la verifiqué

1. **Segunda implementación independiente** (`verificacion/verificar_E3.py`). Es otro programa, que no importa `e3/`:
   - el lector está hecho con `merge`/`groupby` de pandas, como el lector de la pauta publicada del D5;
   - el D4 se calcula con bucles día a día y cuantiles escritos a mano;
   - el D5 es una traducción línea a línea de la pauta del D5 (R), y la σ GARCH del horizonte se obtiene sumando los pronósticos día a día, no con la fórmula cerrada;
   - en el D6, Newey–West está escrito con bucles y el GARCH se evalúa par por par.

   Con mi RUT y con otro (21527326-1), las 30 métricas coinciden con una diferencia relativa máxima de 2·10⁻¹³ (el examen tolera 10⁻⁴).
   ```
   python verificacion/verificar_E3.py ../base_E3 21749187-8 salida_E3/resultados_E3.csv
   ```
2. **Revisor del contrato** (`verificacion/probar_mi_E3.py`, traducción a Python de `probar_mi_E3.R`). Ejecuta el comando en una carpeta nueva y revisa el formato y las propiedades. Pasa las 15 pruebas con **los 60 RUT** del archivo.
3. **Propiedades financieras**:
   - la paridad *put–call* da 10⁻¹⁴;
   - la binomial (500 pasos) difiere de Black–Scholes en 8·10⁻⁵;
   - Monte Carlo queda a 0,1 errores estándar;
   - en el *collar*, la call al K encontrado vale lo mismo que la *put*;
   - la duración y la convexidad son positivas y +100 pb hace perder;
   - el GARCH estimado tiene una log-verosimilitud mayor que la de RiskMetrics y la de los parámetros del D4;
   - MEJOR_MODELO corresponde al menor QLIKE.
4. **Orden de los archivos**: con todas las filas de precios, eventos, tipo de cambio, maestro y carteras barajadas al azar, las 30 métricas son idénticas (diferencia relativa de 4·10⁻¹⁵).
5. **Contra mis entregas**: el lector es el de mi D4 y mi D6 (las mismas reglas y la misma estructura) y el D6 reproduce mi `desafio6.py`. La pieza del D5, que no hice en su momento, parte de la **pauta comentada publicada del D5**, traducida a Python, como permite el enunciado.

## Limitaciones

- Las reglas son las del curso. Los pesos son fijos con rebalanceo diario, sin costos. El VaR es a un día y el histórico depende de una ventana de `ventana` días: la muestra (2015–2025) no tiene una crisis como la de 2008.
- La opción se valoriza con Black–Scholes, con σ constante e igual a la σ GARCH del horizonte, pero el D6 muestra que en estas carteras la volatilidad casi no se agrupa. Con la σ histórica la *put* sale más barata (`BS_PUT_SIGMA_HIST` en `resultados_D5.csv`).
- q usa los dividendos de los últimos 252 días, como si se repitieran. La curva se ajusta con unos 15 puntos. Los bonos no tienen riesgo de crédito.
- El GARCH se estima por grilla (paso 0,01), no por optimización continua. Cuando el óptimo cae en el borde (α = 0,01, β = 0,50), significa que los datos no muestran agrupamiento de volatilidad.
- Monte Carlo usa el generador de numpy: con la misma semilla da números distintos que R (el enunciado lo acepta si cae a menos de 4 errores estándar de Black–Scholes).
- No hay pauta publicada del D4 ni del D6. Donde el enunciado deja espacio, seguí la lectura de mis entregas: ES histórico = promedio de las pérdidas ≥ VaR, varianzas muestrales con n − 1 y la "ventana" histórica fuera de muestra con los `ventana` retornos anteriores a t.

## Qué partes hice con IA

Usé Claude (Anthropic) como asistente de programación; el detalle de los prompts y de lo que verifiqué de cada respuesta está en `prompts_E3.md`.

- **Con IA**: ordenar mi código del D4 y del D6 en módulos con funciones (antes eran scripts que leían de la carpeta actual), traducir la pauta del D5 de R a Python, escribir la segunda implementación de verificación y el revisor del contrato en Python, y redactar este LEEME y el memo.
- **Lo que revisé yo**:
  - cada regla contra los enunciados del D4, D5 y D6 y contra la pauta del D5;
  - las trampas de la base (las conté mirando los archivos);
  - que las cifras coincidan con la verificación independiente y que el comando funcione tal como está escrito, desde una carpeta limpia;
  - errores que encontré en lo que propuso la IA: (1) leía los parámetros pasando los nombres a minúsculas y se caía con `S0` y `T`; (2) para restar meses en las fechas de cupón usó `DateOffset` de pandas (en la verificación), que en días 29–31 da otra fecha que la pauta (R: 31-ago − 6 meses = 3-mar; pandas: 28-feb). La herramienta replica la regla de R. En la base del examen ningún bono vence después del día 28, así que con estos datos no cambia ninguna cifra.
