# Prompts principales y qué verifiqué de cada respuesta

Herramienta E3, Tomás Chuquimia (RUT 21749187-8). Asistente: Claude (Anthropic), en una conversación con acceso a la carpeta del curso en mi computador: enunciados, pauta publicada del D5, mis entregas del D4 y el D6, y la base del examen.

## Prompt 1: planificar y construir la herramienta

> "Genial, finalmente tengo mi E3. Hagámosla juntos, de la misma manera que lo hicimos con el D6 y D7, continuemos con esto. El D5 no lo habíamos hecho, solo el D4 y D6, así que te dejé instrucciones, pautas, etc., porque lo necesitaremos ahora. Así que lee la carpeta E3, sus instrucciones, y está el resto de carpetas, que deberían estar todos los demás desafíos, del 1 al 7. Eso. Analiza todo, y comencemos."

Con este prompt, la IA trabajó por etapas. Para cada una anoto qué hizo y qué se verificó.

### Etapa 1: leer el contrato y las reglas

**Qué hizo la IA**:
- leyó el enunciado de la Parte B, `metricas_E3.csv` y `probar_mi_E3.R`;
- leyó los enunciados del D4, D5 y D6, la pauta del D5 (R) y mis programas `desafio4.py` y `desafio6.py`;
- propuso reutilizar mi lector del D4 y mi D6, traducir la pauta del D5 y ordenar todo en módulos (`e3/lector.py`, `riesgo.py`, `cobertura.py`, `habilidad.py`).

**Verificación**: cada una de las 30 métricas sale del enunciado de su desafío, con los parámetros de su archivo: `parametros_riesgo.csv` (α 0,975, ventana 300), `parametros_D5.csv` y `parametros_D6.csv` (α 0,95, ventana 300, λ 0,90). El enunciado permite partir de la pauta comentada del D5 si se declara, y lo declaro en el LEEME.

### Etapa 2: revisar la base del examen antes de programar

**Qué hizo la IA**: contó las trampas de la base.
- 20.298 filas de precios corregidas, 24 cambios de ticker y 39 salidas de bolsa.
- 162 días del fondo sin tipo de cambio.
- En `tasas_mercado.csv`: tasas en % y en fracción, versiones antiguas, cotizaciones *stale*, plazos en días, meses y años, tres convenciones y una nota falsa del proveedor.
- Un bono vencido.
- `tbill_3m.csv` desordenado, en mm/dd/aaaa y con `.` como dato faltante.

**Verificación**: los conteos coinciden con los indicadores de calidad que escribe la herramienta (`calidad_datos.csv`, `calidad_tasas.csv`, `calidad_D6.csv`).

### Etapa 3: la herramienta (un comando, cualquier RUT)

**Qué hizo la IA**:
- `herramienta_E3.py` toma la cartera del RUT, llama a las tres piezas y escribe `resultados_E3.csv` y las salidas completas;
- el lector arma dos series de la cartera: retorno total para el D4 y el D6, y retorno de precio (la cuota sin dividendos) para las σ del D5.

**Verificación y error encontrado**:
- **Error de la IA n.º 1**: la primera versión leía los parámetros pasando los nombres de columna a minúsculas, como mi D4, y se cayó con `KeyError: 'T'`, porque el D5 usa `S0` y `T`. Se corrigió con un lector de parámetros que respeta los nombres.
- Con los 60 RUT del archivo, termina sin error en unos 2 segundos.
- Con un RUT que no existe, se detiene con un mensaje y código de salida 1.

### Etapa 4: la pieza del D5 (la que no había hecho)

**Qué hizo la IA**: tradujo la pauta del D5 a Python, regla por regla:
- curva NSS por grilla con MCO y el mismo desempate;
- σ histórica, EWMA y GARCH del horizonte;
- Black–Scholes–Merton, binomial y Monte Carlo antitético;
- *collar* por bisección;
- duración y convexidad efectivas.

Advirtió que Monte Carlo da números distintos en R y en Python con la misma semilla, y que `MC_PUT` no está entre las 30 métricas.

**Verificación y error encontrado**:
- **Error de la IA n.º 2**: en la segunda implementación, para las fechas de cupón, restó meses con `DateOffset` de pandas. En días 29 a 31 eso no coincide con `seq.Date` de R, que usa la pauta: 31-08-2023 menos 6 meses da 28-02 en pandas y 03-03 en R. La herramienta replica la regla de R (`mover_meses`, probado con esas fechas). En la base del examen ningún bono vence después del día 28, así que con estos datos no cambia ninguna cifra.
- La paridad put–call da ~10⁻¹⁴, la binomial queda a 8·10⁻⁵ de Black–Scholes y Monte Carlo a 0,1 errores estándar.
- La *call* al K del *collar* vale lo mismo que la *put*.
- La σ GARCH del horizonte con fórmula cerrada es igual a sumar los pronósticos día a día.

### Etapa 5: verificación independiente

**Qué hizo la IA**:
- `verificacion/verificar_E3.py`: otro programa, que no importa `e3/`, con lector de `merge`/`groupby`, D4 con bucles y cuantiles a mano, D5 traducido de la pauta y D6 con bucles;
- `verificacion/probar_mi_E3.py`: traducción de `probar_mi_E3.R`, porque no tengo R en este computador.

**Verificación**:
- Las 30 métricas coinciden con mi RUT y con 21527326-1 (diferencia relativa máxima de 2·10⁻¹³).
- El revisor pasa las 15 pruebas con los 60 RUT.
- Mis entregas originales `desafio4.py` y `desafio6.py`, corridas sobre la base del examen con mi cartera, dan `riesgo.csv`, `calidad_datos.csv`, `resultados_D6.csv` y `calidad_D6.csv` idénticos a los de la herramienta (diferencia de 10⁻¹⁵).
- Con los archivos de precios, eventos, tipo de cambio, maestro y carteras barajados al azar, las cifras no cambian.

### Etapa 6: memo, LEEME y guion del video

**Qué hizo la IA**: el memo de una página se genera desde los archivos de salida, así que cada cifra sale de ellos; además escribió el LEEME y el guion.

**Verificación**: revisé que las decisiones del memo fueran las que defiendo:
- VaR histórico;
- no cubrir y, si hace falta un piso, el *collar*;
- el retorno no es habilidad;
- la volatilidad histórica es la que mejor pronostica.

Corrí el comando del LEEME tal como está escrito, desde una carpeta limpia.

## Prompts siguientes

<!-- Agregar aquí, textuales, los prompts que vengan después (ajustes al memo, al video o al repositorio) y qué se revisó de cada respuesta. -->
