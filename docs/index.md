---
layout: default
title: Reporte técnico
---

# Sistema inteligente de transporte intermunicipal

<p class="sub">Trabajo 3 · Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, sede Medellín · 2026-02<br>
Juan Pablo Pérez · Sebastián Rodríguez · Santiago Vanegas</p>

**Enlaces:** [repositorio](https://github.com/srodriguezsu/trabajo3-redes-neuronales) · [aplicación web](https://trabajo3-redes-neuronales-3qehatvmbcca7ztcd63fg7.streamlit.app/) · video promocional <span class="pendiente">pendiente</span>

<div class="pendiente">Borrador en construcción. Por ahora contiene el <strong>módulo 1</strong> y su parte de la cacería de la alucinación. Las secciones marcadas como pendientes se completan con el resto del equipo.</div>

## Contenido
{:.no_toc}

* índice
{:toc}

## 1. Introducción

Una empresa de transporte intermunicipal de pasajeros enfrenta tres decisiones: cuántos vehículos y conductores poner en cada ruta, cómo detectar a tiempo a un conductor distraído y qué destinos ofrecer a sus clientes en una nueva línea de turismo. Este trabajo resuelve cada una con redes neuronales y las compara, en condiciones equivalentes, con modelos de referencia más simples. Los tres módulos se integran en una aplicación web.

<div class="pendiente">Pendiente: resumen de los resultados de los tres módulos.</div>

## 2. Fundamentación matemática común

<div class="pendiente">Pendiente (sección grupal): neurona artificial, funciones de activación usadas, backpropagation, ecuaciones de actualización de Adam/AdamW y formulación de cada técnica de regularización (dropout, decaimiento de pesos, parada temprana).</div>

## 3. Módulo 1: pronóstico de demanda y planeación de la operación

### 3.1 Caso de uso

El pronóstico lo usa el **jefe de programación de la operación** de la empresa. Una vez al mes arma el plan de los 30 días siguientes: cuántos despachos programar en cada ruta y día, cuántos vehículos asignar (propios, arrendados o por convenio) y cuántos conductores turnar. Hay que decidirlo con un mes de anticipación porque los arriendos, los convenios con otras empresas y los turnos de los conductores se pactan con ese plazo.

En el momento de decidir (día $$t$$) se conoce la demanda observada **hasta $$t$$** y el **calendario** de los 30 días siguientes (festivos, puentes, Semana Santa, temporadas escolares), que es público con años de antelación. Ninguna variable del modelo usa información posterior a $$t$$: no hay clima, ni eventos no programados, ni la demanda de días futuros de otras rutas.

Un pronóstico corto deja pasajeros en la terminal y un pronóstico largo deja vehículos y conductores ociosos. Por eso, además del pronóstico puntual, se estima un cuantil alto (P90) para dimensionar con margen (sección 3.9).

### 3.2 Datos

Se usa el conjunto *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*, publicado por la Superintendencia de Transporte (2021) en datos.gov.co. Cada registro es un grupo de despachos reportado por una terminal de transporte: terminal, municipio de origen y de destino (códigos DIVIPOLA), fecha y hora, clase de vehículo, nivel de servicio, tipo de despacho, número de despachos y número de pasajeros. En total son **10 variables**.

<p class="tabla-titulo">Tabla 1. Tamaño del conjunto (consulta del 30-11-2026).</p>

| | Registros | Desde | Hasta |
|---|---|---|---|
| Todo el conjunto | 49 202 812 | 2019-08-04 | 6202-04-13 (fecha imposible) |
| Rango válido usado | 49 202 809 | 2019-08-04 | 2026-04-07 |

*Fuente: elaboración propia con la API Socrata del conjunto `eh75-8ah6`.*

El crudo tiene 49 millones de filas, así que no se descarga: la agregación por ruta, día y clase de vehículo se hace en el servidor con consultas SoQL (`m1lib.soql`, `m1lib.diario_por_ruta`). Solo se usan despachos de tipo `ORIGEN`. La descripción del conjunto aclara que la fuente son los datos **que reportan las terminales** al tablero de control del Ministerio de Transporte, disponibles desde el 1 de enero de 2021. Esto resulta decisivo para la calidad de las series (sección 3.3).

**Rutas analizadas.** Son las cinco rutas con más pasajeros despachados en origen y, cuando existe, su sentido de regreso como serie aparte.

<p class="tabla-titulo">Tabla 2. Rutas analizadas.</p>

| Ruta (código DIVIPOLA) | Origen → destino | Regreso en la fuente |
|---|---|---|
| 05001 → 05615 | Medellín → Rionegro | no (0 registros) |
| 76001 → 47570 | Cali → Puebloviejo (Magdalena) | no (0 registros) |
| 50001 → 11001 | Villavicencio → Bogotá | sí |
| 66001 → 63001 | Pereira → Armenia | sí |
| 11001 → 25740 | Bogotá → Sibaté (Cundinamarca) | no (0 registros) |

*Fuente: elaboración propia con los nombres oficiales de la Codificación de la División Político-Administrativa (DIVIPOLA) del DANE (2025), guardada en `data/external/divipola_municipios.csv`.*

La ruta 76001 → 47570 llama la atención: Puebloviejo está en la costa Caribe, a más de 1 000 km de Cali, pero su perfil semanal se parece al de una ruta de desplazamiento diario (sección 3.4). El código de destino es el que reporta la fuente, y no hay forma de verificar con los datos si es un destino real o un error de digitación de la terminal. Se conserva tal como viene y se señala como posible inconsistencia.

**Inconsistencias entre el diccionario y los datos.**

1. `fecha_despacho` contiene fechas imposibles (máximo: año 6202). Se acota al rango de `config/modulo1.yaml`.
2. `tipo_despacho`: el diccionario dice códigos `1`/`2`, pero los datos traen `ORIGEN`/`TRANSITO`.
3. `clase_vehiculo`: el diccionario dice "identificador numérico dado por el RUNT", pero los datos traen texto (`BUS`, `MICROBUS`, …).
4. `nivel_servicio`: el diccionario lista códigos 1–3, pero los datos traen texto (`LUJO`, `BASICO`, `PREFERENCIAL DE LUJO`).
5. `municipio_destino_ruta`: el diccionario habla de código DIVIPOLA del departamento, pero los valores tienen 5 dígitos (código de municipio).
6. La descripción dice que hay datos desde 2021, pero hay registros desde agosto de 2019. Nuestras series empiezan el 30-12-2020.
7. **Cobertura del reporte**: hay periodos en que casi ninguna terminal reportó (siguiente sección).
8. **Sentidos de regreso ausentes**: tres de los cinco regresos no tienen ningún registro (Tabla 2).
9. En la ruta 11001 → 25740, 1 446 de 4 575 registros tienen despachos con cero pasajeros, y la mediana es de 0,1 pasajeros por despacho. Es un patrón de reporte distinto al de las demás rutas (entre 7 y 11 pasajeros por despacho).

### 3.3 Construcción de las series

**Variable objetivo.** $$y_{r,t}$$ es el número de pasajeros despachados en origen en la ruta $$r$$ el día $$t$$: la suma de `pasajeros` sobre clases de vehículo y horas.

**Días sin reporte: falta de datos, no demanda cero.** Si una ruta no aparece un día, puede ser que nadie viajó o que la terminal no reportó. La primera versión de la tubería lo decidía así: si el sistema recibió *algún* registro ese día, la ausencia de la ruta significa demanda 0. Esa regla resultó equivocada. Al contar los registros por día y por terminal se ve que:

- en **enero de 2024** no hay registros;
- de **febrero a octubre de 2024** llegan unos 3 000 registros al mes, frente a ~1 millón en un mes normal, y vienen de apenas cinco terminales (Pamplona 28 614, Ipiales 772, Melgar 516, Armenia 13, Valledupar 1);
- del **1 al 18 de diciembre de 2025** reportan solo cuatro terminales, casi todo Pamplona (2 249 registros; Bogotá Salitre, 1).

Con la regla original, como Pamplona siguió reportando, cada día de 2024 contaba como "día con reporte" y las cinco rutas quedaron con **cero pasajeros durante casi un año**. Lo mismo pasaba con la temporada de fin de año de 2025, que cae dentro del periodo de prueba. La detección de atípicos tampoco lo atrapaba, porque compara contra la mediana de las semanas vecinas, y cuando hay meses enteros en cero, la mediana también es cero. La fuente no explica por qué faltan esos reportes, así que no especulamos sobre la causa: lo demostrable es que son fallas de reporte y no ausencia de viajeros.

**Regla corregida.** Un día cuenta como *con reporte* si el sistema recibió al menos el 30 % de la mediana diaria de registros (`min_fraccion_reporte`, Figura 1). En esos días, una ruta ausente vale 0. En los demás, el valor es **faltante (NaN)**.

<figure>
<img src="{{ '/assets/figuras/m1/fig00_cobertura_reporte.png' | relative_url }}" alt="Registros diarios recibidos por el sistema, en escala logarítmica, con el umbral de reporte completo">
<figcaption>Figura 1. Registros diarios recibidos por el sistema (todas las terminales), escala logarítmica, con el umbral del 30 % de la mediana. Se ven los huecos de 2024 y de diciembre de 2025. Fuente: elaboración propia con datos de la Superintendencia de Transporte (2021).</figcaption>
</figure>

**Atípicos.** Un día es atípico si su residuo respecto a la mediana móvil del mismo día de la semana supera cinco veces la desviación absoluta mediana (MAD, escalada por 1,4826 para equivaler a una desviación estándar bajo normalidad) (`m1lib.marcar_atipicos`). Los atípicos en festivos y en sus días adyacentes **no** se tocan, porque son demanda real. También se revisó la ocupación imposible: más de 1,5 veces la capacidad del vehículo por despacho. No apareció ningún registro así.

**Imputación.** Los huecos cortos, de hasta 14 días seguidos (`max_hueco_imputable`), y los atípicos se imputan con el valor del mismo día de la semana anterior, o de la siguiente si falta. Los huecos largos (2024 y diciembre de 2025) **no se imputan**: inventar meses de demanda sería peor que no usarlos. Esos días quedan en NaN, y cualquier ventana de entrenamiento o evaluación cuya historia los toque se descarta. Si el hueco cae en los días a pronosticar, esos días no aportan a la pérdida ni a las métricas.

<figure>
<img src="{{ '/assets/figuras/m1/fig01_series_rutas.png' | relative_url }}" alt="Series de pasajeros diarios por ruta">
<figcaption>Figura 2. Pasajeros diarios por ruta, después de la limpieza. En rojo, los días imputados; los huecos largos quedan en blanco. Fuente: elaboración propia.</figcaption>
</figure>

### 3.4 Análisis descriptivo e hipótesis

Antes de mirar los resultados formulamos seis hipótesis:

| | Hipótesis |
|---|---|
| H1 | Los viernes y domingos tienen más demanda que los martes y miércoles. |
| H2 | Los festivos y puentes elevan la demanda el día previo y el último día del puente. |
| H3 | Las vacaciones escolares (junio–julio y diciembre–enero) elevan la demanda. |
| H4 | Semana Santa genera un pico. |
| H5 | Fin de año es el pico anual. |
| H6 | 2020–2021 muestra la caída por la pandemia y luego una recuperación. |

**Tendencia y estacionalidad.** La descomposición en tendencia y estacionalidad semanal y anual se hace con MSTL (Bandara et al., 2021) sobre $$\log(1+y)$$. MSTL no admite huecos, así que se aplica al tramo continuo 2021–2023 (Figuras 3 y 4).

<figure>
<img src="{{ '/assets/figuras/m1/fig03_tendencias.png' | relative_url }}" alt="Tendencia por ruta entre 2021 y 2023">
<figcaption>Figura 3. Componente de tendencia (MSTL, escala log1p) por ruta, 2021–2023. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/figuras/m1/fig02_descomposicion.png' | relative_url }}" alt="Descomposición MSTL de la ruta Medellín–Rionegro">
<figcaption>Figura 4. Descomposición MSTL (log1p) de la ruta 05001 → 05615: serie, tendencia, estacionalidad semanal y anual, y residuo. Fuente: elaboración propia.</figcaption>
</figure>

**Cómo se miden los efectos.** El efecto del día de la semana es la demanda dividida por su media móvil centrada de 7 días; un valor mayor que 1 indica un día por encima del promedio de su semana (Figura 5, Tabla 3). El efecto de un evento del calendario es la demanda del día dividida por la mediana del mismo día de la semana una y dos semanas antes y después, cuando no hay evento (Tabla 4). Todo se calcula desde 2022, cuando la demanda ya se había recuperado. La ruta 11001 → 25740 queda fuera de la Tabla 4: con tantos días en cero, la referencia vale 0 y el cociente se indefine.

<figure>
<img src="{{ '/assets/figuras/m1/fig04_dow.png' | relative_url }}" alt="Demanda relativa por día de la semana y ruta">
<figcaption>Figura 5. Demanda relativa por día de la semana (demanda / media móvil de 7 días), 2022 en adelante. Fuente: elaboración propia.</figcaption>
</figure>

<p class="tabla-titulo">Tabla 3. Demanda relativa por día de la semana (2022 en adelante).</p>

| Ruta | Lun | Mar | Mié | Jue | Vie | Sáb | Dom |
|---|---|---|---|---|---|---|---|
| 05001 → 05615 | 1,01 | 1,00 | 0,98 | 0,97 | **1,05** | 1,11 | 0,88 |
| 76001 → 47570 | 0,99 | 1,11 | 1,11 | 1,10 | **1,14** | 0,94 | 0,64 |
| 50001 → 11001 | 1,08 | 0,98 | 0,92 | 0,92 | **1,04** | 0,95 | **1,08** |
| 66001 → 63001 | 1,01 | 0,91 | 0,86 | 0,88 | **1,08** | 1,20 | **1,06** |
| 11001 → 25740 | 0,99 | 1,33 | 1,00 | 0,95 | **1,07** | 0,86 | 0,80 |
| 11001 → 50001 (regreso) | 1,02 | 0,97 | 0,92 | 0,92 | **1,15** | 1,06 | 0,95 |
| 63001 → 66001 (regreso) | 1,05 | 0,88 | 0,85 | 0,85 | **1,05** | 1,17 | **1,14** |

*Fuente: elaboración propia (notebook 02).*

<p class="tabla-titulo">Tabla 4. Demanda relativa en eventos del calendario (2022 en adelante; 1 = día comparable sin evento).</p>

| Ruta | Festivo | Pre-festivo | Post-festivo | Puente | Semana Santa | Fin de año | Vacaciones mitad de año |
|---|---|---|---|---|---|---|---|
| 05001 → 05615 | 0,73 | 1,08 | 0,98 | 0,73 | 0,87 | 0,98 | 1,02 |
| 76001 → 47570 | 0,58 | 0,99 | 0,95 | 0,57 | 0,99 | 2,77 | 1,01 |
| 50001 → 11001 | 1,29 | 0,93 | 1,25 | 1,53 | 1,10 | 1,19 | 1,15 |
| 66001 → 63001 | 1,06 | 1,08 | 1,10 | 1,11 | 1,02 | 1,07 | 1,06 |
| 11001 → 50001 (regreso) | 1,02 | 1,15 | 1,11 | 1,03 | 1,50 | 1,11 | 1,15 |
| 63001 → 66001 (regreso) | 1,17 | 1,09 | 1,16 | 1,24 | 1,17 | 1,06 | 1,07 |

*Fuente: elaboración propia (notebook 02).*

<figure>
<img src="{{ '/assets/figuras/m1/fig05_perfil_anual.png' | relative_url }}" alt="Perfil anual de demanda relativa por ruta">
<figcaption>Figura 6. Perfil anual de la demanda relativa (demanda / media móvil de 365 días), 2022 en adelante, suavizado a 7 días. Fuente: elaboración propia.</figcaption>
</figure>

**¿Qué hipótesis se confirmaron?**

- **H1 (viernes y domingos) se confirma a medias.** El viernes está por encima de su semana en las siete series (de 1,04 a 1,15). El domingo solo lo está en los sentidos que vuelven a la ciudad grande o entre ciudades vecinas (Villavicencio → Bogotá 1,08, Pereira ↔ Armenia 1,06–1,14), y cae en Medellín → Rionegro (0,88) y Cali → Puebloviejo (0,64). Martes y miércoles están por debajo de 1 en cinco de las siete series.
- **H2 (festivos y puentes) depende del tipo de ruta.** En las rutas de viaje (Villavicencio ↔ Bogotá, Pereira ↔ Armenia) los puentes suben la demanda entre 3 % y 53 %, y el día previo al festivo sube en el sentido de salida (Bogotá → Villavicencio 1,15). En las rutas con perfil de desplazamiento diario (Medellín → Rionegro, Cali → Puebloviejo) el festivo y el puente **bajan** la demanda (0,57–0,73). Se confirma para las rutas de viaje y se rechaza para las de desplazamiento diario.
- **H3 (vacaciones de mitad de año) se confirma con un efecto pequeño:** entre +1 % y +15 %, con el mayor efecto en Villavicencio ↔ Bogotá.
- **H4 (Semana Santa) se confirma solo en las rutas de viaje:** Bogotá → Villavicencio +50 %, Pereira ↔ Armenia +2 % a +17 %. En Medellín → Rionegro baja (0,87).
- **H5 (fin de año como pico anual) se confirma a medias.** Cali → Puebloviejo casi triplica su demanda (2,77) y Villavicencio → Bogotá sube 19 %, pero Medellín → Rionegro no cambia (0,98). Hay que tener en cuenta que la referencia de la Tabla 4 son las semanas vecinas, que en diciembre también son de temporada, así que el efecto está subestimado; el perfil anual (Figura 6) lo muestra mejor.
- **H6 (pandemia y recuperación) solo se puede evaluar en parte.** Los datos empiezan en diciembre de 2020, después de la caída inicial. Sí se ve la recuperación: entre enero de 2021 y mediados de 2022 la tendencia de Cali → Puebloviejo crece unas 4 veces y la de Bogotá → Villavicencio unas 3 veces, y desde mediados de 2022 las rutas se estabilizan (Figura 3). La serie de 11001 → 25740 se mueve por su patrón de reporte (despachos con cero pasajeros), no por la demanda.

**Conclusión del análisis descriptivo.** El calendario mueve la demanda, pero **en direcciones opuestas según el tipo de ruta**: los festivos vacían las rutas de desplazamiento diario y llenan las de viaje. Esto justifica entrenar un modelo global con un embedding de ruta, que deja que cada ruta tenga su propia respuesta al calendario, en lugar de imponer un efecto común.

### 3.5 Variables exógenas

Solo se usa el **calendario**, que se conoce con años de antelación: festivos de Colombia, días previos y posteriores a festivo, puentes, Semana Santa, fin de año, vacaciones escolares de mitad de año y codificación del día de la semana y del día del año. Los festivos se generan con el paquete `holidays` según la Ley 51 de 1983, que traslada festivos al lunes (Congreso de Colombia, 1983), y se guardan en `data/external/festivos_colombia.csv` para no depender de internet.

Se verificó el calendario generado contra el texto oficial. El artículo 1 de la Ley 51 de 1983 enumera 18 días de descanso: 13 de fecha fija (1 y 6 de enero, 19 de marzo, 1 de mayo, 29 de junio, 20 de julio, 7 y 15 de agosto, 12 de octubre, 1 y 11 de noviembre, 8 y 25 de diciembre) más Jueves y Viernes Santo, Ascensión, Corpus Christi y Sagrado Corazón. Los mismos artículos fijan cuáles se trasladan al lunes siguiente (Congreso de Colombia, 1983). La Ley 2578 de 2026 agregó un festivo 19, el Día de Nuestra Señora del Rosario de Chiquinquirá (9 de julio), y le aplica el mismo traslado al lunes (Congreso de Colombia, 2026, art. 6). El archivo tiene 18 festivos por año entre 2020 y 2024 y 19 desde 2026: el nuevo festivo cae el lunes 13 de julio de 2026. En 2025 hay 17 porque el Sagrado Corazón y San Pedro y San Pablo coincidieron el lunes 30 de junio. Como la Ley 2578 se sancionó el 1 de junio de 2026, después del final de los datos (marzo de 2026), el nuevo festivo no entra en el entrenamiento ni en la prueba; solo cuenta para el calendario de pronósticos futuros.

### 3.6 Modelos de referencia

- **Ingenuo estacional**: repite la última semana observada, $$\hat y_{t+h} = y_{t+h-7\lceil h/7\rceil}$$. Su P90 es el pronóstico más el cuantil 0,9 de sus errores históricos.
- **Holt-Winters con tendencia amortiguada** (Gardner y McKenzie, 1985) sobre $$\log(1+y)$$, con estacionalidad semanal aditiva. La media se recupera con la corrección log-normal $$\exp(\hat z + \hat\sigma^2/2) - 1$$, y el P90 sale de la dispersión de los residuos. Se ajusta **solo con la historia desde enero de 2025** (`holt_winters_desde`). Con toda la historia, el modelo pegaba 2023 con 2025 por encima del hueco de 2024, la tendencia amortiguada aprendía un salto que no existe y el MASE en prueba era 4,25 en vez de 1,70: una referencia mal ajustada habría hecho ver a la red mucho mejor de lo que es.

Presupuesto: una configuración por familia, sin búsqueda. Ninguno tiene parámetros entrenables por gradiente. Holt-Winters estima por ruta tres constantes de suavizamiento, el amortiguamiento y los estados iniciales.

### 3.7 Redes neuronales

Se entrena **un modelo global** para las cinco rutas, en lugar de uno por ruta. Las rutas comparten los patrones de calendario y cada serie, por sí sola, tiene pocos años útiles: con el hueco de 2024 quedan unos tres años antes de la validación. Cada ruta se identifica con un embedding y su demanda se escala por la media de entrenamiento $$s_r$$, para que las rutas grandes no dominen el gradiente.

**Entrada:** una ventana de $$w$$ días de demanda escalada y el calendario de los 30 días futuros. **Salida directa multihorizonte:** 30 log-tasas $$\eta_{t+h}$$ y 30 cuantiles $$q_{t+h}$$, con $$q = \lambda + \operatorname{softplus}(\cdot) \ge \lambda$$, para que el P90 nunca quede por debajo de la media.

Se comparan dos familias:

- **Perceptrón multicapa (MLP)**: aplana la ventana y la concatena con el calendario y el embedding.
- **Secuencial (LSTM o GRU)**: lee la ventana día a día. Para la LSTM (Hochreiter y Schmidhuber, 1997):

$$
\begin{aligned}
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i), & f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f), \\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o), & \tilde c_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c), \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde c_t, & h_t &= o_t \odot \tanh(c_t).
\end{aligned}
$$

La puerta de olvido $$f_t$$ permite conservar información de semanas atrás sin que el gradiente se desvanezca: la derivada de $$c_t$$ respecto a $$c_{t-1}$$ es $$f_t$$, no un producto de matrices. El último estado $$h_w$$ se concatena con el calendario futuro y el embedding de la ruta, y una capa lineal produce las 60 salidas.

**Búsqueda de hiperparámetros.** Se usa búsqueda aleatoria (Bergstra y Bengio, 2012) con un presupuesto explícito de **20 configuraciones** sobre el tipo de red (MLP, LSTM, GRU), la ventana (14, 28 o 56 días), las capas (1 o 2), las unidades (32, 64 o 128), el dropout (0, 0,1 o 0,3), la tasa de aprendizaje (3·10⁻⁴, 10⁻³ o 3·10⁻³) y el decaimiento de pesos (0 o 10⁻⁴). Se prefirió la búsqueda aleatoria a la rejilla porque con 7 hiperparámetros la rejilla completa tiene 1 944 combinaciones y casi todo el presupuesto se iría en hiperparámetros que importan poco. Se elige por pérdida de validación. El optimizador es Adam (Kingma y Ba, 2015), con hasta 100 épocas y parada temprana con paciencia 10.

**Particiones temporales.** Entrenamiento hasta el 31-12-2024 (en la práctica 2021–2023, por el hueco de 2024), validación del 01-01-2025 al 30-06-2025 y prueba desde el 01-07-2025. La prueba incluye las vacaciones de mitad de año, los puentes festivos del segundo semestre, el inicio de la temporada de fin de año y la Semana Santa de 2026.

**Resultados de la búsqueda.** Las 20 configuraciones tomaron **5,4 minutos** en CPU (Figura 7). La mejor de todas es una GRU, y entre las seis mejores hay cinco recurrentes. La ventana de 28 días aparece en las tres primeras. Las configuraciones con tasa de aprendizaje 3·10⁻³ y dropout 0,3 quedan entre las peores.

<figure>
<img src="{{ '/assets/figuras/m1/fig06_busqueda.png' | relative_url }}" alt="Pérdida de validación de las 20 configuraciones según tipo, ventana, unidades y tasa de aprendizaje">
<figcaption>Figura 7. Búsqueda aleatoria: pérdida de validación de las 20 configuraciones agrupadas por tipo de red, ventana, unidades y tasa de aprendizaje. Fuente: elaboración propia.</figcaption>
</figure>

<p class="tabla-titulo">Tabla 5. Configuración final de cada familia.</p>

| | MLP | Secuencial |
|---|---|---|
| Tipo | perceptrón multicapa | GRU |
| Ventana | 28 días | 28 días |
| Codificador de la ventana | 2 capas × 64 (ReLU) | 1 capa GRU × 128 |
| Dropout | 0,1 | 0,1 |
| Tasa de aprendizaje | 3·10⁻³ | 3·10⁻⁴ |
| Decaimiento de pesos | 10⁻⁴ | 0 |
| Parámetros entrenables | **45 072** | **136 528** |

*Fuente: elaboración propia (notebook 04, `models/m1_config_final.json`).*

**Arquitectura.** Las dos redes comparten la entrada y la salida; solo cambia el codificador de la ventana:

```
ventana de demanda escalada (28) ─► codificador ─────────┐
                                     MLP: 28→64→64 (ReLU)  │
                                     GRU: 28 pasos → 128   │
calendario futuro (30 × 16) ──────► aplanado (480) ───────┼─► concatenar ─► densa (ReLU, dropout 0,1) ─► 60 salidas
ruta (5) ─────────────────────────► embedding (4) ────────┘     MLP: 548→64    GRU: 612→128              30 log-tasas
                                                                                                         + 30 cuantiles P90
```

**Curvas de aprendizaje.** La Figura 8 muestra la pérdida por época de la GRU final (semilla 42), con la época que eligió la parada temprana. En promedio, las 30 semillas paran en la época 25 (GRU) y 27 (MLP). La pérdida de validación queda por debajo de la de entrenamiento porque la de Poisson omite el término constante $$\log y!$$ y el nivel escalado de la demanda es distinto en los dos periodos: el valor absoluto no se compara entre periodos, solo su evolución.

<figure>
<img src="{{ '/assets/figuras/m1/fig07_curva_secuencial.png' | relative_url }}" alt="Curva de aprendizaje de la GRU final">
<figcaption>Figura 8. Pérdida de entrenamiento y validación por época de la GRU final (semilla 42). La línea punteada marca la época que conserva la parada temprana. La curva del MLP está en <code>figures/fig07_curva_mlp.png</code>. Fuente: elaboración propia.</figcaption>
</figure>

### 3.8 Función de pérdida

**Pronóstico puntual: verosimilitud de Poisson.** La demanda es un **conteo** (entero, no negativo y con varianza que crece con el nivel), así que el error cuadrático no es la pérdida natural. Si $$Y \sim \text{Poisson}(\lambda)$$,

$$
p(y \mid \lambda) = \frac{\lambda^{y} e^{-\lambda}}{y!}
\quad\Longrightarrow\quad
-\log p(y \mid \lambda) = \lambda - y \log\lambda + \log y!\,.
$$

La red produce $$\eta = \log\lambda$$, lo que garantiza $$\lambda > 0$$, y el término $$\log y!$$ no depende de los parámetros. La pérdida queda

$$
\mathcal L_{\text{Poisson}} = \frac{1}{|M|}\sum_{(k,h)\in M} \left( e^{\eta_{k,h}} - \tilde y_{k,h}\,\eta_{k,h} \right),
\qquad
\frac{\partial \mathcal L}{\partial \eta} = e^{\eta} - \tilde y = \lambda - \tilde y,
$$

donde $$M$$ son los pares (ventana, horizonte) con dato observado; los días sin reporte quedan fuera. El gradiente es simplemente "lo predicho menos lo observado". Como $$\tilde y = y / s_r$$ está escalado, ya no es un entero: en sentido estricto es una **cuasi-verosimilitud** de Poisson, que conserva la relación media–varianza y el mismo estimador de la media.

**Cuantil alto: pérdida pinball.** Para el P90 se usa la pérdida cuantílica (Koenker y Bassett, 1978), con $$u = y - q$$:

$$
\rho_\tau(u) = u\,\bigl(\tau - \mathbb 1[u<0]\bigr) = \max\bigl(\tau u,\ (\tau - 1)u\bigr).
$$

Sale de un modelo probabilístico: si $$Y$$ sigue una **distribución de Laplace asimétrica** con localización $$q$$, $$p(y \mid q) \propto \exp\{-\rho_\tau(y-q)/\sigma\}$$, la log-verosimilitud negativa es, salvo constantes, $$\rho_\tau(y-q)/\sigma$$. Y el minimizador es el cuantil $$\tau$$:

$$
\frac{d}{dq}\,\mathbb E\bigl[\rho_\tau(Y-q)\bigr]
= -\tau\,\bigl(1-F(q)\bigr) + (1-\tau)\,F(q)
= F(q) - \tau = 0
\;\Longrightarrow\; F(q^{\ast}) = \tau .
$$

La pérdida total es $$\mathcal L = \mathcal L_{\text{Poisson}} + \mathcal L_{\text{pinball}}$$, con $$\tau = 0{,}9$$ (`m1lib.perdida_poisson_cuantil`).

### 3.9 Evaluación

**Origen rodante.** Cada 15 días del periodo de prueba se toma un origen $$t$$ y se pronostican los días $$t+1,\dots,t+30$$ usando solo la historia hasta $$t$$. Todos los modelos se evalúan sobre **los mismos pares (ruta, origen)**: las redes no pueden pronosticar desde un origen cuya ventana de historia cae en el hueco de diciembre de 2025, y esos orígenes se excluyen también de las referencias.

**Métricas.** Con $$e_{t} = y_t - \hat y_t$$:

$$
\text{MAE} = \frac1n\sum |e_t|,\qquad
\text{RMSE} = \sqrt{\frac1n\sum e_t^2},\qquad
\text{MASE} = \frac{\text{MAE}}{\frac{1}{T-m}\sum_{t=m+1}^{T}|y_t - y_{t-m}|},\ m = 7 .
$$

El denominador del MASE (Hyndman y Koehler, 2006) es el error del ingenuo semanal **dentro del entrenamiento**. Un MASE menor que 1 significa que el modelo, en prueba, se equivoca menos de lo que se equivocaba el ingenuo un paso adelante en entrenamiento. Las diferencias $$y_t - y_{t-7}$$ que cruzan un hueco se omiten. La **cobertura** del P90 es $$\frac1n\sum \mathbb 1[y_t \le \hat q_t]$$, y debería acercarse a 0,90. La **pérdida cuantílica** es el promedio de $$\rho_{0{,}9}(y_t - \hat q_t)$$. Todo se reporta por ruta, agregado y por bloques de horizonte (días 1–7, 8–14 y 15–30).

**Resultados.** Se evaluaron 65 pares (ruta, origen): 5 rutas y 13 orígenes, de los 17 del periodo de prueba, que no tienen la historia dentro del hueco de diciembre. Para las redes, el pronóstico de la tabla es el promedio de las 30 semillas.

<p class="tabla-titulo">Tabla 6. Error en prueba (promedio sobre las 5 rutas).</p>

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pérdida cuantílica | Parámetros | Cómputo |
|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 734 | 979 | 1,923 | 0,879 | 175,5 | 0 | < 1 s |
| **Holt-Winters** | **638** | **830** | **1,704** | 0,974 | 210,9 | ~12 por ruta | 7 s |
| MLP | 703 | 899 | 1,828 | 0,888 | **161,6** | 45 072 | 2,4 min (30 semillas) |
| GRU | 664 | 856 | 1,729 | 0,885 | 173,1 | 136 528 | 15,9 min (30 semillas) |

*Fuente: elaboración propia (notebooks 03 y 04). El cómputo de las redes no incluye la búsqueda (5,4 min para las 20 configuraciones). CPU de 16 hilos, sin GPU.*

<p class="tabla-titulo">Tabla 7. Variabilidad entre las 30 semillas (cada semilla evaluada por separado).</p>

| Red | MASE media (desv.) | MASE mejor / peor | MAE media (desv.) | Cobertura P90 media | Pérdida cuantílica media |
|---|---|---|---|---|---|
| MLP | 1,918 (0,067) | 1,796 / 2,049 | 732 (21) | 0,874 | 173,8 |
| GRU | 1,796 (0,061) | 1,726 / 1,967 | 685 (21) | 0,879 | 178,3 |

*Fuente: elaboración propia (notebook 04, `metricas_semillas_nn.csv`).*

<figure>
<img src="{{ '/assets/figuras/m1/fig08_boxplot_semillas.png' | relative_url }}" alt="Diagrama de cajas del MASE de las 30 semillas de cada red con las referencias como líneas">
<figcaption>Figura 9. MASE en prueba de las 30 semillas de cada red; las líneas punteadas son las referencias. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/figuras/m1/fig09_error_horizonte.png' | relative_url }}" alt="MAE según el horizonte de 1 a 30 días para cada modelo">
<figcaption>Figura 10. MAE según el horizonte (días 1 a 30) para cada modelo. Fuente: elaboración propia.</figcaption>
</figure>

<p class="tabla-titulo">Tabla 8. MAE por bloque de horizonte.</p>

| Modelo | Días 1–7 | Días 8–14 | Días 15–30 |
|---|---|---|---|
| Ingenuo estacional | 696 | 705 | 766 |
| Holt-Winters | 597 | 579 | 686 |
| MLP | 648 | 672 | 744 |
| GRU | 611 | 609 | 715 |

*Fuente: elaboración propia.*

<figure>
<img src="{{ '/assets/figuras/m1/fig10_pronostico_vs_real.png' | relative_url }}" alt="Pronóstico frente a demanda real por ruta con banda P90, desde el último origen antes de diciembre de 2025">
<figcaption>Figura 11. Pronóstico de cada modelo frente a la demanda real, por ruta, desde el último origen antes de la temporada de fin de año (27-11-2025), con la banda P90 de la GRU. La demanda real se corta el 30 de noviembre: en diciembre casi ninguna terminal reportó. Fuente: elaboración propia.</figcaption>
</figure>

**Lectura.**

- **Holt-Winters es el mejor pronóstico puntual** en MAE, RMSE y MASE, y en los tres bloques de horizonte. La GRU queda a 4 % en MAE; la diferencia de MASE (1,704 contra 1,729) es menor que la desviación de la GRU entre semillas (0,061).
- **Las dos redes le ganan al ingenuo estacional**, y la GRU al MLP: la semilla promedio de la GRU (MASE 1,796) es mejor que la del MLP (1,918), y el MLP solo alcanza en su mejor semilla (1,796) el promedio de la GRU.
- **Promediar semillas ayuda**: la GRU promedio de 30 semillas (MASE 1,729) es mejor que la semilla típica (1,796).
- **El cuantil alto lo estima mejor la red.** El P90 de Holt-Winters cubre el 97 % de los días: está demasiado ancho y por eso su pérdida cuantílica es la peor (211). Las redes y el ingenuo quedan cerca del 90 % nominal, y el MLP tiene la menor pérdida cuantílica (162).
- **Ningún modelo tiene MASE menor que 1**: en prueba todos se equivocan más que el ingenuo semanal un paso adelante en entrenamiento. El horizonte de 30 días es más difícil, y la ruta 11001 → 25740, con su reporte errático, pesa mucho (su MASE está entre 4,5 y 5,2 en las referencias).


### 3.10 Preguntas de negocio

**Dimensionamiento de flota.** Para la ruta $$r$$ y el día $$t$$:

$$
D_{r,t} = \left\lceil \frac{\hat y_{r,t}}{C\,\rho} \right\rceil,\qquad
V_r = \left\lfloor \frac{H_{op}}{T^{\,ciclo}_r} \right\rfloor,\qquad
N_{r,t} = \left\lceil \frac{\max\bigl(D^{ida}_{r,t},\, D^{reg}_{r,t}\bigr)}{V_r} \right\rceil .
$$

- $$D$$: despachos necesarios. Cada despacho lleva como máximo $$C\rho$$ pasajeros: la capacidad del vehículo $$C$$ por la ocupación objetivo $$\rho$$ (0,85). Se deja holgura porque la demanda no llega uniforme durante el día.
- $$V_r$$: vueltas (ida y regreso) que un vehículo alcanza en las horas de operación $$H_{op}$$ (18 h), dado el tiempo de ciclo $$T^{ciclo}_r$$, que incluye alistamiento en terminal.
- $$N$$: vehículos. Cada vuelta cubre un despacho en cada sentido, así que manda **el sentido más cargado**. Si la ruta no tiene serie de regreso (tres de las cinco), se supone simétrica: $$D^{reg} = D^{ida}$$.

**Conductores.**

$$
K_{r,t} = \left\lceil N_{r,t}\cdot \left\lceil \frac{H_{op}}{J_{max}} \right\rceil \cdot \frac{7}{d_{sem}} \cdot \frac{1}{1-a} \right\rceil ,
$$

con $$J_{max}$$ la jornada máxima diaria, $$d_{sem}$$ los días laborables por semana (6, por el descanso semanal) y $$a$$ el ausentismo (5 %).

**Jornada de los conductores.** Se toma $$J_{max} = 8$$ h, la jornada diaria ordinaria del Código Sustantivo del Trabajo, en lugar de modelar la reforma semana a semana. La Ley 2101 de 2021 cambió el límite **semanal** del artículo 161 y lo bajó de forma gradual: 47 h en 2023, 46 h en 2024, 44 h en 2025 y 42 h desde julio de 2026, repartidas en 5 o 6 días. En la jornada flexible permite hasta 9 h diarias siempre que no se pase del promedio semanal (Congreso de Colombia, 2021, arts. 2–3). La simplificación es válida porque, en la fórmula, $$J_{max}$$ solo decide cuántos turnos cubren las $$H_{op} = 18$$ h de operación, y $$\lceil 18/J_{max} \rceil = 3$$ para cualquier $$J_{max}$$ entre 6 y 9 h. El resultado es el mismo con 8 h, con los 7 h diarios que dan 42 h en 6 días o con las 9 h de la jornada flexible. Con tres turnos, cada uno dura 6 h, y seis días de trabajo suman **36 h semanales**, debajo de cualquier etapa de la Ley 2101. Por eso no hizo falta parametrizar la reforma ni volver a ejecutar el módulo.

La Resolución 315 de 2013 del Ministerio de Transporte exige un segundo conductor en los recorridos de pasajeros de más de 8 horas entre origen y destino (Ministerio de Transporte, 2013, art. 6). Con el ciclo por defecto de 8 h ida y regreso, cada trayecto dura unas 4 h, así que la regla no aplica a Medellín → Rionegro, Pereira → Armenia, Villavicencio → Bogotá ni Bogotá → Sibaté. Sí aplicaría a Cali → Puebloviejo si el destino es real: con más de 1 000 km de recorrido, su tiempo de ciclo de 8 h y su número de conductores están subestimados (sección 3.11). En la aplicación web el tiempo de ciclo y las horas de operación se pueden cambiar para hacer ese ajuste.

<div class="pendiente">Pendiente: citar la capacidad por clase de vehículo.</div>

**1. Flota para los próximos 30 días.** Con el P90 de la GRU desde el último origen disponible (26-02-2026 a 27-03-2026), buses de 40 sillas y ciclo de 8 h (2 vueltas por día), las cinco rutas necesitan en promedio **296 vehículos y 1 094 conductores por día** (pico: 320 y 1 182) (Figura 12). La ruta 11001 → 25740 es la que más vehículos pide (101 en promedio), seguida de Cali → Puebloviejo (61) y Medellín → Rionegro (52).

<figure>
<img src="{{ '/assets/figuras/m1/fig11_flota_conductores.png' | relative_url }}" alt="Vehículos y conductores requeridos por día durante 30 días">
<figcaption>Figura 12. Vehículos y conductores requeridos por día (suma de las cinco rutas), dimensionando con el P90 de la GRU. Fuente: elaboración propia.</figcaption>
</figure>

**Sensibilidad.** Si la demanda real resulta un 10 % mayor o menor, la flota pico cambia casi lo mismo: +9,8 % o −9,8 %. La ocupación objetivo y la capacidad del vehículo actúan al revés y casi igual: +10 % en cualquiera de las dos reduce la flota en 8,9 %. El parámetro más influyente es **el número de vueltas por vehículo**: como se redondea hacia abajo, $$\lfloor 18/8 \rfloor = 2$$, un tiempo de ciclo 15 % mayor (9,2 h) o unas horas de operación 15 % menores (15,3 h) bajan a **una sola vuelta** y **duplican la flota** (+99 %, Figura 13). Por eso el tiempo de ciclo de cada ruta es el dato operativo que más vale medir bien.

<figure>
<img src="{{ '/assets/figuras/m1/fig12_sensibilidad.png' | relative_url }}" alt="Cambio relativo de la flota pico frente a variaciones de demanda, ocupación, capacidad, horas de operación y tiempo de ciclo">
<figcaption>Figura 13. Sensibilidad de la flota pico a variaciones de ±20 % en la demanda y en los parámetros operativos. Fuente: elaboración propia.</figcaption>
</figure>

**3. ¿Pronóstico puntual o cuantil alto?** En el periodo de prueba:

<p class="tabla-titulo">Tabla 9. Pasajeros sin atender y vehículos-día sobrantes en el periodo de prueba (65 pares ruta-origen).</p>

| Modelo | Dimensiona con | Pasajeros sin atender | Vehículos-día sobrantes |
|---|---|---|---|
| Ingenuo estacional | puntual | 269 400 | 10 972 |
| Ingenuo estacional | P90 | 52 014 | 26 387 |
| Holt-Winters | puntual | 168 322 | 9 826 |
| Holt-Winters | P90 | 3 459 | 52 129 |
| MLP | puntual | 356 447 | 7 410 |
| MLP | P90 | 41 593 | 24 644 |
| GRU | puntual | 296 965 | 7 526 |
| GRU | P90 | 75 752 | 23 081 |

*Fuente: elaboración propia (notebook 05).*

Con $$c$$ = costo de un pasajero no atendido / costo de un vehículo-día sobrante, el costo total es $$c \cdot \text{sin atender} + \text{sobrantes}$$, y la mejor opción cambia con $$c$$:

- $$c < 0{,}12$$: **Holt-Winters puntual**. Sobran pocos vehículos y quedarse corto cuesta poco.
- $$0{,}12 < c < 0{,}72$$: **MLP con P90**. Con el costo relativo de `config/modulo1.yaml` ($$c = 1/5 = 0{,}2$$), esta es la opción más barata.
- $$c > 0{,}72$$: **Holt-Winters con P90**. Casi no deja a nadie en la terminal, a cambio del doble de vehículos sobrantes.

Recomendamos **dimensionar con el P90**: cuando un pasajero perdido cuesta al menos una octava parte de un vehículo-día, el cuantil alto es más barato con cualquier modelo. Además, la demanda observada está censurada por la oferta, así que el pronóstico puntual subestima justo en los picos.

**¿Justifica la red su complejidad?** Para el pronóstico puntual, **no**: Holt-Winters es igual o mejor, con unas 12 constantes por ruta, 7 segundos de cómputo y componentes interpretables (nivel, tendencia, estacionalidad). La red aporta en el **cuantil**: su banda P90 está calibrada (cobertura 0,89) y, en el rango de costos más plausible, el MLP con P90 es la opción más barata. Pero esa ventaja frente al ingenuo con P90 es pequeña (32 963 frente a 36 790 en costo total con $$c = 0{,}2$$, un 10 %), y la próxima mejora más barata probablemente sea calibrar mejor el P90 de Holt-Winters, no una red más grande.

**4. Temporada alta.** Del 15 al 26 de diciembre de 2025, con el P90 de la GRU, el día pico necesita **353 vehículos y 1 301 conductores**, frente a 303 y 1 117 en una semana normal (8–14 de septiembre de 2025): **+50 vehículos (+17 %) y +184 conductores**. Fin de año se planea con el pronóstico del último origen antes del hueco de diciembre, y no hay demanda real para verificarlo.

**Recomendación.** Un aumento de ~17 % durante dos o tres semanas al año no justifica comprar flota propia, que quedaría ociosa el resto del año. Recomendamos cubrir la base (~300 vehículos) con flota propia y el pico con **arrendamiento o convenios con otras empresas**, pactados con el mes de anticipación que da el pronóstico. Los convenios son especialmente atractivos en las rutas de viaje (Villavicencio ↔ Bogotá, Pereira ↔ Armenia), que suben en temporada justo cuando las rutas de desplazamiento diario (Medellín → Rionegro) bajan (Tabla 4): parte de la flota se puede mover entre rutas.

### 3.11 Limitaciones

- **Solo pasajeros que abordan en la terminal de origen.** Quienes suben en la vía no aparecen, así que la demanda real de la ruta es mayor que la observada.
- **El regreso es otra serie, y a veces no existe en la fuente.** Para las rutas con regreso, la flota la decide el sentido más cargado. Para las tres sin regreso se supone simetría, y si el regreso fuera más cargado, la flota quedaría subestimada.
- **Demanda censurada por la oferta.** Si no hay sillas, el pasajero no aparece en los datos. En días pico la demanda observada es una cota inferior de la real, y un modelo entrenado con ella tiende a subestimar justo cuando más importa. Es otra razón para dimensionar con el P90.
- **Tiempo de ciclo único.** Todas las rutas usan 8 h de ciclo. Es razonable para las rutas cortas, pero subestima la flota y los conductores de Cali → Puebloviejo, que además necesitaría segundo conductor (Ministerio de Transporte, 2013, art. 6).
- **Calidad del reporte.** El conjunto depende de que las terminales reporten. Cerca de un año de la historia (2024) es inutilizable, y el periodo de prueba tiene un hueco en la temporada de fin de año. Un sistema en producción debería vigilar la cobertura del reporte antes de reentrenar.

### 3.12 Discusión

**¿Qué aportó la red?** Para el pronóstico puntual, nada que un Holt-Winters bien ajustado no dé: la GRU empata con él (MASE 1,729 contra 1,704, una diferencia menor que su propia variabilidad entre semillas), con 136 528 parámetros frente a unos 12 por ruta, 16 minutos de cómputo frente a 7 segundos y sin componentes interpretables. Sí aporta un **cuantil alto calibrado sin supuestos de distribución** (cobertura 0,885–0,888 frente a 0,974 de Holt-Winters). Para el negocio, eso significa algo menos de costo total cuando quedarse corto cuesta entre una octava parte y tres cuartas partes de un vehículo-día. Un modelo **global** también escala a más rutas sin ajustar un modelo por ruta. Con los datos actuales, recomendamos Holt-Winters para el pronóstico puntual y la red solo si la empresa dimensiona con el P90 y valora esa calibración.

Aprendizajes:

1. **Un cero puede ser un dato faltante.** La pregunta "¿hubo reporte?" debe hacerse sobre la fuente que genera el dato, en este caso cada terminal, y no sobre el sistema completo.
2. **Los detectores de atípicos locales no ven fallas largas.** Si el hueco dura meses, la referencia local también se vuelve cero.
3. **Revisar la fuente antes de modelar.** La descripción del conjunto ya advertía que eran reportes de terminales; contar registros por terminal y por mes tomó minutos y cambió la construcción de las series.
4. **Una referencia mal ajustada fabrica ventajas.** Holt-Winters sobre la serie con el hueco pegado daba MASE 4,25; ajustado sobre el tramo continuo, 1,70, y le gana a la red. La comparación justa exige cuidar la referencia tanto como la red.
5. **Lo discreto domina la operación.** El redondeo de las vueltas por vehículo pesa más en la flota que cualquier mejora del pronóstico: medir bien el tiempo de ciclo vale más que bajar el MAE un 5 %.
6. **Evaluar en los mismos casos.** Las redes no pueden pronosticar desde un origen con la historia en un hueco; si las referencias sí se evalúan ahí, la comparación ya no es la misma prueba.

## 4. Módulo 2: clasificación de conducción distractiva

<div class="pendiente">Pendiente (a cargo de Juan Pablo).</div>

## 5. Módulo 3: recomendación de destinos

<div class="pendiente">Pendiente (a cargo de Santiago).</div>

## 6. Aplicación web

<div class="pendiente">Pendiente.</div>

## 7. Ética

<div class="pendiente">Pendiente (sección grupal). Para el módulo 1: los datos son agregados por terminal y no identifican a pasajeros ni conductores; el riesgo principal es operativo (subdimensionar la flota y dejar pasajeros en la terminal) y de sesgo por cobertura, porque las terminales que no reportan quedan invisibles para el modelo.</div>

## 8. Uso de inteligencia artificial

<div class="pendiente">Pendiente (sección grupal): principales prompts y discusión de su impacto en el resultado.</div>

## 9. Cacería de la alucinación

<div class="pendiente">Por ahora contiene solo los hallazgos del módulo 1. El enunciado exige al menos cinco, con uno por módulo como mínimo y al menos tres categorías distintas. Un hallazgo cuenta solo si viene de una respuesta de una IA con su prompt literal; si no se recupera el prompt, el caso se queda como inconsistencia de datos (sección 3.2) y no como hallazgo.</div>

### Hallazgo M1-1: "si el sistema reportó algo ese día, la ruta tuvo cero pasajeros"

- **Categoría:** código (preprocesamiento defectuoso) y datos del mundo real.
- **Prompt utilizado:** <span class="pendiente">pendiente: copiar el prompt literal con el que se generó <code>completar_calendario</code> / <code>dias_con_reporte</code></span>.
- **Respuesta relevante de la IA:** la función y su documentación, tal como estaban en el repositorio:

  ```python
  def completar_calendario(serie, dias_validos):
      """Reindexa a frecuencia diaria. Día sin registro de la ruta pero con reporte del sistema → 0;
      día sin ningún reporte en el sistema → NaN (falta de datos, no de demanda)."""
  ```

  `dias_validos` se definía como "días en que el sistema recibió **algún** reporte".
- **Cómo lo sospechamos:** el notebook 02 dio efectos imposibles, como una demanda 49 veces mayor el día previo a un festivo en Villavicencio → Bogotá, y valores infinitos en otra ruta. Además, cada ruta tenía unos 380 días con demanda exactamente cero.
- **Evidencia:** al contar los ceros por trimestre, casi todos caen entre 2024-T1 y 2024-T4. Al contar los registros por mes y por terminal en la API (sección 3.3 y Figura 1), entre febrero y octubre de 2024 solo reportaron cinco terminales, ~3 000 registros al mes frente a ~1 millón normal, y en enero de 2024 no hubo ninguno. La regla "algún reporte" era verdadera todos esos días gracias a Pamplona.
- **Corrección:** un día cuenta como con reporte solo si el sistema recibió al menos el 30 % de la mediana diaria de registros. Los huecos de más de 14 días quedan en NaN sin imputar, la pérdida y las métricas ignoran los días faltantes y todos los modelos se evalúan sobre los mismos orígenes (`m1lib.reporte_diario`, `dias_con_reporte`, `imputar_estacional`, `perdida_poisson_cuantil`).
- **Lección:** antes de convertir una ausencia en cero hay que verificar **quién** genera el dato y si estaba reportando. Un conteo de registros por mes y por fuente, graficado una vez (Figura 1), habría mostrado el problema antes de entrenar.

### Hallazgo M1-2 (por confirmar): todos los sentidos de regreso existen

- **Categoría:** código y datos del mundo real.
- **Prompt utilizado:** <span class="pendiente">pendiente: confirmar si la selección de rutas con <code>incluir_regreso</code> salió de un prompt y copiarlo literal</span>.
- **Qué asumía el código:** que cada ruta principal tiene su serie de regreso y que se podía indexar `serie[ruta]` para las 10 series.
- **Evidencia:** la API devuelve 0 registros para 05615 → 05001, 47570 → 76001 y 25740 → 11001, así que el notebook 01 fallaba con `KeyError: '05615-05001'`.
- **Corrección:** las rutas sin datos se listan y se descartan, y para ellas la flota supone regreso simétrico (sección 3.10).
- **Lección:** verificar con una consulta de conteo que cada serie pedida existe antes de construir sobre ella.

### Hallazgo M1-3: normas de jornada de conductores atribuidas a la resolución equivocada

- **Categoría:** datos del mundo real (cita normativa inventada o mal atribuida).
- **Prompt utilizado:** <span class="pendiente">pendiente: copiar el prompt literal hecho a Gemini sobre la jornada de los conductores en Colombia</span>.
- **Respuesta relevante de la IA:** Gemini afirmó que, "por seguridad vial y prevención de la fatiga (Resolución 315 de 2013…)", la conducción máxima es de 10 h diarias y 60 h semanales, con pausas de 15 minutos cada 2 horas y sin superar 4 horas continuas al volante.
- **Cómo lo verificamos:** leímos el texto compilado de la Resolución 315 de 2013. Sus nueve artículos tratan de la revisión técnico-mecánica, el mantenimiento, el protocolo de alistamiento, las reparaciones en vía, el segundo conductor, las terminales y el transporte escolar. No contiene ninguna de esas cifras. Sobre conductores solo exige un segundo conductor en recorridos de más de 8 horas (art. 6). En cambio, la reducción a 42 h semanales por la Ley 2101 de 2021 sí se confirmó en el texto oficial.
- **Corrección:** el informe cita solo lo verificado en el texto oficial (Ley 2101 y art. 6 de la Resolución 315). Las cifras de 10 h, 60 h y pausas no se usan.
- **Lección:** una respuesta que mezcla una norma real (Ley 2101) con cifras plausibles atribuidas a otra norma real es difícil de detectar. Cada número normativo se debe buscar en el texto oficial de la norma que se cita, no solo comprobar que la norma existe.

## 10. Conclusiones

<div class="pendiente">Pendiente.</div>

## Referencias

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv. https://doi.org/10.48550/arXiv.2107.13462

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. Función Pública. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se dictan otras disposiciones*. Diario Oficial No. 51.736. https://cancilleria.gov.co/normograma/compilacion/docs/ley_2101_2021.htm

Congreso de Colombia. (2026). *Ley 2578 de 2026, por medio de la cual se vincula a la Nación en el homenaje al municipio de Chiquinquirá en el departamento de Boyacá, como destacado Centro Turístico Religioso, Histórico y Cultural, y se dictan otras disposiciones*. https://normograma.mincultura.gov.co/mincultura/compilacion/docs/pdf/2026/leyes_pdf/LEY-2578-DE-2026.pdf

Departamento Administrativo Nacional de Estadística. (2025). *DIVIPOLA - Códigos municipios* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/gdxc-w37w

Gardner, E. S., Jr., & McKenzie, E. (1985). Forecasting trends in time series. *Management Science, 31*(10), 1237–1246. https://doi.org/10.1287/mnsc.31.10.1237

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980

Ministerio de Transporte. (2013). *Resolución 315 de 2013, por la cual se adoptan unas medidas para garantizar la seguridad en el transporte público terrestre automotor y se dictan otras disposiciones*. Diario Oficial No. 48.697. https://normativa.colpensiones.gov.co/compilacion/docs/resolucion_mintransporte_0315_2013.htm

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Superintendencia de Transporte. (2021). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6
