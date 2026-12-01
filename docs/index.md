---
layout: default
title: Reporte técnico
---

# Sistema inteligente de transporte intermunicipal

<p class="sub">Trabajo 3 · Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, sede Medellín · 2026-02<br>
Juan Pablo Pérez · Sebastián Rodríguez · Santiago Vanegas</p>

**Enlaces:** [repositorio](https://github.com/srodriguezsu/trabajo3-redes-neuronales) · aplicación web <span class="pendiente">pendiente</span> · video promocional <span class="pendiente">pendiente</span>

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
| 76001 → 47570 | Cali → 47570 <span class="pendiente">nombre por verificar en DIVIPOLA</span> | no (0 registros) |
| 50001 → 11001 | Villavicencio → Bogotá | sí |
| 66001 → 63001 | Pereira → Armenia | sí |
| 11001 → 25740 | Bogotá → 25740 <span class="pendiente">por verificar</span> | no (0 registros) |

*Fuente: elaboración propia. Los nombres se verificarán contra el archivo oficial DIVIPOLA del DANE.*

<div class="pendiente">Pendiente: guardar el archivo oficial DIVIPOLA del DANE en <code>data/external/</code>, citarlo y usarlo para los nombres de los municipios.</div>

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

<div class="pendiente">Pendiente: resultados de H1–H6 con los números de la nueva corrida (notebook 02), Figuras 3–6 (descomposición MSTL, tendencias, día de la semana, perfil anual) y la conclusión de qué hipótesis se confirmaron. Ya se sabe que H6 no se puede evaluar completa: los datos empiezan en diciembre de 2020, después de la caída inicial, así que solo se observa la recuperación entre 2021 y 2023.</div>

La descomposición en tendencia y estacionalidad semanal y anual se hace con MSTL (Bandara et al., 2021) sobre $$\log(1+y)$$. MSTL no admite huecos, así que se aplica al tramo continuo 2021–2023.

### 3.5 Variables exógenas

Solo se usa el **calendario**, que se conoce con años de antelación: festivos de Colombia, días previos y posteriores a festivo, puentes, Semana Santa, fin de año, vacaciones escolares de mitad de año y codificación del día de la semana y del día del año. Los festivos se generan con el paquete `holidays` según la Ley 51 de 1983, que traslada festivos al lunes (Congreso de Colombia, 1983), y se guardan en `data/external/festivos_colombia.csv` para no depender de internet.

<div class="pendiente">Pendiente: verificar los festivos generados contra el texto oficial de la Ley 51 de 1983.</div>

### 3.6 Modelos de referencia

- **Ingenuo estacional**: repite la última semana observada, $$\hat y_{t+h} = y_{t+h-7\lceil h/7\rceil}$$. Su P90 es el pronóstico más el cuantil 0,9 de sus errores históricos.
- **Holt-Winters con tendencia amortiguada** (Gardner y McKenzie, 1985) sobre $$\log(1+y)$$, con estacionalidad semanal aditiva. La media se recupera con la corrección log-normal $$\exp(\hat z + \hat\sigma^2/2) - 1$$, y el P90 sale de la dispersión de los residuos.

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

<div class="pendiente">Pendiente con la nueva corrida: tabla y figura de la búsqueda, configuración final de cada familia, diagrama de la arquitectura con dimensiones y número de parámetros, y curvas de aprendizaje con la época de parada temprana.</div>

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

<div class="pendiente">Pendiente con la nueva corrida: tabla de métricas por ruta y agregadas (MAE, RMSE, MASE, cobertura, pérdida cuantílica) para las referencias y las dos redes; media, desviación, mejor y peor de las 30 semillas; diagrama de cajas del MASE; error según el horizonte; pronóstico frente a demanda real con la banda P90; tiempos de cómputo y número de parámetros.</div>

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

<div class="pendiente">Pendiente: citar desde la fuente oficial la norma colombiana vigente sobre la jornada de los conductores de servicio público y verificar el valor de J<sub>max</sub> (hoy 8 h, sin verificar). Citar también la capacidad por clase de vehículo y justificar el tiempo de ciclo por ruta (hoy 8 h por defecto).</div>

<div class="pendiente">Pendiente con la nueva corrida: flota y conductores por día para los 30 días (figura), sensibilidad a ±10 % de demanda y al parámetro operativo más influyente, valor del pronóstico (pasajeros sin atender y vehículos-día sobrantes con el pronóstico puntual y con el P90, para la mejor red y la mejor referencia, según el costo relativo) y temporada alta frente a semana normal, con la recomendación de flota propia, arrendada o por convenio.</div>

**Temporada alta.** Fin de año se planea con el pronóstico del último origen antes del hueco de diciembre de 2025. No hay demanda real para verificar ese pronóstico.

### 3.11 Limitaciones

- **Solo pasajeros que abordan en la terminal de origen.** Quienes suben en la vía no aparecen, así que la demanda real de la ruta es mayor que la observada.
- **El regreso es otra serie, y a veces no existe en la fuente.** Para las rutas con regreso, la flota la decide el sentido más cargado. Para las tres sin regreso se supone simetría, y si el regreso fuera más cargado, la flota quedaría subestimada.
- **Demanda censurada por la oferta.** Si no hay sillas, el pasajero no aparece en los datos. En días pico la demanda observada es una cota inferior de la real, y un modelo entrenado con ella tiende a subestimar justo cuando más importa. Es otra razón para dimensionar con el P90.
- **Calidad del reporte.** El conjunto depende de que las terminales reporten. Cerca de un año de la historia (2024) es inutilizable, y el periodo de prueba tiene un hueco en la temporada de fin de año. Un sistema en producción debería vigilar la cobertura del reporte antes de reentrenar.

### 3.12 Discusión

<div class="pendiente">Pendiente con la nueva corrida: qué aportó la red frente a las referencias (métricas, variabilidad entre semillas, costo de cómputo, interpretabilidad y consecuencias para la operación) y lista de aprendizajes.</div>

Aprendizajes hasta ahora:

1. **Un cero puede ser un dato faltante.** La pregunta "¿hubo reporte?" debe hacerse sobre la fuente que genera el dato, en este caso cada terminal, y no sobre el sistema completo.
2. **Los detectores de atípicos locales no ven fallas largas.** Si el hueco dura meses, la referencia local también se vuelve cero.
3. **Revisar la fuente antes de modelar.** La descripción del conjunto ya advertía que eran reportes de terminales; contar registros por terminal y por mes tomó minutos y cambió la construcción de las series.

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

## 10. Conclusiones

<div class="pendiente">Pendiente.</div>

## Referencias

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv. https://doi.org/10.48550/arXiv.2107.13462

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. Diario Oficial.

Gardner, E. S., Jr., & McKenzie, E. (1985). Forecasting trends in time series. *Management Science, 31*(10), 1237–1246. https://doi.org/10.1287/mnsc.31.10.1237

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Superintendencia de Transporte. (2021). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6
