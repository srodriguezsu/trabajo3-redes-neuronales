---
layout: default
title: Reporte técnico
---

# Sistema inteligente de transporte intermunicipal

<p class="sub">Trabajo 3 · Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, sede Medellín · 2026-02<br>
Juan Pablo Pérez · Sebastián Rodríguez · Santiago Vanegas</p>

**Enlaces:** [repositorio](https://github.com/srodriguezsu/trabajo3-redes-neuronales) · [aplicación web](https://trabajo3-redes-neuronales-3qehatvmbcca7ztcd63fg7.streamlit.app/) · video promocional <span class="pendiente">pendiente</span> · videos individuales: [Sebastián Rodríguez Suarez](https://drive.google.com/file/d/1gjmOOPqFWmJ7sdtKdZCm_eQA2fJW43QZ/view?usp=sharing), Juan Pablo Pérez <span class="pendiente">pendiente</span>, Santiago Vanegas <span class="pendiente">pendiente</span>

<div class="pendiente">Versión casi final. Quedan marcados como pendientes el video promocional, el hallazgo del módulo 3 en la cacería de la alucinación y dos detalles del módulo 2.</div>

## Contenido
{:.no_toc}

* índice
{:toc}

## 1. Introducción

Una empresa de transporte intermunicipal de pasajeros enfrenta tres decisiones: cuántos vehículos y conductores poner en cada ruta, cómo detectar a tiempo a un conductor distraído y qué destinos ofrecer a sus clientes en una nueva línea de turismo. Este trabajo resuelve cada una con redes neuronales y las compara, en condiciones equivalentes, con modelos de referencia más simples. Los tres módulos se integran en una aplicación web.

Los resultados, en una línea por módulo:

- **Demanda (módulo 1).** Una GRU global para cinco rutas **empata** en pronóstico puntual con un Holt-Winters bien ajustado (MASE 1,729 frente a 1,704). Lo que aporta es un P90 calibrado (cobertura 0,885–0,888), que es el insumo para dimensionar la flota y los conductores.
- **Conducción distractiva (módulo 2).** Una ResNet18 preentrenada en ImageNet con ajuste fino **supera con claridad** a la referencia (F1 macro 0,864 frente a 0,599, estable entre 30 semillas). Permite una alerta que detecta el 97 % de las distracciones. El conjunto de datos resultó ser en un 91 % imágenes de *State Farm*, así que el resultado vale para esa cámara y hay que validarlo con imágenes de la flota.
- **Recomendación (módulo 3).** Los datos son sintéticos y **ningún modelo se separa del azar** (NDCG@10 entre 0,004 y 0,006). Un control positivo muestra que la misma tubería sí detecta una señal plantada. La red de dos torres sirve para clientes nuevos, pero con estos datos no justifica su complejidad.

La red neuronal ganó claramente en un solo módulo. En los otros dos, la comparación cuidadosa con las referencias y la revisión de los datos mostraron que su aporte es limitado o nulo con los datos disponibles.

## 2. Fundamentación matemática común

Esta sección define las piezas que comparten los tres módulos. La fundamentación propia de cada uno (LSTM y pérdida cuantílica, convoluciones y Grad-CAM, embeddings y pérdidas de ranking) está en su sección.

### 2.1 Neurona artificial

Una neurona recibe un vector $$\mathbf x \in \mathbb R^d$$, calcula una combinación lineal con pesos $$\mathbf w$$ y sesgo $$b$$ y le aplica una función de activación no lineal $$\varphi$$ (McCulloch y Pitts, 1943; Goodfellow et al., 2016):

$$
z = \mathbf w^\top \mathbf x + b, \qquad a = \varphi(z).
$$

Una capa densa apila $$m$$ neuronas, $$\mathbf a = \varphi(W\mathbf x + \mathbf b)$$ con $$W \in \mathbb R^{m\times d}$$, y una red de $$L$$ capas compone $$\mathbf a^{(\ell)} = \varphi^{(\ell)}\!\left(W^{(\ell)}\mathbf a^{(\ell-1)} + \mathbf b^{(\ell)}\right)$$, con $$\mathbf a^{(0)} = \mathbf x$$. Sin la no linealidad, la composición sería otra función lineal y la profundidad no aportaría nada.

### 2.2 Funciones de activación utilizadas

| Función | Definición | Derivada | Dónde se usa |
|---|---|---|---|
| ReLU (Nair y Hinton, 2010) | $$\max(0, z)$$ | $$\mathbb 1[z>0]$$ | capas ocultas de los tres módulos |
| Sigmoide | $$\sigma(z) = \frac{1}{1+e^{-z}}$$ | $$\sigma(z)(1-\sigma(z))$$ | puertas de LSTM/GRU (M1), probabilidad de interacción en la pérdida BCE (M3) |
| Tangente hiperbólica | $$\tanh(z) = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$$ | $$1-\tanh^2(z)$$ | estado candidato de LSTM/GRU (M1) |
| Softplus | $$\log(1+e^{z})$$ | $$\sigma(z)$$ | garantizar que el P90 quede por encima de la media (M1) |
| Softmax | $$\operatorname{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$ | $$p_k(\mathbb 1[k=j]-p_j)$$ | probabilidades de las cinco clases (M2) |

ReLU es la opción por defecto en las capas ocultas porque su derivada no se satura para $$z>0$$ y el gradiente no se desvanece al apilar capas. La sigmoide y la tangente hiperbólica sí se saturan, por eso se reservan para salidas acotadas y puertas.

### 2.3 Retropropagación

El entrenamiento minimiza una pérdida promedio $$\mathcal L(\theta) = \frac1N\sum_i \ell\big(f_\theta(\mathbf x_i), y_i\big)$$. La retropropagación (Rumelhart et al., 1986) aplica la regla de la cadena desde la salida hacia atrás. Con $$\mathbf z^{(\ell)} = W^{(\ell)}\mathbf a^{(\ell-1)} + \mathbf b^{(\ell)}$$ y el error de la capa $$\boldsymbol\delta^{(\ell)} = \partial \ell / \partial \mathbf z^{(\ell)}$$:

$$
\boldsymbol\delta^{(L)} = \nabla_{\mathbf a^{(L)}}\ell \odot \varphi^{(L)\prime}(\mathbf z^{(L)}), \qquad
\boldsymbol\delta^{(\ell)} = \left(W^{(\ell+1)\top}\boldsymbol\delta^{(\ell+1)}\right) \odot \varphi^{(\ell)\prime}(\mathbf z^{(\ell)}),
$$

$$
\frac{\partial \ell}{\partial W^{(\ell)}} = \boldsymbol\delta^{(\ell)}\,\mathbf a^{(\ell-1)\top}, \qquad \frac{\partial \ell}{\partial \mathbf b^{(\ell)}} = \boldsymbol\delta^{(\ell)}.
$$

Una pasada hacia adelante guarda las activaciones y una hacia atrás calcula todos los gradientes con un costo del mismo orden. En las redes recurrentes del módulo 1 la misma regla se aplica a la red desplegada en el tiempo (retropropagación a través del tiempo). PyTorch calcula estos gradientes con diferenciación automática. El gradiente se estima en minilotes $$\mathcal B$$: $$\mathbf g_t = \frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}\nabla_\theta \ell_i$$.

### 2.4 Optimizadores

**Adam** (Kingma y Ba, 2015), usado en los módulos 1 y 3, lleva promedios móviles del gradiente y de su cuadrado, corrige su sesgo inicial y escala el paso por parámetro:

$$
\begin{aligned}
\mathbf m_t &= \beta_1 \mathbf m_{t-1} + (1-\beta_1)\,\mathbf g_t, & \mathbf v_t &= \beta_2 \mathbf v_{t-1} + (1-\beta_2)\,\mathbf g_t^2,\\
\hat{\mathbf m}_t &= \frac{\mathbf m_t}{1-\beta_1^t}, & \hat{\mathbf v}_t &= \frac{\mathbf v_t}{1-\beta_2^t},\\
\theta_t &= \theta_{t-1} - \eta\,\frac{\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t}+\epsilon}, & &(\beta_1,\beta_2,\epsilon) = (0{,}9;\ 0{,}999;\ 10^{-8}).
\end{aligned}
$$

En Adam el decaimiento de pesos se suma al gradiente, $$\mathbf g_t \leftarrow \mathbf g_t + \lambda\theta_{t-1}$$, y por eso queda escalado por $$1/\sqrt{\hat{\mathbf v}_t}$$.

**AdamW** (Loshchilov y Hutter, 2019), una de las opciones de la búsqueda del módulo 2, desacopla el decaimiento y lo aplica directamente a los pesos:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t}+\epsilon} + \lambda\,\theta_{t-1}\right).
$$

**SGD con momento de Nesterov** (Sutskever et al., 2013), la otra opción del módulo 2 ($$\mu = 0{,}9$$):

$$
\mathbf b_t = \mu\,\mathbf b_{t-1} + \mathbf g_t + \lambda\theta_{t-1}, \qquad \theta_t = \theta_{t-1} - \eta\left(\mathbf g_t + \lambda\theta_{t-1} + \mu\,\mathbf b_t\right).
$$

### 2.5 Regularización

- **Decaimiento de pesos (L2).** Penaliza pesos grandes: $$\mathcal L_\lambda(\theta) = \mathcal L(\theta) + \frac{\lambda}{2}\lVert\theta\rVert_2^2$$, cuyo gradiente añade $$\lambda\theta$$ (Goodfellow et al., 2016). Se usa en los tres módulos, con $$\lambda$$ elegido en la búsqueda.
- **Dropout** (Srivastava et al., 2014). En entrenamiento cada activación se anula con probabilidad $$p$$ y las restantes se reescalan: $$\tilde{\mathbf a} = \frac{\mathbf r \odot \mathbf a}{1-p}$$, $$r_j \sim \operatorname{Bernoulli}(1-p)$$. En evaluación se usa la red completa. El reescalado mantiene $$\mathbb E[\tilde{\mathbf a}] = \mathbf a$$. El módulo 3 usa además una variante que oculta el identificador del usuario o del destino con probabilidad 0,3, para que la red aprenda a recomendar también desde las variables de contenido (arranque en frío).
- **Parada temprana** (Prechelt, 1998). Se evalúa la pérdida de validación al final de cada época. Si no mejora durante $$P$$ épocas seguidas (la paciencia), el entrenamiento se detiene y se restauran los pesos de la mejor época: $$\theta^\star = \theta_{e^\star}$$, $$e^\star = \arg\min_e \mathcal L_{val}(\theta_e)$$. Las curvas de aprendizaje de cada módulo marcan dónde actuó.
- **Normalización por lotes** (Ioffe y Szegedy, 2015), en la red convolucional del módulo 2: $$\hat x = \frac{x-\mu_{\mathcal B}}{\sqrt{\sigma^2_{\mathcal B}+\epsilon}}$$, $$y = \gamma\hat x + \beta$$. Estabiliza el entrenamiento, y el ruido de las estadísticas de cada lote actúa como regularizador leve.
- **Aumento de datos** (módulo 2). Rotaciones, traslaciones, cambios de escala, brillo, contraste y saturación, conversión a gris y borrado aleatorio, con cuatro niveles de intensidad que entran en la búsqueda. Amplía el conjunto con variaciones que no cambian la clase.

## 3. Módulo 1: pronóstico de demanda y planeación de la operación

### 3.1 Caso de uso

El pronóstico lo usa el **jefe de programación de la operación** de la empresa. Una vez al mes arma el plan de los 30 días siguientes: cuántos despachos programar en cada ruta y día, cuántos vehículos asignar (propios, arrendados o por convenio) y cuántos conductores turnar. Hay que decidirlo con un mes de anticipación porque los arriendos, los convenios con otras empresas y los turnos de los conductores se pactan con ese plazo.

En el momento de decidir (día $$t$$) se conoce la demanda observada **hasta $$t$$** y el **calendario** de los 30 días siguientes (festivos, puentes, Semana Santa, temporadas escolares), que es público con años de antelación. Ninguna variable del modelo usa información posterior a $$t$$: no hay clima, ni eventos no programados, ni la demanda de días futuros de otras rutas.

Un pronóstico corto deja pasajeros en la terminal y un pronóstico largo deja vehículos y conductores ociosos. Por eso, además del pronóstico puntual, se estima un cuantil alto (P90) para dimensionar con margen (sección 3.9).

### 3.2 Datos

Se usa el conjunto *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*, publicado por la Superintendencia de Transporte (2021) en datos.gov.co. Cada registro es un grupo de despachos reportado por una terminal de transporte: terminal, municipio de origen y de destino (códigos DIVIPOLA), fecha y hora, clase de vehículo, nivel de servicio, tipo de despacho, número de despachos y número de pasajeros. En total son **10 variables**. La Tabla 1 resume el tamaño y el periodo del conjunto.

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

**Imputación.** Los huecos cortos, de hasta 14 días seguidos (`max_hueco_imputable`), y los atípicos se imputan con el valor del mismo día de la semana anterior, o de la siguiente si falta. Los huecos largos (2024 y diciembre de 2025) **no se imputan**: inventar meses de demanda sería peor que no usarlos. Esos días quedan en NaN, y cualquier ventana de entrenamiento o evaluación cuya historia los toque se descarta. Si el hueco cae en los días a pronosticar, esos días no aportan a la pérdida ni a las métricas. La Figura 2 muestra las series resultantes por ruta.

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

**Resultados de la búsqueda.** Las 20 configuraciones tomaron **5,4 minutos** en CPU (Figura 7). La mejor de todas es una GRU, y entre las seis mejores hay cinco recurrentes. La ventana de 28 días aparece en las tres primeras. Las configuraciones con tasa de aprendizaje 3·10⁻³ y dropout 0,3 quedan entre las peores. La Tabla 5 resume la configuración final de cada familia.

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

**Resultados.** Se evaluaron 65 pares (ruta, origen): 5 rutas y 13 orígenes, de los 17 del periodo de prueba, que no tienen la historia dentro del hueco de diciembre. Para las redes, el pronóstico de la tabla es el promedio de las 30 semillas. La Figura 9 muestra esa variabilidad entre semillas. El error por horizonte está en la Figura 10. La Figura 11 compara el pronóstico con la demanda real por ruta. Las métricas agregadas están en la Tabla 6. La Tabla 7 muestra la variabilidad de las redes entre las 30 semillas. La Tabla 8 muestra el MAE por bloque de horizonte.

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

**Capacidad por clase.** El Decreto 1079 de 2015 agrupa los vehículos de pasajeros por carretera según su capacidad: grupo A de 4 a 9 pasajeros, B de 10 a 19, C de 20 a 39 y D de más de 40 (Ministerio de Transporte, 2015, art. 2.2.1.1.9.3). La fuente de datos no dice cuántas sillas tiene cada vehículo despachado, así que se usan los valores frontera de esos grupos: 19 sillas para la buseta (el máximo del grupo B) y 40 para el bus (el límite del grupo D). Para un bus el supuesto es conservador: con más sillas, la flota real necesaria es menor. En la aplicación web la clase de vehículo se puede cambiar.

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

**3. ¿Pronóstico puntual o cuantil alto?** En el periodo de prueba: La Tabla 9 resume la comparación.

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

### 4.1 Caso de uso

La alerta la recibe **el conductor**, en la cabina y en el momento: una señal sonora o luminosa cuando la cámara lo ve escribiendo o hablando por teléfono, o haciendo otra actividad que le quita las manos o la vista de la vía. La acción esperada es inmediata: soltar el teléfono y volver a la conducción. Las alertas repetidas se registran y llegan, agregadas por turno, al **coordinador de seguridad vial** de la empresa, que decide si hay que hacer capacitación o seguimiento.

El vehículo impone tres restricciones:

- **Cámara**: una sola cámara fija en la cabina, con un ángulo que no cambia y que debe ver al conductor de perfil o de frente, con luz de día y de noche.
- **Cómputo**: un dispositivo embebido en el vehículo, sin GPU de escritorio, de modo que el número de parámetros y el tiempo por imagen importan (sección 4.8).
- **Latencia**: la alerta solo sirve si llega mientras ocurre la distracción, es decir, en menos de un segundo.

Los dos errores tienen costos distintos. Una alerta que no se dispara deja pasar un riesgo; una que se dispara sin motivo hace que el conductor deje de prestarle atención. Por eso la decisión final no es la clase más probable sino un umbral sobre la probabilidad de distracción (sección 4.10).

### 4.2 Datos

Se usa el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), descrito en Afridi et al. (2025). Según el artículo, las imágenes se tomaron con celulares en carros particulares y buses en Dhaka (Bangladesh) en octubre de 2024, y se etiquetaron en cinco clases: conducción segura, giro, escribir en el teléfono, hablar por teléfono y otras actividades (beber, dormir, hablar con pasajeros de atrás).

**Aumento de datos según el artículo.** Afridi et al. (2025) dicen dos cosas que no encajan. En la sección 3.3 afirman que el aumento se aplicó *en línea* durante su entrenamiento (rotación de hasta 15°, volteo horizontal, ajuste de brillo y recorte aleatorio), lo que no deja imágenes aumentadas en el conjunto. Más adelante dicen que las imágenes "extendidas" (rotadas, volteadas, ampliadas, con otro brillo o recortadas) "se guardaron en la misma carpeta que su clase original", sin decir cuántas son. El artículo tampoco aclara si los 7 286 archivos publicados incluyen esas versiones. Por eso no confiamos en la descripción y buscamos las copias en los datos: no hay duplicados exactos, pero sí muchas imágenes casi iguales, y la partición agrupa cualquier par de ese tipo (sección 4.4), sea un cuadro vecino de un video o una versión aumentada de la misma foto. El artículo además da 178 conductores, 400 × 600 píxeles y dos celulares, cifras que no corresponden a las imágenes publicadas.

El archivo publicado trae **7 286 imágenes**; 10 están corruptas (llenas de ceros) y se descartan, así que quedan **7 276** (Tabla 10).

<p class="tabla-titulo">Tabla 10. Imágenes por clase y origen.</p>

| Clase | Imágenes | % | De State Farm | De otro origen |
|---|---|---|---|---|
| Conducción segura | 1 679 | 23,1 | 1 531 | 148 |
| Giro | 1 339 | 18,4 | 1 187 | 152 |
| Escribir en el teléfono | 1 561 | 21,5 | 1 505 | 56 |
| Hablar por teléfono | 1 513 | 20,8 | 1 434 | 79 |
| Otras actividades | 1 184 | 16,3 | 972 | 212 |
| **Total** | **7 276** | 100 | **6 629** | **647** |

*Fuente: elaboración propia (notebooks 01 y 02, `results/origen_statefarm.csv`).*

**Resolución: el conjunto no es lo que dice ser.** El artículo afirma que todas las imágenes miden 400×600. Ninguna mide eso: **6 629 (91,1 %) miden 640×480**, 183 miden 683×384, 182 miden 3072×4096, 135 miden 2460×3280, 80 miden 4096×3072, 32 miden 4032×3024 y el resto tiene tamaños sueltos. Las de 640×480 tienen nombres `img_NNNNN.jpg`, el formato del concurso *State Farm Distracted Driver Detection* (State Farm, 2016). Al cruzar los nombres con el listado del concurso (`driver_imgs_list.csv`, 26 conductores, 10 clases c0–c9), **las 6 629 coinciden**, y cada clase del conjunto corresponde exactamente a clases de State Farm (Tabla 11):

<p class="tabla-titulo">Tabla 11. Correspondencia entre las clases del conjunto y las de State Farm.</p>

| Clase del conjunto | Clases de State Farm |
|---|---|
| Conducción segura | c0 conducción segura (1 531) |
| Giro | c7 alcanzar algo atrás (1 187) |
| Escribir en el teléfono | c1 escribir con la derecha (751), c3 con la izquierda (754) |
| Hablar por teléfono | c2 hablar con la derecha (743), c4 con la izquierda (691) |
| Otras actividades | c5 manipular el radio (211), c6 beber (195), c8 peinarse o maquillarse (275), c9 hablar con el pasajero (291) |

*Fuente: elaboración propia (notebook 01, `results/origen_statefarm.csv`).*

Hay dos consecuencias. Primera, **«giro» mezcla dos comportamientos**: en State Farm es «alcanzar algo atrás» (el conductor se voltea hacia el asiento trasero), mientras que las 152 imágenes de otro origen muestran a alguien girando el volante (Figura 14). Segunda, la mayoría de las imágenes son de **26 conductores en Estados Unidos, en el mismo carro y con la misma cámara fija**, no de buses en Bangladesh. Solo 647 imágenes (8,9 %) son de otro origen.

Todas las imágenes se reducen a **224×168** (4:3, como el 91 % del conjunto) sin deformarlas: se escalan para que quepan y se rellena con gris. Por eso las fotos verticales de otro origen aparecen con franjas grises a los lados (Figura 14).

<figure>
<img src="{{ '/assets/figuras/m2/ejemplos_por_clase.png' | relative_url }}" alt="Cinco imágenes por clase: tres de State Farm y dos de otro origen">
<figcaption>Figura 14. Ejemplos por clase: tres imágenes de State Farm (cámara fija en un carro, conductor de perfil) y dos de otro origen (carros y buses, cámara de frente, a veces vertical con relleno gris). En «giro», las de State Farm muestran al conductor volteándose hacia atrás y las de otro origen, girando el volante. Fuente: elaboración propia con imágenes de Afridi et al. (2024).</figcaption>
</figure>

### 4.3 Análisis descriptivo e hipótesis

**Balance.** La clase mayor (conducción segura, 1 679) tiene 1,4 veces la menor (otras actividades, 1 184). Es un desbalance leve que no exige reponderar la pérdida, pero se reporta el F1 macro junto con la exactitud para que la clase pequeña pese igual.

**Iluminación.** Se midió el brillo medio (luminancia, 0–255) y el contraste (desviación estándar) de cada imagen. La diferencia está entre orígenes, no entre clases (Figura 15): las de State Farm tienen brillo mediano entre 90 y 94 y contraste entre 78 y 80; las de otro origen, brillo entre 117 y 124 y contraste entre 43 y 46. Dentro de cada origen, las cinco clases se parecen, así que la iluminación no delata la clase, pero sí el origen.

<figure>
<img src="{{ '/assets/figuras/m2/iluminacion.png' | relative_url }}" alt="Histogramas de brillo medio y contraste por origen de la imagen">
<figcaption>Figura 15. Distribución del brillo medio y del contraste de las imágenes procesadas, según su origen. Fuente: elaboración propia.</figcaption>
</figure>

**Ángulo y tipo de vehículo.** State Farm usa una sola cámara fija en el parante derecho de un carro, con el conductor a la izquierda y de perfil. Las imágenes de otro origen son de buses y carros, con la cámara de frente o desde atrás, volante a la derecha en varios casos y fotos verticales (Figura 16). Es la variabilidad que vería una flota real, pero representa menos del 9 % del conjunto.

<figure>
<img src="{{ '/assets/figuras/m2/otro_origen.png' | relative_url }}" alt="Doce imágenes de otro origen con su clase">
<figcaption>Figura 16. Doce imágenes al azar que no provienen de State Farm, con su clase. Fuente: elaboración propia con imágenes de Afridi et al. (2024).</figcaption>
</figure>

**Duplicados.** No hay duplicados exactos (ningún sha1 repetido), pero **1 417 imágenes comparten su hash perceptual** (dHash de 64 bits) con otra, y **6 303 de 7 276 tienen un vecino con similitud coseno ≥ 0,96** entre sus características de ResNet18 preentrenada. La razón es que State Farm extrajo cuadros de video: casi cada imagen tiene una gemela del mismo conductor tomada una fracción de segundo antes o después. Si una gemela cae en entrenamiento y la otra en prueba, el modelo se evalúa sobre algo que ya vio.

**Hipótesis.** Antes de entrenar formulamos cinco:

| | Hipótesis |
|---|---|
| H1 | Escribir y hablar por teléfono se confundirán entre sí: las dos tienen el teléfono en la mano y difieren en si está en la oreja o frente al pecho. |
| H2 | «Otras actividades» será la clase más difícil: mezcla cuatro comportamientos (radio, beber, peinarse, hablar con el pasajero) que se parecen a conducir seguro o a hablar por teléfono. |
| H3 | «Giro» será fácil en State Farm, porque ahí es alcanzar algo atrás, una postura muy distinta, y difícil en las de otro origen, donde es girar el volante y se parece a conducir seguro. |
| H4 | El modelo rendirá peor en las imágenes de otro origen, que son pocas y de otra cámara. |
| H5 | La red preentrenada superará a la red desde cero: con 26 conductores, una red desde cero tiende a memorizar a las personas y el fondo. |

La sección 4.9 dice cuáles se confirmaron.

### 4.4 Partición sin fuga de información

**Método.** La unidad que no puede partirse es el **grupo de imágenes casi iguales**, no la imagen. Los grupos se arman así (`m2lib.grupos_particion`):

1. Todas las imágenes de un mismo conductor de State Farm forman un grupo. Así el modelo se evalúa en **conductores que nunca vio**, que es lo que pasaría en una flota nueva.
2. Se unen, por componentes conexas, todos los pares casi iguales del conjunto completo: similitud coseno ≥ 0,96 entre las características de ResNet18 congelada, o dHash con 4 bits distintos o menos. Esto alcanza también a las imágenes de otro origen, que no tienen conductor identificado.

El umbral de 0,96 sale de los datos (Figura 17): la similitud con el vecino más parecido **del mismo conductor** tiene mediana 0,98, y la similitud con el vecino más parecido **de otro conductor** nunca pasa de 0,952. El umbral queda entre las dos distribuciones.

<figure>
<img src="{{ '/assets/figuras/m2/similitud_vecinos.png' | relative_url }}" alt="Histogramas de la similitud coseno con el vecino más parecido del mismo conductor y de otro conductor, con el umbral 0,96">
<figcaption>Figura 17. Similitud coseno entre características de ResNet18 de cada imagen de State Farm y su vecino más parecido del mismo conductor (azul) o de otro conductor (naranja). La línea punteada es el umbral de 0,96. Fuente: elaboración propia.</figcaption>
</figure>

Resultan **392 grupos** (44 567 pares unidos por hash y 43 523 por coseno). Luego `StratifiedGroupKFold` reparte los grupos completos en entrenamiento (70 %), validación (15 %) y prueba (15 %), manteniendo la proporción de clases. La validación quedó con los conductores p002, p012, p015 y p016, y la prueba con p042, p047, p051 y p056 (Tabla 12, Figura 18).

<p class="tabla-titulo">Tabla 12. Imágenes por clase y partición.</p>

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| Conducción segura | 1 182 | 236 | 261 | 1 679 |
| Giro | 961 | 189 | 189 | 1 339 |
| Escribir en el teléfono | 1 113 | 231 | 217 | 1 561 |
| Hablar por teléfono | 1 058 | 245 | 210 | 1 513 |
| Otras actividades | 846 | 169 | 169 | 1 184 |
| **Total** | **5 160** | **1 070** | **1 046** | **7 276** |

*Fuente: elaboración propia (notebook 01, `data/processed/particion.csv`).*

<figure>
<img src="{{ '/assets/figuras/m2/imagenes_por_clase_particion.png' | relative_url }}" alt="Barras horizontales con el número de imágenes por clase en entrenamiento, validación y prueba">
<figcaption>Figura 18. Distribución de imágenes por clase y por partición. Fuente: elaboración propia.</figcaption>
</figure>

De las 1 046 imágenes de prueba, 960 son de los cuatro conductores de State Farm y 86 son de otro origen.

**Verificación.** Para cada par de particiones se contaron los pares de imágenes que superan cualquiera de los dos umbrales. Son **cero** en los tres casos (Tabla 13). La similitud máxima entre particiones queda por debajo de 0,96 y la distancia de Hamming mínima por encima de 4 bits.

<p class="tabla-titulo">Tabla 13. Verificación de fuga entre particiones.</p>

| Particiones | Pares coseno ≥ 0,96 | Pares dHash ≤ 4 bits | Coseno máximo | Hamming mínimo | Mediana del coseno con el vecino más cercano |
|---|---|---|---|---|---|
| Entrenamiento / validación | 0 | 0 | 0,9589 | 5 | 0,906 |
| Entrenamiento / prueba | 0 | 0 | 0,9597 | 5 | 0,909 |
| Validación / prueba | 0 | 0 | 0,9526 | 6 | 0,885 |

*Fuente: elaboración propia (notebook 01, `results/verificacion_fuga.csv`).*

Todos los modelos usan estas mismas particiones y el mismo preprocesamiento (imágenes de 224×168 normalizadas con la media y desviación de ImageNet).

### 4.5 Modelo de referencia

Regresión logística multinomial sobre las **512 características** de ResNet18 (He et al., 2016) preentrenada en ImageNet (Deng et al., 2009) y **congelada**: la salida del promedio global, sin la capa final. Las características se estandarizan, y la regresión estima

$$
P(y = k \mid \mathbf x) = \operatorname{softmax}(W\mathbf x + \mathbf b)_k = \frac{e^{\mathbf w_k^\top \mathbf x + b_k}}{\sum_{j=1}^{5} e^{\mathbf w_j^\top \mathbf x + b_j}},
$$

con penalización L2 de peso $$1/C$$. Se probaron **4 valores de C** (0,01, 0,1, 1 y 10) y se eligió por pérdida logarítmica en validación: **C = 0,01**, la regularización más fuerte (pérdida 1,089, exactitud 0,561 en validación). Con menos regularización la pérdida de validación sube hasta 5,30: con 512 características y 5 160 imágenes, la regresión memoriza a los conductores de entrenamiento.

Tiene **2 565 parámetros** (512 × 5 pesos + 5 interceptos) y todo el ajuste tomó **37 s**. Es determinista: con las mismas características y particiones, cualquier semilla da el mismo modelo, así que su desviación entre semillas es 0.

### 4.6 Redes neuronales

**Convolución, pooling y normalización por lotes.** Una capa convolucional con $$C_{in}$$ canales de entrada aplica $$C_{out}$$ filtros de $$3\times 3$$:

$$
z_{c,i,j} = b_c + \sum_{c'=1}^{C_{in}} \sum_{u=-1}^{1}\sum_{v=-1}^{1} K_{c,c',u,v}\; x_{c',\,i+u,\,j+v}.
$$

El mismo filtro se aplica en toda la imagen, así que el número de parámetros no depende del tamaño de la imagen y un patrón (una mano, un teléfono) se detecta donde aparezca. El *max pooling* de $$2\times2$$ reduce a la mitad cada dimensión, $$p_{c,i,j} = \max_{u,v\in\{0,1\}} z_{c,2i+u,2j+v}$$, y da algo de tolerancia a desplazamientos pequeños. La normalización por lotes (Ioffe y Szegedy, 2015) estandariza cada canal con la media $$\mu_B$$ y la varianza $$\sigma_B^2$$ del lote y luego reescala con parámetros aprendidos:

$$
\hat z = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}},\qquad \text{BN}(z) = \gamma\,\hat z + \beta .
$$

En evaluación se usan las medias móviles acumuladas en el entrenamiento. Estabiliza la escala de las activaciones y permite tasas de aprendizaje más altas.

**(a) Red desde cero.** Bloques de [conv 3×3 → BN → ReLU] × 2 seguidos de max pooling 2×2; al final, promedio global, dropout y una capa lineal a 5 clases (`m2lib.red_desde_cero`). La búsqueda eligió cinco bloques con 32, 64, 128, 256 y 256 filtros:

```
imagen 3×168×224
 └► bloque 1: [conv3×3 32 → BN → ReLU]×2 → maxpool → 32×84×112
 └► bloque 2: [conv3×3 64 → BN → ReLU]×2 → maxpool → 64×42×56
 └► bloque 3: [conv3×3 128 → BN → ReLU]×2 → maxpool → 128×21×28
 └► bloque 4: [conv3×3 256 → BN → ReLU]×2 → maxpool → 256×10×14
 └► bloque 5: [conv3×3 256 → BN → ReLU]×2 → maxpool → 256×5×7
 └► promedio global → 256 → lineal → 5 (softmax)
parámetros entrenables: 2 355 173
```

**(b) Red preentrenada con ajuste fino.** Se toma una red entrenada en ImageNet, se reemplaza su última capa por [dropout → lineal a 5 clases] y se sigue entrenando. Si $$\theta_0$$ son los pesos de ImageNet, el ajuste fino resuelve

$$
\theta^\ast = \arg\min_{\theta}\ \mathcal L(\theta;\ \mathcal D_{\text{ent}}),\qquad \theta^{(0)} = (\theta_0^{\text{cuerpo}},\ \theta^{\text{cabeza}}_{\text{aleatoria}}),
$$

y se puede restringir qué parte de $$\theta$$ se actualiza: solo la cabeza (equivale a la referencia, pero entrenada por gradiente y con aumento de datos), la cabeza y el último bloque, o toda la red. Empezar en $$\theta_0$$ en lugar de pesos aleatorios aporta filtros que ya detectan bordes, texturas y partes de objetos, aprendidos con más de un millón de imágenes. La búsqueda consideró ResNet18 (He et al., 2016), MobileNetV3-Small (Howard et al., 2019) y EfficientNet-B0 (Tan y Le, 2019), y eligió **ResNet18 con toda la red descongelada**:

```
imagen 3×168×224
 └► conv 7×7/2 → BN → ReLU → maxpool → 64×42×56
 └► layer1 (2 bloques residuales, 64)  → 64×42×56
 └► layer2 (2 bloques residuales, 128) → 128×21×28
 └► layer3 (2 bloques residuales, 256) → 256×11×14
 └► layer4 (2 bloques residuales, 512) → 512×6×7      ← capa de Grad-CAM
 └► promedio global → 512 → dropout (0) → lineal → 5 (softmax)
parámetros entrenables: 11 179 077
```

Cada bloque residual calcula $$\mathbf h = \operatorname{ReLU}\bigl(F(\mathbf x) + \mathbf x\bigr)$$, con $$F$$ dos convoluciones 3×3 con BN; la conexión directa deja pasar el gradiente sin atenuarse y es la que permite entrenar redes profundas (He et al., 2016).

**Función de pérdida: entropía cruzada.** Para una imagen con clase $$y$$ y puntuaciones $$\mathbf z$$ de la última capa, la red produce $$p_k = e^{z_k}/\sum_j e^{z_j}$$. Si la etiqueta sigue una distribución categórica (multinomial con un ensayo) con probabilidades $$\mathbf p$$, la verosimilitud de $$n$$ imágenes independientes es

$$
L = \prod_{i=1}^{n}\prod_{k=1}^{5} p_{ik}^{\,\mathbb 1[y_i = k]}
\quad\Longrightarrow\quad
-\frac1n\log L = -\frac1n\sum_{i=1}^{n} \log p_{i,y_i} = \mathcal L_{\text{EC}} ,
$$

que es la entropía cruzada. Su gradiente respecto a las puntuaciones es

$$
\frac{\partial \mathcal L_{\text{EC}}}{\partial z_k} = p_k - \mathbb 1[y = k],
$$

de nuevo «lo predicho menos lo observado», como en la pérdida de Poisson del módulo 1. La misma pérdida se usa en la referencia, en las dos redes y para elegir configuraciones.

**Aumento de datos.** Se aplica por lotes en la GPU solo en entrenamiento (`m2lib.aumentar`), con parámetros independientes para cada imagen; la Tabla 14 resume los cuatro niveles:

- **Transformación afín** con relleno gris: rotación $$\alpha$$, escala $$s$$ y traslación $$(t_x, t_y)$$, que mueven cada píxel según
$$
\begin{pmatrix} x' \\ y' \end{pmatrix} = s\begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix} + \begin{pmatrix} t_x \\ t_y \end{pmatrix}.
$$
- **Brillo** $$x \leftarrow x(1+\delta_b)$$, **contraste** $$x \leftarrow \bar x + (x-\bar x)(1+\delta_c)$$ y **saturación** $$x \leftarrow g + (x-g)(1+\delta_s)$$, con $$g$$ la luminancia y $$\delta$$ uniformes en $$[-a, a]$$.
- En el nivel fuerte, además, **escala de grises** con probabilidad 0,10 y **borrado aleatorio** de un rectángulo (entre 10 % y 30 % del lado) con probabilidad 0,25.

No se usa volteo horizontal: el conductor está siempre del mismo lado y voltear crearía escenas que la cámara nunca vería (y convertiría «escribir con la derecha» en «escribir con la izquierda»).

<p class="tabla-titulo">Tabla 14. Niveles de aumento de datos.</p>

| Nivel | Rotación | Traslación | Escala | Brillo / contraste | Saturación | Gris | Borrado |
|---|---|---|---|---|---|---|---|
| ninguno | — | — | — | — | — | — | — |
| suave | ±5° | ±3 % | 0,95–1,05 | ±15 % | — | — | — |
| medio | ±10° | ±6 % | 0,90–1,10 | ±30 % | ±20 % | — | — |
| fuerte | ±15° | ±10 % | 0,85–1,15 | ±40 % | ±30 % | 10 % | 25 % |

*Fuente: elaboración propia (`m2lib.AUMENTOS`).*

**Entrenamiento.** Lotes de 64 imágenes, tasa de aprendizaje con decaimiento coseno (Loshchilov y Hutter, 2017), precisión mixta en GPU y parada temprana sobre la pérdida de validación; al terminar se restauran los pesos de la mejor época. Los dos optimizadores posibles son AdamW (Loshchilov y Hutter, 2019), que aplica el decaimiento de pesos por separado del paso de Adam (Kingma y Ba, 2015), y SGD con momento de Nesterov 0,9 (Sutskever et al., 2013).

### 4.7 Búsqueda de hiperparámetros

Se usa **búsqueda aleatoria** (Bergstra y Bengio, 2012) con **el mismo presupuesto para las dos familias: 16 configuraciones**, cada una con hasta 15 épocas, parada temprana con paciencia 4 y la misma semilla (42). Se elige por la menor entropía cruzada en validación. El espacio de búsqueda está en la Tabla 15.

<p class="tabla-titulo">Tabla 15. Espacio de búsqueda.</p>

| Hiperparámetro | Red desde cero | Preentrenada |
|---|---|---|
| Arquitectura | filtros [16, 32, 64, 128], [32, 64, 128, 256] o [32, 64, 128, 256, 256] | ResNet18, MobileNetV3-Small o EfficientNet-B0 |
| Partes que se entrenan | toda la red | cabeza, cabeza + último bloque, o toda |
| Tasa de aprendizaje | 3·10⁻⁴, 10⁻³, 3·10⁻³ | 10⁻⁴, 3·10⁻⁴, 10⁻³ |
| Decaimiento de pesos | 0, 10⁻⁴, 10⁻³ | 0, 10⁻⁴, 10⁻³ |
| Dropout | 0, 0,2, 0,4 | 0, 0,2, 0,4 |
| Aumento | ninguno, suave, medio, fuerte | ninguno, suave, medio, fuerte |
| Optimizador | AdamW, SGD | AdamW, SGD |

*Fuente: elaboración propia (`config/modulo2.yaml`).*

La rejilla completa tendría 648 combinaciones para la red desde cero y 1 944 para la preentrenada; con la búsqueda aleatoria el presupuesto se reparte sin gastarlo en hiperparámetros que importan poco.

**Resultados.** La búsqueda tomó **9,7 minutos** de GPU para la red desde cero y **4,8 minutos** para la preentrenada (Figura 19); la Tabla 16 muestra las cuatro mejores configuraciones de cada familia.

<figure>
<img src="{{ '/assets/figuras/m2/busqueda_hiperparametros.png' | relative_url }}" alt="Pérdida de validación de las 16 configuraciones de cada familia, en escala logarítmica, con la mejor resaltada">
<figcaption>Figura 19. Búsqueda aleatoria: pérdida de validación (escala logarítmica) de las 16 configuraciones de cada familia. En rojo, la configuración elegida. Fuente: elaboración propia.</figcaption>
</figure>

<p class="tabla-titulo">Tabla 16. Las cuatro mejores configuraciones de cada familia (validación).</p>

| Familia | Config. | Arquitectura | Entrena | Tasa | Decaim. | Dropout | Aumento | Optim. | Pérdida val. | Exactitud val. |
|---|---|---|---|---|---|---|---|---|---|---|
| Desde cero | **13** | 5 bloques | todo | 3·10⁻³ | 0 | 0 | fuerte | SGD | **0,374** | 0,865 |
| Desde cero | 3 | 5 bloques | todo | 3·10⁻⁴ | 10⁻³ | 0,4 | fuerte | AdamW | 0,383 | 0,854 |
| Desde cero | 0 | 5 bloques | todo | 3·10⁻⁴ | 0 | 0,4 | medio | AdamW | 0,400 | 0,845 |
| Desde cero | 11 | 5 bloques | todo | 10⁻³ | 0 | 0,2 | medio | AdamW | 0,438 | 0,847 |
| Preentrenada | **14** | ResNet18 | todo | 10⁻³ | 10⁻⁴ | 0 | fuerte | SGD | **0,282** | 0,907 |
| Preentrenada | 10 | ResNet18 | último bloque | 3·10⁻⁴ | 0 | 0,4 | medio | AdamW | 0,431 | 0,857 |
| Preentrenada | 11 | EfficientNet-B0 | todo | 10⁻⁴ | 10⁻³ | 0,4 | suave | AdamW | 0,441 | 0,817 |
| Preentrenada | 3 | EfficientNet-B0 | todo | 10⁻³ | 10⁻³ | 0,2 | suave | SGD | 0,643 | 0,735 |

*Fuente: elaboración propia (notebook 04, `results/busqueda_cnn.csv` y `results/busqueda_transfer.csv`).*

Lectura:

- **El aumento de datos y la capacidad mandan.** En la red desde cero, las cuatro mejores son las de cinco bloques y usan aumento medio o fuerte; las de cuatro bloques con 16 filtros iniciales quedan entre las peores (pérdida entre 0,69 y 1,71). La mejor de cinco bloques sin aumento queda en 0,867.
- **Entrenar solo la cabeza no alcanza.** Las siete preentrenadas que solo ajustan la cabeza quedan con pérdida de validación entre 1,24 y 1,50, peor que la referencia (1,089). Las dos mejores descongelan toda la red o el último bloque: las características de ImageNet hay que adaptarlas a este dominio.
- Las dos configuraciones ganadoras coinciden en **aumento fuerte y SGD**.

### 4.8 Treinta semillas y complejidad

Cada red final se entrenó con las **semillas 42 a 71**, hasta 30 épocas y parada temprana con paciencia 5. La semilla cambia la inicialización de la cabeza (o de toda la red), el orden de los lotes y el aumento de datos; la partición es siempre la misma. Se guarda el modelo de la semilla con **menor pérdida de validación**: la 63 para la red desde cero y la 53 para la preentrenada. Elegir por validación, y no por prueba, evita escoger la semilla que tuvo suerte en prueba.

<p class="tabla-titulo">Tabla 17. Métricas en prueba de las 30 semillas.</p>

| Modelo | Exactitud media (desv.) | Exactitud mejor / peor | F1 macro media (desv.) | F1 macro mejor / peor |
|---|---|---|---|---|
| Regresión logística | 0,626 (0) | 0,626 / 0,626 | 0,599 (0) | 0,599 / 0,599 |
| Red desde cero | 0,652 (0,118) | 0,803 / 0,415 | 0,610 (0,132) | 0,782 / 0,334 |
| **Preentrenada + ajuste fino** | **0,873 (0,021)** | 0,905 / 0,811 | **0,864 (0,020)** | 0,897 / 0,810 |

*Fuente: elaboración propia (notebook 05, `results/resumen_semillas.csv`).*

<figure>
<img src="{{ '/assets/figuras/m2/comparacion_semillas.png' | relative_url }}" alt="Diagrama de cajas del F1 macro en prueba de las 30 semillas de cada red, con la regresión logística como línea">
<figcaption>Figura 20. F1 macro en prueba de las 30 semillas de cada red; la línea punteada es la regresión logística, que es determinista. Fuente: elaboración propia.</figcaption>
</figure>

Lectura (Tabla 17, Figura 20):

- **La preentrenada es mejor y mucho más estable.** Su peor semilla (F1 0,810) supera a la mejor semilla de la red desde cero (0,782) y queda 0,21 por encima de la referencia.
- **La red desde cero es una lotería.** Su F1 va de 0,334 a 0,782, con desviación 0,132, seis veces la de la preentrenada. En promedio apenas supera a la referencia (0,610 contra 0,599), y en 11 de las 30 semillas su exactitud en prueba queda por debajo de la de la referencia (0,626).
- La pérdida de validación sirve para elegir la semilla de la red desde cero (correlación −0,74 entre pérdida de validación y exactitud de prueba entre semillas), pero casi no informa en la preentrenada (−0,10), porque sus semillas difieren poco.

**Curvas de aprendizaje.** La Figura 21 muestra la pérdida por época de la semilla guardada de cada red. En la preentrenada las dos curvas bajan juntas: la validación llega a su mínimo (0,228) en la época 12 y la parada temprana corta en la 17. En la red desde cero la pérdida de entrenamiento baja suave, pero la de validación salta entre 0,39 y 3,37 de una época a otra; el mínimo (0,395) llega en la época 24 y la parada en la 29. Esos saltos explican la variabilidad entre semillas: la época donde cae el mínimo de validación depende del azar, y en las semillas malas la parada temprana se dispara antes de que la red se estabilice. En promedio, las 30 semillas de la red desde cero se detienen en la época 11,6 y las de la preentrenada en la 17,1.

<figure>
<img src="{{ '/assets/figuras/m2/curvas_aprendizaje.png' | relative_url }}" alt="Entropía cruzada de entrenamiento y validación por época de la red desde cero (semilla 63) y de la preentrenada (semilla 53)">
<figcaption>Figura 21. Entropía cruzada de entrenamiento y validación por época de la semilla guardada de cada red. La línea punteada negra marca la época cuyos pesos se conservan y la roja, dónde actuó la parada temprana. Fuente: elaboración propia.</figcaption>
</figure>

**Complejidad y cómputo.** La Tabla 18 resume el tamaño de cada modelo y el cómputo gastado.

<p class="tabla-titulo">Tabla 18. Complejidad, presupuesto de búsqueda y cómputo.</p>

| Modelo | Parámetros entrenables | Configuraciones probadas | Búsqueda | 30 semillas | Total |
|---|---|---|---|---|---|
| Regresión logística | 2 565 | 4 | — | — | 0,6 min (CPU) |
| Red desde cero | 2 355 173 | 16 | 9,7 min | 19,7 min | 29,4 min |
| Preentrenada + ajuste fino | 11 179 077 | 16 | 4,8 min | 14,8 min | 19,6 min |

*Fuente: elaboración propia (notebook 05, `results/complejidad.csv`). Minutos de GPU, salvo la regresión. La referencia no incluye la extracción de características de ResNet18, que se hace una vez en el notebook 01.*

La preentrenada tiene 4,7 veces más parámetros que la red desde cero, pero costó menos cómputo: converge en menos épocas por configuración. La comparación con la referencia no es pareja en presupuesto: la regresión probó 4 configuraciones en 37 s y cada red 16 configuraciones más 30 semillas. Aun así, la preentrenada supera a la referencia en todas sus semillas, de modo que la ventaja no se explica por el presupuesto.

<div class="pendiente">Pendiente: diagrama gráfico de la arquitectura de cada red (por ahora, los esquemas de texto de la sección 4.6) y tiempo de inferencia por imagen en un dispositivo embebido.</div>

### 4.9 Evaluación

Todas las métricas son sobre el conjunto de prueba (1 046 imágenes: cuatro conductores de State Farm que el modelo no vio y 86 imágenes de otro origen), con el modelo guardado de cada familia, sin reentrenar (Tabla 19).

**Métricas.** Con $$\text{VP}_k$$, $$\text{FP}_k$$ y $$\text{FN}_k$$ los verdaderos positivos, falsos positivos y falsos negativos de la clase $$k$$:

$$
\text{Precisión}_k = \frac{\text{VP}_k}{\text{VP}_k + \text{FP}_k},\qquad
\text{Sensibilidad}_k = \frac{\text{VP}_k}{\text{VP}_k + \text{FN}_k},\qquad
F1_k = \frac{2\,\text{Precisión}_k\,\text{Sensibilidad}_k}{\text{Precisión}_k + \text{Sensibilidad}_k},
$$

$$
\text{Exactitud} = \frac{1}{n}\sum_{i=1}^{n}\mathbb 1[\hat y_i = y_i],\qquad
F1_{\text{macro}} = \frac{1}{5}\sum_{k=1}^{5} F1_k .
$$

La precisión responde «cuando el modelo dice $$k$$, ¿cuántas veces acierta?» y la sensibilidad «de las imágenes que son $$k$$, ¿cuántas encuentra?». El F1 macro pesa igual a todas las clases, así que una clase pequeña mal clasificada lo baja aunque la exactitud siga alta.

<p class="tabla-titulo">Tabla 19. Métricas en prueba del modelo guardado de cada familia.</p>

| | Regresión logística | Red desde cero (semilla 63) | Preentrenada (semilla 53) |
|---|---|---|---|
| Exactitud | 0,626 | 0,774 | **0,894** |
| F1 macro | 0,599 | 0,726 | **0,883** |
| Entropía cruzada | 1,007 | 0,719 | **0,310** |
| Precisión / sensibilidad: conducción segura | 0,763 / 0,705 | 0,784 / 0,962 | 0,897 / 0,939 |
| Precisión / sensibilidad: giro | 0,579 / 0,947 | 0,619 / 0,963 | 0,844 / 0,974 |
| Precisión / sensibilidad: escribir | 0,496 / 0,544 | 0,906 / 0,802 | 0,939 / 0,922 |
| Precisión / sensibilidad: hablar | 0,729 / 0,614 | 0,861 / 0,795 | 0,951 / 0,929 |
| Precisión / sensibilidad: otras actividades | 0,556 / 0,266 | 0,783 / 0,213 | 0,810 / 0,657 |

*Fuente: elaboración propia (notebook 06, `results/metricas_prueba.csv`).*

El modelo guardado de la red desde cero (exactitud 0,774) está muy por encima de su media entre semillas (0,652): elegir la semilla por validación le ayudó, pero una empresa que la reentrene con otra semilla no tiene garantía de obtener ese resultado. El de la preentrenada (0,894) está cerca de su media (0,873).

<figure>
<img src="{{ '/assets/figuras/m2/matriz_confusion.png' | relative_url }}" alt="Matriz de confusión de la red preentrenada en el conjunto de prueba">
<figcaption>Figura 22. Matriz de confusión de la red preentrenada con ajuste fino (semilla 53) en el conjunto de prueba. Filas: clase real; columnas: clase predicha. Fuente: elaboración propia.</figcaption>
</figure>

**Matriz de confusión** (Figura 22). De los 111 errores de la preentrenada, **58 son de «otras actividades»** (169 imágenes): 26 predichas como conducción segura, 20 como giro, 10 como hablar por teléfono y 2 como escribir. Le siguen «hablar por teléfono» predicha como «otras actividades» (13) y «escribir» predicha como «giro» (10). En cambio, escribir y hablar por teléfono casi no se confunden entre sí (2 imágenes en total).

**Por origen.** El desempeño cae mucho en las imágenes que no son de State Farm (Tabla 20).

<p class="tabla-titulo">Tabla 20. Métricas en prueba según el origen de la imagen.</p>

| Modelo | State Farm (960): exactitud | F1 macro | Otro origen (86): exactitud | F1 macro |
|---|---|---|---|---|
| Regresión logística | 0,650 | 0,609 | 0,360 | 0,290 |
| Red desde cero | 0,815 | 0,747 | 0,326 | 0,292 |
| Preentrenada + ajuste fino | **0,930** | **0,919** | **0,488** | **0,426** |

*Fuente: elaboración propia (notebook 06, `results/metricas_por_origen.csv`).*

En las 86 de otro origen, la preentrenada no acierta ninguna de las 6 de conducción segura (4 las llama giro) y manda 8 de las 23 de escribir a giro. Con 86 imágenes la estimación es poco precisa, pero la caída de 0,93 a 0,49 es demasiado grande para atribuirla al azar.

**Ejemplos bien y mal clasificados.** Se tomaron al azar 10 aciertos y 10 errores de la preentrenada, con su mapa Grad-CAM (sección 4.10, Figuras 23 y 24). Los errores se explican por cuatro causas:

1. **«Otras actividades» es una clase heterogénea.** Beber, peinarse, manipular el radio o hablar con el pasajero ocurren con las manos cerca del volante y la cabeza erguida. Un conductor que habla con el pasajero, en cuadros donde no gira la cabeza, es casi igual a uno que conduce seguro: tres de los diez errores son «otras actividades» predichas como conducción segura (0,43 a 0,80), y otro, una persona con la mano en la cabeza, se predijo como hablar por teléfono (0,67).
2. **Las imágenes de otro origen.** Cinco de los diez errores son fotos de Bangladesh: un conductor que bebe de una botella en un bus se predijo como hablar por teléfono, y dos fotos de conducción segura tomadas de frente se predijeron como giro y otras actividades. El modelo aprendió la geometría de la cámara de State Farm (conductor de perfil, a la izquierda) y no la reconoce cuando cambia el ángulo.
3. **La ambigüedad de «giro».** En State Farm significa voltearse hacia atrás; en las otras fotos, girar el volante. El modelo usa «giro» como cajón para las posturas que no reconoce: 20 de «otras actividades» y 10 de «escribir» terminan ahí.
4. **Errores con baja confianza.** Varios errores tienen probabilidad entre 0,34 y 0,58 para la clase predicha, es decir, el modelo dudaba. Esto se aprovecha en la política de alertas: lo que importa es la probabilidad acumulada de las clases que alertan, no la clase ganadora.

**¿Qué hipótesis se confirmaron?**

- **H1 (escribir y hablar se confunden) se rechaza para la red preentrenada**: solo 2 imágenes se cruzan entre esas dos clases. Sí se cumple en la referencia, que pone 43 de hablar como escribir: las características congeladas de ImageNet no distinguen la posición del teléfono, y el ajuste fino sí aprende esa diferencia.
- **H2 («otras actividades» es la más difícil) se confirma** en los tres modelos: es la de menor sensibilidad (0,266, 0,213 y 0,657).
- **H3 (giro fácil en State Farm y difícil en otro origen) se confirma a medias.** La sensibilidad de giro es la más alta (0,974), y en otro origen la preentrenada acierta 12 de 15. Pero el problema aparece al revés: la clase «giro» atrae imágenes de otras clases, sobre todo de otro origen (23 de las 71 que no son giro terminan ahí).
- **H4 (peor desempeño en otro origen) se confirma**: la exactitud baja de 0,930 a 0,488 en la preentrenada, y algo parecido pasa en los tres modelos.
- **H5 (la preentrenada supera a la red desde cero) se confirma**, en media (F1 0,864 contra 0,610), en variabilidad (0,020 contra 0,132) y en cómputo.

### 4.10 Interpretabilidad

Se usa **Grad-CAM** (Selvaraju et al., 2017), que dice qué regiones de la imagen empujaron la predicción de una clase. Sea $$A^k \in \mathbb R^{u\times v}$$ el mapa de activación del canal $$k$$ de la última capa convolucional (para ResNet18, el último bloque de `layer4`, con 512 canales de 6×7) y $$y^c$$ la puntuación de la clase $$c$$ antes del softmax. El peso de cada canal es el promedio espacial del gradiente,

$$
\alpha_k^c = \frac{1}{uv}\sum_{i=1}^{u}\sum_{j=1}^{v} \frac{\partial y^c}{\partial A^k_{ij}},
\qquad
L^c_{\text{Grad-CAM}} = \operatorname{ReLU}\!\Bigl(\sum_k \alpha_k^c A^k\Bigr),
$$

y el mapa se interpola al tamaño de la imagen y se normaliza a [0, 1]. La ReLU deja solo las regiones que aumentan la puntuación de la clase. Se eligió Grad-CAM porque no requiere modificar ni reentrenar la red, aplica a cualquier arquitectura convolucional y su resolución (6×7 celdas) basta para distinguir conductor, teléfono y fondo (`m2lib.gradcam`).

<figure>
<img src="{{ '/assets/figuras/m2/gradcam_aciertos.png' | relative_url }}" alt="Diez imágenes de prueba bien clasificadas con su mapa Grad-CAM">
<figcaption>Figura 23. Diez imágenes de prueba bien clasificadas por la red preentrenada, con la clase real, la predicha y su probabilidad, y debajo el mapa Grad-CAM (rojo: regiones que más empujan la predicción). Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/figuras/m2/gradcam_errores.png' | relative_url }}" alt="Diez imágenes de prueba mal clasificadas con su mapa Grad-CAM">
<figcaption>Figura 24. Diez imágenes de prueba mal clasificadas por la red preentrenada, con su mapa Grad-CAM. Fuente: elaboración propia.</figcaption>
</figure>

**¿Mira al conductor y al teléfono, o al fondo?** En los aciertos de State Farm (Figura 23), **mira al conductor**: en «hablar por teléfono» el mapa se concentra en la cabeza y la mano junto a la oreja; en «escribir», en las manos con el teléfono frente al pecho; en «conducción segura», en los brazos y las manos sobre el volante; en «giro», en el torso volteado. No se apoya en la ventana ni en el techo.

En las imágenes de otro origen la atención es menos limpia. En el acierto de «escribir» en un bus, el rojo cae sobre la cabina y la ventana más que sobre el teléfono, y en los errores (Figura 24) aparecen mapas sobre el volante o el torso que no explican la clase predicha. Es la misma señal de la Tabla 20: fuera de la cámara de State Farm, el modelo no sabe dónde buscar. Esto **no prueba** que la red use el fondo, pero sí que no se puede asumir que sus decisiones en otra cámara se basan en la conducta del conductor.

### 4.11 Preguntas de negocio

**1. Política de alertas.** Agrupamos así:

- **Sin alerta: conducción segura y giro.** En el uso real, girar el volante es parte de conducir. Voltearse hacia atrás (lo que «giro» es en State Farm) sí es una distracción, pero es breve y no involucra el teléfono; incluirla dispararía alertas en cada maniobra en las imágenes de otro origen, donde «giro» es girar el volante.
- **Con alerta: escribir, hablar por teléfono y otras actividades.** Las dos primeras son la distracción más clara y sostenida; la tercera incluye beber, maquillarse y hablar volteado con el pasajero, que también quitan la vista o las manos.

Con esa agrupación, 596 de las 1 046 imágenes de prueba (57 %) deberían alertar. La regla es

$$
\text{alerta} \iff P(\text{escribir}) + P(\text{hablar}) + P(\text{otras}) \ge u ,
$$

que usa la probabilidad total de distracción, no la clase ganadora: una imagen con 0,4 para hablar y 0,3 para otras actividades sí alerta aunque su clase más probable sea conducción segura.

<p class="tabla-titulo">Tabla 21. Falsas alarmas y distracciones no detectadas por cada 1 000 imágenes de prueba según el umbral (red preentrenada).</p>

| Umbral $$u$$ | Falsas alarmas | No detectadas | Sensibilidad de la alerta | Precisión de la alerta | Costo (5:1) |
|---|---|---|---|---|---|
| 0,10 | 77,4 | 13,4 | 0,977 | 0,878 | 144,4 |
| **0,15** | **57,4** | **16,3** | **0,972** | **0,906** | **138,6** |
| 0,20 | 44,9 | 26,8 | 0,953 | 0,924 | 178,8 |
| 0,30 | 29,6 | 39,2 | 0,931 | 0,947 | 225,6 |
| 0,40 | 22,0 | 43,0 | 0,925 | 0,960 | 237,1 |
| 0,50 | 15,3 | 56,4 | 0,901 | 0,971 | 297,3 |
| 0,60 | 12,4 | 65,0 | 0,886 | 0,976 | 337,5 |
| 0,70 | 6,7 | 72,7 | 0,873 | 0,987 | 370,0 |
| 0,80 | 3,8 | 85,1 | 0,851 | 0,992 | 429,3 |
| 0,90 | 3,8 | 104,2 | 0,817 | 0,992 | 524,9 |

*Fuente: elaboración propia (notebook 06, `results/alertas_umbrales.csv`). Costo por cada 1 000 imágenes = 5 × no detectadas + 1 × falsas alarmas.*

<figure>
<img src="{{ '/assets/figuras/m2/alertas_umbral.png' | relative_url }}" alt="Falsas alarmas y distracciones no detectadas por cada 1 000 imágenes según el umbral">
<figcaption>Figura 25. Falsas alarmas y distracciones no detectadas por cada 1 000 imágenes de prueba según el umbral sobre P(con alerta), para la red preentrenada. La línea punteada marca el umbral de menor costo con la razón 5:1. Fuente: elaboración propia.</figcaption>
</figure>

**¿Qué umbral?** Suponemos que una distracción no detectada cuesta **5 veces** lo que una falsa alarma: la primera puede terminar en un accidente; la segunda cuesta atención del conductor, que se recupera si las falsas alarmas son pocas. Con esa razón, el umbral de menor costo es **$$u = 0{,}15$$**: por cada 1 000 imágenes, **57 falsas alarmas y 16 distracciones no detectadas**, con 97 % de las distracciones detectadas (Tabla 21, Figura 25). El umbral ingenuo de 0,5 reduce las falsas alarmas a 15, pero deja pasar 56 distracciones, y su costo es más del doble.

La elección depende de la razón de costos. Con 1:1 el umbral óptimo sube a 0,40 (22 falsas alarmas y 43 no detectadas); con 2:1 y 5:1 es 0,15; con 10:1 o 20:1 baja a 0,10 (77 falsas alarmas y 13 no detectadas). Si la empresa observa que los conductores ignoran las alertas, la razón real es menor que 5:1 y el umbral debe subir.

Dos advertencias. Primera, estas cifras son por **imagen**, no por evento: una cámara a varios cuadros por segundo puede exigir varias imágenes seguidas sobre el umbral antes de alertar, lo que baja mucho las falsas alarmas sin perder distracciones sostenidas. Segunda, el umbral se eligió sobre el conjunto de prueba; para una implementación debería fijarse en validación o, mejor, con datos de la flota.

<div class="pendiente">Pendiente: el umbral configurado en <code>config/modulo2.yaml</code> (<code>alertas.umbral</code>) sigue en 0,5; si la aplicación lo usa, hay que actualizarlo a 0,15 o justificar por qué se deja en 0,5.</div>

**2. Generalización a una flota colombiana.** Hay buenas razones para esperar que el desempeño caiga:

- **El 91 % de los datos es una sola cámara en un solo carro.** En las imágenes de otro origen, que ya son de otros vehículos y ángulos, la exactitud baja de 0,93 a 0,49 (Tabla 20). Una flota de buses intermunicipales tendría cámaras en otra posición, cabinas más grandes y conductores de frente o de tres cuartos.
- **Iluminación**: los buses operan de noche y en túneles; el conjunto solo tiene imágenes de día. Haría falta una cámara infrarroja, y el modelo no ha visto imágenes así.
- **Volante y dirección**: en Colombia el conductor va a la izquierda, como en State Farm, pero varias imágenes de Bangladesh tienen el volante a la derecha. Esto favorece a la red frente a esas imágenes, no la perjudica.
- **Conductas locales**: el uso de radioteléfonos, el cobro de pasajes por el conductor o hablar con el ayudante no aparecen en las clases y caerían en «otras actividades», la clase más débil.

**Cómo validarlo antes de implementar.** (1) Instalar cámaras en unos pocos vehículos durante algunas semanas **sin alertas activas**, solo grabando. (2) Etiquetar una muestra de esos cuadros con las mismas cinco clases, agrupando por conductor. (3) Medir exactitud, F1 macro y, sobre todo, falsas alarmas y no detectadas por hora de conducción con el umbral elegido. (4) Si cae como en las imágenes de otro origen, ajustar finamente la red con los cuadros de la flota, dejando conductores enteros fuera para la prueba, como se hizo aquí. (5) Solo después, un piloto con alertas activas y seguimiento de cuántas alertas los conductores consideran justificadas.

**3. Medidas preventivas además de la alerta.**

- **El teléfono es la distracción más frecuente y la mejor detectada**: escribir y hablar suman 3 074 imágenes (42 % del conjunto), y el modelo las reconoce con sensibilidad de 0,92 y 0,93. Las medidas más efectivas atacan la causa: soporte fijo y manos libres obligatorio, bloqueo de mensajería con el vehículo en movimiento y una política clara de no contestar llamadas de la empresa mientras se conduce.
- **«Otras actividades» es la clase que el modelo menos detecta** (sensibilidad 0,657). Para beber, comer o hablar con pasajeros, la alerta no basta: conviene programar pausas activas en los despachos largos y separar físicamente al conductor de los pasajeros en los buses.
- **Uso de los registros**: las alertas acumuladas por conductor y turno sirven para capacitación dirigida, no para sanción automática, porque una parte son falsas alarmas.

### 4.12 Limitaciones

- **El conjunto no es lo que dice su descripción.** El 91 % proviene de State Farm (26 conductores en Estados Unidos, un carro, una cámara). Las métricas sobre State Farm (exactitud 0,93) miden la capacidad de generalizar a **conductores nuevos en la misma cabina**, no a otros vehículos.
- **Pocas imágenes de otro origen.** Solo 86 en prueba; sus métricas tienen mucha incertidumbre.
- **«Giro» mezcla dos conductas** con significados opuestos para la alerta (voltearse atrás frente a girar el volante).
- **Imágenes sueltas, no video.** El modelo no usa la duración de la conducta: no distingue una mirada de medio segundo al teléfono de un minuto escribiendo.
- **Sin pruebas en el dispositivo.** No se midió la latencia ni el consumo en un equipo embebido.
- **Umbral elegido en prueba** y con una razón de costos supuesta (5:1), no medida.

### 4.13 Discusión

**¿Qué aportó la red frente a la referencia?** Aquí sí, y mucho, pero solo la preentrenada con ajuste fino. En **métricas**, su F1 macro medio en prueba es 0,864 contra 0,599 de la regresión logística, y la diferencia está en las clases que importan para la alerta: escribir pasa de 0,544 a 0,922 en sensibilidad y otras actividades de 0,266 a 0,657. En **variabilidad**, su desviación entre semillas es 0,020 y su peor semilla supera por 0,21 a la referencia, así que el resultado no depende del azar. La red desde cero, en cambio, aporta poco: en promedio empata con la referencia (0,610) y su desviación (0,132) la hace poco confiable para producción. En **cómputo**, la preentrenada tiene 11,2 millones de parámetros contra 2 565, y costó 19,6 minutos de GPU contra 37 s de CPU; para inferencia en el vehículo, ResNet18 es manejable, pero si el dispositivo es pequeño la búsqueda ya incluía MobileNetV3-Small, cuyas dos configuraciones probadas (solo la cabeza o el último bloque) quedaron con pérdida de validación de 1,31 y 1,50, y merecería una búsqueda propia. En **interpretabilidad**, la regresión sobre características congeladas no dice nada directo sobre la imagen, mientras que Grad-CAM sobre la red muestra que, en la cámara de State Farm, mira al conductor, sus manos y el teléfono. Para el **negocio**, la red permite una alerta que detecta el 97 % de las distracciones con 57 falsas alarmas por cada 1 000 imágenes, algo que la referencia no logra con ningún umbral útil. Pero ese resultado es válido para la cámara con que se entrenó: antes de comprar equipos hay que validar con imágenes de la flota.

Aprendizajes:

1. **Verificar el origen de los datos.** Cruzar resoluciones y nombres de archivo tomó minutos y mostró que el 91 % del conjunto era State Farm, no Bangladesh. Eso cambió la partición, la interpretación de «giro» y las conclusiones sobre generalización.
2. **La partición se hace por grupos, no por imagen.** 6 303 de 7 276 imágenes tienen una casi gemela. Una partición aleatoria por imagen habría evaluado al modelo sobre cuadros que ya vio, y la prueba habría medido memoria, no generalización.
3. **El umbral de duplicado sale de los datos.** La distribución de similitudes dentro y entre conductores (Figura 17) dio un umbral justificable en lugar de uno arbitrario.
4. **Con pocos sujetos, preentrenar es casi obligatorio.** Con 26 conductores, la red desde cero aprende algo, pero su resultado depende de la semilla; partir de ImageNet da un modelo mejor y estable.
5. **Entrenar solo la cabeza no basta.** Ajustar solo la última capa quedó peor que la regresión logística; las características de ImageNet hay que adaptarlas al dominio.
6. **Una semilla no basta para comparar.** La mejor semilla de la red desde cero (0,782) haría pensar que compite con la preentrenada; las 30 semillas muestran que no.
7. **La decisión de negocio no es la clase más probable.** Sumar las probabilidades de las clases que alertan y elegir el umbral por costo cambia el resultado: con 0,15 en lugar de 0,5 se detectan 40 distracciones más por cada 1 000 imágenes.

## 5. Módulo 3: recomendación de destinos

### 5.1 Caso de uso

La empresa abre una línea de turismo internacional con destinos en India y quiere sugerirle a cada cliente los destinos que probablemente le interesen. La recomendación se muestra en dos momentos: (1) en la aplicación o la web, cuando el cliente con sesión iniciada abre la sección *Viajes internacionales*, y (2) en el correo de confirmación de compra de un tiquete intermunicipal. Se muestran **K = 10 destinos**, un carrusel de 10 tarjetas (en el móvil se ven 2 o 3 y el resto se desliza).

En ese momento se conoce el **perfil declarado** del cliente (preferencias de tipo de destino, género, número de adultos y de niños) y su **historial** de destinos visitados o reseñados hasta ese día. No se conoce la calificación del viaje que se le está recomendando.

**Interacción.** Se usa retroalimentación implícita: un par (usuario, destino) es positivo si el usuario visitó el destino (historial) o lo reseñó (reseñas). La calificación no define la interacción, porque la decisión de negocio es *a dónde viajaría* el cliente, no *cuánto le gustaría*; además, la calificación no se relaciona con ninguna variable (sección 5.2).

### 5.2 Datos

Se usa el *Travel Recommendation Dataset (India Travel Recommender System Dataset)*, versión 1, publicado en Kaggle por Mehra (2024). Son cuatro archivos: destinos, usuarios, historial de visitas y reseñas. Se descargan con el cliente oficial `kagglehub`, sin credenciales, y se verifica el SHA-256 de cada archivo contra `config/modulo3.yaml`. La Tabla 22 resume el tamaño del conjunto.

<p class="tabla-titulo">Tabla 22. Tamaño del conjunto.</p>

| | Valor |
|---|---|
| Usuarios (tabla de usuarios) | 999 |
| Usuarios con al menos una interacción | 858 |
| Destinos (tabla de destinos) | 1 000 |
| Destinos con al menos una interacción | 866 |
| Lugares distintos (columna `Name`) | 5 |
| Visitas (historial) / reseñas | 999 / 999 |
| Pares que aparecen en las dos fuentes | 0 |
| Interacciones (pares usuario–destino únicos) | 1 998 |
| Escala de calificación | 1 a 5, enteros |
| Densidad de la matriz 999 × 1 000 | 0,200 % |
| Densidad entre usuarios y destinos con interacción | 0,269 % |

*Fuente: elaboración propia con datos de Mehra (2024) (notebook 01).*

**Variables.** Del **usuario**: preferencias (dos tipos de destino), género, número de adultos y número de niños; el nombre y el correo se descartan. Del **destino**: tipo, estado, nombre, mejor época para visitar (`BestTimeToVisit`) y el atributo `Popularity`, un puntaje publicado y no un conteo. El historial trae además una fecha de visita y una calificación de la experiencia, y las reseñas una calificación y un texto.

**¿Reales o sintéticos? Sintéticos.** La descripción de la fuente dice textualmente: *"This dataset was generated for educational and research purposes"*. La licencia también es inconsistente en la fuente: la descripción dice "CC0: Public Domain" y a la vez "free to use for non-commercial purposes", y el metadato de Kaggle dice "MIT". Los datos mismos lo confirman (Tabla 23).

<p class="tabla-titulo">Tabla 23. Evidencia empírica de que los datos son sintéticos.</p>

| Comprobación | Resultado | Esperable con datos reales |
|---|---|---|
| Lugares distintos entre los 1 000 destinos | 5, cada uno repetido 200 veces con otro ID | cientos de lugares |
| Estado, tipo y mejor época dentro de un mismo lugar | constantes | — |
| Nombres / correos distintos entre 999 usuarios | 20 / 20, todos en `example.com` | casi todos distintos |
| Fechas de visita distintas | 3 (2024-01-01, 2024-02-15, 2024-03-20) | fechas repartidas en el tiempo |
| ¿La fecha la determina (`HistoryID` − 1) mod 3? | sí | no |
| Textos de reseña distintos | 3, cada uno 333 veces | texto libre |
| Texto de reseña vs. tipo del destino (χ², p) | 0,88 | p ≈ 0 ("Loved the beaches!" en playas) |
| Combinaciones de preferencias | 3, cada una con 333 usuarios | muchas combinaciones |
| Calificación vs. uniforme (χ², p) | 0,12 | sesgo hacia 4–5 |
| Interacciones cuyo tipo está en las preferencias | 42,3 % (azar: 40,0 %) | muy por encima del azar |

*Fuente: elaboración propia (notebook 01, `results/evidencia_sintetico.csv`).*

Los 1 000 "destinos" son en realidad **5 lugares** (Taj Mahal, Goa Beaches, Jaipur City, Kerala Backwaters y Leh Ladakh) clonados 200 veces, que solo se distinguen por el ID y por `Popularity`. Los usuarios, las fechas y los textos salen de listas cortas asignadas en ciclo, y las interacciones casi no se relacionan con las preferencias declaradas. **Qué implica:**

1. Las métricas no dicen nada sobre viajeros reales. Sirven para validar la tubería y para comparar modelos **contra el azar**: un recomendador aleatorio acierta en promedio $$K/1000$$ de las veces.
2. Cualquier "ganancia" de un modelo tiene que superar la variabilidad del azar. Por eso se reportan 30 semillas e intervalos de confianza.
3. Para comprobar que un resultado al nivel del azar se debe a los datos y no a un error de código, se agrega un **control positivo**: la misma tubería sobre datos con una señal plantada a propósito (sección 5.8).
4. Para el negocio, el catálogo real son 5 lugares, así que las preguntas de concentración y de campaña se responden también a ese nivel.

**Cola larga.** El 14,1 % de los usuarios no tiene ninguna interacción, el 25,2 % tiene una y el 67,4 % tiene dos o menos. El 13,4 % de los destinos no tiene interacciones y el destino con más interacciones tiene solo 7. El 10 % de los destinos más populares concentra el 23,6 % de las interacciones y el 20 %, el 40,6 %; el índice de Gini de interacciones por destino es 0,383 (Figura 26).

<figure>
<img src="{{ '/assets/figuras/m3/fig01_cola_larga.png' | relative_url }}" alt="Distribución de interacciones por usuario y por destino">
<figcaption>Figura 26. Distribución de interacciones por usuario y por destino (cola larga). Fuente: elaboración propia con datos de Mehra (2024).</figcaption>
</figure>

¿Es una cola larga real? Si las 1 998 interacciones se repartieran al azar y de manera uniforme entre los 1 000 destinos, el número de interacciones por destino seguiría aproximadamente una Poisson con media 1 998/1 000 ≈ 2. La prueba χ² de bondad de ajuste no distingue lo observado de esa Poisson (p = 1,00; Figura 27). La "cola larga" de este conjunto es la que produce el azar: no hay destinos realmente populares. En datos reales de turismo se esperaría una distribución mucho más sesgada.

<figure>
<img src="{{ '/assets/figuras/m3/fig02_destinos_vs_poisson.png' | relative_url }}" alt="Interacciones por destino observadas frente a una Poisson de media 2">
<figcaption>Figura 27. Interacciones por destino: lo observado frente a una Poisson con media 1 998/1 000. Fuente: elaboración propia.</figcaption>
</figure>

**Hipótesis sobre las preferencias.** Antes de modelar formulamos cinco hipótesis (Tabla 24, Figura 28).

<p class="tabla-titulo">Tabla 24. Hipótesis sobre las preferencias.</p>

| | Hipótesis | Estadístico | p | ¿Se confirma? (α = 0,05) |
|---|---|---|---|---|
| H1 | Los usuarios interactúan más con destinos de un tipo que está en sus preferencias. | 42,3 % frente a 40,0 % esperado | 0,017 | sí |
| H2 | Los destinos con mayor `Popularity` reciben más interacciones. | ρ de Spearman = −0,011 | 0,721 | no |
| H3 | Las familias con niños prefieren tipos distintos a los de los viajeros sin niños. | χ² = 6,1 | 0,190 | no |
| H4 | La calificación es más alta cuando el destino coincide con las preferencias. | media 2,94 frente a 2,98 | 0,508 | no |
| H5 | La calificación es más alta en destinos con mayor `Popularity`. | ρ de Spearman = 0,033 | 0,139 | no |

*Fuente: elaboración propia (notebook 01, `results/hipotesis.csv`).*

<figure>
<img src="{{ '/assets/figuras/m3/fig03_preferencias_vs_tipo.png' | relative_url }}" alt="Proporción de interacciones por tipo de destino según las preferencias declaradas">
<figcaption>Figura 28. Tipo de los destinos con los que interactúa cada grupo de preferencias declaradas. Fuente: elaboración propia.</figcaption>
</figure>

Solo H1 es significativa, y con un efecto mínimo: +2 puntos porcentuales sobre el azar. Con cinco hipótesis, la corrección de Bonferroni (α = 0,05/5 = 0,01) ya no la confirma. Aun si el efecto fuera real, pone un techo bajo: un recomendador que ponga primero los tipos preferidos ganaría como mucho $$0{,}423/0{,}400 - 1 \approx 6\,\%$$ relativo sobre el azar. Las demás no se confirman: `Popularity` no predice interacciones ni calificaciones, el número de niños no cambia el tipo visitado y las calificaciones son uniformes. Esto es coherente con datos generados columna por columna de forma casi independiente. La conclusión fija qué esperar de los modelos: **ninguno debería superar al azar por un margen amplio**, y si alguno lo hiciera habría que sospechar una fuga de información.

### 5.3 Partición y verificación de fuga

**Por qué no un corte temporal.** Solo el historial tiene fecha, con 3 valores asignados en ciclo según el número de fila, y las reseñas no tienen fecha. Un corte por fecha no reflejaría ningún orden real.

**Esquema: retención por usuario** (*leave-one-out* aleatorio, semilla 42):

- usuario con 2 o más interacciones: una al azar va a **prueba**;
- si tiene 3 o más, otra al azar va a **validación**;
- el resto queda en **entrenamiento**. Los usuarios con una sola interacción quedan enteros en entrenamiento: no se pueden evaluar porque no les quedaría historial.

Reglas contra la fuga: (1) los modelos solo ven entrenamiento; (2) la popularidad, las similitudes y los rasgos de "destino conocido" se calculan solo con entrenamiento; (3) la validación se usa para elegir hiperparámetros y para la parada temprana, nunca la prueba; (4) en prueba se excluyen del ranking los destinos de entrenamiento y validación del usuario, que ya son historial conocido; (5) los usuarios sin interacciones se reservan para simular el arranque en frío (sección 5.9).

<p class="tabla-titulo">Tabla 25. Resultado de la partición.</p>

| | Valor |
|---|---|
| Interacciones de entrenamiento / validación / prueba | 1 066 / 326 / 606 |
| Usuarios en entrenamiento | 858 |
| Usuarios evaluados en validación / en prueba | 326 / 606 |
| Usuarios sin interacciones (arranque en frío) | 141 |
| Destinos con interacciones de entrenamiento | 662 |
| Destinos de prueba nunca vistos en entrenamiento | 33,8 % |
| Usuarios de prueba con ≤ 1 / > 1 interacción de entrenamiento | 475 / 131 |

*Fuente: elaboración propia (notebook 02, `results/resumen_particion.csv`).*

La verificación automática encontró **0** pares (usuario, destino) duplicados, **0** pares compartidos entre entrenamiento y prueba, entre entrenamiento y validación y entre prueba y validación, y **0** usuarios de validación o de prueba sin interacciones de entrenamiento (`results/verificacion_particion.csv`; el notebook se detiene si alguno es distinto de 0). La Figura 29 muestra cómo queda repartido cada usuario.

<figure>
<img src="{{ '/assets/figuras/m3/fig04_particion.png' | relative_url }}" alt="Interacciones por partición según el total de interacciones del usuario">
<figcaption>Figura 29. Interacciones de entrenamiento, validación y prueba según el total de interacciones de cada usuario. Fuente: elaboración propia.</figcaption>
</figure>

Consecuencias para leer las métricas:

- **Cada usuario de prueba tiene un solo destino relevante.** Recall@K es entonces la tasa de acierto (*hit rate*) y Precision@K = Recall@K / K.
- **El azar acierta** con probabilidad ≈ K / (1 000 − vistos) ≈ 1 % con K = 10.
- **Un tercio de los destinos de prueba nunca aparece en entrenamiento.** Los modelos que solo usan IDs (popularidad, kNN, ALS) no tienen información sobre ellos; solo los que usan contenido pueden ubicarlos.
- **Casi todos los usuarios de prueba tienen 1 o 2 interacciones de entrenamiento**, así que el grupo de "muchas interacciones" es pequeño (131 usuarios).

### 5.4 Modelos de referencia

Todos usan la misma partición, solo interacciones de entrenamiento y el mismo ranking (excluye lo ya visto y desempata al azar con semilla fija), y se eligen por **NDCG@10 en validación**. Sea $$r_{ui} = 1$$ si el usuario $$u$$ interactuó con el destino $$i$$ en entrenamiento y $$I_u$$ el conjunto de esos destinos.

- **Aleatorio**: puntajes uniformes; es la referencia mínima.
- **Popularidad**: $$s(u,i) = \sum_v r_{vi}$$, el número de interacciones de entrenamiento del destino; los empates se rompen con el atributo `Popularity`. Recomienda lo mismo a todos.
- **kNN de ítems** (Sarwar et al., 2001): similitud coseno entre las columnas de la matriz de interacciones, conservando los $$k$$ vecinos más similares de cada destino:

$$
\cos(i,j) = \frac{\sum_u r_{ui} r_{uj}}{\sqrt{\sum_u r_{ui}^2}\,\sqrt{\sum_u r_{uj}^2}},\qquad
s(u,i) = \sum_{j \in I_u} \cos(i,j)\,\mathbb 1[j \in N_k(i)] .
$$

- **ALS implícito** (Hu et al., 2008): factorización de matrices para retroalimentación implícita. Cada par tiene una preferencia binaria $$p_{ui} = \mathbb 1[r_{ui} > 0]$$ y una confianza $$c_{ui} = 1 + \alpha r_{ui}$$, y se resuelve

$$
\min_{X,Y}\ \sum_{u,i} c_{ui}\,\bigl(p_{ui} - x_u^\top y_i\bigr)^2 + \lambda\Bigl(\sum_u \lVert x_u\rVert^2 + \sum_i \lVert y_i\rVert^2\Bigr),
$$

con $$x_u, y_i \in \mathbb R^{f}$$. Fijando $$Y$$, el problema en cada $$x_u$$ es una regresión ridge ponderada con solución cerrada $$x_u = (Y^\top C^u Y + \lambda I)^{-1} Y^\top C^u p(u)$$, y lo mismo para $$y_i$$ fijando $$X$$; los mínimos cuadrados alternados repiten los dos pasos (15 iteraciones). El puntaje es $$s(u,i) = x_u^\top y_i$$.

**Presupuesto.** Popularidad: 1 configuración. kNN: 3 valores de vecinos (10, 50 y 1 000). ALS: rejilla completa de **27 configuraciones** (factores 8, 16, 32; λ 0,01, 0,1, 1; α 1, 10, 40). Toda la búsqueda de las referencias tomó unos 11 segundos (Figura 30). Se eligieron kNN con 10 vecinos (los tres valores empatan en validación: NDCG@10 = 0,0043) y ALS con 16 factores, λ = 0,1 y α = 40 (NDCG@10 de validación 0,0081, el mejor de las referencias). Con 8 factores y α = 1 o 10, ALS no acierta a ningún usuario de validación.

<figure>
<img src="{{ '/assets/figuras/m3/fig05_busqueda_als.png' | relative_url }}" alt="NDCG@10 de validación de las 27 configuraciones de ALS">
<figcaption>Figura 30. Búsqueda de ALS: NDCG@10 en validación de las 27 configuraciones, con las demás referencias como líneas. Fuente: elaboración propia.</figcaption>
</figure>

**Complejidad.** Popularidad y kNN no tienen parámetros entrenables: guardan 1 000 conteos y 628 similitudes no nulas, respectivamente. ALS tiene (999 + 1 000) × 16 = **31 984** parámetros. ALS depende de la inicialización aleatoria, así que su configuración final se corre con 30 semillas; popularidad y kNN son deterministas.

### 5.5 Red neuronal de dos torres

**Arquitectura.** Dos torres producen un vector para el usuario y otro para el destino en el mismo espacio, y el puntaje es su producto punto (Covington et al., 2016; Yi et al., 2019):

$$
z_u = f_\theta\bigl([\,e_u \,;\, x_u\,]\bigr),\qquad
z_i = g_\phi\bigl([\,e_i \,;\, x_i\,]\bigr),\qquad
s(u,i) = z_u^\top z_i .
$$

- $$e_u, e_i \in \mathbb R^d$$ son embeddings del ID. El ID 0 significa "desconocido" y tiene un vector nulo fijo.
- $$x_u \in \mathbb R^8$$ es el **contenido del usuario**: preferencias en codificación multi-hot sobre los 5 tipos, género, adultos y niños.
- $$x_i \in \mathbb R^6$$ es el **contenido del destino**: tipo (one-hot) y `Popularity` estandarizado. El estado, el nombre y la mejor época los determina el tipo (son 5 lugares), así que no aportan nada nuevo.
- $$f$$ y $$g$$ son perceptrones con `capas_torre` capas ocultas ReLU con dropout, más una capa lineal final a dimensión $$d$$.

Se prefirió dos torres a un filtrado colaborativo neuronal (un MLP sobre la concatenación) por dos razones. Primero, los vectores de los destinos se precalculan y un perfil nuevo se puntúa con una sola multiplicación, que es lo que usa la aplicación web. Segundo, la torre de usuario puede funcionar **solo con contenido**: durante el entrenamiento cada ID se reemplaza por "desconocido" con probabilidad `dropout_id`, como en DropoutNet (Volkovs et al., 2017). Así la red aprende a recomendar a usuarios nuevos y a ubicar destinos sin interacciones, que son el 33,8 % de los destinos de prueba.

**Dimensión del embedding.** Hay unas 1 000 interacciones de entrenamiento para 858 usuarios y 1 000 destinos: cada vector de ID se ajusta con uno o dos ejemplos. Una regla práctica es $$d \approx \sqrt[4]{n_{\text{categorías}}} \approx 5{,}6$$. Se buscó $$d \in \{4, 8, 16, 32\}$$, regularizando con decaimiento de pesos, dropout y `dropout_id`.

**Muestreo de negativos.** No hay registro de exposición (qué destinos vio el usuario y no eligió), así que cualquier destino no visitado es un negativo plausible. Se comparan dos esquemas: uniforme y proporcional a $$(\text{conteo}+1)^{0{,}75}$$ (Mikolov et al., 2013), que castiga más a los destinos populares. Se muestrean `negativos` por cada positivo, de nuevo en cada lote. No se descartan los positivos del usuario: con una densidad de 0,2 % la probabilidad de colisión es despreciable.

**Función de pérdida.** Las dos candidatas salen de un modelo probabilístico, y la búsqueda elige entre ellas.

- **BPR** (Rendle et al., 2009). Se supone que el usuario prefiere el positivo $$i$$ al negativo $$j$$ con probabilidad $$P(i \succ_u j \mid \Theta) = \sigma(s_{ui} - s_{uj})$$, con $$\sigma(x) = 1/(1+e^{-x})$$, y que los pares son independientes. La verosimilitud de las tripletas observadas $$D$$ y su logaritmo negativo son

$$
\prod_{(u,i,j)\in D} \sigma(s_{ui} - s_{uj})
\quad\Longrightarrow\quad
\mathcal L_{\text{BPR}} = -\frac{1}{|D|}\sum_{(u,i,j)\in D} \log \sigma(s_{ui} - s_{uj}),
\qquad
\frac{\partial \mathcal L}{\partial s_{ui}} \propto -\bigl(1 - \sigma(s_{ui}-s_{uj})\bigr).
$$

El gradiente es grande cuando el negativo queda por encima del positivo y casi nulo cuando ya están bien ordenados: la pérdida optimiza directamente el **orden**, que es lo que mide NDCG. El término de regularización de BPR, que corresponde a una previa normal sobre los parámetros, lo cumple el decaimiento de pesos.

- **Entropía cruzada binaria con negativos muestreados.** Se supone $$y_{ui} \sim \text{Bernoulli}\bigl(\sigma(s_{ui})\bigr)$$, con $$y = 1$$ en los positivos y $$y = 0$$ en los negativos muestreados $$S^-$$:

$$
\mathcal L_{\text{BCE}} = -\sum_{(u,i)\in S^+} \log \sigma(s_{ui}) \;-\; \sum_{(u,j)\in S^-} \log\bigl(1 - \sigma(s_{uj})\bigr),
$$

promediada sobre todos los ejemplos. Da puntajes interpretables como probabilidades, salvo el sesgo que introduce el muestreo.

**Entrenamiento.** Adam (Kingma y Ba, 2015), lotes de 256 positivos, hasta 80 épocas y parada temprana con paciencia 10 sobre la pérdida de validación, calculada con negativos de validación fijos. Se guarda la época de menor pérdida de validación.

**Búsqueda de hiperparámetros.** Búsqueda aleatoria (Bergstra y Bengio, 2012) con un presupuesto explícito de **20 configuraciones** sobre la dimensión (4, 8, 16, 32), las capas de la torre (ninguna, 32 o 64), el dropout (0, 0,1, 0,3), la pérdida (BPR o BCE), los negativos por positivo (1, 4, 8), el muestreo (uniforme o por popularidad), `dropout_id` (0, 0,3, 0,6), la tasa de aprendizaje (10⁻³, 3·10⁻³, 10⁻²) y el decaimiento de pesos (0, 10⁻⁵, 10⁻⁴). Se elige por NDCG@10 en validación. Las 20 configuraciones tomaron **15 segundos** en CPU (Figura 31).

<figure>
<img src="{{ '/assets/figuras/m3/fig06_busqueda_nn.png' | relative_url }}" alt="NDCG@10 de validación de las 20 configuraciones de la red según cada hiperparámetro">
<figcaption>Figura 31. Búsqueda aleatoria de la red: NDCG@10 en validación de las 20 configuraciones, agrupadas por dimensión, capas, pérdida, muestreo, <code>dropout_id</code> y negativos, con la mejor referencia como línea. Fuente: elaboración propia.</figcaption>
</figure>

El NDCG@10 de validación de las 20 configuraciones va de 0,0011 a 0,0107 (media 0,0045), es decir, dentro del rango del azar. La búsqueda tiende a preferir configuraciones pequeñas, pero con unos 330 usuarios de validación la elección de la "mejor" es en buena parte ruido. La ganadora (Tabla 26) no tiene capas ocultas: cada torre es una capa lineal sobre el embedding y el contenido.

<p class="tabla-titulo">Tabla 26. Configuración final de la red de dos torres.</p>

| Hiperparámetro | Valor |
|---|---|
| Dimensión del embedding $$d$$ | 4 |
| Capas ocultas de cada torre | ninguna (capa lineal) |
| Dropout | 0 |
| Pérdida | BPR |
| Negativos por positivo | 8 |
| Muestreo de negativos | proporcional a la popularidad (exponente 0,75) |
| `dropout_id` | 0,3 |
| Tasa de aprendizaje / decaimiento de pesos | 10⁻² / 10⁻⁵ |
| NDCG@10 en validación (semilla de la búsqueda) | 0,0107 |
| Parámetros entrenables | **8 100** |

*Fuente: elaboración propia (notebook 04, `models/m3_config_final.json`).*

**Arquitectura y parámetros.** La torre de usuario tiene un embedding de 1 000 × 4 (4 000 parámetros) y una capa lineal 12 → 4 (52); la de destino, un embedding de 1 001 × 4 (4 004) y una capa lineal 10 → 4 (44). En total, **8 100 parámetros entrenables**, frente a 31 984 de ALS (Figura 32).

<figure>
<img src="{{ '/assets/figuras/m3/fig08_arquitectura_nn.png' | relative_url }}" alt="Diagrama de la red de dos torres con sus dimensiones y número de parámetros">
<figcaption>Figura 32. Arquitectura final de dos torres: entradas, dimensiones, capas y parámetros entrenables (8 100). Fuente: elaboración propia.</figcaption>
</figure>

**Curvas de aprendizaje.** La pérdida de validación casi no baja y empieza a subir a las pocas épocas, mientras la de entrenamiento sigue bajando: la red memoriza los pares de entrenamiento y no generaliza (Figura 33). La parada temprana se queda con las primeras épocas: en las 30 semillas, la mejor época está entre la 1 y la 4 (media 2,4) y el entrenamiento se detiene entre las épocas 11 y 14.

<figure>
<img src="{{ '/assets/figuras/m3/fig07_curva_aprendizaje_nn.png' | relative_url }}" alt="Pérdida BPR de entrenamiento y validación por época y NDCG@10 de validación de la red final">
<figcaption>Figura 33. Pérdida BPR de entrenamiento y validación por época (izquierda) y NDCG@10 de validación (derecha) de la red guardada (semilla 47). La línea punteada marca la época que conserva la parada temprana (3). Fuente: elaboración propia.</figcaption>
</figure>

**30 semillas.** La configuración final se entrenó con 30 semillas, en **14 segundos** de CPU en total. Se guardó la semilla 47, la de mejor NDCG@10 en validación.

### 5.6 Evaluación

Sea $$R_u$$ el conjunto de destinos relevantes del usuario $$u$$ en prueba (aquí $$|R_u| = 1$$) y $$L_u^K = (\ell_1,\dots,\ell_K)$$ su lista de $$K$$ recomendados, sin lo ya visto. Las métricas, promediadas sobre los usuarios de prueba, son:

$$
\text{Precision@}K = \frac{|L_u^K \cap R_u|}{K},\qquad
\text{Recall@}K = \frac{|L_u^K \cap R_u|}{|R_u|},\qquad
\text{NDCG@}K = \frac{\sum_{k=1}^{K} \dfrac{\mathbb 1[\ell_k \in R_u]}{\log_2(k+1)}}{\sum_{k=1}^{\min(K,|R_u|)} \dfrac{1}{\log_2(k+1)}} .
$$

NDCG (Järvelin y Kekäläinen, 2002) premia que el acierto aparezca arriba en la lista: un acierto en la primera posición vale 1 y en la décima, $$1/\log_2 11 \approx 0{,}29$$. La **cobertura del catálogo** es la fracción de destinos que aparece en alguna lista, $$\bigl|\bigcup_u L_u^K\bigr| / |\mathcal I|$$. La **concentración** se mide con el índice de Gini de cuántas veces se recomienda cada destino (0 = todos por igual, 1 = siempre el mismo) y con la proporción de recomendaciones que van al 10 % de destinos más populares en entrenamiento.

**Resultados en prueba.** La Figura 34 muestra la distribución del NDCG@10 en las 30 semillas.

<p class="tabla-titulo">Tabla 27. Métricas en prueba con K = 10 (606 usuarios) y su variabilidad entre las 30 semillas.</p>

| Modelo | Parámetros | Semillas | NDCG@10 media (desv.) | NDCG@10 mejor / peor | Recall@10 media | Precision@10 media | IC95 bootstrap (modelo guardado) | Cómputo |
|---|---|---|---|---|---|---|---|---|
| Aleatorio | 0 | 30 | 0,0041 (0,0021) | 0,0074 / 0,0010 | 0,0088 | 0,0009 | [0,0005; 0,0060] | — |
| Popularidad | 0 | 1 | 0,0063 (—) | — | 0,0099 | 0,0010 | [0,0014; 0,0122] | < 1 s |
| kNN de ítems | 0 | 1 | 0,0043 (—) | — | 0,0099 | 0,0010 | [0,0013; 0,0081] | < 1 s |
| ALS | 31 984 | 30 | 0,0036 (0,0013) | 0,0067 / 0,0007 | 0,0086 | 0,0009 | [0,0025; 0,0118] | 11 s (búsqueda) + 11 s (30 semillas) |
| **Dos torres** | 8 100 | 30 | **0,0056 (0,0020)** | 0,0090 / 0,0021 | **0,0119** | **0,0012** | [0,0017; 0,0102] | 15 s (búsqueda) + 14 s (30 semillas) |

*Fuente: elaboración propia (notebooks 03 a 05, `results/comparacion_prueba_K10.csv`). Recall@10 esperado al azar ≈ 0,0100. Los intervalos son bootstrap de usuarios (2 000 remuestreos) sobre el modelo guardado. Popularidad y kNN son deterministas. CPU, sin GPU.*

<figure>
<img src="{{ '/assets/figuras/m3/fig11_boxplot_semillas.png' | relative_url }}" alt="Diagrama de cajas del NDCG@10 de las 30 semillas de aleatorio, ALS y dos torres, con popularidad y kNN como líneas">
<figcaption>Figura 34. NDCG@10 en prueba de las 30 semillas del recomendador aleatorio, ALS y la red de dos torres; las líneas son la popularidad y kNN, que son deterministas. Fuente: elaboración propia.</figcaption>
</figure>

<p class="tabla-titulo">Tabla 28. Pruebas de diferencia en NDCG@10 (prueba).</p>

| Comparación | Diferencia de medias | Evidencia |
|---|---|---|
| ALS vs. aleatorio (30 semillas cada uno) | −0,0005 | Mann–Whitney bilateral, p = 0,387 |
| Dos torres vs. aleatorio (30 semillas cada uno) | +0,0015 | Mann–Whitney bilateral, p = 0,012 |
| Dos torres (guardado) vs. popularidad (mismos usuarios) | −0,0007 | IC95 bootstrap pareado [−0,0080; 0,0063] |
| Dos torres (guardado) vs. ALS (mismos usuarios) | −0,0011 | IC95 bootstrap pareado [−0,0077; 0,0051] |
| Dos torres (guardado) vs. kNN (mismos usuarios) | +0,0012 | IC95 bootstrap pareado [−0,0044; 0,0069] |
| Dos torres (guardado) vs. aleatorio (mismos usuarios) | +0,0027 | IC95 bootstrap pareado [−0,0022; 0,0085] |

*Fuente: elaboración propia (notebook 05).*

**Lectura.**

- **Ningún modelo se separa con claridad del azar.** Entre semillas, la red de dos torres queda algo por encima del aleatorio (p ≈ 0,01), pero la diferencia es de 0,0015 en NDCG@10: unos 2 aciertos más por cada 606 usuarios. Todos los intervalos pareados contra cada referencia incluyen el 0.
- El tamaño de esa diferencia es el que permite el único efecto detectado en el análisis descriptivo (H1: 42 % frente a 40 %, techo de ≈ 6 % relativo sobre el azar).
- **ALS queda por debajo del aleatorio en promedio** (0,0036 frente a 0,0041). Solo ve, por usuario, una o dos interacciones de entrenamiento sobre destinos que casi nadie más visitó.
- **La variabilidad entre semillas es del tamaño de las diferencias entre modelos**: la desviación de la red (0,0020) y la del propio aleatorio (0,0021) superan la ventaja media de la red.

**Métricas en función de K.** La Figura 35 repite la comparación para K entre 1 y 20. Las curvas de todos los modelos crecen juntas y se cruzan; la precisión alta de la popularidad en K = 1–2 corresponde a 2 aciertos sobre 606 usuarios.

<figure>
<img src="{{ '/assets/figuras/m3/fig10_metricas_vs_K.png' | relative_url }}" alt="Precision, Recall y NDCG en función de K para cada modelo">
<figcaption>Figura 35. Precision@K, Recall@K y NDCG@K en prueba en función de K (media de las semillas) para cada modelo. Fuente: elaboración propia.</figcaption>
</figure>

**Cobertura y concentración.** Aunque aciertan lo mismo, los modelos recomiendan cosas muy distintas (Tabla 29, Figuras 36 y 37).

<p class="tabla-titulo">Tabla 29. Cobertura y concentración de las recomendaciones (K = 10, prueba).</p>

| Modelo | Cobertura | Gini | Proporción al 10 % más popular | Recs. a destinos sin interacciones de entrenamiento |
|---|---|---|---|---|
| Aleatorio | 0,996 | 0,233 | 0,106 | 32,9 % |
| Popularidad | 0,012 | 0,990 | 1,000 | 0 % |
| kNN de ítems | 0,222 | 0,978 | 0,936 | 0 % |
| ALS | 0,549 | 0,738 | 0,453 | 0 % |
| Dos torres | 0,149 | 0,933 | 0,241 | 17,1 % |

*Fuente: elaboración propia (notebook 05, `results/concentracion_recomendaciones.csv`). En el catálogo, el 33,8 % de los destinos no tiene interacciones de entrenamiento.*

<figure>
<img src="{{ '/assets/figuras/m3/fig12_cobertura_concentracion.png' | relative_url }}" alt="Cobertura del catálogo, índice de Gini y proporción al 10 % más popular en función de K">
<figcaption>Figura 36. Cobertura del catálogo, índice de Gini y proporción de recomendaciones al 10 % de destinos más populares, en función de K. Fuente: elaboración propia.</figcaption>
</figure>

<figure>
<img src="{{ '/assets/figuras/m3/fig13_recomendaciones_vs_popularidad.png' | relative_url }}" alt="Reparto de las recomendaciones según la popularidad de entrenamiento del destino, frente al catálogo">
<figcaption>Figura 37. A qué destinos van las recomendaciones según su número de interacciones de entrenamiento (0, 1, 2, 3 o más), frente a la composición del catálogo. Fuente: elaboración propia.</figcaption>
</figure>

- **Popularidad** recomienda los mismos destinos a todos (cobertura 1,2 %, Gini 0,99) y todas sus recomendaciones van a destinos con 3 o más interacciones.
- **kNN y ALS no pueden recomendar destinos sin interacciones de entrenamiento**, que son un tercio del catálogo. kNN se concentra casi tanto como la popularidad.
- **Dos torres** reparte más parecido al catálogo según la popularidad de entrenamiento, porque ordena por contenido (tipo y `Popularity`) y no por conteos. Pero eso no es diversidad: dentro de un top-10 suele haber un solo lugar repetido (ver los cinco usuarios), así que a nivel de lugar la concentración es alta (sección 5.9).

**Usuarios con pocas y con muchas interacciones.** Se separan los usuarios de prueba con una interacción de entrenamiento (475) de los que tienen más (131). Los resultados por grupo están en la Tabla 30.

<p class="tabla-titulo">Tabla 30. Desempeño por grupo de usuarios (K = 10, modelos guardados).</p>

| Modelo | NDCG@10 pocas (≤ 1) | NDCG@10 muchas (> 1) | Recall@10 pocas | Recall@10 muchas |
|---|---|---|---|---|
| Aleatorio | 0,0007 | 0,0104 | 0,0021 | 0,0229 |
| Popularidad | 0,0059 | 0,0076 | 0,0105 | 0,0076 |
| kNN de ítems | 0,0047 | 0,0030 | 0,0105 | 0,0076 |
| ALS | 0,0079 | 0,0022 | 0,0168 | 0,0076 |
| Dos torres | 0,0050 | 0,0076 | 0,0147 | 0,0076 |

*Fuente: elaboración propia (notebook 05, `results/pocas_vs_muchas_K10.csv`).*

Con un acierto esperado de 1 por cada 100 usuarios, el grupo de "muchas" tiene ≈ 1 acierto esperado por modelo: un Recall@10 de 0,0076 es exactamente **un acierto** entre 131 usuarios. Las diferencias entre grupos son ruido; el propio aleatorio "mejora" en el grupo pequeño. No se puede concluir que algún modelo funcione mejor con más historial. Con datos reales se esperaría que kNN y ALS mejoren con el historial y que los modelos con contenido ayuden más a quien tiene poco.

**Cinco usuarios con perfiles distintos.** Se tomó un usuario de prueba por combinación de preferencias y tamaño de familia, y se compararon su historial y el top-10 de la red guardada (Tabla 31).

<p class="tabla-titulo">Tabla 31. Historial y recomendaciones de la red para cinco usuarios de prueba.</p>

| Usuario | Perfil | Historial (entrenamiento + validación) | Destino retenido para prueba | Top-10 de la red | ¿Acierta? |
|---|---|---|---|---|---|
| 20 | Aventura + Naturaleza; 2 adultos, 0 niños | 3 × Kerala Backwaters, 2 × Taj Mahal, 1 × Jaipur City | Taj Mahal (histórico) | 10 IDs de Kerala Backwaters (los de mayor `Popularity`) | no |
| 454 | Playa + Histórico; 2 adultos, 0 niños | 2 × Jaipur City, Goa Beaches, Kerala Backwaters, Taj Mahal, Leh Ladakh | Leh Ladakh (aventura) | 8 × Goa Beaches, 2 × Taj Mahal | no |
| 234 | Ciudad + Histórico; 1 adulto, 0 niños | 2 × Goa Beaches, 2 × Kerala Backwaters, Taj Mahal, Leh Ladakh | Leh Ladakh (aventura) | 4 × Jaipur City, 6 × Goa Beaches | no |
| 2 | Aventura + Naturaleza; 2 adultos, 2 niños | 2 × Goa Beaches | Leh Ladakh (aventura) | 6 × Leh Ladakh, 4 × Jaipur City | no (mismo lugar, otro ID) |
| 207 | Ciudad + Histórico; 2 adultos, 2 niños | 1 × Goa Beaches | Goa Beaches (playa) | 10 IDs de Goa Beaches | sí (posición 5) |

*Fuente: elaboración propia (notebook 05).*

¿Tienen sentido?

1. **Usuario 20.** Tres de sus seis interacciones son Kerala Backwaters (naturaleza), y la red le recomienda 10 copias de Kerala con el `Popularity` más alto. Es coherente con su perfil y su historial, pero recomendar 10 veces el mismo lugar no sirve en un producto real. El destino retenido era Taj Mahal, fuera de sus preferencias: el dato no sigue el perfil declarado.
2. **Usuario 454.** Todas las recomendaciones están en sus tipos preferidos (Goa y Taj Mahal). El retenido es Leh Ladakh, que no está en sus preferencias. La recomendación es razonable; el fallo es del dato.
3. **Usuario 234.** El top-10 mezcla Jaipur (ciudad, preferido) y Goa (playa, dos veces en su historial): la red combina perfil e historial. El retenido es Leh Ladakh, que no está ni en su perfil ni en su historial.
4. **Usuario 2**, familia con dos niños. Recibe Leh Ladakh (aventura, preferido) y Jaipur. El retenido sí es Leh Ladakh, pero un ID distinto de los 200 clones del mismo lugar: a nivel de lugar sería un acierto; a nivel de ID, no.
5. **Usuario 207.** Prefiere ciudad e historia, pero su única interacción es Goa. La red sigue el historial (10 copias de Goa) y acierta el ID retenido. Es suerte: 10 de 200 clones de Goa.

Las listas son **interpretables** (tipo preferido o tipo ya visitado, ordenado por `Popularity`), pero el acierto a nivel de ID es azar: los 200 IDs de cada lugar solo se distinguen por un `Popularity` que no se relaciona con las interacciones. Para el negocio, la unidad útil es el **lugar**, y la lista debería deduplicarse por lugar; la aplicación web lo permite.

### 5.7 Proyección de los embeddings de los destinos

La Figura 38 proyecta con t-SNE (van der Maaten y Hinton, 2008) los vectores de los 1 000 destinos: la salida de la torre de destino de la red y los factores de ALS.

<figure>
<img src="{{ '/assets/figuras/m3/fig14_tsne_destinos.png' | relative_url }}" alt="Proyección t-SNE de los vectores de los destinos de la red de dos torres y de ALS">
<figcaption>Figura 38. t-SNE de los vectores de los 1 000 destinos: red de dos torres coloreada por tipo (izquierda) y por <code>Popularity</code> (centro), y factores de ALS coloreados por tipo (derecha). Fuente: elaboración propia.</figcaption>
</figure>

**Interpretación.** En la red aparecen exactamente **5 grupos, uno por tipo** (es decir, uno por lugar), y dentro de cada grupo los destinos se ordenan a lo largo de una curva según `Popularity`. Esa estructura viene de las variables de contenido que entran a la torre de destino, no del comportamiento de los usuarios: los embeddings de ID apenas la perturban. El coeficiente de silueta por tipo lo confirma: 0,58 en la proyección t-SNE y 0,17 en el espacio original de la red, frente a −0,01 en ALS. ALS solo ve co-ocurrencias, que aquí son aleatorias, así que no tiene estructura por tipo; su núcleo central son los destinos sin interacciones de entrenamiento (33,8 %), cuyos factores quedan cerca de 0. Con datos reales, la proyección de ALS mostraría grupos de destinos que visitan los mismos usuarios, y la de la red una mezcla de esos grupos y los de contenido.

### 5.8 Control positivo: ¿la tubería detecta una señal cuando existe?

Un resultado al nivel del azar puede deberse a los datos o a un error de código (por ejemplo, un índice desalineado entre usuarios y destinos). Para distinguirlos se construyeron datos **semisintéticos**: cada interacción se reasigna, con probabilidad 0,8, a un destino de un tipo que el usuario prefiere (ponderado por `Popularity`), conservando el número de interacciones de cada usuario. Luego se repiten exactamente la misma partición, los mismos modelos y la misma evaluación. Se agrega un modelo de **contenido puro**: destinos de los tipos preferidos, ordenados por `Popularity`.

<p class="tabla-titulo">Tabla 32. Control positivo: métricas en prueba con la señal plantada (K = 10).</p>

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Recall frente al azar |
|---|---|---|---|---|
| Aleatorio | 0,0008 | 0,0083 | 0,0054 | 0,8 × |
| Popularidad | 0,0025 | 0,0248 | 0,0136 | 2,5 × |
| kNN de ítems | 0,0028 | 0,0281 | 0,0121 | 2,8 × |
| ALS | 0,0017 | 0,0165 | 0,0088 | 1,7 × |
| Contenido (preferencias) | 0,0071 | 0,0710 | 0,0309 | 7,1 × |
| **Dos torres** | 0,0041 | 0,0406 | 0,0191 | **4,1 ×** |

*Fuente: elaboración propia (notebook 04, `results/control_positivo.csv`).*

<figure>
<img src="{{ '/assets/figuras/m3/fig09_control_positivo.png' | relative_url }}" alt="Recall@10 de cada modelo con la señal plantada, frente al azar">
<figcaption>Figura 39. Control positivo: Recall@10 de cada modelo sobre los datos con señal plantada. Fuente: elaboración propia.</figcaption>
</figure>

Con la señal plantada, la red de dos torres multiplica por 4 el acierto del azar y supera a las referencias que solo usan IDs: aprende la relación preferencias → tipo a través de las variables de contenido (Tabla 32, Figura 39). El modelo de contenido puro gana porque es exactamente el mecanismo que generó la señal y no tiene que aprenderlo. **La tubería (partición, entrenamiento, ranking y métricas) funciona**; el resultado al nivel del azar en los datos originales es una propiedad de los datos, no un error.

### 5.9 Preguntas de negocio

Todo se responde con los modelos guardados, sin reentrenar. Como los datos son sintéticos y sin señal, los números ilustran el **método** de decisión, no el comportamiento de viajeros reales. Y como el catálogo real son 5 lugares, las preguntas se responden también a nivel de lugar.

**1. Usuarios nuevos.** Cada usuario de prueba se trata como si fuera nuevo: se oculta todo su historial y solo se conoce su perfil declarado. Se cuenta un acierto si la lista contiene su destino retenido de prueba, y no se excluye nada del ranking. Los 141 usuarios sin interacciones no se pueden evaluar porque no hay con qué comparar, pero son los que recibirían esta estrategia. Se mide a nivel de ID y a nivel de **lugar**: ¿el lugar del destino retenido está entre los 1 o 2 primeros lugares recomendados? Al azar, 20 % y 40 %. La Tabla 33 resume el resultado.

<p class="tabla-titulo">Tabla 33. Estrategias para usuarios nuevos (simulación con los 606 usuarios de prueba).</p>

| Estrategia | Recall@10 | NDCG@10 | Acierto de lugar top-1 | Acierto de lugar top-2 | IC95 top-2 |
|---|---|---|---|---|---|
| Aleatorio | 0,0083 | 0,0037 | 0,198 | 0,409 | [0,371; 0,450] |
| Popularidad | 0,0099 | 0,0063 | 0,219 | 0,436 | [0,396; 0,475] |
| Contenido (preferencias declaradas) | 0,0099 | 0,0045 | 0,196 | 0,437 | [0,398; 0,479] |
| Dos torres solo con perfil | 0,0165 | 0,0066 | 0,210 | 0,411 | [0,375; 0,449] |
| Dos torres con historial (referencia, no es frío) | 0,0132 | 0,0055 | 0,198 | 0,431 | [0,391; 0,472] |

*Fuente: elaboración propia (notebook 06, `results/arranque_en_frio.csv`).*

Ninguna estrategia se separa del azar: a nivel de ID todas quedan en ≈ K/1 000 y a nivel de lugar los intervalos se solapan. Aun así, para un cliente nuevo recomendamos **el contenido por preferencias declaradas** o, de forma equivalente, **la red solo con perfil**: usan la única información disponible en ese momento, dan listas distintas para perfiles distintos y se pueden explicar ("porque te gustan las playas"). La popularidad no tiene sentido aquí: no hay destinos realmente populares y les recomendaría los mismos 10 IDs a todos. En producción: empezar por contenido, pedir las preferencias en el registro y pasar al modelo con historial desde la primera interacción.

**2. Concentración de la demanda.** La Tabla 34 y la Figura 40 muestran a qué lugar van las recomendaciones de cada modelo, con el índice de Herfindahl–Hirschman (HHI) de ese reparto: 1/5 = parejo y 1 = un solo lugar.

<p class="tabla-titulo">Tabla 34. Reparto por lugar de las recomendaciones top-10 (usuarios de prueba).</p>

| | Goa Beaches | Jaipur City | Kerala Backwaters | Leh Ladakh | Taj Mahal | HHI |
|---|---|---|---|---|---|---|
| Historial (todas las interacciones) | 0,190 | 0,188 | 0,206 | 0,211 | 0,204 | 0,200 |
| Aleatorio | 0,200 | 0,197 | 0,199 | 0,207 | 0,197 | 0,200 |
| Popularidad | 0,298 | 0,205 | 0,099 | 0,100 | 0,298 | 0,239 |
| kNN de ítems | 0,266 | 0,211 | 0,118 | 0,096 | 0,310 | 0,234 |
| ALS | 0,203 | 0,189 | 0,203 | 0,192 | 0,212 | 0,200 |
| Dos torres | 0,335 | 0,049 | 0,292 | 0,131 | 0,193 | 0,254 |

*Fuente: elaboración propia (notebook 06, `results/concentracion_por_lugar.csv`).*

<figure>
<img src="{{ '/assets/figuras/m3/fig15_concentracion_lugares.png' | relative_url }}" alt="Proporción de las recomendaciones que va a cada uno de los cinco lugares, por modelo">
<figcaption>Figura 40. A qué lugar van las recomendaciones top-10 de cada modelo (usuarios de prueba); la línea punteada marca el reparto parejo (20 %). Fuente: elaboración propia.</figcaption>
</figure>

La red es la que más concentra: dos de cada tres recomendaciones van a Goa Beaches o a Kerala Backwaters, y Jaipur City recibe menos del 5 %, aunque el historial está repartido casi por igual. Si cada cliente viajara al **primer** lugar recomendado, la concentración sería mayor: con la popularidad, el 100 % de los primeros lugares sería Kerala Backwaters; con kNN, el 66,8 %, y con la red, el 33,7 % iría a Goa (Tabla 35). Un modelo que concentra obliga a sobredimensionar las rutas y los cupos con los operadores de esos lugares y deja ociosos los demás. Además se retroalimenta: lo que se recomienda se vende, se vuelve "popular" y se recomienda más.

Una medida directa es **reordenar con cupos**: cada lugar recibe como máximo $$1{,}2 \times n/5$$ primeras recomendaciones ($$n$$ usuarios, holgura 1,2); los usuarios con más confianza en su primer lugar eligen primero y el resto recibe su mejor lugar con cupo disponible.

<p class="tabla-titulo">Tabla 35. Efecto de los cupos sobre el primer lugar recomendado.</p>

| Modelo | Variante | Lugar más cargado | Acierto de lugar top-1 |
|---|---|---|---|
| Popularidad | sin cupos | 1,000 | 0,219 |
| Popularidad | con cupos | 0,241 | 0,183 |
| kNN de ítems | sin cupos | 0,668 | 0,213 |
| kNN de ítems | con cupos | 0,241 | 0,223 |
| ALS | sin cupos | 0,206 | 0,224 |
| ALS | con cupos | 0,206 | 0,224 |
| Dos torres | sin cupos | 0,337 | 0,198 |
| Dos torres | con cupos | 0,241 | 0,206 |

*Fuente: elaboración propia (notebook 06, `results/reparto_con_cupos.csv`).*

Con cupos, ningún lugar recibe más del 24,1 % de los primeros lugares, y el acierto a nivel de lugar casi no cambia (en estos datos ya es azar; con datos reales habría que medir ese costo). Recomendamos fijar los cupos con la capacidad real acordada con cada operador turístico y revisar cada mes el reparto del primer lugar como indicador operativo.

**3. Campaña de un solo destino.** Supuestos explícitos:

1. *Conversión* = el próximo viaje del cliente es al lugar promocionado. Su proxy medible es el destino retenido (validación o prueba).
2. La campaña **no cambia** la probabilidad de viajar: no se modela el efecto incremental, que solo se puede medir con un experimento A/B con grupo de control. Las conversiones esperadas son las de los clientes que de todos modos irían.
3. Solo se promociona un lugar en temporada en el mes de la campaña (diciembre), según `BestTimeToVisit`. Quedan Taj Mahal, Goa Beaches, Jaipur City y Kerala Backwaters; Leh Ladakh (abril–junio) queda fuera.
4. El público objetivo son los 100 clientes con mayor puntaje de la red para ese lugar (el máximo entre sus 200 IDs). Los usuarios sin historial se puntúan solo con su perfil.
5. **Calibración**: el puntaje de BPR no es una probabilidad, solo ordena. Se convierte en probabilidad con la tasa observada en validación por quintiles del puntaje, y se verifica en prueba.

<p class="tabla-titulo">Tabla 36. Conversiones esperadas en un grupo de 100 clientes, por lugar en temporada.</p>

| Lugar | Tasa base (prueba) | Conversiones esperadas en el grupo (IC95) | Esperadas eligiendo al azar | Tasa observada en prueba dentro del grupo | Usuarios de prueba en el grupo |
|---|---|---|---|---|---|
| Goa Beaches | 0,153 | 28,8 [20; 38] | 15,3 | 0,071 | 56 |
| Taj Mahal | 0,216 | 18,2 [11; 26] | 21,6 | 0,270 | 63 |
| Kerala Backwaters | 0,219 | 16,7 [10; 24] | 21,9 | 0,230 | 61 |
| Jaipur City | 0,177 | 15,2 [8; 22] | 17,7 | 0,150 | 60 |

*Fuente: elaboración propia (notebook 06, `results/campana_lugares.csv`).*

Con la calibración de validación, el lugar con más conversiones esperadas es **Goa Beaches**: ≈ 29 conversiones por cada 100 clientes, frente a ≈ 15 si se eligiera al azar. El grupo objetivo son 100 clientes que prefieren playa + histórico, el 98 % con niños y el 19 % sin historial.

**La verificación en prueba no lo respalda.** Dentro de ese grupo, la tasa observada en prueba (0,071) es **menor** que la tasa base (0,153), y la curva de ganancia no se separa de la diagonal (Figura 41). La estimación estaba inflada por dos razones: (1) cada quintil de validación tiene unas 65 personas, así que la tasa del quintil superior es muy ruidosa, y (2) se eligió el lugar con el **máximo** de cuatro estimaciones ruidosas, lo que favorece al que tuvo más suerte en validación (*maldición del ganador*). El perfil del grupo (niños → playa) también sale del ruido: H3 no se confirmó.

<figure>
<img src="{{ '/assets/figuras/m3/fig16_campana_ganancia.png' | relative_url }}" alt="Curva de ganancia acumulada de la campaña de Goa Beaches frente al azar">
<figcaption>Figura 41. Curva de ganancia acumulada para Goa Beaches: fracción de las conversiones de prueba capturadas al mostrar la campaña a los usuarios ordenados por el puntaje de la red, frente al azar. La línea roja marca el grupo objetivo de 100. Fuente: elaboración propia.</figcaption>
</figure>

**Recomendación.** Con estos datos, cualquier grupo de 100 clientes daría la tasa base × 100, es decir, **entre 15 y 22 conversiones**, se elija a quien se elija. Conviene (1) segmentar con la regla simple "clientes cuyas preferencias incluyen el tipo del lugar", que es fácil de explicar y no promete más de lo que hay, y (2) correr la campaña como **experimento A/B** (grupo tratado frente a grupo de control del mismo perfil) para medir el efecto incremental antes de escalarla. En general: estimar con un conjunto, elegir con ese mismo conjunto y **verificar en otro**.

### 5.10 Limitaciones

- **Datos sintéticos y sin señal.** Ninguna métrica de este módulo se puede trasladar a clientes reales. El análisis sirve para validar la tubería y el método de decisión, no para elegir un modelo en producción.
- **Cinco lugares clonados.** Medir aciertos por ID castiga recomendar el lugar correcto con un ID distinto, y la red, sin deduplicar, llena el top-10 con un solo lugar. Con un catálogo real habría que evaluar también a nivel de lugar y diversificar la lista.
- **Un solo destino relevante por usuario.** Con 606 usuarios y un acierto esperado de ≈ 1 %, cada modelo tiene unos 6 aciertos en prueba: las métricas son muy ruidosas, y más en subgrupos (131 usuarios con muchas interacciones).
- **Sin registro de exposición ni de orden temporal.** No se sabe qué destinos vio el usuario y no eligió, así que los negativos son supuestos; y sin fechas reales, la partición es aleatoria por usuario y no simula el uso real (recomendar el siguiente viaje con el historial pasado).
- **Conversión sin efecto incremental.** La campaña estima quién iría de todos modos, no a quién convence la promoción.
- **Validación pequeña** (326 usuarios). La elección de hiperparámetros y la calibración por quintiles son en buena parte ruido.

### 5.11 Discusión

**¿Qué aportó la red frente a las referencias?** En **métricas**, nada que se pueda distinguir del azar: su NDCG@10 medio (0,0056) es el más alto entre los modelos con semillas, pero la ventaja sobre el aleatorio son unos 2 aciertos por cada 606 usuarios, y contra la popularidad, kNN y ALS los intervalos pareados incluyen el 0 (Tablas 27 y 28). La **variabilidad entre semillas** (desviación 0,0020, de 0,0021 a 0,0090) es mayor que esa ventaja. En **cómputo** la red es barata en este problema (15 s de búsqueda y 14 s para las 30 semillas, en CPU), del mismo orden que ALS y con la cuarta parte de sus parámetros (8 100 frente a 31 984), aunque la popularidad, con 0 parámetros, logra lo mismo en una fracción de segundo. En **interpretabilidad**, la red resulta más legible de lo esperado: el t-SNE muestra que ordena por tipo y `Popularity`, y sus listas se explican por el perfil y el historial; pero esa misma estructura es la que llena el top-10 con un solo lugar. Para el **negocio**, la red aporta dos capacidades que las referencias por ID no tienen: puntúa clientes nuevos solo con su perfil y puede recomendar destinos sin interacciones (17,1 % de sus recomendaciones). El control positivo muestra que, cuando hay señal, la red sí la aprende (4,1 veces el azar frente a 1,7–2,8 de las referencias por ID). Con estos datos **la red no justifica su complejidad**: recomendamos el contenido por preferencias declaradas para usuarios nuevos y no tomar decisiones de producto con estos modelos hasta tener datos reales de la empresa.

Aprendizajes:

1. **Revisar si los datos son reales antes de modelar.** Contar valores distintos por columna (5 lugares, 20 nombres, 3 fechas, 3 textos) tomó minutos y cambió la lectura de todo el módulo.
2. **Un resultado nulo necesita un control positivo.** Sin plantar una señal no habríamos podido distinguir "los datos no tienen señal" de "la tubería tiene un error".
3. **La referencia correcta es el azar con su variabilidad.** Comparar contra un solo número del aleatorio habría hecho ver como ganancia lo que es ruido; las 30 semillas y los intervalos pareados lo evitan.
4. **Elegir el máximo de estimaciones ruidosas infla el resultado.** La campaña prometía 29 conversiones y en prueba el grupo convirtió menos que la base: estimar, elegir y verificar en conjuntos distintos.
5. **La unidad de evaluación debe ser la del negocio.** Acertar el lugar con otro ID cuenta como fallo; la empresa vende lugares, no IDs.
6. **Las variables de contenido definen la geometría del embedding.** Con interacciones sin señal, la red aprende la estructura del contenido (tipo y `Popularity`), y eso sirve para el arranque en frío pero concentra las recomendaciones.
7. **Acertar igual no es recomendar igual.** Modelos con el mismo NDCG van de 1,2 % a 55 % de cobertura; la concentración y la capacidad de las rutas deben medirse junto con la precisión.

## 6. Aplicación web

La aplicación integra los tres módulos y está desplegada en Streamlit Community Cloud: <https://trabajo3-redes-neuronales-3qehatvmbcca7ztcd63fg7.streamlit.app/>. El código está en `app/` y se ejecuta en local con `uv run streamlit run app/app.py`. Trabaja **solo con los modelos y resultados guardados** en el repositorio, sin reentrenar nada, así que responde en segundos y da los mismos números que este informe. Las dependencias del despliegue están en `app/requirements.txt` (PyTorch solo para CPU). Tiene tres pestañas:

- **Demanda y operación (módulo 1).** Se elige la ruta y se ve el pronóstico a 30 días con su banda P90. Se puede usar la red guardada o el periodo de prueba, donde se ve también la demanda real. Debajo aparecen la flota y los conductores necesarios por día. El usuario puede cambiar el cuantil, la ocupación objetivo, la clase de vehículo, las horas de operación y el tiempo de ciclo, y el plan se recalcula con las fórmulas de la sección 3.10. Así se pueden hacer los ajustes discutidos en las limitaciones, como un ciclo más largo para Cali → Puebloviejo.
- **Conducción distractiva (módulo 2).** El usuario sube una foto o elige una de prueba. La aplicación muestra la probabilidad de cada clase, si se dispara la alerta según el umbral elegido y el mapa Grad-CAM de la zona de la imagen que sostuvo la predicción. Usa la red de transferencia guardada, y si no existe pasa a la red convolucional o a la regresión logística.
- **Recomendación (módulo 3).** Para un usuario existente muestra su historial y sus K destinos recomendados. Para un perfil nuevo (arranque en frío) recomienda a partir de una lista de preferencias.

La aplicación también enlaza a este reporte, al repositorio y a los videos. Si faltan los resultados de un módulo, su pestaña indica qué notebook hay que ejecutar.

## 7. Ética

**Manejo de datos y privacidad.**

- *Módulo 1.* Los datos son registros agregados de despachos por terminal, publicados por la Superintendencia de Transporte en Datos Abiertos. No identifican a pasajeros ni a conductores, así que el riesgo de privacidad es bajo.
- *Módulo 2.* Trabaja con **fotos de personas reales** dentro de un vehículo, que son datos personales. Un sistema así exige autorización informada de cada conductor para la captura y el tratamiento de su imagen (Ley 1581 de 2012), finalidad limitada a la seguridad vial, y retención mínima. Lo ideal es procesar en el dispositivo y guardar solo los eventos de alerta, no video continuo. La empresa debe decidir y comunicar quién ve esas imágenes y si pueden usarse en procesos disciplinarios. Las imágenes públicas que usamos se tratan solo con fines académicos, y en el repositorio están únicamente las procesadas que publicaron sus autores.
- *Módulo 3.* Los datos son sintéticos y no hay personas reales detrás. En producción el sistema usaría historiales de viaje y preferencias de clientes, que también son datos personales y revelan hábitos y lugares. Habría que pedir consentimiento, permitir que el cliente vea y borre su perfil, y no usar variables sensibles (por ejemplo, tener hijos) para discriminar precios.

**Sesgos de los conjuntos de datos.**

- *Módulo 1.* Hay un sesgo de cobertura: las terminales que no reportan, o que reportan mal (la de Sibaté o el año 2024), quedan invisibles o distorsionadas. La demanda está censurada por la oferta, así que en los picos el modelo ve menos pasajeros de los que hubo.
- *Módulo 2.* Las imágenes vienen de **26 conductores** de un solo concurso, con una sola cámara y un solo tipo de vehículo. No hay forma de saber si el modelo funciona igual con otros tonos de piel, edades, gafas, iluminación nocturna o cabinas de bus. El 9 % de imágenes de otro origen ya muestra una caída de desempeño. Un modelo que falla más con ciertos grupos de conductores genera alertas injustas sobre ellos.
- *Módulo 3.* Al ser sintéticos, los datos no tienen sesgos sociales reales, pero sí uno estructural: la red concentra sus recomendaciones en pocos lugares. En producción eso favorecería a los destinos ya populares y dejaría por fuera a los pequeños.

**Riesgos de cada sistema si se implementara.**

- *Módulo 1.* Si se subdimensiona la flota, quedan pasajeros en la terminal y los conductores trabajan de más. Si se sobredimensiona, hay costo ocioso. El plan se debe revisar contra la norma de jornada y descanso (sección 3.10), y el modelo debe vigilar la cobertura del reporte antes de cada reentrenamiento.
- *Módulo 2.* Un **falso negativo** deja pasar una distracción, y una alerta automática puede generar exceso de confianza. Un **falso positivo** repetido produce fatiga de alarmas y desconfianza del conductor. El mayor riesgo es usar el sistema para vigilar y sancionar en lugar de prevenir. Recomendamos que la alerta sea primero un aviso al propio conductor, que cualquier consecuencia laboral pase por revisión humana y que no se despliegue sin validarlo con imágenes de la flota real.
- *Módulo 3.* Recomendaciones sin señal real pueden presentarse como "personalizadas" y engañar al cliente. Llenar las rutas con los mismos destinos puede saturar lugares y rutas. Antes de decir que el sistema personaliza, la empresa debe medirlo con datos propios.

## 8. Uso de inteligencia artificial

Usamos asistentes de IA (Claude Code y Gemini) para escribir código, revisar resultados, buscar normas y redactar. La regla de trabajo fue que **todo número del informe sale de un notebook ejecutado** y **toda norma o referencia se verifica en su texto oficial o en su DOI**. La IA propone, y nosotros ejecutamos y verificamos.

Algunos prompts usados al cerrar el trabajo, copiados literalmente:

1. Para contrastar normas: *"busca esas fuentes y contrasta la información con lo que tenemos"*, después de pegar la respuesta de Gemini sobre la jornada de los conductores. **Impacto:** al revisar el texto oficial descubrimos que las cifras de conducción atribuidas a la Resolución 315 de 2013 no están en esa norma (Hallazgo M1-3). La justificación de $$J_{max}$$ se apoyó solo en lo verificado.
2. Para los festivos: *"mira la ley aca, segun lo que s son 18 festivos de esa ley y otro que se agrego para un total de 19"*. **Impacto:** se comprobó festivo por festivo contra la Ley 51 de 1983 y se identificó la Ley 2578 de 2026.
3. Para el despliegue: *"ayudame a desplegarla en streamlit que es lo que piden"*. **Impacto:** se separaron las dependencias de la aplicación (`app/requirements.txt`) de las de los notebooks, y el despliegue pasó de instalar Jupyter y todo lo demás a instalar solo lo necesario.

Prompts principales del módulo 2 (Claude Code), copiados literalmente:

4. *"ya entrpe a classroom baja de ahi lo que falte, sii usa gpu"*. **Impacto:** el agente bajó el conjunto, verificó su sha256, construyó la tubería de datos y la partición, y escribió `m2lib.py`, `m2exp.py` y los notebooks. Al revisar las resoluciones y los nombres de archivo encontró que el 91 % de las imágenes son de State Farm, y pasar el aumento de datos a la GPU bajó cada época de 55 a 10 segundos. También dejó dos errores propios que se cazaron al contrastar con los datos (hallazgos M2-1 y M2-2).
5. *"ayudame con la seccion del modulo 2 y las secciones grupales"*. **Impacto:** borradores de texto a partir de los resultados guardados en `results/`, revisados contra las tablas antes de publicarlos.

Los pedidos con que arrancó cada módulo (los de los módulos 2 y 3 los generó la IA en la primera sesión, y cada integrante los usó con su asistente; traducidos del inglés y resumidos; el del módulo 1 está parafraseado a partir del prompt original):

6. **Módulo 1:** *"Con base en el enunciado, implementa el módulo 1 en notebooks: descarga los datos de despachos, arma las series diarias por ruta, compara modelos de referencia con redes neuronales para pronosticar 30 días (con un P90) y calcula la flota y los conductores. Deja los parámetros en un archivo de configuración."* **Impacto:** dio la estructura de los cinco notebooks y de `m1lib.py`. También introdujo la regla de días con reporte del Hallazgo M1-1, que se corrigió con: *"Cuenta un día como reportado solo si llegaron suficientes registros, deja los huecos largos como datos faltantes en vez de ceros, no los uses en el entrenamiento ni en las métricas, y anótalo en el reporte."*
7. **Módulo 2:** *"Usa el Multi-Class Driver Behavior Image Dataset (Mendeley) y lee el artículo para saber qué aumento de datos se aplicó antes de publicarlo. Notebooks: 01 datos y análisis exploratorio (incluye detectar casi duplicados); 02 partición entrenamiento/validación/prueba sin fuga; 03 referencia: regresión logística sobre características preentrenadas congeladas; 04 red convolucional desde cero y 05 red preentrenada con ajuste fino… Lleva un registro de los prompts en que la IA se equivocó, para la cacería de la alucinación."* **Impacto:** pedir explícitamente la detección de casi duplicados y la partición sin fuga llevó a descubrir que el 91 % de las imágenes venían de *State Farm* y a partir por conductor (sección 4).
8. **Módulo 3 y aplicación:** *"Conjunto de datos: Travel Recommendation Dataset de Kaggle… Indica si los datos son reales o sintéticos… 04 recomendador neuronal (NCF o dos torres) que use al menos una variable de contenido… Luego construye la aplicación web en `app/` (preferiblemente Streamlit) que cargue los modelos guardados de los tres módulos sin reentrenar…"* **Impacto:** la pregunta sobre si los datos eran reales llevó a revisar la fuente y encontrar que son sintéticos, lo que cambió la lectura de todo el módulo (sección 5). La condición de no reentrenar en la aplicación obligó a guardar todos los modelos.

**Discusión del impacto.** La IA aceleró mucho el código repetitivo (bucles de entrenamiento, búsqueda de hiperparámetros, 30 semillas, figuras) y la redacción. También introdujo errores que solo vimos al revisar con cuidado: la regla de "día con reporte" que convertía en ceros un año de datos faltantes (Hallazgo M1-1), el supuesto de que todas las rutas tenían regreso (M1-2) y normas mal atribuidas (M1-3). El patrón común es que la IA produce algo **plausible y bien escrito** que falla en un detalle del mundo real que no podía conocer o no verificó. Lo que más pesó en la calidad final no fue el código generado, sino los controles: contar registros por fuente, revisar si los datos eran reales, usar un control positivo, comparar en los mismos casos y leer la norma original.

## 9. Cacería de la alucinación

<div class="pendiente">Contiene los hallazgos de los módulos 1 y 2. Falta al menos uno del módulo 3.</div>

### Hallazgo M1-1: "si el sistema reportó algo ese día, la ruta tuvo cero pasajeros"

- **Categoría:** código (preprocesamiento defectuoso) y datos del mundo real.
- **Prompt utilizado:** "Lee el PDF del enunciado e inicia el proyecto… Usa notebooks para el código. No completes todo el proyecto: divídelo en 3 partes secuenciales e implementa la primera (módulo 1: pronóstico de demanda y flota)…" (traducido del inglés y resumido; los fragmentos omitidos se marcan con …). La función salió de esa primera sesión. La corrección se pidió con: "Sí, aplícalo así y anótalo en el reporte del blog."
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

### Hallazgo M1-2: todos los sentidos de regreso existen

- **Categoría:** código y datos del mundo real.
- **Prompt utilizado:** el mismo de la primera sesión, donde se escribió `incluir_regreso`: "Lee el PDF del enunciado e inicia el proyecto… Usa notebooks para el código. No completes todo el proyecto: divídelo en 3 partes secuenciales e implementa la primera (módulo 1: pronóstico de demanda y flota)…" (traducido del inglés y resumido; los fragmentos omitidos se marcan con …).
- **Qué asumía el código:** que cada ruta principal tiene su serie de regreso y que se podía indexar `serie[ruta]` para las 10 series.
- **Evidencia:** la API devuelve 0 registros para 05615 → 05001, 47570 → 76001 y 25740 → 11001, así que el notebook 01 fallaba con `KeyError: '05615-05001'`.
- **Corrección:** las rutas sin datos se listan y se descartan, y para ellas la flota supone regreso simétrico (sección 3.10).
- **Lección:** verificar con una consulta de conteo que cada serie pedida existe antes de construir sobre ella.

### Hallazgo M1-3: normas de jornada de conductores atribuidas a la resolución equivocada

- **Categoría:** datos del mundo real (cita normativa inventada o mal atribuida).
- **Prompt utilizado (reconstruido; no se guardó el original):** "¿Cuántas horas puede trabajar al día un conductor de transporte público intermunicipal en Colombia?"
- **Respuesta relevante de la IA:** Gemini afirmó que, "por seguridad vial y prevención de la fatiga (Resolución 315 de 2013…)", la conducción máxima es de 10 h diarias y 60 h semanales, con pausas de 15 minutos cada 2 horas y sin superar 4 horas continuas al volante.
- **Cómo lo verificamos:** leímos el texto compilado de la Resolución 315 de 2013. Sus nueve artículos tratan de la revisión técnico-mecánica, el mantenimiento, el protocolo de alistamiento, las reparaciones en vía, el segundo conductor, las terminales y el transporte escolar. No contiene ninguna de esas cifras. Sobre conductores solo exige un segundo conductor en recorridos de más de 8 horas (art. 6). En cambio, la reducción a 42 h semanales por la Ley 2101 de 2021 sí se confirmó en el texto oficial.
- **Corrección:** el informe cita solo lo verificado en el texto oficial (Ley 2101 y art. 6 de la Resolución 315). Las cifras de 10 h, 60 h y pausas no se usan.
- **Lección:** una respuesta que mezcla una norma real (Ley 2101) con cifras plausibles atribuidas a otra norma real es difícil de detectar. Cada número normativo se debe buscar en el texto oficial de la norma que se cita, no solo comprobar que la norma existe.

### Hallazgo M2-1: un umbral de "imágenes casi iguales" que une a personas distintas

- **Categoría:** código (fuga de información y partición defectuosa) y conceptos.
- **Prompt utilizado:** *"ya entrpe a classroom baja de ahi lo que falte, sii usa gpu"* (Claude Code, 24-11-2026). A partir de él, el agente escribió la configuración de la partición.
- **Respuesta relevante de la IA:** la primera versión de `config/modulo2.yaml` decía:

  ```yaml
  particion:
    # grupos de imágenes casi iguales (misma escena): nunca se separan entre particiones
    umbral_similitud: 0.92     # coseno entre características de la red preentrenada
  ```

  El valor 0,92 no salió de ninguna medición.
- **Cómo lo sospechamos:** al agrupar con ese umbral (componentes conexas), **6 499 de las 7 276 imágenes** quedaron en un solo grupo, y así no se puede partir en tres conjuntos. El cuantil 5 % del coseno con la vecina más parecida era 0,945: casi toda imagen tenía una "gemela" por encima de 0,92.
- **Evidencia:** con los conductores de State Farm como verdad conocida (Figura 17), la vecina más parecida **del mismo conductor** tiene coseno mediano 0,980, y la **de otro conductor** llega hasta 0,952. Un umbral de 0,92 declara "casi iguales" a personas distintas en el mismo carro, y las cadenas de esos pares unen el conjunto entero.
- **Corrección:** el umbral se fijó en **0,96**, por encima del máximo entre conductores distintos, y los grupos parten de los conductores de State Farm (sección 4.4). La verificación da 0 pares casi iguales entre particiones (Tabla 13).
- **Lección:** un umbral de similitud se calibra con pares cuya respuesta se conoce (mismo y distinto conductor), no se elige porque "suena alto". Y con agrupamiento por cadenas, un umbral un poco bajo no produce un error pequeño: une todo.

### Hallazgo M2-2: "giro es en realidad alcanzar algo atrás"

- **Categoría:** datos del mundo real (características del conjunto).
- **Prompt utilizado:** el mismo del hallazgo M2-1.
- **Respuesta relevante de la IA:** tras cruzar los nombres con State Farm, el agente afirmó: *"la clase "turning" (girar) es en realidad la c7 de State Farm, "estirarse hacia atrás": la etiqueta no corresponde a lo que muestra la foto."*
- **Cómo lo sospechamos:** la afirmación se basaba en las 1 187 imágenes que sí se cruzaron con State Farm, pero la clase tiene 1 339. Las otras 152 no estaban en la lista de State Farm, así que nada decía qué mostraban.
- **Evidencia:** la cuadrícula de ejemplos con imágenes de los dos orígenes (Figura 14): las de otro origen muestran al conductor **girando el volante**, con el cuerpo hacia adelante.
- **Corrección:** el reporte dice que *giro* mezcla dos comportamientos según el origen (sección 4.2 y Tabla 11), y la hipótesis H3 se formuló así.
- **Lección:** una conclusión sobre una clase completa se verifica en **toda** la clase, no solo en la parte que se pudo cruzar. Mirar una muestra de cada subgrupo habría evitado el error.

## 10. Conclusiones

1. **Las redes neuronales no son automáticamente mejores.** Solo en visión (módulo 2), donde hay estructura espacial compleja y se puede partir de un modelo preentrenado, la red superó con claridad a la referencia. En series de tiempo empató con Holt-Winters. En recomendación, con datos sintéticos, ningún modelo superó al azar.
2. **Lo que decidió los resultados fue entender los datos.** Un año de reportes faltantes (módulo 1), un conjunto de imágenes que en un 91 % venía de otro concurso (módulo 2) y unos datos de viajes sintéticos (módulo 3) cambiaron más las conclusiones que cualquier hiperparámetro.
3. **La comparación justa exige cuidar la referencia.** Las mismas particiones, los mismos casos de evaluación, presupuesto de búsqueda explícito y 30 semillas evitaron declarar ganadores por azar o por referencias mal ajustadas.
4. **La utilidad para el negocio está en la decisión, no en la métrica.** El P90 calibrado para dimensionar la flota, el umbral de alerta elegido por costo y la cobertura del catálogo importan más que el MAE, la exactitud o el NDCG.
5. **Siguientes pasos.** Medir el tiempo de ciclo real por ruta y validar el destino de Cali → Puebloviejo; validar el detector con imágenes de la flota de la empresa antes de comprar equipos; y recolectar interacciones reales antes de tomar decisiones de producto con el recomendador.

## Referencias

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, 111529. https://doi.org/10.1016/j.dib.2025.111529

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv. https://doi.org/10.48550/arXiv.2107.13462

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. Función Pública. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de Colombia. (2012). *Ley 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*. Diario Oficial No. 48.587. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=49981

Congreso de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se dictan otras disposiciones*. Diario Oficial No. 51.736. https://cancilleria.gov.co/normograma/compilacion/docs/ley_2101_2021.htm

Congreso de Colombia. (2026). *Ley 2578 de 2026, por medio de la cual se vincula a la Nación en el homenaje al municipio de Chiquinquirá en el departamento de Boyacá, como destacado Centro Turístico Religioso, Histórico y Cultural, y se dictan otras disposiciones*. https://normograma.mincultura.gov.co/mincultura/compilacion/docs/pdf/2026/leyes_pdf/LEY-2578-DE-2026.pdf

Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. En *Proceedings of the 10th ACM Conference on Recommender Systems* (pp. 191–198). ACM. https://doi.org/10.1145/2959100.2959190

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Departamento Administrativo Nacional de Estadística. (2025). *DIVIPOLA - Códigos municipios* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/gdxc-w37w

Gardner, E. S., Jr., & McKenzie, E. (1985). Forecasting trends in time series. *Management Science, 31*(10), 1237–1246. https://doi.org/10.1287/mnsc.31.10.1237

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *2019 IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. En *2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 448–456). PMLR. https://proceedings.mlr.press/v37/ioffe15.html

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. En *5th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1608.03983

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *The Bulletin of Mathematical Biophysics, 5*(4), 115–133. https://doi.org/10.1007/BF02478259

Mehra, A. (2024). *Travel Recommendation Dataset (India Travel Recommender System Dataset)* (Versión 1) [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. En *Advances in Neural Information Processing Systems 26* (pp. 3111–3119). https://doi.org/10.48550/arXiv.1310.4546

Ministerio de Transporte. (2013). *Resolución 315 de 2013, por la cual se adoptan unas medidas para garantizar la seguridad en el transporte público terrestre automotor y se dictan otras disposiciones*. Diario Oficial No. 48.697. https://normativa.colpensiones.gov.co/compilacion/docs/resolucion_mintransporte_0315_2013.htm

Ministerio de Transporte. (2015). *Decreto 1079 de 2015, por medio del cual se expide el Decreto Único Reglamentario del Sector Transporte*. Función Pública. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=77889

Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. En *Proceedings of the 27th International Conference on Machine Learning* (pp. 807–814). Omnipress.

Prechelt, L. (1998). Early stopping — but when? En G. B. Orr & K.-R. Müller (Eds.), *Neural networks: Tricks of the trade* (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3

Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking from implicit feedback. En *Proceedings of the Twenty-Fifth Conference on Uncertainty in Artificial Intelligence* (pp. 452–461). AUAI Press. https://doi.org/10.48550/arXiv.1205.2618

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*(6088), 533–536. https://doi.org/10.1038/323533a0

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. En *Proceedings of the 10th International Conference on World Wide Web* (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *2017 IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html

State Farm. (2016). *State Farm Distracted Driver Detection* [Competencia y conjunto de datos]. Kaggle. https://www.kaggle.com/c/state-farm-distracted-driver-detection

Superintendencia de Transporte. (2021). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6

Sutskever, I., Martens, J., Dahl, G., & Hinton, G. (2013). On the importance of initialization and momentum in deep learning. En *Proceedings of the 30th International Conference on Machine Learning* (Vol. 28, pp. 1139–1147). PMLR. https://proceedings.mlr.press/v28/sutskever13.html

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. En *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*(86), 2579–2605.

Volkovs, M., Yu, G., & Poutanen, T. (2017). DropoutNet: Addressing cold start in recommender systems. En *Advances in Neural Information Processing Systems 30* (pp. 4957–4966).

Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., & Chi, E. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. En *Proceedings of the 13th ACM Conference on Recommender Systems* (pp. 269–277). ACM. https://doi.org/10.1145/3298689.3346996
