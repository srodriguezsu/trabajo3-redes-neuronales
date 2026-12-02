# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

Redes Neuronales y Algoritmos Bioinspirados · UNAL Medellín · 2026-02. Enunciado: [`docs/enunciado_trabajo3.pdf`](docs/enunciado_trabajo3.pdf).

## Estructura

| Carpeta | Contenido | Parte |
|---|---|---|
| `common/` | Semillas (`seeds.py`) y carga de configuración (`config.py`) compartidas | 1 |
| `config/` | Un YAML por módulo (`modulo1.yaml`, …): hiperparámetros, parámetros operativos, umbrales, K | todos |
| `modulo1_demanda/` | Pronóstico de demanda y flota (notebooks 01–05) | 1 |
| `modulo2_distraccion/` | Clasificación de conducción distractiva | 2 |
| `modulo3_recomendacion/` | Recomendación de destinos (notebooks 01–06, `m3lib.py`) | 3 |
| `app/` | Aplicación web que integra los tres módulos | 3 |

Cada módulo sigue la misma convención: `notebooks/`, `data/{raw,processed,external}`, `models/`, `figures/`.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # crea .venv con versiones fijas (uv.lock)
# alternativa sin uv:
pip install -r requirements.txt
```

## Ejecución

Los notebooks tienen una celda etiquetada `parameters`, así que cada experimento corre con un solo comando y los parámetros se cambian sin editar código:

```bash
uv run papermill modulo1_demanda/notebooks/01_datos_y_series.ipynb /tmp/out.ipynb -p DEMO True --cwd modulo1_demanda/notebooks
```

`--cwd` hace falta en los módulos 1 y 2: sus notebooks ubican la raíz del repositorio a partir del directorio de trabajo. Los del módulo 3 la buscan solos, así que corren desde cualquier carpeta.

Los parámetros largos viven en `config/moduloN.yaml`.

## Módulo 3 — Recomendación de destinos

Datos: *Travel Recommendation Dataset* (Mehra, 2024, Kaggle, versión 1). **Son sintéticos**: la fuente dice que se generó "for educational and research purposes" y el notebook 01 lo confirma (los 1 000 destinos son 5 lugares clonados 200 veces, 20 nombres de usuario, 3 fechas en ciclo, interacciones independientes de las preferencias). Se descargan con `kagglehub` (sin credenciales) y se verifica el SHA-256 de cada CSV; los procesados están en `modulo3_recomendacion/data/processed/`.

| Notebook | Contenido | Demostración |
|---|---|---|
| `01_datos_descripcion` | usuarios, destinos, interacciones, escala, densidad, variables; evidencia de datos sintéticos; cola larga; hipótesis | — |
| `02_particion` | retención por usuario (1 a prueba, 1 a validación), verificación de que no hay fuga | — |
| `03_referencias` | aleatorio, popularidad, kNN de ítems, ALS implícito; búsqueda y 30 semillas | `-p DEMO True` |
| `04_red_neuronal` | dos torres con variables de contenido, BPR/BCE con negativos muestreados, búsqueda aleatoria, 30 semillas, control positivo | `-p DEMO True` (< 10 s) |
| `05_evaluacion` | Precision/Recall/NDCG vs K, cobertura, concentración, pocas vs muchas interacciones, 5 usuarios, t-SNE | — |
| `06_negocio` | arranque en frío simulado, concentración por lugar y cupos, campaña de un destino | `-p MES 6 -p USUARIOS_OBJETIVO 50` |

```bash
uv run papermill modulo3_recomendacion/notebooks/04_red_neuronal.ipynb /tmp/out.ipynb -p DEMO True
```

El notebook 01 necesita internet (descarga); 02–06 corren sin internet con lo versionado. K, la partición, los espacios de búsqueda y los supuestos de negocio están en `config/modulo3.yaml`. Resultado principal: en estos datos ningún modelo se separa con claridad del azar (NDCG@10 ≈ 0.004–0.006), y el control positivo muestra que la misma tubería sí detecta una señal plantada.

## Aplicación web

Desplegada en Streamlit Community Cloud: https://trabajo3-redes-neuronales-3qehatvmbcca7ztcd63fg7.streamlit.app/ (dependencias en `app/requirements.txt`, Python 3.12).

```bash
uv run streamlit run app/app.py
```

Integra los tres módulos con los modelos guardados (no reentrena nada):

- **Demanda y operación**: ruta, pronóstico a 30 días con banda P90 (red guardada o periodo de prueba con la demanda real), flota y conductores; se cambian el cuantil, la ocupación objetivo, la clase de vehículo, las horas de operación y el tiempo de ciclo. Lee `modulo1_demanda/data/processed/pred_todos.parquet`, `models/m1_config_final.json` y `models/m1_<familia>.pt` (notebooks 01–04 del módulo 1) y usa las fórmulas de `m1lib.py`.
- **Conducción distractiva**: subir una imagen (o elegir una de prueba), probabilidad por clase, alerta según el umbral y Grad-CAM. Usa `transfer.pt`, `cnn.pt` o, si aún no existen, `logistica.joblib`. Este último necesita los pesos de ImageNet de ResNet18 (torchvision los descarga una vez, ~45 MB).
- **Recomendación**: usuario existente (historial + top-K) o perfil nuevo a partir de una lista de preferencias.

Los enlaces al reporte, al video promocional y a los videos individuales se configuran en `config/app.yaml`. Si faltan resultados de un módulo, su pestaña dice qué notebook ejecutar.

## Reproducibilidad

- Semilla base `42`; las 30 corridas usan `42..71` (`common/seeds.py`).
- Los datos procesados se versionan; los crudos se descargan con el notebook 01 de cada módulo.
- Tras añadir dependencias: `uv add <pkg> && uv export --no-hashes --no-emit-project -o requirements.txt` y conservar en la primera línea `--extra-index-url https://download.pytorch.org/whl/cpu`.
