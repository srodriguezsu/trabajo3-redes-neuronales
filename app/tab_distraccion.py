"""Pestaña del Módulo 2: subir una imagen → clase, probabilidades, alerta según el umbral y Grad-CAM.

Usa el primer modelo guardado que exista en modulo2_distraccion/models/ según `config/app.yaml`:
- transfer.pt / cnn.pt (notebook 05 del módulo), cargados con m2exp.cargar_modelo;
- logistica.joblib (referencia): la regresión logística sobre ResNet18 congelada se convierte en la
  última capa de la propia ResNet18 (estandarización + logística son lineales), así también tiene Grad-CAM.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from comun import CFG_APP, cargar_config

NOMBRE_MODELO = {"transfer": "Preentrenada + ajuste fino", "cnn": "Red convolucional desde cero",
                 "logistica": "Regresión logística sobre ResNet18 (referencia)"}


def _disponibles() -> list[str]:
    import m2lib

    archivo = {"transfer": "transfer.pt", "cnn": "cnn.pt", "logistica": "logistica.joblib"}
    return [m for m in CFG_APP["distraccion"]["modelos"] if (m2lib.MODELOS / archivo[m]).exists()]


@st.cache_resource
def _modelo(nombre: str):
    """(red en eval, tipo para Grad-CAM, clases)."""
    import torch

    import m2exp
    import m2lib

    if nombre in ("transfer", "cnn"):
        red, info = m2exp.cargar_modelo(nombre)
        return red.to(m2lib.dispositivo()), info["tipo"], list(info["clases"])
    import joblib

    clases = cargar_config("modulo2")["datos"]["clases"]
    pipe = joblib.load(m2lib.MODELOS / "logistica.joblib")
    esc, lr = pipe[0], pipe[-1]
    # softmax(W (f − μ)/σ + b) = softmax((W/σ) f + (b − W μ/σ)): una capa lineal sobre las 512 características
    red = m2lib.red_preentrenada("resnet18", len(clases), dropout=0.0)   # extractor con pesos de ImageNet
    lin = torch.nn.Linear(512, len(clases))
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(lr.coef_ / esc.scale_, dtype=torch.float32))
        lin.bias.copy_(torch.tensor(lr.intercept_ - (lr.coef_ * esc.mean_ / esc.scale_).sum(1), dtype=torch.float32))
    red.fc = lin
    return red.eval().to(m2lib.dispositivo()), "resnet18", clases


@st.cache_data
def _ejemplos(n: int) -> pd.DataFrame:
    """Algunas imágenes de prueba (no vistas en entrenamiento), repartidas entre clases."""
    import m2lib

    if not (m2lib.PROC / "particion.csv").exists():
        return pd.DataFrame(columns=["archivo", "clase"])
    meta = m2lib.validas()
    meta = meta[meta.particion == "prueba"].sample(frac=1, random_state=0)
    return meta.groupby("clase").head(max(1, n // 5)).sort_values("clase")[["archivo", "clase"]]


def mostrar():
    import torch

    import m2lib

    cfg = cargar_config("modulo2")
    alerta = cfg["alertas"]
    disp = _disponibles()
    if not disp:
        st.warning("No hay modelos guardados en `modulo2_distraccion/models/`. Ejecute `python modulo2_distraccion/m2exp.py logistica` "
                   "(o los notebooks 03–05 del módulo).")
        return
    c1, c2 = st.columns([3, 2])
    nombre = c1.selectbox("Modelo", disp, format_func=lambda m: NOMBRE_MODELO[m])
    umbral = c2.slider("Umbral de alerta sobre P(con alerta)", 0.05, 0.95, float(alerta["umbral"]), 0.05,
                       help="Alerta si la suma de probabilidades de " +
                            ", ".join(m2lib.NOMBRES[c] for c in alerta["con_alerta"]) + " supera el umbral.")
    if nombre == "logistica":
        st.caption("Solo está guardado el modelo de referencia; las redes del módulo aparecerán aquí cuando se entrenen.")

    subida = st.file_uploader("Imagen del conductor (JPG o PNG)", type=["jpg", "jpeg", "png"])
    ej = _ejemplos(CFG_APP["distraccion"]["ejemplos"])
    if subida is None and len(ej):
        elegido = st.selectbox("…o una imagen de ejemplo del conjunto de prueba", ej.archivo.tolist(),
                               format_func=lambda a: f"{m2lib.NOMBRES[a.split('/')[0]]} · {a.split('/')[-1]}")
        im = Image.open(m2lib.PROC / "imagenes" / elegido)
        real = elegido.split("/")[0]
    elif subida is not None:
        im, real = Image.open(subida), None
    else:
        return
    im = m2lib.encajar(ImageOps.exif_transpose(im).convert("RGB"), 224, 168)

    red, tipo, clases = _modelo(nombre)
    x = m2lib.a_tensor(im)
    with torch.no_grad():
        p = torch.softmax(red(x.to(m2lib.dispositivo())).float(), 1)[0].cpu().numpy()
    k = int(p.argmax())
    p_alerta = float(m2lib.prob_alerta(p[None], clases, alerta["con_alerta"])[0])
    mapa, _ = m2lib.gradcam(red, m2lib.capa_gradcam(red, tipo), x[0], k)

    import matplotlib

    calor = matplotlib.colormaps["jet"](mapa)[..., :3]
    mezcla = (0.55 * np.asarray(im) / 255 + 0.45 * calor).clip(0, 1)
    a, b = st.columns(2)
    a.image(im, caption="Imagen (redimensionada a 224 × 168)", width="stretch")
    b.image(mezcla, caption=f"Grad-CAM para «{m2lib.NOMBRES[clases[k]]}» (rojo = más influencia)", width="stretch")

    if p_alerta >= umbral:
        st.error(f"🚨 ALERTA — P(con alerta) = {p_alerta:.2f} ≥ umbral {umbral:.2f}")
    else:
        st.success(f"Sin alerta — P(con alerta) = {p_alerta:.2f} < umbral {umbral:.2f}")
    st.markdown(f"**Clase asignada:** {m2lib.NOMBRES[clases[k]]} ({p[k]:.1%})"
                + (f" · clase real del ejemplo: {m2lib.NOMBRES[real]}" if real else ""))
    df = pd.DataFrame({"clase": [m2lib.NOMBRES[c] for c in clases], "probabilidad": p,
                       "grupo": ["con alerta" if c in alerta["con_alerta"] else "sin alerta" for c in clases]})
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("clase:N", sort=None, title=None),
        color=alt.Color("grupo:N", scale=alt.Scale(domain=["con alerta", "sin alerta"], range=["#e45756", "#54a24b"])),
        tooltip=["clase", alt.Tooltip("probabilidad:Q", format=".1%")]).properties(height=180), width="stretch")
    st.caption("Grad-CAM (Selvaraju et al., 2017): mapas de la última capa convolucional ponderados por el gradiente "
               "de la clase asignada. Sirve para comprobar si el modelo mira al conductor y al teléfono o al fondo.")
