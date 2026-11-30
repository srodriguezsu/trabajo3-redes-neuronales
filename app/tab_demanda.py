"""Pestaña del Módulo 1: pronóstico a 30 días por ruta con banda P90, flota y conductores.

Usa lo que guardan los notebooks del módulo, sin reentrenar:
- data/processed/pred_todos.parquet (pronósticos de prueba de todos los modelos, notebook 04)
- models/m1_config_final.json y models/m1_<familia>.pt (red guardada, notebook 04)
- data/processed/{series_diarias,calendario}.parquet y rutas.csv (notebook 01)
- las fórmulas de flota y conductores de m1lib.py (las mismas del notebook 05)
"""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

from comun import CFG_APP, M1_DIR, cargar_config, faltantes

PROC, MOD = M1_DIR / "data" / "processed", M1_DIR / "models"
F_PRED, F_SERIE, F_CAL, F_RUTAS = (PROC / "pred_todos.parquet", PROC / "series_diarias.parquet",
                                   PROC / "calendario.parquet", PROC / "rutas.csv")


@st.cache_data
def _datos():
    pred = pd.read_parquet(F_PRED) if F_PRED.exists() else None
    serie = pd.read_parquet(F_SERIE) if F_SERIE.exists() else None
    cal = pd.read_parquet(F_CAL) if F_CAL.exists() else None
    rutas = pd.read_csv(F_RUTAS, dtype=str) if F_RUTAS.exists() else None
    return pred, serie, cal, rutas


@st.cache_resource
def _red(familia: str, n_rutas: int, n_cal: int):
    import torch

    import m1lib as m1

    cfg = cargar_config("modulo1")
    p = json.load(open(MOD / "m1_config_final.json"))[familia]
    red = m1.construir_red(p["tipo"], int(p["ventana"]), cfg["pronostico"]["horizonte"], n_cal, n_rutas,
                           int(p["capas"]), int(p["unidades"]), float(p["dropout"]))
    red.load_state_dict(torch.load(MOD / f"m1_{familia}.pt", map_location="cpu"))
    return red.eval(), p


def pronostico_futuro(familia: str, ruta: str, serie, cal, rutas) -> pd.DataFrame:
    """30 días después del último dato observado, con la red guardada. Reproduce la entrada de
    m1lib.ventanas: ventana de demanda escalada por la media de entrenamiento + calendario futuro."""
    import m1lib as m1

    cfg = cargar_config("modulo1")
    H = cfg["pronostico"]["horizonte"]
    rutas_ida = rutas.loc[rutas.sentido == "ida", "ruta"].tolist()
    red, p = _red(familia, len(rutas_ida), cal.shape[1])
    escala = serie[rutas_ida].loc[:pd.Timestamp(cfg["datos"]["inicio_validacion"]) - pd.Timedelta(days=1)].mean()
    t = serie.index.max()
    fut = pd.date_range(t + pd.Timedelta(days=1), periods=H)
    xf = cal.reindex(fut)
    if xf.isna().any().any():
        raise ValueError(f"el calendario no cubre {fut[0].date()}–{fut[-1].date()}")
    v = int(p["ventana"])
    xh = (serie[ruta].values[-v:] / escala[ruta])[None, :, None].astype(np.float32)
    datos = (xh, xf.values[None].astype(np.float32), None, np.array([escala[ruta]], np.float32),
             np.array([rutas_ida.index(ruta)]), None)
    pred, q = m1.predecir(red, datos)
    return pd.DataFrame({"fecha": fut, "pred": pred[0], "q_alto": q[0], "y": np.nan})


def cuantil(pred, q_alto, tau: float, tau_modelo: float):
    """Cuantil τ aproximado. La red solo estima la media y el P90 (τ_modelo); para otros τ se supone
    una distribución normal con media `pred` y desviación (P90 − media)/z_0.9. τ = τ_modelo
    reproduce exactamente la salida del modelo."""
    z = norm.ppf(tau) / norm.ppf(tau_modelo)
    return np.clip(pred + z * (q_alto - pred), 0, None)


def plan_flota(dem, demanda_regreso, op: dict, capacidad: float, ocupacion: float, horas: float, ciclo: float):
    import m1lib as m1

    d_ida = m1.despachos_requeridos(dem, capacidad, ocupacion)
    d_reg = m1.despachos_requeridos(demanda_regreso, capacidad, ocupacion)
    vueltas = m1.vueltas_por_vehiculo(horas, ciclo)
    veh = m1.vehiculos_requeridos(d_ida, d_reg, vueltas)
    cond = m1.conductores_requeridos(veh, horas, op["jornada_conductor"]["horas_max_dia"], op["ausentismo"],
                                     op["dias_trabajo_semana"])
    return d_ida, d_reg, vueltas, veh, cond


def mostrar():
    cfg = cargar_config("modulo1")
    op = cfg["operacion"]
    tau_modelo = cfg["pronostico"]["cuantil_alto"]
    pred_todos, serie, cal, rutas = _datos()
    fam = CFG_APP["demanda"]["familia_red"]
    hay_red = not faltantes([MOD / "m1_config_final.json", MOD / f"m1_{fam}.pt", F_SERIE, F_CAL, F_RUTAS])
    if pred_todos is None and not hay_red:
        st.warning("Faltan los resultados del Módulo 1. Ejecute los notebooks 01–04 de `modulo1_demanda/notebooks/` "
                   "para generar:\n\n" + "\n".join(f"- `{f}`" for f in
                                                   faltantes([F_PRED, F_SERIE, F_CAL, F_RUTAS, MOD / "m1_config_final.json",
                                                              MOD / f"m1_{fam}.pt"])))
        return

    fuentes = []
    if hay_red:
        fuentes.append("Próximos 30 días (red guardada)")
    if pred_todos is not None:
        fuentes.append("Periodo de prueba: pronóstico vs. real")
    c1, c2 = st.columns([2, 3])
    fuente = c1.radio("Pronóstico", fuentes, help="El periodo de prueba permite comparar con la demanda real.")
    if rutas is not None:
        ida = rutas[rutas.sentido == "ida"]
        nombres = dict(zip(ida.ruta, ida.nombre))
    else:
        nombres = {r: r for r in sorted(pred_todos.ruta.unique())}
    if fuente.startswith("Periodo"):
        nombres = {r: n for r, n in nombres.items() if r in set(pred_todos.ruta)}
    ruta = c2.selectbox("Ruta", list(nombres), format_func=lambda r: nombres[r])

    if fuente.startswith("Próximos"):
        try:
            g = pronostico_futuro(fam, ruta, serie, cal, rutas)
            st.caption(f"Red «{fam}» guardada; último dato observado: {serie.index.max().date()}.")
        except Exception as e:  # p. ej. modelo entrenado en modo demostración con otras rutas
            st.error(f"No se pudo usar la red guardada: {e}")
            return
    else:
        modelos = sorted(pred_todos.modelo.unique())
        a, b = st.columns(2)
        modelo = a.selectbox("Modelo", modelos, index=modelos.index("secuencial") if "secuencial" in modelos else 0)
        origenes = sorted(pd.to_datetime(pred_todos.loc[pred_todos.ruta == ruta, "origen"].unique()))
        origen = b.select_slider("Origen (último día observado)", origenes, value=origenes[-1],
                                 format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
        g = pred_todos[(pred_todos.modelo == modelo) & (pred_todos.ruta == ruta) &
                       (pd.to_datetime(pred_todos.origen) == pd.Timestamp(origen))].sort_values("fecha")

    st.markdown("##### Parámetros operativos")
    p1, p2, p3, p4 = st.columns(4)
    tau = p1.slider("Cuantil usado para dimensionar", 0.50, 0.99, float(tau_modelo), 0.01,
                    help=f"La red estima la media y el P{int(tau_modelo * 100)}; otros cuantiles se aproximan con una normal.")
    rho = p2.slider("Ocupación objetivo", 0.50, 1.00, float(op["ocupacion_objetivo"]), 0.01)
    clases = op["capacidad_por_clase"]
    clase = p3.selectbox("Clase de vehículo", list(clases), index=list(clases).index(op["clase_dimensionamiento"]))
    horas = p4.slider("Horas de operación al día", 8, 24, int(op["horas_operacion"]))
    ciclo = st.number_input("Tiempo de ciclo ida + regreso (horas)", 1.0, 24.0,
                            float(op["tiempo_ciclo_horas"].get(ruta, op["tiempo_ciclo_defecto"])), 0.5)

    g = g.assign(dem=cuantil(g.pred.values, g.q_alto.values, tau, tau_modelo))
    regreso = None
    if rutas is not None and serie is not None:
        par = rutas[(rutas.sentido == "regreso") & (rutas.ruta_par == ruta)]
        if len(par) and par.ruta.iloc[0] in serie:
            rr = par.ruta.iloc[0]
            hasta = pd.Timestamp(g.fecha.min()) - pd.Timedelta(days=1)
            regreso = float((serie[rr] / serie[ruta]).loc[:hasta].tail(365).median())
    dem_reg = g.dem.values * (regreso if regreso is not None else 1.0)
    d_ida, d_reg, vueltas, veh, cond = plan_flota(g.dem.values, dem_reg, op, clases[clase], rho, horas, ciclo)

    base = alt.Chart(g.assign(fecha=pd.to_datetime(g.fecha))).encode(x=alt.X("fecha:T", title=None))
    capas = [base.mark_area(opacity=0.25, color="#4c78a8").encode(
                 y=alt.Y("pred:Q", title="pasajeros por día"), y2="q_alto:Q",
                 tooltip=[alt.Tooltip("fecha:T"), alt.Tooltip("pred:Q", format=",.0f"), alt.Tooltip("q_alto:Q", format=",.0f")]),
             base.mark_line(color="#4c78a8").encode(y="pred:Q"),
             base.mark_line(color="#e45756", strokeDash=[4, 3]).encode(y="dem:Q")]
    if g.y.notna().any():
        capas.append(base.mark_line(color="black", point=True).encode(y="y:Q"))
    st.altair_chart(alt.layer(*capas).properties(height=300), width="stretch")
    st.caption(f"Azul: media pronosticada y banda hasta el P{int(tau_modelo * 100)}. Rojo punteado: demanda con la que se "
               f"dimensiona (cuantil {tau:.2f}).{' Negro: demanda real.' if g.y.notna().any() else ''}")

    m1_, m2_, m3_, m4_ = st.columns(4)
    m1_.metric("Despachos ida (promedio/día)", f"{d_ida.mean():.1f}")
    m2_.metric("Vehículos (pico)", int(veh.max()))
    m3_.metric("Conductores (pico)", int(cond.max()))
    m4_.metric("Vueltas por vehículo y día", vueltas)
    st.caption(("Regreso: demanda de ida × " + f"{regreso:.2f} (mediana del último año)") if regreso is not None
               else "Sin serie de regreso: se supone simétrico (regreso = ida).")
    tabla = pd.DataFrame({"fecha": pd.to_datetime(g.fecha).dt.date, "demanda plan": g.dem.round(0).astype(int),
                          "despachos ida": d_ida.astype(int), "despachos regreso": d_reg.astype(int),
                          "vehículos": veh.astype(int), "conductores": cond.astype(int)})
    barras = alt.Chart(tabla.melt("fecha", ["vehículos", "conductores"], "recurso", "cantidad")).mark_bar().encode(
        x=alt.X("fecha:T", title=None), y=alt.Y("cantidad:Q"), color="recurso:N", xOffset="recurso:N")
    st.altair_chart(barras.properties(height=220), width="stretch")
    with st.expander("Tabla diaria y supuestos"):
        st.dataframe(tabla, hide_index=True)
        st.markdown(f"Capacidad {clase}: **{clases[clase]}** sillas · jornada máxima del conductor: "
                    f"**{op['jornada_conductor']['horas_max_dia']} h** ({op['jornada_conductor']['fuente']}) · "
                    f"ausentismo {op['ausentismo']:.0%} · {op['dias_trabajo_semana']} días de trabajo por semana. "
                    "Valores en `config/modulo1.yaml`.")
