"""Pestaña del Módulo 3: usuario existente o perfil nuevo → top-K destinos con su historial.

Usa los modelos guardados por los notebooks 03 y 04 del módulo (m3lib.cargar_modelos), sin reentrenar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from comun import cargar_config, faltantes

ETIQ_MODELO = {"Dos torres": "Dos torres (red neuronal)", "ALS": "ALS (factorización de matrices)",
               "kNN ítems": "kNN de ítems", "Popularidad": "Popularidad"}


@st.cache_resource
def _todo():
    import m3lib as m3

    usuarios, destinos, inter = m3.cargar()
    ctx = m3.Contexto(usuarios, destinos, inter)
    return usuarios, destinos, inter, ctx, m3.cargar_modelos(ctx)


def _top(puntaje: np.ndarray, excluir: np.ndarray, k: int, un_por_lugar: bool, destinos: pd.DataFrame) -> pd.DataFrame:
    import m3lib as m3

    orden = m3.ordenar(puntaje[None], [excluir], k=len(destinos))[0]
    if un_por_lugar:   # el catálogo son 5 lugares × 200 IDs: deja el mejor ID de cada lugar
        orden = destinos.loc[orden].drop_duplicates("nombre").index.to_numpy()
    sel = orden[:k]
    out = destinos.loc[sel, ["destino_id", "nombre", "tipo", "estado", "mejor_epoca", "popularidad"]].copy()
    out["tipo"] = out["tipo"].map(m3.NOMBRES_TIPO)
    out.insert(0, "#", np.arange(1, len(out) + 1))
    out["puntaje"] = puntaje[sel]
    return out.rename(columns={"destino_id": "ID", "mejor_epoca": "mejor época", "popularidad": "Popularity"})


def mostrar():
    import m3lib as m3

    falta = faltantes([m3.PROC / "particion.csv", m3.MODELOS / "dos_torres.pt", m3.MODELOS / "als.npz",
                       m3.MODELOS / "knn.npz", m3.MODELOS / "popularidad.npy"])
    if falta:
        st.warning("Faltan archivos del Módulo 3; ejecute los notebooks 01–04 de `modulo3_recomendacion/notebooks/`:\n\n"
                   + "\n".join(f"- `{f}`" for f in falta))
        return
    cfg = cargar_config("modulo3")
    usuarios, destinos, inter, ctx, modelos = _todo()

    st.info("Datos **sintéticos** (Kaggle, «generated for educational and research purposes»): 1 000 IDs que son 5 lugares "
            "clonados, y las interacciones no siguen las preferencias. En prueba, ningún modelo supera con claridad al azar "
            "(notebook 05). La pestaña muestra cómo funcionaría el sistema, no recomendaciones validadas.", icon="ℹ️")
    modo = st.radio("Cliente", ["Usuario existente", "Perfil nuevo"], horizontal=True)
    c1, c2 = st.columns(2)
    un_por_lugar = c2.toggle("Un destino por lugar", value=True,
                             help="Sin esto, el top suele repetir el mismo lugar con distintos IDs.")
    k = c1.slider("K (destinos a mostrar)", 1, 5 if un_por_lugar else 20, min(cfg["evaluacion"]["K"], 5 if un_por_lugar else 20))

    if modo == "Usuario existente":
        n_int = inter.groupby("usuario").size()
        opciones = n_int.sort_values(ascending=False).index.tolist() + \
            [u for u in usuarios.usuario if u not in n_int.index]
        def etiqueta(u):
            r = usuarios.loc[u]
            return (f"Usuario {r.usuario_id} · {' + '.join(m3.NOMBRES_TIPO[t] for t in r.preferencias.split('|'))} · "
                    f"{int(n_int.get(u, 0))} interacciones")
        u = st.selectbox("Usuario", opciones, format_func=etiqueta)
        nombre_mod = st.selectbox("Modelo", list(ETIQ_MODELO), format_func=ETIQ_MODELO.get)
        r = usuarios.loc[u]
        st.markdown(f"**Perfil:** prefiere {' y '.join(m3.NOMBRES_TIPO[t] for t in r.preferencias.split('|'))} · "
                    f"{'mujer' if r.genero == 'Female' else 'hombre'} · {r.adultos} adulto(s), {r.ninos} niño(s)")
        hist = inter[inter.usuario == u].merge(destinos.drop(columns="destino_id"), on="item")
        izq, der = st.columns(2)
        with izq:
            st.markdown("**Historial**")
            if len(hist):
                h = hist[["destino_id", "nombre", "tipo", "fuente", "calificacion", "fecha"]].copy()
                h["tipo"] = h["tipo"].map(m3.NOMBRES_TIPO)
                st.dataframe(h.rename(columns={"destino_id": "ID", "calificacion": "calificación"}), hide_index=True)
            else:
                st.caption("Sin historial: el modelo neuronal usa solo el perfil (ID desconocido).")
        mod = modelos[nombre_mod]
        if not ctx.conocido_u[u] and nombre_mod != "Dos torres":
            st.caption(f"{ETIQ_MODELO[nombre_mod]} no tiene información de este usuario: su lista equivale a la popularidad o al azar.")
        puntaje = mod.puntuar(np.array([u]))[0]
        excluir = hist["item"].to_numpy()
        with der:
            st.markdown(f"**Top-{k} recomendado** ({ETIQ_MODELO[nombre_mod]})")
            top = _top(puntaje, excluir, k, un_por_lugar, destinos)
            st.dataframe(top.style.format({"Popularity": "{:.2f}", "puntaje": "{:.3f}"}), hide_index=True)
        prefs = r.preferencias.split("|")
    else:
        c3, c4, c5, c6 = st.columns([3, 1.2, 1, 1])
        prefs = c3.multiselect("Tipos de destino que le gustan", m3.TIPOS, default=["Beach", "Historical"],
                               format_func=m3.NOMBRES_TIPO.get)
        genero = c4.radio("Género", ["Female", "Male"], format_func={"Female": "Mujer", "Male": "Hombre"}.get)
        adultos = c5.number_input("Adultos", 1, 6, 2)
        ninos = c6.number_input("Niños", 0, 6, 0)
        estrategia = st.radio("Estrategia para un cliente sin historial",
                              ["Dos torres (solo perfil)", "Contenido (preferencias declaradas)"], horizontal=True,
                              help="Las dos se comparan en el notebook 06 (arranque en frío).")
        if not prefs:
            st.caption("Elija al menos un tipo de destino.")
            return
        if estrategia.startswith("Dos"):
            puntaje = modelos["Dos torres"].puntuar_perfil(m3.rasgos_perfil(prefs, genero, adultos, ninos))[0]
        else:
            puntaje = m3.ContenidoPreferencias(usuarios, destinos).puntuar_preferencias(prefs)
        st.markdown(f"**Top-{k} para el perfil nuevo** ({estrategia})")
        top = _top(puntaje, np.empty(0, int), k, un_por_lugar, destinos)
        st.dataframe(top.style.format({"Popularity": "{:.2f}", "puntaje": "{:.3f}"}), hide_index=True)

    en_pref = top["tipo"].isin([m3.NOMBRES_TIPO[t] for t in prefs]).mean()
    st.caption(f"{en_pref:.0%} de la lista está en los tipos preferidos del cliente.")
