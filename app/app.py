"""Aplicación web que integra los tres módulos con los modelos guardados (no reentrena nada).

    uv run streamlit run app/app.py
"""
import streamlit as st

from comun import CFG_APP

st.set_page_config(page_title=CFG_APP["titulo"], page_icon="🚌", layout="wide")

import tab_demanda  # noqa: E402
import tab_distraccion  # noqa: E402
import tab_recomendacion  # noqa: E402


def enlace(texto: str, url: str) -> str:
    return f"[{texto}]({url})" if url else f"{texto} *(pendiente)*"


with st.sidebar:
    st.header("Enlaces")
    e = CFG_APP["enlaces"]
    st.markdown("\n".join([
        f"- {enlace('Reporte técnico', e['reporte'])}",
        f"- {enlace('Video promocional', e['video_promocional'])}",
        f"- {enlace('Repositorio', e['repositorio'])}",
    ]))
    st.markdown("**Videos de contribución individual**")
    if e["videos_individuales"]:
        st.markdown("\n".join(f"- [{v['nombre']}]({v['url']})" for v in e["videos_individuales"]))
    else:
        st.markdown("*(pendientes)*")
    st.divider()
    st.caption("Los enlaces se configuran en `config/app.yaml`. Los parámetros de cada módulo, en `config/moduloN.yaml`.")

st.title(CFG_APP["titulo"])
st.caption("Pronóstico de demanda y flota · detección de conducción distractiva · recomendación de destinos")

t1, t2, t3 = st.tabs(["🚌 Demanda y operación", "📷 Conducción distractiva", "🧭 Recomendación de destinos"])
with t1:
    st.subheader("Pronóstico a 30 días, flota y conductores")
    tab_demanda.mostrar()
with t2:
    st.subheader("¿El conductor va distraído?")
    tab_distraccion.mostrar()
with t3:
    st.subheader("Destinos recomendados para cada cliente")
    tab_recomendacion.mostrar()
