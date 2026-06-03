"""
================================================================================
  app.py
  INTERFAZ GRÁFICA — Curvas de Rendimiento de Hélices Marinas
================================================================================
  Aplicación Streamlit interactiva para generar y visualizar las curvas
  de rendimiento en aguas abiertas (KT, 10KQ, η) de cualquier serie de
  hélice disponible en el proyecto.

  Funcionalidades
  ---------------
  - Selección de serie y configuración de parámetros con alertas de rango.
  - Gráfico interactivo (Plotly) con tooltip unificado en J.
  - Descarga de reporte PDF con características, gráfico y tabla (ΔJ=0.05).

  Ejecución
  ---------
  >>> streamlit run app.py

  Dependencias adicionales
  ------------------------
  plotly, fpdf2, matplotlib  (ver README.md para instalación completa)
================================================================================
"""

import io
import os
import tempfile

import matplotlib
matplotlib.use("Agg")           # backend no interactivo para generación de imágenes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import biblioteca_coeficientes as coefs
from helice import NOMBRE_SERIE, Helice, verificar_limites

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Rendimiento de Hélices Marinas",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS mínimo para tipografía y encabezado
st.markdown(
    """
    <style>
    .titulo-app  { font-size: 1.6rem; font-weight: 700; color: #1a3a5c; }
    .subtitulo   { font-size: 0.95rem; color: #555; margin-bottom: 1.2rem; }
    .param-label { font-weight: 600; color: #1a3a5c; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE SOPORTE — GRÁFICO Y REPORTE
# ─────────────────────────────────────────────────────────────────────────────

def _imagen_grafico_matplotlib(j_arr, kt_arr, kq_arr, efic_arr, titulo):
    """
    Genera el gráfico de curvas de rendimiento con Matplotlib y retorna
    los bytes PNG para incrustar en el reporte PDF.

    Parámetros
    ----------
    j_arr, kt_arr, kq_arr, efic_arr : ndarray
        Vectores de datos evaluados.
    titulo : str
        Título del gráfico.

    Retorna
    -------
    bytes  PNG de la figura.
    """
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(j_arr, kt_arr,    color="#1f77b4", lw=2.5, label=r"$K_T$")
    ax.plot(j_arr, 10*kq_arr, color="#d62728", lw=2.5, label=r"$10\,K_Q$")
    ax.plot(j_arr, efic_arr,  color="#2ca02c", lw=2.5, label=r"$\eta$")
    ax.set_xlabel("J — Coeficiente de avance", fontsize=12)
    ax.set_ylabel(r"$K_T$,  $10\,K_Q$,  $\eta$", fontsize=12)
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    ax.set_xlim(j_arr[0], j_arr[-1])
    ax.set_ylim(bottom=0)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _ascii_pdf(texto: str) -> str:
    """
    Convierte caracteres Unicode frecuentes en equivalentes ASCII para que
    la fuente Helvetica integrada de fpdf2 pueda representarlos sin error.

    Parámetros
    ----------
    texto : str  Cadena que puede contener caracteres fuera del rango Latin-1.

    Retorna
    -------
    str  Cadena con los caracteres problemáticos sustituidos.
    """
    tabla = {
        # letras griegas comunes en hidrodinámica
        "Δ": "d", "δ": "d",
        "σ": "s", "η": "n",
        "α": "a", "β": "b", "γ": "g", "ρ": "r",
        # superíndices / subíndices
        "²": "2", "³": "3",
        "₀": "0", "₁": "1", "₂": "2", "₃": "3",
        # otros
        "·": "*", "×": "x", "°": " deg",
    }
    for orig, reempl in tabla.items():
        texto = texto.replace(orig, reempl)
    return texto


def _generar_pdf(config, titulo, img_bytes, j_rep, kt_rep, kq_rep, efic_rep):
    """
    Genera el reporte PDF con características, gráfico y tabla de rendimiento.

    Parámetros
    ----------
    config    : dict    Configuración de la hélice (de Helice.config).
    titulo    : str     Título del reporte.
    img_bytes : bytes   PNG del gráfico.
    j_rep, kt_rep, kq_rep, efic_rep : ndarray  Datos de la tabla (dJ=0.05).

    Retorna
    -------
    bytes  del PDF generado.

    Nota
    ----
    Se usa _ascii_pdf() en todos los textos para evitar errores de codificación
    con la fuente Helvetica integrada de fpdf2, que sólo soporta Latin-1.
    """
    from fpdf import FPDF  # importación diferida: sólo cuando se descarga

    AZUL   = (26, 58, 92)
    BLANCO = (255, 255, 255)
    GRIS_C = (240, 245, 255)

    # Etiquetas de configuración en español (sin Unicode fuera de Latin-1)
    LABELS = {
        "tipo":       "Serie",
        "pfac":       "Relacion P/D",
        "afac":       "Relacion Ae/A0",
        "z":          "Numero de palas",
        "re":         "Numero de Reynolds",

        "con_tobera": "Incluye tobera",
    }

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Encabezado ──────────────────────────────────────────────────────────
    pdf.set_fill_color(*AZUL)
    pdf.set_text_color(*BLANCO)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 13, _ascii_pdf(titulo), align="C", fill=True,
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # ── Parámetros de configuración ─────────────────────────────────────────
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Caracteristicas de la helice:",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    for key, val in config.items():
        label = LABELS.get(key, key)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(70, 7, f"  {_ascii_pdf(label)}:", border="B")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, _ascii_pdf(str(val)), border="B",
                 new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)

    # ── Gráfico ─────────────────────────────────────────────────────────────
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        tmp.write(img_bytes)
        tmp.close()
        pdf.image(tmp.name, x=15, w=180)
    finally:
        os.unlink(tmp.name)

    pdf.ln(6)

    # ── Tabla de rendimiento ─────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Tabla de rendimiento  (dJ = 0.05):",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    col_w = [28, 44, 44, 44]
    hdrs  = ["J", "KT", "KQ", "Efic."]

    pdf.set_fill_color(*AZUL)
    pdf.set_text_color(*BLANCO)
    pdf.set_font("Helvetica", "B", 10)
    for h, w in zip(hdrs, col_w):
        pdf.cell(w, 7, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 9)
    for i, (j, kt, kq, e) in enumerate(
            zip(j_rep, kt_rep, kq_rep, efic_rep)):
        fill = (i % 2 == 0)
        pdf.set_fill_color(*GRIS_C)
        for val, w in zip([f"{j:.3f}", f"{kt:.5f}", f"{kq:.5f}", f"{e:.5f}"],
                          col_w):
            pdf.cell(w, 6, val, border=1, align="C", fill=fill)
        pdf.ln()

    return bytes(pdf.output())


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("## ⚙️ Configuración de la hélice")

# Selección de serie
tipo_label = st.sidebar.selectbox(
    "Serie de hélice",
    list(NOMBRE_SERIE.values()),
    help="Seleccione la familia de hélices a analizar.",
)
tipo = {v: k for k, v in NOMBRE_SERIE.items()}[tipo_label]
lim  = coefs.LIMITES_SERIES[tipo]

st.sidebar.markdown("---")
st.sidebar.markdown("**Parámetros de diseño**")

# ── P/D (pfac) ────────────────────────────────────────────────────────────────
pfac_min, pfac_max = lim["pfac"]
pfac = st.sidebar.number_input(
    f"P/D  —  Paso / Diámetro  [{pfac_min} – {pfac_max}]",
    min_value=0.1, max_value=4.0,
    value=round((pfac_min + pfac_max) / 2, 2),
    step=0.05,
    format="%.2f",
)
if not (pfac_min <= pfac <= pfac_max):
    st.sidebar.warning(f"⚠️ P/D fuera del rango válido [{pfac_min} – {pfac_max}]")

# ── Ae/A0 (afac) ──────────────────────────────────────────────────────────────
afac_min, afac_max = lim["afac"]
if afac_min == afac_max:
    afac = afac_min
    st.sidebar.info(f"ℹ️ Ae/A0 = **{afac}** (constante de la serie)")
else:
    afac = st.sidebar.number_input(
        f"Ae/A0  —  Relación de área  [{afac_min} – {afac_max}]",
        min_value=0.1, max_value=2.0,
        value=round((afac_min + afac_max) / 2, 2),
        step=0.05,
        format="%.2f",
    )
    if not (afac_min <= afac <= afac_max):
        st.sidebar.warning(
            f"⚠️ Ae/A0 fuera del rango válido [{afac_min} – {afac_max}]"
        )

# ── Z — número de palas ───────────────────────────────────────────────────────
z_min, z_max = lim["z"]
if z_min == z_max:
    z = int(z_min)
    st.sidebar.info(f"ℹ️ Z = **{z}** palas (constante de la serie)")
else:
    z = int(st.sidebar.number_input(
        f"Z  —  Número de palas  [{z_min} – {z_max}]",
        min_value=int(z_min), max_value=int(z_max),
        value=int((z_min + z_max) // 2),
        step=1,
    ))
    if not (z_min <= z <= z_max):
        st.sidebar.warning(
            f"⚠️ Z fuera del rango válido [{int(z_min)} – {int(z_max)}]"
        )

# ── Reynolds (sólo SERIE_B) ───────────────────────────────────────────────────
re = 2e6
if tipo == "SERIE_B":
    re = st.sidebar.number_input(
        "Re  —  Número de Reynolds (sección 0.75R)",
        min_value=1e5, max_value=1e9,
        value=2e6, step=1e5,
        format="%.2e",
        help="Corrección activa sólo si Re > 2×10⁶ (Birk, 2019).",
    )
    if re <= 2e6:
        st.sidebar.info("ℹ️ Re ≤ 2×10⁶ — sin corrección de Reynolds.")
    else:
        st.sidebar.success(f"✓ Corrección de Reynolds activa (Re = {re:.2e}).")

# ── Tobera (sólo Kaplan) ──────────────────────────────────────────────────────
con_tobera = True
if tipo in ("KAPLAN_KA470_19A", "KAPLAN_KA575_19A"):
    con_tobera = st.sidebar.checkbox(
        "Incluir empuje de tobera",
        value=True,
        help="True → KT = KTP (hélice + tobera). False → KT = KTP − KTN.",
    )

# ── Rango de J ────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("**Rango del coeficiente de avance J**")

col_jmin, col_jmax = st.sidebar.columns(2)
with col_jmin:
    j_min = st.number_input("J mín", min_value=0.0, max_value=10.0,
                            value=0.0, step=0.05, format="%.2f",
                            key="j_min_input")
with col_jmax:
    j_max = st.number_input("J máx", min_value=0.05, max_value=10.0,
                            value=1.40, step=0.05, format="%.2f",
                            key="j_max_input")

if j_max <= j_min:
    st.sidebar.error("❌ J máx debe ser mayor que J mín.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# CÁLCULO
# ─────────────────────────────────────────────────────────────────────────────

try:
    helice = Helice(
        tipo=tipo, pfac=pfac, afac=afac, z=z,
        re=re, con_tobera=con_tobera,
    )
except Exception as exc:
    st.error(f"❌ Error al crear la hélice: {exc}")
    st.stop()

J_PUNTOS = 400
j_arr              = np.linspace(j_min, j_max, J_PUNTOS)
kt_arr, kq_arr, efic_arr = helice.evaluate(j_arr)

# Datos de la tabla del reporte (ΔJ = 0.05)
j_rep              = np.arange(j_min, j_max + 1e-9, 0.05)
kt_rep, kq_rep, efic_rep = helice.evaluate(j_rep)

titulo_grafico = f"CURVAS SERIE  {tipo_label.upper()}  EN AGUAS ABIERTAS"


# ─────────────────────────────────────────────────────────────────────────────
# ENCABEZADO PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    '<p class="titulo-app">⚓ Curvas de Rendimiento de Hélices Marinas</p>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<p class="subtitulo">Serie seleccionada: <b>{tipo_label}</b></p>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICO INTERACTIVO (Plotly)
# ─────────────────────────────────────────────────────────────────────────────

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=j_arr, y=kt_arr,
    name="K<sub>T</sub>",
    line=dict(color="#1f77b4", width=2.5),
    hovertemplate="J = %{x:.3f}<br>K<sub>T</sub> = %{y:.5f}<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=j_arr, y=10 * kq_arr,
    name="10 · K<sub>Q</sub>",
    line=dict(color="#d62728", width=2.5),
    hovertemplate="J = %{x:.3f}<br>10K<sub>Q</sub> = %{y:.5f}<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=j_arr, y=efic_arr,
    name="η (eficiencia)",
    line=dict(color="#2ca02c", width=2.5),
    hovertemplate="J = %{x:.3f}<br>η = %{y:.5f}<extra></extra>",
))

fig.update_layout(
    title=dict(text=titulo_grafico, font=dict(size=16, color="#1a3a5c"),
               x=0.5, xanchor="center"),
    xaxis=dict(
        title="J — Coeficiente de avance",
        showspikes=True, spikemode="across",
        spikesnap="cursor", spikecolor="#888", spikethickness=1,
        gridcolor="#e8e8e8",
    ),
    yaxis=dict(
        title="K<sub>T</sub>,  10·K<sub>Q</sub>,  η",
        rangemode="tozero",
        gridcolor="#e8e8e8",
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.01,
                xanchor="right", x=1),
    hovermode="x unified",
    template="plotly_white",
    height=530,
    margin=dict(t=80, b=60),
)

st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PANEL DE CONFIGURACIÓN Y ADVERTENCIAS
# ─────────────────────────────────────────────────────────────────────────────

col_cfg, col_adv = st.columns([1, 1])

with col_cfg:
    with st.expander("📋 Parámetros de configuración", expanded=False):
        cfg = helice.config
        LABELS_ES = {
            "tipo":       "Serie",
            "pfac":       "P/D",
            "afac":       "Ae/A0",
            "z":          "Z (palas)",
            "re":         "Reynolds",

            "con_tobera": "Con tobera",
        }
        filas = {LABELS_ES.get(k, k): str(v) for k, v in cfg.items()}
        st.table(pd.DataFrame.from_dict(
            filas, orient="index", columns=["Valor"]
        ))

with col_adv:
    res_lim = helice.verificar_limites()
    if res_lim["valido"]:
        st.success("✅ Todos los parámetros están dentro del rango operativo.")
    else:
        st.warning("⚠️ Parámetros fuera del rango operativo de la serie:")
        for adv in res_lim["advertencias"]:
            st.markdown(f"- {adv}")

    # Mostrar límites de la serie
    with st.expander("ℹ️ Rangos válidos de la serie", expanded=False):
        lim_disp = res_lim["limites"]
        for k, v in lim_disp.items():
            if isinstance(v, tuple):
                if v[0] == v[1]:
                    st.markdown(f"**{k}**: {v[0]} (fijo)")
                else:
                    st.markdown(f"**{k}**: {v[0]} – {v[1]}")
            else:
                st.markdown(f"**{k}**: {v}")


# ─────────────────────────────────────────────────────────────────────────────
# DESCARGA DE REPORTE PDF
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("### 📥 Descargar reporte")

if st.button("Generar y descargar reporte PDF", type="primary"):
    with st.spinner("Generando reporte…"):
        try:
            img_bytes = _imagen_grafico_matplotlib(
                j_arr, kt_arr, kq_arr, efic_arr, titulo_grafico
            )
            pdf_bytes = _generar_pdf(
                config=helice.config,
                titulo=titulo_grafico,
                img_bytes=img_bytes,
                j_rep=j_rep, kt_rep=kt_rep,
                kq_rep=kq_rep, efic_rep=efic_rep,
            )
            st.download_button(
                label="⬇️ Descargar PDF",
                data=pdf_bytes,
                file_name=f"reporte_{tipo.lower()}.pdf",
                mime="application/pdf",
            )
        except ImportError:
            st.error(
                "❌ La librería **fpdf2** no está instalada. "
                "Ejecute: `pip install fpdf2`"
            )
        except Exception as exc:
            st.error(f"❌ Error al generar el PDF: {exc}")
