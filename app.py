"""App de pronóstico de demanda — Prophet + Optuna.

V1: pronóstico al vuelo, sin persistencia. El pronóstico vive en la
sesión; recalcular lo sobreescribe. La descarga CSV es la única
persistencia (por diseño).
"""
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import validate_and_clean, ejecutar_pronostico, REQUIRED_COLS

st.set_page_config(page_title="Pronóstico de Demanda",
                   page_icon="📈", layout="wide")

TTL_SEGUNDOS = 3600  # higiene: los cachés expiran a la hora

PAISES_HOLIDAYS = {
    'Ninguno': None, 'Alemania (DE)': 'DE', 'México (MX)': 'MX',
    'Estados Unidos (US)': 'US', 'España (ES)': 'ES', 'Francia (FR)': 'FR',
    'Reino Unido (GB)': 'GB', 'Brasil (BR)': 'BR', 'Canadá (CA)': 'CA',
}

FREQ_LABELS = {'D': 'días', 'W': 'semanas', 'MS': 'meses'}

PLANTILLA_EVENTOS = """nombre,fecha_inicio,duracion_dias
promo_2x1,2021-03-15,4
promo_2x1,2022-03-14,4
promo_2x1,2023-03-13,4
black_friday,2021-11-26,3
black_friday,2022-11-25,3
black_friday,2023-11-24,3
promo_2x1,2026-09-21,4
black_friday,2026-11-27,3
"""

PLANTILLA_CLIMA = """fecha,temperatura
2021-01-01,2.4
2021-01-02,1.8
2021-01-03,3.1
"""


# ── Funciones cacheadas (TTL por higiene de datos sensibles) ─────────
@st.cache_data(ttl=TTL_SEGUNDOS, show_spinner="Leyendo archivo...")
def cargar_csv(file_bytes: bytes, nombre: str) -> pd.DataFrame:
    buf = io.BytesIO(file_bytes)
    if nombre.endswith('.parquet'):
        return pd.read_parquet(buf)
    if nombre.endswith('.gz'):
        return pd.read_csv(buf, compression='gzip')
    return pd.read_csv(buf)


@st.cache_data(ttl=TTL_SEGUNDOS, show_spinner="Validando y limpiando...")
def limpiar(file_bytes: bytes, nombre: str):
    df = cargar_csv(file_bytes, nombre)
    return validate_and_clean(df)


# ── Encabezado y limpieza de datos ───────────────────────────────────
col_t, col_b = st.columns([5, 1])
with col_t:
    st.title("📈 Pronóstico de Demanda")
    st.caption("Prophet + Optuna · pronóstico al vuelo, sin persistencia. "
               "Tus datos viven solo en la memoria de esta sesión y los "
               "cachés expiran automáticamente en 1 hora.")
with col_b:
    if st.button("🗑️ Limpiar datos", help="Borra los cachés del servidor y "
                 "reinicia la sesión"):
        st.cache_data.clear()
        st.session_state.clear()
        st.rerun()

# ── Sidebar: carga de archivos y opciones ────────────────────────────
with st.sidebar:
    st.header("1 · Datos")
    up_ventas = st.file_uploader(
        "CSV de ventas (obligatorio)", type=['csv', 'gz', 'parquet'],
        help=f"Columnas requeridas: {list(REQUIRED_COLS.values())}")

    up_clima = st.file_uploader(
        "CSV de clima / regresor (opcional)", type=['csv'],
        help="Dos columnas: fecha y valor (ej. temperatura). Si no cubre "
             "el horizonte, se rellena con climatología histórica.")
    st.download_button("Plantilla de clima", PLANTILLA_CLIMA,
                       "plantilla_clima.csv", "text/csv")

    up_eventos = st.file_uploader(
        "CSV de eventos / promos (opcional)", type=['csv'],
        help="Columnas: nombre, fecha_inicio, duracion_dias. Un solo "
             "archivo con eventos históricos Y futuros. El nombre debe "
             "ser idéntico entre ocurrencias.")
    st.download_button("Plantilla de eventos", PLANTILLA_EVENTOS,
                       "plantilla_eventos.csv", "text/csv")

if up_ventas is None:
    st.info("⬅️ Sube tu CSV de ventas en la barra lateral para comenzar.")
    st.stop()

# ── Limpieza y reporte ───────────────────────────────────────────────
try:
    df_clean, reporte = limpiar(up_ventas.getvalue(), up_ventas.name)
except ValueError as e:
    st.error(f"Error de validación: {e}")
    st.stop()

with st.expander("📋 Reporte de limpieza", expanded=False):
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Filas iniciales", f"{reporte['filas_inicial']:,}")
    rc2.metric("Filas finales", f"{reporte['filas_final']:,}")
    rc3.metric("% removido", f"{reporte['pct_removido']}%")
    detalles = {k: v for k, v in reporte.items()
                if k not in ('filas_inicial', 'filas_final', 'pct_removido')}
    st.json(detalles)

# ── Opciones del pronóstico ──────────────────────────────────────────
st.header("2 · Configuración")

regiones = sorted(df_clean[REQUIRED_COLS['region']].unique())
categorias = sorted(df_clean[REQUIRED_COLS['category']].unique())

c1, c2, c3 = st.columns(3)
with c1:
    region = st.selectbox("Región", regiones)
    categoria = st.selectbox("Categoría", categorias)
with c2:
    freq = st.selectbox("Frecuencia", ['D', 'W', 'MS'],
                        format_func=lambda f: {'D': 'Diaria', 'W': 'Semanal',
                                               'MS': 'Mensual'}[f])
    target = st.selectbox("Variable a pronosticar", ['units', 'revenue'],
                          format_func=lambda t: {'units': 'Unidades',
                                                 'revenue': 'Revenue'}[t])
with c3:
    horizonte = st.number_input(
        f"{FREQ_LABELS[freq].capitalize()} a pronosticar",
        min_value=1, max_value=365, value={'D': 30, 'W': 12, 'MS': 6}[freq])
    pais_label = st.selectbox("Festivos del país",
                              list(PAISES_HOLIDAYS.keys()))

with st.expander("⚙️ Opciones avanzadas"):
    a1, a2 = st.columns(2)
    with a1:
        ic = st.slider("Nivel de confianza del intervalo (%)", 80, 95, 85)
    with a2:
        n_trials = st.slider(
            "Trials de Optuna", 5, 30, 15,
            help="Más trials = mejor tuning pero más tiempo. "
                 "15 trials ≈ 1-3 min según frecuencia y tamaño.")

# Regresor y eventos
df_clima = None
if up_clima is not None:
    df_clima = cargar_csv(up_clima.getvalue(), up_clima.name)
    st.success(f"Regresor cargado: {len(df_clima):,} filas "
               f"({df_clima.columns[0]} → {df_clima.columns[1]})")

df_eventos = None
if up_eventos is not None:
    df_eventos = cargar_csv(up_eventos.getvalue(), up_eventos.name)
    if 'nombre' in df_eventos.columns:
        resumen = df_eventos['nombre'].astype(str).str.strip().value_counts()
        st.success("Eventos detectados: " + " · ".join(
            f"{n} ({c} ocurrencias)" for n, c in resumen.items()))

# ── Ejecución ────────────────────────────────────────────────────────
st.header("3 · Pronóstico")

if st.button("🚀 Generar pronóstico", type="primary",
             use_container_width=True):
    barra = st.progress(0.0, text="Iniciando optimización...")

    def _cb(trial, total, best):
        barra.progress(trial / total,
                       text=f"Trial {trial}/{total} · mejor MAPE: "
                            f"{best * 100:.2f}%")

    try:
        with st.spinner("Entrenando modelo final..."):
            res = ejecutar_pronostico(
                df_limpio=df_clean, region=region, categoria=categoria,
                freq=freq, target=target, horizonte=int(horizonte),
                df_regresor=df_clima,
                pais_holidays=PAISES_HOLIDAYS[pais_label],
                df_eventos=df_eventos, n_trials=int(n_trials),
                interval_width=ic / 100, progress_callback=_cb)
        barra.empty()
        st.session_state['resultado'] = res   # recalcular sobreescribe
    except Exception as e:
        barra.empty()
        st.error(f"Error al generar el pronóstico: {e}")

# ── Resultados (persisten en la sesión entre re-renders) ─────────────
if 'resultado' in st.session_state:
    res = st.session_state['resultado']
    cfg = res['config']

    for w in res['advertencias']:
        st.warning(w)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAPE", f"{res['metricas']['MAPE']}%")
    m2.metric("Accuracy", f"{res['metricas']['Accuracy']}%")
    m3.metric("Bias", f"{res['metricas']['Bias']}%",
              help="+ sobre-pronóstico · − sub-pronóstico")
    m4.metric(f"Cobertura IC {int(cfg['interval_width']*100)}%",
              f"{res['metricas']['Cobertura_IC']}%")
    m5.metric("MAPE en CV", f"{res['mape_cv']}%")

    # Gráfica: histórico reciente + hold-out + forecast con IC
    hist = res['serie_historica']
    ev = res['evaluacion']
    fc = res['forecast']

    n_ctx = {'D': 180, 'W': 52, 'MS': 24}[cfg['freq']]
    hist_ctx = hist.tail(n_ctx)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_ctx['ds'], y=hist_ctx['y'],
                             name='Histórico', mode='lines',
                             line=dict(color='#64748b', width=1)))
    fig.add_trace(go.Scatter(x=ev['ds'], y=ev['yhat'],
                             name='Ajuste hold-out', mode='lines',
                             line=dict(color='#f59e0b', width=1.5,
                                       dash='dot')))
    fig.add_trace(go.Scatter(
        x=pd.concat([fc['fecha'], fc['fecha'][::-1]]),
        y=pd.concat([fc['limite_superior'], fc['limite_inferior'][::-1]]),
        fill='toself', fillcolor='rgba(37,99,235,0.15)',
        line=dict(width=0), hoverinfo='skip',
        name=f"IC {int(cfg['interval_width']*100)}%"))
    fig.add_trace(go.Scatter(x=fc['fecha'], y=fc['pronostico'],
                             name='Pronóstico', mode='lines',
                             line=dict(color='#2563eb', width=2)))
    fig.update_layout(
        title=f"{cfg['region']} × {cfg['categoria']} — {cfg['y_label']} "
              f"({cfg['freq']})",
        hovermode='x unified', legend=dict(orientation='h', y=1.08),
        margin=dict(t=80, b=40), height=480)
    st.plotly_chart(fig, use_container_width=True)

    # Tabla + descarga
    st.subheader("Tabla del pronóstico")
    st.dataframe(fc.style.format({
        'pronostico': '{:,.1f}', 'limite_inferior': '{:,.1f}',
        'limite_superior': '{:,.1f}'}), use_container_width=True,
        height=320)

    csv_bytes = fc.to_csv(index=False).encode('utf-8')
    nombre_csv = (f"pronostico_{cfg['region']}_{cfg['categoria']}"
                  f"_{cfg['freq']}_{cfg['target']}.csv").replace(' ', '_')
    st.download_button("⬇️ Descargar pronóstico (CSV)", csv_bytes,
                       nombre_csv, "text/csv", use_container_width=True)

    with st.expander("🔧 Hiperparámetros seleccionados por Optuna"):
        st.json(res['hiperparametros'])
