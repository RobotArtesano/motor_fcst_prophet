"""App de pronóstico de demanda — Prophet + Optuna.

V1: pronóstico al vuelo, sin persistencia. El pronóstico vive en la
sesión; recalcular lo sobreescribe. La descarga CSV es la única
persistencia (por diseño).
"""
import io
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import plotly.express as px

from core import (validate_and_clean, ejecutar_pronostico, REQUIRED_COLS,
                  OPTIONAL_COLS, DIM_KEYS, COLMAP_DEFAULT)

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

# Requeridas primero, luego las opcionales (se pueden borrar del CSV).
PLANTILLA_VENTAS = """Order_Date,Producto,Department,Store,Region,Quantity,Total_Price,Transaction_ID,Customer_Type,Category,Subcategory,Brand
2024-01-15,Coca-Cola 600ml,Bebidas,Tienda 001,Centro,3,54.00,TRX-000123,B2C,Refrescos,Colas,Coca-Cola
2024-01-15,Sabritas Original 45g,Botanas,Tienda 001,Centro,2,36.00,TRX-000123,B2C,Frituras,Papas,Sabritas
2024-01-15,Leche Lala 1L,Lacteos,Tienda 004,Norte,6,150.00,TRX-000124,B2B,Leche,Entera,Lala
2024-01-16,Coca-Cola 600ml,Bebidas,Tienda 004,Norte,1,18.00,TRX-000125,B2C,Refrescos,Colas,Coca-Cola
"""

FORMATOS_FECHA = {
    'Autodetectar': None,
    'Día primero — 31/12/2024': True,
    'Mes primero — 12/31/2024': False,
}

ETIQUETAS_DIM = {
    'region': 'Región', 'store': 'Tienda', 'department': 'Departamento',
    'category': 'Categoría', 'subcategory': 'Subcategoría',
    'brand': 'Marca', 'sku': 'Producto / SKU', 'chanel': 'Canal',
}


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
def limpiar(file_bytes: bytes, nombre: str, pct_outlier: float,
            grupo_outlier: str, dayfirst: bool):
    df = cargar_csv(file_bytes, nombre)
    return validate_and_clean(df, pct_outlier=pct_outlier,
                              grupo_outlier=grupo_outlier,
                              dayfirst=dayfirst)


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
        help=f"Requeridas: {list(REQUIRED_COLS.values())} · "
             f"Opcionales: {list(OPTIONAL_COLS.values())}")
    st.download_button("Plantilla de ventas", PLANTILLA_VENTAS,
                       "plantilla_ventas.csv", "text/csv")

    fmt_fecha_label = st.selectbox(
        "Formato de fecha", list(FORMATOS_FECHA.keys()),
        help="Autodetectar prueba ambos órdenes y usa el que parsea más "
             "filas. Fuérzalo si tu archivo es ambiguo (todos los días "
             "≤ 12) o si el reporte de limpieza eligió mal: una fecha "
             "invertida no se pierde, se guarda con el mes cambiado.")
    dayfirst = FORMATOS_FECHA[fmt_fecha_label]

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

    st.header("Capeo de outliers")
    pct_cap = st.slider(
        "Percentil de capeo (%)", 95.0, 100.0, 99.9, step=0.1,
        help="Las transacciones por encima de este percentil dentro de su "
             "grupo se capan a ese valor (no se eliminan). 100% desactiva "
             "el capeo. Súbelo si tus compras B2B masivas son legítimas.")
    GRUPOS_CAPEO = {                      # tuplas: hashables para el caché
        'SKU': ('sku',),
        'SKU × Canal': ('sku', 'chanel'),
        'SKU × Tienda': ('sku', 'store'),
        'Departamento': ('department',),
    }
    grupo_cap_label = st.selectbox(
        "Agrupar el capeo por", list(GRUPOS_CAPEO.keys()),
        help="El percentil se calcula dentro de cada grupo. Por SKU evita "
             "comparar un producto de alto volumen contra uno de baja "
             "rotación. Si tus compras B2B masivas son legítimas, usa "
             "SKU × Canal para que no se midan contra el menudeo. Si la "
             "columna no existe en tu CSV se usa SKU.")
    grupo_cap = GRUPOS_CAPEO[grupo_cap_label]

if up_ventas is None:
    st.info("⬅️ Sube tu CSV de ventas en la barra lateral para comenzar.")
    st.stop()

# ── Limpieza y reporte ───────────────────────────────────────────────
try:
    df_clean, reporte = limpiar(up_ventas.getvalue(), up_ventas.name,
                                pct_cap / 100, grupo_cap, dayfirst)
except ValueError as e:
    st.error(f"Error de validación: {e}")
    st.stop()

tablas = reporte.get('tablas', {})
df_fechas = tablas.get('fechas_invalidas', pd.DataFrame())
df_dev = tablas.get('devoluciones', pd.DataFrame())
df_out = tablas.get('outliers', pd.DataFrame())
df_disp = tablas.get('dispersion', pd.DataFrame())

# El orden día/mes es lo bastante grave para no esconderlo en el expander:
# una fecha mal interpretada no se pierde, se guarda con el mes cambiado.
pct_fechas = reporte['fechas_invalidas'] / max(reporte['filas_inicial'], 1)
if reporte.get('fecha_ambigua'):
    st.warning(
        f"⚠ El orden día/mes de **{REQUIRED_COLS['date']}** es ambiguo: "
        f"todas las fechas parsean igual de bien en las dos "
        f"interpretaciones, así que no se puede deducir. Se usó "
        f"**{reporte['fecha_orden']}**; si no es lo correcto, fuérzalo en "
        f"la barra lateral.")
elif pct_fechas > 0.01:
    st.warning(
        f"⚠ Se descartó el **{pct_fechas * 100:.1f}%** de las filas "
        f"({reporte['fechas_invalidas']:,}) porque su fecha no se pudo "
        f"leer como **{reporte['fecha_orden']}**. Si tu archivo usa el "
        f"orden contrario, cámbialo en la barra lateral: las filas que sí "
        f"pasaron quedarían con el día y el mes invertidos.")

with st.expander("📋 Reporte de limpieza", expanded=False):
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Filas iniciales", f"{reporte['filas_inicial']:,}")
    rc2.metric("Filas finales", f"{reporte['filas_final']:,}")
    rc3.metric("% removido", f"{reporte['pct_removido']}%")
    rc4.metric("Outliers capados", f"{reporte.get('outliers_capados', 0):,}",
               help="Capados al percentil, NO eliminados: la demanda del "
                    "evento se conserva.")

    st.caption(f"Fechas leídas como **{reporte['fecha_orden']}** "
               f"({'forzado desde la barra lateral' if reporte.get('fecha_orden_forzado') else 'autodetectado'}) · "
               f"{reporte.get('fecha_valores_distintos', 0):,} fechas distintas")

    t_res, t_fec, t_dev, t_out, t_disp = st.tabs(
        ["Resumen", f"Fechas inválidas ({len(df_fechas):,})",
         f"Devoluciones y ajustes ({len(df_dev):,})",
         f"Outliers capados ({len(df_out):,})", "Dispersión"])

    with t_fec:
        st.caption("Filas cuya fecha no se pudo interpretar con el orden "
                   "elegido. Se muestra el valor original de la columna "
                   "para que puedas ver qué formato traía.")
        if len(df_fechas):
            st.dataframe(df_fechas.head(1000), use_container_width=True,
                         height=280)
            st.download_button(
                "⬇️ Descargar fechas inválidas (CSV)",
                df_fechas.to_csv(index=False).encode('utf-8'),
                "reporte_fechas_invalidas.csv", "text/csv")
        else:
            st.success("Todas las fechas se parsearon correctamente.")

    with t_res:
        detalles = {k: v for k, v in reporte.items()
                    if k not in ('filas_inicial', 'filas_final',
                                 'pct_removido', 'tablas')}
        st.json(detalles)

    with t_dev:
        st.caption("Filas con cantidad ≤ 0 o revenue < 0: se excluyen del "
                   "pronóstico porque no son demanda. La columna *motivo* "
                   "describe el **patrón de signos**, no la razón de "
                   "negocio: con el signo solo no se puede saber si fue "
                   "devolución, nota de crédito o ajuste de inventario. "
                   "Úsalo como punto de partida para rastrear el ticket en "
                   "tu sistema origen (producto defectuoso, mal servicio "
                   "en piso, error de captura).")
        if len(df_dev):
            st.dataframe(df_dev.head(1000), use_container_width=True,
                         height=280)
            st.download_button(
                "⬇️ Descargar devoluciones (CSV)",
                df_dev.to_csv(index=False).encode('utf-8'),
                "reporte_devoluciones.csv", "text/csv")
        else:
            st.success("Sin devoluciones ni ajustes negativos.")

    with t_out:
        st.caption(f"Transacciones por encima del percentil "
                   f"{reporte.get('percentil_capeo', 0.999) * 100:.1f} de su "
                   f"grupo ('{reporte.get('agrupado_por', 'SKU')}'). La "
                   f"cantidad se capó y el revenue se escaló en la misma "
                   f"proporción; la fila NO se eliminó.")
        if len(df_out):
            st.dataframe(df_out.head(1000), use_container_width=True,
                         height=280)
            st.download_button(
                "⬇️ Descargar outliers (CSV)",
                df_out.to_csv(index=False).encode('utf-8'),
                "reporte_outliers.csv", "text/csv")
        else:
            st.success("Ninguna transacción superó el umbral de capeo.")

    with t_disp:
        c_dep = REQUIRED_COLS['department']
        c_qty = REQUIRED_COLS['quantity']
        if len(df_disp) and c_dep in df_disp.columns:
            st.caption(f"Dispersión de {c_qty} por departamento "
                       f"(muestra de {len(df_disp):,} transacciones, "
                       f"ya capadas). La caja abarca el rango "
                       f"intercuartílico; los puntos son la cola alta.")
            fig_box = px.box(df_disp, x=c_dep, y=c_qty, points='outliers')
            fig_box.update_layout(height=420, margin=dict(t=30, b=40),
                                  xaxis_title=None)
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Sin datos suficientes para la gráfica de dispersión.")

# ── Opciones del pronóstico ──────────────────────────────────────────
st.header("2 · Configuración")

TODAS = '(Todas)'

st.caption("Nivel de agregación — deja en *(Todas)* las dimensiones sobre "
           "las que quieras sumar. Cada filtro acota las opciones de los "
           "siguientes. A mayor granularidad, más riesgo de demanda "
           "intermitente (muchos periodos en cero).")

# Selectores en cascada: las opciones de cada dimensión se acotan con lo
# ya filtrado, así no se ofrecen combinaciones sin datos.
filtros = {}
df_opciones = df_clean
dims_disponibles = [k for k in DIM_KEYS
                    if COLMAP_DEFAULT.get(k) in df_clean.columns]

cols_dim = st.columns(4)
for i, key in enumerate(dims_disponibles):
    col_real = COLMAP_DEFAULT[key]
    with cols_dim[i % 4]:
        opciones = [TODAS] + sorted(df_opciones[col_real].unique())
        elegido = st.selectbox(ETIQUETAS_DIM.get(key, key), opciones,
                               key=f"dim_{key}")
    if elegido != TODAS:
        filtros[key] = elegido
        df_opciones = df_opciones[df_opciones[col_real] == elegido]

st.divider()

c2, c3 = st.columns(2)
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
                df_limpio=df_clean, filtros=filtros,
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

    def _pct(v):
        return "N/A" if v is None else f"{v}%"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAPE", _pct(res['metricas']['MAPE']))
    m2.metric("Accuracy", _pct(res['metricas']['Accuracy']))
    m3.metric("Bias", _pct(res['metricas']['Bias']),
              help="+ sobre-pronóstico · − sub-pronóstico")
    m4.metric(f"Cobertura IC {int(cfg['interval_width']*100)}%",
              _pct(res['metricas']['Cobertura_IC']))
    m5.metric("MAPE en CV", _pct(res['mape_cv']))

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
        title=f"{cfg['serie_label']} — {cfg['y_label']} ({cfg['freq']})",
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
    nivel = '_'.join(str(v) for v in cfg['filtros'].values()) or 'total'
    nivel = re.sub(r'[^A-Za-z0-9_.-]+', '_', nivel)[:80]
    nombre_csv = f"pronostico_{nivel}_{cfg['freq']}_{cfg['target']}.csv"
    st.download_button("⬇️ Descargar pronóstico (CSV)", csv_bytes,
                       nombre_csv, "text/csv", use_container_width=True)

    with st.expander("🔧 Hiperparámetros seleccionados por Optuna"):
        st.json(res['hiperparametros'])
