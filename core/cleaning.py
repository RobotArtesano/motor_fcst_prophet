"""Validación y limpieza genérica para datos transaccionales de retail.

Principio de diseño: la limpieza NO debe destruir señal. Solo se eliminan
filas inutilizables (fecha inválida, nulos críticos) o que no son demanda
(devoluciones/ajustes). Los outliers se CAPAN, no se borran, y todo lo que
sale del dataset queda documentado en un reporte descargable.
"""
import re
import warnings

import numpy as np
import pandas as pd

# Columnas mínimas: permiten construir series en toda la jerarquía
# geográfica (region → store) y de producto (department → sku).
REQUIRED_COLS = {
    'date':       'Order_Date',
    'sku':        'Producto',
    'department': 'Department',
    'store':      'Store',
    'region':     'Region',
    'quantity':   'Quantity',
    'revenue':    'Total_Price',
}

# Dimensiones opcionales: solo se usan si existen en el CSV.
OPTIONAL_COLS = {
    'transaction_id': 'Transaction_ID',
    'chanel':         'Customer_Type',
    'category':       'Category',
    'subcategory':    'Subcategory',
    'brand':          'Brand',
}

# Dimensiones categóricas: se normalizan como texto y sirven para filtrar
# la serie. En orden jerárquico (de más agregado a más granular).
DIM_KEYS = ['region', 'store', 'department', 'category', 'subcategory',
            'brand', 'sku', 'chanel']

PCT_OUTLIER = 0.999      # percentil de capeo por defecto
MAX_MUESTRA_DISPERSION = 50_000   # cota para la gráfica de caja
MAX_FILAS_REPORTE = 50_000        # cota para las tablas de exclusión

# Fecha numérica con separador: 31/12/2024, 12-31-2024, 2024.12.31
_RE_FECHA_NUM = re.compile(r'^\s*(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{1,4})')


def _detectar_orden(u: pd.Series) -> tuple:
    """
    Deduce el orden día/mes mirando los componentes numéricos, sin depender
    de la inferencia de pandas.

    La lógica es determinista: si en la primera posición aparece un número
    > 12, esa posición es el día. Contar cuántas filas parsea cada
    interpretación NO sirve — cuando pandas no logra inferir un formato
    único cae a parseo permisivo por elemento y ambas interpretaciones
    parsean el 100%, empatando el conteo.

    Devuelve (dayfirst, ambigua, motivo). dayfirst None = el orden es
    irrelevante (ISO) o no se puede deducir.
    """
    m = u.astype(str).str.extract(_RE_FECHA_NUM)
    ok = m[0].notna()
    if not ok.any():
        return None, False, 'formato no numérico (ISO o mes en texto)'

    a = pd.to_numeric(m.loc[ok, 0], errors='coerce')
    b = pd.to_numeric(m.loc[ok, 1], errors='coerce')
    iso = a >= 1000                    # año de 4 dígitos al frente
    # Solo votan los componentes plausibles: un '32/13/2023' es basura y no
    # debe contarse como evidencia de formato mezclado.
    resto = ~iso & a.between(1, 31) & b.between(1, 31)
    mezcla = bool(iso.any() and resto.any())
    a, b = a[resto], b[resto]
    if not len(a):
        motivo = ('ISO (año primero), orden no ambiguo' if iso.any()
                  else 'sin fechas numéricas interpretables')
        return None, False, motivo

    max_a, max_b = int(a.max()), int(b.max())
    if max_a > 12 and max_b <= 12:
        return True, mezcla, f'la 1ª posición llega a {max_a} (> 12): es día'
    if max_b > 12 and max_a <= 12:
        return False, mezcla, f'la 2ª posición llega a {max_b} (> 12): es día'
    if max_a > 12 and max_b > 12:
        return None, True, 'ambas posiciones exceden 12: formatos mezclados'
    return None, True, 'ningún día supera 12: indistinguible'


def _parsear_fechas(s: pd.Series,
                    dayfirst: bool = None) -> tuple[pd.Series, dict]:
    """
    Convierte una columna a datetime sin dejar que pandas adivine el orden
    día/mes en silencio.

    dayfirst=None  → autodetecta: prueba ambas interpretaciones y se queda
                     con la que parsea más valores.
    dayfirst=True  → fuerza día primero (31/12/2024).
    dayfirst=False → fuerza mes primero (12/31/2024).

    El riesgo grave no es perder filas, es que `01/03/2024` parsee como 3
    de enero cuando era 1 de marzo: la fila sobrevive con la fecha
    intercambiada y deforma estacionalidad y día de semana sin avisar. Por
    eso `info` siempre reporta qué interpretación se usó y si la columna
    era ambigua.
    """
    info = {'orden': None, 'ambigua': False, 'forzado': dayfirst is not None,
            'valores_distintos': 0, 'deteccion': None}

    if pd.api.types.is_datetime64_any_dtype(s):
        info['orden'] = 'la columna ya venía como fecha'
        return s, info

    # En datos transaccionales las fechas se repiten muchísimo (1M filas
    # suelen tener ~1k fechas distintas): probar las dos interpretaciones
    # sobre los valores únicos cuesta órdenes de magnitud menos.
    codes, uniques = pd.factorize(s)
    u = pd.Series(uniques)
    info['valores_distintos'] = len(u)

    def _parse(df_first):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return pd.to_datetime(u, errors='coerce', dayfirst=df_first)

    if dayfirst is None:
        detectado, ambigua, motivo = _detectar_orden(u)
        info['ambigua'] = ambigua
        info['deteccion'] = motivo
        # None = ISO o indeterminable; ahí el orden da igual o se avisa.
        elegido = False if detectado is None else detectado
    else:
        elegido = dayfirst
        info['deteccion'] = 'forzado desde la configuración'
    p = _parse(elegido)

    info['orden'] = ('día primero (31/12/2024)' if elegido
                     else 'mes primero (12/31/2024)')

    # Mapear de vuelta a la serie completa. factorize marca los nulos con
    # -1, que indexa el NaT que agregamos al final del arreglo.
    arr = np.append(p.to_numpy(dtype='datetime64[ns]'),
                    np.datetime64('NaT', 'ns'))
    return pd.Series(arr[codes], index=s.index), info


def _cols_reporte(df: pd.DataFrame, colmap: dict) -> list:
    """Columnas de identificación para los reportes de exclusión."""
    keys = ['transaction_id', 'date', 'sku', 'store', 'quantity', 'revenue']
    cols = []
    for k in keys:
        c = colmap.get(k)
        if c and c in df.columns and c not in cols:
            cols.append(c)
    return cols


def validate_and_clean(df: pd.DataFrame, colmap: dict = None,
                       verbose: bool = False,
                       pct_outlier: float = PCT_OUTLIER,
                       grupo_outlier: str = 'sku',
                       dayfirst: bool = None
                       ) -> tuple[pd.DataFrame, dict]:
    """
    Valida y limpia un dataset transaccional de retail.
    Devuelve (df_limpio, reporte) donde reporte documenta cada acción.

    `dayfirst` controla el orden día/mes al parsear la columna de fecha:
    None autodetecta, True fuerza 31/12/2024, False fuerza 12/31/2024.
    Ver `_parsear_fechas`.

    `reporte['tablas']` trae DataFrames auditables:
      - 'fechas_invalidas': filas cuya fecha no se pudo parsear, con el
                            valor original de la columna
      - 'devoluciones': filas con cantidad ≤ 0 o revenue < 0 (excluidas)
      - 'outliers':     filas capadas, con mediana y percentil del grupo
      - 'dispersion':   muestra pre-capeo para la gráfica de caja

    Decisiones de diseño:
    - Duplicados: solo se eliminan entre filas que traen `transaction_id`
      con contenido real (no basta que la columna exista: vacía o constante
      no distingue tickets). En retail es normal vender el mismo producto,
      el mismo día, en la misma tienda y en la misma cantidad: sin folio,
      dos filas idénticas son dos ventas reales, no un error de captura.
      Si el folio está a medias, las filas sin folio quedan intactas.
    - Devoluciones (qty ≤ 0) y revenue negativo (ajustes/bonificaciones) se
      excluyen porque no son demanda, pero se devuelven en un reporte para
      detectar producto defectuoso o mal servicio en piso.
    - Outliers de transacción se CAPAN al percentil `pct_outlier` dentro de
      su `grupo_outlier` (clave de DIM_KEYS o lista de ellas; por defecto el
      SKU). Capar y no borrar preserva la demanda del evento; borrar generaba
      sub-abastecimiento. El revenue se escala en la misma proporción para no
      romper la identidad revenue ≈ qty × precio. Si las compras B2B masivas
      son legítimas, agrupar por ['sku', 'chanel'] evita medirlas contra la
      distribución del menudeo.
    """
    if colmap is None:
        colmap = {**REQUIRED_COLS, **OPTIONAL_COLS}

    report = {}
    tablas = {}
    n0 = len(df)
    df = df.copy()

    faltantes = [v for k, v in REQUIRED_COLS.items()
                 if colmap.get(k, v) not in df.columns]
    if faltantes:
        raise ValueError(f"Columnas requeridas faltantes: {faltantes}")

    c_date = colmap['date']
    c_qty = colmap['quantity']
    c_rev = colmap['revenue']
    c_txn = colmap.get('transaction_id')
    hay_col_txn = bool(c_txn) and c_txn in df.columns

    cols_id = _cols_reporte(df, colmap)

    # ── Fechas: parseo explícito, sin adivinanzas silenciosas ────────
    crudas = df[c_date]
    parseadas, info_fecha = _parsear_fechas(crudas, dayfirst)
    m_bad = parseadas.isna() & crudas.notna()

    if m_bad.any():
        malas = df.loc[m_bad, [c for c in cols_id if c != c_date]].copy()
        malas.insert(0, f'{c_date}_original', crudas[m_bad].astype(str))
        tablas['fechas_invalidas'] = malas.head(MAX_FILAS_REPORTE)
    else:
        tablas['fechas_invalidas'] = pd.DataFrame()

    df[c_date] = parseadas
    bad_dates = int(parseadas.isna().sum())
    df = df.dropna(subset=[c_date])
    report['fechas_invalidas'] = bad_dates
    report['fecha_orden'] = info_fecha['orden']
    report['fecha_orden_forzado'] = info_fecha['forzado']
    report['fecha_ambigua'] = info_fecha['ambigua']
    report['fecha_deteccion'] = info_fecha['deteccion']
    report['fecha_valores_distintos'] = info_fecha['valores_distintos']

    # ── Duplicados: solo con folio de transacción ────────────────────
    # No basta con que la columna exista: un folio vacío o constante no
    # distingue tickets, y deduplicar con él degenera en el
    # drop_duplicates() incondicional que borra ventas legítimas repetidas
    # (mismo producto, día, tienda y cantidad son normales en retail).
    m_folio = pd.Series(False, index=df.index)
    n_folios = 0
    if hay_col_txn:
        folio = df[c_txn]
        m_folio = folio.notna()
        if not pd.api.types.is_numeric_dtype(folio):
            m_folio &= folio.astype(str).str.strip().ne('')
        n_folios = int(folio[m_folio].nunique())

    # Un único valor repetido en TODAS las filas es un relleno de captura
    # ('N/A', '0'), no un folio. En cambio un único folio que cubre solo
    # parte del dataset sí puede ser un ticket real capturado dos veces.
    es_relleno = n_folios == 1 and bool(m_folio.all())

    if hay_col_txn and n_folios >= 1 and not es_relleno:
        # Solo se deduplica entre filas CON folio; las que no lo traen
        # quedan intactas.
        dup = df.duplicated() & m_folio
        report['duplicados_exactos'] = int(dup.sum())
        report['filas_con_folio'] = int(m_folio.sum())
        report['dedup_aplicado'] = (
            f"sí, solo entre las {int(m_folio.sum()):,} filas con "
            f"'{c_txn}' ({n_folios:,} folios distintos)")
        df = df.loc[~dup]
    else:
        if not hay_col_txn:
            motivo = f"no existe la columna '{c_txn or 'transaction_id'}'"
        elif n_folios == 0:
            motivo = f"la columna '{c_txn}' está vacía"
        else:
            motivo = (f"la columna '{c_txn}' trae el mismo valor en todas "
                      f"las filas: es un relleno, no un folio")
        report['duplicados_exactos'] = 0
        report['filas_con_folio'] = int(m_folio.sum())
        report['dedup_aplicado'] = (
            f"no — {motivo}; dos filas idénticas se asumen ventas distintas")

    # ── Nulos en columnas críticas ───────────────────────────────────
    crit = [c_qty, c_rev] + [colmap[k] for k in
                             ('region', 'store', 'department', 'sku')]
    crit = [c for c in dict.fromkeys(crit) if c in df.columns]
    null_critical = int(df[crit].isna().any(axis=1).sum())
    df = df.dropna(subset=crit)
    report['nulos_criticos'] = null_critical

    df[c_qty] = pd.to_numeric(df[c_qty], errors='coerce')
    df[c_rev] = pd.to_numeric(df[c_rev], errors='coerce')
    no_numericos = int(df[[c_qty, c_rev]].isna().any(axis=1).sum())
    df = df.dropna(subset=[c_qty, c_rev])
    report['valores_no_numericos'] = no_numericos

    # ── Devoluciones y ajustes: se reportan antes de excluirlos ──────
    m_qty = df[c_qty] <= 0
    m_rev = df[c_rev] < 0
    m_excl = m_qty | m_rev

    if m_excl.any():
        dev = df.loc[m_excl, cols_id].copy()
        dev['motivo'] = np.where(
            (m_qty & m_rev)[m_excl], 'cantidad_y_revenue_negativos',
            np.where(m_qty[m_excl], 'cantidad_no_positiva',
                     'revenue_negativo'))
        tablas['devoluciones'] = dev.sort_values(c_date)
    else:
        tablas['devoluciones'] = pd.DataFrame(columns=cols_id + ['motivo'])

    report['qty_no_positiva'] = int(m_qty.sum())
    report['revenue_negativo_excluido'] = int(m_rev.sum())
    df = df.loc[~m_excl]

    # ── Outliers de transacción: se CAPAN (no se borran) ─────────────
    if isinstance(grupo_outlier, str):
        grupo_outlier = [grupo_outlier]
    g_cols = [colmap.get(k, k) for k in grupo_outlier]
    g_cols = [c for c in dict.fromkeys(g_cols) if c in df.columns]
    if not g_cols:                      # dimensión pedida ausente del CSV
        g_cols = [colmap['sku']]
    g_label = ' × '.join(g_cols)

    if len(df):
        grp = df.groupby(g_cols, observed=True)[c_qty]
        cap = grp.transform(lambda s: s.quantile(pct_outlier))
        # Si las cantidades son enteras el cap también debe serlo: media
        # unidad vendida no existe y pandas ya no permite meter un float
        # en una columna int. Nunca por debajo de 1 (capar a 0 borraría
        # la venta, que es justo lo que queremos evitar).
        if pd.api.types.is_integer_dtype(df[c_qty]):
            cap = cap.round().clip(lower=1)
        mediana = grp.transform('median')
        mask_out = df[c_qty] > cap

        if mask_out.any():
            pctl = grp.rank(pct=True) * 100
            out = df.loc[mask_out, cols_id].copy()
            out['mediana_grupo'] = mediana[mask_out].round(3)
            out['percentil'] = pctl[mask_out].round(4)
            out['veces_mediana'] = (df.loc[mask_out, c_qty]
                                    / mediana[mask_out]).round(2)
            out['cantidad_capada'] = cap[mask_out].round(3)
            out['agrupado_por'] = g_label
            tablas['outliers'] = out.sort_values('veces_mediana',
                                                 ascending=False)

            # Escalar revenue en la misma proporción que la cantidad
            # para no romper revenue ≈ qty × precio unitario.
            factor = cap[mask_out] / df.loc[mask_out, c_qty]
            df.loc[mask_out, c_rev] = df.loc[mask_out, c_rev] * factor
            df.loc[mask_out, c_qty] = cap[mask_out].astype(df[c_qty].dtype)
        else:
            tablas['outliers'] = pd.DataFrame(
                columns=cols_id + ['mediana_grupo', 'percentil',
                                   'veces_mediana', 'cantidad_capada',
                                   'agrupado_por'])

        report['outliers_capados'] = int(mask_out.sum())
        report['percentil_capeo'] = pct_outlier
        report['agrupado_por'] = g_label

        # Muestra para la gráfica de caja (acotada por memoria)
        c_dep = colmap['department']
        cols_disp = [c for c in ([c_dep] + g_cols + [c_qty])
                     if c in df.columns]
        disp = df[list(dict.fromkeys(cols_disp))]
        if len(disp) > MAX_MUESTRA_DISPERSION:
            disp = disp.sample(MAX_MUESTRA_DISPERSION, random_state=42)
        tablas['dispersion'] = disp.copy()
    else:
        report['outliers_capados'] = 0
        tablas['outliers'] = pd.DataFrame()
        tablas['dispersion'] = pd.DataFrame()

    # ── Normalización de strings en dimensiones presentes ────────────
    for key in DIM_KEYS:
        col = colmap.get(key)
        if col and col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    report['filas_inicial'] = n0
    report['filas_final'] = len(df)
    report['pct_removido'] = round((n0 - len(df)) / n0 * 100, 3) if n0 else 0.0
    report['tablas'] = tablas

    if verbose:
        for k, v in report.items():
            if k != 'tablas':
                print(f"  {k}: {v}")

    return df, report
