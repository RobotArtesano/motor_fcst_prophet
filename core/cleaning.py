"""Validación y limpieza genérica para datos transaccionales de ventas."""
import pandas as pd

REQUIRED_COLS = {
    'date':     'Order_Date',
    'region':   'Region',
    'category': 'Category',
    'quantity': 'Quantity',
    'revenue':  'Total_Price',
}


def validate_and_clean(df: pd.DataFrame, colmap: dict = REQUIRED_COLS,
                       verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Valida y limpia un dataset transaccional de ventas.
    Devuelve (df_limpio, reporte) donde reporte documenta cada acción.

    Decisiones de diseño:
    - Devoluciones (qty <= 0) se excluyen: se pronostica demanda bruta.
    - Outliers a nivel transacción (errores de captura) se capean al p99.9
      por categoría. Outliers de demanda agregada NO se tocan aquí:
      son información real que el modelo debe ver (holidays/regresores).
    """
    report = {}
    n0 = len(df)
    df = df.copy()

    missing = [v for v in colmap.values() if v not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")

    c_date, c_qty, c_rev = colmap['date'], colmap['quantity'], colmap['revenue']

    # Fechas inválidas
    if not pd.api.types.is_datetime64_any_dtype(df[c_date]):
        df[c_date] = pd.to_datetime(df[c_date], errors='coerce')
    bad_dates = df[c_date].isna().sum()
    df = df.dropna(subset=[c_date])
    report['fechas_invalidas'] = int(bad_dates)

    # Duplicados exactos
    dups = df.duplicated().sum()
    df = df.drop_duplicates()
    report['duplicados_exactos'] = int(dups)

    # Cantidades no positivas (devoluciones / errores)
    neg_qty = (df[c_qty] <= 0).sum()
    neg_rev = (df[c_rev] < 0).sum()
    df = df[df[c_qty] > 0]
    report['qty_no_positiva'] = int(neg_qty)
    report['revenue_negativo_excluido'] = int(neg_rev)

    # Nulos en columnas críticas
    crit = [c_qty, c_rev, colmap['region'], colmap['category']]
    null_critical = df[crit].isna().any(axis=1).sum()
    df = df.dropna(subset=crit)
    report['nulos_criticos'] = int(null_critical)

    # Outliers extremos a nivel transacción (p99.9 por categoría)
    cap = df.groupby(colmap['category'], observed=True)[c_qty].transform(
        lambda s: s.quantile(0.999))
    extreme = (df[c_qty] > cap).sum()
    df = df[df[c_qty] <= cap]
    report['outliers_transaccion_p999'] = int(extreme)

    # Normalización de strings en dimensiones
    for key in ['region', 'category']:
        col = colmap[key]
        df[col] = df[col].astype(str).str.strip()

    report['filas_inicial'] = n0
    report['filas_final'] = len(df)
    report['pct_removido'] = round((n0 - len(df)) / n0 * 100, 3) if n0 else 0.0

    if verbose:
        for k, v in report.items():
            print(f"  {k}: {v}")

    return df, report
