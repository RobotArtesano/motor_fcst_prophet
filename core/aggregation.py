"""Construcción de series de tiempo a partir de datos transaccionales."""
import pandas as pd

from .cleaning import REQUIRED_COLS, OPTIONAL_COLS, DIM_KEYS

COLMAP_DEFAULT = {**REQUIRED_COLS, **OPTIONAL_COLS}


def etiqueta_serie(filtros: dict) -> str:
    """Nombre legible del nivel de agregación elegido."""
    activos = [str(v) for k, v in (filtros or {}).items() if v is not None]
    return ' × '.join(activos) if activos else 'Total (todas las dimensiones)'


def build_time_series(df: pd.DataFrame, filtros: dict = None,
                      freq: str = 'W', target: str = 'revenue',
                      colmap: dict = None) -> tuple[pd.DataFrame, str]:
    """
    Devuelve (DataFrame [ds, y] listo para Prophet, etiqueta del eje y).

    freq:    'D' (diario), 'W' (semanal), 'MS' (mensual)
    target:  'revenue' o 'units'
    filtros: dict {clave_lógica: valor} con las claves de DIM_KEYS
             (region, store, department, category, subcategory, brand,
             sku, chanel). Una clave ausente o en None agrega sobre esa
             dimensión; sin filtros la serie es el total del dataset.

    Claves de diseño:
    - En 'D' los días sin ventas se rellenan con 0 (dato real, no hueco).
    - En 'W'/'MS' se recortan solo periodos en cero de los extremos.
    """
    if colmap is None:
        colmap = COLMAP_DEFAULT
    filtros = {k: v for k, v in (filtros or {}).items() if v is not None}

    desconocidas = [k for k in filtros if k not in DIM_KEYS]
    if desconocidas:
        raise ValueError(f"Dimensiones no reconocidas: {desconocidas}. "
                         f"Válidas: {DIM_KEYS}")

    c_date = colmap['date']
    mask = pd.Series(True, index=df.index)
    for key, val in filtros.items():
        col = colmap.get(key)
        if col is None or col not in df.columns:
            raise ValueError(
                f"El dataset no tiene columna para filtrar por '{key}'")
        mask &= df[col] == val

    sub = df.loc[mask].copy()
    if sub.empty:
        raise ValueError(f"Sin datos para {etiqueta_serie(filtros)}")

    if target == 'revenue':
        sub['_y'] = sub[colmap['revenue']]
        y_label = 'Revenue'
    elif target == 'units':
        sub['_y'] = sub[colmap['quantity']]
        y_label = 'Unidades vendidas'
    else:
        raise ValueError("target debe ser 'revenue' o 'units'")

    ts = (sub.set_index(c_date)['_y']
             .resample(freq).sum()
             .reset_index()
             .rename(columns={c_date: 'ds', '_y': 'y'}))

    if freq == 'D':
        full_cal = pd.DataFrame({
            'ds': pd.date_range(ts['ds'].min(), ts['ds'].max(), freq='D')})
        ts = full_cal.merge(ts, on='ds', how='left').fillna({'y': 0})
    else:
        nonzero = ts['y'] > 0
        if nonzero.any():
            ts = ts.loc[nonzero.idxmax(): nonzero[::-1].idxmax()].reset_index(drop=True)

    return ts, y_label
