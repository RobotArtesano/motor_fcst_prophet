"""Construcción de series de tiempo a partir de datos transaccionales."""
import pandas as pd

from .cleaning import REQUIRED_COLS


def build_time_series(df: pd.DataFrame, region: str, category: str,
                      freq: str = 'W', target: str = 'revenue',
                      colmap: dict = REQUIRED_COLS) -> tuple[pd.DataFrame, str]:
    """
    Devuelve (DataFrame [ds, y] listo para Prophet, etiqueta del eje y).

    freq:   'D' (diario), 'W' (semanal), 'MS' (mensual)
    target: 'revenue' o 'units'

    Claves de diseño:
    - En 'D' los días sin ventas se rellenan con 0 (dato real, no hueco).
    - En 'W'/'MS' se recortan solo periodos en cero de los extremos.
    """
    c_date = colmap['date']
    mask = (df[colmap['region']] == region) & (df[colmap['category']] == category)
    sub = df.loc[mask].copy()

    if sub.empty:
        raise ValueError(f"Sin datos para {region} × {category}")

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
