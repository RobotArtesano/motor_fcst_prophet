"""Métricas de forecast usadas en demand planning."""
import numpy as np


def metricas_forecast(y_real: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    MAPE:     error porcentual absoluto medio
    Accuracy: 1 - MAPE (convención de demand planning)
    Bias:     error porcentual medio CON signo
              (+ = sobre-pronóstico, - = sub-pronóstico)

    Nota: los periodos con y_real == 0 se excluyen del cálculo
    (MAPE indefinido); si abundan, considerar WAPE en V2.
    """
    y_real = np.asarray(y_real, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = y_real != 0
    if not mask.any():
        return {'MAPE': None, 'Accuracy': None, 'Bias': None}

    yr, yp = y_real[mask], y_pred[mask]
    ape = np.abs(yp - yr) / np.abs(yr)
    pe = (yp - yr) / np.abs(yr)
    mape = ape.mean()
    return {
        'MAPE':     round(float(mape) * 100, 2),
        'Accuracy': round((1 - float(mape)) * 100, 2),
        'Bias':     round(float(pe.mean()) * 100, 2),
    }
