"""Motor de pronóstico: Prophet + Optuna, regresor externo opcional,
holidays por país y eventos/promociones vía CSV."""
import logging

import numpy as np
import pandas as pd
import optuna
from prophet import Prophet
from prophet.diagnostics import cross_validation

from .aggregation import build_time_series, etiqueta_serie
from .cleaning import REQUIRED_COLS, OPTIONAL_COLS
from .metrics import metricas_forecast

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
logging.getLogger('prophet').setLevel(logging.WARNING)
optuna.logging.set_verbosity(optuna.logging.WARNING)

HOLDOUT_DEFAULT = {'D': 60, 'W': 12, 'MS': 6}
UMBRAL_INTERMITENCIA = 0.30  # % de periodos en cero que dispara advertencia
CV_CFG = {
    'D':  ('540 days', '90 days', '30 days'),
    'W':  ('560 days', '112 days', '56 days'),
    'MS': ('600 days', '120 days', '90 days'),
}


def _preparar_regresor(df_reg: pd.DataFrame, fechas_necesarias: pd.DatetimeIndex,
                       col_fecha: str, col_valor: str,
                       freq: str = 'D') -> tuple[pd.DataFrame, list]:
    """
    Alinea el regresor al calendario requerido (histórico + horizonte).
    Fechas futuras sin dato -> se rellenan con CLIMATOLOGÍA: promedio
    histórico por día-del-año suavizado ±7 días.
    """
    adv = []
    reg = df_reg[[col_fecha, col_valor]].copy()
    reg[col_fecha] = pd.to_datetime(reg[col_fecha], errors='coerce')
    reg = reg.dropna(subset=[col_fecha]).rename(
        columns={col_fecha: 'ds', col_valor: 'reg'})
    reg['reg'] = pd.to_numeric(reg['reg'], errors='coerce')
    reg = reg.dropna(subset=['reg'])

    reg = reg.set_index('ds')['reg'].resample(freq).mean().reset_index()

    full = pd.DataFrame({'ds': fechas_necesarias}).merge(reg, on='ds', how='left')
    n_faltantes = int(full['reg'].isna().sum())

    if n_faltantes > 0:
        hist = reg.dropna().copy()
        if hist.empty:
            raise ValueError("El CSV del regresor no contiene datos válidos.")
        hist['doy'] = hist['ds'].dt.dayofyear
        media_global = hist['reg'].mean()
        clim = {}
        for d in range(1, 367):
            vecinos = [(d + off - 1) % 366 + 1 for off in range(-7, 8)]
            vals = hist.loc[hist['doy'].isin(vecinos), 'reg']
            clim[d] = vals.mean() if len(vals) else media_global
        mask = full['reg'].isna()
        full.loc[mask, 'reg'] = full.loc[mask, 'ds'].dt.dayofyear.map(clim)
        adv.append(
            f"⚠ El regresor no cubría {n_faltantes} periodos. Se rellenó con "
            f"climatología histórica (promedio por día del año ±7d). El "
            f"pronóstico en esos periodos asume condiciones 'típicas'.")
    return full, adv


def _preparar_eventos(df_eventos: pd.DataFrame, freq: str,
                      fin_historia: pd.Timestamp) -> tuple[pd.DataFrame, list]:
    """
    Convierte CSV [nombre, fecha_inicio, duracion_dias] al formato de
    holidays de Prophet. Valida consistencia histórico/futuro.
    """
    adv = []
    cols = ['nombre', 'fecha_inicio', 'duracion_dias']
    if not all(c in df_eventos.columns for c in cols):
        raise ValueError(
            f"El CSV de eventos requiere columnas {cols}. "
            f"Recibido: {df_eventos.columns.tolist()}")

    ev = df_eventos.copy()
    ev['fecha_inicio'] = pd.to_datetime(ev['fecha_inicio'], errors='coerce')
    n_bad = int(ev['fecha_inicio'].isna().sum())
    if n_bad:
        adv.append(f"⚠ {n_bad} eventos con fecha inválida fueron descartados.")
        ev = ev.dropna(subset=['fecha_inicio'])

    ev['duracion_dias'] = (pd.to_numeric(ev['duracion_dias'], errors='coerce')
                             .fillna(1).astype(int))
    ev['nombre'] = ev['nombre'].astype(str).str.strip()

    holidays_df = pd.DataFrame({
        'holiday':      ev['nombre'],
        'ds':           ev['fecha_inicio'],
        'lower_window': 0,
        'upper_window': (ev['duracion_dias'] - 1).clip(lower=0),
    })

    # Eventos cuyo nombre SOLO aparece en el futuro: sin historia, sin efecto
    pasado = set(holidays_df.loc[holidays_df['ds'] <= fin_historia, 'holiday'])
    futuro = set(holidays_df.loc[holidays_df['ds'] > fin_historia, 'holiday'])
    solo_futuro = sorted(futuro - pasado)
    if solo_futuro:
        adv.append(
            f"⚠ Eventos con ocurrencias SOLO futuras (sin historia, el modelo "
            f"no puede estimar su efecto): {', '.join(solo_futuro[:5])}"
            f"{'...' if len(solo_futuro) > 5 else ''}")

    # Eventos con una sola ocurrencia histórica: efecto poco confiable
    hist_counts = holidays_df.loc[holidays_df['ds'] <= fin_historia,
                                  'holiday'].value_counts()
    solo_una = hist_counts[hist_counts == 1].index.tolist()
    if solo_una:
        adv.append(
            f"⚠ Eventos con una sola ocurrencia histórica (efecto poco "
            f"confiable): {', '.join(solo_una[:5])}"
            f"{'...' if len(solo_una) > 5 else ''}")

    if freq != 'D':
        adv.append(
            "⚠ Con frecuencia semanal/mensual los efectos de eventos "
            "puntuales se diluyen en el periodo agregado. Se recomienda "
            "frecuencia diaria para modelar eventos.")

    return holidays_df, adv


def ejecutar_pronostico(
    df_limpio: pd.DataFrame,
    filtros: dict = None,
    freq: str = 'D',
    target: str = 'units',
    horizonte: int = 30,
    df_regresor: pd.DataFrame = None,
    pais_holidays: str = None,
    df_eventos: pd.DataFrame = None,
    n_trials: int = 15,
    interval_width: float = 0.85,
    holdout: int = None,
    colmap: dict = None,
    progress_callback=None,   # callable(trial_num, n_trials, best_value)
) -> dict:
    """Motor completo. Devuelve dict con forecast, métricas, modelo,
    hiperparámetros, advertencias y configuración.

    `filtros` define el nivel de agregación: dict {clave: valor} con las
    claves de DIM_KEYS (region, store, department, category, subcategory,
    brand, sku, chanel). Lo que no se filtra se agrega; sin filtros la
    serie es el total del dataset.
    """
    adv = []
    if colmap is None:
        colmap = {**REQUIRED_COLS, **OPTIONAL_COLS}
    filtros = {k: v for k, v in (filtros or {}).items() if v is not None}

    # 1) Serie de tiempo
    ts, y_label = build_time_series(df_limpio, filtros, freq, target, colmap)
    serie_label = etiqueta_serie(filtros)

    # 1b) Intermitencia: Prophet asume demanda continua; sobre series con
    # muchos ceros tiende a sobre-pronosticar y el MAPE pierde sentido.
    pct_ceros = float((ts['y'] == 0).mean())
    if pct_ceros > UMBRAL_INTERMITENCIA:
        adv.append(
            f"⚠ Serie intermitente: {pct_ceros * 100:.0f}% de los periodos "
            f"sin venta. Prophet asume demanda continua y tiende a "
            f"sobre-pronosticar los ceros; las métricas excluyen periodos "
            f"en cero. Considera subir el nivel de agregación (categoría "
            f"en vez de producto, o frecuencia semanal/mensual). Series "
            f"intermitentes ameritan métodos específicos (Croston/TSB) "
            f"en una versión futura.")

    # 2) Hold-out
    if holdout is None:
        holdout = HOLDOUT_DEFAULT[freq]
    if len(ts) < holdout * 4:
        adv.append(f"⚠ Serie corta ({len(ts)} periodos) para hold-out de "
                   f"{holdout}. Métricas menos confiables.")

    # 3) Calendario histórico + futuro
    futuro_idx = pd.date_range(ts['ds'].max(), periods=horizonte + 1,
                               freq=freq)[1:]
    calendario = pd.DatetimeIndex(ts['ds']).append(futuro_idx)

    # 4) Regresor continuo opcional
    usa_regresor = df_regresor is not None
    reg_full = None
    if usa_regresor:
        cols = df_regresor.columns.tolist()
        reg_full, reg_warn = _preparar_regresor(
            df_regresor, calendario, col_fecha=cols[0], col_valor=cols[1],
            freq=freq)
        adv += reg_warn
        ts = ts.merge(reg_full, on='ds', how='left')

    # 5) Eventos opcionales
    usa_eventos = df_eventos is not None
    eventos_prophet = None
    if usa_eventos:
        eventos_prophet, ev_warn = _preparar_eventos(
            df_eventos, freq, fin_historia=ts['ds'].max())
        adv += ev_warn

    usa_holidays = (pais_holidays is not None) or usa_eventos

    # 6) Split temporal
    cutoff = ts['ds'].iloc[-(holdout + 1)]
    train = ts[ts['ds'] <= cutoff].copy()
    test = ts[ts['ds'] > cutoff].copy()

    # 7) Constructor del modelo
    def _crear(params):
        m = Prophet(
            changepoint_prior_scale=params['cps'],
            seasonality_prior_scale=params['sps'],
            seasonality_mode=params['mode'],
            holidays=eventos_prophet,
            holidays_prior_scale=params.get('hps', 10.0),
            yearly_seasonality=True,
            weekly_seasonality=(freq == 'D'),
            daily_seasonality=False,
            interval_width=interval_width,
        )
        if pais_holidays:
            m.add_country_holidays(country_name=pais_holidays)
        if usa_regresor:
            m.add_regressor('reg', prior_scale=params['rps'], standardize=True)
        return m

    # 8) Optuna
    ini, per, hor = CV_CFG[freq]

    def _objective(trial):
        params = {
            'cps':  trial.suggest_float('cps', 0.001, 0.5, log=True),
            'sps':  trial.suggest_float('sps', 0.01, 10.0, log=True),
            'mode': trial.suggest_categorical('mode',
                                              ['additive', 'multiplicative']),
        }
        if usa_regresor:
            params['rps'] = trial.suggest_float('rps', 0.01, 10.0, log=True)
        if usa_holidays:
            params['hps'] = trial.suggest_float('hps', 0.01, 10.0, log=True)
        m = _crear(params)
        m.fit(train)
        df_cv = cross_validation(m, initial=ini, period=per, horizon=hor,
                                 parallel=None, disable_tqdm=True)
        # MAPE manual excluyendo y==0 (misma convención que metrics.py).
        # performance_metrics de Prophet OMITE la columna 'mape' cuando
        # hay ceros en la ventana de CV (series intermitentes) y accederla
        # rompería con KeyError.
        y_cv = df_cv['y'].values
        nz = y_cv != 0
        if nz.any():
            mape = float(np.mean(np.abs(df_cv['yhat'].values[nz] - y_cv[nz])
                                 / np.abs(y_cv[nz])))
        else:
            mape = float('inf')  # sin periodos evaluables en CV
        if progress_callback:
            best = min(mape, trial.study.best_value) \
                if trial.number > 0 else mape
            progress_callback(trial.number + 1, n_trials, best)
        return mape

    study = optuna.create_study(
        direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    params = dict(study.best_params)

    # 9) Evaluación honesta en hold-out
    m_eval = _crear(params)
    m_eval.fit(train)
    cols_pred = ['ds'] + (['reg'] if usa_regresor else [])
    pred_test = m_eval.predict(test[cols_pred])
    mets = metricas_forecast(test['y'].values, pred_test['yhat'].values)
    if mets['MAPE'] is None:
        adv.append("⚠ Todos los periodos del hold-out tienen venta cero: "
                   "MAPE/Accuracy/Bias quedan indefinidos.")
    cobertura = float(((test['y'].values >= pred_test['yhat_lower'].values) &
                       (test['y'].values <= pred_test['yhat_upper'].values))
                      .mean())

    # Serie de evaluación para graficar hold-out vs predicción
    eval_df = test[['ds', 'y']].merge(
        pred_test[['ds', 'yhat', 'yhat_lower', 'yhat_upper']], on='ds')

    # 10) Modelo final: toda la serie + forecast del horizonte
    m_final = _crear(params)
    m_final.fit(ts[['ds', 'y'] + (['reg'] if usa_regresor else [])])
    fut = pd.DataFrame({'ds': futuro_idx})
    if usa_regresor:
        fut = fut.merge(reg_full, on='ds', how='left')
    fcst = m_final.predict(fut)

    forecast_out = fcst[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    forecast_out.columns = ['fecha', 'pronostico',
                            'limite_inferior', 'limite_superior']

    return {
        'forecast':        forecast_out,
        'serie_historica': ts[['ds', 'y']],
        'evaluacion':      eval_df,
        'metricas':        {**mets, 'Cobertura_IC': round(cobertura * 100, 1)},
        'modelo':          m_final,
        'hiperparametros': params,
        'mape_cv':         (round(study.best_value * 100, 2)
                            if np.isfinite(study.best_value) else None),
        'advertencias':    adv,
        'config': {'filtros': filtros,
                   'serie_label': serie_label, 'freq': freq,
                   'target': target, 'horizonte': horizonte,
                   'y_label': y_label, 'interval_width': interval_width,
                   'usa_regresor': usa_regresor,
                   'pais_holidays': pais_holidays,
                   'usa_eventos': usa_eventos},
    }
