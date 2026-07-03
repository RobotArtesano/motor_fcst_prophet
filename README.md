# 📈 Pronóstico de Demanda — Prophet + Optuna

App de forecasting al vuelo: sube un CSV transaccional de ventas, configura región, categoría, frecuencia y horizonte, y obtén un pronóstico con intervalos de confianza y métricas de demand planning (MAPE, Accuracy, Bias). Sin base de datos por diseño — el pronóstico vive en la sesión y la descarga CSV es la única persistencia.

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La primera instalación de `prophet` compila Stan y puede tardar varios minutos.

## Formato de los datos

### CSV de ventas (obligatorio)

Columnas requeridas (configurables en `core/cleaning.py` → `REQUIRED_COLS`):

| Columna | Tipo | Descripción |
|---|---|---|
| `Order_Date` | fecha | Fecha de la transacción |
| `Region` | texto | Dimensión geográfica |
| `Category` | texto | Categoría del producto |
| `Quantity` | entero | Unidades vendidas |
| `Total_Price` | decimal | Importe de la línea |

Se aceptan `.csv`, `.csv.gz` y `.parquet`.

### CSV de clima / regresor externo (opcional)

Dos columnas: fecha y valor numérico (ej. temperatura, precipitación). Si el archivo no cubre el horizonte de pronóstico, los periodos faltantes se rellenan con **climatología histórica** (promedio por día del año ±7 días) y la app lo advierte. El regresor pierde valor a medida que el horizonte excede la cobertura real del archivo.

### CSV de eventos / promociones (opcional)

Un solo archivo con eventos **históricos y futuros**, una fila por ocurrencia:

```csv
nombre,fecha_inicio,duracion_dias
promo_2x1,2023-03-13,4
black_friday,2023-11-24,3
promo_2x1,2026-09-21,4
```

Reglas:
- El `nombre` es la llave que vincula pasado y futuro: debe ser idéntico entre ocurrencias (la app muestra los nombres detectados para verificar).
- Los eventos futuros sin ocurrencias históricas no tienen efecto estimable — la app lo advierte.
- Prophet estima un efecto promedio por nombre; promociones de intensidad muy distinta conviene nombrarlas distinto.
- Para modelar eventos puntuales se recomienda frecuencia diaria.

## Privacidad y datos sensibles

- Los datos suben cifrados (HTTPS) al servidor donde corre la app y viven **solo en RAM**; no se escriben a disco ni a base de datos.
- Los cachés expiran automáticamente (TTL 1 hora) y el botón **Limpiar datos** los borra de inmediato.
- En Streamlit Community Cloud la app es pública y corre en infraestructura de terceros — adecuada para demos con datos sintéticos. Para datos reales sensibles: despliegue propio (Railway/servidor) con autenticación, o ejecución local.

## Despliegue

**Streamlit Community Cloud (gratis):** repo en GitHub → share.streamlit.io → seleccionar `app.py`. Límite ~1 GB RAM.

**Railway:** comando de inicio `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Arquitectura

```
app.py                  # UI (Streamlit)
core/
├── cleaning.py         # Validación y limpieza genérica (colmap configurable)
├── aggregation.py      # Transacciones → serie de tiempo (D/W/MS)
├── engine.py           # Prophet + Optuna + regresor + holidays + eventos
└── metrics.py          # MAPE, Accuracy, Bias
```

El motor es agnóstico al dominio: cualquier dataset transaccional con las columnas mínimas funciona (bebidas, paraguas, lo que sea). El regresor externo es opcional y enchufable — el criterio para usar uno es que su valor futuro sea conocible o pronosticable.

## Validación del motor

El pipeline fue validado contra un proceso generador de datos conocido (señal sintética inyectada: efecto de temperatura β=1.5%/°C, estacionalidad anual ±5%, tendencia +3% anual). El motor recuperó β=1.72%/°C, tendencia 4.47% y MAPE 14.5% contra un techo teórico de ruido de 16.7%.

## Roadmap (V2+)

- Más modelos: suavizamiento exponencial, índices estacionales + regresión, XGBoost, ensambles, TimesFM
- Comparación de modelos con FVA (Forecast Value Added)
- Persistencia en base de datos y API (FastAPI)
- Regresor continuo de descuentos/promociones
