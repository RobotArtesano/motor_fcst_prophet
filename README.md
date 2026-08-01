# 📈 Pronóstico de Demanda — Prophet + Optuna

App de forecasting al vuelo: sube un CSV transaccional de ventas, configura región, categoría, frecuencia y horizonte, y obtén un pronóstico con intervalos de confianza y métricas de demand planning (MAPE, Accuracy, Bias). Sin base de datos por diseño — el pronóstico vive en la sesión y la descarga CSV es la única persistencia.

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La primera instalación de `prophet` compila Stan y puede tardar varios minutos.

## Pruebas

```bash
python tests/run_all.py
```

Cuatro suites sin dependencias extra (scripts con asserts, no pytest): limpieza y agregación multinivel, parseo de fechas, manejo de duplicados, y render de la UI. Tardan ~2 minutos porque entrenan modelos Prophet reales.

## Formato de los datos

### CSV de ventas (obligatorio)

Descarga la **plantilla de ventas** desde la barra lateral de la app para ver el formato exacto.

Columnas requeridas (configurables en `core/cleaning.py` → `REQUIRED_COLS`):

| Columna | Tipo | Descripción |
|---|---|---|
| `Order_Date` | fecha | Fecha de la transacción |
| `Producto` | texto | SKU / producto |
| `Department` | texto | Departamento |
| `Store` | texto | Tienda / sucursal |
| `Region` | texto | Dimensión geográfica |
| `Quantity` | entero | Unidades vendidas |
| `Total_Price` | decimal | Importe de la línea |

Columnas opcionales (`OPTIONAL_COLS`), se usan solo si existen en el CSV:

| Columna | Para qué sirve |
|---|---|
| `Transaction_ID` | Folio del ticket. **Habilita la eliminación de duplicados** (sin él, dos filas idénticas se asumen ventas distintas) y permite rastrear devoluciones y outliers hasta el ticket. |
| `Customer_Type` | Canal (B2B/B2C) |
| `Category` | Categoría, entre departamento y SKU |
| `Subcategory` | Subcategoría |
| `Brand` | Marca |

Cualquier dimensión puede dejarse en "(Todas)" para agregar sobre ella, desde el total nacional hasta tienda × SKU. Los selectores van en cascada: cada filtro acota las opciones de los siguientes. A mayor granularidad, más riesgo de demanda intermitente: si la serie tiene >30% de periodos en cero, la app lo advierte y conviene subir de nivel de agregación.

Se aceptan `.csv`, `.csv.gz` y `.parquet`.

### Qué hace la limpieza con tus datos

La limpieza está diseñada para **no destruir señal**. El reporte de limpieza trae tres pestañas auditables y dos CSV descargables:

- **Fechas inválidas** — filas cuya fecha no se pudo interpretar, con el valor original de la columna para que veas qué formato traía. El orden día/mes se detecta solo (`31/12/2024` vs `12/31/2024`) y la app reporta cuál eligió y por qué. Si tu archivo es ambiguo —todos los días ≤ 12— o la detección se equivoca, fuérzalo con **"Formato de fecha"** en la barra lateral. Importa más de lo que parece: una fecha mal interpretada no se pierde, se guarda con el día y el mes invertidos.
- **Devoluciones y ajustes** — filas con cantidad ≤ 0 o revenue < 0. Se excluyen del pronóstico (no son demanda) pero se listan con fecha, SKU, tienda y folio para rastrearlas en el sistema origen: producto defectuoso, mal servicio en piso o error de captura.

  La columna `motivo` describe el **patrón de signos** (`cantidad_no_positiva`, `revenue_negativo`, `cantidad_y_revenue_negativos`), no la razón de negocio. Con el signo solo no se puede distinguir una devolución de una nota de crédito o de un ajuste de inventario — eso solo lo sabe el sistema origen. Si tus datos traen una columna de tipo de movimiento, se puede agregar como opcional para que el reporte clasifique de verdad en vez de inferir.
- **Outliers capados** — transacciones por encima del percentil configurable (p99.9 por defecto) dentro de su grupo. Se **capan, no se eliminan**: la cantidad se limita al percentil y el revenue se escala en la misma proporción. El reporte muestra la mediana del grupo, el percentil y cuántas veces la mediana era la fila original.

  Una compra muy grande se capa **aunque sea legítima**, y es intencional: el pronóstico predice demanda *recurrente*, y un evento que no se repite levantaría el nivel de la serie pidiendo inventario para un pico que no vuelve. Se conserva la fila y su fecha; se trunca la magnitud. Dos excepciones donde el capeo no es la herramienta correcta: si el mayoreo es **recurrente** conviene pronosticarlo como serie aparte filtrando por canal, y si el pico es **predecible** (contrato anual, temporada) va en el CSV de eventos.
- **Dispersión** — gráfica de caja por departamento para juzgar si el umbral de capeo es razonable.

El percentil de capeo y la dimensión de agrupación se ajustan en la barra lateral. Ponlo en 100% para desactivar el capeo.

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
