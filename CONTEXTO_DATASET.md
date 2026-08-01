# Contexto del dataset — App de pronóstico de bebidas

Documento de referencia sobre la naturaleza y estructura de los datos con los que trabaja esta app. Sirve para implementar correctamente el pronóstico a distintos niveles de granularidad (producto / categoría / región).

## Origen y naturaleza

Dataset **sintético** de Kaggle que simula ventas transaccionales de bebidas en el **mercado alemán**. Cada fila es una línea de pedido (una transacción de un producto en una fecha). No son datos reales de ninguna empresa: fueron generados artificialmente, lo cual tiene una consecuencia crítica descrita en la sección "Advertencia sobre la señal".

- **Tamaño:** 8,999,910 filas × 11 columnas (~550 MB en RAM con dtypes optimizados).
- **Rango temporal:** 2021-01-01 → 2023-12-30 (1,094 días · 156 semanas · 3 años completos).
- **Calidad:** cero nulos, cero duplicados, sin cantidades negativas. Es un dataset limpio de fábrica; el módulo de limpieza igual debe correr para que la app funcione con datos reales imperfectos.

## Esquema

| Columna | Tipo original | Tipo optimizado | Descripción |
|---|---|---|---|
| `Order_ID` | object | category | ID del pedido (agrupa varias líneas) |
| `Customer_ID` | object | category | ID del cliente |
| `Customer_Type` | object | category | Segmento: **B2B** o **B2C** |
| `Product` | object | category | Nombre del producto (47 únicos) |
| `Category` | object | category | Categoría del producto (4 únicas) |
| `Unit_Price` | float64 | float32 | Precio unitario (€) |
| `Quantity` | int64 | int32 | Unidades vendidas en la línea |
| `Discount` | float64 | float32 | Descuento aplicado (0.0–~0.15, proporción) |
| `Total_Price` | float64 | float32 | Importe de la línea (€) |
| `Region` | object | category | Bundesland alemán (16 únicos) |
| `Order_Date` | object | datetime64 | Fecha del pedido |

## Identidad de las columnas monetarias

```
Total_Price = Quantity × Unit_Price × (1 − Discount)
```

Importante al derivar variables o inyectar señal: si se escala `Quantity`, hay que recomputar `Total_Price` con esta identidad para mantener la consistencia.

## Dimensiones y jerarquía

El dataset tiene una **jerarquía de producto** anidada y dos dimensiones transversales:

```
Category (4)  →  Product (47)     [jerarquía: cada producto pertenece a una categoría]
Region (16)                       [dimensión geográfica, ortogonal a la de producto]
Customer_Type (2)                 [dimensión de segmento, ortogonal]
```

### Valores de cada dimensión

**Category (4):** Alcoholic Beverages · Juices · Soft Drinks · Water

**Region (16), los Bundesländer:** Baden-Württemberg · Bayern · Berlin · Brandenburg · Bremen · Hamburg · Hessen · Mecklenburg-Vorpommern · Niedersachsen · Nordrhein-Westfalen · Rheinland-Pfalz · Saarland · Sachsen · Sachsen-Anhalt · Schleswig-Holstein · Thüringen

**Product (47):** nombres reales de marca agrupados por categoría. Ejemplos observados:
- *Alcoholic Beverages:* Krombacher, Augustiner, Beck's, Kölsch, Merlot
- *Water:* Vio Wasser, Vittel, Volvic, Volvic Touch, Apollinaris, Selters
- *Soft Drinks:* Monster, Pepsi, Fanta, Club Mate, Mezzo Mix, Fritz-Kola
- *Juices:* Rauch Multivitamin, Cranberry Juice

**Customer_Type (2):** B2B · B2C

## Niveles de pronóstico soportables

La app debe permitir elegir el nivel de agregación de la serie. Combinaciones posibles y su cardinalidad aproximada:

| Nivel | Combinaciones | Notas |
|---|---|---|
| Región × Categoría | 16 × 4 = 64 | **Nivel actual del motor.** Series densas y estables. |
| Región × Producto | 16 × 47 = 752 | Granularidad fina; riesgo de intermitencia (ver abajo). |
| Producto (todas las regiones) | 47 | Serie por producto agregada nacionalmente. |
| Categoría (todas las regiones) | 4 | Muy agregada, muy densa. |
| Región (todas las categorías) | 16 | Agregada por geografía. |
| Total nacional | 1 | Máxima agregación. |

Opcionalmente cualquiera de estos niveles puede cruzarse además con `Customer_Type` (B2B/B2C), duplicando la cardinalidad.

### Implicación clave para el motor multinivel

**A mayor granularidad, más riesgo de demanda intermitente (series con muchos días en cero).** A nivel Región × Categoría las series son densas (~2,900 unidades/día en Bayern × Soft Drinks, cero días vacíos). Pero a nivel Región × Producto, dividir el volumen entre 47 productos puede dejar SKUs con ventas esporádicas y varios días sin transacción. Prophet asume demanda continua y suave: sobre series intermitentes tiende a **sobre-pronosticar** los días de cero y el MAPE queda indefinido.

Recomendación de diseño para el nivel producto:
1. Al construir la serie, medir el **% de días en cero** antes de modelar.
2. Si supera un umbral (p. ej. 30–40%), advertir al usuario y/o sugerir subir de granularidad (agregar a semanal, o a nivel categoría).
3. El relleno de calendario con ceros en frecuencia diaria (que el motor ya hace) es correcto y necesario aquí.
4. En una versión futura, series intermitentes deberían ir a un método específico (Croston/TSB) en lugar de Prophet.

## Advertencia sobre la señal (naturaleza sintética)

**Los datos crudos son prácticamente ruido blanco alrededor de una media plana.** Verificado empíricamente en Bayern × Soft Drinks (diario): media 2,891.7 unidades, std 482.8 (CV ≈ 16.7%), sin pico de verano, sin patrón por día de semana, sin tendencia. Las medias mensuales varían apenas ±3% y las de día-de-semana ±3%.

Consecuencias:
- Un modelo sobre la data cruda pronostica esencialmente la media. El MAPE se ve "decente" (~15%) pero no porque el modelo capture estructura, sino porque predecir la media de una serie plana es fácil.
- Para **demostrar** que el motor captura estacionalidad, tendencia y efecto de regresores, se generó una variante con **señal inyectada** a nivel transaccional: efecto de temperatura por categoría (Water +2%/°C, Soft Drinks +1.5%/°C, Alcoholic +0.8%/°C, Juices +0.2%/°C como control casi nulo), estacionalidad de calendario ±5% con pico en diciembre, y tendencia +3% anual. Esa variante (`demo_dataset.parquet`, recortada a 2 regiones) es la que conviene usar para demos y para que el motor "luzca".
- El dataset crudo sigue siendo válido para **validación estructural** (el motor no debe inventar señal donde no la hay: sobre la data plana debe dar coeficientes ≈0 y no sobreajustar).

## Regresores externos y eventos (opcionales)

El motor acepta:
- **Regresor continuo** (ej. temperatura, lluvia) vía CSV `[fecha, valor]`, con fallback de climatología si no cubre el horizonte. La columna `Discount` del propio dataset podría usarse como regresor de promoción en el futuro.
- **Eventos/promociones** vía CSV `[nombre, fecha_inicio, duracion_dias]`, modelados como holidays personalizados de Prophet. Requieren ocurrencias históricas para que el efecto sea estimable.
- **Holidays por país:** para este dataset el país es Alemania (`DE`), configurable por selectbox.
