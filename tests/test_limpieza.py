"""Valida los 5 puntos pedidos sobre core/cleaning.py y el motor."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core import (validate_and_clean, ejecutar_pronostico, REQUIRED_COLS,
                  OPTIONAL_COLS, build_time_series)

rng = np.random.default_rng(11)
fechas = pd.date_range('2021-01-01', '2023-12-31', freq='D')
SKUS = {'Coca 600ml': ('Bebidas', 'Refrescos', 'Coca-Cola', 18.0),
        'Sabritas 45g': ('Botanas', 'Frituras', 'Sabritas', 18.0),
        'Leche 1L': ('Lacteos', 'Leche', 'Lala', 25.0),
        'Pan Bimbo': ('Panaderia', 'Pan de caja', 'Bimbo', 40.0)}
TIENDAS = [('Tienda 001', 'Centro'), ('Tienda 004', 'Norte')]

filas = []
for d in fechas:
    for sku, (dep, sub, marca, precio) in SKUS.items():
        for tienda, region in TIENDAS:
            q = int(rng.integers(1, 10))
            filas.append([d, sku, dep, tienda, region, q, q * precio,
                          'B2C', 'Abarrotes', sub, marca])

cols = ['Order_Date', 'Producto', 'Department', 'Store', 'Region',
        'Quantity', 'Total_Price', 'Customer_Type', 'Category',
        'Subcategory', 'Brand']
df = pd.DataFrame(filas, columns=cols)
n_base = len(df)

# ── casos especiales ────────────────────────────────────────────────
# (a) 5 ventas legitimas identicas: mismo dia, tienda, sku, cantidad
dup = [pd.Timestamp('2023-06-15'), 'Coca 600ml', 'Bebidas', 'Tienda 001',
       'Centro', 3, 54.0, 'B2C', 'Abarrotes', 'Refrescos', 'Coca-Cola']
df = pd.concat([df, pd.DataFrame([dup] * 5, columns=cols)], ignore_index=True)

# (b) compra B2B masiva legitima (outlier)
QTY_B2B, PRECIO_B2B = 8000, 18.0
b2b = [pd.Timestamp('2023-12-20'), 'Coca 600ml', 'Bebidas', 'Tienda 004',
       'Norte', QTY_B2B, QTY_B2B * PRECIO_B2B, 'B2B', 'Abarrotes',
       'Refrescos', 'Coca-Cola']
df = pd.concat([df, pd.DataFrame([b2b], columns=cols)], ignore_index=True)

# (c) devolucion (qty negativa)
dev = [pd.Timestamp('2023-07-01'), 'Pan Bimbo', 'Panaderia', 'Tienda 001',
       'Centro', -4, -160.0, 'B2C', 'Abarrotes', 'Pan de caja', 'Bimbo']
# (d) ajuste de saldo: qty positiva pero revenue negativo
aju = [pd.Timestamp('2023-07-02'), 'Leche 1L', 'Lacteos', 'Tienda 004',
       'Norte', 1, -50.0, 'B2B', 'Abarrotes', 'Leche', 'Lala']
df = pd.concat([df, pd.DataFrame([dev, aju], columns=cols)],
               ignore_index=True)

print(f"dataset: {len(df):,} filas ({n_base:,} base + 8 especiales)")

# ════════ PUNTO 2 — duplicados ════════════════════════════════════
print("\n── PUNTO 2: duplicados ──")
c1, r1 = validate_and_clean(df)
n_coca = ((c1['Order_Date'] == '2023-06-15') & (c1['Producto'] == 'Coca 600ml')
          & (c1['Store'] == 'Tienda 001')).sum()
print(f"sin Transaction_ID -> {n_coca} filas del dia duplicado "
      f"(esperado 6: 1 base + 5 identicas) | dedup: {r1['dedup_aplicado'][:40]}")
assert n_coca == 6, f"se borraron ventas legitimas: {n_coca}"

# mismo folio + linea identica = captura doble -> si deduplica
df_txn = df.copy()
df_txn['Transaction_ID'] = ['TRX-%06d' % i for i in range(len(df_txn))]
idx_dups = df_txn.index[-8:-3]           # las 5 identicas
df_txn.loc[idx_dups, 'Transaction_ID'] = 'TRX-MISMO-TICKET'
c2, r2 = validate_and_clean(df_txn)
n_coca2 = ((c2['Order_Date'] == '2023-06-15') & (c2['Producto'] == 'Coca 600ml')
           & (c2['Store'] == 'Tienda 001')).sum()
print(f"con Transaction_ID repetido -> {n_coca2} filas "
      f"(esperado 2) | duplicados_exactos={r2['duplicados_exactos']}")
assert n_coca2 == 2, n_coca2

# ════════ PUNTO 3 — outliers: capar, no borrar ════════════════════
print("\n── PUNTO 3: outliers ──")
sel_b2b = ((c1['Order_Date'] == '2023-12-20') &
           (c1['Store'] == 'Tienda 004') &
           (c1['Producto'] == 'Coca 600ml') &
           (c1['Customer_Type'] == 'B2B'))
fila_b2b = c1[sel_b2b]
assert len(fila_b2b) == 1, "la compra B2B fue ELIMINADA"
q_cap = float(fila_b2b['Quantity'].iloc[0])
rev_cap = float(fila_b2b['Total_Price'].iloc[0])
print(f"compra B2B sobrevive: qty {QTY_B2B} -> {q_cap:.1f}, "
      f"revenue {QTY_B2B * PRECIO_B2B:,.0f} -> {rev_cap:,.1f}")
assert q_cap < QTY_B2B, "no se capo"
assert abs(rev_cap / q_cap - PRECIO_B2B) < 0.01, "revenue no escalado"

out = r1['tablas']['outliers']
print(f"reporte outliers: {len(out)} filas | columnas: {list(out.columns)}")
for c in ['mediana_grupo', 'percentil', 'veces_mediana', 'cantidad_capada']:
    assert c in out.columns, c
print(out[['Producto', 'Store', 'Quantity', 'mediana_grupo', 'percentil',
           'veces_mediana']].to_string(index=False))

# agrupar por SKU x Canal: la compra B2B se mide contra otras B2B
c_bc, r_bc = validate_and_clean(df, grupo_outlier=('sku', 'chanel'))
fila_bc = c_bc[(c_bc['Order_Date'] == '2023-12-20') &
               (c_bc['Producto'] == 'Coca 600ml') &
               (c_bc['Customer_Type'] == 'B2B')]
print(f"agrupado por {r_bc['agrupado_por']}: la unica compra B2B de ese SKU "
      f"queda en qty={float(fila_bc['Quantity'].iloc[0]):,.0f} "
      f"(capados={r_bc['outliers_capados']})")
assert float(fila_bc['Quantity'].iloc[0]) == QTY_B2B, \
    "B2B capada contra la distribucion de menudeo"

# grupo inexistente en el CSV -> cae a SKU sin romper
_, r_fb = validate_and_clean(df.drop(columns=['Customer_Type']),
                             grupo_outlier=('sku', 'chanel'))
print(f"columna ausente -> fallback a '{r_fb['agrupado_por']}'")
assert r_fb['agrupado_por'] == 'Producto'

# percentil 100 = sin capeo
c3, r3 = validate_and_clean(df, pct_outlier=1.0)
assert r3['outliers_capados'] == 0
q_sin = c3[(c3['Order_Date'] == '2023-12-20') &
           (c3['Store'] == 'Tienda 004') &
           (c3['Producto'] == 'Coca 600ml') &
           (c3['Customer_Type'] == 'B2B')]['Quantity'].iloc[0]
print(f"con percentil=100 -> qty intacta: {q_sin:.0f}")
assert q_sin == QTY_B2B

# ════════ PUNTO 4 — revenue negativo ══════════════════════════════
print("\n── PUNTO 4: revenue negativo ──")
assert (c1['Total_Price'] < 0).sum() == 0, "sobrevivio revenue negativo"
assert (c1['Quantity'] <= 0).sum() == 0, "sobrevivio qty no positiva"
print(f"excluidos -> qty_no_positiva={r1['qty_no_positiva']}, "
      f"revenue_negativo={r1['revenue_negativo_excluido']}")

# ════════ PUNTO 5 — reporte de devoluciones ═══════════════════════
print("\n── PUNTO 5: reporte de devoluciones ──")
devol = r1['tablas']['devoluciones']
print(f"reporte: {len(devol)} filas | columnas: {list(devol.columns)}")
print(devol.to_string(index=False))
assert len(devol) == 2
assert set(devol['motivo']) == {'cantidad_y_revenue_negativos',
                                'revenue_negativo'}

# con Transaction_ID el reporte lo incluye para rastrear el ticket
devol2 = r2['tablas']['devoluciones']
assert 'Transaction_ID' in devol2.columns
print(f"con folio -> columnas: {list(devol2.columns)}")

# ════════ PUNTO 1 — esquema requerido/opcional ════════════════════
print("\n── PUNTO 1: esquema ──")
try:
    validate_and_clean(df.drop(columns=['Store']))
    raise AssertionError("debio fallar por falta de Store")
except ValueError as e:
    print(f"falta requerida -> {e}")

df_min = df.drop(columns=list(OPTIONAL_COLS.values()), errors='ignore')
c4, r4 = validate_and_clean(df_min)
print(f"solo requeridas -> ok, {r4['filas_final']:,} filas")

# ════════ Motor con filtros multinivel ════════════════════════════
print("\n── Motor: filtros multinivel ──")
for filtros in [{}, {'region': 'Centro'},
                {'store': 'Tienda 001', 'department': 'Bebidas'},
                {'sku': 'Coca 600ml', 'chanel': 'B2C'}]:
    ts, _ = build_time_series(c1, filtros, freq='W', target='units')
    print(f"  {str(filtros):55s} -> {len(ts):3d} semanas, "
          f"{ts['y'].sum():,.0f} u")

res = ejecutar_pronostico(df_limpio=c1,
                          filtros={'store': 'Tienda 001', 'sku': 'Coca 600ml'},
                          freq='W', target='units', horizonte=8, n_trials=2)
print(f"forecast -> {res['config']['serie_label']} | "
      f"MAPE {res['metricas']['MAPE']}% | {len(res['forecast'])} periodos")

print("\nTODO OK")
