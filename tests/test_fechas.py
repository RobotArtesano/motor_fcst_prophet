"""Valida el parseo robusto de fechas (autodeteccion + override)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from core.cleaning import _parsear_fechas, validate_and_clean

fechas = pd.date_range('2023-01-01', '2023-12-31', freq='D')


def armar(fmt, n_por_dia=2):
    filas = []
    for d in fechas:
        for i in range(n_por_dia):
            filas.append([d.strftime(fmt), f'SKU-{i}', 'Dep', 'T1', 'Centro',
                          3, 54.0])
    return pd.DataFrame(filas, columns=[
        'Order_Date', 'Producto', 'Department', 'Store', 'Region',
        'Quantity', 'Total_Price'])


# ── 1. dd/mm/yyyy: el caso del usuario ──────────────────────────────
print("── dd/mm/yyyy (caso reportado) ──")
df = armar('%d/%m/%Y')
s, info = _parsear_fechas(df['Order_Date'])
perdidas = int(s.isna().sum())
print(f"autodeteccion -> {info['orden']}, perdidas {perdidas}/{len(s)}")
assert perdidas == 0, f"se perdieron {perdidas}"
assert 'día primero' in info['orden']
# y las fechas deben ser CORRECTAS, no invertidas
assert s.iloc[0] == pd.Timestamp('2023-01-01')
idx15 = df.index[df['Order_Date'] == '15/03/2023'][0]
assert s.loc[idx15] == pd.Timestamp('2023-03-15'), s.loc[idx15]
print("  15/03/2023 ->", s.loc[idx15].date(), "(correcto: 15 de marzo)")

# lo que pasaba ANTES del fix
viejo = pd.to_datetime(df['Order_Date'], errors='coerce')
print(f"  comportamiento anterior -> perdidas {int(viejo.isna().sum()):,}/"
      f"{len(viejo):,} ({viejo.isna().mean() * 100:.1f}%)")

# ── 2. mm/dd/yyyy: no romper datasets gringos ───────────────────────
print("\n── mm/dd/yyyy ──")
df2 = armar('%m/%d/%Y')
s2, info2 = _parsear_fechas(df2['Order_Date'])
print(f"autodeteccion -> {info2['orden']}, perdidas {int(s2.isna().sum())}")
assert s2.isna().sum() == 0
assert 'mes primero' in info2['orden']
idx = df2.index[df2['Order_Date'] == '03/15/2023'][0]
assert s2.loc[idx] == pd.Timestamp('2023-03-15')

# ── 3. ISO: no debe marcarse ambiguo ────────────────────────────────
print("\n── ISO yyyy-mm-dd ──")
df3 = armar('%Y-%m-%d')
s3, info3 = _parsear_fechas(df3['Order_Date'])
print(f"autodeteccion -> {info3['orden']}, ambigua={info3['ambigua']}")
assert s3.isna().sum() == 0
assert not info3['ambigua'], "ISO no debe reportarse como ambigua"

# ── 4. ambiguo de verdad: todos los dias <= 12 ──────────────────────
print("\n── ambiguo (solo dias 1-12) ──")
amb = pd.Series(['01/02/2023', '03/04/2023', '05/06/2023', '07/08/2023'])
s4, info4 = _parsear_fechas(amb)
print(f"autodeteccion -> {info4['orden']}, ambigua={info4['ambigua']}")
assert info4['ambigua'], "debio marcarse ambigua"

# ── 5. override manual ──────────────────────────────────────────────
print("\n── override manual ──")
s5, info5 = _parsear_fechas(amb, dayfirst=True)
print(f"forzado dia-primero -> {info5['orden']}, forzado={info5['forzado']}")
assert s5.iloc[0] == pd.Timestamp('2023-02-01'), s5.iloc[0]
s6, info6 = _parsear_fechas(amb, dayfirst=False)
assert s6.iloc[0] == pd.Timestamp('2023-01-02'), s6.iloc[0]
print(f"  '01/02/2023' -> dia-primero {s5.iloc[0].date()} | "
      f"mes-primero {s6.iloc[0].date()}")

# ── 6. ya datetime: no tocar ────────────────────────────────────────
s7, info7 = _parsear_fechas(pd.Series(fechas))
assert s7.isna().sum() == 0 and 'ya venía' in info7['orden']
print(f"\ncolumna datetime -> {info7['orden']}")

# ── 7. fechas basura van al reporte auditable ───────────────────────
print("\n── reporte de fechas invalidas ──")
df8 = armar('%d/%m/%Y')
df8.loc[0, 'Order_Date'] = 'sin fecha'
df8.loc[1, 'Order_Date'] = '32/13/2023'
lim, rep = validate_and_clean(df8)
tab = rep['tablas']['fechas_invalidas']
print(f"invalidas={rep['fechas_invalidas']} | orden={rep['fecha_orden']}")
print(tab.to_string(index=False))
assert rep['fechas_invalidas'] == 2
assert 'Order_Date_original' in tab.columns
assert set(tab['Order_Date_original']) == {'sin fecha', '32/13/2023'}
# Regresion: con basura en las primeras filas pandas deja de inferir un
# formato unico y ambas interpretaciones parsean todo. El conteo de exitos
# empataba y elegia mes-primero, invirtiendo los dias <= 12 en silencio.
assert 'día primero' in rep['fecha_orden'], rep['fecha_orden']
assert not rep['fecha_ambigua']
sept = lim[lim['Order_Date'] == '2023-09-05']
assert len(sept) == 2, "05/09/2023 no se leyo como 5 de septiembre"
print(f"orden pese a basura inicial: {rep['fecha_orden']} "
      f"({rep['fecha_deteccion']})")

# ── 8. integracion completa con override ────────────────────────────
lim2, rep2 = validate_and_clean(armar('%d/%m/%Y'), dayfirst=True)
print(f"\nvalidate_and_clean(dayfirst=True) -> {rep2['filas_final']:,} filas, "
      f"forzado={rep2['fecha_orden_forzado']}, "
      f"rango {lim2['Order_Date'].min().date()} a "
      f"{lim2['Order_Date'].max().date()}")
assert rep2['fechas_invalidas'] == 0
assert lim2['Order_Date'].max() == pd.Timestamp('2023-12-31')

print("\nTODO OK")
