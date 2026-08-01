"""Valida que solo se deduplique con folio de transaccion real."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from core import validate_and_clean

base = dict(Order_Date='15/03/2023', Producto='Coca', Department='Beb',
            Store='T1', Region='Centro', Quantity=3, Total_Price=54.0)
# 5 ventas legitimas identicas + 1 distinta
DF = pd.DataFrame([base] * 5 + [dict(base, Quantity=7, Total_Price=126.0)])

print("── columna de folio inutilizable: NO debe deduplicar ──")
casos = {
    'sin columna':            None,
    'vacia (NaN)':            np.nan,
    'vacia (cadena vacia)':   '',
    'solo espacios':          '   ',
    'constante ("N/A")':      'N/A',
}
for etiqueta, val in casos.items():
    d = DF.copy()
    if val is not None:
        d['Transaction_ID'] = val
    lim, rep = validate_and_clean(d)
    print(f"  {etiqueta:24s} filas {len(lim)}/6  "
          f"eliminados={rep['duplicados_exactos']}")
    assert len(lim) == 6, f"{etiqueta}: borro ventas legitimas"
    assert rep['duplicados_exactos'] == 0
    assert rep['dedup_aplicado'].startswith('no —'), rep['dedup_aplicado']

print("\n── folio real: SI debe deduplicar la captura doble ──")
d = DF.copy()
d['Transaction_ID'] = ['TRX1', 'TRX1', 'TRX2', 'TRX3', 'TRX4', 'TRX5']
lim, rep = validate_and_clean(d)
print(f"  filas {len(lim)}/6  eliminados={rep['duplicados_exactos']}")
print(f"  {rep['dedup_aplicado']}")
assert len(lim) == 5, "no colapso la linea capturada dos veces"
assert rep['duplicados_exactos'] == 1

print("\n── folios distintos en filas identicas: son tickets distintos ──")
d = DF.copy()
d['Transaction_ID'] = [f'TRX{i}' for i in range(6)]
lim, rep = validate_and_clean(d)
print(f"  filas {len(lim)}/6  eliminados={rep['duplicados_exactos']}")
assert len(lim) == 6
assert rep['duplicados_exactos'] == 0

print("\n── folio PARCIAL (opcion a): solo se depura la parte con folio ──")
d = pd.DataFrame([base] * 4 + [dict(base, Quantity=7, Total_Price=126.0)] * 3)
#  filas 0-3 identicas: 2 con el mismo folio, 2 sin folio
#  filas 4-6 identicas: las 3 sin folio
d['Transaction_ID'] = ['TRX9', 'TRX9', None, None, None, None, None]
lim, rep = validate_and_clean(d)
print(f"  filas {len(lim)}/7  eliminados={rep['duplicados_exactos']} "
      f"| con folio={rep['filas_con_folio']}")
print(f"  {rep['dedup_aplicado']}")
# solo se colapsa la segunda fila con folio TRX9; las 5 sin folio quedan
assert rep['duplicados_exactos'] == 1, rep['duplicados_exactos']
assert len(lim) == 6, len(lim)
assert (lim['Transaction_ID'] == 'TRX9').sum() == 1
assert lim['Transaction_ID'].isna().sum() == 5, "toco filas sin folio"

print("\n── folio numerico ──")
d = DF.copy()
d['Transaction_ID'] = [101, 101, 102, 103, 104, 105]
lim, rep = validate_and_clean(d)
print(f"  filas {len(lim)}/6  eliminados={rep['duplicados_exactos']}")
assert rep['duplicados_exactos'] == 1

print("\nTODO OK")
