"""Renderiza app.py con el runner de pruebas de Streamlit."""
import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(RAIZ / 'app.py'),
                       default_timeout=120)
at.run()

if at.exception:
    for e in at.exception:
        print("EXCEPCION:", e.value)
    raise SystemExit(1)

print("app renderizada sin excepciones")
print("titulo:", at.title[0].value)
print("uploaders:", len(at.sidebar.get('file_uploader')))
print("botones de descarga:",
      [b.label for b in at.sidebar.get('download_button')])
print("slider capeo:", [(s.label, s.value) for s in at.sidebar.slider])
print("selectbox capeo:", [(s.label, s.value) for s in at.sidebar.selectbox])
print("info (sin CSV):", [i.value for i in at.info])

# la plantilla de ventas debe traer requeridas + opcionales.
# Se extrae con ast: importar app.py fuera de Streamlit lo re-ejecuta.
import ast, io, pandas as pd
from core import REQUIRED_COLS, OPTIONAL_COLS, validate_and_clean

arbol = ast.parse(
    open(str(RAIZ / 'app.py'),
         encoding='utf-8').read())
PLANTILLA_VENTAS = next(
    n.value.value for n in arbol.body
    if isinstance(n, ast.Assign)
    and getattr(n.targets[0], 'id', None) == 'PLANTILLA_VENTAS')

plant = pd.read_csv(io.StringIO(PLANTILLA_VENTAS))
faltan_req = [c for c in REQUIRED_COLS.values() if c not in plant.columns]
faltan_opt = [c for c in OPTIONAL_COLS.values() if c not in plant.columns]
print("\nplantilla ventas ->", list(plant.columns))
assert not faltan_req, f"plantilla sin requeridas: {faltan_req}"
assert not faltan_opt, f"plantilla sin opcionales: {faltan_opt}"

# y debe pasar la propia validacion de la app
lim, rep = validate_and_clean(plant)
print(f"plantilla valida -> {rep['filas_final']} filas limpias")

print("\nTODO OK")
