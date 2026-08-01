"""Corre las cuatro suites y resume el resultado.

    venv/bin/python tests/run_all.py

No hay pytest en requirements.txt: cada suite es un script con asserts que
falla ruidosamente. Se corren en subprocesos para que una caída no arrastre
a las demás.
"""
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

SUITES = [
    ('test_limpieza',   'esquema, duplicados, outliers, devoluciones'),
    ('test_fechas',     'orden día/mes, ambigüedad, override'),
    ('test_duplicados', 'folio vacío, de relleno, parcial y real'),
    ('test_app',        'render de la UI y plantilla de ventas'),
]

fallidas = []
for nombre, desc in SUITES:
    print(f"\n{'=' * 62}\n{nombre} — {desc}\n{'=' * 62}")
    r = subprocess.run(
        [sys.executable, '-W', 'error::FutureWarning',
         str(Path(__file__).parent / f'{nombre}.py')],
        cwd=RAIZ, capture_output=True, text=True)
    salida = (r.stdout + r.stderr).splitlines()
    # Prophet y Streamlit son ruidosos; solo estorban al leer el resultado.
    ruido = ('cmdstanpy', 'ScriptRunContext', 'MemoryCacheStorageManager',
             'Session state does not function')
    for linea in salida:
        if not any(x in linea for x in ruido):
            print(linea)
    if r.returncode != 0:
        fallidas.append(nombre)

print(f"\n{'=' * 62}")
if fallidas:
    print(f"FALLARON: {', '.join(fallidas)}")
    sys.exit(1)
print(f"Las {len(SUITES)} suites pasaron.")
