"""Rutas y configuración compartidas por las pestañas de la aplicación."""
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
for p in (RAIZ, RAIZ / "modulo1_demanda", RAIZ / "modulo2_distraccion", RAIZ / "modulo3_recomendacion"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common.config import cargar_config  # noqa: E402

# APP_M1_DIR permite apuntar la pestaña de demanda a otra carpeta con la misma estructura (pruebas).
M1_DIR = Path(os.environ.get("APP_M1_DIR", RAIZ / "modulo1_demanda"))
CFG_APP = cargar_config("app")


def faltantes(rutas) -> list[str]:
    """Rutas (relativas a la raíz si se puede) de los archivos que no existen."""
    out = []
    for r in rutas:
        if not Path(r).exists():
            try:
                out.append(str(Path(r).relative_to(RAIZ)))
            except ValueError:
                out.append(str(r))
    return out
