#!/bin/bash
# Copia las figuras generadas por los notebooks a docs/assets/figuras/ para que GitHub Pages
# (que solo sirve la carpeta docs/) las publique. Ejecutar desde la raíz del repo después de
# correr los notebooks:  bash docs/copiar_figuras.sh
set -e
cd "$(dirname "$0")/.."
for m in 1:modulo1_demanda 2:modulo2_distraccion 3:modulo3_recomendacion; do
  n=${m%%:*}; dir=${m#*:}
  mkdir -p "docs/assets/figuras/m$n"
  cp "$dir"/figures/*.png "docs/assets/figuras/m$n/" 2>/dev/null || true
  rm -f docs/assets/figuras/m$n/*_demo.png
done
echo "Figuras copiadas a docs/assets/figuras/"
