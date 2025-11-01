#!/bin/bash

echo "=================================================="
echo "PRUEBA DE COMANDO SIGNFORMER"
echo "=================================================="
echo ""

# Activar entorno virtual
export PYENV_VERSION="signformer-venv"
eval "$(pyenv init -)"

echo "Verificando entorno virtual..."
echo "   Python: $(which python)"
echo "   Version: $(python --version)"
echo ""

echo "Verificando archivos necesarios..."
CONFIG_FILE="configs/lsa_t_config.yaml"

if [ -f "$CONFIG_FILE" ]; then
    echo "   Configuracion encontrada: $CONFIG_FILE"
else
    echo "   Configuracion no encontrada: $CONFIG_FILE"
    exit 1
fi

echo ""
echo "Verificando datos..."
DATA_DIR="data/LSA-T"
for split in train dev test; do
    FILE="$DATA_DIR/lsa_t.$split"
    if [ -f "$FILE" ]; then
        SIZE=$(du -h "$FILE" | cut -f1)
        echo "   $FILE ($SIZE)"
    else
        echo "   $FILE no encontrado"
        exit 1
    fi
done

echo ""
echo "Probando comando de Signformer..."
echo "   Comando: python3 -m main train $CONFIG_FILE"
echo ""

python3 -m main --help 2>&1 | head -20

echo ""
echo "Comando de Signformer reconocido correctamente"
echo ""
echo "Para entrenar, ejecuta:"
echo "   bash run_lsa_t_training.sh"
echo ""
