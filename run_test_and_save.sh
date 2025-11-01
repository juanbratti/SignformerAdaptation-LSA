#!/bin/bash

# Script para ejecutar test y guardar predicciones
# Uso: ./run_test_and_save.sh

set -e

MODEL_DIR="lsa_t_model_sin_cope"
CHECKPOINT="$MODEL_DIR/best.ckpt"
CONFIG="$MODEL_DIR/config.yaml"
OUTPUT_PATH="$MODEL_DIR/test_predictions"

echo "=================================================="
echo "EJECUTANDO TEST Y GUARDANDO PREDICCIONES"
echo "=================================================="
echo ""
echo "Modelo: $MODEL_DIR"
echo "Checkpoint: $CHECKPOINT"
echo "Config: $CONFIG"
echo "Output: $OUTPUT_PATH.*"
echo ""

# Verificar que existen los archivos
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint no encontrado: $CHECKPOINT"
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "Error: Config no encontrado: $CONFIG"
    exit 1
fi

echo "Ejecutando test..."
echo ""

# Ejecutar test con output_path para guardar predicciones
python3 -m main test "$CONFIG" \
    --ckpt "$CHECKPOINT" \
    --output_path "$OUTPUT_PATH" \
    --gpu_id 0

EXIT_CODE=$?

echo ""
echo "=================================================="

if [ $EXIT_CODE -eq 0 ]; then
    echo "Test completado exitosamente"
    echo ""
    echo "Archivos generados:"
    ls -lh "$OUTPUT_PATH"* 2>/dev/null | awk '{print "   " $9 " (" $5 ")"}'
    echo ""
    echo "Para ver las predicciones:"
    echo "   head -20 $OUTPUT_PATH.test.hyp"
    echo ""
    echo "Para ver metricas y ejemplos:"
    echo "   less $OUTPUT_PATH.test.txt"
else
    echo "Error durante el test (exit code: $EXIT_CODE)"
    exit $EXIT_CODE
fi

echo "=================================================="

