#!/bin/bash

set -o pipefail

echo "=================================================="
echo "ENTRENAMIENTO DE SIGNFORMER CON DATOS LSA-T"
echo "=================================================="
echo ""

# Configurar variables
CONFIG_FILE="configs/lsa_t_config.yaml"
DATA_DIR="data/LSA-T"
MODEL_DIR="lsa_t_model"

# Verificar que existan los archivos de datos
echo "Verificando archivos de datos..."
for split in train dev test; do
    FILE="$DATA_DIR/lsa_t.$split"
    if [ -f "$FILE" ]; then
        SIZE=$(du -h "$FILE" | cut -f1)
        echo "   $FILE ($SIZE)"
    else
        echo "   Error: $FILE no encontrado"
        echo "      Ejecute primero la conversion de datos"
        exit 1
    fi
done

echo ""
echo "Configuracion:"
echo "   - Config: $CONFIG_FILE"
echo "   - Modelo: $MODEL_DIR"
echo ""

# Crear directorio del modelo si no existe
mkdir -p "$MODEL_DIR"

# Crear archivo de log con timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/training_lsa_t_$TIMESTAMP.log"
ERROR_LOG="$LOG_DIR/training_error_$TIMESTAMP.log"
MONITOR_LOG="$LOG_DIR/monitor_$TIMESTAMP.log"

echo "Logs:"
echo "   - Output: $LOG_FILE"
echo "   - Errors: $ERROR_LOG"
echo "   - Monitor: $MONITOR_LOG"
echo ""

# Guardar información del sistema al inicio
{
    echo "================================================================================"
    echo "INFORMACIÓN DEL SISTEMA - $(date)"
    echo "================================================================================"
    echo "Hostname: $(hostname)"
    echo "Usuario: $USER"
    echo "Directorio: $(pwd)"
    echo "Comando: $0"
    echo ""
    echo "Uptime:"
    uptime
    echo ""
    echo "Memoria:"
    free -h
    echo ""
    echo "Swap:"
    swapon --show 2>/dev/null || echo "No swap info available"
    echo ""
    if command -v nvidia-smi &> /dev/null; then
        echo "GPU:"
        nvidia-smi
    else
        echo "GPU: nvidia-smi not available"
    fi
    echo "================================================================================"
    echo ""
} >> "$LOG_FILE"

# Iniciar monitoreo en background
monitor_system() {
    while true; do
        {
            echo "=== $(date '+%Y-%m-%d %H:%M:%S') ==="
            
            # Memoria
            echo "Memory:"
            free -h | grep -E "Mem:|Swap:"
            
            # GPU si está disponible
            if command -v nvidia-smi &> /dev/null; then
                echo ""
                echo "GPU:"
                nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null || echo "Error querying GPU"
            fi
            
            # Procesos Python
            echo ""
            echo "Python processes:"
            ps aux | grep -E "python.*main.*train" | grep -v grep || echo "No training process found"
            
            echo ""
        } >> "$MONITOR_LOG" 2>&1
        
        sleep 30
    done
}

# Iniciar monitor en background
monitor_system &
MONITOR_PID=$!

echo "Monitor del sistema iniciado (PID: $MONITOR_PID)"
echo ""

# Función para cleanup
cleanup() {
    local exit_code=$?
    
    echo ""
    echo "Deteniendo monitor..."
    
    # Matar proceso de monitoreo
    if [ ! -z "$MONITOR_PID" ]; then
        kill $MONITOR_PID 2>/dev/null || true
        wait $MONITOR_PID 2>/dev/null || true
    fi
    
    # Guardar información final
    {
        echo ""
        echo "================================================================================"
        echo "INFORMACIÓN FINAL DEL SISTEMA - $(date)"
        echo "================================================================================"
        echo "Exit code: $exit_code"
        echo ""
        echo "Memoria final:"
        free -h
        echo ""
        if command -v nvidia-smi &> /dev/null; then
            echo "GPU final:"
            nvidia-smi
        fi
        echo "================================================================================"
    } >> "$LOG_FILE"
    
    return $exit_code
}

# Registrar cleanup para señales
trap cleanup EXIT INT TERM

echo "Iniciando entrenamiento..."
echo "================================"
echo ""

# Timestamp de inicio
START_TIME=$(date +%s)

# Ejecutar entrenamiento capturando stdout y stderr por separado
# pero mostrando ambos en terminal
set +e  # Desactivar temporalmente exit on error para capturar el código
python3 -u -m main train "$CONFIG_FILE" 2> >(tee -a "$ERROR_LOG" >&2) | tee -a "$LOG_FILE"

# Capturar código de salida
EXIT_CODE=${PIPESTATUS[0]}
set -e

# Timestamp de fin
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

# Verificar resultado
echo ""
echo "================================"
echo "Duracion: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""

if [ $EXIT_CODE -eq 0 ]; then
    echo "Entrenamiento completado exitosamente"
    echo ""
    echo "Modelo guardado en: $MODEL_DIR"
    echo "Logs guardados en:"
    echo "   - Output: $LOG_FILE"
    echo "   - Monitor: $MONITOR_LOG"
    
    if ls "$MODEL_DIR"/*.ckpt 1> /dev/null 2>&1; then
        echo ""
        echo "Checkpoints disponibles:"
        ls -lh "$MODEL_DIR"/*.ckpt | tail -5
    fi
    
elif [ $EXIT_CODE -eq 130 ]; then
    echo "Entrenamiento interrumpido por usuario (Ctrl+C)"
    echo ""
    echo "Logs guardados en:"
    echo "   - Output: $LOG_FILE"
    echo "   - Monitor: $MONITOR_LOG"
    
else
    echo "Error durante el entrenamiento (exit code: $EXIT_CODE)"
    echo ""
    echo "Logs para revisar:"
    echo "   - Output: $LOG_FILE"
    echo "   - Errors: $ERROR_LOG"
    echo "   - Monitor: $MONITOR_LOG"
    echo ""
    
    if [ -f "$ERROR_LOG" ] && [ -s "$ERROR_LOG" ]; then
        echo "Ultimas lineas del error log:"
        echo "---"
        tail -20 "$ERROR_LOG"
        echo "---"
    else
        echo "No hay errores explicitos en stderr."
        echo "El proceso puede haber terminado silenciosamente."
        echo ""
        echo "Revisa:"
        echo "   - Ultimas lineas del log: tail -50 $LOG_FILE"
        echo "   - Log del modelo: tail -50 $MODEL_DIR/train.log"
        echo "   - Monitor del sistema: tail -50 $MONITOR_LOG"
        echo "   - Memoria/GPU durante ejecucion: less $MONITOR_LOG"
    fi
    
    echo ""
    exit $EXIT_CODE
fi

echo ""
echo "=================================================="
echo "PROCESO COMPLETADO"
echo "=================================================="

exit 0
