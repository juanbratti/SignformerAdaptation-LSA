#!/bin/bash

echo "============================================================"
echo "   PRUEBA RÁPIDA DE INTEGRACIÓN LSA-T"
echo "============================================================"
echo ""

# Colores
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

print_status() {
    echo -e "${GREEN}[OK]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

# Verificar que estamos en el directorio correcto
if [ ! -f "configs/lsa_t_config.yaml" ]; then
    print_error "Este script debe ejecutarse desde la carpeta Signformer-ArgSLT-Adaptation"
    exit 1
fi

print_status "Directorio correcto: $(pwd)"

echo ""
echo "Verificando archivos fuente..."
# Obtener directorio raíz del proyecto (donde está este script)
SIGNFORMER_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$SIGNFORMER_PROJECT/keypoints_cleaned.h5" ]; then
    SIZE=$(du -h "$SIGNFORMER_PROJECT/keypoints_cleaned.h5" | cut -f1)
    print_status "keypoints_cleaned.h5 ($SIZE)"
else
    print_error "keypoints_cleaned.h5 no encontrado"
    exit 1
fi

if [ -f "$SIGNFORMER_PROJECT/meta.csv" ]; then
    SIZE=$(du -h "$SIGNFORMER_PROJECT/meta.csv" | cut -f1)
    print_status "meta.csv ($SIZE)"
else
    print_error "meta.csv no encontrado"
    exit 1
fi

if [ -f "$SIGNFORMER_PROJECT/lsa_vocabulary.json" ]; then
    SIZE=$(du -h "$SIGNFORMER_PROJECT/lsa_vocabulary.json" | cut -f1)
    print_status "lsa_vocabulary.json ($SIZE)"
else
    print_error "lsa_vocabulary.json no encontrado"
    exit 1
fi

# Verificar archivos de datos
if [ -d "data/LSA-T" ]; then
    print_status "Directorio data/LSA-T existe"
    
    # Verificar archivos de datos
    for split in train dev test; do
        if [ -f "data/LSA-T/lsa_t.$split" ]; then
            SIZE=$(du -h "data/LSA-T/lsa_t.$split" | cut -f1)
            print_status "lsa_t.$split ($SIZE)"
        else
            print_warning "lsa_t.$split no encontrado - debe descargarse del Google Drive"
        fi
    done
else
    print_warning "Directorio data/LSA-T no existe - crear y colocar archivos del Google Drive"
fi

# Verificar configuración
if [ -f "configs/lsa_t_config.yaml" ]; then
    print_status "Configuración configs/lsa_t_config.yaml encontrada"
else
    print_error "Configuración configs/lsa_t_config.yaml no encontrada"
    exit 1
fi

echo ""
echo "============================================================"
print_status "VERIFICACIONES COMPLETADAS"
echo "============================================================"
echo ""
echo "Para iniciar el entrenamiento:"
echo "   bash run_lsa_t_training.sh"
echo ""
echo "O usar el script tmux:"
echo "   ./run_in_tmux.sh --full"
echo ""
