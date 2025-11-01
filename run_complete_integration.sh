#!/bin/bash

set -e

echo "============================================================"
echo "   INTEGRACIÓN COMPLETA LSA-T PARA SIGNFORMER"
echo "============================================================"
echo ""

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${GREEN}[OK]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

# Obtener directorio raíz del proyecto (donde está este script)
SIGNFORMER_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Verificar que estamos en el directorio correcto
if [ ! -f "configs/lsa_t_config.yaml" ]; then
    print_error "Este script debe ejecutarse desde la carpeta Signformer-ArgSLT-Adaptation"
    print_error "Directorio actual: $(pwd)"
    exit 1
fi

echo "PASO 1: Verificando archivos fuente..."
echo "----------------------------------------"

if [ -f "$SIGNFORMER_PROJECT/keypoints_cleaned.h5" ]; then
    print_status "keypoints_cleaned.h5 encontrado"
else
    print_error "keypoints_cleaned.h5 no encontrado en $SIGNFORMER_PROJECT"
    exit 1
fi

if [ -f "$SIGNFORMER_PROJECT/meta.csv" ]; then
    print_status "meta.csv encontrado"
else
    print_error "meta.csv no encontrado en $SIGNFORMER_PROJECT"
    exit 1
fi

if [ -f "$SIGNFORMER_PROJECT/lsa_vocabulary.json" ]; then
    print_status "lsa_vocabulary.json encontrado"
else
    print_error "lsa_vocabulary.json no encontrado en $SIGNFORMER_PROJECT"
    exit 1
fi

echo ""

echo "PASO 2: Convirtiendo datos al formato Signformer..."
echo "-----------------------------------------------------"

# Verificar que existe el script de conversión
if [ ! -f "$SIGNFORMER_PROJECT/convert_to_signformer_format.py" ]; then
    print_error "Script de conversión no encontrado en $SIGNFORMER_PROJECT"
    exit 1
fi

print_status "Iniciando conversión de datos..."

# Ejecutar conversión
cd "$SIGNFORMER_PROJECT"
python3 convert_to_signformer_format.py \
    --hdf5-path "keypoints_cleaned.h5" \
    --csv-path "meta.csv" \
    --output-dir "$SIGNFORMER_PROJECT/data/LSA-T" \
    --normalize \
    --split-ratios 0.8 0.1 0.1

if [ $? -eq 0 ]; then
    print_status "Conversión completada exitosamente"
else
    print_error "Error durante la conversión"
    exit 1
fi

# Volver al directorio de Signformer
cd "$SIGNFORMER_PROJECT"

echo ""

echo "PASO 3: Verificando archivos convertidos..."
echo "--------------------------------------------"

cd data/LSA-T

for split in train dev test; do
    if [ -f "lsa_t.$split" ]; then
        SIZE=$(du -h "lsa_t.$split" | cut -f1)
        print_status "lsa_t.$split ($SIZE)"
    else
        print_error "lsa_t.$split no encontrado"
        exit 1
    fi
done

# Ejecutar script de verificación si existe
if [ -f "verify_converted_files.py" ]; then
    print_status "Ejecutando verificación de integridad..."
    python3 verify_converted_files.py
    if [ $? -eq 0 ]; then
        print_status "Verificación completada"
    else
        print_warning "Verificación completada con advertencias"
    fi
fi

echo ""

echo "PASO 4: Adaptando vocabulario para Signformer..."
echo "-------------------------------------------------"

if [ -f "vocabulary_adapter.py" ]; then
    print_status "Ejecutando adaptador de vocabulario..."
    python3 vocabulary_adapter.py
    
    if [ $? -eq 0 ]; then
        print_status "Vocabulario adaptado exitosamente"
    else
        print_error "Error adaptando vocabulario"
        exit 1
    fi
else
    print_warning "Adaptador de vocabulario no encontrado, saltando..."
fi

# Volver al directorio raíz de Signformer
cd "$SIGNFORMER_PROJECT"

echo ""

echo "PASO 5: Verificando configuracion de Signformer..."
echo "-----------------------------------------------------"

if [ -f "configs/lsa_t_config.yaml" ]; then
    print_status "Configuración lsa_t_config.yaml encontrada"
else
    print_error "Configuración lsa_t_config.yaml no encontrada"
    exit 1
fi

echo ""

# Resumen final
echo "============================================================"
echo "   RESUMEN DE LA INTEGRACIÓN"
echo "============================================================"
echo ""

print_status "Datos convertidos exitosamente"
print_status "Archivos generados en: $SIGNFORMER_PROJECT/data/LSA-T/"
echo ""

echo "Archivos generados:"
echo "   - lsa_t.train"
echo "   - lsa_t.dev"
echo "   - lsa_t.test"
echo "   - lsa_t.txt.vocab (si se ejecuto el adaptador)"
echo "   - lsa_t.gls.vocab (si se ejecuto el adaptador)"
echo ""

echo "Proximos pasos:"
echo "   1. Revisar la configuracion en configs/lsa_t_config.yaml"
echo "   2. Ajustar hiperparametros segun necesidad"
echo "   3. Entrenar el modelo con:"
echo "      bash run_lsa_t_training.sh"
echo ""

echo "Para mas informacion, consultar el README.md del proyecto"
echo ""

print_status "Integracion completada exitosamente"
echo "============================================================"
