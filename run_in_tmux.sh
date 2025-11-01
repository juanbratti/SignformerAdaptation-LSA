#!/bin/bash

set -e

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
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

print_info() {
    echo -e "${BLUE}[i]${NC} $1"
}

# Función para mostrar ayuda
show_help() {
    echo "Uso: $0 [OPCIÓN]"
    echo ""
    echo "Opciones:"
    echo "  --test          Solo verificar que todo esté listo"
    echo "  --train         Entrenar directamente (sin verificaciones previas)"
    echo "  --full          Verificar configuración y entrenar"
    echo "  --shell         Abrir shell interactiva con venv activado"
    echo "  --help, -h      Mostrar esta ayuda"
    echo ""
    echo "Ejemplos:"
    echo "  $0 --test       # Verificar configuración"
    echo "  $0 --full       # Verificar y entrenar en tmux"
    echo "  $0 --train      # Solo entrenar (más rápido)"
    echo "  $0 --shell      # Shell interactiva para comandos manuales"
}

# Función para activar entorno virtual
activate_venv() {
    print_info "Activando entorno virtual de pyenv..."
    
    # Verificar que pyenv esté disponible
    if ! command -v pyenv &> /dev/null; then
        print_error "pyenv no está disponible. Asegúrate de que esté instalado y en tu PATH."
        print_info "Puedes agregarlo con: export PATH=\"\$HOME/.pyenv/bin:\$PATH\""
        exit 1
    fi
    
    # Verificar que estamos en el directorio correcto
    if [ ! -f ".python-version" ]; then
        print_error "Archivo .python-version no encontrado."
        print_error "Asegúrate de estar en el directorio Signformer-ArgSLT-Adaptation"
        exit 1
    fi
    
    # Leer la versión del entorno virtual
    VENV_NAME=$(cat .python-version)
    print_info "Entorno virtual: $VENV_NAME"
    
    # Inicializar pyenv
    eval "$(pyenv init -)"
    
    # Activar el entorno virtual
    export PYENV_VERSION="$VENV_NAME"
    
    # Verificar que el entorno esté activo
    if [ "$PYENV_VERSION" = "$VENV_NAME" ]; then
        print_status "Entorno virtual activado: $VENV_NAME"
        print_info "Python: $(which python)"
        print_info "Pip: $(which pip)"
    else
        print_error "No se pudo activar el entorno virtual"
        exit 1
    fi
}

# Función para verificar configuración
test_setup() {
    print_info "Verificando configuración..."
    
    # Obtener directorio raíz del proyecto (donde está este script)
    SIGNFORMER_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    
    if [ -f "$SIGNFORMER_PROJECT/keypoints_cleaned.h5" ]; then
        SIZE=$(du -h "$SIGNFORMER_PROJECT/keypoints_cleaned.h5" | cut -f1)
        print_status "keypoints_cleaned.h5 ($SIZE)"
    else
        print_error "keypoints_cleaned.h5 no encontrado"
        return 1
    fi
    
    if [ -f "$SIGNFORMER_PROJECT/meta.csv" ]; then
        SIZE=$(du -h "$SIGNFORMER_PROJECT/meta.csv" | cut -f1)
        print_status "meta.csv ($SIZE)"
    else
        print_error "meta.csv no encontrado"
        return 1
    fi
    
    if [ -f "$SIGNFORMER_PROJECT/lsa_vocabulary.json" ]; then
        SIZE=$(du -h "$SIGNFORMER_PROJECT/lsa_vocabulary.json" | cut -f1)
        print_status "lsa_vocabulary.json ($SIZE)"
    else
        print_error "lsa_vocabulary.json no encontrado"
        return 1
    fi
    
    # Verificar archivos de datos
    for split in train dev test; do
        if [ -f "data/LSA-T/lsa_t.$split" ]; then
            SIZE=$(du -h "data/LSA-T/lsa_t.$split" | cut -f1)
            print_status "lsa_t.$split ($SIZE)"
        else
            print_error "lsa_t.$split no encontrado en data/LSA-T/"
            return 1
        fi
    done
    
    # Verificar configuración
    if [ -f "configs/lsa_t_config.yaml" ]; then
        print_status "Configuración configs/lsa_t_config.yaml encontrada"
    else
        print_error "Configuración configs/lsa_t_config.yaml no encontrada"
        return 1
    fi
    
    print_status "Configuración verificada correctamente"
    return 0
}

# Función para entrenar directamente
train_model() {
    print_info "Iniciando entrenamiento..."
    
    # Activar entorno virtual
    activate_venv
    
    # Ejecutar entrenamiento
    bash run_lsa_t_training.sh
    
    print_status "Entrenamiento completado"
}

# Función para proceso completo (verificar + entrenar)
full_process() {
    print_info "Iniciando proceso completo..."
    
    # Activar entorno virtual
    activate_venv
    
    # Verificar configuración
    if ! test_setup; then
        print_error "Configuración no válida. Abortando."
        exit 1
    fi
    
    # Verificar que los datos existan
    if [ ! -f "data/LSA-T/lsa_t.train" ]; then
        print_error "Datos de entrenamiento no encontrados en data/LSA-T/"
        print_error "Descarga los archivos lsa_t.train, lsa_t.dev, lsa_t.test del Google Drive"
        exit 1
    fi
    
    # Ejecutar entrenamiento
    bash run_lsa_t_training.sh
    
    print_status "Proceso completo finalizado"
}

# Función para shell interactiva
interactive_shell() {
    print_info "Abriendo shell interactiva con entorno virtual activado..."
    
    # Activar entorno virtual
    activate_venv
    
    print_info "Shell interactiva lista. Comandos útiles:"
    echo "  - bash run_lsa_t_training.sh  # Entrenamiento"
    echo "  - exit                        # Salir"
    echo ""
    
    exec bash
}

# Procesar argumentos
case "${1:-}" in
    --test|-t)
        test_setup
        ;;
    --train|-tr)
        train_model
        ;;
    --full|-f)
        full_process
        ;;
    --shell|-s)
        interactive_shell
        ;;
    --help|-h)
        show_help
        ;;
    "")
        # Sin argumentos, mostrar ayuda
        show_help
        ;;
    *)
        print_error "Opción desconocida: $1"
        show_help
        exit 1
        ;;
esac
