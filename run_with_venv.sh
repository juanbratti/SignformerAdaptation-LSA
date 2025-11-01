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

# Función para activar el entorno virtual
activate_venv() {
    print_info "Activando entorno virtual de pyenv..."
    
    # Verificar que pyenv esté disponible
    if ! command -v pyenv &> /dev/null; then
        print_error "pyenv no está disponible. Asegúrate de que esté instalado y en tu PATH."
        exit 1
    fi
    
    # Verificar que estamos en el directorio correcto
    if [ ! -f ".python-version" ]; then
        print_error "Archivo .python-version no encontrado. Asegúrate de estar en el directorio Signformer-ArgSLT-Adaptation"
        exit 1
    fi
    
    # Leer la versión del entorno virtual
    VENV_NAME=$(cat .python-version)
    print_info "Entorno virtual: $VENV_NAME"
    
    # Activar el entorno virtual
    eval "$(pyenv init -)"
    pyenv activate "$VENV_NAME" 2>/dev/null || {
        print_warning "No se pudo activar con 'pyenv activate', intentando método alternativo..."
        # Método alternativo: establecer PYENV_VERSION
        export PYENV_VERSION="$VENV_NAME"
    }
    
    # Verificar que el entorno esté activo
    if [ "$PYENV_VERSION" = "$VENV_NAME" ] || [[ "$VIRTUAL_ENV" == *"$VENV_NAME"* ]]; then
        print_status "Entorno virtual activado: $VENV_NAME"
        print_info "Python: $(which python)"
        print_info "Pip: $(which pip)"
    else
        print_warning "No se pudo verificar la activación del entorno virtual"
        print_info "Continuando de todas formas..."
    fi
}

# Función para mostrar ayuda
show_help() {
    echo "Uso: $0 [COMANDO]"
    echo ""
    echo "Ejemplos:"
    echo "  $0 bash run_complete_integration.sh"
    echo "  $0 python -m main train --config configs/lsa_t_config.yaml"
    echo "  $0 bash test_integration.sh"
    echo ""
    echo "O simplemente:"
    echo "  $0  # Para abrir una shell interactiva con el venv activado"
}

# Verificar argumentos
if [ $# -eq 0 ]; then
    # Sin argumentos, abrir shell interactiva
    activate_venv
    print_info "Abriendo shell interactiva con entorno virtual activado..."
    print_info "Para salir, escribe 'exit'"
    echo ""
    exec bash
elif [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    show_help
    exit 0
else
    # Con argumentos, ejecutar comando
    activate_venv
    print_info "Ejecutando: $*"
    echo ""
    exec "$@"
fi
