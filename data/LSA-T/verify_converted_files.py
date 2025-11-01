#!/usr/bin/env python3
"""
Script de verificación para archivos convertidos a formato Signformer
"""

import gzip
import pickle
import sys
from pathlib import Path

def verify_file(filepath):
    """Verificar un archivo de datos Signformer"""
    print(f"\nVerificando: {filepath}")
    
    try:
        with gzip.open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        print(f"  Archivo cargado correctamente")
        print(f"  Numero de muestras: {len(data)}")
        
        if data:
            sample = data[0]
            print(f"  Claves encontradas: {list(sample.keys())}")
            print(f"  Ejemplo de datos:")
            print(f"     - name: {sample['name']}")
            print(f"     - signer: {sample['signer']}")
            print(f"     - text: {sample['text'][:50]}..." if len(sample['text']) > 50 else f"     - text: {sample['text']}")
            print(f"     - sign shape: {sample['sign'].shape}")
            
            seq_lengths = [s['sign'].shape[0] for s in data]
            print(f"  Longitudes de secuencia:")
            print(f"     - Minimo: {min(seq_lengths)} frames")
            print(f"     - Maximo: {max(seq_lengths)} frames")
            print(f"     - Promedio: {sum(seq_lengths)/len(seq_lengths):.2f} frames")
        
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        return False

if __name__ == "__main__":
    # Directorio con archivos convertidos
    data_dir = Path("./")
    
    # Archivos a verificar
    files_to_check = ["lsa_t.train", "lsa_t.dev", "lsa_t.test"]
    
    print("=" * 60)
    print("VERIFICACIÓN DE ARCHIVOS CONVERTIDOS A FORMATO SIGNFORMER")
    print("=" * 60)
    
    all_valid = True
    for filename in files_to_check:
        filepath = data_dir / filename
        if filepath.exists():
            valid = verify_file(filepath)
            all_valid = all_valid and valid
        else:
            print(f"\nArchivo no encontrado: {filepath}")
            all_valid = False
    
    print("\n" + "=" * 60)
    if all_valid:
        print("TODOS LOS ARCHIVOS SON VALIDOS")
    else:
        print("ALGUNOS ARCHIVOS TIENEN PROBLEMAS")
    print("=" * 60)
