#!/usr/bin/env python3
"""
Script para visualizar ejemplos cualitativos de forma amigable
Uso: python3 view_examples.py <output_file> [--num_examples NUM]
"""

import argparse
import re
from pathlib import Path


def parse_test_output(filepath, num_examples=None):
    """Parse el archivo de output del testing"""
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extraer métricas generales
    metrics = {}
    for line in content.split('\n'):
        if 'BLEU-4' in line:
            match = re.search(r'BLEU-4\s+([\d.]+)', line)
            if match:
                metrics['BLEU-4'] = float(match.group(1))
        if 'ROUGE' in line and 'BLEU' not in line:
            match = re.search(r'ROUGE\s+([\d.]+)', line)
            if match:
                metrics['ROUGE'] = float(match.group(1))
        if 'CHRF' in line:
            match = re.search(r'CHRF\s+([\d.]+)', line)
            if match:
                metrics['CHRF'] = float(match.group(1))
    
    # Extraer ejemplos (secuencia, referencia, hipótesis)
    examples = []
    
    # Buscar bloques de ejemplos
    pattern = r'Logging Sequence: (.+?)\n.*?Text Reference\s+:\s+(.+?)\n.*?Text Hypothesis\s+:\s+(.+?)\n'
    matches = re.findall(pattern, content, re.DOTALL)
    
    for seq_id, reference, hypothesis in matches:
        examples.append({
            'sequence_id': seq_id.strip(),
            'reference': reference.strip(),
            'hypothesis': hypothesis.strip()
        })
    
    if num_examples:
        examples = examples[:num_examples]
    
    return metrics, examples


def print_examples(metrics, examples):
    """Imprime los ejemplos de forma bonita"""
    
    print("=" * 80)
    print("METRICAS GENERALES")
    print("=" * 80)
    for metric, value in metrics.items():
        print(f"  {metric:10s}: {value:.2f}")
    print()
    
    print("=" * 80)
    print(f"EJEMPLOS CUALITATIVOS ({len(examples)} ejemplos)")
    print("=" * 80)
    print()
    
    for i, example in enumerate(examples, 1):
        print(f"{'─' * 80}")
        print(f"Ejemplo {i}: {example['sequence_id']}")
        print(f"{'─' * 80}")
        print(f"Referencia:  {example['reference']}")
        print(f"Prediccion:  {example['hypothesis']}")
        print()


def compare_examples(ref, hyp):
    """Compara dos textos palabra por palabra"""
    ref_words = ref.split()
    hyp_words = hyp.split()
    
    print("Comparación palabra por palabra:")
    max_len = max(len(ref_words), len(hyp_words))
    
    for i in range(max_len):
        ref_word = ref_words[i] if i < len(ref_words) else "---"
        hyp_word = hyp_words[i] if i < len(hyp_words) else "---"
        
        if ref_word == hyp_word:
            status = "OK"
        else:
            status = "X"
        
        print(f"  {status} Ref: {ref_word:20s} | Hyp: {hyp_word:20s}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualiza ejemplos cualitativos de traducción de señas"
    )
    parser.add_argument(
        "output_file",
        type=str,
        help="Archivo de output del testing (.test.txt o .dev.txt)"
    )
    parser.add_argument(
        "--num_examples",
        "-n",
        type=int,
        default=10,
        help="Número de ejemplos a mostrar (default: 10)"
    )
    parser.add_argument(
        "--compare",
        "-c",
        type=int,
        help="Mostrar comparación detallada del ejemplo N"
    )
    
    args = parser.parse_args()
    
    # Verificar que el archivo existe
    if not Path(args.output_file).exists():
        print(f"Error: Archivo no encontrado: {args.output_file}")
        return 1
    
    print(f"\nLeyendo: {args.output_file}\n")
    
    # Parse el archivo
    metrics, examples = parse_test_output(args.output_file, args.num_examples)
    
    # Mostrar ejemplos
    print_examples(metrics, examples)
    
    # Si se pidió comparación detallada
    if args.compare and 1 <= args.compare <= len(examples):
        example = examples[args.compare - 1]
        print(f"\n{'=' * 80}")
        print(f"COMPARACION DETALLADA - Ejemplo {args.compare}")
        print(f"{'=' * 80}\n")
        compare_examples(example['reference'], example['hypothesis'])
    
    print(f"\n{'=' * 80}")
    print(f"Total de ejemplos en el archivo: {len(examples)}")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()

