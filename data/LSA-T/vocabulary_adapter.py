"""
Adaptador de vocabulario para integrar el vocabulario LSA-T con Signformer
"""

import json
import pickle
import gzip
from pathlib import Path
from typing import List, Dict, Optional
import sys
import os


class LSAVocabularyAdapter:
    """
    Adaptador para convertir el vocabulario LSA-T al formato esperado por Signformer
    """
    
    def __init__(self, lsa_vocab_path: str = None):
        """
        Inicializar adaptador con vocabulario LSA-T existente
        
        Args:
            lsa_vocab_path: Ruta al archivo de vocabulario LSA-T (JSON)
        """
        # Si no se especifica ruta, buscar lsa_vocabulary.json en la raíz del proyecto
        if lsa_vocab_path is None:
            # Asumir que este script está en data/LSA-T/, ir dos niveles arriba
            project_root = Path(__file__).parent.parent.parent
            lsa_vocab_path = project_root / "lsa_vocabulary.json"
        
        self.lsa_vocab_path = str(lsa_vocab_path)
        self.vocab_data = None
        self.word_list = []
        self.load_lsa_vocabulary()
    
    def load_lsa_vocabulary(self):
        """Cargar vocabulario LSA-T desde archivo JSON"""
        print(f"Cargando vocabulario LSA-T desde: {self.lsa_vocab_path}")
        
        with open(self.lsa_vocab_path, 'r', encoding='utf-8') as f:
            self.vocab_data = json.load(f)
        
        if 'word2idx' in self.vocab_data:
            word2idx = self.vocab_data['word2idx']
            print(f"Vocabulario cargado: {len(word2idx)} palabras")
            
            idx2word = self.vocab_data.get('idx2word', {})
            
            if idx2word:
                max_idx = max(int(k) for k in idx2word.keys())
                self.word_list = [''] * (max_idx + 1)
                for idx_str, word in idx2word.items():
                    self.word_list[int(idx_str)] = word
            else:
                word_idx_pairs = [(word, idx) for word, idx in word2idx.items()]
                word_idx_pairs.sort(key=lambda x: x[1])
                self.word_list = [word for word, _ in word_idx_pairs]
            
            print(f"Tokens especiales encontrados:")
            special_tokens = ['<PAD>', '<SOS>', '<EOS>', '<UNK>', '<s>', '</s>', '<unk>', '<pad>']
            for token in special_tokens:
                if token in word2idx:
                    print(f"   - {token}: índice {word2idx[token]}")
        else:
            raise ValueError("El archivo de vocabulario no tiene la estructura esperada (falta 'word2idx')")
    
    def create_signformer_vocab_files(self, output_dir: str = None):
        """
        Crear archivos de vocabulario en formato Signformer
        
        Args:
            output_dir: Directorio donde guardar los archivos (por defecto: directorio actual)
        """
        if output_dir is None:
            output_dir = "."
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        txt_vocab_file = output_path / "lsa_t.txt.vocab"
        print(f"\nCreando archivo de vocabulario de texto: {txt_vocab_file}")
        
        with open(txt_vocab_file, 'w', encoding='utf-8') as f:
            for word in self.word_list:
                f.write(f"{word}\n")
        
        print(f"Archivo creado con {len(self.word_list)} palabras")
        
        gls_vocab_file = output_path / "lsa_t.gls.vocab"
        print(f"\nCreando archivo de vocabulario de glosas (mínimo para LSA-T): {gls_vocab_file}")
        
        gloss_tokens = ['<unk>', '<pad>', '<s>', '</s>']
        with open(gls_vocab_file, 'w', encoding='utf-8') as f:
            for token in gloss_tokens:
                f.write(f"{token}\n")
        
        print(f"Archivo de glosas creado (mínimo - LSA-T no usa glosas)")
        
        mapping_file = output_path / "vocab_mapping.json"
        print(f"\nGuardando mapeo de vocabulario: {mapping_file}")
        
        mapping_data = {
            'source_vocab': self.lsa_vocab_path,
            'txt_vocab_size': len(self.word_list),
            'gls_vocab_size': len(gloss_tokens),
            'dataset_type': 'LSA-T (no glosses)',
            'note': 'LSA-T dataset does not use glosses, only keypoints and text transcriptions',
            'special_tokens': {
                'PAD': self.vocab_data['word2idx'].get('<PAD>', 0),
                'SOS': self.vocab_data['word2idx'].get('<SOS>', 1),
                'EOS': self.vocab_data['word2idx'].get('<EOS>', 2),
                'UNK': self.vocab_data['word2idx'].get('<UNK>', 3),
            }
        }
        
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, indent=2)
        
        print(f"Mapeo guardado")
        
        return txt_vocab_file, gls_vocab_file
    
    def verify_data_compatibility(self, data_dir: str = None):
        """
        Verificar que los datos convertidos usen el vocabulario correctamente
        
        Args:
            data_dir: Directorio con archivos .train, .dev, .test (por defecto: directorio actual)
        """
        if data_dir is None:
            data_dir = "."
        print("\nVerificando compatibilidad de vocabulario con datos convertidos...")
        
        data_path = Path(data_dir)
        splits = ['train', 'dev', 'test']
        
        word2idx = self.vocab_data['word2idx']
        
        for split in splits:
            data_file = data_path / f"lsa_t.{split}"
            
            if not data_file.exists():
                print(f"Archivo no encontrado: {data_file}")
                continue
            
            print(f"\nVerificando {split}...")
            
            try:
                with gzip.open(data_file, 'rb') as f:
                    data = pickle.load(f)
                
                sample_size = min(10, len(data))
                unknown_words = set()
                total_words = 0
                
                for i in range(sample_size):
                    text = data[i]['text']
                    words = text.lower().split()
                    total_words += len(words)
                    
                    for word in words:
                        clean_word = word.strip('.,!?;:')
                        if clean_word and clean_word not in word2idx:
                            unknown_words.add(clean_word)
                
                print(f"   Muestras verificadas: {sample_size}")
                print(f"   Palabras totales: {total_words}")
                
                if unknown_words:
                    print(f"   Palabras no encontradas en vocabulario: {len(unknown_words)}")
                    print(f"      Ejemplos: {list(unknown_words)[:5]}")
                else:
                    print(f"   Todas las palabras están en el vocabulario")
                    
            except Exception as e:
                print(f"   Error verificando {split}: {e}")


def main():
    """Función principal para ejecutar el adaptador"""
    print("=" * 60)
    print("ADAPTADOR DE VOCABULARIO LSA-T PARA SIGNFORMER")
    print("=" * 60)
    
    adapter = LSAVocabularyAdapter()
    
    txt_vocab, gls_vocab = adapter.create_signformer_vocab_files()
    
    adapter.verify_data_compatibility()
    
    print("\n" + "=" * 60)
    print("ADAPTACIÓN COMPLETADA")
    print("=" * 60)
    print("\nArchivos generados:")
    print(f"  - Vocabulario texto: {txt_vocab}")
    print(f"  - Vocabulario glosas: {gls_vocab}")
    print("\nLos archivos están listos para usar con Signformer")


if __name__ == "__main__":
    main()
