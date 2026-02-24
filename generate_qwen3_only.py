#!/usr/bin/env python3
"""Generate Qwen3-TTS samples"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json
import torch
import soundfile as sf
from tqdm import tqdm

def load_sentences(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def generate_qwen3(sentences, output_dir, prefix, language="english", start_idx=0):
    """Generate samples using Qwen3-TTS"""
    from qwen_tts import Qwen3TTSModel
    
    print(f"Loading Qwen3-TTS model for {language}...")
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    
    speakers = ["ryan", "aiden", "dylan", "serena", "vivian", 
                "eric", "sohee", "ono_anna", "uncle_fu"]
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"Qwen3-TTS {prefix} ({language})")):
        try:
            speaker = speakers[i % len(speakers)]
            # Correct API: generate_custom_voice returns (List[ndarray], sample_rate)
            wavs, sr = model.generate_custom_voice(
                text=text, 
                speaker=speaker, 
                language=language
            )
            wav = wavs[0]  # Get first (only) result
            
            filename = f"{prefix}_{start_idx + i + 1:03d}.wav"
            filepath = os.path.join(output_dir, filename)
            sf.write(filepath, wav, sr)
            
            metadata.append({
                "method": "qwen3_tts",
                "language": language,
                "type": prefix,
                "index": start_idx + i + 1,
                "text": text,
                "speaker": speaker,
                "path": filepath,
                "sample_rate": sr
            })
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
    
    del model
    torch.cuda.empty_cache()
    return metadata

def main():
    print("="*50)
    print("Qwen3-TTS Generation")
    print("="*50)
    
    all_metadata = []
    
    # English
    print("\n[English]")
    en_fixed = load_sentences("data/english/fixed_text/sentences.txt")
    en_random = load_sentences("data/english/random_text/qwen3_tts/sentences.txt")[:100]
    
    meta = generate_qwen3(en_fixed, "generated/english/qwen3_tts/fixed", "fixed", "english")
    all_metadata.extend(meta)
    meta = generate_qwen3(en_random, "generated/english/qwen3_tts/random", "random", "english")
    all_metadata.extend(meta)
    
    # Spanish
    print("\n[Spanish]")
    es_fixed = load_sentences("data/spanish/fixed_text/sentences.txt")
    es_random = load_sentences("data/spanish/random_text/qwen3_tts/sentences.txt")
    
    meta = generate_qwen3(es_fixed, "generated/spanish/qwen3_tts/fixed", "fixed", "spanish")
    all_metadata.extend(meta)
    meta = generate_qwen3(es_random, "generated/spanish/qwen3_tts/random", "random", "spanish")
    all_metadata.extend(meta)
    
    # Save metadata
    os.makedirs("metadata", exist_ok=True)
    with open("metadata/qwen3_samples.json", 'w') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Generated {len(all_metadata)} Qwen3-TTS samples")

if __name__ == "__main__":
    main()
