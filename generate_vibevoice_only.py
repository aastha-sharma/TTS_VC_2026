#!/usr/bin/env python3
"""Generate VibeVoice samples"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json
import subprocess
import shutil
from tqdm import tqdm

def load_sentences(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def generate_vibevoice(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using VibeVoice-Realtime"""
    speakers = ["Carter", "Chloe", "Dan", "Daphne", "Freya", 
                "Jasper", "Lewis", "Maya", "Olivia", "Paul"]
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    temp_dir = "temp_vibevoice"
    os.makedirs(temp_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"VibeVoice {prefix}")):
        try:
            speaker = speakers[i % len(speakers)]
            
            temp_txt = os.path.join(temp_dir, f"input.txt")
            with open(temp_txt, 'w') as f:
                f.write(f"[{speaker}]: {text}\n")
            
            # Clear any existing wav files
            for f in os.listdir(temp_dir):
                if f.endswith('.wav'):
                    os.remove(os.path.join(temp_dir, f))
            
            result = subprocess.run([
                "python", "models/VibeVoice/demo/realtime_model_inference_from_file.py",
                "--model_path", "microsoft/VibeVoice-Realtime-0.5B",
                "--txt_path", temp_txt,
                "--speaker_name", speaker,
                "--output_dir", temp_dir
            ], capture_output=True, text=True, timeout=180)
            
            # Find and move output file
            found = False
            for f in os.listdir(temp_dir):
                if f.endswith('.wav'):
                    src = os.path.join(temp_dir, f)
                    filename = f"{prefix}_{start_idx + i + 1:03d}.wav"
                    filepath = os.path.join(output_dir, filename)
                    shutil.move(src, filepath)
                    
                    metadata.append({
                        "method": "vibevoice",
                        "language": "english",
                        "type": prefix,
                        "index": start_idx + i + 1,
                        "text": text,
                        "speaker": speaker,
                        "path": filepath,
                        "sample_rate": 24000
                    })
                    found = True
                    break
            
            if not found:
                print(f"Warning: No output for sample {i}")
                
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
    
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    return metadata

def main():
    print("="*50)
    print("VibeVoice Generation")
    print("="*50)
    
    all_metadata = []
    
    en_fixed = load_sentences("data/english/fixed_text/sentences.txt")
    en_random = load_sentences("data/english/random_text/vibevoice/sentences.txt")[:100]
    
    meta = generate_vibevoice(en_fixed, "generated/english/vibevoice/fixed", "fixed")
    all_metadata.extend(meta)
    
    meta = generate_vibevoice(en_random, "generated/english/vibevoice/random", "random")
    all_metadata.extend(meta)
    
    # Save metadata
    os.makedirs("metadata", exist_ok=True)
    with open("metadata/vibevoice_samples.json", 'w') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Generated {len(all_metadata)} VibeVoice samples")

if __name__ == "__main__":
    main()
