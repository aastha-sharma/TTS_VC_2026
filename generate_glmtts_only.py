#!/usr/bin/env python3
"""Generate GLM-TTS samples"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json
import subprocess
import shutil

def load_sentences(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def generate_glmtts(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using GLM-TTS"""
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    # Create input JSONL for GLM-TTS in the examples folder format
    data_name = f"custom_{prefix}"
    jsonl_path = f"models/GLM-TTS/examples/{data_name}.jsonl"
    prompt_audio = "examples/prompt/jiayan_en.wav"
    prompt_text = "I wonder if you'd like to have a burger with me."
    
    with open(jsonl_path, 'w') as f:
        for i, text in enumerate(sentences):
            entry = {
                "uttid": str(i),
                "prompt_text": prompt_text,
                "prompt_speech": prompt_audio,
                "syn_text": text
            }
            f.write(json.dumps(entry) + "\n")
    
    # Run GLM-TTS with correct argument
    print(f"Running GLM-TTS for {len(sentences)} sentences ({prefix})...")
    cwd = os.getcwd()
    os.chdir("models/GLM-TTS")
    
    result = subprocess.run([
        "python", "glmtts_inference.py",
        f"--data={data_name}",
        f"--exp_name=_{prefix}",
        "--use_cache"
    ], capture_output=False, text=True)
    
    os.chdir(cwd)
    
    # Find and move generated files
    glm_output_base = f"models/GLM-TTS/outputs/pretrain_{prefix}"
    
    if os.path.exists(glm_output_base):
        for item in os.listdir(glm_output_base):
            item_path = os.path.join(glm_output_base, item)
            
            if os.path.isdir(item_path):
                for fname in os.listdir(item_path):
                    if fname.endswith('.wav'):
                        try:
                            idx = int(fname.replace('.wav', ''))
                            src = os.path.join(item_path, fname)
                            filename = f"{prefix}_{start_idx + idx + 1:03d}.wav"
                            filepath = os.path.join(output_dir, filename)
                            shutil.copy(src, filepath)
                            
                            if idx < len(sentences):
                                metadata.append({
                                    "method": "glm_tts",
                                    "language": "english",
                                    "type": prefix,
                                    "index": start_idx + idx + 1,
                                    "text": sentences[idx],
                                    "path": filepath,
                                    "sample_rate": 24000
                                })
                        except ValueError:
                            pass
            
            elif item.endswith('.wav'):
                try:
                    idx = int(item.replace('.wav', ''))
                    src = item_path
                    filename = f"{prefix}_{start_idx + idx + 1:03d}.wav"
                    filepath = os.path.join(output_dir, filename)
                    shutil.copy(src, filepath)
                    
                    if idx < len(sentences):
                        metadata.append({
                            "method": "glm_tts",
                            "language": "english",
                            "type": prefix,
                            "index": start_idx + idx + 1,
                            "text": sentences[idx],
                            "path": filepath,
                            "sample_rate": 24000
                        })
                except ValueError:
                    pass
    
    # Cleanup
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)
    
    return metadata

def main():
    print("="*50)
    print("GLM-TTS Generation")
    print("="*50)
    
    all_metadata = []
    
    en_fixed = load_sentences("data/english/fixed_text/sentences.txt")
    en_random = load_sentences("data/english/random_text/glm_tts/sentences.txt")
    
    meta = generate_glmtts(en_fixed, "generated/english/glm_tts/fixed", "fixed")
    all_metadata.extend(meta)
    print(f"Fixed: {len(meta)} samples")
    
    meta = generate_glmtts(en_random, "generated/english/glm_tts/random", "random")
    all_metadata.extend(meta)
    print(f"Random: {len(meta)} samples")
    
    # Save metadata
    os.makedirs("metadata", exist_ok=True)
    with open("metadata/glmtts_samples.json", 'w') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Generated {len(all_metadata)} GLM-TTS samples")

if __name__ == "__main__":
    main()
