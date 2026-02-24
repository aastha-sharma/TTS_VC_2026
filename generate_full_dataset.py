#!/usr/bin/env python3
"""
Full Dataset Generation Script for TTS_Dataset_2026
Generates 1,200 base samples across 5 TTS methods
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import sys
import json
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm
from datetime import datetime

# Configuration
CONFIG = {
    "english_methods": ["voxcpm", "glm_tts", "chroma", "vibevoice", "qwen3_tts"],
    "spanish_methods": ["qwen3_tts"],
    "samples_per_method": 200,
    "fixed_samples": 100,
    "random_samples": 100,
}

def load_sentences(filepath):
    """Load sentences from file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def save_metadata(metadata, filepath):
    """Save metadata to JSON"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

# ============ VoxCPM Generator ============
def generate_voxcpm(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using VoxCPM 1.5"""
    from voxcpm import VoxCPM
    
    print("Loading VoxCPM model...")
    model = VoxCPM.from_pretrained("openbmb/VoxCPM1.5")
    # VoxCPM auto-loads to CUDA, no .to() needed
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"VoxCPM {prefix}")):
        try:
            wav = model.generate(text)
            if isinstance(wav, torch.Tensor):
                wav = wav.cpu().numpy()
            
            filename = f"{prefix}_{start_idx + i + 1:03d}.wav"
            filepath = os.path.join(output_dir, filename)
            sf.write(filepath, wav, 44100)
            
            metadata.append({
                "method": "voxcpm",
                "language": "english",
                "type": prefix,
                "index": start_idx + i + 1,
                "text": text,
                "path": filepath,
                "sample_rate": 44100
            })
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
    
    del model
    torch.cuda.empty_cache()
    return metadata

# ============ Qwen3-TTS Generator ============
def generate_qwen3(sentences, output_dir, prefix, language="english", start_idx=0):
    """Generate samples using Qwen3-TTS with multiple speakers"""
    from qwen_tts import QwenTTS
    
    print(f"Loading Qwen3-TTS model for {language}...")
    model = QwenTTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    
    speakers = ["ryan", "aiden", "dylan", "serena", "vivian", 
                "eric", "sohee", "ono_anna", "uncle_fu"]
    lang_code = "english" if language == "english" else "spanish"
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"Qwen3-TTS {prefix} ({language})")):
        try:
            speaker = speakers[i % len(speakers)]
            wav, sr = model.synthesize(text, speaker=speaker, language=lang_code)
            
            if isinstance(wav, torch.Tensor):
                wav = wav.cpu().numpy()
            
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

# ============ VibeVoice Generator ============
def generate_vibevoice(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using VibeVoice-Realtime"""
    import subprocess
    import shutil
    
    speakers = ["Carter", "Chloe", "Dan", "Daphne", "Freya", 
                "Jasper", "Lewis", "Maya", "Olivia", "Paul"]
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    temp_dir = "temp_vibevoice"
    os.makedirs(temp_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"VibeVoice {prefix}")):
        try:
            speaker = speakers[i % len(speakers)]
            
            temp_txt = os.path.join(temp_dir, f"temp_{i}.txt")
            with open(temp_txt, 'w') as f:
                f.write(f"[{speaker}]: {text}\n")
            
            result = subprocess.run([
                "python", "models/VibeVoice/demo/realtime_model_inference_from_file.py",
                "--model_path", "microsoft/VibeVoice-Realtime-0.5B",
                "--txt_path", temp_txt,
                "--speaker_name", speaker,
                "--output_dir", temp_dir
            ], capture_output=True, text=True, timeout=120)
            
            # Find output wav file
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
                    break
            
            if os.path.exists(temp_txt):
                os.remove(temp_txt)
                
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
    
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    return metadata

# ============ GLM-TTS Generator ============
def generate_glmtts(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using GLM-TTS"""
    import subprocess
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    temp_jsonl = f"temp_glmtts_{prefix}.jsonl"
    prompt_audio = "examples/prompt/jiayan_en.wav"
    prompt_text = "I wonder if you'd like to have a burger with me."
    
    # Create input JSONL
    with open(f"models/GLM-TTS/{temp_jsonl}", 'w') as f:
        for i, text in enumerate(sentences):
            entry = {
                "uttid": str(i),
                "prompt_text": prompt_text,
                "prompt_speech": prompt_audio,
                "syn_text": text
            }
            f.write(json.dumps(entry) + "\n")
    
    # Run GLM-TTS
    print(f"Running GLM-TTS for {len(sentences)} sentences ({prefix})...")
    cwd = os.getcwd()
    os.chdir("models/GLM-TTS")
    
    result = subprocess.run([
        "python", "glmtts_inference.py",
        f"--data_path={temp_jsonl}",
        f"--exp_name=_{prefix}",
        "--use_cache"
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"GLM-TTS stderr: {result.stderr}")
    
    os.chdir(cwd)
    
    # Move generated files
    glm_output_dir = f"models/GLM-TTS/outputs/pretrain_{prefix}"
    if os.path.exists(glm_output_dir):
        for subdir in os.listdir(glm_output_dir):
            subpath = os.path.join(glm_output_dir, subdir)
            if os.path.isdir(subpath):
                for fname in os.listdir(subpath):
                    if fname.endswith('.wav'):
                        idx = int(fname.replace('.wav', ''))
                        src = os.path.join(subpath, fname)
                        filename = f"{prefix}_{start_idx + idx + 1:03d}.wav"
                        filepath = os.path.join(output_dir, filename)
                        os.rename(src, filepath)
                        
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
    
    # Also check direct wav files
    if os.path.exists(glm_output_dir):
        for fname in os.listdir(glm_output_dir):
            if fname.endswith('.wav'):
                idx = int(fname.replace('.wav', ''))
                src = os.path.join(glm_output_dir, fname)
                filename = f"{prefix}_{start_idx + idx + 1:03d}.wav"
                filepath = os.path.join(output_dir, filename)
                if not os.path.exists(filepath):
                    os.rename(src, filepath)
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
    
    # Cleanup
    temp_path = f"models/GLM-TTS/{temp_jsonl}"
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    return metadata

# ============ Main Generation Pipeline ============
def main():
    print("="*60)
    print("TTS_Dataset_2026 - Full Generation Pipeline")
    print(f"Started: {datetime.now()}")
    print("="*60)
    
    all_metadata = []
    
    # Load text corpora
    en_fixed = load_sentences("data/english/fixed_text/sentences.txt")
    es_fixed = load_sentences("data/spanish/fixed_text/sentences.txt")
    
    # ===== ENGLISH GENERATION =====
    print("\n" + "="*40)
    print("ENGLISH GENERATION")
    print("="*40)
    
    # 1. VoxCPM (English only)
    print("\n[1/5] VoxCPM")
    en_random_voxcpm = load_sentences("data/english/random_text/voxcpm/sentences.txt")
    meta = generate_voxcpm(en_fixed, "generated/english/voxcpm/fixed", "fixed")
    all_metadata.extend(meta)
    meta = generate_voxcpm(en_random_voxcpm, "generated/english/voxcpm/random", "random")
    all_metadata.extend(meta)
    save_metadata(all_metadata, "metadata/samples_partial.json")
    
    # 2. Qwen3-TTS (English)
    print("\n[2/5] Qwen3-TTS (English)")
    en_random_qwen = load_sentences("data/english/random_text/qwen3_tts/sentences.txt")[:100]
    meta = generate_qwen3(en_fixed, "generated/english/qwen3_tts/fixed", "fixed", "english")
    all_metadata.extend(meta)
    meta = generate_qwen3(en_random_qwen, "generated/english/qwen3_tts/random", "random", "english")
    all_metadata.extend(meta)
    save_metadata(all_metadata, "metadata/samples_partial.json")
    
    # 3. VibeVoice (English only)
    print("\n[3/5] VibeVoice")
    en_random_vibe = load_sentences("data/english/random_text/vibevoice/sentences.txt")[:100]
    meta = generate_vibevoice(en_fixed, "generated/english/vibevoice/fixed", "fixed")
    all_metadata.extend(meta)
    meta = generate_vibevoice(en_random_vibe, "generated/english/vibevoice/random", "random")
    all_metadata.extend(meta)
    save_metadata(all_metadata, "metadata/samples_partial.json")
    
    # 4. GLM-TTS (English)
    print("\n[4/5] GLM-TTS")
    en_random_glm = load_sentences("data/english/random_text/glm_tts/sentences.txt")
    meta = generate_glmtts(en_fixed, "generated/english/glm_tts/fixed", "fixed")
    all_metadata.extend(meta)
    meta = generate_glmtts(en_random_glm, "generated/english/glm_tts/random", "random")
    all_metadata.extend(meta)
    save_metadata(all_metadata, "metadata/samples_partial.json")
    
    print("\n[5/5] Chroma - Run separately with venv_chroma")
    print("  Command: source venv_chroma/bin/activate && python generate_chroma.py")
    
    # ===== SPANISH GENERATION =====
    print("\n" + "="*40)
    print("SPANISH GENERATION")
    print("="*40)
    
    # Qwen3-TTS (Spanish)
    print("\n[1/1] Qwen3-TTS (Spanish)")
    es_random_qwen = load_sentences("data/spanish/random_text/qwen3_tts/sentences.txt")
    meta = generate_qwen3(es_fixed, "generated/spanish/qwen3_tts/fixed", "fixed", "spanish")
    all_metadata.extend(meta)
    meta = generate_qwen3(es_random_qwen, "generated/spanish/qwen3_tts/random", "random", "spanish")
    all_metadata.extend(meta)
    
    # Save final metadata
    os.makedirs("metadata", exist_ok=True)
    save_metadata(all_metadata, "metadata/samples.json")
    
    print("\n" + "="*60)
    print(f"Generation Complete: {datetime.now()}")
    print(f"Total samples: {len(all_metadata)}")
    print("="*60)

if __name__ == "__main__":
    main()
