#!/usr/bin/env python3
"""Generate Chroma samples (requires venv_chroma)"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm

def load_sentences(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def generate_chroma(sentences, output_dir, prefix, start_idx=0):
    """Generate samples using FlashLabs Chroma"""
    from transformers import AutoModelForCausalLM, AutoProcessor
    
    print("Loading Chroma model...")
    model = AutoModelForCausalLM.from_pretrained(
        "FlashLabs/Chroma-4B",
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    processor = AutoProcessor.from_pretrained("FlashLabs/Chroma-4B", trust_remote_code=True)
    print("✓ Model loaded!")
    
    # Voice prompts from example folder
    speakers = ["scarlett_johansson", "lebron_james", "donald_trump", "ariana_grande"]
    prompt_base = "models/FlashLabs-Chroma/example"
    
    metadata = []
    os.makedirs(output_dir, exist_ok=True)
    
    for i, text in enumerate(tqdm(sentences, desc=f"Chroma {prefix}")):
        try:
            speaker = speakers[i % len(speakers)]
            prompt_audio = f"{prompt_base}/prompt_audio/{speaker}.wav"
            prompt_text_file = f"{prompt_base}/prompt_text/{speaker}.txt"
            
            with open(prompt_text_file, 'r') as f:
                prompt_text = f.read().strip()
            
            conversation = [[
                {"role": "system", "content": [{"type": "text", "text": "You speak clearly and naturally."}]},
                {"role": "user", "content": [{"type": "text", "text": f"Say: {text}"}]},
            ]]
            
            inputs = processor(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
                prompt_audio=[prompt_audio],
                prompt_text=[prompt_text]
            )
            
            device = model.device
            processed = {}
            for k, v in inputs.items():
                if hasattr(v, 'to'):
                    if v.dtype == torch.float32:
                        v = v.to(torch.bfloat16)
                    processed[k] = v.to(device)
                else:
                    processed[k] = v
            
            output = model.generate(
                **processed, 
                max_new_tokens=500, 
                do_sample=True, 
                temperature=0.7,
                top_p=0.9
            )
            
            audio_values = model.codec_model.decode(output.permute(0, 2, 1)).audio_values
            audio = audio_values[0].cpu().detach().float().numpy()
            
            if audio.ndim > 1:
                audio = audio.squeeze()
                if audio.ndim > 1:
                    audio = audio[0]
            
            if np.abs(audio).max() > 1.0:
                audio = audio / np.abs(audio).max()
            
            filename = f"{prefix}_{start_idx + i + 1:03d}.wav"
            filepath = os.path.join(output_dir, filename)
            sf.write(filepath, audio, 24000)
            
            metadata.append({
                "method": "chroma",
                "language": "english",
                "type": prefix,
                "index": start_idx + i + 1,
                "text": text,
                "speaker": speaker,
                "path": filepath,
                "sample_rate": 24000
            })
            
        except Exception as e:
            print(f"Error sample {i}: {e}")
    
    return metadata

def main():
    print("="*50)
    print("Chroma Generation (English)")
    print("="*50)
    
    en_fixed = load_sentences("data/english/fixed_text/sentences.txt")
    en_random = load_sentences("data/english/random_text/chroma/sentences.txt")
    
    all_metadata = []
    
    print(f"\nGenerating {len(en_fixed)} fixed samples...")
    meta = generate_chroma(en_fixed, "generated/english/chroma/fixed", "fixed")
    all_metadata.extend(meta)
    print(f"Fixed: {len(meta)} samples")
    
    print(f"\nGenerating {len(en_random)} random samples...")
    meta = generate_chroma(en_random, "generated/english/chroma/random", "random")
    all_metadata.extend(meta)
    print(f"Random: {len(meta)} samples")
    
    # Save metadata
    os.makedirs("metadata", exist_ok=True)
    with open("metadata/chroma_samples.json", 'w') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Generated {len(all_metadata)} Chroma samples")

if __name__ == "__main__":
    main()
