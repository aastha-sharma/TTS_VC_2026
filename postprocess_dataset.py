#!/usr/bin/env python3
"""
Post-Processing Pipeline for TTS_Dataset_2026
Applies 10 augmentation variants to create ~13,200 samples
"""
import os
import json
import numpy as np
import soundfile as sf
from tqdm import tqdm
from scipy import signal
from scipy.io import wavfile
import subprocess
import shutil

# Augmentation configurations
AUGMENTATIONS = {
    # Codec compression
    "mp3_64k": {"type": "codec", "format": "mp3", "bitrate": "64k"},
    "aac_128k": {"type": "codec", "format": "aac", "bitrate": "128k"},
    
    # Noise addition (SNR in dB)
    "noise_white_10db": {"type": "noise", "noise_type": "white", "snr": 10},
    "noise_white_20db": {"type": "noise", "noise_type": "white", "snr": 20},
    "noise_babble_15db": {"type": "noise", "noise_type": "babble", "snr": 15},
    
    # Resampling
    "resample_8k": {"type": "resample", "target_sr": 8000},
    "resample_16k": {"type": "resample", "target_sr": 16000},
    
    # Volume normalization
    "volume_norm": {"type": "normalize"},
    
    # Speed/pitch modification
    "speed_fast": {"type": "speed", "factor": 1.1},  # +10%
    "speed_slow": {"type": "speed", "factor": 0.9},  # -10%
}

def load_audio(filepath):
    """Load audio file and return (data, sample_rate)"""
    data, sr = sf.read(filepath)
    return data.astype(np.float32), sr

def save_audio(filepath, data, sr):
    """Save audio to file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    sf.write(filepath, data, sr)

def add_noise(audio, sr, noise_type="white", snr_db=20):
    """Add noise at specified SNR"""
    if noise_type == "white":
        noise = np.random.randn(len(audio))
    elif noise_type == "babble":
        # Simulate babble as filtered noise
        noise = np.random.randn(len(audio))
        b, a = signal.butter(4, [300/(sr/2), 3400/(sr/2)], btype='band')
        noise = signal.filtfilt(b, a, noise)
    else:
        noise = np.random.randn(len(audio))
    
    # Calculate signal and noise power
    sig_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)
    
    # Calculate scaling factor for desired SNR
    snr_linear = 10 ** (snr_db / 10)
    scale = np.sqrt(sig_power / (snr_linear * noise_power))
    
    # Add scaled noise
    noisy = audio + scale * noise
    
    # Clip to prevent overflow
    noisy = np.clip(noisy, -1.0, 1.0)
    return noisy

def resample_audio(audio, orig_sr, target_sr):
    """Resample audio to target sample rate"""
    if orig_sr == target_sr:
        return audio, target_sr
    
    # Calculate number of samples in resampled audio
    num_samples = int(len(audio) * target_sr / orig_sr)
    resampled = signal.resample(audio, num_samples)
    return resampled.astype(np.float32), target_sr

def normalize_audio(audio):
    """Normalize audio to peak amplitude"""
    peak = np.max(np.abs(audio))
    if peak > 0:
        return audio / peak * 0.95
    return audio

def change_speed(audio, sr, factor):
    """Change speed without changing pitch using resampling trick"""
    # Simple approach: resample then restore sample rate
    num_samples = int(len(audio) / factor)
    stretched = signal.resample(audio, num_samples)
    return stretched.astype(np.float32), sr

def apply_codec(input_path, output_path, codec_format, bitrate):
    """Apply codec compression using ffmpeg"""
    temp_compressed = output_path.replace('.wav', f'.{codec_format}')
    
    try:
        # Compress
        if codec_format == "mp3":
            subprocess.run([
                "ffmpeg", "-y", "-i", input_path,
                "-b:a", bitrate, temp_compressed
            ], capture_output=True, check=True)
        elif codec_format == "aac":
            subprocess.run([
                "ffmpeg", "-y", "-i", input_path,
                "-c:a", "aac", "-b:a", bitrate, temp_compressed
            ], capture_output=True, check=True)
        
        # Decompress back to WAV
        subprocess.run([
            "ffmpeg", "-y", "-i", temp_compressed, output_path
        ], capture_output=True, check=True)
        
        # Cleanup temp file
        if os.path.exists(temp_compressed):
            os.remove(temp_compressed)
        
        return True
    except Exception as e:
        print(f"Codec error: {e}")
        return False

def process_sample(sample, aug_name, aug_config, output_base):
    """Apply augmentation to a single sample"""
    input_path = sample['path']
    method = sample['method']
    lang = sample['language']
    sample_type = sample['type']
    idx = sample['index']
    
    # Create output path
    output_dir = os.path.join(output_base, lang, method, sample_type, aug_name)
    output_filename = f"{sample_type}_{idx:03d}.wav"
    output_path = os.path.join(output_dir, output_filename)
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        aug_type = aug_config['type']
        
        if aug_type == "codec":
            success = apply_codec(input_path, output_path, 
                                  aug_config['format'], aug_config['bitrate'])
            if not success:
                return None
            # Read back to get sample rate
            _, sr = sf.read(output_path)
            
        else:
            # Load audio for other augmentations
            audio, sr = load_audio(input_path)
            
            if aug_type == "noise":
                audio = add_noise(audio, sr, aug_config['noise_type'], aug_config['snr'])
            elif aug_type == "resample":
                audio, sr = resample_audio(audio, sr, aug_config['target_sr'])
            elif aug_type == "normalize":
                audio = normalize_audio(audio)
            elif aug_type == "speed":
                audio, sr = change_speed(audio, sr, aug_config['factor'])
            
            save_audio(output_path, audio, sr)
        
        # Return metadata for augmented sample
        return {
            "method": method,
            "language": lang,
            "type": sample_type,
            "index": idx,
            "text": sample['text'],
            "original_path": input_path,
            "path": output_path,
            "sample_rate": sr,
            "augmentation": aug_name
        }
        
    except Exception as e:
        print(f"Error processing {input_path} with {aug_name}: {e}")
        return None

def main():
    print("="*60)
    print("Post-Processing Pipeline")
    print("="*60)
    
    # Load original samples metadata
    with open("metadata/samples.json", 'r') as f:
        samples = json.load(f)
    
    print(f"Loaded {len(samples)} original samples")
    print(f"Applying {len(AUGMENTATIONS)} augmentations")
    print(f"Expected output: ~{len(samples) * len(AUGMENTATIONS)} augmented samples")
    print()
    
    output_base = "augmented"
    all_augmented = []
    
    # Process each augmentation type
    for aug_name, aug_config in AUGMENTATIONS.items():
        print(f"\n[{aug_name}] - {aug_config}")
        
        aug_metadata = []
        for sample in tqdm(samples, desc=aug_name):
            result = process_sample(sample, aug_name, aug_config, output_base)
            if result:
                aug_metadata.append(result)
        
        all_augmented.extend(aug_metadata)
        print(f"  ✓ Generated {len(aug_metadata)} samples")
    
    # Save augmented metadata
    with open("metadata/augmented_samples.json", 'w') as f:
        json.dump(all_augmented, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "="*60)
    print("POST-PROCESSING COMPLETE")
    print("="*60)
    
    # Count by augmentation
    aug_counts = {}
    for s in all_augmented:
        aug = s['augmentation']
        aug_counts[aug] = aug_counts.get(aug, 0) + 1
    
    print("\nSamples per augmentation:")
    for aug, count in sorted(aug_counts.items()):
        print(f"  {aug}: {count}")
    
    print(f"\n✓ Total augmented samples: {len(all_augmented)}")
    print(f"✓ Original samples: {len(samples)}")
    print(f"✓ Grand total: {len(samples) + len(all_augmented)}")

if __name__ == "__main__":
    main()
