#!/usr/bin/env python3
"""
Post-Processing Pipeline for VC samples in TTS_Dataset_2026
Applies 10 augmentation variants to 3,000 VC samples → 30,000 augmented
"""
import os
import json
import numpy as np
import soundfile as sf
from tqdm import tqdm
from scipy import signal
import subprocess

AUGMENTATIONS = {
    "mp3_64k": {"type": "codec", "format": "mp3", "bitrate": "64k"},
    "aac_128k": {"type": "codec", "format": "aac", "bitrate": "128k"},
    "noise_white_10db": {"type": "noise", "noise_type": "white", "snr": 10},
    "noise_white_20db": {"type": "noise", "noise_type": "white", "snr": 20},
    "noise_babble_15db": {"type": "noise", "noise_type": "babble", "snr": 15},
    "resample_8k": {"type": "resample", "target_sr": 8000},
    "resample_16k": {"type": "resample", "target_sr": 16000},
    "volume_norm": {"type": "normalize"},
    "speed_fast": {"type": "speed", "factor": 1.1},
    "speed_slow": {"type": "speed", "factor": 0.9},
}

def load_audio(filepath):
    data, sr = sf.read(filepath)
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), sr

def save_audio(filepath, data, sr):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    sf.write(filepath, data, sr)

def add_noise(audio, sr, noise_type="white", snr_db=20):
    if noise_type == "white":
        noise = np.random.randn(len(audio))
    elif noise_type == "babble":
        noise = np.random.randn(len(audio))
        b, a = signal.butter(4, [300/(sr/2), 3400/(sr/2)], btype='band')
        noise = signal.filtfilt(b, a, noise)
    else:
        noise = np.random.randn(len(audio))
    sig_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0 or sig_power == 0:
        return audio
    snr_linear = 10 ** (snr_db / 10)
    scale = np.sqrt(sig_power / (snr_linear * noise_power))
    noisy = audio + scale * noise
    return np.clip(noisy, -1.0, 1.0)

def resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio, target_sr
    num_samples = int(len(audio) * target_sr / orig_sr)
    resampled = signal.resample(audio, num_samples)
    return resampled.astype(np.float32), target_sr

def normalize_audio(audio):
    peak = np.max(np.abs(audio))
    if peak > 0:
        return audio / peak * 0.95
    return audio

def change_speed(audio, sr, factor):
    num_samples = int(len(audio) / factor)
    stretched = signal.resample(audio, num_samples)
    return stretched.astype(np.float32), sr

def apply_codec(input_path, output_path, codec_format, bitrate):
    temp_compressed = output_path.replace('.wav', f'.{codec_format}')
    try:
        if codec_format == "mp3":
            subprocess.run(["ffmpeg", "-y", "-i", input_path, "-b:a", bitrate, temp_compressed],
                          capture_output=True, check=True)
        elif codec_format == "aac":
            subprocess.run(["ffmpeg", "-y", "-i", input_path, "-c:a", "aac", "-b:a", bitrate, temp_compressed],
                          capture_output=True, check=True)
        subprocess.run(["ffmpeg", "-y", "-i", temp_compressed, output_path],
                      capture_output=True, check=True)
        if os.path.exists(temp_compressed):
            os.remove(temp_compressed)
        return True
    except Exception as e:
        if os.path.exists(temp_compressed):
            os.remove(temp_compressed)
        return False

def main():
    print("="*60)
    print("VC Post-Processing Pipeline")
    print("="*60)

    # Collect all VC samples
    vc_samples = []
    base = "/home/sharma/TTS_Dataset_2026"
    
    for method in ["seed_vc", "openvoice_v2", "rvc_v2"]:
        for lang in ["english", "spanish"]:
            gen_dir = f"{base}/generated/{lang}/{method}"
            if not os.path.exists(gen_dir):
                continue
            files = sorted([f for f in os.listdir(gen_dir) if f.endswith(('.wav', '.flac'))])
            for f in files:
                vc_samples.append({
                    "method": method,
                    "language": lang,
                    "filename": f,
                    "path": os.path.join(gen_dir, f),
                })
    
    print(f"Found {len(vc_samples)} VC samples")
    
    # Count per method
    from collections import Counter
    method_counts = Counter(s['method'] for s in vc_samples)
    for m, c in sorted(method_counts.items()):
        print(f"  {m}: {c}")
    
    print(f"Applying {len(AUGMENTATIONS)} augmentations")
    print(f"Expected: ~{len(vc_samples) * len(AUGMENTATIONS)} augmented samples")

    output_base = f"{base}/augmented_vc"
    all_augmented = []
    failed = 0

    for aug_name, aug_config in AUGMENTATIONS.items():
        print(f"\n[{aug_name}]")
        aug_meta = []

        for sample in tqdm(vc_samples, desc=aug_name):
            method = sample['method']
            lang = sample['language']
            fname = sample['filename']
            input_path = sample['path']

            out_dir = os.path.join(output_base, lang, method, aug_name)
            out_path = os.path.join(out_dir, fname.replace('.flac', '.wav'))
            os.makedirs(out_dir, exist_ok=True)

            if os.path.exists(out_path):
                aug_meta.append({
                    "method": method, "language": lang,
                    "filename": fname, "original_path": input_path,
                    "path": out_path, "augmentation": aug_name
                })
                continue

            try:
                aug_type = aug_config['type']

                if aug_type == "codec":
                    success = apply_codec(input_path, out_path, aug_config['format'], aug_config['bitrate'])
                    if not success:
                        failed += 1
                        continue
                else:
                    audio, sr = load_audio(input_path)
                    if aug_type == "noise":
                        audio = add_noise(audio, sr, aug_config['noise_type'], aug_config['snr'])
                    elif aug_type == "resample":
                        audio, sr = resample_audio(audio, sr, aug_config['target_sr'])
                    elif aug_type == "normalize":
                        audio = normalize_audio(audio)
                    elif aug_type == "speed":
                        audio, sr = change_speed(audio, sr, aug_config['factor'])
                    save_audio(out_path, audio, sr)

                aug_meta.append({
                    "method": method, "language": lang,
                    "filename": fname, "original_path": input_path,
                    "path": out_path, "augmentation": aug_name
                })
            except Exception as e:
                print(f"  Error: {fname} - {e}")
                failed += 1

        all_augmented.extend(aug_meta)
        print(f"  ✓ {len(aug_meta)} samples")

    # Save metadata
    with open(f"{base}/metadata/augmented_vc_samples.json", 'w') as f:
        json.dump(all_augmented, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("VC POST-PROCESSING COMPLETE")
    print(f"{'='*60}")
    
    aug_counts = Counter(s['augmentation'] for s in all_augmented)
    for aug, count in sorted(aug_counts.items()):
        print(f"  {aug}: {count}")
    
    print(f"\n✓ Total augmented VC: {len(all_augmented)}")
    print(f"✓ Original VC: {len(vc_samples)}")
    print(f"✓ Failed: {failed}")
    print(f"✓ Grand total: {len(vc_samples) + len(all_augmented)}")

if __name__ == "__main__":
    main()
