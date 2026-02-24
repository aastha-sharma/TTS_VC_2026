#!/usr/bin/env python3
"""Generate comprehensive dataset summary"""
import json
from collections import defaultdict

def load_splits():
    with open("detection/splits/train.json", 'r') as f:
        train = json.load(f)
    with open("detection/splits/val.json", 'r') as f:
        val = json.load(f)
    with open("detection/splits/test.json", 'r') as f:
        test = json.load(f)
    return train, val, test

def main():
    train, val, test = load_splits()
    all_samples = train + val + test
    
    print("="*80)
    print("TTS_Dataset_2026 - COMPREHENSIVE SUMMARY")
    print("="*80)
    
    # ============ TTS METHODS ============
    print("\n" + "="*80)
    print("1. TTS GENERATION METHODS (Fake Samples)")
    print("="*80)
    print(f"{'Method':<15} {'Language':<10} {'Fixed':<8} {'Random':<8} {'Total':<8}")
    print("-"*50)
    
    # Count original samples by method (no augmentation)
    method_counts = defaultdict(lambda: defaultdict(lambda: {"fixed": 0, "random": 0}))
    for s in all_samples:
        if s.get('label') == 'fake' and 'augmentation' not in s:
            method_counts[s['method']][s['language']][s['type']] += 1
    
    total_original = 0
    for method in sorted(method_counts.keys()):
        for lang in sorted(method_counts[method].keys()):
            fixed = method_counts[method][lang].get('fixed', 0)
            random = method_counts[method][lang].get('random', 0)
            total = fixed + random
            total_original += total
            print(f"{method:<15} {lang:<10} {fixed:<8} {random:<8} {total:<8}")
    
    print("-"*50)
    print(f"{'TOTAL ORIGINAL':<26} {'':<16} {total_original:<8}")
    
    # ============ POST-PROCESSING ============
    print("\n" + "="*80)
    print("2. POST-PROCESSING AUGMENTATIONS")
    print("="*80)
    print(f"{'Augmentation':<20} {'Type':<15} {'Count':<10}")
    print("-"*50)
    
    aug_counts = defaultdict(int)
    aug_types = {
        "mp3_64k": "Codec",
        "aac_128k": "Codec",
        "noise_white_10db": "Noise",
        "noise_white_20db": "Noise",
        "noise_babble_15db": "Noise",
        "resample_8k": "Resample",
        "resample_16k": "Resample",
        "volume_norm": "Normalize",
        "speed_fast": "Speed (+10%)",
        "speed_slow": "Speed (-10%)",
    }
    
    for s in all_samples:
        if 'augmentation' in s:
            aug_counts[s['augmentation']] += 1
    
    total_augmented = 0
    for aug in sorted(aug_counts.keys()):
        aug_type = aug_types.get(aug, "Unknown")
        count = aug_counts[aug]
        total_augmented += count
        print(f"{aug:<20} {aug_type:<15} {count:<10}")
    
    print("-"*50)
    print(f"{'TOTAL AUGMENTED':<36} {total_augmented:<10}")
    
    # ============ REAL SAMPLES ============
    print("\n" + "="*80)
    print("3. REAL SAMPLES (Bonafide)")
    print("="*80)
    
    real_count = sum(1 for s in all_samples if s.get('label') == 'real')
    print(f"Source: LibriSpeech test-clean")
    print(f"Total real samples: {real_count}")
    
    # ============ SPLIT DISTRIBUTION ============
    print("\n" + "="*80)
    print("4. TRAIN / VAL / TEST SPLIT DISTRIBUTION")
    print("="*80)
    
    def analyze_split(samples, name):
        real = sum(1 for s in samples if s.get('label') == 'real')
        fake_orig = sum(1 for s in samples if s.get('label') == 'fake' and 'augmentation' not in s)
        fake_aug = sum(1 for s in samples if s.get('label') == 'fake' and 'augmentation' in s)
        return {
            "name": name,
            "total": len(samples),
            "real": real,
            "fake_original": fake_orig,
            "fake_augmented": fake_aug,
            "fake_total": fake_orig + fake_aug
        }
    
    train_stats = analyze_split(train, "Train")
    val_stats = analyze_split(val, "Val")
    test_stats = analyze_split(test, "Test")
    
    print(f"{'Split':<8} {'Total':>10} {'Real':>10} {'Fake(Orig)':>12} {'Fake(Aug)':>12} {'Fake(Total)':>12}")
    print("-"*70)
    for stats in [train_stats, val_stats, test_stats]:
        print(f"{stats['name']:<8} {stats['total']:>10,} {stats['real']:>10} {stats['fake_original']:>12} {stats['fake_augmented']:>12} {stats['fake_total']:>12,}")
    
    print("-"*70)
    total = train_stats['total'] + val_stats['total'] + test_stats['total']
    total_real = train_stats['real'] + val_stats['real'] + test_stats['real']
    total_fake = train_stats['fake_total'] + val_stats['fake_total'] + test_stats['fake_total']
    print(f"{'TOTAL':<8} {total:>10,} {total_real:>10} {'':<12} {'':<12} {total_fake:>12,}")
    
    # ============ BY METHOD IN TEST SET ============
    print("\n" + "="*80)
    print("5. TEST SET BREAKDOWN BY TTS METHOD (Original Only)")
    print("="*80)
    
    test_by_method = defaultdict(int)
    for s in test:
        if s.get('label') == 'fake' and 'augmentation' not in s:
            test_by_method[s['method']] += 1
    
    print(f"{'Method':<15} {'Samples':<10}")
    print("-"*25)
    for method, count in sorted(test_by_method.items()):
        print(f"{method:<15} {count:<10}")
    
    # ============ GRAND SUMMARY ============
    print("\n" + "="*80)
    print("6. GRAND SUMMARY")
    print("="*80)
    print(f"""
    ┌─────────────────────────────────────────────────────┐
    │  TTS_Dataset_2026 for Interspeech 2026              │
    ├─────────────────────────────────────────────────────┤
    │  TTS Methods:           5 (VoxCPM, Qwen3, VibeVoice,│
    │                            GLM-TTS, Chroma)         │
    │  Languages:             2 (English, Spanish)        │
    │  Original Fake Samples: {total_original:,}                        │
    │  Augmented Samples:     {total_augmented:,}                      │
    │  Real Samples:          {real_count}                          │
    │  ───────────────────────────────────────────────────│
    │  TOTAL SAMPLES:         {total:,}                      │
    │  ───────────────────────────────────────────────────│
    │  Train:                 {train_stats['total']:,}                       │
    │  Validation:            {val_stats['total']:,}                        │
    │  Test:                  {test_stats['total']:,}                        │
    └─────────────────────────────────────────────────────┘
    """)

if __name__ == "__main__":
    main()
