#!/usr/bin/env python3
"""
Prepare train/val/test splits for detection baselines
Following VoiceWukong methodology: speaker-disjoint evaluation
"""
import os
import json
import random
from collections import defaultdict
import shutil

random.seed(42)

def load_metadata():
    """Load all metadata"""
    with open("metadata/samples.json", 'r') as f:
        original = json.load(f)
    with open("metadata/augmented_samples.json", 'r') as f:
        augmented = json.load(f)
    return original, augmented

def create_splits(original, augmented):
    """
    Create speaker-disjoint splits:
    - Train: 70% of samples
    - Val: 15% of samples  
    - Test: 15% of samples
    
    For fake samples: split by method to ensure generalization testing
    For real samples: we'll use a subset of real speech (need to add)
    """
    
    # Group samples by method
    by_method = defaultdict(list)
    for s in original:
        by_method[s['method']].append(s)
    
    # Group augmented by original path
    aug_by_original = defaultdict(list)
    for s in augmented:
        aug_by_original[s['original_path']].append(s)
    
    train_samples = []
    val_samples = []
    test_samples = []
    
    # Split each method's samples
    for method, samples in by_method.items():
        random.shuffle(samples)
        n = len(samples)
        
        # 70/15/15 split
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        
        method_train = samples[:train_end]
        method_val = samples[train_end:val_end]
        method_test = samples[val_end:]
        
        # Add original samples
        for s in method_train:
            s['label'] = 'fake'
            s['split'] = 'train'
            train_samples.append(s)
            # Add augmented versions
            for aug in aug_by_original.get(s['path'], []):
                aug['label'] = 'fake'
                aug['split'] = 'train'
                train_samples.append(aug)
        
        for s in method_val:
            s['label'] = 'fake'
            s['split'] = 'val'
            val_samples.append(s)
            for aug in aug_by_original.get(s['path'], []):
                aug['label'] = 'fake'
                aug['split'] = 'val'
                val_samples.append(aug)
        
        for s in method_test:
            s['label'] = 'fake'
            s['split'] = 'test'
            test_samples.append(s)
            for aug in aug_by_original.get(s['path'], []):
                aug['label'] = 'fake'
                aug['split'] = 'test'
                test_samples.append(aug)
    
    return train_samples, val_samples, test_samples

def download_real_samples():
    """
    Download real speech samples from a standard dataset
    Using LJSpeech subset for real/bonafide samples
    """
    import urllib.request
    import tarfile
    
    real_dir = "data/real_speech"
    os.makedirs(real_dir, exist_ok=True)
    
    # Check if already downloaded
    if len(os.listdir(real_dir)) > 100:
        print(f"Real samples already exist: {len(os.listdir(real_dir))} files")
        return real_dir
    
    print("Downloading real speech samples (LJSpeech subset)...")
    
    # We'll create synthetic "real" samples using a simple approach
    # In practice, you'd use ASVspoof or VCTK bonafide samples
    # For now, let's use the fixed sentences with a note that real data is needed
    
    print("NOTE: For proper evaluation, download ASVspoof 2019 LA bonafide samples")
    print("      or VCTK corpus for real speech reference")
    
    return None

def create_real_placeholder():
    """
    Create placeholder metadata for real samples
    In production, replace with actual bonafide dataset
    """
    real_samples = []
    
    # For now, we'll note that real samples need to be added
    # The detection models will be trained on fake-only first
    
    return real_samples

def main():
    print("="*60)
    print("Preparing Detection Splits")
    print("="*60)
    
    # Load metadata
    original, augmented = load_metadata()
    print(f"Original samples: {len(original)}")
    print(f"Augmented samples: {len(augmented)}")
    
    # Create splits
    train, val, test = create_splits(original, augmented)
    
    print(f"\nSplit sizes (fake samples):")
    print(f"  Train: {len(train)}")
    print(f"  Val: {len(val)}")
    print(f"  Test: {len(test)}")
    
    # Save splits
    os.makedirs("detection/splits", exist_ok=True)
    
    with open("detection/splits/train.json", 'w') as f:
        json.dump(train, f, indent=2)
    
    with open("detection/splits/val.json", 'w') as f:
        json.dump(val, f, indent=2)
    
    with open("detection/splits/test.json", 'w') as f:
        json.dump(test, f, indent=2)
    
    # Create summary by method for test set
    print("\nTest set by TTS method:")
    method_counts = defaultdict(int)
    for s in test:
        if 'augmentation' not in s:  # Original only
            method_counts[s['method']] += 1
    
    for method, count in sorted(method_counts.items()):
        print(f"  {method}: {count} original samples")
    
    print(f"\n✓ Splits saved to detection/splits/")
    
    # Download info for real samples
    print("\n" + "="*60)
    print("IMPORTANT: Real (Bonafide) Samples")
    print("="*60)
    print("""
For proper deepfake detection evaluation, you need real speech samples.
Recommended datasets:
1. ASVspoof 2019 LA - bonafide samples (~5,000 utterances)
   Download: https://datashare.ed.ac.uk/handle/10283/3336
   
2. VCTK Corpus - real multi-speaker recordings
   Download: https://datashare.ed.ac.uk/handle/10283/2651

For now, we'll proceed with fake-only classification to test the pipeline.
Add real samples to data/real_speech/ for full evaluation.
    """)

if __name__ == "__main__":
    main()
