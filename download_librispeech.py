#!/usr/bin/env python3
"""Download LibriSpeech test-clean subset for real/bonafide samples"""
import os
import json
import random
import shutil
import tarfile
import urllib.request
from tqdm import tqdm

random.seed(42)

def download_librispeech():
    """Download LibriSpeech test-clean (346MB, ~2600 utterances)"""
    
    real_dir = "data/real_speech"
    os.makedirs(real_dir, exist_ok=True)
    
    # Check if already have samples
    existing = [f for f in os.listdir(real_dir) if f.endswith('.flac') or f.endswith('.wav')]
    if len(existing) >= 400:
        print(f"Already have {len(existing)} real samples")
        return real_dir
    
    # Download test-clean subset (smaller, ~346MB)
    url = "https://www.openslr.org/resources/12/test-clean.tar.gz"
    tar_path = "data/test-clean.tar.gz"
    
    if not os.path.exists(tar_path):
        print("Downloading LibriSpeech test-clean (346MB)...")
        
        def reporthook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            print(f"\rDownloading: {percent}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, tar_path, reporthook)
        print("\n✓ Download complete")
    
    # Extract
    print("Extracting...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall("data/")
    
    # Find all FLAC files
    libri_dir = "data/LibriSpeech/test-clean"
    all_flacs = []
    for root, dirs, files in os.walk(libri_dir):
        for f in files:
            if f.endswith('.flac'):
                all_flacs.append(os.path.join(root, f))
    
    print(f"Found {len(all_flacs)} audio files")
    
    # Select 600 samples (to roughly match fake sample distribution in splits)
    selected = random.sample(all_flacs, min(600, len(all_flacs)))
    
    print(f"Copying {len(selected)} samples...")
    for i, src in enumerate(tqdm(selected)):
        dst = os.path.join(real_dir, f"libri_{i:04d}.flac")
        shutil.copy(src, dst)
    
    # Cleanup
    print("Cleaning up...")
    if os.path.exists(tar_path):
        os.remove(tar_path)
    if os.path.exists("data/LibriSpeech"):
        shutil.rmtree("data/LibriSpeech")
    
    return real_dir

def create_real_metadata(real_dir):
    """Create metadata for real samples"""
    samples = []
    files = sorted([f for f in os.listdir(real_dir) if f.endswith('.flac') or f.endswith('.wav')])
    
    for i, fname in enumerate(files):
        samples.append({
            "method": "real",
            "language": "english", 
            "type": "bonafide",
            "index": i + 1,
            "text": "",
            "path": os.path.join(real_dir, fname),
            "sample_rate": 16000,  # LibriSpeech native rate
            "label": "real"
        })
    
    return samples

def update_splits(real_samples):
    """Add real samples to train/val/test splits"""
    
    random.shuffle(real_samples)
    n = len(real_samples)
    
    # 70/15/15 split
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    real_train = real_samples[:train_end]
    real_val = real_samples[train_end:val_end]
    real_test = real_samples[val_end:]
    
    # Assign splits
    for s in real_train:
        s['split'] = 'train'
    for s in real_val:
        s['split'] = 'val'
    for s in real_test:
        s['split'] = 'test'
    
    # Load existing splits
    with open("detection/splits/train.json", 'r') as f:
        train = json.load(f)
    with open("detection/splits/val.json", 'r') as f:
        val = json.load(f)
    with open("detection/splits/test.json", 'r') as f:
        test = json.load(f)
    
    # Add real samples
    train.extend(real_train)
    val.extend(real_val)
    test.extend(real_test)
    
    # Shuffle
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    
    # Save
    with open("detection/splits/train.json", 'w') as f:
        json.dump(train, f, indent=2)
    with open("detection/splits/val.json", 'w') as f:
        json.dump(val, f, indent=2)
    with open("detection/splits/test.json", 'w') as f:
        json.dump(test, f, indent=2)
    
    # Save real metadata
    with open("metadata/real_samples.json", 'w') as f:
        json.dump(real_samples, f, indent=2)
    
    return len(real_train), len(real_val), len(real_test)

def main():
    print("="*60)
    print("Downloading Real Speech (LibriSpeech)")
    print("="*60)
    
    # Download
    real_dir = download_librispeech()
    
    # Create metadata
    real_samples = create_real_metadata(real_dir)
    print(f"\n✓ {len(real_samples)} real samples ready")
    
    # Update splits
    n_train, n_val, n_test = update_splits(real_samples)
    
    # Print summary
    print("\n" + "="*60)
    print("UPDATED SPLIT SUMMARY")
    print("="*60)
    
    with open("detection/splits/train.json", 'r') as f:
        train = json.load(f)
    with open("detection/splits/val.json", 'r') as f:
        val = json.load(f)
    with open("detection/splits/test.json", 'r') as f:
        test = json.load(f)
    
    def count_labels(samples):
        real = sum(1 for s in samples if s.get('label') == 'real')
        fake = sum(1 for s in samples if s.get('label') == 'fake')
        return real, fake
    
    r, f = count_labels(train)
    print(f"Train: {len(train):,} total ({r} real, {f:,} fake)")
    
    r, f = count_labels(val)
    print(f"Val:   {len(val):,} total ({r} real, {f:,} fake)")
    
    r, f = count_labels(test)
    print(f"Test:  {len(test):,} total ({r} real, {f:,} fake)")
    
    print(f"\n✓ Ready for detector evaluation!")

if __name__ == "__main__":
    main()
