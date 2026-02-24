#!/usr/bin/env python3
"""Create comprehensive manifest for TTS + VC evaluation"""
import os
import json
import csv
import random

random.seed(42)
BASE = "/home/sharma/TTS_Dataset_2026"

rows = []

# --- 1. Real speech samples (label=real) ---
# English real
real_en = sorted([f for f in os.listdir(f"{BASE}/data/real_speech") if f.endswith(('.flac', '.wav'))])
for f in real_en:
    rows.append({
        "path": f"{BASE}/data/real_speech/{f}",
        "label": "real", "dataset": "librispeech", "split": "test",
        "augmentation": "original", "type": "real", "language": "english"
    })

# Spanish real
real_es_dir = f"{BASE}/data/real_speech_spanish"
if os.path.exists(real_es_dir):
    real_es = sorted([f for f in os.listdir(real_es_dir) if f.endswith(('.flac', '.wav'))])
    for f in real_es:
        rows.append({
            "path": f"{real_es_dir}/{f}",
            "label": "real", "dataset": "voxpopuli", "split": "test",
            "augmentation": "original", "type": "real", "language": "spanish"
        })

# --- 2. TTS samples (label=fake) ---
for lang in ["english", "spanish"]:
    gen_dir = f"{BASE}/generated/{lang}"
    if not os.path.exists(gen_dir):
        continue
    for method in os.listdir(gen_dir):
        method_dir = f"{gen_dir}/{method}"
        if method in ["seed_vc", "openvoice_v2", "rvc_v2"]:
            continue  # VC handled separately
        if not os.path.isdir(method_dir):
            continue
        # Collect all wav files (fixed/, random/, or flat)
        for root, dirs, files in os.walk(method_dir):
            for f in files:
                if f.endswith('.wav'):
                    rows.append({
                        "path": os.path.join(root, f),
                        "label": "fake", "dataset": method, "split": "test",
                        "augmentation": "original", "type": "tts", "language": lang
                    })

# --- 3. VC samples (label=fake) ---
for lang in ["english", "spanish"]:
    for method in ["seed_vc", "openvoice_v2", "rvc_v2"]:
        vc_dir = f"{BASE}/generated/{lang}/{method}"
        if not os.path.exists(vc_dir):
            continue
        files = sorted([f for f in os.listdir(vc_dir) if f.endswith(('.wav', '.flac'))])
        for f in files:
            rows.append({
                "path": f"{vc_dir}/{f}",
                "label": "fake", "dataset": method, "split": "test",
                "augmentation": "original", "type": "vc", "language": lang
            })

# --- 4. Augmented TTS (from augmented/) ---
aug_tts_dir = f"{BASE}/augmented"
if os.path.exists(aug_tts_dir):
    for lang in os.listdir(aug_tts_dir):
        lang_dir = f"{aug_tts_dir}/{lang}"
        if not os.path.isdir(lang_dir):
            continue
        for method in os.listdir(lang_dir):
            method_dir = f"{lang_dir}/{method}"
            if not os.path.isdir(method_dir):
                continue
            for root, dirs, files in os.walk(method_dir):
                for f in files:
                    if f.endswith('.wav'):
                        # Extract augmentation from path
                        rel = os.path.relpath(root, method_dir)
                        parts = rel.split("/")
                        aug = parts[-1] if parts else "unknown"
                        rows.append({
                            "path": os.path.join(root, f),
                            "label": "fake", "dataset": method, "split": "test",
                            "augmentation": aug, "type": "tts_aug", "language": lang
                        })

# --- 5. Augmented VC (from augmented_vc/) ---
aug_vc_dir = f"{BASE}/augmented_vc"
if os.path.exists(aug_vc_dir):
    for lang in os.listdir(aug_vc_dir):
        lang_dir = f"{aug_vc_dir}/{lang}"
        if not os.path.isdir(lang_dir):
            continue
        for method in os.listdir(lang_dir):
            method_dir = f"{lang_dir}/{method}"
            if not os.path.isdir(method_dir):
                continue
            for aug in os.listdir(method_dir):
                aug_dir = f"{method_dir}/{aug}"
                if not os.path.isdir(aug_dir):
                    continue
                for f in os.listdir(aug_dir):
                    if f.endswith('.wav'):
                        rows.append({
                            "path": f"{aug_dir}/{f}",
                            "label": "fake", "dataset": method, "split": "test",
                            "augmentation": aug, "type": "vc_aug", "language": lang
                        })

# Save
out_path = f"{BASE}/detection/splits/full_manifest.csv"
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=["path","label","dataset","split","augmentation","type","language"])
    w.writeheader()
    w.writerows(rows)

# Summary
from collections import Counter
print(f"Total samples: {len(rows)}")
print(f"\nBy type:")
for t, c in sorted(Counter(r['type'] for r in rows).items()):
    print(f"  {t}: {c}")
print(f"\nBy dataset:")
for d, c in sorted(Counter(r['dataset'] for r in rows).items()):
    print(f"  {d}: {c}")
print(f"\nBy label:")
for l, c in sorted(Counter(r['label'] for r in rows).items()):
    print(f"  {l}: {c}")
print(f"\nBy language:")
for l, c in sorted(Counter(r['language'] for r in rows).items()):
    print(f"  {l}: {c}")
print(f"\nOriginal only (no augmentation):")
orig = [r for r in rows if r['augmentation'] == 'original']
for d, c in sorted(Counter(r['dataset'] for r in orig).items()):
    print(f"  {d}: {c}")
print(f"  Total original: {len(orig)}")

print(f"\n✓ Saved to {out_path}")
