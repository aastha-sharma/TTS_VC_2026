#!/usr/bin/env python3
"""Create CSV manifest from test.json only"""
import json
import pandas as pd
import os

base_dir = os.getcwd()

with open("detection/splits/test.json", 'r') as f:
    test = json.load(f)

samples = []
for s in test:
    path = s['path']
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    
    samples.append({
        "path": path,
        "label": s['label'],
        "dataset": s.get('method', 'unknown'),
        "split": "test",
        "augmentation": s.get('augmentation', 'none'),
    })

df = pd.DataFrame(samples)
df.to_csv("detection/splits/test_manifest.csv", index=False)

print(f"✓ Created test_manifest.csv with {len(df)} samples")
print(f"\nBy label:\n{df['label'].value_counts()}")
print(f"\nBy TTS method:\n{df['dataset'].value_counts()}")
