#!/usr/bin/env python3
"""Merge all metadata files into one comprehensive samples.json"""
import os
import json
from glob import glob

def main():
    print("="*50)
    print("Merging Metadata Files")
    print("="*50)
    
    all_samples = []
    
    # Find all metadata JSON files
    metadata_files = glob("metadata/*_samples.json") + glob("metadata/samples_partial.json")
    
    for filepath in metadata_files:
        print(f"Loading: {filepath}")
        with open(filepath, 'r') as f:
            samples = json.load(f)
            print(f"  → {len(samples)} samples")
            all_samples.extend(samples)
    
    # Remove duplicates based on path
    seen_paths = set()
    unique_samples = []
    for s in all_samples:
        if s['path'] not in seen_paths:
            seen_paths.add(s['path'])
            unique_samples.append(s)
    
    # Sort by method, language, type, index
    unique_samples.sort(key=lambda x: (x['method'], x['language'], x['type'], x['index']))
    
    # Save merged metadata
    output_path = "metadata/samples.json"
    with open(output_path, 'w') as f:
        json.dump(unique_samples, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "="*50)
    print("MERGED METADATA SUMMARY")
    print("="*50)
    
    # Count by method
    methods = {}
    languages = {}
    for s in unique_samples:
        method = s['method']
        lang = s['language']
        methods[method] = methods.get(method, 0) + 1
        languages[lang] = languages.get(lang, 0) + 1
    
    print("\nBy Method:")
    for m, count in sorted(methods.items()):
        print(f"  {m}: {count}")
    
    print("\nBy Language:")
    for l, count in sorted(languages.items()):
        print(f"  {l}: {count}")
    
    print(f"\n✓ Total: {len(unique_samples)} samples")
    print(f"✓ Saved to: {output_path}")

if __name__ == "__main__":
    main()
