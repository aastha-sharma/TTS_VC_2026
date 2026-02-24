#!/usr/bin/env python3
"""Test VibeVoice Realtime audio generation"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
sys.path.insert(0, "models/VibeVoice")

import torch
import soundfile as sf

print("="*50)
print("Testing VibeVoice-Realtime on RTX 4090")
print(f"CUDA: {torch.cuda.get_device_name(0)}")
print("="*50)

# Change to VibeVoice directory
os.chdir("models/VibeVoice")

# Run their inference script directly
text = "Hello, this is a test of the Microsoft VibeVoice text to speech system."

# Create a temp text file
with open("temp_test.txt", "w") as f:
    f.write(f"[Carter]: {text}\n")

print(f"\nGenerating: '{text}'")
print("Using VibeVoice-Realtime-0.5B model...")

# Run inference
import subprocess
result = subprocess.run([
    "python", "demo/realtime_model_inference_from_file.py",
    "--model_path", "microsoft/VibeVoice-Realtime-0.5B",
    "--txt_path", "temp_test.txt",
    "--speaker_name", "Carter",
    "--output_dir", "../../outputs/vibevoice"
], capture_output=True, text=True)

print(result.stdout)
if result.stderr:
    print("Errors:", result.stderr)

# Cleanup
os.remove("temp_test.txt")
os.chdir("/home/sharma/TTS_Dataset_2026")

print("\n✓ Check outputs/vibevoice/ for generated audio")
