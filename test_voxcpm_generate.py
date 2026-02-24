#!/usr/bin/env python3
"""Test VoxCPM audio generation"""
import os
# Disable torch dynamo to avoid einops compatibility issues
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf

print("="*50)
print("Testing VoxCPM Generation on RTX 4090")
print(f"CUDA: {torch.cuda.get_device_name(0)}")
print("="*50)

# Disable torch compile
torch._dynamo.config.suppress_errors = True

from voxcpm import VoxCPM

# Load model
print("\nLoading VoxCPM model...")
model = VoxCPM.from_pretrained("openbmb/VoxCPM1.5")

# Generate test audio
text = "Hello, this is a test of the VoxCPM text to speech system."
print(f"\nGenerating: '{text}'")

wav = model.generate(text=text)

# Save output
os.makedirs("outputs/voxcpm", exist_ok=True)
output_path = "outputs/voxcpm/test_output.wav"
sf.write(output_path, wav, model.tts_model.sample_rate)

print(f"\n✓ Success!")
print(f"  Saved: {output_path}")
print(f"  Duration: {len(wav)/model.tts_model.sample_rate:.2f}s")
print(f"  Sample rate: {model.tts_model.sample_rate} Hz")
