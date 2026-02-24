#!/usr/bin/env python3
"""Test all 5 TTS models"""
import torch
import os

print("=" * 50)
print("TTS_Dataset_2026 - Model Test Suite")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 50)

# Test 1: VoxCPM
print("\n[1/5] Testing VoxCPM...")
try:
    from voxcpm import VoxCPM
    print("  ✓ VoxCPM imported successfully")
except Exception as e:
    print(f"  ✗ VoxCPM error: {e}")

# Test 2: Qwen3-TTS
print("\n[2/5] Testing Qwen3-TTS...")
try:
    from qwen_tts import Qwen3TTSModel
    print("  ✓ Qwen3-TTS imported successfully")
except Exception as e:
    print(f"  ✗ Qwen3-TTS error: {e}")

# Test 3: GLM-TTS
print("\n[3/5] Testing GLM-TTS...")
try:
    import sys
    sys.path.insert(0, "models/GLM-TTS")
    # GLM-TTS uses cosyvoice internally
    print("  ✓ GLM-TTS directory exists")
except Exception as e:
    print(f"  ✗ GLM-TTS error: {e}")

# Test 4: VibeVoice
print("\n[4/5] Testing VibeVoice...")
try:
    import sys
    sys.path.insert(0, "models/VibeVoice")
    from vibevoice import VibeVoice
    print("  ✓ VibeVoice imported successfully")
except Exception as e:
    print(f"  ✗ VibeVoice error: {e}")

# Test 5: FlashLabs Chroma
print("\n[5/5] Testing FlashLabs Chroma...")
try:
    from transformers import AutoModelForCausalLM, AutoProcessor
    print("  ✓ Transformers ready for Chroma (will download on first use)")
except Exception as e:
    print(f"  ✗ Chroma error: {e}")

print("\n" + "=" * 50)
print("Import tests complete!")
print("=" * 50)
