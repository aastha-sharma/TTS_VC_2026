#!/usr/bin/env python3
"""Test Qwen3-TTS audio generation"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf

print("="*50)
print("Testing Qwen3-TTS Generation on RTX 4090")
print(f"CUDA: {torch.cuda.get_device_name(0)}")
print("="*50)

from qwen_tts import Qwen3TTSModel

# Load CustomVoice model (has built-in speakers, no ref audio needed)
print("\nLoading Qwen3-TTS CustomVoice model...")
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

# Check available speakers
print(f"Available speakers: {model.get_supported_speakers()}")
print(f"Supported languages: {model.get_supported_languages()}")

# Test English
text_en = "Hello, this is a test of the Qwen3 text to speech system."
print(f"\nGenerating English: '{text_en}'")

wavs, sr = model.generate_custom_voice(
    text=text_en,
    language="English",
    speaker="Ryan",  # English male speaker
)

os.makedirs("outputs/qwen3_tts", exist_ok=True)
sf.write("outputs/qwen3_tts/test_english.wav", wavs[0], sr)
print(f"✓ English saved: outputs/qwen3_tts/test_english.wav ({len(wavs[0])/sr:.2f}s)")

# Test Spanish
text_es = "Hola, esta es una prueba del sistema de sintesis de voz."
print(f"\nGenerating Spanish: '{text_es}'")

wavs, sr = model.generate_custom_voice(
    text=text_es,
    language="Spanish",
    speaker="Ryan",  # Use same speaker for cross-lingual
)

sf.write("outputs/qwen3_tts/test_spanish.wav", wavs[0], sr)
print(f"✓ Spanish saved: outputs/qwen3_tts/test_spanish.wav ({len(wavs[0])/sr:.2f}s)")

print("\n✓ Qwen3-TTS working for both English and Spanish!")
