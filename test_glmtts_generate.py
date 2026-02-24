#!/usr/bin/env python3
"""Test GLM-TTS audio generation"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
sys.path.insert(0, "models/GLM-TTS")

import torch
import soundfile as sf

print("="*50)
print("Testing GLM-TTS Generation on RTX 4090")
print(f"CUDA: {torch.cuda.get_device_name(0)}")
print("="*50)

os.chdir("models/GLM-TTS")

# Import GLM-TTS modules
from utils.tts_model_util import load_all_models
from utils.audio import save_wav

print("\nLoading GLM-TTS models...")
ckpt_path = "ckpt"
models = load_all_models(ckpt_path, device="cuda")

frontend = models["frontend"]
llm_model = models["llm"]
flow_model = models["flow"]
vocoder = models["vocoder"]

# Test generation
text = "Hello, this is a test of the GLM TTS text to speech system."
print(f"\nGenerating: '{text}'")

# Use the inference function
from glmtts_inference import generate_tts

wav, sr = generate_tts(
    text=text,
    models=models,
    prompt_wav=None,  # No reference audio
)

os.chdir("/home/sharma/TTS_Dataset_2026")
os.makedirs("outputs/glm_tts", exist_ok=True)
sf.write("outputs/glm_tts/test_output.wav", wav, sr)

print(f"\n✓ Success!")
print(f"  Saved: outputs/glm_tts/test_output.wav")
print(f"  Duration: {len(wav)/sr:.2f}s")
