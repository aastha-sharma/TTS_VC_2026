#!/usr/bin/env python3
"""Test FlashLabs Chroma audio generation"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf
import numpy as np

print("="*50)
print("Testing FlashLabs Chroma on RTX 4090")
print(f"CUDA: {torch.cuda.get_device_name(0)}")
print("="*50)

from transformers import AutoModelForCausalLM, AutoProcessor

model_id = "FlashLabs/Chroma-4B"

print("\nLoading FlashLabs Chroma-4B...")
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
print("✓ Model loaded!")

text = "Hello, this is a test of the FlashLabs Chroma text to speech system."
print(f"\nGenerating: '{text}'")

# Use their example voice prompt
speaker = "scarlett_johansson"
prompt_audio_path = f"models/FlashLabs-Chroma/example/prompt_audio/{speaker}.wav"
prompt_text_path = f"models/FlashLabs-Chroma/example/prompt_text/{speaker}.txt"

with open(prompt_text_path, "r") as f:
    prompt_text = f.read().strip()

print(f"Using voice: {speaker}")

# Chroma requires conversation format
system_prompt = "You are a helpful assistant that speaks clearly."
conversation = [[
    {
        "role": "system",
        "content": [{"type": "text", "text": system_prompt}],
    },
    {
        "role": "user",
        "content": [{"type": "text", "text": f"Please say the following: {text}"}],
    },
]]

# Process inputs with real voice prompt
inputs = processor(
    conversation,
    add_generation_prompt=True,
    tokenize=False,
    prompt_audio=[prompt_audio_path],
    prompt_text=[prompt_text]
)

# Move inputs to device with correct dtype
device = model.device
processed_inputs = {}
for k, v in inputs.items():
    if hasattr(v, 'to'):
        if v.dtype == torch.float32:
            v = v.to(torch.bfloat16)
        processed_inputs[k] = v.to(device)
    else:
        processed_inputs[k] = v

# Generate
print("Generating speech...")
output = model.generate(
    **processed_inputs, 
    max_new_tokens=500, 
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    use_cache=True
)

# Decode Audio
audio_values = model.codec_model.decode(output.permute(0, 2, 1)).audio_values
audio = audio_values[0].cpu().detach().float().numpy()

# Ensure audio is 1D
if audio.ndim > 1:
    audio = audio.squeeze()
    if audio.ndim > 1:
        audio = audio[0]

# Normalize
if np.abs(audio).max() > 1.0:
    audio = audio / np.abs(audio).max()

os.makedirs("outputs/chroma", exist_ok=True)
sf.write("outputs/chroma/test_output.wav", audio, 24000)

print(f"\n✓ Success!")
print(f"  Duration: {len(audio)/24000:.2f}s")
print(f"  Saved: outputs/chroma/test_output.wav")
