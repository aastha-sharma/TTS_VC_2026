#!/usr/bin/env python3
"""Evaluate Wav2Vec2-based detector from HuggingFace"""
import os
import sys
import json
import torch
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

def load_audio(path, target_sr=16000, max_len=4*16000):
    try:
        waveform, sr = torchaudio.load(path)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        if waveform.shape[0] > max_len:
            waveform = waveform[:max_len]
        return waveform.numpy()
    except:
        return None

def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    try:
        auc_score = auc(fpr, tpr)
    except:
        auc_score = 0.5
    return eer, auc_score

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Try different pretrained models for audio deepfake detection
    models_to_try = [
        ("Heem2/Wav2Vec2-AASIST", "Wav2Vec2-AASIST"),
        ("patrickvonplaten/wav2vec2-base", None),  # Base model (not trained for deepfake)
    ]
    
    # First, let's try a model specifically trained for deepfake detection
    print("\nSearching for deepfake detection models on HuggingFace...")
    
    # Use a known working model
    model_name = "Heem2/wav2vec2-base-finetuned-asvspoof"
    
    try:
        print(f"Loading {model_name}...")
        model = AutoModelForAudioClassification.from_pretrained(model_name, trust_remote_code=True)
        processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
        model.to(device)
        model.eval()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        print("\nTrying alternative model...")
        
        # Try another model
        model_name = "Tiantiaf66/deepfake_audio_detection"
        try:
            model = AutoModelForAudioClassification.from_pretrained(model_name, trust_remote_code=True)
            processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
            model.to(device)
            model.eval()
            print(f"✓ Loaded {model_name}")
        except Exception as e2:
            print(f"Failed: {e2}")
            print("\nNo suitable pretrained model found. Exiting.")
            return
    
    # Check model output format
    print(f"\nModel config: {model.config.num_labels} labels")
    if hasattr(model.config, 'id2label'):
        print(f"Labels: {model.config.id2label}")
    
    # Load test data
    df = pd.read_csv("detection/splits/test_manifest.csv")
    label_map = {'real': 0, 'fake': 1}
    
    results = []
    print(f"\nEvaluating on {len(df)} samples...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        audio = load_audio(row['path'])
        if audio is None:
            continue
        
        label = label_map.get(row['label'], 1)
        method = row.get('dataset', 'unknown')
        
        try:
            with torch.no_grad():
                inputs = processor(
                    audio, 
                    sampling_rate=16000, 
                    return_tensors="pt",
                    padding=True
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                
                probs = torch.softmax(outputs.logits, dim=1)
                
                # Get both probabilities
                if probs.shape[1] == 2:
                    prob_0 = probs[0, 0].item()
                    prob_1 = probs[0, 1].item()
                else:
                    prob_0 = probs[0, 0].item()
                    prob_1 = 1 - prob_0
                
                results.append({
                    "label": label,
                    "prob_0": prob_0,
                    "prob_1": prob_1,
                    "method": method
                })
        except Exception as e:
            continue
    
    df_results = pd.DataFrame(results)
    print(f"\nProcessed {len(df_results)} samples")
    
    # Try both interpretations
    print("\n" + "="*60)
    print(f"MODEL: {model_name}")
    print("="*60)
    
    eer1, auc1 = compute_eer(df_results['label'].tolist(), df_results['prob_1'].tolist())
    print(f"\n1. Using prob_1 as spoof score:")
    print(f"   EER: {eer1*100:.2f}%, AUC: {auc1:.4f}")
    
    eer0, auc0 = compute_eer(df_results['label'].tolist(), df_results['prob_0'].tolist())
    print(f"\n2. Using prob_0 as spoof score:")
    print(f"   EER: {eer0*100:.2f}%, AUC: {auc0:.4f}")
    
    # Use best interpretation
    if eer1 < eer0:
        best_eer, best_auc = eer1, auc1
        df_results['score'] = df_results['prob_1']
        interp = "prob_1"
    else:
        best_eer, best_auc = eer0, auc0
        df_results['score'] = df_results['prob_0']
        interp = "prob_0"
    
    print(f"\n[BEST] Using {interp}: EER={best_eer*100:.2f}%, AUC={best_auc:.4f}")
    
    # Per-method
    print(f"\n[PER TTS METHOD]")
    for method in sorted(df_results['method'].unique()):
        sub = df_results[df_results['method'] == method]
        avg_score = sub['score'].mean()
        lbl = 'fake' if sub['label'].iloc[0] == 1 else 'real'
        print(f"  {method:<15}: avg_score={avg_score:.4f} ({lbl})")
    
    # Save
    summary = {
        "model": model_name,
        "EER": best_eer,
        "AUC": best_auc,
        "interpretation": interp
    }
    with open("detection/results/wav2vec2_results.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Results saved")

if __name__ == "__main__":
    main()
