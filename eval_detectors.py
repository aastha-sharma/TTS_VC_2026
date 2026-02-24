#!/usr/bin/env python3
"""
Evaluate 4 baseline detectors on TTS_Dataset_2026:
1. AASIST2 (local pretrained weights)
2. Wav2Vec2-AASIST (Bisher/wav2vec2_ASV_deepfake_audio_detection)
3. Wav2Vec2-DF (MelodyMachine/Deepfake-audio-detection-V2)
4. RawNet2 (ASVspoof 2021 baseline)

"""
import os
import sys
import json
import urllib.request
import zipfile

import torch
import torch.nn as nn
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc, accuracy_score

sys.path.insert(0, "detection/models/aasist")


# -----------------------
# Audio + metrics helpers
# -----------------------
def load_audio(path, target_sr=16000, max_len=64600):
    """Load and preprocess audio"""
    try:
        waveform, sr = torchaudio.load(path)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        if waveform.shape[0] > max_len:
            waveform = waveform[:max_len]
        elif waveform.shape[0] < max_len:
            waveform = torch.nn.functional.pad(waveform, (0, max_len - waveform.shape[0]))
        return waveform
    except Exception:
        return None


def compute_metrics(labels, scores):
    """Compute EER, AUC - NO score manipulation"""
    if len(set(labels)) < 2:
        return {"EER": 1.0, "AUC": 0.5, "Accuracy": 0.0, "Threshold": 0.5}

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    threshold = thresholds[eer_idx]

    try:
        auc_score = auc(fpr, tpr)
    except Exception:
        auc_score = 0.5

    preds = [1 if s >= threshold else 0 for s in scores]
    acc = accuracy_score(labels, preds)

    return {
        "EER": float(eer),
        "AUC": float(auc_score),
        "Accuracy": float(acc),
        "Threshold": float(threshold),
    }


def evaluate_detector(name, model, inference_fn, df, device):
    """Evaluate a detector - NO score manipulation"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {name}")
    print(f"{'='*60}")

    label_map = {"real": 0, "fake": 1}
    results = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=name):
        audio = load_audio(row["path"])
        if audio is None:
            continue

        label = label_map.get(row["label"], 1)
        method = row.get("dataset", "unknown")

        try:
            spoof_score = inference_fn(model, audio, device)
            results.append({"label": label, "spoof_score": spoof_score, "method": method})
        except Exception:
            continue

    df_results = pd.DataFrame(results)
    labels = df_results["label"].tolist()
    scores = df_results["spoof_score"].tolist()
    metrics = compute_metrics(labels, scores)

    print(f"\nResults ({len(df_results)} samples):")
    print(f"  EER: {metrics['EER']*100:.2f}%")
    print(f"  AUC: {metrics['AUC']:.4f}")
    print(f"  Accuracy: {metrics['Accuracy']*100:.2f}%")

    # Per-method breakdown
    print(f"\n  Per TTS method (avg spoof score):")
    print(f"  {'Method':<15} {'Avg Score':>10} {'Label':>8} {'Expected':>20}")
    print(f"  {'-'*55}")
    for method in sorted(df_results["method"].unique()):
        sub = df_results[df_results["method"] == method]
        avg = sub["spoof_score"].mean()
        lbl = "FAKE" if sub["label"].iloc[0] == 1 else "REAL"
        expected = "HIGH (>0.5)" if lbl == "FAKE" else "LOW (<0.5)"
        status = "✓" if (lbl == "FAKE" and avg > 0.5) or (lbl == "REAL" and avg < 0.5) else "✗"
        print(f"  {method:<15} {avg:>10.4f} {lbl:>8} {expected:>20} {status}")

    return {
        "EER": metrics["EER"],
        "AUC": metrics["AUC"],
        "Accuracy": metrics["Accuracy"],
        "samples": len(df_results),
    }


# -----------------------
# AASIST2
# -----------------------
def load_aasist2(device):
    """Load AASIST model"""
    from models.AASIST import Model as AASIST

    model = AASIST(
        {
            "architecture": "AASIST",
            "nb_samp": 64600,
            "first_conv": 128,
            "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0],
        }
    )

    model.load_state_dict(
        torch.load("detection/models/aasist/models/weights/AASIST.pth", map_location=device)
    )
    model.to(device).eval()
    print("  Loaded AASIST pretrained on ASVspoof 2019 LA")
    return model


def inference_aasist2(model, audio, device):
    """AASIST inference - returns spoof probability"""
    with torch.no_grad():
        audio = audio.unsqueeze(0).to(device)
        _, output = model(audio)
        probs = torch.softmax(output, dim=1)
        return probs[0, 1].item()


# -----------------------
# Wav2Vec2-AASIST
# -----------------------
def load_wav2vec2_aasist(device):
    from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

    model_name = "Bisher/wav2vec2_ASV_deepfake_audio_detection"
    print(f"  Loading {model_name}...")
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    processor = AutoFeatureExtractor.from_pretrained(model_name)
    model.to(device).eval()
    print(f"  Labels: {model.config.id2label}")  # {0: 'fake', 1: 'real'}
    return (model, processor)


def inference_wav2vec2_aasist(model_info, audio, device):
    model, processor = model_info
    with torch.no_grad():
        audio_np = audio.numpy()[: 4 * 16000]
        inputs = processor(audio_np, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        return probs[0, 0].item()  # fake prob


# -----------------------
# Wav2Vec2-DF
# -----------------------
def load_wav2vec2_df(device):
    from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

    model_name = "MelodyMachine/Deepfake-audio-detection-V2"
    print(f"  Loading {model_name}...")
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    processor = AutoFeatureExtractor.from_pretrained(model_name)
    model.to(device).eval()
    print(f"  Labels: {model.config.id2label}")  # {0: 'fake', 1: 'real'}
    return (model, processor)


def inference_wav2vec2_df(model_info, audio, device):
    model, processor = model_info
    with torch.no_grad():
        audio_np = audio.numpy()[: 4 * 16000]
        inputs = processor(audio_np, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        return probs[0, 0].item()  # fake prob


# -----------------------
# RawNet2 (ASVspoof2021 DF compatible)
# -----------------------
class SincConv(nn.Module):
    """SincConv with checkpoint-compatible parameter names: low_hz, band_hz."""

    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1,
                 stride=1, padding=0, dilation=1, bias=False, groups=1,
                 min_low_hz=50, min_band_hz=50):
        super().__init__()
        if in_channels != 1:
            raise ValueError("SincConv only supports one input channel")

        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        low_hz = 30
        high_hz = self.sample_rate / 2 - (self.min_low_hz + self.min_band_hz)
        mel = np.linspace(self.to_mel(low_hz), self.to_mel(high_hz), out_channels + 1)
        hz = self.to_hz(mel)

        self.low_hz = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))
        self.band_hz = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))

        n_lin = torch.linspace(0, (self.kernel_size / 2) - 1, int((self.kernel_size / 2)))
        self.window_ = 0.54 - 0.46 * torch.cos(2 * np.pi * n_lin / self.kernel_size)
        n = (self.kernel_size - 1) / 2.0
        self.n_ = 2 * np.pi * torch.arange(-n, 0).view(1, -1) / self.sample_rate

    def forward(self, waveforms):
        self.n_ = self.n_.to(waveforms.device)
        self.window_ = self.window_.to(waveforms.device)

        low = self.min_low_hz + torch.abs(self.low_hz)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz),
                          self.min_low_hz, self.sample_rate / 2)
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)

        band_pass_left = ((torch.sin(f_times_t_high) - torch.sin(f_times_t_low)) / (self.n_ / 2)) * self.window_
        band_pass_center = 2 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])

        band_pass = torch.cat([band_pass_left, band_pass_center, band_pass_right], dim=1)
        band_pass = band_pass / (2 * band[:, None])
        filters = band_pass.view(self.out_channels, 1, self.kernel_size)

        return nn.functional.conv1d(waveforms, filters, stride=self.stride,
                                   padding=self.padding, dilation=self.dilation,
                                   bias=None, groups=1)


class Residual_block(nn.Module):
    """Residual block with conv_downsample name matching checkpoint."""

    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm1d(num_features=nb_filts[0])
        self.lrelu = nn.LeakyReLU(negative_slope=0.3)
        self.conv1 = nn.Conv1d(nb_filts[0], nb_filts[1], kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm1d(num_features=nb_filts[1])
        self.conv2 = nn.Conv1d(nb_filts[1], nb_filts[1], kernel_size=3, padding=1, stride=1)

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv1d(nb_filts[0], nb_filts[1], kernel_size=1, padding=0, stride=1)
        else:
            self.downsample = False

        self.mp = nn.MaxPool1d(3)

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.lrelu(out)
        else:
            out = x

        out = self.conv1(out)
        out = self.bn2(out)
        out = self.lrelu(out)
        out = self.conv2(out)

        if self.downsample:
            identity = self.conv_downsample(identity)

        out = out + identity
        out = self.mp(out)
        return out


class RawNet2(nn.Module):
    """ASVspoof2021 DF-compatible RawNet2 (matches checkpoint keys)."""

    def __init__(self, d_args):
        super().__init__()
        self.Sinc_conv = SincConv(
            out_channels=d_args["filts"][0],
            kernel_size=d_args["first_conv"],
            in_channels=1,
        )
        self.first_bn = nn.BatchNorm1d(num_features=d_args["filts"][0])
        self.selu = nn.SELU(inplace=True)

        # Wrap in nn.Sequential so keys are blockX.0.*
        self.block0 = nn.Sequential(Residual_block(nb_filts=d_args["filts"][1], first=True))
        self.block1 = nn.Sequential(Residual_block(nb_filts=d_args["filts"][1]))
        self.block2 = nn.Sequential(Residual_block(nb_filts=d_args["filts"][2]))

        filts345 = [d_args["filts"][2][1], d_args["filts"][2][1]]
        self.block3 = nn.Sequential(Residual_block(nb_filts=filts345))
        self.block4 = nn.Sequential(Residual_block(nb_filts=filts345))
        self.block5 = nn.Sequential(Residual_block(nb_filts=filts345))

        ch_small = d_args["filts"][1][1]
        ch_big = d_args["filts"][2][1]
        self.fc_attention0 = nn.Sequential(nn.Linear(ch_small, ch_small), nn.Sigmoid())
        self.fc_attention1 = nn.Sequential(nn.Linear(ch_small, ch_small), nn.Sigmoid())
        self.fc_attention2 = nn.Sequential(nn.Linear(ch_big, ch_big), nn.Sigmoid())
        self.fc_attention3 = nn.Sequential(nn.Linear(ch_big, ch_big), nn.Sigmoid())
        self.fc_attention4 = nn.Sequential(nn.Linear(ch_big, ch_big), nn.Sigmoid())
        self.fc_attention5 = nn.Sequential(nn.Linear(ch_big, ch_big), nn.Sigmoid())

        self.bn_before_gru = nn.BatchNorm1d(num_features=d_args["filts"][2][-1])
        self.gru = nn.GRU(
            input_size=d_args["filts"][2][-1],
            hidden_size=d_args["gru_node"],
            num_layers=d_args["nb_gru_layer"],
            batch_first=True,
        )
        self.fc1_gru = nn.Linear(d_args["gru_node"], d_args["nb_fc_node"])
        self.fc2_gru = nn.Linear(d_args["nb_fc_node"], d_args["nb_classes"], bias=True)

    @staticmethod
    def _fms(x, fc_attn):
        w = torch.mean(x, dim=2)
        w = fc_attn(w).unsqueeze(2)
        return x * w + x

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)  # [B, 1, T]

        x = torch.abs(self.Sinc_conv(x))
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.block0(x); x = self._fms(x, self.fc_attention0)
        x = self.block1(x); x = self._fms(x, self.fc_attention1)
        x = self.block2(x); x = self._fms(x, self.fc_attention2)
        x = self.block3(x); x = self._fms(x, self.fc_attention3)
        x = self.block4(x); x = self._fms(x, self.fc_attention4)
        x = self.block5(x); x = self._fms(x, self.fc_attention5)

        x = self.bn_before_gru(x)
        x = self.selu(x)
        x = x.permute(0, 2, 1)  # [B, T', C]

        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        x = x[:, -1, :]
        x = self.fc1_gru(x)
        return self.fc2_gru(x)


def load_rawnet2(device):
    """Load RawNet2 model with ASVspoof2021 DF pretrained weights (robust load)."""
    import urllib.request
    import zipfile

    model_dir = "detection/models/rawnet2"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "pre_trained_DF_RawNet2.pth")

    if not os.path.exists(model_path):
        print("  Downloading pre-trained RawNet2 model...")
        zip_path = os.path.join(model_dir, "pre_trained_DF_RawNet2.zip")
        url = "https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(model_dir)
        os.remove(zip_path)
        print("  Download complete!")

    model_config = {
        "filts": [20, [20, 20], [20, 128], [128, 128]],
        "first_conv": 1024,
        "gru_node": 1024,
        "nb_gru_layer": 3,
        "nb_fc_node": 1024,
        "nb_classes": 2,
    }

    model = RawNet2(model_config).to(device)

    ckpt = torch.load(model_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)

    # Normalize prefixes
    new_state = {}
    for k, v in state.items():
        name = k
        if name.startswith("module."):
            name = name.replace("module.", "", 1)
        if name.startswith("model."):
            name = name.replace("model.", "", 1)
        new_state[name] = v

    # Load non-strict
    incompat = model.load_state_dict(new_state, strict=False)
    missing = list(incompat.missing_keys)
    unexpected = list(incompat.unexpected_keys)

    # We only allow these two missing keys (your checkpoint doesn't store them)
    allowed_missing = {"Sinc_conv.low_hz", "Sinc_conv.band_hz"}

    bad_missing = [m for m in missing if m not in allowed_missing]
    bad_unexpected = unexpected  # generally should be empty

    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "RawNet2 checkpoint mismatch beyond allowed SincConv keys.\n"
            f"Bad missing: {bad_missing}\n"
            f"Unexpected: {bad_unexpected}\n"
            f"All missing: {missing}\n"
        )

    # Freeze sinc hz params (optional, but good hygiene)
    if hasattr(model.Sinc_conv, "low_hz"):
        model.Sinc_conv.low_hz.requires_grad = False
    if hasattr(model.Sinc_conv, "band_hz"):
        model.Sinc_conv.band_hz.requires_grad = False

    model.eval()
    print("  Loaded RawNet2 pretrained on ASVspoof2021 DF (Sinc hz params initialized locally)")
    return model

def inference_rawnet2(model, audio, device):
    """RawNet2 inference - returns spoof probability (class index 1)."""
    with torch.no_grad():
        audio = audio.unsqueeze(0).to(device)  # [1, T]
        logits = model(audio)                  # [1, 2]
        probs = torch.softmax(logits, dim=1)
        return probs[0, 1].item()



# -----------------------
# Main
# -----------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv("detection/splits/full_original_manifest.csv")
    print(f"Test samples: {len(df)}")
    print(f"  Real: {len(df[df['label']=='real'])}")
    print(f"  Fake: {len(df[df['label']=='fake'])}")

    all_results = {}

    # 1. AASIST2
    print("\n" + "=" * 60)
    print("Loading AASIST2...")
    try:
        model = load_aasist2(device)
        result = evaluate_detector("AASIST2", model, inference_aasist2, df, device)
        all_results["AASIST2"] = result
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"AASIST2 failed: {e}")
        import traceback
        traceback.print_exc()

    # 2. Wav2Vec2-AASIST
    print("\n" + "=" * 60)
    print("Loading Wav2Vec2-AASIST...")
    try:
        model = load_wav2vec2_aasist(device)
        result = evaluate_detector("Wav2Vec2-AASIST", model, inference_wav2vec2_aasist, df, device)
        all_results["Wav2Vec2-AASIST"] = result
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Wav2Vec2-AASIST failed: {e}")
        import traceback
        traceback.print_exc()

    # 3. Wav2Vec2-DF
    print("\n" + "=" * 60)
    print("Loading Wav2Vec2-DF...")
    try:
        model = load_wav2vec2_df(device)
        result = evaluate_detector("Wav2Vec2-DF", model, inference_wav2vec2_df, df, device)
        all_results["Wav2Vec2-DF"] = result
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Wav2Vec2-DF failed: {e}")
        import traceback
        traceback.print_exc()

    # 4. RawNet2
    print("\n" + "=" * 60)
    print("Loading RawNet2...")
    try:
        model = load_rawnet2(device)
        result = evaluate_detector("RawNet2", model, inference_rawnet2, df, device)
        all_results["RawNet2"] = result
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"RawNet2 failed: {e}")
        import traceback
        traceback.print_exc()

    # Final summary
    print("\n" + "=" * 70)
    print("FINAL RESULTS: TTS_Dataset_2026 (Honest Evaluation)")
    print("=" * 70)
    print(f"{'Detector':<20} {'EER':>12} {'AUC':>12} {'Accuracy':>12}")
    print("-" * 70)

    # Add UniAudio result from file if present
    try:
        with open("detection/results/uniaudio_speech_baseline.json") as f:
            uniaudio = json.load(f)
        all_results["UniAudio"] = {
            "EER": uniaudio["overall"]["EER"],
            "AUC": uniaudio["overall"]["AUC"],
            "Accuracy": uniaudio["overall"]["Accuracy"],
            "samples": uniaudio["total_samples"],
        }
    except Exception:
        pass

    for name, res in all_results.items():
        print(f"{name:<20} {res['EER']*100:>11.2f}% {res['AUC']:>12.4f} {res['Accuracy']*100:>11.2f}%")

    print("-" * 70)
    print(f"{'Random Baseline':<20} {'50.00':>11}% {'0.5000':>12} {'50.00':>11}%")

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    for name, res in all_results.items():
        eer = res["EER"]
        if eer > 0.5:
            status = "INVERTED (worse than random)"
        elif eer > 0.4:
            status = "NEAR RANDOM"
        elif eer > 0.25:
            status = "POOR"
        elif eer > 0.1:
            status = "MODERATE"
        else:
            status = "GOOD"
        print(f"  {name:<20}: EER={eer*100:.1f}% → {status}")

    os.makedirs("detection/results", exist_ok=True)
    with open("detection/results/baseline_detectors.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n✓ Results saved to detection/results/baseline_detectors.json")


if __name__ == "__main__":
    main()
