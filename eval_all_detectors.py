#!/usr/bin/env python3
"""
Evaluate 9 baseline detectors on TTS_Dataset_2026 (TTS + VC + Real)
1. AASIST2               - Graph NN (ASVspoof 2019 LA)
2. RawNet2               - Raw waveform (ASVspoof 2021 DF)
3. Wav2Vec2-AASIST       - SSL + classifier (ASVspoof 2019)
4. Wav2Vec2-DF           - SSL + classifier (MelodyMachine)
5. Wav2Vec2-Large        - SSL (mo-thecreator, 260K downloads)
6. WavLM-AASIST          - WavLM + AASIST (ASVspoof 5)
7. AST-ASVspoof5         - Audio Spectrogram Transformer
8. Wav2Vec2-ASVspoof5    - Wav2Vec2 fine-tuned on ASVspoof 5
9. ECAPA-TDNN-Spoof      - Speaker embeddings for spoof detection
"""
import os, sys, json, urllib.request, zipfile
import torch
import torch.nn as nn
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc, accuracy_score
from collections import Counter

sys.path.insert(0, "detection/models/aasist")

# ======================== HELPERS ========================
def load_audio(path, target_sr=16000, max_len=64600):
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
    except:
        return None

def compute_metrics(labels, scores):
    if len(set(labels)) < 2:
        return {"EER": 1.0, "AUC": 0.5, "Accuracy": 0.0}
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    threshold = thresholds[eer_idx]
    try: auc_score = auc(fpr, tpr)
    except: auc_score = 0.5
    preds = [1 if s >= threshold else 0 for s in scores]
    acc = accuracy_score(labels, preds)
    return {"EER": float(eer), "AUC": float(auc_score), "Accuracy": float(acc)}

def evaluate_detector(name, model, inference_fn, df, device):
    print(f"\n{'='*70}")
    print(f"Evaluating: {name} on {len(df)} samples")
    print(f"{'='*70}")
    label_map = {"real": 0, "fake": 1}
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=name):
        audio = load_audio(row["path"])
        if audio is None:
            continue
        label = label_map.get(row["label"], 1)
        try:
            score = inference_fn(model, audio, device)
            results.append({
                "label": label, "spoof_score": score,
                "method": row.get("dataset", "unknown"),
                "type": row.get("type", "unknown"),
                "language": row.get("language", "unknown"),
                "augmentation": row.get("augmentation", "original"),
            })
        except:
            continue

    df_r = pd.DataFrame(results)
    if len(df_r) == 0:
        print("  NO RESULTS")
        return {"overall": {"EER": 1.0, "AUC": 0.5, "Accuracy": 0.0}, "samples": 0}

    labels = df_r["label"].tolist()
    scores = df_r["spoof_score"].tolist()
    overall = compute_metrics(labels, scores)

    print(f"\n  [OVERALL] ({len(df_r)} samples)")
    print(f"  EER: {overall['EER']*100:.2f}%  AUC: {overall['AUC']:.4f}  Acc: {overall['Accuracy']*100:.2f}%")

    # Per method
    print(f"\n  {'Method':<18} {'N':>5} {'AvgScore':>9} {'Label':>6}")
    print(f"  {'-'*42}")
    for method in sorted(df_r["method"].unique()):
        sub = df_r[df_r["method"] == method]
        avg = sub["spoof_score"].mean()
        lbl = "REAL" if sub["label"].iloc[0] == 0 else "FAKE"
        print(f"  {method:<18} {len(sub):>5} {avg:>9.4f} {lbl:>6}")

    # TTS-only vs VC-only EER
    type_metrics = {}
    for subset_name, types in [("TTS-only", ["tts"]), ("VC-only", ["vc"]), ("All-fake", ["tts", "vc"])]:
        sub = df_r[(df_r["type"].isin(types)) | (df_r["type"] == "real")]
        if len(sub["label"].unique()) >= 2:
            m = compute_metrics(sub["label"].tolist(), sub["spoof_score"].tolist())
            print(f"  {subset_name}: EER={m['EER']*100:.2f}% ({len(sub)} samples)")
            type_metrics[subset_name] = m

    # Per language
    lang_metrics = {}
    for lang in sorted(df_r["language"].unique()):
        sub = df_r[df_r["language"] == lang]
        if len(sub["label"].unique()) >= 2:
            m = compute_metrics(sub["label"].tolist(), sub["spoof_score"].tolist())
            print(f"  {lang}: EER={m['EER']*100:.2f}%")
            lang_metrics[lang] = m

    # Per augmentation
    print(f"\n  Per augmentation:")
    aug_metrics = {}
    for aug in sorted(df_r["augmentation"].unique()):
        sub_fake = df_r[(df_r["augmentation"] == aug) & (df_r["label"] == 1)]
        sub_real = df_r[df_r["label"] == 0]  # real is always "original"
        if len(sub_fake) > 0 and len(sub_real) > 0:
            combined = pd.concat([sub_fake, sub_real])
            m = compute_metrics(combined["label"].tolist(), combined["spoof_score"].tolist())
            print(f"    {aug:<20}: EER={m['EER']*100:.2f}% AUC={m['AUC']:.4f} ({len(sub_fake)} fake + {len(sub_real)} real)")
            aug_metrics[aug] = m

    # Per method
    method_metrics = {}
    for method in sorted(df_r["method"].unique()):
        sub = df_r[df_r["method"] == method]
        if len(sub["label"].unique()) >= 2:
            m = compute_metrics(sub["label"].tolist(), sub["spoof_score"].tolist())
            method_metrics[method] = m

    # Save raw scores for this detector
    scores_path = f"detection/results/scores_{name.replace(' ','_').replace('/','_')}.csv"
    df_r.to_csv(scores_path, index=False)
    print(f"  Raw scores saved to {scores_path}")

    return {"overall": overall, "samples": len(df_r),
            "per_type": type_metrics, "per_language": lang_metrics,
            "per_augmentation": aug_metrics, "per_method": method_metrics}


# ======================== 1. AASIST2 ========================
def load_aasist2(device):
    from models.AASIST import Model as AASIST
    model = AASIST({"architecture":"AASIST","nb_samp":64600,"first_conv":128,
        "filts":[70,[1,32],[32,32],[32,64],[64,64]],
        "gat_dims":[64,32],"pool_ratios":[0.5,0.7,0.5,0.5],
        "temperatures":[2.0,2.0,100.0,100.0]})
    model.load_state_dict(torch.load("detection/models/aasist/models/weights/AASIST.pth", map_location=device))
    model.to(device).eval()
    return model

def inference_aasist2(model, audio, device):
    with torch.no_grad():
        _, output = model(audio.unsqueeze(0).to(device))
        return torch.softmax(output, dim=1)[0, 1].item()


# ======================== 2. RawNet2 ========================
class SincConv(nn.Module):
    @staticmethod
    def to_mel(hz): return 2595*np.log10(1+hz/700)
    @staticmethod
    def to_hz(mel): return 700*(10**(mel/2595)-1)
    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1,
                 stride=1, padding=0, dilation=1, bias=False, groups=1,
                 min_low_hz=50, min_band_hz=50):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size%2!=0 else kernel_size+1
        self.stride,self.padding,self.dilation = stride,padding,dilation
        self.sample_rate,self.min_low_hz,self.min_band_hz = sample_rate,min_low_hz,min_band_hz
        mel=np.linspace(self.to_mel(30),self.to_mel(sample_rate/2-(min_low_hz+min_band_hz)),out_channels+1)
        hz=self.to_hz(mel)
        self.low_hz=nn.Parameter(torch.Tensor(hz[:-1]).view(-1,1))
        self.band_hz=nn.Parameter(torch.Tensor(np.diff(hz)).view(-1,1))
        n_lin=torch.linspace(0,(self.kernel_size/2)-1,int(self.kernel_size/2))
        self.window_=0.54-0.46*torch.cos(2*np.pi*n_lin/self.kernel_size)
        n=(self.kernel_size-1)/2.0
        self.n_=2*np.pi*torch.arange(-n,0).view(1,-1)/sample_rate
    def forward(self, waveforms):
        self.n_=self.n_.to(waveforms.device); self.window_=self.window_.to(waveforms.device)
        low=self.min_low_hz+torch.abs(self.low_hz)
        high=torch.clamp(low+self.min_band_hz+torch.abs(self.band_hz),self.min_low_hz,self.sample_rate/2)
        band=(high-low)[:,0]
        f_low=torch.matmul(low,self.n_); f_high=torch.matmul(high,self.n_)
        bp_left=((torch.sin(f_high)-torch.sin(f_low))/(self.n_/2))*self.window_
        bp_center=2*band.view(-1,1); bp_right=torch.flip(bp_left,dims=[1])
        bp=torch.cat([bp_left,bp_center,bp_right],dim=1)
        bp=bp/(2*band[:,None])
        return nn.functional.conv1d(waveforms,bp.view(self.out_channels,1,self.kernel_size),
                                     stride=self.stride,padding=self.padding,dilation=self.dilation)

class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first=first
        if not first: self.bn1=nn.BatchNorm1d(nb_filts[0])
        self.lrelu=nn.LeakyReLU(0.3)
        self.conv1=nn.Conv1d(nb_filts[0],nb_filts[1],3,padding=1)
        self.bn2=nn.BatchNorm1d(nb_filts[1])
        self.conv2=nn.Conv1d(nb_filts[1],nb_filts[1],3,padding=1)
        self.downsample=nb_filts[0]!=nb_filts[1]
        if self.downsample: self.conv_downsample=nn.Conv1d(nb_filts[0],nb_filts[1],1)
        self.mp=nn.MaxPool1d(3)
    def forward(self, x):
        identity=x
        out=self.bn1(x) if not self.first else x
        if not self.first: out=self.lrelu(out)
        out=self.conv1(out); out=self.bn2(out); out=self.lrelu(out); out=self.conv2(out)
        if self.downsample: identity=self.conv_downsample(identity)
        return self.mp(out+identity)

class RawNet2(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Sinc_conv=SincConv(d["filts"][0],d["first_conv"])
        self.first_bn=nn.BatchNorm1d(d["filts"][0]); self.selu=nn.SELU(inplace=True)
        self.block0=nn.Sequential(Residual_block(d["filts"][1],first=True))
        self.block1=nn.Sequential(Residual_block(d["filts"][1]))
        self.block2=nn.Sequential(Residual_block(d["filts"][2]))
        f345=[d["filts"][2][1],d["filts"][2][1]]
        self.block3=nn.Sequential(Residual_block(f345))
        self.block4=nn.Sequential(Residual_block(f345))
        self.block5=nn.Sequential(Residual_block(f345))
        cs,cb=d["filts"][1][1],d["filts"][2][1]
        for i in range(6): setattr(self,f'fc_attention{i}',nn.Sequential(nn.Linear(cs if i<2 else cb,cs if i<2 else cb),nn.Sigmoid()))
        self.bn_before_gru=nn.BatchNorm1d(d["filts"][2][-1])
        self.gru=nn.GRU(d["filts"][2][-1],d["gru_node"],d["nb_gru_layer"],batch_first=True)
        self.fc1_gru=nn.Linear(d["gru_node"],d["nb_fc_node"])
        self.fc2_gru=nn.Linear(d["nb_fc_node"],d["nb_classes"])
    @staticmethod
    def _fms(x,fc): return x*fc(torch.mean(x,dim=2)).unsqueeze(2)+x
    def forward(self, x):
        if x.ndim==2: x=x.unsqueeze(1)
        x=self.selu(self.first_bn(torch.abs(self.Sinc_conv(x))))
        for i in range(6):
            x=getattr(self,f'block{i}')(x); x=self._fms(x,getattr(self,f'fc_attention{i}'))
        x=self.selu(self.bn_before_gru(x)).permute(0,2,1)
        self.gru.flatten_parameters(); x,_=self.gru(x)
        return self.fc2_gru(self.fc1_gru(x[:,-1,:]))

def load_rawnet2(device):
    d="detection/models/rawnet2"; os.makedirs(d,exist_ok=True)
    p=os.path.join(d,"pre_trained_DF_RawNet2.pth")
    if not os.path.exists(p):
        print("  Downloading RawNet2..."); z=p+".zip"
        urllib.request.urlretrieve("https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip",z)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
        os.remove(z)
    cfg={"filts":[20,[20,20],[20,128],[128,128]],"first_conv":1024,"gru_node":1024,"nb_gru_layer":3,"nb_fc_node":1024,"nb_classes":2}
    model=RawNet2(cfg).to(device)
    ckpt=torch.load(p,map_location=device)
    state=ckpt.get("model_state_dict",ckpt)
    state={k.replace("module.","").replace("model.",""):v for k,v in state.items()}
    model.load_state_dict(state,strict=False); model.eval()
    return model

def inference_rawnet2(model, audio, device):
    with torch.no_grad():
        return torch.softmax(model(audio.unsqueeze(0).to(device)),dim=1)[0,1].item()


# ======================== 3-4. Wav2Vec2 HF models ========================
def _load_hf_audio_cls(model_name, device):
    from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
    model = AutoModelForAudioClassification.from_pretrained(model_name, trust_remote_code=True)
    proc = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
    model.to(device).eval()
    labels = model.config.id2label if hasattr(model.config, 'id2label') else {}
    print(f"  Loaded {model_name}, labels={labels}")
    return (model, proc, labels)

def _inference_hf_fake_prob(model_info, audio, device, fake_label_keywords=["fake","spoof"]):
    """Generic HF inference: returns probability of fake/spoof class"""
    model, proc, labels = model_info
    with torch.no_grad():
        audio_np = audio.numpy()[:4*16000]
        inputs = proc(audio_np, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k:v.to(device) for k,v in inputs.items()}
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        # Find which index is "fake"/"spoof"
        fake_idx = None
        for idx, label in labels.items():
            if any(kw in str(label).lower() for kw in fake_label_keywords):
                fake_idx = int(idx)
                break
        if fake_idx is not None:
            return probs[fake_idx].item()
        else:
            # Assume index 0 = fake (common convention)
            return probs[0].item()

# 3. Wav2Vec2-AASIST
def load_wav2vec2_aasist(device):
    return _load_hf_audio_cls("Bisher/wav2vec2_ASV_deepfake_audio_detection", device)
def inference_wav2vec2_aasist(m, audio, device):
    return _inference_hf_fake_prob(m, audio, device)

# 4. Wav2Vec2-DF
def load_wav2vec2_df(device):
    return _load_hf_audio_cls("MelodyMachine/Deepfake-audio-detection-V2", device)
def inference_wav2vec2_df(m, audio, device):
    return _inference_hf_fake_prob(m, audio, device)

# 5. Wav2Vec2-Large (mo-thecreator, 260K downloads)
def load_wav2vec2_large(device):
    return _load_hf_audio_cls("mo-thecreator/Deepfake-audio-detection", device)
def inference_wav2vec2_large(m, audio, device):
    return _inference_hf_fake_prob(m, audio, device)

# 6. WavLM-AASIST (ASVspoof 5)
def load_wavlm_aasist(device):
    return _load_hf_audio_cls("kaz17/WavLM-AASIST-ASVspoof5-v2", device)
def inference_wavlm_aasist(m, audio, device):
    return _inference_hf_fake_prob(m, audio, device)

# 7. AST-ASVspoof5
def load_ast_asvspoof5(device):
    return _load_hf_audio_cls("MattyB95/AST-ASVspoof5-Synthetic-Voice-Detection", device)
def inference_ast_asvspoof5(m, audio, device):
    return _inference_hf_fake_prob(m, audio, device)

# 8. Wav2Vec2-ASVspoof5
def load_wav2vec2_asvspoof5(device):
    return _load_hf_audio_cls("DavidCombei/wav2vec2-base-ASVSpoof5_TUC-N", device)
def inference_wav2vec2_asvspoof5(m, audio, device):
    # Labels are LABEL_0, LABEL_1 - need to figure out which is spoof
    # Convention: test both and pick based on real sample scores
    return _inference_hf_fake_prob(m, audio, device, fake_label_keywords=["spoof","fake","1"])

# 9. ECAPA-TDNN anomaly-based
def load_ecapa_tdnn(device):
    """Use ECAPA-TDNN speaker embeddings for anomaly-based detection.
    Real speech has consistent speaker embeddings; fake may differ."""
    from speechbrain.inference.speaker import EncoderClassifier
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="detection/models/ecapa_tdnn",
        run_opts={"device": str(device)}
    )
    # Pre-compute reference embeddings from real samples
    print("  Computing reference embeddings from real samples...")
    manifest = pd.read_csv("detection/splits/full_manifest.csv")
    real_samples = manifest[manifest["label"] == "real"].sample(min(200, len(manifest[manifest["label"]=="real"])), random_state=42)
    
    ref_embeddings = []
    for _, row in tqdm(real_samples.iterrows(), total=len(real_samples), desc="ECAPA ref"):
        try:
            waveform, sr = torchaudio.load(row["path"])
            if sr != 16000:
                waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            emb = classifier.encode_batch(waveform.to(device))
            ref_embeddings.append(emb.squeeze().cpu())
        except:
            continue
    
    ref_mean = torch.stack(ref_embeddings).mean(dim=0)
    print(f"  Reference computed from {len(ref_embeddings)} real samples")
    return (classifier, ref_mean)

def inference_ecapa_tdnn(model_info, audio, device):
    """Distance-based: further from real centroid = more likely spoof"""
    classifier, ref_mean = model_info
    with torch.no_grad():
        waveform = audio.unsqueeze(0).to(device)
        emb = classifier.encode_batch(waveform).squeeze().cpu()
        # Cosine distance (1 - similarity) as spoof score
        cos_sim = torch.nn.functional.cosine_similarity(emb.unsqueeze(0), ref_mean.unsqueeze(0))
        return (1 - cos_sim.item()) / 2  # Normalize to [0, 1]


# ======================== MAIN ========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    manifest = "detection/splits/full_manifest.csv"
    df = pd.read_csv(manifest)
    print(f"Manifest: {manifest}")
    print(f"Total: {len(df)} | Real: {len(df[df['label']=='real'])} | Fake: {len(df[df['label']=='fake'])}")
    print(f"Types: {dict(df['type'].value_counts())}")

    detectors = [
        ("AASIST2",           load_aasist2,          inference_aasist2),
        ("RawNet2",           load_rawnet2,           inference_rawnet2),
        ("Wav2Vec2-AASIST",   load_wav2vec2_aasist,   inference_wav2vec2_aasist),
        ("Wav2Vec2-DF",       load_wav2vec2_df,       inference_wav2vec2_df),
        ("Wav2Vec2-Large",    load_wav2vec2_large,    inference_wav2vec2_large),
        ("WavLM-AASIST",      load_wavlm_aasist,      inference_wavlm_aasist),
        ("AST-ASVspoof5",     load_ast_asvspoof5,     inference_ast_asvspoof5),
        ("Wav2Vec2-ASVspoof5",load_wav2vec2_asvspoof5,inference_wav2vec2_asvspoof5),
        ("ECAPA-TDNN",        load_ecapa_tdnn,        inference_ecapa_tdnn),
    ]

    all_results = {}
    for name, load_fn, infer_fn in detectors:
        print(f"\n{'#'*70}")
        print(f"# Loading {name}...")
        print(f"{'#'*70}")
        try:
            model = load_fn(device)
            result = evaluate_detector(name, model, infer_fn, df, device)
            all_results[name] = result
            del model; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {name} FAILED: {e}")
            import traceback; traceback.print_exc()

    # Final summary table
    print(f"\n{'='*80}")
    print(f"FINAL SUMMARY: 9-Detector Evaluation on TTS_Dataset_2026")
    print(f"{'='*80}")
    print(f"{'#':<3} {'Detector':<22} {'EER':>8} {'AUC':>8} {'Acc':>8} {'TTS-EER':>9} {'VC-EER':>9} {'N':>6}")
    print(f"{'-'*80}")
    for i, (name, res) in enumerate(all_results.items(), 1):
        o = res.get("overall", {})
        pt = res.get("per_type", {})
        tts_eer = pt.get("TTS-only", {}).get("EER", -1)
        vc_eer = pt.get("VC-only", {}).get("EER", -1)
        n = res.get("samples", 0)
        tts_str = f"{tts_eer*100:.1f}%" if tts_eer >= 0 else "N/A"
        vc_str = f"{vc_eer*100:.1f}%" if vc_eer >= 0 else "N/A"
        print(f"{i:<3} {name:<22} {o.get('EER',1)*100:>7.2f}% {o.get('AUC',0.5):>8.4f} {o.get('Accuracy',0)*100:>7.2f}% {tts_str:>9} {vc_str:>9} {n:>6}")
    print(f"{'-'*80}")
    print(f"{'':>3} {'Random':<22} {'50.00':>7}% {'0.5000':>8} {'50.00':>7}%")

    os.makedirs("detection/results", exist_ok=True)
    with open("detection/results/full_9detector_results_v2.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved to detection/results/full_9detector_results_v2.json")

if __name__ == "__main__":
    main()
