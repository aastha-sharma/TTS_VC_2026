import re

with open('eval_all_detectors.py', 'r') as f:
    code = f.read()

# Replace the evaluate_detector function's results collection to also save augmentation
old = '''            results.append({
                "label": label, "spoof_score": score,
                "method": row.get("dataset", "unknown"),
                "type": row.get("type", "unknown"),
                "language": row.get("language", "unknown"),
            })'''

new = '''            results.append({
                "label": label, "spoof_score": score,
                "method": row.get("dataset", "unknown"),
                "type": row.get("type", "unknown"),
                "language": row.get("language", "unknown"),
                "augmentation": row.get("augmentation", "original"),
            })'''

code = code.replace(old, new)

# Add per-augmentation breakdown after per-language section
old_block = '''    return {"overall": overall, "samples": len(df_r),
            "per_type": type_metrics, "per_language": lang_metrics}'''

new_block = '''    # Per augmentation
    print(f"\\n  Per augmentation:")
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
            "per_augmentation": aug_metrics, "per_method": method_metrics}'''

code = code.replace(old_block, new_block)

# Update output filename
code = code.replace('full_9detector_results.json', 'full_9detector_results_v2.json')

with open('eval_all_detectors.py', 'w') as f:
    f.write(code)

print("✓ Patched eval script with per-augmentation + raw score saving")
