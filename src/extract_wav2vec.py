"""
STEP 1 -- wav2vec2 feature extraction (GPU).

Paper Sec 2.1: use the input of the first transformer block (i.e. the CNN
feature-encoder output) plus the outputs of each of the 12 transformer blocks
=> 13 layers, each 768-d, mean-pooled over the 20 ms frames.

All 13 layers come from a SINGLE forward pass, so one run of this script
serves both the detection sweep and the severity sweep with no re-extraction.

This script is corpus-agnostic: point it at a manifest and an output cache
dir. The two numbered run scripts call it once for UA-Speech and once for
TORGO. Run ONCE per corpus; re-running overwrites the cache identically.

Usage:
  python src/extract_wav2vec.py --manifest data/manifest_uaspeech.csv \
                                --cache-dir cache/uaspeech_wav2vec
"""

import os
import sys
import csv
import time
import argparse

import torch
import librosa
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_uaspeech import SAMPLE_RATE, WAV2VEC_MODEL_NAME


def load_manifest(manifest_path):
    rows = []
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            row["detection_label"] = int(row["detection_label"])
            if row.get("severity_label", "") != "":
                row["severity_label"] = int(row["severity_label"])
            rows.append(row)
    return rows


def get_model(device, model_name):
    print(f"Loading {model_name} ...", flush=True)
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return processor, model


def extract(manifest_path, cache_dir, model_name, limit=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cpu":
        print("[WARN] No GPU detected -- extraction on CPU is very slow.", flush=True)

    manifest = load_manifest(manifest_path)
    if limit is not None:
        manifest = manifest[:limit]
        print(f"[SMOKE TEST] limiting to first {limit} utterances", flush=True)
    print(f"Manifest: {len(manifest)} utterances", flush=True)

    os.makedirs(cache_dir, exist_ok=True)
    processor, model = get_model(device, model_name)

    layer_vectors = None
    meta_cols = [c for c in ("speaker", "block", "word_tag", "prompt_id",
                             "detection_label", "severity_label", "severity_class")
                 if c in manifest[0]]
    meta = {c: [] for c in meta_cols}
    skipped = 0
    hb_path = os.path.join(cache_dir, "_progress.txt")

    t0 = time.time()
    with torch.no_grad():
        for i, entry in enumerate(tqdm(manifest, desc="Extracting")):
            if i % 100 == 0:
                with open(hb_path, "w") as hb:
                    hb.write(f"{i}/{len(manifest)} elapsed={time.time()-t0:.0f}s\n")
            try:
                audio, _ = librosa.load(entry["filepath"], sr=SAMPLE_RATE)
                if len(audio) < 400:          # < 25 ms, degenerate
                    skipped += 1
                    continue
                iv = processor(audio, sampling_rate=SAMPLE_RATE,
                               return_tensors="pt").input_values.to(device)
                hidden = model(iv, output_hidden_states=True).hidden_states

                if layer_vectors is None:
                    layer_vectors = {j + 1: [] for j in range(len(hidden))}
                    print(f"Model exposes {len(hidden)} layers, "
                          f"dim {hidden[0].shape[-1]}", flush=True)

                for idx, hs in enumerate(hidden):
                    layer_vectors[idx + 1].append(
                        hs.mean(dim=1).squeeze(0).cpu().numpy())
                for c in meta_cols:
                    meta[c].append(entry[c])
            except Exception as e:
                print(f"[ERROR] {entry['filepath']}: {e}", flush=True)
                skipped += 1

    print(f"Done in {(time.time()-t0)/60:.1f} min. Skipped {skipped}.", flush=True)

    NAME = {"speaker": "speakers.npy", "block": "blocks.npy",
            "word_tag": "word_tags.npy", "prompt_id": "prompt_ids.npy",
            "detection_label": "detection_labels.npy",
            "severity_label": "severity_labels.npy",
            "severity_class": "severity_classes.npy"}
    for c in meta_cols:
        np.save(os.path.join(cache_dir, NAME[c]), np.array(meta[c]))
    for layer in sorted(layer_vectors):
        arr = np.array(layer_vectors[layer])
        np.save(os.path.join(cache_dir, f"layer_{layer}.npy"), arr)
        print(f"  layer_{layer}.npy -> {arr.shape}", flush=True)
    print(f"Cache written to {cache_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", default=WAV2VEC_MODEL_NAME)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test row cap")
    a = ap.parse_args()
    extract(a.manifest, a.cache_dir, a.model, a.limit)
