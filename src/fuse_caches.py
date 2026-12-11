"""
FUSION STEP C -- concatenate an acoustic layer with the LaBSE text vector.

    detection : wav2vec2 layer 1  (768) || LaBSE(ASR) (768) -> 1536
    severity  : wav2vec2 layer 13 (768) || LaBSE(ASR) (768) -> 1536

Both caches are built from data/manifest_uaspeech.csv in the same row order, so
fusion is a column-wise concatenation. That ordering is an assumption, so the
speaker and label vectors are compared element-wise before anything is written;
a mismatch aborts rather than silently misaligning the two channels.

The two blocks are on different scales (raw wav2vec2 activations vs
L2-normalised LaBSE), but the SVM evaluator z-scores every dimension on the
training fold, so each block is standardised before the classifier sees it.

Output cache has a single layer_1.npy (the 1536-d fused matrix) plus the shared
speakers/labels, so the existing SVM evaluator runs on it unchanged.
"""

import os
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustic-cache", required=True)
    ap.add_argument("--acoustic-layer", type=int, required=True)
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--text-layer", type=int, default=1)
    ap.add_argument("--out-cache", required=True)
    args = ap.parse_args()

    A = np.load(os.path.join(args.acoustic_cache, f"layer_{args.acoustic_layer}.npy"))
    T = np.load(os.path.join(args.text_cache, f"layer_{args.text_layer}.npy"))
    spk_a = np.load(os.path.join(args.acoustic_cache, "speakers.npy"), allow_pickle=True)
    spk_t = np.load(os.path.join(args.text_cache, "speakers.npy"), allow_pickle=True)
    y_a = np.load(os.path.join(args.acoustic_cache, "detection_labels.npy"))
    y_t = np.load(os.path.join(args.text_cache, "detection_labels.npy"))

    print(f"acoustic {args.acoustic_cache} layer_{args.acoustic_layer}: {A.shape}")
    print(f"text     {args.text_cache} layer_{args.text_layer}: {T.shape}")

    assert A.shape[0] == T.shape[0], f"row count differs: {A.shape[0]} vs {T.shape[0]}"
    assert np.array_equal(spk_a, spk_t), "speaker vectors differ -- caches not row-aligned"
    assert np.array_equal(y_a, y_t), "detection labels differ -- caches not row-aligned"
    print(f"alignment verified over {len(spk_a)} rows "
          f"({len(np.unique(spk_a))} speakers)")

    X = np.concatenate([A, T], axis=1)
    os.makedirs(args.out_cache, exist_ok=True)
    np.save(os.path.join(args.out_cache, "layer_1.npy"), X)
    np.save(os.path.join(args.out_cache, "speakers.npy"), spk_a)
    np.save(os.path.join(args.out_cache, "detection_labels.npy"), y_a)
    print(f"fused -> {X.shape}  written to {args.out_cache}")
    print(f"  block std: acoustic {A.std():.4f}  text {T.std():.4f}")


if __name__ == "__main__":
    main()
