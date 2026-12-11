"""
FUSION STEP B -- embed the Whisper transcripts with LaBSE (GPU, fast).

For each utterance we take its ASR hypothesis (from the transcripts JSON),
encode it with LaBSE (CLS pooling + L2 normalisation), and write a cache in
the project layout (layer_1.npy = the 768-d text vector, plus speakers.npy and
detection_labels.npy) so the fuse step and the SVM evaluator consume it like
any other cache.

Alignment: transcripts are keyed to manifest rows by filename, and the output
rows are emitted in manifest order so the text cache is row-aligned with the
wav2vec2 cache (both built from data/manifest_uaspeech.csv).

Reads data/manifest_uaspeech.csv + data/whisper_transcripts.json.
Output: cache/uaspeech_labse_asr/
"""

import os
import csv
import json
import time
import argparse

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel


def encode(model, tok, chunk, device):
    enc = tok(chunk, padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc)
    v = out.pooler_output                       # LaBSE: CLS pooler
    return torch.nn.functional.normalize(v, p=2, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", default="sentence-transformers/LaBSE")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    tr = json.load(open(args.transcripts))
    by_file = {os.path.basename(e["filepath"]): e for e in tr}
    assert len(by_file) == len(tr), \
        "transcript filenames are not unique -- cannot key by basename"
    print(f"transcripts: {len(tr)} entries", flush=True)

    rows = list(csv.DictReader(open(args.manifest, newline="")))
    texts, keep, missing = [], [], 0
    for r in rows:
        e = by_file.get(os.path.basename(r["filepath"]))
        if e is None:
            missing += 1
            continue
        texts.append(str(e["whisper_prediction"]))
        keep.append(r)
    print(f"matched {len(texts)} / {len(rows)} utterances (missing {missing})", flush=True)
    assert missing == 0, "some manifest utterances have no transcript -- re-run step A"

    # An empty hypothesis means total recognition failure -- a signal in itself.
    # LaBSE needs a non-empty string, so map it to a sentinel.
    n_empty = sum(1 for t in texts if not t.strip())
    texts = [t if t.strip() else "[unintelligible]" for t in texts]
    print(f"empty hypotheses mapped to sentinel: {n_empty}", flush=True)

    uniq = sorted(set(texts))
    print(f"unique transcripts: {len(uniq)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    print(f"{args.model} on {device}", flush=True)

    emb, t0 = {}, time.time()
    for i in range(0, len(uniq), args.batch):
        chunk = uniq[i:i + args.batch]
        v = encode(model, tok, chunk, device)
        for s, e in zip(chunk, v.cpu().numpy()):
            emb[s] = e
    print(f"encoded {len(emb)} unique transcripts in {time.time()-t0:.1f}s "
          f"(dim {len(next(iter(emb.values())))})", flush=True)

    X = np.stack([emb[t] for t in texts])
    os.makedirs(args.cache_dir, exist_ok=True)
    np.save(os.path.join(args.cache_dir, "layer_1.npy"), X)
    np.save(os.path.join(args.cache_dir, "speakers.npy"),
            np.array([r["speaker"] for r in keep]))
    np.save(os.path.join(args.cache_dir, "detection_labels.npy"),
            np.array([int(r["detection_label"]) for r in keep]))
    print(f"cache written to {args.cache_dir}  X={X.shape}", flush=True)


if __name__ == "__main__":
    main()
