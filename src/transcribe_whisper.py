"""
FUSION STEP A -- transcribe every utterance with Whisper-medium (GPU).

Writes a JSON list, one entry per utterance, with the ASR hypothesis under
"whisper_prediction". That hypothesis is what the text channel embeds: as
intelligibility falls the transcript degrades, so the ASR *output* is an
indirect acoustic measure expressed as text (not evidence that language
carries the signal). The downstream LaBSE step reads this file.

Reads data/manifest_uaspeech.csv. Run ONCE (slow, GPU). Output:
  data/whisper_transcripts.json
"""

import os
import csv
import json
import time
import argparse

import torch
import librosa
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration

SAMPLE_RATE = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/whisper-medium")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test row cap")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, newline="")))
    if args.limit:
        rows = rows[:args.limit]
    print(f"manifest: {len(rows)} utterances", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cpu":
        print("[WARN] No GPU -- Whisper on CPU is very slow.", flush=True)
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype).to(device).eval()
    forced = processor.get_decoder_prompt_ids(language="english", task="transcribe")
    print(f"{args.model} on {device} ({dtype})", flush=True)

    out = []
    t0 = time.time()
    for i in tqdm(range(0, len(rows), args.batch), desc="Transcribing"):
        chunk = rows[i:i + args.batch]
        audio = [librosa.load(r["filepath"], sr=SAMPLE_RATE)[0] for r in chunk]
        feats = processor(audio, sampling_rate=SAMPLE_RATE,
                          return_tensors="pt").input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(feats, forced_decoder_ids=forced, max_new_tokens=128)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        for r, hyp in zip(chunk, texts):
            out.append({
                "filepath": r["filepath"],
                "speaker": r["speaker"],
                "detection_label": int(r["detection_label"]),
                "ground_truth": r.get("word_tag"),   # UA word tag; diagnostic only
                "whisper_prediction": hyp.strip(),
            })

    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)
    n_empty = sum(1 for e in out if not e["whisper_prediction"])
    print(f"empty hypotheses: {n_empty}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}  ({len(out)} entries)", flush=True)


if __name__ == "__main__":
    main()
