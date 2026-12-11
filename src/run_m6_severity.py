"""Resumable UA-Speech M6 severity experiment from the project instructions.

Run from the repository root.  The default mode performs preflight checks;
pass --run to start/resume extraction and evaluation.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "metadata/recording_manifest_M6.csv"
SPEAKERS = DATA / "metadata/speaker_metadata.csv"
FOLDS = DATA / "splits/severity_lospco_folds.csv"
ROSTER = {
    "F03": "Very Low", "M04": "Very Low", "M12": "Very Low",
    "F02": "Low", "M07": "Low", "M16": "Low",
    "F04": "Medium", "M05": "Medium", "M11": "Medium",
    "F05": "High", "M08": "High", "M10": "High",
}
CLASSES = ["Very Low", "Low", "Medium", "High"]
LABELS = {name: i for i, name in enumerate(CLASSES)}


def pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def validate_inputs():
    for p in (MANIFEST, SPEAKERS, FOLDS):
        if not p.is_file():
            raise RuntimeError(f"Required project input is missing: {p}")
    manifest = read_csv(MANIFEST)
    metadata = {r["speaker_id"]: r for r in read_csv(SPEAKERS)}
    ids = [r["recording_id"] for r in manifest]
    if len(ids) != len(set(ids)):
        raise RuntimeError("M6 manifest has duplicate recording_id values")
    eligible = []
    for speaker, severity in ROSTER.items():
        row = metadata.get(speaker)
        if row is None:
            raise RuntimeError(f"Missing speaker metadata for {speaker}")
        if row["severity"].strip().casefold() != severity.casefold():
            raise RuntimeError(f"Severity mismatch for {speaker}: roster={severity!r}, metadata={row['severity']!r}")
    paths = set()
    for row in manifest:
        if row["microphone_id"] != "M6":
            raise RuntimeError(f"Non-M6 row in M6 manifest: {row['recording_id']}")
        if not row["relative_file_path"].endswith("_M6.wav"):
            raise RuntimeError(f"M6 manifest path does not end in _M6.wav: {row['relative_file_path']}")
        if row["sample_rate"] != "16000" or row["channels"] != "1":
            raise RuntimeError(f"Unexpected M6 audio format in manifest for {row['recording_id']}: {row['sample_rate']} Hz, {row['channels']} channels")
        if row["duplicate_status"] != "UNIQUE" or row["audio_readable"].lower() != "true":
            raise RuntimeError(f"Unreadable or duplicate manifest row: {row['recording_id']}")
        if row["speaker_id"] in ROSTER:
            if row["severity"].strip().casefold() != ROSTER[row["speaker_id"]].casefold():
                raise RuntimeError(f"Recording severity mismatch for {row['recording_id']}: {row['severity']!r}")
            rel = row["relative_file_path"]
            audio = ROOT / rel
            if not audio.is_file():
                raise RuntimeError(f"Manifest audio path missing: {audio}")
            if rel in paths:
                raise RuntimeError(f"Duplicate audio path: {rel}")
            paths.add(rel)
            eligible.append({**row, "audio_path": str(audio.resolve()),
                             "speaker": row["speaker_id"], "severity": ROSTER[row["speaker_id"]],
                             "label": LABELS[ROSTER[row["speaker_id"]]]})
    expected_speakers = set(ROSTER)
    actual_speakers = {r["speaker"] for r in eligible}
    if actual_speakers != expected_speakers:
        raise RuntimeError(f"Roster/audio speaker mismatch: absent={sorted(expected_speakers-actual_speakers)}")
    if not eligible:
        raise RuntimeError("No eligible M6 recordings found")

    fold_rows = read_csv(FOLDS)
    folds = {}
    for r in fold_rows:
        if r.get("is_excluded", "false").lower() == "true":
            continue
        if r["speaker_id"] not in ROSTER:
            raise RuntimeError(f"Unexpected speaker in folds: {r['speaker_id']}")
        if r["severity_class"].strip().casefold() != ROSTER[r["speaker_id"]].casefold():
            raise RuntimeError(f"Fold severity mismatch for {r['speaker_id']}: {r['severity_class']}")
        folds.setdefault(r["fold_id"], {})[r["speaker_id"]] = r["split"].lower()
    if len(folds) != 81:
        raise RuntimeError(f"Expected 81 LOSPCO folds, found {len(folds)}")
    for fid, assignment in folds.items():
        if set(assignment) != expected_speakers:
            raise RuntimeError(f"Fold {fid} does not contain exactly the 12 roster speakers")
        test = {s for s, split in assignment.items() if split == "test"}
        train = {s for s, split in assignment.items() if split == "train"}
        if len(test) != 4 or len(train) != 8:
            raise RuntimeError(f"Fold {fid} must have 4 test and 8 train speakers")
        if {ROSTER[s] for s in test} != set(CLASSES):
            raise RuntimeError(f"Fold {fid} does not hold out one speaker per severity")
    return eligible, folds


def gpu_preflight():
    import torch
    try:
        import cupy as cp
        from cuml.svm import SVC
    except Exception as e:
        raise RuntimeError(f"GPU SVM backend import failed: {type(e).__name__}: {e}") from e
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    device_name = torch.cuda.get_device_name(0)
    # Exercise the same binary-model OVO ensemble used by evaluation. cuML's
    # multiclass wrapper can cross NumPy/CuPy boundaries in some version pairs.
    X = cp.asarray([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [1.1, 1.0],
                    [0.0, 1.0], [0.1, 1.1], [1.0, 0.0], [1.1, 0.1]], dtype=cp.float32)
    y = cp.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=cp.int32)
    pred = ovo_gpu_predict(X, y, X, n_classes=4, gamma=1.0, cp=cp, SVC=SVC)
    if int(cp.count_nonzero(pred == y).get()) != len(y):
        raise RuntimeError("Four-class GPU SVC smoke fit/prediction did not return expected labels")
    return {"torch_cuda": torch.version.cuda, "device": device_name,
            "torch": torch.__version__, "cuml": pkg_version("cuml"),
            "cupy": pkg_version("cupy-cuda12x") or pkg_version("cupy-cuda13x") or pkg_version("cupy"),
            "svm_backend": "six binary cuml.svm.SVC models with OVO majority vote",
            "gpu_fit_predict": "passed"}


def ovo_gpu_predict(X_train, y_train, X_test, n_classes, gamma, cp=None, SVC=None):
    """Fit/predict a multiclass OVO RBF SVM entirely with binary GPU SVCs."""
    if cp is None:
        import cupy as cp
    if SVC is None:
        from cuml.svm import SVC
    y_train = cp.asarray(y_train).astype(cp.int32)
    X_train = cp.asarray(X_train, dtype=cp.float32)
    X_test = cp.asarray(X_test, dtype=cp.float32)
    votes = cp.zeros((X_test.shape[0], n_classes), dtype=cp.int16)
    test_rows = cp.arange(X_test.shape[0])
    for left in range(n_classes):
        for right in range(left + 1, n_classes):
            pair_mask = (y_train == left) | (y_train == right)
            X_pair = X_train[pair_mask]
            y_pair = (y_train[pair_mask] == right).astype(cp.int32)
            clf = SVC(C=1.0, kernel="rbf", gamma=gamma, output_type="cupy")
            clf.fit(X_pair, y_pair)
            pair_pred = cp.asarray(clf.predict(X_test)).astype(cp.int32)
            winners = cp.where(pair_pred == 1, right, left)
            votes[test_rows, winners] += 1
    return cp.argmax(votes, axis=1).astype(cp.int32)


def create_run_dir(base, run_name):
    base = Path(base)
    name = run_name or dt.datetime.now().strftime("m6_severity_%Y%m%d_%H%M%S")
    out = base / name
    out.mkdir(parents=True, exist_ok=False)
    return out


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def transcription_phase(rows, out):
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    path = out / "transcriptions.csv"
    cols = ["recording_id", "speaker", "block", "audio_path", "transcription", "status", "error_message"]
    saved = {r["recording_id"]: r for r in read_csv(path)} if path.exists() else {}
    pending = [r for r in rows if saved.get(r["recording_id"], {}).get("status") != "completed"]
    if pending:
        model_name = "openai/whisper-medium"
        device = "cuda"
        processor = WhisperProcessor.from_pretrained(model_name)
        model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
        forced = processor.get_decoder_prompt_ids(language="english", task="transcribe")
        save_json(out / "whisper_config.json", {"model": model_name,
                  "revision": getattr(model.config, "_commit_hash", None),
                  "language": "English", "task": "transcribe",
                  "decoding": {"forced_decoder_ids": forced, "max_new_tokens": 128},
                  "sample_rate": 16000, "device": device, "torch_dtype": "float16"})
        for i, r in enumerate(pending, 1):
            record = {"recording_id": r["recording_id"], "speaker": r["speaker"],
                      "block": r["block_id"], "audio_path": r["audio_path"],
                      "transcription": "", "status": "failed", "error_message": ""}
            try:
                audio, _ = librosa.load(r["audio_path"], sr=16000, mono=True)
                feat = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device, torch.float16)
                with torch.inference_mode():
                    tokens = model.generate(feat, forced_decoder_ids=forced, max_new_tokens=128)
                record["transcription"] = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
                record["status"] = "completed"
            except Exception as e:
                record["error_message"] = f"{type(e).__name__}: {e}"
            saved[r["recording_id"]] = record
            if i % 10 == 0 or i == len(pending):
                write_csv(path, [saved[k] for k in sorted(saved)], cols)
                print(f"Whisper progress: {i}/{len(pending)} new recordings", flush=True)
        del model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(path, [saved[k] for k in sorted(saved)], cols)
    failed = [r["recording_id"] for r in saved.values() if r["status"] != "completed"]
    if failed:
        raise RuntimeError(f"Whisper has {len(failed)} failed recordings; see {path}. Fix/resume before alignment.")
    return path


def embedding_phase(rows, transcript_path, out):
    import torch
    from sentence_transformers import SentenceTransformer
    tr = {r["recording_id"]: r for r in read_csv(transcript_path)}
    ids = [r["recording_id"] for r in rows]
    if set(tr) != set(ids):
        raise RuntimeError(f"Transcript ID alignment failure: missing={len(set(ids)-set(tr))}, extra={len(set(tr)-set(ids))}")
    if any(tr[x]["status"] != "completed" for x in ids):
        raise RuntimeError("Cannot embed with incomplete Whisper transcripts")
    path = out / "labse_embeddings.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["recording_ids"].astype(str)) == ids and z["embeddings"].shape == (len(ids), 768):
            return z["embeddings"].astype(np.float32)
        raise RuntimeError("Existing LaBSE checkpoint IDs/shape do not match current manifest")
    model_name = "sentence-transformers/LaBSE"
    model = SentenceTransformer(model_name, device="cuda")
    texts = [tr[x]["transcription"].strip() or "[unintelligible]" for x in ids]
    partial = out / "labse_embeddings.partial.npy"
    done_path = out / "labse_embeddings.done.npy"
    ids_path = out / "labse_embeddings.ids.json"
    if partial.exists() and ids_path.exists():
        if json.loads(ids_path.read_text()) != ids:
            raise RuntimeError("LaBSE partial checkpoint IDs do not match current manifest")
        X = np.lib.format.open_memmap(partial, mode="r+")
        done = np.load(done_path) if done_path.exists() else np.zeros(len(ids), dtype=bool)
    else:
        X = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(ids), 768))
        X[:] = np.nan
        X.flush()
        done = np.zeros(len(ids), dtype=bool)
        np.save(done_path, done)
        ids_path.write_text(json.dumps(ids))
    for start in range(0, len(ids), 64):
        end = min(start + 64, len(ids))
        if done[start:end].all():
            continue
        vec = model.encode(texts[start:end], batch_size=64, convert_to_numpy=True,
                           normalize_embeddings=False, show_progress_bar=False).astype(np.float32)
        if vec.shape != (end-start, 768):
            raise RuntimeError(f"LaBSE unexpected batch shape {vec.shape}")
        X[start:end] = vec
        X.flush()
        done[start:end] = True
        np.save(done_path, done)
        if end % 640 == 0 or end == len(ids):
            print(f"LaBSE progress: {end}/{len(ids)}", flush=True)
    if not done.all():
        raise RuntimeError("LaBSE checkpoint is incomplete")
    X = np.asarray(X, dtype=np.float32)
    if X.shape != (len(ids), 768) or not np.isfinite(X).all():
        raise RuntimeError(f"LaBSE unexpected shape or nonfinite vectors: {X.shape}")
    np.savez_compressed(path, recording_ids=np.asarray(ids), embeddings=X)
    transformer_module = getattr(model[0], "auto_model", None)
    model_revision = getattr(getattr(transformer_module, "config", None), "_commit_hash", None)
    save_json(out / "labse_config.json", {"model": model_name,
              "revision": model_revision,
              "pooling": "SentenceTransformer configured pooling",
              "normalized": False, "device": "cuda", "shape": list(X.shape), "row_mapping": "recording_ids array"})
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return X


def audio_phase(rows, out):
    import librosa
    import torch
    from transformers import AutoModel, AutoProcessor
    path = out / "wav2vec2_layer12_embeddings.npz"
    ids = [r["recording_id"] for r in rows]
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["recording_ids"].astype(str)) == ids and z["embeddings"].shape == (len(ids), 768):
            return z["embeddings"].astype(np.float32)
        raise RuntimeError("Existing Wav2Vec2 checkpoint IDs/shape do not match current manifest")
    name = "facebook/wav2vec2-base-960h"
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to("cuda").eval()
    partial = out / "wav2vec2_layer12.partial.npy"
    done_path = out / "wav2vec2_layer12.done.npy"
    ids_path = out / "wav2vec2_layer12.ids.json"
    failures_path = out / "wav2vec2_failures.csv"
    if partial.exists() and ids_path.exists():
        if json.loads(ids_path.read_text()) != ids:
            raise RuntimeError("Wav2Vec2 partial checkpoint IDs do not match current manifest")
        vectors = np.lib.format.open_memmap(partial, mode="r+")
        done = np.load(done_path) if done_path.exists() else np.zeros(len(ids), dtype=bool)
    else:
        vectors = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(ids), 768))
        vectors[:] = np.nan
        vectors.flush()
        done = np.zeros(len(ids), dtype=bool)
        np.save(done_path, done)
        ids_path.write_text(json.dumps(ids))
    failures = []
    for index, r in enumerate(rows):
        if done[index]:
            continue
        try:
            audio, _ = librosa.load(r["audio_path"], sr=16000, mono=True)
            batch = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
            x = batch.input_values.to("cuda")
            with torch.inference_mode():
                outputs = model(x, output_hidden_states=True)
            hs = outputs.hidden_states[12]
            vectors[index] = hs[0].mean(dim=0).float().cpu().numpy()
            done[index] = True
        except Exception as e:
            failures.append({"recording_id": r["recording_id"], "error": f"{type(e).__name__}: {e}"})
        if index % 100 == 99 or index == len(rows)-1:
            vectors.flush()
            np.save(done_path, done)
            if failures:
                prior = read_csv(failures_path) if failures_path.exists() else []
                by_id = {x["recording_id"]: x for x in prior}
                by_id.update({x["recording_id"]: x for x in failures})
                write_csv(failures_path, list(by_id.values()), ["recording_id", "error"])
                failures.clear()
            print(f"Wav2Vec2 layer 12: {index+1}/{len(rows)}", flush=True)
    if not done.all():
        raise RuntimeError(f"Wav2Vec2 layer 12 incomplete for {int((~done).sum())} recordings; rerun to resume")
    if failures:
        write_csv(out / "wav2vec2_failures.csv", failures, ["recording_id", "error"])
        raise RuntimeError(f"Wav2Vec2 extraction failed for {len(failures)} recordings")
    X = np.asarray(vectors, dtype=np.float32)
    if X.shape != (len(ids), 768):
        raise RuntimeError(f"Wav2Vec2 layer 12 unexpected shape {X.shape}")
    np.savez_compressed(path, recording_ids=np.asarray(ids), embeddings=X)
    save_json(out / "wav2vec2_config.json", {"model": name, "revision": getattr(model.config, "_commit_hash", None),
              "layer": 12, "pooling": "mean over unpadded valid frames; one waveform per forward pass",
              "sample_rate_input": 16000, "sample_rate_handling": "librosa.load(sr=16000, mono=True)",
              "device": "cuda", "shape": list(X.shape), "row_mapping": "recording_ids array"})
    del model, processor
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return X


def evaluate(rows, folds, text, audio, gpu, out):
    import cupy as cp
    from cuml.svm import SVC
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    ids = [r["recording_id"] for r in rows]
    if text.shape != (len(ids), 768) or audio.shape != (len(ids), 768):
        raise RuntimeError("Feature shape mismatch before alignment")
    if not np.isfinite(text).all() or not np.isfinite(audio).all():
        raise RuntimeError("Non-finite feature values")
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    speakers = np.asarray([r["speaker"] for r in rows])
    feature_sets = {"labse_text": text, "wav2vec2_layer12_audio": audio,
                    "fused_labse_then_wav2vec2_layer12": np.concatenate([text, audio], axis=1)}
    save_json(out / "feature_alignment.json", {"recordings": len(ids), "recording_ids_unique": len(set(ids)) == len(ids),
              "text_shape": list(text.shape), "audio_shape": list(audio.shape),
              "fused_shape": list(feature_sets["fused_labse_then_wav2vec2_layer12"].shape),
              "row_mapping": "recording_id", "speakers": sorted(set(speakers.tolist()))})
    pred_rows, fold_rows = [], []
    fold_checkpoint_dir = out / "fold_checkpoints"
    fold_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for feature_name, X in feature_sets.items():
        D = X.shape[1]
        for fold_i, (fold_id, assignment) in enumerate(sorted(folds.items()), 1):
            checkpoint = fold_checkpoint_dir / f"{feature_name}__{fold_id}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                fold_rows.append(saved["metrics"])
                pred_rows.extend(saved["predictions"])
                if fold_i % 9 == 0:
                    print(f"{feature_name}: fold {fold_i}/81 (checkpoint reused)", flush=True)
                continue
            test_speakers = {s for s, split in assignment.items() if split == "test"}
            te = np.isin(speakers, list(test_speakers))
            tr = ~te
            if set(speakers[te]) != test_speakers or set(speakers[tr]) != set(ROSTER)-test_speakers:
                raise RuntimeError(f"Speaker split leakage or missing recordings in {fold_id}")
            # Standardize using training observations only; gamma uses that same matrix.
            mean = X[tr].mean(axis=0)
            scale = X[tr].std(axis=0)
            scale[scale == 0] = 1.0
            Xtr = ((X[tr] - mean) / scale).astype(np.float32)
            Xte = ((X[te] - mean) / scale).astype(np.float32)
            variance = float(Xtr.var())
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError(f"Invalid training variance in {feature_name}/{fold_id}: {variance}")
            gamma = 1.0 / (D * variance)
            yp = cp.asnumpy(ovo_gpu_predict(Xtr, labels[tr], Xte, n_classes=4,
                                            gamma=gamma, cp=cp, SVC=SVC)).astype(np.int32)
            yt = labels[te]
            cm = confusion_matrix(yt, yp, labels=list(range(4)))
            fold_acc = float(accuracy_score(yt, yp))
            fold_f1 = float(f1_score(yt, yp, labels=list(range(4)), average="macro", zero_division=0))
            fold_rows.append({"feature_set": feature_name, "fold_id": fold_id,
                              "train_variance": variance, "gamma": gamma,
                              "accuracy": fold_acc, "macro_f1": fold_f1,
                              "n_train": int(tr.sum()), "n_test": int(te.sum()),
                              "test_speakers": ";".join(sorted(test_speakers))})
            this_fold_predictions = []
            for row, y0, y1 in zip(np.asarray(rows, dtype=object)[te], yt, yp):
                this_fold_predictions.append({"feature_set": feature_name, "fold_id": fold_id,
                                              "recording_id": row["recording_id"], "speaker": row["speaker"],
                                              "true_label": CLASSES[int(y0)], "predicted_label": CLASSES[int(y1)]})
            pred_rows.extend(this_fold_predictions)
            save_json(checkpoint, {"metrics": fold_rows[-1], "predictions": this_fold_predictions})
            if fold_i % 9 == 0:
                print(f"{feature_name}: fold {fold_i}/81", flush=True)
        print(f"Finished {feature_name}", flush=True)
    write_csv(out / "fold_metrics.csv", fold_rows, list(fold_rows[0]))
    write_csv(out / "predictions.csv", pred_rows, list(pred_rows[0]))
    summaries = {}
    for feature_name in feature_sets:
        subset = [p for p in pred_rows if p["feature_set"] == feature_name]
        yt = np.asarray([CLASSES.index(p["true_label"]) for p in subset])
        yp = np.asarray([CLASSES.index(p["predicted_label"]) for p in subset])
        cm = confusion_matrix(yt, yp, labels=list(range(4)))
        precision, recall, f1, _ = precision_recall_fscore_support(yt, yp, labels=list(range(4)), zero_division=0)
        fm = [x for x in fold_rows if x["feature_set"] == feature_name]
        per_speaker = {}
        for speaker in sorted(ROSTER):
            ix = np.asarray([p["speaker"] == speaker for p in subset])
            speaker_fold_acc = []
            for fold_id in sorted({p["fold_id"] for p in subset}):
                fi = np.asarray([p["fold_id"] == fold_id and p["speaker"] == speaker for p in subset])
                if fi.any():
                    speaker_fold_acc.append(float(np.mean(yt[fi] == yp[fi])))
            per_speaker[speaker] = {"severity": ROSTER[speaker],
                                    "pooled_accuracy": float(np.mean(yt[ix] == yp[ix])),
                                    "mean_accuracy_across_heldout_folds": float(np.mean(speaker_fold_acc)),
                                    "std_accuracy_across_heldout_folds": float(np.std(speaker_fold_acc)),
                                    "heldout_fold_count": len(speaker_fold_acc)}
        summaries[feature_name] = {
            "mean_fold_accuracy": float(np.mean([x["accuracy"] for x in fm])),
            "std_fold_accuracy": float(np.std([x["accuracy"] for x in fm])),
            "pooled_accuracy": float(accuracy_score(yt, yp)),
            "pooled_macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                               "f1": float(f1[i]), "class_accuracy": float(recall[i])} for i, c in enumerate(CLASSES)},
            "confusion_matrix_labels": CLASSES, "pooled_confusion_matrix": cm.tolist(),
            "per_speaker_accuracy": per_speaker,
            "mean_accuracy_reaches_49_percent": float(np.mean([x["accuracy"] for x in fm])) >= 0.49,
            "interpretation": "81 repeated speaker combinations over 12 speakers; folds are not independent speakers.",
        }
    save_json(out / "summary_metrics.json", summaries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="perform/resume extraction and evaluation; default is preflight only")
    ap.add_argument("--output-root", default=str(ROOT / "results" / "m6_severity"))
    ap.add_argument("--run-name", help="new output directory name; must not already exist")
    ap.add_argument("--resume", help="resume an existing experiment directory")
    args = ap.parse_args()
    rows, folds = validate_inputs()
    gpu = gpu_preflight()
    print(f"Preflight passed: {len(rows)} roster recordings; 81 folds; {gpu['device']}; {gpu['svm_backend']} fit/predict OK")
    if not args.run:
        print("No experiment started. Add --run to begin.")
        return
    if args.resume:
        out = Path(args.resume).resolve()
        if not out.is_dir() or not (out / "configuration.json").is_file():
            raise RuntimeError(f"Resume directory lacks configuration.json: {out}")
        prior = json.loads((out / "configuration.json").read_text(encoding="utf-8"))
        id_hash = hashlib.sha256("\n".join(r["recording_id"] for r in rows).encode()).hexdigest()
        expected_svm = {"backend": "cuML", "kernel": "rbf", "C": 1,
                        "gamma": "1/(D * variance(training features))", "scaling": "training-fold z-score",
                        "multiclass": "six binary SVCs, one-vs-one majority vote"}
        old_svm = prior.get("svm", {})
        if (prior.get("recording_count") != len(rows) or prior.get("recording_ids_sha256") != id_hash
                or prior.get("roster") != ROSTER or prior.get("fold_manifest") != str(FOLDS)
                or prior.get("wav2vec_layer") != 12
                or any(old_svm.get(k) != v for k, v in expected_svm.items() if k != "multiclass")
                or old_svm.get("multiclass", "six binary SVCs, one-vs-one majority vote") != expected_svm["multiclass"]):
            raise RuntimeError("Resume configuration does not match current M6 manifest/roster/folds")
        prior["svm"] = expected_svm
        save_json(out / "configuration.json", prior)
    else:
        out = create_run_dir(args.output_root, args.run_name)
    configuration = {
        "created_at": dt.datetime.now().astimezone().isoformat(), "project_root": str(ROOT),
        "manifest": str(MANIFEST), "speaker_metadata": str(SPEAKERS), "fold_manifest": str(FOLDS),
        "roster": ROSTER, "classes": CLASSES, "recording_count": len(rows),
        "recording_ids_sha256": hashlib.sha256("\n".join(r["recording_id"] for r in rows).encode()).hexdigest(),
        "whisper_model": "openai/whisper-medium", "whisper_language": "English", "whisper_task": "transcribe",
        "labse_model": "sentence-transformers/LaBSE", "wav2vec_model": "facebook/wav2vec2-base-960h",
        "wav2vec_layer": 12, "svm": {"backend": "cuML", "kernel": "rbf", "C": 1,
                                      "gamma": "1/(D * variance(training features))", "scaling": "training-fold z-score",
                                      "multiclass": "six binary SVCs, one-vs-one majority vote"},
        "gpu": gpu, "python": sys.version, "platform": platform.platform(),
        "packages": {p: pkg_version(p) for p in ["torch", "transformers", "librosa", "sentence-transformers", "cuml", "cupy", "numpy", "scikit-learn"]},
    }
    if not args.resume:
        save_json(out / "configuration.json", configuration)
        write_csv(out / "recording_manifest.csv", rows, list(rows[0]))
        write_csv(out / "fold_manifest.csv", read_csv(FOLDS), list(read_csv(FOLDS)[0]))
    print(f"Run directory: {out}", flush=True)
    tr_path = transcription_phase(rows, out)
    text = embedding_phase(rows, tr_path, out)
    audio = audio_phase(rows, out)
    evaluate(rows, folds, text, audio, gpu, out)
    print(f"Completed. Results: {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)
