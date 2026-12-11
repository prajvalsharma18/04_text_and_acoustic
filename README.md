# wav2vec2 + SVM — layer-wise ablation for dysarthria detection & severity

Code to reproduce the **wav2vec2 + SVM** experiments on **UA-Speech** and
**TORGO**. For each of the 13 wav2vec2 layers we mean-pool the frame embeddings
and train an RBF-SVM under a leave-one-speaker-out protocol, then report the
accuracy of every layer so you can see which layer is best.

This folder is **code only** — you run the whole pipeline on your own machine
and it produces the numbers. Nothing is precomputed.

Pipeline (same for both corpora):

```
audio ──► manifest (CSV) ──► wav2vec2 features (13 layers, cached) ──► SVM sweep ──► JSON results ──► tables
          step 0              step 1  (GPU, once)                     steps 2 / 3    step 4
```

- **Detection** = binary (dysarthric vs control), leave-one-speaker-out.
- **Severity** = multi-class, leave-one-speaker-per-class-out. UA-Speech is
  4-class (chance 25%); TORGO is 3-class (chance 33.3%).
- Both tasks read the **same** feature cache — features are extracted once.

---

## 1. What you need

| Requirement | Detail |
|---|---|
| OS / hardware | Linux with an NVIDIA GPU (extraction was developed on an RTX 4060). |
| Python | 3.13 (any 3.10+ is fine) |
| GPU | Needed only for step 1 (feature extraction). Steps 2–4 are CPU-only. |
| Packages | `pip install -r requirements.txt` |
| UA-Speech audio | default `/home/hp/UASpeech` — override with `UASPEECH_ROOT` ([§6](#6-changing-dataset-paths)) |
| TORGO audio | default `/home/hp/Desktop/TORGO` + source manifest `/home/hp/severity_classifier/data/torgo_severity_manifest_bothmic.csv` — override with `TORGO_AUDIO_ROOT` / `TORGO_SRC` |

Install:

```bash
cd w2v_svm_repro
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

---

## 2. Folder layout

```
w2v_svm_repro/
├── README.md                     ← you are here
├── requirements.txt              ← package versions
├── config_uaspeech.py            ← all UA-Speech settings (paths, speakers, SVM params)
├── config_torgo.py               ← all TORGO settings
│
├── 0_build_manifests.sh          ← STEP 0: build both manifests
├── 1_extract_features.sh         ← STEP 1: extract wav2vec2 features (GPU, run once)
├── 2_run_uaspeech_svm.sh         ← STEP 2: UA-Speech SVM sweep (detection + severity)
├── 3_run_torgo_svm.sh            ← STEP 3: TORGO SVM sweep (detection + severity)
├── 4_show_results.sh             ← STEP 4: print the layer-wise tables
├── 5_run_uaspeech_fusion.sh      ← STEP 5 (optional): LaBSE + wav2vec2 fusion, UA-Speech
│
└── src/                          ← the Python each script calls (see §5, §8)
    ├── build_manifest_uaspeech.py
    ├── build_manifest_torgo.py
    ├── extract_wav2vec.py
    ├── eval_uaspeech_detection.py
    ├── eval_uaspeech_severity.py
    ├── eval_torgo_detection.py
    ├── eval_torgo_severity.py
    ├── transcribe_whisper.py     ← fusion: Whisper ASR transcripts
    ├── extract_labse.py          ← fusion: LaBSE text embeddings
    ├── fuse_caches.py            ← fusion: concatenate acoustic || text
    └── show_results.py
```

Running the pipeline creates three more folders: `data/` (manifests, step 0),
`cache/` (features, step 1), and `results/` (your JSON numbers, steps 2–3).

**The numbered `.sh` files are what you run, top to bottom.** Everything in
`src/` is a library those scripts call; [§5](#5-running-each-script-by-hand)
shows how to run any single piece on its own.

---

## 3. Quick start (run everything in order)

```bash
cd w2v_svm_repro
bash 0_build_manifests.sh      # seconds   — writes data/*.csv
bash 1_extract_features.sh     # ~30–40 min UA + ~2 min TORGO on the GPU (run ONCE)
bash 2_run_uaspeech_svm.sh     # minutes   — writes results/uaspeech/*.json
bash 3_run_torgo_svm.sh        # minutes   — writes results/torgo/*.json
bash 4_show_results.sh         # prints every layer-wise table + the best layer
```

Step 1 only needs to run once (its feature cache is reused by both tasks).
Steps 2–4 can be re-run freely. The sweeps are **resumable** — if a run is
interrupted, re-running it skips the layers already written and continues.

---

## 4. What each numbered step does

### STEP 0 — `0_build_manifests.sh`
Builds one CSV per corpus listing every utterance and its labels. No GPU.
- `data/manifest_uaspeech.csv` — ~21,420 rows, 28 speakers (mic M6, blocks B1–B3)
- `data/manifest_torgo.csv` — ~8,676 rows, 15 speakers (array mic only)

Check the printed speaker/utterance counts. If you see `[WARN] ... not found`,
your dataset paths are wrong — fix them ([§6](#6-changing-dataset-paths)) before
continuing.

### STEP 1 — `1_extract_features.sh`  *(GPU, run once)*
Loads frozen `facebook/wav2vec2-base-960h` and, for every utterance, saves the
mean-pooled 768-d embedding from **all 13 layers** (CNN encoder output + 12
transformer blocks) in a single forward pass. Writes:
- `cache/uaspeech_wav2vec/layer_1.npy … layer_13.npy` (+ `speakers.npy`, `detection_labels.npy`)
- `cache/torgo_wav2vec/layer_1.npy … layer_13.npy` (+ labels, severity classes)

This is the only slow, GPU-bound step. Both the detection and severity sweeps
read this cache, so there is **no re-extraction** between tasks.

### STEP 2 — `2_run_uaspeech_svm.sh`  *(CPU)*
Runs the UA-Speech SVM sweep over all 13 cached layers:
- **2a detection** → `results/uaspeech/uaspeech_detection.json` (28-fold LOSO)
- **2b severity** → `results/uaspeech/uaspeech_severity.json` (81-iteration, 4-class)

### STEP 3 — `3_run_torgo_svm.sh`  *(CPU)*
Same sweep for TORGO:
- **3a detection** → `results/torgo/torgo_detection.json` (15-fold LOSO)
- **3b severity** → `results/torgo/torgo_severity.json` (18-iteration, 3-class)

### STEP 4 — `4_show_results.sh`
Prints a per-layer table for each task and marks the best layer.

> **Parallelism.** Steps 2–4 use all CPU cores by default. To limit it:
> `N_JOBS=8 bash 2_run_uaspeech_svm.sh`.

---

## 5. Running each script by hand

The `.sh` files are thin wrappers. To run a single corpus or a single task,
call the underlying Python from the repo root. Every script takes `--help`.

**UA-Speech**
```bash
# step 0 — manifest
python3 src/build_manifest_uaspeech.py

# step 1 — features (GPU)
python3 src/extract_wav2vec.py \
    --manifest data/manifest_uaspeech.csv \
    --cache-dir cache/uaspeech_wav2vec

# step 2 — SVM sweeps (CPU); N_JOBS controls parallel folds
N_JOBS=8 python3 src/eval_uaspeech_detection.py     # -> results/uaspeech/uaspeech_detection.json
N_JOBS=8 python3 src/eval_uaspeech_severity.py      # -> results/uaspeech/uaspeech_severity.json
```

**TORGO**
```bash
# step 0 — manifest
python3 src/build_manifest_torgo.py

# step 1 — features (GPU)
python3 src/extract_wav2vec.py \
    --manifest data/manifest_torgo.csv \
    --cache-dir cache/torgo_wav2vec

# step 2 — SVM sweeps (CPU)
N_JOBS=8 python3 src/eval_torgo_detection.py        # -> results/torgo/torgo_detection.json
N_JOBS=8 python3 src/eval_torgo_severity.py         # -> results/torgo/torgo_severity.json
```

**Inspect**
```bash
python3 src/show_results.py        # prints every table found under results/
```

| `src/` file | Role | Reads | Writes |
|---|---|---|---|
| `build_manifest_uaspeech.py` | list UA-Speech utterances | UA-Speech audio | `data/manifest_uaspeech.csv` |
| `build_manifest_torgo.py` | list TORGO array-mic utterances | TORGO source manifest + audio | `data/manifest_torgo.csv` |
| `extract_wav2vec.py` | wav2vec2 feature extraction (both corpora) | a manifest | a `cache/<...>/` dir |
| `eval_uaspeech_detection.py` | 28-fold LOSO binary SVM | `cache/uaspeech_wav2vec` | `results/uaspeech/uaspeech_detection.json` |
| `eval_uaspeech_severity.py` | 81-iter 4-class SVM | `cache/uaspeech_wav2vec` | `results/uaspeech/uaspeech_severity.json` |
| `eval_torgo_detection.py` | 15-fold LOSO binary SVM | `cache/torgo_wav2vec` | `results/torgo/torgo_detection.json` |
| `eval_torgo_severity.py` | 18-iter 3-class SVM | `cache/torgo_wav2vec` | `results/torgo/torgo_severity.json` |
| `show_results.py` | print the layer-wise tables | `results/` | stdout |

Model / classifier settings (identical across both corpora) live in the two
config files: `facebook/wav2vec2-base-960h`, 13 layers, temporal mean pooling;
SVM with RBF kernel, `C=1`, `gamma='scale'`, z-score fit on the training fold
only.

---

## 6. Changing dataset paths

The scripts default to the lab machine's paths. On a machine where the data
lives elsewhere, set these environment variables before step 0 (and step 1) —
no code edits needed:

```bash
export UASPEECH_ROOT=/path/to/UASpeech
export TORGO_AUDIO_ROOT=/path/to/TORGO
export TORGO_SRC=/path/to/torgo_severity_manifest_bothmic.csv
```

Everything else (speaker lists, severity groupings, SVM parameters, fold counts)
is in `config_uaspeech.py` and `config_torgo.py`.

---

## 7. Notes & gotchas

- **Do not compare a UA-Speech number with a TORGO number.** Different corpora
  and protocols. TORGO detection reports both `ACC` (mean over folds) and
  `pooled_ACC` (pooled plain accuracy); quote **`pooled_ACC`** when comparing to
  Sapkota et al. Severity is 4-class on UA-Speech vs 3-class on TORGO (different
  chance levels: 25% vs 33.3%).
- **Severity reads the detection cache** — no second extraction. UA-Speech
  severity uses only the 12 balanced severity speakers (3 are excluded by
  design); TORGO severity uses the 8 dysarthric speakers.
- **Resumable.** Each eval writes its JSON after every layer and skips layers
  already present, so a killed job never loses completed work. To force a fresh
  run, delete that task's JSON under `results/`.
- `data/`, `cache/`, `results/` and `logs/` are generated by the pipeline and
  are git-ignored — the shared folder is code only.

---

## 8. Optional add-on — LaBSE + wav2vec2 fusion (UA-Speech)

This adds a **text channel** to the acoustic one and fuses them by
concatenation, then runs the same LOSO SVM:

```
detection : wav2vec2 layer 1  (768) || LaBSE(ASR transcript) (768) -> 1536-d
severity  : wav2vec2 layer 13 (768) || LaBSE(ASR transcript) (768) -> 1536-d
```

The text is the **Whisper ASR output**, not the known prompt. As intelligibility
falls the transcript degrades, so the text channel is an *indirect acoustic*
measure expressed as text — report it that way, not as evidence that linguistic
content carries the signal. UA-Speech only.

**Prerequisites:** run steps 0 and 1 first (fusion reuses `cache/uaspeech_wav2vec`
and `data/manifest_uaspeech.csv`). Then:

```bash
bash 5_run_uaspeech_fusion.sh
```

That one script runs four sub-steps in order (the first two are GPU):

| Sub-step | Script | Does | Output |
|---|---|---|---|
| **A** transcribe | `src/transcribe_whisper.py` | Whisper-medium ASR on every utterance (GPU, slow, once) | `data/whisper_transcripts.json` |
| **B** embed text | `src/extract_labse.py` | LaBSE (CLS + L2-norm) on the hypotheses (GPU, fast) | `cache/uaspeech_labse_asr/` |
| **C** fuse | `src/fuse_caches.py` | concat wav2vec2 L1‖LaBSE (detection) and L13‖LaBSE (severity) | `cache/uaspeech_fusion_det/`, `cache/uaspeech_fusion_sev/` |
| **D** classify | `src/eval_uaspeech_detection.py` / `eval_uaspeech_severity.py` | LOSO SVM on the fused caches | `results/uaspeech/uaspeech_fusion_detection.json`, `…_fusion_severity.json` |

Run the sub-steps by hand instead of the wrapper:

```bash
# A — transcribe (GPU, once)
python3 src/transcribe_whisper.py --manifest data/manifest_uaspeech.csv \
    --out data/whisper_transcripts.json

# B — LaBSE embeddings (GPU)
python3 src/extract_labse.py --manifest data/manifest_uaspeech.csv \
    --transcripts data/whisper_transcripts.json --cache-dir cache/uaspeech_labse_asr

# C — fuse (CPU)
python3 src/fuse_caches.py --acoustic-cache cache/uaspeech_wav2vec --acoustic-layer 1 \
    --text-cache cache/uaspeech_labse_asr --out-cache cache/uaspeech_fusion_det
python3 src/fuse_caches.py --acoustic-cache cache/uaspeech_wav2vec --acoustic-layer 13 \
    --text-cache cache/uaspeech_labse_asr --out-cache cache/uaspeech_fusion_sev

# D — SVM (CPU)
N_JOBS=8 python3 src/eval_uaspeech_detection.py --cache-dir cache/uaspeech_fusion_det \
    --out uaspeech_fusion_detection.json
N_JOBS=8 python3 src/eval_uaspeech_severity.py  --cache-dir cache/uaspeech_fusion_sev \
    --out uaspeech_fusion_severity.json
```

`bash 4_show_results.sh` picks up the two fusion JSONs automatically and prints
them alongside the acoustic-only tables.

**Models used:** `openai/whisper-medium` (ASR) and `sentence-transformers/LaBSE`
(text embedding) — both download from Hugging Face on first run; no extra
packages beyond `requirements.txt`.

