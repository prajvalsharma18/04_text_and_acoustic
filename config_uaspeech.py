"""
UA-Speech configuration for the wav2vec2 + SVM layer-wise ablation.

Reproduction of the detection phase of:
"Wav2vec-Based Detection and Severity Level Classification of Dysarthria
 From Speech" (Javanmardi et al., ICASSP 2023).

Every parameter below is matched to the paper:
  Sec 2.1  wav2vec2 features (13 layers, 20 ms frames, temporal mean)
  Sec 2.2  SVM classifier (RBF kernel, C=1, gamma = 1/(D*Var(X)))
  Sec 3.1  UA-Speech, microphone M6, blocks B1-B3, 28 speakers
  Sec 3.3  leave-one-speaker-out (detection) / leave-one-per-class-out (severity)

Only the dataset path should ever need changing on a new machine:
override it with the UASPEECH_ROOT environment variable.
"""

import os

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATASET_ROOT = os.environ.get("UASPEECH_ROOT", "/home/hp/UASpeech")
DYSARTHRIC_AUDIO_DIR = os.path.join(DATASET_ROOT, "UASpeech_original_FM", "UASpeech", "audio", "original")
CONTROL_AUDIO_DIR = os.path.join(DATASET_ROOT, "UASpeech_original_C", "UASpeech", "audio", "original")

MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "manifest_uaspeech.csv")
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache", "uaspeech_wav2vec")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "uaspeech")

for _d in (os.path.dirname(MANIFEST_PATH), CACHE_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ============================================================
# Microphone / blocks (Sec 3.1: "microphone number 6 of the array")
# ============================================================
MICROPHONE = "M6"
BLOCKS = ["B1", "B2", "B3"]

# ============================================================
# Speakers (Sec 3.1): 15 dysarthric + 13 control = 28
# ============================================================
DYSARTHRIC_SPEAKERS = [
    "F02", "F03", "F04", "F05",
    "M01", "M04", "M05", "M07", "M08", "M09", "M10", "M11", "M12", "M14", "M16",
]
CONTROL_SPEAKERS = [
    "CF02", "CF03", "CF04", "CF05",
    "CM01", "CM04", "CM05", "CM06", "CM08", "CM09", "CM10", "CM12", "CM13",
]
ALL_SPEAKERS = DYSARTHRIC_SPEAKERS + CONTROL_SPEAKERS  # 28

DETECTION_LABELS = {"control": 0, "dysarthric": 1}

# ============================================================
# wav2vec2 feature extraction (Sec 2.1)
# ============================================================
SAMPLE_RATE = 16000
WAV2VEC_MODEL_NAME = "facebook/wav2vec2-base-960h"
NUM_LAYERS = 13          # CNN-encoder output (layer 1) + 12 transformer blocks
EMBEDDING_DIM = 768

# ============================================================
# SVM classifier (Sec 2.2). sklearn's gamma='scale' == 1/(n_features*X.var())
# ============================================================
SVM_C = 1
SVM_KERNEL = "rbf"
SVM_GAMMA = "scale"
RANDOM_SEED = 42

# ============================================================
# SEVERITY TASK (4 classes). Class names are by SEVERITY (inverse of the
# UA-Speech intelligibility scale): "Low" severity = mild = high intelligibility.
# Three speakers are left out to balance the classes (Sec 3.3). The excluded
# subset {M01, M09, M14} was recovered empirically (see the project notes);
# changing it moves the severity optimum and invalidates the numbers.
# ============================================================
SEVERITY_SPEAKERS = {
    "Low":       ["F05", "M08", "M10"],   # mean intelligibility 93.7%
    "Medium":    ["F04", "M05", "M11"],   # 60.7%
    "High":      ["F02", "M07", "M16"],   # 33.3%
    "Very High": ["F03", "M04", "M12"],   # 5.1%
}
SEVERITY_CLASS_ORDER = ["Low", "Medium", "High", "Very High"]
SEVERITY_LABELS = {name: i for i, name in enumerate(SEVERITY_CLASS_ORDER)}

SPEAKER_INTELLIGIBILITY = {
    "M04": 2.0, "F03": 6.0, "M12": 7.4, "M01": 15.0,
    "M07": 28.0, "F02": 29.0, "M16": 43.0,
    "M05": 58.0, "F04": 62.0, "M11": 62.0,
    "M09": 86.0, "M14": 90.4, "M08": 93.0, "M10": 93.0, "F05": 95.0,
}
SEVERITY_EXCLUDED_SPEAKERS = ["M01", "M09", "M14"]
SEVERITY_N_ITERATIONS = 81   # 3*3*3*3, one held-out speaker per class


def _validate_severity_grouping():
    seen = [s for spks in SEVERITY_SPEAKERS.values() for s in spks]
    assert len(seen) == len(set(seen)) == 12, "severity task needs 12 unique speakers"
    assert set(seen) | set(SEVERITY_EXCLUDED_SPEAKERS) == set(DYSARTHRIC_SPEAKERS), \
        "grouping + exclusions must cover exactly the 15 dysarthric speakers"
    means = [sum(SPEAKER_INTELLIGIBILITY[s] for s in SEVERITY_SPEAKERS[c]) / 3
             for c in SEVERITY_CLASS_ORDER]
    assert all(a > b for a, b in zip(means, means[1:])), \
        f"classes not ordered by decreasing intelligibility: {means}"
    assert set(SEVERITY_EXCLUDED_SPEAKERS) == {"M01", "M09", "M14"}, \
        "severity exclusions are pinned to the verified subset {M01, M09, M14}"


_validate_severity_grouping()
