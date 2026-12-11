"""
STEP 0a -- build the UA-Speech utterance manifest.

Walks the UA-Speech mic-M6 recordings for all 28 speakers across blocks
B1-B3 and writes one row per utterance to data/manifest_uaspeech.csv.
Expects ~21,420 utterances. Filename convention:
    <speaker>_<block>_<word_tag>_M6.wav   e.g. F02_B1_C10_M6.wav
"""

import os
import sys
import csv
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_uaspeech import (
    DYSARTHRIC_AUDIO_DIR, CONTROL_AUDIO_DIR,
    DYSARTHRIC_SPEAKERS, CONTROL_SPEAKERS,
    MICROPHONE, BLOCKS, DETECTION_LABELS, MANIFEST_PATH,
)


def collect(audio_root, speaker, label):
    rows = []
    sdir = os.path.join(audio_root, speaker)
    for block in BLOCKS:
        pattern = os.path.join(sdir, f"{speaker}_{block}_*_{MICROPHONE}.wav")
        for fp in sorted(glob.glob(pattern)):
            fn = os.path.basename(fp)
            word_tag = fn[len(f"{speaker}_{block}_"):-len(f"_{MICROPHONE}.wav")]
            rows.append({"filepath": fp, "speaker": speaker, "block": block,
                         "word_tag": word_tag, "detection_label": label})
    return rows


def build():
    rows = []
    for s in DYSARTHRIC_SPEAKERS:
        r = collect(DYSARTHRIC_AUDIO_DIR, s, DETECTION_LABELS["dysarthric"])
        if not r:
            print(f"[WARN] no {MICROPHONE} files for dysarthric speaker {s}")
        rows += r
    for s in CONTROL_SPEAKERS:
        r = collect(CONTROL_AUDIO_DIR, s, DETECTION_LABELS["control"])
        if not r:
            print(f"[WARN] no {MICROPHONE} files for control speaker {s}")
        rows += r

    with open(MANIFEST_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filepath", "speaker", "block",
                                          "word_tag", "detection_label"])
        w.writeheader()
        w.writerows(rows)

    n_spk = len(set(r["speaker"] for r in rows))
    n_dys = sum(r["detection_label"] == 1 for r in rows)
    print(f"Manifest -> {MANIFEST_PATH}")
    print(f"  speakers {n_spk}/28   utterances {len(rows)}   "
          f"(dysarthric {n_dys} / control {len(rows)-n_dys})")
    missing = set(DYSARTHRIC_SPEAKERS + CONTROL_SPEAKERS) - set(r["speaker"] for r in rows)
    if missing:
        print(f"  [WARN] missing speakers entirely: {sorted(missing)}")


if __name__ == "__main__":
    build()
