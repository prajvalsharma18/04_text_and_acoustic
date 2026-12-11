"""
STEP 2b -- UA-Speech severity, 4-class layer-wise SVM ablation.

Leave-one-speaker-per-class-out over the 12 balanced severity speakers
(Sec 3.3): 3*3*3*3 = 81 iterations, one held-out speaker from each of the
4 classes per iteration. One-vs-one RBF-SVM (C=1, gamma=scale), z-score fit
on the training fold only. Chance = 25%.

Reports mean balanced accuracy (mean of the 4 class recalls per iteration,
averaged over 81 iterations -- Fig. 3's axis) plus per-class accuracies.

Reads the SAME cache as detection (cache/uaspeech_wav2vec/). No GPU, no
re-extraction. Writes results/uaspeech/uaspeech_severity.json.
"""

import os
import re
import sys
import json
import time
import argparse
from itertools import product

import numpy as np
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_uaspeech import (
    CACHE_DIR, RESULTS_DIR, SVM_C, SVM_KERNEL, SVM_GAMMA,
    SEVERITY_SPEAKERS, SEVERITY_CLASS_ORDER, SEVERITY_LABELS,
    SEVERITY_EXCLUDED_SPEAKERS, SEVERITY_N_ITERATIONS,
)

N_JOBS = int(os.environ.get("N_JOBS", os.environ.get("NCPUS", 8)))
SVM_CACHE_MB = 1000
SPK2LABEL = {s: SEVERITY_LABELS[c] for c, ss in SEVERITY_SPEAKERS.items() for s in ss}


def load_cache(cache_dir):
    speakers = np.load(os.path.join(cache_dir, "speakers.npy"), allow_pickle=True)
    keep = np.array([s in SPK2LABEL for s in speakers])
    spk = speakers[keep]
    y = np.array([SPK2LABEL[s] for s in spk])
    assert set(spk) == set(SPK2LABEL), f"missing {set(SPK2LABEL) - set(spk)}"
    for s in SEVERITY_EXCLUDED_SPEAKERS:
        assert s not in set(spk), f"excluded speaker {s} leaked into the data"
    ids = sorted(int(m.group(1)) for m in
                 (re.fullmatch(r"layer_(\d+)\.npy", f) for f in os.listdir(cache_dir)) if m)
    layers = {l: np.load(os.path.join(cache_dir, f"layer_{l}.npy"))[keep] for l in ids}
    return spk, y, layers


def build_folds():
    folds = list(product(*[SEVERITY_SPEAKERS[c] for c in SEVERITY_CLASS_ORDER]))
    assert len(folds) == SEVERITY_N_ITERATIONS, \
        f"expected {SEVERITY_N_ITERATIONS} folds, built {len(folds)}"
    return folds


def severity_eval(X, y, speakers, folds):
    K = len(SEVERITY_CLASS_ORDER)

    def run_fold(test_spk):
        te = np.isin(speakers, test_spk)
        tr = ~te
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        clf = SVC(C=SVM_C, kernel=SVM_KERNEL, gamma=SVM_GAMMA,
                  decision_function_shape="ovo", cache_size=SVM_CACHE_MB)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        cm = confusion_matrix(y[te], pred, labels=list(range(K)))
        sup = cm.sum(axis=1)
        rec = np.divide(np.diag(cm), sup, out=np.full(K, np.nan, float), where=sup > 0)
        return rec, cm

    outs = Parallel(n_jobs=N_JOBS)(delayed(run_fold)(f) for f in folds)
    rec = np.vstack([o[0] for o in outs])
    cm_tot = np.sum([o[1] for o in outs], axis=0)
    per_iter = np.nanmean(rec, axis=1)
    return {
        "ACC": float(np.mean(per_iter)) * 100,
        "ACC_std": float(np.std(per_iter)) * 100,
        "class_acc": {c: float(np.nanmean(rec[:, i])) * 100
                      for i, c in enumerate(SEVERITY_CLASS_ORDER)},
        "confusion_matrix": cm_tot.tolist(),
        "n_iterations": int(len(folds)),
    }


def main(cache_dir, out_name):
    spk, y, layers = load_cache(cache_dir)
    folds = build_folds()
    print(f"UA-Speech severity: {len(spk)} utts, {len(set(spk))} speakers, "
          f"{len(folds)} folds, chance 25%, n_jobs={N_JOBS}", flush=True)
    out = os.path.join(RESULTS_DIR, out_name)
    results = json.load(open(out)) if os.path.exists(out) else {}
    for l in sorted(layers):
        key = f"wav2vec-{l}"
        if key in results:
            print(f"[{key}] already done, skipping", flush=True)
            continue
        print(f"\n[{key}] {len(folds)}-iteration severity eval ...", flush=True)
        t0 = time.time()
        m = severity_eval(layers[l], y, spk, folds)
        m["runtime_sec"] = round(time.time() - t0, 1)
        results[key] = m
        cw = "  ".join(f"{c}={m['class_acc'][c]:.1f}" for c in SEVERITY_CLASS_ORDER)
        print(f"  ACC={m['ACC']:.2f}%  ({cw})  [{m['runtime_sec']}s]", flush=True)
        json.dump(results, open(out, "w"), indent=2)
    best = max(results, key=lambda k: results[k]["ACC"])
    print(f"\nResults -> {out}", flush=True)
    print(f"Best layer: {best} (ACC={results[best]['ACC']:.2f}%), chance=25%", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--out", default="uaspeech_severity.json")
    a = ap.parse_args()
    main(a.cache_dir, a.out)
