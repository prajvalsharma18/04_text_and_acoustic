# Multimodal Speech Processing for Dysarthria Severity Classification

**Research Project | Speech Processing, Deep Learning & Machine Learning**

A speaker-independent multimodal machine learning framework for dysarthria severity classification using acoustic and linguistic representations extracted from speech recordings.

## Research Overview

Dysarthria is a motor speech disorder that affects speech production, intelligibility, and communication. This research investigates whether combining acoustic representations with speech-derived textual representations can improve automated dysarthria severity classification.

The research explores multiple deep learning architectures and classification approaches, including:

- **Whisper:** Automatic Speech Recognition (ASR) for speech transcription.
- **LaBSE:** Text embeddings extracted from Whisper-generated transcripts.
- **Wav2Vec2:** Deep acoustic representations extracted directly from speech.
- **HuBERT:** Self-supervised speech representation learning for acoustic feature extraction.
- **MLP:** Neural network-based classification models trained using extracted speech representations.
- **RBF-SVM:** Classification using acoustic and textual feature representations.

HuBERT-based representations and MLP models were also trained and subsequently used in later experimental stages of the research.

The primary objective is to investigate acoustic, linguistic, and multimodal representations for speaker-independent dysarthria severity classification.

## Key Experimental Result

| Metric | Result |
|---|---:|
| Fused mean accuracy (81 folds) | **49.31%** |
| Pooled accuracy | **49.31%** |
| Pooled Macro-F1 | **48.15%** |
| Fold standard deviation | 4.91 percentage points |
| Total recordings | 9,180 |
| Speakers | 12 |
| Severity classes | 4 |

The fused model exceeded the experimental target of 49% mean accuracy by 0.31 percentage points.

## Dataset

**UA-Speech Dataset – Microphone 6 (M6)**

The experiment uses 9,180 recordings from a validated 12-speaker roster.

| Severity category | Speakers |
|---|---|
| Very Low | F03, M04, M12 |
| Low | F02, M07, M16 |
| Medium | F04, M05, M11 |
| High | F05, M08, M10 |

Each speaker contributes 765 recordings.

### Classification Objective

A four-class classification task:

1. Very Low
2. Low
3. Medium
4. High

## System Architecture

```text
                  UA-Speech Audio
                  (9,180 recordings)
                          |
                 Preprocessing
                  Mono, 16 kHz
                          |
             +------------+------------+
             |                         |
        Acoustic Branch           Text Branch
             |                         |
       +-----+------+               Whisper
       |            |                  |
    Wav2Vec2      HuBERT           Transcription
       |            |                  |
  Layer 12      Acoustic              LaBSE
       |         Features                |
  Mean Pooling      |              Text Embedding
       |            |                  |
       +------------+------------------+
                          |
                  Feature Extraction
                          |
                   Model Training
                          |
              +-----------+-----------+
              |                       |
           RBF-SVM                   MLP
              |                       |
              +-----------+-----------+
                          |
              Speaker-Independent Evaluation
                          |
                 Severity Classification
```

*The diagram illustrates the broader research directions. The reported 49.31% result specifically corresponds to LaBSE + Wav2Vec2 Layer 12 fusion with RBF-SVM.*

## Methodology

### 1. Speech Transcription – Whisper

Model: `openai/whisper-medium`

- English transcription.
- 16 kHz mono audio input.
- Forced English transcription prompt.
- Maximum generated tokens: 128.
- Float16 inference on CUDA.

All 9,180 recordings were successfully transcribed.

### 2. Text Feature Extraction – LaBSE

Model: `sentence-transformers/LaBSE`

- Extracted 768-dimensional text representations.
- Used the configured SentenceTransformer pooling.
- No additional L2 normalization.
- Generated embeddings from Whisper-produced transcripts.

### 3. Acoustic Feature Extraction – Wav2Vec2

Model: `facebook/wav2vec2-base-960h`

- Used transformer Layer 12.
- Extracted 768-dimensional acoustic representations.
- Mean-pooled valid, unpadded frame embeddings.
- Processed mono audio at 16 kHz.

### 4. HuBERT-Based Speech Representation Learning

HuBERT was also explored as an additional self-supervised speech representation model.

- Investigated HuBERT-based acoustic feature representations.
- Trained HuBERT-based experimental models.
- Used these models in subsequent research experiments alongside the other speech-processing approaches.

HuBERT experimental configurations and individual performance metrics are not included in the reported 49.31% result.

### 5. MLP-Based Classification

Multilayer Perceptron (MLP) models were also trained as an alternative neural-network-based classification approach.

These models formed part of the subsequent experimental investigation into learning dysarthria severity representations from extracted speech features.

The reported 49.31% result belongs to the RBF-SVM fusion experiment, not the HuBERT or MLP experiments.

### 6. Multimodal Feature Fusion

The acoustic and textual representations were concatenated:

```python
fused_features = np.concatenate(
    [labse_embeddings, wav2vec2_embeddings],
    axis=1
)
```

| Feature representation | Dimensions |
|---|---:|
| LaBSE text embeddings | 768 |
| Wav2Vec2 acoustic embeddings | 768 |
| Fused representation | 1,536 |

### 7. Classification – RBF Support Vector Machine

Classifier: RBF Kernel SVM.

- Kernel: RBF
- C: 1
- Gamma: `scale`-equivalent training-fold calculation.
- Feature standardization: Z-score normalization.
- No hyperparameter tuning.

The scaler was fitted exclusively on training data within each fold to prevent preprocessing leakage.

For GPU execution, six binary SVC classifiers were used for the four-class task, followed by one-vs-one majority voting.

## Evaluation Strategy

### 81-Fold Speaker-Independent Evaluation

For every outer fold:

1. One speaker from each of the four severity classes was held out.
2. The four held-out speakers formed the test set.
3. The remaining eight speakers were used for training.
4. The model was evaluated on held-out recordings.
5. The process was repeated across all 81 speaker combinations.

The same evaluation folds were used for all three feature configurations.

**Important:** The 81 folds represent repeated combinations of 12 speakers, not 81 independent speakers.

## Experimental Results

### Feature Set Comparison

| Feature configuration | Mean accuracy ± SD | Pooled accuracy | Macro-F1 |
|---|---:|---:|---:|
| Text-only (LaBSE) | 45.37% ± 3.43 pp | 45.37% | 43.71% |
| Audio-only (Wav2Vec2 L12) | 44.73% ± 5.47 pp | 44.73% | 43.41% |
| **Fused (LaBSE + Wav2Vec2 L12)** | **49.31% ± 4.91 pp** | **49.31%** | **48.15%** |

### Fused Model: Class-Wise Performance

| Severity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Very Low | 61.97% | 64.83% | 63.37% |
| Low | 30.72% | 29.14% | 29.91% |
| Medium | 25.42% | 21.77% | 23.45% |
| High | 70.96% | 81.51% | 75.87% |

## Research Observations

1. Multimodal fusion achieved higher mean accuracy than either individual feature representation.
2. ASR-derived textual embeddings provided complementary information to direct acoustic embeddings.
3. HuBERT and MLP models extended the research into alternative speech representations and neural classification approaches.
4. Performance varied substantially between severity categories.
5. Low and Medium severity classification remain challenging.
6. Speaker-independent evaluation highlights the difficulty of generalizing across different speakers.

## Future Research Directions

- Investigate alternative acoustic transformer layers.
- Compare Wav2Vec2 and HuBERT representations.
- Explore alternative neural classification architectures.
- Evaluate different feature fusion strategies.
- Investigate class balancing and severity-aware learning.
- Improve ASR representations for dysarthric speech.
- Validate performance on additional speakers and independent datasets.

## Conclusion

This research investigates acoustic representation learning, speech transcription, multimodal feature fusion, and neural classification for dysarthria severity assessment.

The experimental work includes Wav2Vec2, HuBERT, Whisper, LaBSE, MLP and RBF-SVM approaches.

The completed LaBSE + Wav2Vec2 fusion experiment achieved **49.31% mean accuracy and 48.15% pooled Macro-F1** across the 81-fold speaker-held-out evaluation.

The research highlights the potential of combining acoustic and ASR-derived textual representations while identifying challenges in severity classification and speaker-independent generalization.

---

**Research Areas:** Speech Processing | Deep Learning | Self-Supervised Learning | Multimodal Machine Learning | Medical AI

**Dataset:** UA-Speech (Microphone 6)

**Models Explored:** Whisper-medium, LaBSE, Wav2Vec2, HuBERT, MLP, RBF-SVM
**Models used:** `openai/whisper-medium` (ASR) and `sentence-transformers/LaBSE`
(text embedding) — both download from Hugging Face on first run; no extra
packages beyond `requirements.txt`.

