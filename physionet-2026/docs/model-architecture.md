# PhysioNet 2026 architecture proposal

This early design combines a model of 30-second epochs with a model of whole-night features. See the [implemented methods](model-comparison.md) and [source](../team_code.py) for the current version.

## 1. Prediction task

**Task:** Given a single-night polysomnography recording + demographics, predict whether the patient will be diagnosed with cognitive impairment (MCI, Alzheimer's, or dementia) 3–7 years in the future.

**Metric:** AUROC between patients with future CI and patients with no CI + ≥7 years follow-up.

**Critical constraints:**
- 622 labeled training samples (balanced 50/50)
- Validation/test from **completely different hospitals** (I0004, I0007) with 5–15% prevalence
- Variable channels, sampling rates, equipment across sites
- CAISR algorithmic annotations available on all sets (train/val/test)
- Human annotations only on training set
- Compute: 16 vCPU, 64 GB RAM, NVIDIA T4, 72h training / 24h inference

## 2. Candidate signals

These measurements motivated the feature set. The recordings alone cannot establish the proposed biological mechanisms.

| Signal | Inputs | Candidate features |
|---|---|---|
| Slow waves in N3 | Frontal EEG, sleep stages | Relative delta power (1–4 Hz), oscillations below 1 Hz, changes across cycles, N3 bout duration |
| Spindles in N2 | Central EEG, sleep stages | Spindles per minute, peak frequency, variation in duration, sigma/delta ratio |
| Arousals | ECG, arousal and stage annotations | Arousal clusters, heart rate changes, stage-specific variability, N3-to-wake transitions |
| Respiratory events | SpO₂, respiratory events and sleep stages | REM events and saturation nadirs, REM/NREM apnea–hypopnea index ratio, time below 90% saturation by stage |

## 3. Architecture Design

### 3.1 Overview

The system has two parallel processing heads that capture complementary information:

```
                    Raw PSG Recording
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
    ┌──────────────────┐   ┌──────────────────┐
    │   HEAD 1: MIL    │   │ HEAD 2: Tabular  │
    │  Epoch Attention  │   │  Stacked GBM     │
    │   Network         │   │  Ensemble        │
    └────────┬─────────┘   └────────┬─────────┘
             │                      │
             ▼                      ▼
         P_mil (scalar)        P_tab (scalar)
              │                      │
              └──────────┬───────────┘
                         ▼
                  α·P_mil + (1-α)·P_tab
                         │
                         ▼
                   Final Prediction
```

### 3.2 Gated attention over epochs

Each patient has one label. The model weights 30-second epochs before pooling them, so a brief cluster of arousals can contribute even when the whole-night average changes little.

#### 3.2.1 Per-Epoch Feature Vector (~35–40 features)

**Group A: Delta Integrity (8 features)**
Computed from EEG (frontal or central lead, downsampled to 64 Hz):
1. Relative delta power (1–4 Hz / 0.5–30 Hz)
2. Relative slow oscillation power (0.5–1 Hz / 0.5–30 Hz)
3. Delta peak frequency (Hz)
4. Delta continuity (autocorrelation at 1-second lag of delta-band envelope)
5. Spectral edge frequency (90th percentile cumulative power)
6. Delta/theta ratio (DAR)
7. Delta/alpha ratio
8. Spectral entropy (flatness — how "disordered" the spectrum is)

**Group B: Spindle & Thalamocortical Features (6 features)**
Computed from EEG (central lead, 64 Hz), primarily informative during N2:
9. Spindle present (binary: was a spindle detected in this epoch?)
10. Spindle count in epoch (0, 1, 2, ...)
11. Mean spindle peak frequency in epoch (Hz, 0 if no spindle)
12. Sigma/delta power ratio (proxy for spindle–slow-oscillation coupling)
13. Sigma relative power (12–16 Hz / total)
14. Hjorth mobility (EEG) — normalized frequency proxy

**Group C: Autonomic & Arousal (8 features)**
From CAISR arousal annotations + ECG-derived HRV:
15. Arousal present (binary from CAISR)
16. Instantaneous heart rate (bpm, mean within epoch, 0 if no ECG)
17. HR delta from previous epoch (change in heart rate)
18. RR interval std within epoch
19. Arousal × HR spike interaction (arousal present AND HR change > 10 bpm)
20. Hjorth mobility (ECG) — proxy for HRV complexity within epoch
21. Successive arousal count (how many consecutive epochs contain arousals)
22. Time since last arousal (epochs)

**Group D: Respiratory–Brain Coupling (6 features)**
From CAISR respiratory annotations + SpO2:
23. Respiratory event present (binary from CAISR)
24. Respiratory event type (one-hot or ordinal: 0/OA/CA/MA/HY/RERA)
25. SpO2 mean in epoch (0 if unavailable)
26. SpO2 nadir in epoch (0 if unavailable)
27. Respiratory event × REM flag (1 if resp event during REM epoch)
28. Respiratory event × N3 flag (1 if resp event during N3 epoch)

**Group E: Context & Position (8 features)**
From CAISR staging + temporal position:
29. Sleep stage (ordinal: 1=N3, 2=N2, 3=N1, 4=REM, 5=Wake)
30. CAISR stage probability: P(N3)
31. CAISR stage probability: P(N2)
32. CAISR stage probability: P(REM)
33. CAISR stage probability: P(Wake)
34. Elapsed time since sleep onset (normalized 0–1)
35. Sleep cycle number (1, 2, 3, 4+)
36. Limb movement present (binary from CAISR)

**Feature engineering notes:**
- All spectral features are RELATIVE (divided by total power). This normalizes out amplifier gain, electrode impedance, and equipment differences across sites.
- No absolute amplitudes, no raw signal statistics (std, MAV, RMS). These are site-specific.
- ECG features derived from R-R intervals, not waveform morphology. Intervals are equipment-independent.
- CAISR annotations are generated by the same algorithm on every site, making them inherently site-invariant.
- Missing channels (e.g., no ECG) → zero-fill the affected features. The MIL attention mechanism will naturally downweight epochs that consist mostly of zeros.

#### 3.2.2 Network Architecture

```
Input: bag of N epochs, each 35-40 features
         │
    ┌────┴────┐
    │ Shared  │  Linear(40, 128) → BatchNorm → ReLU → Dropout(0.3)
    │ Encoder │  Linear(128, 64) → BatchNorm → ReLU → Dropout(0.3)
    │   MLP   │
    └────┬────┘
         │
    N × 64-dim embeddings
         │
    ┌────┴────┐
    │  Gated  │  a = tanh(Linear(64, 32))     ← "what does this epoch represent?"
    │Attention│  b = sigmoid(Linear(64, 32))   ← "how relevant is it?"
    │         │  attention = softmax(Linear(a⊙b, 1))
    └────┬────┘
         │
    Weighted sum: bag_embedding = Σ(attention_i × embedding_i)
         │
    64-dim bag-level representation
         │
    ┌────┴────┐
    │  Class. │  Linear(64, 32) → ReLU → Dropout(0.5) → Linear(32, 1) → Sigmoid
    │  Head   │
    └────┬────┘
         │
    P_mil ∈ [0, 1]
```

**Parameter count:** ~20,000–30,000 total. This is intentionally tiny. With 622 bags, a larger network memorizes patient-specific patterns.

For an epoch embedding `h`, the sigmoid gate scales each component of `tanh(Vh)` between zero and one. The softmax normalizes scores across epochs.

`attention = softmax(W × (tanh(Vh) ⊙ sigmoid(Uh)))`

#### 3.2.3 Training Protocol

**Loss:** Binary cross-entropy on bag-level prediction.

**Regularization stack (all required at N=622):**
- Dropout 0.3 in encoder, 0.5 in classifier
- Weight decay 1e-3
- Early stopping on validation AUROC (patience 15–20 epochs)
- Gradient clipping (max norm 1.0)
- Bag-level augmentation: randomly drop 10–20% of epochs per bag during training (forces the model to not depend on any single epoch)

**Validation strategy:**
- Primary: Leave-One-Site-Out (LOSO). Train on sites A+B, validate on C. Rotate.
- Secondary: 5-fold stratified CV (less informative but faster iteration).
- Proposed inclusion criterion for the MIL head: LOSO AUROC above 0.60.

Estimated training time on a T4 was under 30 minutes for 500 epochs, assuming 622 patients, 800 sleep epochs per patient and 40 features.

### 3.3 Head 2: Tabular Stacked Ensemble

#### 3.3.1 Feature Set (~80–100 features)

**CAISR Sleep Architecture (20 features):**
- Stage percentages: N3%, N2%, N1%, REM%, Wake%
- Sleep efficiency, deep sleep %
- Fragmentation: transitions per hour
- Bout statistics: mean, std, max bout length
- N3-specific: mean N3 bout, N3 bout count
- REM latency (minutes)
- WASO, sleep onset latency
- Transition entropy (information-theoretic measure of sleep instability)
- Specific transition pair rates: Wake→N1/hr, N2→Wake/hr, REM→Wake/hr

**CAISR Event Indices (12 features):**
- AHI, arousal index, PLM index
- Respiratory subtype indices: OA, CA, MA, HY, RERA per hour
- Obstructive ratio (OA / AHI), central ratio (CA / AHI)

**CAISR Confidence Statistics (10 features):**
- Mean and std of P(Wake), P(N3), P(N2), P(N1), P(REM)
- These capture CAISR's uncertainty — uncertain staging may itself indicate abnormal sleep

**EEG Spectral (whole-night, 18 features per lead × 2 leads = 36):**
- Relative band power: SO, delta, theta, alpha, sigma, beta (6 values)
- Band power ratios: DAR, TAR, DTAR, sigma/delta, alpha/theta (5 values)
- Spectral edge 90%, spectral centroid, spectral entropy (3 values)
- Hjorth mobility and complexity (2 values)
- Peak frequency per band (selected bands only: delta, alpha peaks)

**EEG Per-Stage Spectral (24 features):**
- For N2, N3, REM, Wake: relative delta, theta, alpha, sigma + DAR + TAR (6 × 4 = 24)

**Spindle Features (3 features):**
- Whole-night density, mean duration, duration std

**HRV Features (10 features):**
- HR mean, HR std, HR CV, HR range
- SDNN, RMSSD, pNN50, SDSD
- RR skewness, RR kurtosis

**SpO2 Features (7 features):**
- Mean, min, std, % <90, % <88, desaturation events, T90

**Demographics (2 features):**
- Age, sex
- BMI explicitly excluded (site-confounded)

**EOG/EMG (4 features):**
- Hjorth mobility and complexity for EOG and chin EMG channels

**All features are site-invariant by construction:** relative power, ratios, counts per hour, intervals, binary presence/absence, or generated by the same CAISR algorithm on every site.

#### 3.3.2 Model Architecture

```
Feature matrix (622 × 100)
         │
    ┌────┴────────────────────────────────┐
    │         Layer 1: Base Models         │
    │                                      │
    │  LightGBM    XGBoost    ExtraTrees   │
    │  (5-fold     (5-fold     (5-fold     │
    │   OOF)        OOF)        OOF)       │
    └────┬──────────┬──────────┬──────────┘
         │          │          │
    OOF preds  OOF preds  OOF preds
         │          │          │
    ┌────┴──────────┴──────────┴──────────┐
    │      Layer 2: Blender               │
    │                                      │
    │   Ridge Logistic Regression          │
    │   (trained on 3 × OOF predictions)   │
    └─────────────┬────────────────────────┘
                  │
             P_tab ∈ [0, 1]
```

**Why stack instead of single GBM:**
- Three diverse algorithms capture different aspects of the data. GBMs learn sharp decision boundaries, ExtraTrees average over random splits, XGBoost uses second-order gradients.
- The ridge blender extracts consensus predictions and ignores model-specific noise.
- With 622 samples, any single model's predictions on a held-out fold have high variance. The stack reduces this variance.

**Hyperparameters (all heavily regularized for N=622):**

LightGBM:
- num_leaves: 16–24, max_depth: 4–5, learning_rate: 0.03
- feature_fraction: 0.5–0.6, bagging_fraction: 0.7
- min_child_samples: 15–20, lambda_l1: 0.5, lambda_l2: 2.0
- n_estimators: 800 with early stopping (patience 80)

XGBoost:
- max_depth: 4, learning_rate: 0.03
- colsample_bytree: 0.5, subsample: 0.7
- min_child_weight: 10, alpha: 0.5, lambda: 2.0
- n_estimators: 800 with early stopping

ExtraTrees:
- n_estimators: 500, max_depth: 8
- min_samples_leaf: 15, max_features: 0.5

Ridge Blender:
- C: 0.01 (very strong regularization)

### 3.4 Fusion

**Late fusion (recommended):**
```
P_final = α × P_mil + (1 - α) × P_tab
```

α is calibrated via LOSO cross-validation: for each site holdout, sweep α ∈ [0.0, 0.1, ..., 1.0] and pick the α that maximizes mean LOSO AUROC across all holdouts. Expected optimal α: 0.3–0.5.

**Feature fusion (optional upgrade):**
After MIL training, extract the 64-dim bag embedding for each patient. PCA-reduce to 10–15 dimensions. Concatenate with the tabular feature set. Re-train the stacked ensemble on the combined feature matrix.

This allows the GBM to discover interactions between the MIL-learned epoch-level patterns and the whole-night clinical features.

**Risk:** GBM may overfit to the MIL embedding if it's noisy. The PCA reduction mitigates this by removing low-variance dimensions.

## 4. Failure Modes & Mitigations

### 4.1 Site Shift (Highest Risk)

**What goes wrong:** Model learns hospital-specific patterns (equipment artifacts, channel naming, patient demographics) instead of biological signals. Manifests as high 5-fold CV AUROC but low LOSO AUROC.

**Detection:** Compare 5-fold AUROC vs. LOSO AUROC. Gap > 0.10 = site shift problem.

**Mitigations:**
- All features are relative/normalized (no absolute amplitudes)
- BMI excluded (demonstrated site-confound: r=0.41 with label, LOSO collapsed)
- CAISR annotations are algorithmically generated → identical pipeline on every site
- Domain-adversarial regularization (optional): add a site-prediction auxiliary head to the MIL encoder with gradient reversal. This explicitly punishes the encoder for producing embeddings that distinguish sites.
- Feature-level: compute all spectral features as ratios. Never use absolute power.
- Validation protocol: LOSO is the gating metric, not 5-fold CV.

### 4.2 MIL Overfitting (Medium Risk)

**What goes wrong:** With 622 bags, the MIL network memorizes patient-specific epoch patterns rather than learning generalizable pathological signatures.

**Detection:** Training AUROC converges to >0.95 while validation stagnates or decreases.

**Mitigations:**
- Network is intentionally tiny (20K params vs. 622 × 800 = 500K instances)
- Dropout 0.3 (encoder) + 0.5 (classifier)
- Weight decay 1e-3
- Early stopping on LOSO validation AUROC
- Epoch dropout augmentation: randomly remove 10–20% of epochs per bag per training iteration
- If MIL LOSO < 0.60 after full training: drop MIL head entirely, use only tabular

### 4.3 Missing Channels (High Probability, Medium Impact)

**What goes wrong:** Hidden test site (I0007) may lack ECG, or have SpO2 encoded differently, or use completely different EEG lead names.

**Detection:** Run the pipeline on the 10 supplementary I0007 samples BEFORE submitting.

**Mitigations:**
- Flexible EDF path finder (multiple naming patterns + fuzzy matching)
- Channel name standardization via channel_table.csv (already handles dozens of aliases)
- Zero-fill for missing modalities → MIL attention downweights uninformative epochs automatically
- Tabular head: GBMs handle missing features natively (route around absent features during tree splits)
- Redundant EEG channels: extract features from primary AND secondary leads (e.g., C3-M2 and F3-M2). If one is unavailable, the other still provides signal.

### 4.4 SpO2 Scaling/Encoding Issues (High Probability)

**What goes wrong:** Your EDA showed SpO2 (sao2) reading near zero for some patients. This can be: digital-to-physical unit conversion failure, channel miscoded, or sensor malfunction.

**Detection:** Check SpO2 value range across sites. Valid SpO2: 50–100. If values are 0–1 (normalized), multiply by 100. If values are near zero, the channel is broken.

**Mitigations:**
- Validate SpO2 range per patient: if median < 50 or max < 50, treat as missing
- Per-site calibration: check if SpO2 values for a site are consistently in a different range (0–1 vs. 0–100) and rescale
- If SpO2 is unreliable, respiratory features must rely entirely on CAISR respiratory annotations (event presence/type) without SpO2 magnitude

### 4.5 Class Imbalance at Test Time (High Probability)

**What goes wrong:** Training set is 50/50 balanced. Hidden test is 5–15% CI. Model calibration is wrong → threshold from training doesn't generalize.

**Detection:** N/A (you don't see test labels).

**Mitigations:**
- Use AUROC (threshold-free) as primary metric — not accuracy, F1, or confusion matrix
- For binary prediction output: use a threshold calibrated to expected 10% prevalence
- Output well-calibrated probabilities: after training, apply Platt scaling (logistic regression on OOF predictions) to calibrate probability outputs
- Do NOT use class_weight='balanced' or oversampling in the final model (training set is already balanced)

### 4.6 Feature Extraction Failure (Medium Probability)

**What goes wrong:** Some recordings are corrupted, extremely short, or have pathological artifacts that cause NaN/Inf in computed features (e.g., division by zero in power ratios, empty epoch after filtering).

**Detection:** Check for NaN/Inf in feature matrix before training.

**Mitigations:**
- Every feature extractor has an explicit zero-fill fallback path
- All divisions use max(denominator, 1e-12)
- Clip all features to reasonable physiological ranges after extraction
- GBMs handle sparse/zero features natively
- MIL encoder: BatchNorm in first layer handles scale variation

### 4.7 Temporal Alignment Between Signals and Annotations (Low Probability, High Impact)

**What goes wrong:** CAISR annotations are at 30-sec (stages), 0.5-sec (arousals), or 1-sec (resp/limb) resolution. Raw EEG is at 64–512 Hz. If the alignment between annotation timestamps and signal samples is off, per-epoch features will reference the wrong signal segment.

**Detection:** For one patient, manually verify that a CAISR N3-labeled epoch actually shows delta-dominant EEG.

**Mitigations:**
- Use CAISR epoch index × 30 × fs to compute signal start sample (this is the standard alignment)
- Verify on 2–3 patients per site before running batch extraction
- If alignment is off, check EDF start times and signal durations for clock drift

### 4.8 Tabular Head Dominance (Medium Probability)

**What goes wrong:** During fusion calibration, α goes to 0 (MIL ignored) because tabular head has higher validation AUROC. This isn't necessarily a failure — it may mean MIL didn't learn useful epoch-level patterns above what whole-night features capture.

**Detection:** Optimal α < 0.1 after calibration.

**Mitigations:**
- This is acceptable. The system degrades gracefully to tabular-only.
- Investigate whether MIL attention maps are biologically plausible before discarding. Even if MIL doesn't improve AUROC, its attention scores can provide interpretable evidence for the CinC paper.
- Try feature fusion (inject MIL bag embeddings into tabular) — the GBM may find useful interactions even if the MIL standalone prediction is weak.

## 5. Estimated compute requirements

| Component | Time Estimate | RAM | GPU |
|-----------|--------------|-----|-----|
| Epoch feature extraction (622 patients) | 20–40 min | ~4 GB peak | No |
| MIL training (100 epochs, LOSO) | 20–30 min | ~2 GB | Yes (T4) |
| Tabular feature extraction | 15–30 min | ~4 GB peak | No |
| Stacked ensemble training | 5–10 min | ~1 GB | No |
| Fusion calibration | 2 min | Minimal | No |
| **Total training** | **~2 hours** | **<10 GB peak** | **Minimal** |
| Inference per patient | ~3–5 sec | ~500 MB | Optional |
| **622 patients inference** | **~40 min** | **<2 GB** | **No** |

## 6. Planning estimates

These AUROCs were used for planning. Do not cite them as held-out test results. LOSO means leaving one site out.

| Configuration | 5-Fold CV AUROC | LOSO AUROC | Notes |
|---------------|----------------|------------|-------|
| Current baseline (demo + engineered) | 0.77 | 0.52–0.61 | BMI-dominated, site-confounded |
| Tabular head only (site-invariant) | 0.72–0.78 | 0.62–0.70 | Removing BMI trades CV for generalization |
| MIL head only | 0.68–0.75 | 0.60–0.68 | Epoch-level biological signal |
| Fusion (MIL + Tabular) | 0.75–0.82 | 0.65–0.73 | Complementary information |

## 7. Inspecting attention

Overlay epoch weights on the hypnogram, compare weights by sleep stage across groups and check feature gradients in high-weight epochs. Attention alone cannot explain a prediction.
