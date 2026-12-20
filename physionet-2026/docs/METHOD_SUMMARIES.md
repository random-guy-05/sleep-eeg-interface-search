# Method Summaries

## 1. Method in the original challenge entry

This section describes the original tabular entry. The [current implementation](../team_code.py) combines that approach with a model of sleep epochs.

### Overall framing

The original challenge entry is still a patient-level tabular method, but it is materially stronger than the upstream stock example. It does **not** model PSG as an epoch sequence and does not use MIL, attention, or site-adversarial learning. Instead, it builds a fixed-length feature vector per patient and then performs classical model selection across several tree and linear candidates using grouped cross-validation and threshold tuning.

The full pipeline is:

1. Load patient demographics from `demographics.csv`.
2. Load the physiological EDF for that patient.
3. Standardize channel names and derive a small set of bipolar channels where possible.
4. Compute a compact set of hand-engineered physiological features from a few lead groups.
5. Compute hand-engineered features from CAISR algorithmic annotations.
6. Concatenate those features into one patient-level vector.
7. Evaluate multiple candidate classifiers under grouped or stratified CV.
8. Select the best-performing model with a tie-break rule favoring simpler models.
9. Tune a binary decision threshold from out-of-fold probabilities.
10. Refit the selected classifier on all available training samples.

### Input sources

The local challenge repo pulls information from three sources:

- Demographics table.
- Physiological PSG EDF.
- CAISR algorithmic annotation EDF.

### Demographic features

The demographic block is 15 dimensions and is more explicit about missingness than the stock baseline:

- Age.
- BMI.
- Missing-age indicator.
- Missing-BMI indicator.
- Sex as 3 one-hot slots.
- Race as 5 one-hot slots.
- Ethnicity as 3 one-hot slots.

That yields a **15-dimensional** demographic vector.

### Physiological feature extraction

The physiological block is modality-based and more structured than the upstream example. The code first standardizes channel names using `channel_table.csv`, then derives common bipolar channels where possible, for example:

- `f3-m2`, `f4-m1`, `c3-m2`, `c4-m1`
- `e1-m2`, `e2-m1`
- `chin1-chin2`
- `lat`, `rat`

Unlike the upstream example, this repo only enables a subset of modalities for the final feature vector:

- EEG
- EOG
- ECG
- Respiratory
- SpO2

For each enabled modality, it computes a 14-feature signal summary and appends one availability score, for **15 features per modality**.

The 14 summary statistics are:

- Standard deviation
- Median absolute deviation
- Interquartile range
- Mean absolute value
- Root mean square
- 5th percentile
- Median
- 95th percentile
- Zero-crossing rate
- Line length
- Hjorth mobility
- Hjorth complexity
- Dominant frequency from Welch PSD
- Spectral entropy

Then it adds an availability feature equal to the fraction of usable candidate channels found for that modality, capped at `3/3`.

If no usable channel exists for a modality, that whole 15-feature block is zero-filled.

There are 5 active modalities and 15 features per modality, so the physiological vector is **75 dimensions**.

### Algorithmic annotation features

The CAISR annotation block is **18 dimensions** and summarizes event burden, event duration, sleep architecture, and CAISR confidence traces.

- Respiratory event index per hour.
- Mean respiratory-event duration in minutes.
- Arousal index per hour.
- Mean arousal duration in minutes.
- Limb-event index per hour.
- Mean limb-event duration in minutes.
- Proportion of wake, N1, N2, N3, and REM.
- Sleep efficiency.
- Stage-transition rate per hour.
- REM latency in hours.
- Stage entropy.
- Mean CAISR probability for wake.
- Mean CAISR probability for N3.
- Mean CAISR probability for arousal.

This is a more clinically shaped annotation summary than the stock example because it includes both event frequency and event duration, plus compact architecture irregularity measures.

### Final feature vector and model

The final training vector is:

- 15 demographic features
- 75 physiological features
- 18 algorithmic annotation features

Total: **108 features per patient**.

### Model selection and training

This repo does not train one fixed model. It evaluates several candidate models:

- Soft voting ensemble.
- ExtraTrees.
- RandomForest.
- HistGradientBoosting.
- LogisticRegression.

All models are wrapped in preprocessing pipelines where appropriate:

- Median imputation for missing values.
- Standard scaling for logistic regression.

The actual model family selection is driven by CV AUROC, not by a hard-coded default.

### Group-aware validation

A major methodological point in this repo is that model selection is **group-aware**. The grouping variable is:

- `site_id::patient_id`

That prevents leakage across repeated sessions from the same patient/site combination.

The code prefers:

- `GroupKFold` when grouped splitting is possible.
- `StratifiedKFold` otherwise.

So although this is still a tabular classical pipeline, it is more careful about evaluation than a plain random CV loop.

### Model tie-breaking

The repo uses a tolerance-based model comparison rule:

- If one model beats another by more than `0.01` AUROC, it wins.
- If scores are within tolerance, the code prefers the model with higher preset priority.

Priority order favors:

- Logistic regression first.
- HistGradientBoosting second.
- Voting ensemble third.
- Random forest fourth.
- ExtraTrees fifth.

That means the selected model is not simply “highest mean AUROC” when results are nearly tied; the code intentionally biases toward simpler or more stable choices.

### Threshold tuning

This repo also tunes the final binary threshold instead of using `0.5` blindly.

It:

1. Generates out-of-fold probabilities using the selected model family.
2. Sweeps a grid of thresholds plus probability quantiles.
3. Chooses the threshold that maximizes balanced accuracy.
4. Breaks exact ties by preferring thresholds closer to `0.5`.

That threshold is stored with the model artifact and reused during inference.

### Inference path

At inference time, the code:

1. Rebuilds the same 108-dimensional feature vector.
2. Applies the saved classifier.
3. Extracts class probability through `predict_proba`, `decision_function`, or `predict` fallback logic.
4. Converts probability to binary output using the tuned threshold.

So the binary decision rule is learned from CV behavior rather than hard-coded.

### Methodological character of the original entry

Methodologically, the original entry is best described as a **feature-engineered patient-level classical ML system**:

- One vector per patient.
- No sequence modeling.
- No epoch attention.
- No site-adversarial representation learning.
- Explicit grouped cross-validation.
- Multi-model selection instead of one fixed estimator.
- Threshold optimization for the final operating point.

It sits between the public stock example and the much more ambitious `Physionet Updated` repo: stronger and more careful than the public baseline, but still fundamentally a tabular classical approach.

## 2. Method Implemented in This PhysioNet Updated Repository

This summary refers to the actual implementation in [team_code.py](../team_code.py), with design motivation additionally documented in [architecture_plan.md](architecture_plan.md). The separate [architecture_updated_plan.md](architecture_updated_plan.md) is a forward-looking feature plan; it is **not** the code currently being trained.

### Overall architecture

The updated repository replaces the shallow single-model baseline with a **two-head hybrid system**:

1. A **gated-attention multi-instance learning (MIL)** model that treats each patient as a bag of 30-second epochs.
2. A **whole-night stacked tabular ensemble** that summarizes the night at the patient level.

These heads produce:

- `P_mil`: probability from the MIL head.
- `P_tab`: probability from the tabular stack.

The final prediction is a calibrated blend:

- `P_final = alpha * P_mil + (1 - alpha) * P_tab`

where `alpha` is chosen from out-of-fold performance rather than fixed by hand.

### Core shift from the original baseline

The biggest methodological change is that the updated code stops treating PSG as one flat patient vector. Instead, it explicitly models:

- Which **epochs** are informative.
- How sleep-stage context changes feature meaning.
- How site shift affects performance.
- How a whole-night summary can complement an attention-based epoch model.

So the updated method is not just “more features”; it changes the learning problem from single-vector classification to **bag-level attention learning plus ensemble fusion**.

### Head 1: epoch-level biological MIL

#### Bag construction

Each patient becomes a bag of valid 30-second epochs derived from CAISR staging. Only epochs with stage labels 1 through 5 are retained. If the night is very long, the code caps the bag at 960 epochs and uses stage-stratified sampling so the retained epochs roughly preserve the original stage distribution.

The bag builder aggressively normalizes heterogeneous PSG input before feature extraction:

- Channel names are standardized with `channel_table.csv`.
- Common bipolar derivations are created when possible.
- Preferred frontal and central EEG leads are selected with fallbacks.
- ECG and SpO2 are selected from prioritized candidate names.

To control runtime, the code prefilters EEG and ECG **once per patient**, then slices those filtered signals into epochs. That avoids running repeated Butterworth and Hilbert operations independently for every epoch.

#### Per-epoch feature representation

Each epoch is represented by a **44-dimensional biologically structured feature vector** split into six groups.

Group A: EEG delta integrity, 8 features

- Relative delta power.
- Relative slow-oscillation power.
- Delta peak frequency.
- Delta-envelope continuity.
- Spectral edge frequency.
- Delta/alpha ratio.
- Delta/theta ratio.
- Spectral entropy.

Group B: spindle / thalamocortical features, 6 features

- Spindle present.
- Spindle count.
- Mean spindle frequency.
- Sigma/delta ratio.
- Relative sigma power.
- Hjorth mobility.

Group C: autonomic / arousal features, 8 features

- Arousal present.
- Instantaneous heart rate.
- Heart-rate change from previous epoch.
- RR-interval standard deviation.
- Arousal-plus-HR-spike indicator.
- ECG Hjorth mobility.
- Arousal streak length.
- Time since last arousal.

Group D: respiratory-brain coupling, 6 features

- Respiratory event present.
- Normalized respiratory event type.
- Mean SpO2.
- SpO2 nadir.
- Respiratory event during REM.
- Respiratory event during N3.

Group E: context / position, 6 features

- Current sleep stage.
- CAISR probability of N3.
- CAISR probability of wake.
- Elapsed fraction through the night.
- Approximate cycle number.
- Limb movement present.

Group F: transition / burden context, 10 features

- Any stage transition.
- Deep-sleep break.
- Wake-from-sleep indicator.
- Recent respiratory burden.
- Recent REM respiratory burden.
- Recent N3 respiratory burden.
- Recent arousal burden.
- Recent arousal-plus-spike burden.
- Recent absolute HR-delta burden.
- Recent transition burden.

This design makes the epoch vector explicitly stage-aware and biologically targeted. It is still hand-engineered, but unlike the baseline it is organized around hypothesized disease-relevant sleep phenomena rather than generic whole-signal statistics.

#### Missingness and robustness

The epoch builder is designed to survive realistic challenge data variation:

- Missing or short signals zero-fill the affected feature block.
- Missing physiological EDF or missing CAISR annotations cause the record to be skipped for training.
- Missing channels within otherwise valid records do not invalidate the whole record.
- NaN and Inf values are replaced with zeros before caching.

### MIL network architecture

The MIL model is a compact gated-attention network:

- Shared encoder: `44 -> 128 -> 64`
- Batch norm, ReLU, and dropout in the encoder
- Gated attention with `attn_dim=32`
- Bag classifier: `64 -> 32 -> 1`

Mechanically:

1. Each epoch feature vector is passed through the shared encoder.
2. Gated attention scores are computed over all epochs in the bag.
3. Epoch embeddings are combined by attention-weighted summation.
4. The resulting bag embedding is classified into a patient-level logit.

This is important because it lets the model learn that only a minority of epochs may be strongly informative for future cognitive impairment.

### Site-adversarial regularization

The updated code adds explicit **site-adversarial learning**, which is absent from the original baseline.

The MIL bag embedding feeds an auxiliary site classifier through a gradient-reversal layer. During training, the model is penalized if the bag embedding makes site identity too easy to predict. The intended effect is to force the learned representation to preserve disease signal while discarding site-specific acquisition artifacts.

The site-adversarial loss weight is not hard-coded once. The training loop evaluates several candidate weights:

- `0.0`
- `0.003`
- `0.01`

The chosen weight is whichever gives the best size-weighted leave-one-site-out MIL AUROC.

### MIL training protocol

The MIL training pipeline is much more structured than the original baseline.

Key elements:

- AdamW optimizer.
- Cosine annealing learning-rate schedule.
- Epoch-mask dropout, which randomly drops valid epochs inside a bag during training.
- Gradient clipping.
- Early stopping on validation AUROC.
- Per-feature normalization fit across all training epochs in a fold.

Training is performed in two stages:

1. Stage 1 uses an internal train/validation split to choose the best epoch count.
2. Stage 2 retrains from scratch on all fold records for the selected number of epochs.

This is then repeated across leave-one-site-out folds to build out-of-fold predictions.

### Head 2: whole-night stacked tabular ensemble

The second head summarizes each patient at the night level. This is not the same as the original baseline’s simple 71-feature vector. It is a much broader handcrafted feature set assembled by `WholeNightFeatureBuilder`.

The whole-night vector includes:

- Basic demographics: age and sex.
- Sleep architecture summaries.
- CAISR event-rate summaries.
- CAISR confidence/probability summaries.
- Whole-night EEG spectral summaries from frontal and central leads.
- HRV summaries derived from cached epoch features.
- SpO2 burden summaries.
- Spindle summaries.
- Aggregated statistics from selected MIL epoch features.
- Stage-specific summary statistics.

The resulting tabular vector is **234 features** before any optional embedding fusion.

#### What the whole-night features capture

This head aims to catch diffuse or macro-level pathology that an attention model could miss. It summarizes:

- Stage proportions and sleep efficiency.
- Transition rates and stage-transition entropy.
- Bout lengths for N3, N2, and REM.
- REM latency and wake burden.
- Respiratory, arousal, and limb-event rates.
- Respiratory subtype decomposition.
- Distribution of CAISR confidence outputs.
- Whole-night frontal and central spectral composition.
- HRV volatility across the night.
- Hypoxic burden from SpO2.
- Stage-conditioned averages of selected epoch features.

So while the original baseline used a single shallow tabular model, the updated repository uses a **richer patient-level summary head specifically designed to complement the MIL head**.

### Tabular model stack

The tabular head is not one classifier. It is a stacked ensemble.

Base learners:

- LightGBM if available, otherwise a HistGradientBoosting fallback.
- XGBoost if available, otherwise a second HistGradientBoosting fallback.
- ExtraTrees.

These base models generate out-of-fold predictions, and then a logistic-regression blender is trained on those predictions.

This makes the tabular head both more flexible and more robust than the original single random forest.

### Optional MIL embedding fusion into tabular head

After the final MIL model is trained, the code can inject MIL bag embeddings into the tabular stack:

- MIL embeddings are standardized.
- PCA reduces them to a compact projection.
- The projected embedding is concatenated to the whole-night feature matrix.

This fusion is only enabled when the MIL head is already sufficiently strong:

- MIL calibrated OOF AUROC must exceed a minimum threshold.
- MIL must perform at least as well as the tabular head.

So embedding fusion is conditional, not automatic.

### Validation and model selection

The updated code is explicitly designed around **site generalization**.

Primary split logic:

- Prefer leave-one-site-out splits if there are enough sites.
- Otherwise fall back to a stratified random split.

Model-selection logic:

- Run the tabular head in OOF mode.
- Run the MIL head in OOF mode for each site-adversarial weight.
- Choose the best MIL adversarial weight by weighted LOSO AUROC.
- Compare MIL-only, tabular-only, and blended predictions.
- Only keep fusion if blending improves weighted LOSO AUROC by at least `fusion_min_gain`.

That is a major conceptual upgrade over the original baseline, which has no explicit cross-site model-selection logic at all.

### Probability calibration and binary thresholding

The updated repository does not stop at raw model scores.

After OOF prediction generation, it performs:

1. **Alpha calibration** for head fusion.
2. **Probability calibration** using the method with the best fold-level Brier score:
   - identity
   - Platt scaling
   - isotonic regression
3. **Binary threshold calibration** using balanced accuracy, with target prevalence used as a tie-breaker.

This means the final binary output is not simply “probability > 0.5”. It is a tuned operating point selected from OOF behavior.

### Final inference path

At inference time:

1. The MIL builder extracts epoch features for the patient and produces `P_mil`.
2. The whole-night builder creates the tabular feature vector and produces `P_tab`.
3. If both heads succeed, they are blended with the learned `alpha`.
4. The blended probability is post-hoc calibrated.
5. The final binary label is produced using the learned threshold.

If one head fails, the system can fall back to the other rather than failing outright.

### Methodological character of the updated repository

In practical terms, this repository implements a **hybrid biologically engineered, site-aware, two-head ensemble**:

- Epoch-level attention model for localized pathology.
- Whole-night stacked ensemble for macro-level summary information.
- Explicit leave-one-site-out model selection.
- Site-adversarial representation learning.
- Post-hoc probability calibration.
- Learned fusion and threshold selection.
- Extensive caching and preprocessing to keep the pipeline computationally feasible.

Relative to the official example, it is a completely different method class.

## 3. Short contrast

The original entry is:

- Single-vector.
- Multi-model classical ML.
- 108 engineered features.
- Group-aware CV.
- Threshold-tuned.
- Still non-sequential and non-attention-based.

This updated repository is:

- Two-head.
- Epoch-aware plus whole-night.
- Attention-based.
- Site-adversarial.
- Stacked and blended.
- Post-hoc calibrated.

That is the central methodological difference.

## Sources

- Updated implementation: [team_code.py](../team_code.py)
- Updated design rationale: [architecture_plan.md](architecture_plan.md)
- Forward-looking feature expansion plan: [architecture_updated_plan.md](architecture_updated_plan.md)
