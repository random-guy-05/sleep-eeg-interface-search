# Stronger Biological MIL Features Plan for Consistent 0.7+ AUROC

## Summary

Shift the next iteration entirely toward biologically richer MIL features and MIL-specific validation, not more regularization or training-geometry tweaks. The current `team_code.py` already captures the broad four failure modes, but it still uses relatively shallow proxies for the highest-value biology. The biggest remaining upside is to make the epoch feature set substantially more discriminative in the exact places where CI should surface: N3 slow-wave integrity, N2 spindle-slow-oscillation coupling, arousal-linked autonomic instability, and REM/N3 respiratory vulnerability.

Target outcome:
- Raise `S0001`-like large-holdout MIL AUROC from `~0.60` into the `0.65–0.70+` range
- Raise weighted LOSO MIL AUROC from `~0.60` toward `0.67+`
- Keep MIL as the dominant head by improving ranking quality, not by calibration tricks

## Key Changes

### 1. Upgrade Group A: N3 glymphatic / slow-wave biology

Replace the current delta block with a deeper slow-wave integrity block that captures not just "how much delta," but whether N3 behaves like healthy homeostatic slow-wave sleep.

Implement:
- Add explicit N3-only slow-wave amplitude features:
  - percentile amplitude of delta envelope within epoch
  - slow oscillation amplitude variability
  - fraction of epoch spent in high-delta state
- Add cycle-relative N3 depletion features:
  - epoch delta relative to patient's cycle-1 N3 median
  - epoch delta relative to earlier N3 epochs in same night
  - N3 bout-relative position and within-bout delta decay
- Add N3 fragmentation microfeatures:
  - whether epoch sits inside a short N3 bout
  - whether epoch is adjacent to wake/N1 intrusion
  - N3 continuity score across previous/next 2 epochs
- Add frontal asymmetry summary:
  - absolute left-right difference for frontal delta features when bilateral frontal leads are present
  - mean bilateral delta plus asymmetry, not mean alone

Implementation notes:
- Preserve relative/ratiometric design only; no absolute site-sensitive amplitudes
- Zero-fill asymmetry features when only one lead exists
- Expand Group A from 8 to roughly 14–16 features

### 2. Upgrade Group B: true N2 spindle-thalamocortical coupling

Current spindle features are still too shallow. Add features that approximate spindle reliability and spindle-slow oscillation coordination.

Implement:
- Better spindle morphology features per epoch:
  - spindle duration mean
  - spindle duration std
  - spindle amplitude proxy from sigma envelope
  - spindle burstiness: multiple spindles vs isolated spindle
- Better spindle frequency pathology:
  - fraction of slow spindles (`11–13 Hz`) vs fast spindles (`13–16 Hz`)
  - deviation from patient-night spindle peak
- Slow-oscillation coupling proxy:
  - sigma envelope correlation with delta envelope
  - sigma power relative to slow-oscillation phase proxy
  - N2 sigma/delta stability across adjacent epochs
- N2 context interactions:
  - spindle-poor N2 immediately after N3
  - spindle-poor late-cycle N2
  - spindle-poor N2 after arousal cluster

Implementation notes:
- Keep central-first bilateral averaging, but add bilateral disagreement/asymmetry features where both C3/C4 exist
- Expand Group B from 6 to roughly 12–14 features

### 3. Upgrade Group C/F: locus-coeruleus / autonomic instability around arousal clusters

Current autonomic features mostly reflect single-epoch HR behavior plus simple recent averages. Make this explicitly cluster-aware and transition-aware.

Implement:
- Arousal-cluster burden features:
  - number of arousal-positive epochs in previous 3 / 5 / 10 epochs
  - rolling max HR delta across recent epochs
  - repeated arousal-plus-HR-spike count
- Stage-specific autonomic instability:
  - arousal burden during N3
  - arousal burden during N2
  - wake-from-N3 instability
- Transition pathology features:
  - direct abnormal transitions as separate indicators:
    - N3→Wake
    - N3→N1
    - REM→Wake
    - N2→Wake
  - transition rarity relative to patient-night baseline
- Post-arousal recovery failure:
  - time since last arousal weighted by residual HR instability
  - persistent HR elevation after arousal
- If ECG exists, add stronger RR-interval variability features within epoch:
  - RMSSD proxy
  - SDSD proxy
  - RR skewness proxy
  - only if robustly computable from the existing peak detector

Implementation notes:
- Keep all features waveform-agnostic and interval-based
- Merge today's Group C/F into a more purposeful autonomic/transition subsystem of roughly 16–18 features total

### 4. Upgrade Group D: REM/N3 respiratory vulnerability instead of generic respiratory presence

Current respiratory block is still mostly "event present + REM/N3 flag." Replace it with actual vulnerable-state burden.

Implement:
- Respiratory event subtype decomposition:
  - OA / CA / HY / RERA indicators or compact subtype encoding
  - subtype-specific burden in REM and N3
- Hypoxic burden features:
  - SpO2 drop from local rolling baseline
  - desaturation severity proxy within epoch
  - cumulative low-SpO2 burden in recent REM/N3 window
- Vulnerable-state interactions:
  - REM respiratory burden in previous 3 / 5 epochs
  - N3 respiratory burden in previous 3 / 5 epochs
  - respiratory event immediately after stage transition into REM
- Respiratory clustering:
  - consecutive respiratory-event epochs
  - respiratory plus arousal co-occurrence
  - respiratory plus HR spike co-occurrence
- Relative vulnerability features:
  - current respiratory burden divided by patient-night non-REM burden
  - REM-selective burden score

Implementation notes:
- Do not depend on perfectly trustworthy SpO2; always compute parallel CAISR-only respiratory features
- Expand Group D from 6 to roughly 12 features

### 5. Add explicit temporal context windows instead of only recent means

Right now recent context is mostly simple deque averages over 5 epochs. Replace that with structured short-window biology.

Implement:
- For each major subsystem, compute 3-window summaries:
  - previous 2 epochs
  - previous 5 epochs
  - previous 10 epochs
- Use window summaries only for the biologically important signals:
  - N3 delta integrity
  - spindle scarcity
  - arousal cluster burden
  - respiratory burden
- Add trend features:
  - current value minus 5-epoch mean
  - current value minus patient-night stage-specific median
- Preserve fixed-size epoch vector; do not move to sequence modeling here

Implementation notes:
- This is the highest-yield way to add temporal biology without changing the MIL model class

### 6. Add biologic attention validation artifacts as a required gate

Do not just measure AUROC. Verify the MIL is learning the right epochs.

Implement:
- Persist richer attention review objects for each fold:
  - stage of top-attended epochs
  - their delta/spindle/arousal/resp feature summaries
  - cycle number and elapsed-night position
- Add fold-level aggregate attention summaries:
  - top-attended stage distribution in CI vs non-CI
  - proportion of high-attention epochs that are N3, N2, REM
- Define failure rules:
  - if top attention concentrates in Wake or bland N1 across folds, feature work is not biologically aligned
  - if attention ignores N3/N2/REM pathology entirely, do not trust marginal AUROC gains

Implementation notes:
- This is for model selection, not paper polish
- Keep outputs lightweight and serializable

## Implementation Sequence

### Phase 1: Rebuild the epoch feature schema

- Redesign the 44-feature vector into a larger biologic vector, expected `~60–72` features
- Update `compute_eeg_delta_features`, `compute_eeg_spindle_features`, `compute_autonomic_features`, `compute_respiratory_features`, and `compute_transition_context_features`
- Add any new helpers needed for:
  - stage/bout-local baselines
  - short-window burden summaries
  - bilateral asymmetry
  - respiratory subtype burden
- Update `PSGBagBuilder.build_patient` to maintain the extra per-patient state needed for cycle-relative and rolling-window features
- Bump cache version and validate cache shape checks against the new feature dimension

### Phase 2: Make the MIL use the richer biology safely

- Update `_MILConfig.feature_dim`
- Keep the MIL architecture class unchanged initially; do not change hidden sizes until the new features are evaluated
- Re-run LOSO with MIL-only focus and keep alpha/fusion secondary
- Treat `S0001` holdout AUROC and weighted LOSO MIL AUROC as the primary feature-selection metrics

### Phase 3: Add feature-ablation infrastructure

Implement a controlled ablation matrix, not ad hoc guessing:
- Baseline current 44-feature MIL
- `+ upgraded delta block`
- `+ upgraded spindle block`
- `+ upgraded autonomic/transition block`
- `+ upgraded respiratory block`
- `+ all upgraded blocks`
- `+ all upgraded blocks + temporal windows`

Acceptance rule:
- Keep only changes that improve both:
  - weighted LOSO MIL AUROC
  - `S0001` holdout AUROC
- Reject changes that improve only `I0002`

### Phase 4: Lock the strongest biologic feature set, then revisit fusion

- Once MIL-only weighted LOSO is meaningfully improved, rerun fusion
- Only then decide whether tabular still adds complementary signal
- Do not let tabular optimization drive MIL design

## Test Plan

### Required quantitative checks

- Compare old vs new MIL on:
  - weighted LOSO AUROC
  - pooled OOF AUROC
  - per-holdout AUROC, especially `S0001` and `I0006`
- Require improvement on `S0001`; no feature change is accepted without that
- Track train AUROC and reject feature sets that raise train fit sharply without improving LOSO

### Required biologic sanity checks

- For top-attended epochs in CI patients, expect enrichment in:
  - weak/fragmented N3 delta
  - spindle-poor N2
  - arousal clusters with HR instability
  - REM/N3 respiratory burden
- For non-CI patients, attention should be more diffuse and less dominated by these patterns

### Required engineering checks

- Cache rebuild completes without shape mismatch
- Missing-channel zero-fill still works
- Per-epoch feature extraction has no NaN/Inf
- Feature ranges remain bounded and physiologic
- Inference still works on records with missing ECG or missing SpO2

## Assumptions and Defaults

- Do not change site-adversarial loss, epoch selection logic, or fold-reporting policy in this feature-work phase
- Keep the current MIL model architecture and training loop fixed while evaluating feature changes
- Use `S0001` plus weighted LOSO as the gating metrics; `I0002` is not decision-driving
- Favor biologically interpretable, relative, site-invariant features over more raw-signal complexity
- Default target feature dimension after upgrade: `~60–72`, unless ablation shows a smaller subset performs better
