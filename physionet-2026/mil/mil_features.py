#!/usr/bin/env python
"""
MIL Per-Epoch Biological Feature Extraction
Extracts 35-40 biologically-curated features per 30-second epoch for Multi-Instance Learning.

Feature Groups:
- Delta Integrity (8 features): glymphatic clearance markers
- Spindle & Thalamocortical (6 features): memory consolidation markers  
- Autonomic & Arousal (8 features): locus coeruleus damage markers
- Respiratory-Brain Coupling (6 features): hippocampal hypoxia markers
- Context & Position (8 features): temporal and stage information

All features are site-invariant (ratios, relative power, CAISR-derived).
"""

import numpy as np
from scipy import signal
from scipy.stats import entropy
from typing import Dict, Tuple, Optional


EPOCH_SECONDS = 30
TARGET_FS = 64.0


def extract_per_epoch_biological_features(
    physiological_data: Dict[str, np.ndarray],
    physiological_fs: Dict[str, float],
    algorithmic_data: Dict[str, np.ndarray],
    target_fs: float = TARGET_FS,
) -> np.ndarray:
    """
    Extract biologically-curated per-epoch features for MIL.
    
    Args:
        physiological_data: Dict of channel_name -> signal array
        physiological_fs: Dict of channel_name -> sampling rate
        algorithmic_data: Dict from CAISR annotations EDF
        target_fs: Target sampling rate for analysis
        
    Returns:
        np.ndarray of shape (n_epochs, ~36 features)
    """
    # Determine number of epochs from CAISR data
    n_epochs = _get_num_epochs_from_caisr(algorithmic_data)
    
    if n_epochs == 0:
        return np.zeros((1, 36), dtype=np.float32)
    
    # Extract each feature group
    delta_features = extract_delta_integrity_features(
        physiological_data, physiological_fs, n_epochs, target_fs
    )
    
    spindle_features = extract_spindle_features(
        physiological_data, physiological_fs, n_epochs, target_fs
    )
    
    autonomic_features = extract_autonomic_arousal_features(
        physiological_data, physiological_fs, algorithmic_data, n_epochs
    )
    
    respiratory_features = extract_respiratory_brain_coupling_features(
        physiological_data, algorithmic_data, n_epochs
    )
    
    context_features = extract_context_position_features(
        algorithmic_data, n_epochs
    )
    
    # Concatenate all feature groups
    all_features = np.column_stack([
        delta_features,      # 8 features
        spindle_features,    # 6 features
        autonomic_features,  # 8 features
        respiratory_features, # 6 features
        context_features,    # 8 features
    ])  # Total: 36 features
    
    # Sanitize: replace NaN/Inf with 0
    all_features = np.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return all_features.astype(np.float32)


def _get_num_epochs_from_caisr(algo_data: Dict[str, np.ndarray]) -> int:
    """Determine number of 30-second epochs from CAISR annotations."""
    if not algo_data:
        return 0
    
    # CAISR annotations are at 1 Hz (1 sample/sec)
    for key in ['stage_caisr', 'arousal_caisr', 'resp_caisr']:
        if key in algo_data:
            arr = np.asarray(algo_data[key]).reshape(-1)
            if arr.size > 0:
                return int(np.ceil(arr.size / EPOCH_SECONDS))
    return 0


def extract_delta_integrity_features(
    phys_data: Dict[str, np.ndarray],
    phys_fs: Dict[str, float],
    n_epochs: int,
    target_fs: float,
) -> np.ndarray:
    """
    Extract delta integrity features (glymphatic clearance markers).
    
    Features (8):
    1. Relative delta power (1-4 Hz / 0.5-30 Hz)
    2. Relative slow oscillation power (0.5-1 Hz / 0.5-30 Hz)
    3. Delta peak frequency
    4. Delta continuity (autocorrelation of delta envelope)
    5. Spectral edge frequency (90th percentile)
    6. Delta/theta ratio
    7. Delta/alpha ratio
    8. Spectral entropy
    """
    features = np.zeros((n_epochs, 8), dtype=np.float32)
    
    # Try to find an EEG channel (frontal or central preferred for delta)
    eeg_channel, eeg_fs = _find_eeg_channel(phys_data, phys_fs, prefer=['f3', 'f4', 'c3', 'c4'])
    
    if eeg_channel is None:
        return features  # Return zeros if no EEG
    
    # Resample to target_fs if needed
    eeg_signal = _resample_if_needed(eeg_channel, eeg_fs, target_fs)
    
    # Process each epoch
    samples_per_epoch = int(target_fs * EPOCH_SECONDS)
    
    for epoch_idx in range(n_epochs):
        start = epoch_idx * samples_per_epoch
        end = start + samples_per_epoch
        
        if end > len(eeg_signal):
            break
        
        epoch_signal = eeg_signal[start:end]
        
        # Compute power spectral density
        freqs, psd = signal.welch(epoch_signal, fs=target_fs, nperseg=min(256, len(epoch_signal)))
        
        # Total power in analysis band (0.5-30 Hz)
        mask_total = (freqs >= 0.5) & (freqs <= 30)
        total_power = np.trapz(psd[mask_total], freqs[mask_total]) + 1e-12
        
        # 1. Relative delta power (1-4 Hz)
        mask_delta = (freqs >= 1) & (freqs <= 4)
        delta_power = np.trapz(psd[mask_delta], freqs[mask_delta])
        features[epoch_idx, 0] = delta_power / total_power
        
        # 2. Relative slow oscillation power (0.5-1 Hz)
        mask_so = (freqs >= 0.5) & (freqs <= 1)
        so_power = np.trapz(psd[mask_so], freqs[mask_so])
        features[epoch_idx, 1] = so_power / total_power
        
        # 3. Delta peak frequency
        if np.any(mask_delta):
            peak_idx = np.argmax(psd[mask_delta])
            features[epoch_idx, 2] = freqs[mask_delta][peak_idx]
        
        # 4. Delta continuity (autocorrelation of delta envelope)
        delta_filtered = _bandpass_filter(epoch_signal, 1, 4, target_fs)
        delta_envelope = np.abs(signal.hilbert(delta_filtered))
        if len(delta_envelope) > int(target_fs):
            lag_1s = int(target_fs)
            autocorr = np.corrcoef(delta_envelope[:-lag_1s], delta_envelope[lag_1s:])[0, 1]
            features[epoch_idx, 3] = autocorr if np.isfinite(autocorr) else 0.0
        
        # 5. Spectral edge frequency (90th percentile cumulative power)
        cumsum_psd = np.cumsum(psd[mask_total])
        cumsum_psd = cumsum_psd / (cumsum_psd[-1] + 1e-12)
        edge_idx = np.searchsorted(cumsum_psd, 0.9)
        features[epoch_idx, 4] = freqs[mask_total][min(edge_idx, len(freqs[mask_total]) - 1)]
        
        # 6. Delta/theta ratio
        mask_theta = (freqs >= 4) & (freqs <= 8)
        theta_power = np.trapz(psd[mask_theta], freqs[mask_theta]) + 1e-12
        features[epoch_idx, 5] = delta_power / theta_power
        
        # 7. Delta/alpha ratio
        mask_alpha = (freqs >= 8) & (freqs <= 13)
        alpha_power = np.trapz(psd[mask_alpha], freqs[mask_alpha]) + 1e-12
        features[epoch_idx, 6] = delta_power / alpha_power
        
        # 8. Spectral entropy
        psd_norm = psd[mask_total] / (np.sum(psd[mask_total]) + 1e-12)
        features[epoch_idx, 7] = entropy(psd_norm + 1e-12)
    
    return features


def extract_spindle_features(
    phys_data: Dict[str, np.ndarray],
    phys_fs: Dict[str, float],
    n_epochs: int,
    target_fs: float,
) -> np.ndarray:
    """
    Extract spindle and thalamocortical features (memory consolidation markers).
    
    Features (6):
    1. Spindle present (binary)
    2. Spindle count in epoch
    3. Mean spindle peak frequency
    4. Sigma/delta power ratio (PAC proxy)
    5. Sigma relative power (12-16 Hz)
    6. Hjorth mobility (EEG)
    """
    features = np.zeros((n_epochs, 6), dtype=np.float32)
    
    # Central leads (C3/C4) are optimal for spindle detection
    eeg_channel, eeg_fs = _find_eeg_channel(phys_data, phys_fs, prefer=['c3', 'c4'])
    
    if eeg_channel is None:
        return features
    
    eeg_signal = _resample_if_needed(eeg_channel, eeg_fs, target_fs)
    samples_per_epoch = int(target_fs * EPOCH_SECONDS)
    
    for epoch_idx in range(n_epochs):
        start = epoch_idx * samples_per_epoch
        end = start + samples_per_epoch
        
        if end > len(eeg_signal):
            break
        
        epoch_signal = eeg_signal[start:end]
        
        # Compute PSD
        freqs, psd = signal.welch(epoch_signal, fs=target_fs, nperseg=min(256, len(epoch_signal)))
        
        # 1-3. Spindle detection (simplified - detect sigma band bursts)
        spindles = _detect_spindles_simple(epoch_signal, target_fs)
        features[epoch_idx, 0] = 1.0 if len(spindles) > 0 else 0.0
        features[epoch_idx, 1] = len(spindles)
        
        if len(spindles) > 0:
            # Mean spindle peak frequency
            spindle_freqs = [sp[2] for sp in spindles]
            features[epoch_idx, 2] = np.mean(spindle_freqs)
        
        # 4. Sigma/delta ratio (PAC proxy)
        mask_sigma = (freqs >= 12) & (freqs <= 16)
        mask_delta = (freqs >= 1) & (freqs <= 4)
        sigma_power = np.trapz(psd[mask_sigma], freqs[mask_sigma])
        delta_power = np.trapz(psd[mask_delta], freqs[mask_delta]) + 1e-12
        features[epoch_idx, 3] = sigma_power / delta_power
        
        # 5. Sigma relative power
        mask_total = (freqs >= 0.5) & (freqs <= 30)
        total_power = np.trapz(psd[mask_total], freqs[mask_total]) + 1e-12
        features[epoch_idx, 4] = sigma_power / total_power
        
        # 6. Hjorth mobility (normalized frequency)
        features[epoch_idx, 5] = _hjorth_mobility(epoch_signal)
    
    return features


def extract_autonomic_arousal_features(
    phys_data: Dict[str, np.ndarray],
    phys_fs: Dict[str, float],
    algo_data: Dict[str, np.ndarray],
    n_epochs: int,
) -> np.ndarray:
    """
    Extract autonomic and arousal features (locus coeruleus damage markers).
    
    Features (8):
    1. Arousal present (from CAISR)
    2. Instantaneous heart rate (bpm)
    3. HR delta from previous epoch
    4. RR interval std within epoch
    5. Arousal × HR spike interaction
    6. Hjorth mobility (ECG)
    7. Successive arousal count
    8. Time since last arousal (epochs)
    """
    features = np.zeros((n_epochs, 8), dtype=np.float32)
    
    # Extract arousal annotations from CAISR
    arousal_trace = algo_data.get('arousal_caisr', np.array([]))
    if arousal_trace.size > 0:
        arousal_trace = np.asarray(arousal_trace).reshape(-1)
        # Arousal is at 1 Hz (1 sample/sec), reshape to epochs
        n_samples = min(arousal_trace.size, n_epochs * EPOCH_SECONDS)
        arousal_by_epoch = arousal_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
        
        # 1. Arousal present (any arousal in epoch)
        features[:len(arousal_by_epoch), 0] = np.any(arousal_by_epoch > 0, axis=1).astype(np.float32)
    
    # Extract HR from ECG if available
    ecg_channel, ecg_fs = _find_ecg_channel(phys_data, phys_fs)
    hr_per_epoch = np.zeros(n_epochs)
    rr_std_per_epoch = np.zeros(n_epochs)
    hjorth_ecg_per_epoch = np.zeros(n_epochs)
    
    if ecg_channel is not None:
        # Simple HR extraction (peak detection)
        for epoch_idx in range(n_epochs):
            start = int(epoch_idx * EPOCH_SECONDS * ecg_fs)
            end = int((epoch_idx + 1) * EPOCH_SECONDS * ecg_fs)
            
            if end > len(ecg_channel):
                break
            
            epoch_ecg = ecg_channel[start:end]
            
            # Detect R-peaks (simplified)
            peaks = _detect_r_peaks_simple(epoch_ecg, ecg_fs)
            
            if len(peaks) >= 2:
                # Calculate RR intervals
                rr_intervals = np.diff(peaks) / ecg_fs  # in seconds
                hr = 60.0 / (np.mean(rr_intervals) + 1e-6)  # bpm
                hr_per_epoch[epoch_idx] = hr
                rr_std_per_epoch[epoch_idx] = np.std(rr_intervals)
            
            # Hjorth mobility of ECG
            hjorth_ecg_per_epoch[epoch_idx] = _hjorth_mobility(epoch_ecg)
    
    # 2. Instantaneous HR
    features[:, 1] = hr_per_epoch
    
    # 3. HR delta from previous epoch
    features[1:, 2] = np.diff(hr_per_epoch)
    
    # 4. RR interval std
    features[:, 3] = rr_std_per_epoch
    
    # 5. Arousal × HR spike interaction (arousal AND HR change > 10 bpm)
    hr_spikes = np.abs(features[:, 2]) > 10
    features[:, 4] = (features[:, 0] > 0) & hr_spikes
    
    # 6. Hjorth mobility (ECG)
    features[:, 5] = hjorth_ecg_per_epoch
    
    # 7. Successive arousal count
    for epoch_idx in range(n_epochs):
        if features[epoch_idx, 0] > 0:
            count = 1
            for j in range(epoch_idx + 1, n_epochs):
                if features[j, 0] > 0:
                    count += 1
                else:
                    break
            features[epoch_idx, 6] = count
    
    # 8. Time since last arousal
    last_arousal_epoch = -100
    for epoch_idx in range(n_epochs):
        if features[epoch_idx, 0] > 0:
            last_arousal_epoch = epoch_idx
        features[epoch_idx, 7] = epoch_idx - last_arousal_epoch
    
    return features


def extract_respiratory_brain_coupling_features(
    phys_data: Dict[str, np.ndarray],
    algo_data: Dict[str, np.ndarray],
    n_epochs: int,
) -> np.ndarray:
    """
    Extract respiratory-brain coupling features (hippocampal hypoxia markers).
    
    Features (6):
    1. Respiratory event present (from CAISR)
    2. Respiratory event type (ordinal encoding)
    3. SpO2 mean in epoch
    4. SpO2 nadir in epoch
    5. Respiratory event × REM flag
    6. Respiratory event × N3 flag
    """
    features = np.zeros((n_epochs, 6), dtype=np.float32)
    
    # Extract respiratory events from CAISR
    resp_trace = algo_data.get('resp_caisr', np.array([]))
    if resp_trace.size > 0:
        resp_trace = np.asarray(resp_trace).reshape(-1)
        n_samples = min(resp_trace.size, n_epochs * EPOCH_SECONDS)
        resp_by_epoch = resp_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
        
        # 1. Respiratory event present
        features[:len(resp_by_epoch), 0] = np.any(resp_by_epoch > 0, axis=1).astype(np.float32)
        
        # 2. Respiratory event type (mode of non-zero values)
        for i in range(len(resp_by_epoch)):
            nonzero = resp_by_epoch[i][resp_by_epoch[i] > 0]
            if len(nonzero) > 0:
                # Use most common event type in epoch
                features[i, 1] = np.median(nonzero)
    
    # Extract SpO2
    spo2_channel = _find_spo2_channel(phys_data)
    if spo2_channel is not None:
        # Validate SpO2 range (should be 0-100 or 0-1)
        if np.median(spo2_channel[spo2_channel > 0]) < 10:
            # Likely 0-1 scaled, convert to percentage
            spo2_channel = spo2_channel * 100
        
        # Extract per-epoch statistics
        for epoch_idx in range(n_epochs):
            start = epoch_idx * EPOCH_SECONDS  # SpO2 typically at 1 Hz
            end = (epoch_idx + 1) * EPOCH_SECONDS
            
            if end > len(spo2_channel):
                break
            
            epoch_spo2 = spo2_channel[start:end]
            epoch_spo2 = epoch_spo2[(epoch_spo2 > 50) & (epoch_spo2 <= 100)]  # Valid range
            
            if len(epoch_spo2) > 0:
                features[epoch_idx, 2] = np.mean(epoch_spo2)
                features[epoch_idx, 3] = np.min(epoch_spo2)
    
    # Extract sleep stage for interaction features
    stage_trace = algo_data.get('stage_caisr', np.array([]))
    if stage_trace.size > 0:
        stage_trace = np.asarray(stage_trace).reshape(-1)
        n_samples = min(stage_trace.size, n_epochs * EPOCH_SECONDS)
        stage_by_epoch = stage_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
        
        for i in range(len(stage_by_epoch)):
            # Mode of stage in epoch
            mode_stage = np.median(stage_by_epoch[i])
            
            # 5. Respiratory event × REM (stage 4)
            if features[i, 0] > 0 and mode_stage == 4:
                features[i, 4] = 1.0
            
            # 6. Respiratory event × N3 (stage 1)
            if features[i, 0] > 0 and mode_stage == 1:
                features[i, 5] = 1.0
    
    return features


def extract_context_position_features(
    algo_data: Dict[str, np.ndarray],
    n_epochs: int,
) -> np.ndarray:
    """
    Extract context and position features (temporal/stage information).
    
    Features (8):
    1. Sleep stage (ordinal: 1=N3, 2=N2, 3=N1, 4=REM, 5=Wake)
    2. CAISR P(N3)
    3. CAISR P(N2)
    4. CAISR P(REM)
    5. CAISR P(Wake)
    6. Elapsed time since sleep onset (normalized 0-1)
    7. Sleep cycle number (estimated)
    8. Limb movement present
    """
    features = np.zeros((n_epochs, 8), dtype=np.float32)
    
    # Extract stage
    stage_trace = algo_data.get('stage_caisr', np.array([]))
    if stage_trace.size > 0:
        stage_trace = np.asarray(stage_trace).reshape(-1)
        n_samples = min(stage_trace.size, n_epochs * EPOCH_SECONDS)
        stage_by_epoch = stage_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
        
        for i in range(len(stage_by_epoch)):
            # 1. Mode stage in epoch
            features[i, 0] = np.median(stage_by_epoch[i])
    
    # Extract stage probabilities
    prob_keys = ['caisr_prob_n3', 'caisr_prob_n2', 'caisr_prob_rem', 'caisr_prob_w']
    for feat_idx, key in enumerate(prob_keys):
        prob_trace = algo_data.get(key, np.array([]))
        if prob_trace.size > 0:
            prob_trace = np.asarray(prob_trace).reshape(-1)
            prob_trace = np.clip(prob_trace, 0, 1)
            n_samples = min(prob_trace.size, n_epochs * EPOCH_SECONDS)
            prob_by_epoch = prob_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
            features[:len(prob_by_epoch), feat_idx + 1] = np.mean(prob_by_epoch, axis=1)
    
    # 6. Elapsed time since sleep onset
    # Find first non-wake epoch
    first_sleep_epoch = 0
    for i in range(n_epochs):
        if features[i, 0] < 5:  # Not wake (stage 5)
            first_sleep_epoch = i
            break
    
    for i in range(n_epochs):
        features[i, 5] = (i - first_sleep_epoch) / max(1, n_epochs - 1)
    
    # 7. Sleep cycle number (rough estimate: REM marks cycle boundaries)
    cycle_num = 1
    for i in range(n_epochs):
        features[i, 6] = cycle_num
        if i > 0 and features[i-1, 0] == 4 and features[i, 0] != 4:  # End of REM
            cycle_num += 1
    
    # 8. Limb movement present
    limb_trace = algo_data.get('limb_caisr', np.array([]))
    if limb_trace.size > 0:
        limb_trace = np.asarray(limb_trace).reshape(-1)
        n_samples = min(limb_trace.size, n_epochs * EPOCH_SECONDS)
        limb_by_epoch = limb_trace[:n_samples].reshape(-1, EPOCH_SECONDS)
        features[:len(limb_by_epoch), 7] = np.any(limb_by_epoch > 0, axis=1).astype(np.float32)
    
    return features


# ============================================================================
# Helper Functions
# ============================================================================

def _find_eeg_channel(
    phys_data: Dict[str, np.ndarray],
    phys_fs: Dict[str, float],
    prefer: list = None
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Find an EEG channel, preferring specified leads."""
    if prefer is None:
        prefer = ['c3', 'c4', 'f3', 'f4', 'o1', 'o2']
    
    # Try preferred channels first
    for pref in prefer:
        for key in phys_data.keys():
            if pref in key.lower():
                return phys_data[key], phys_fs[key]
    
    # Fall back to any channel with 'eeg' or common lead names
    eeg_keywords = ['eeg', 'c3', 'c4', 'f3', 'f4', 'o1', 'o2', 'fz', 'cz', 'pz']
    for key in phys_data.keys():
        if any(kw in key.lower() for kw in eeg_keywords):
            return phys_data[key], phys_fs[key]
    
    return None, None


def _find_ecg_channel(
    phys_data: Dict[str, np.ndarray],
    phys_fs: Dict[str, float]
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Find ECG channel."""
    ecg_keywords = ['ecg', 'ekg', 'hr', 'heart']
    for key in phys_data.keys():
        if any(kw in key.lower() for kw in ecg_keywords):
            return phys_data[key], phys_fs[key]
    return None, None


def _find_spo2_channel(phys_data: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Find SpO2 channel."""
    spo2_keywords = ['spo2', 'sao2', 'oxygen', 'o2sat']
    for key in phys_data.keys():
        if any(kw in key.lower() for kw in spo2_keywords):
            return phys_data[key]
    return None


def _resample_if_needed(signal_arr: np.ndarray, src_fs: float, target_fs: float) -> np.ndarray:
    """Resample signal if needed."""
    if np.abs(src_fs - target_fs) < 0.1:
        return signal_arr
    
    num_samples = int(len(signal_arr) * target_fs / src_fs)
    return signal.resample(signal_arr, num_samples)


def _bandpass_filter(sig: np.ndarray, low: float, high: float, fs: float) -> np.ndarray:
    """Apply bandpass filter."""
    nyq = fs / 2
    low_norm = low / nyq
    high_norm = high / nyq
    
    # Ensure valid frequency range
    low_norm = np.clip(low_norm, 0.01, 0.99)
    high_norm = np.clip(high_norm, low_norm + 0.01, 0.99)
    
    sos = signal.butter(4, [low_norm, high_norm], btype='band', output='sos')
    return signal.sosfilt(sos, sig)


def _detect_spindles_simple(epoch_signal: np.ndarray, fs: float) -> list:
    """
    Simplified spindle detection (sigma band burst detection).
    Returns list of (start_idx, end_idx, peak_freq).
    """
    # Filter in sigma band (11-16 Hz)
    sigma_filtered = _bandpass_filter(epoch_signal, 11, 16, fs)
    
    # Compute envelope
    analytic_signal = signal.hilbert(sigma_filtered)
    envelope = np.abs(analytic_signal)
    
    # Threshold: 1.5x median envelope
    threshold = 1.5 * np.median(envelope)
    
    # Find bursts lasting 0.5-2 seconds
    above_threshold = envelope > threshold
    min_duration = int(0.5 * fs)
    max_duration = int(2.0 * fs)
    
    spindles = []
    in_spindle = False
    start_idx = 0
    
    for i in range(len(above_threshold)):
        if above_threshold[i] and not in_spindle:
            start_idx = i
            in_spindle = True
        elif not above_threshold[i] and in_spindle:
            duration = i - start_idx
            if min_duration <= duration <= max_duration:
                # Compute peak frequency in this segment
                freqs, psd = signal.welch(sigma_filtered[start_idx:i], fs=fs, nperseg=min(128, i-start_idx))
                peak_freq = freqs[np.argmax(psd)]
                spindles.append((start_idx, i, peak_freq))
            in_spindle = False
    
    return spindles


def _detect_r_peaks_simple(ecg_signal: np.ndarray, fs: float) -> np.ndarray:
    """Simplified R-peak detection using findpeaks."""
    # Bandpass filter 5-15 Hz
    filtered = _bandpass_filter(ecg_signal, 5, 15, fs)
    
    # Square signal to emphasize peaks
    squared = filtered ** 2
    
    # Find peaks with minimum distance constraint (0.4s = 150 bpm max)
    min_distance = int(0.4 * fs)
    peaks, _ = signal.find_peaks(squared, distance=min_distance, height=np.std(squared))
    
    return peaks


def _hjorth_mobility(sig: np.ndarray) -> float:
    """Compute Hjorth mobility (normalized frequency measure)."""
    if len(sig) < 2:
        return 0.0
    
    diff_sig = np.diff(sig)
    mobility = np.std(diff_sig) / (np.std(sig) + 1e-12)
    
    return mobility if np.isfinite(mobility) else 0.0
