#!/usr/bin/env python
"""
new-team-code.py — PhysioNet 2026 · Cognitive Impairment from PSG
Architecture: Gated-Attention MIL (44-feature bags) + stacked whole-night tabular ensemble.
"""

################################################################################
# Imports
################################################################################

import hashlib, json, math, os, random, sys, tempfile
from collections import Counter, deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import joblib
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "No module named 'joblib'. Install with:\n"
        f"  {sys.executable} -m pip install -r requirements.txt"
    ) from e

import numpy as np
import pandas as pd
import scipy.signal as sp_signal
from scipy.stats import kurtosis, skew
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from helper_code import (
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    DEMOGRAPHICS_FILE,
    HEADERS,
    PHYSIOLOGICAL_DATA_SUBFOLDER,
    derive_bipolar_signal,
    load_age,
    load_demographics,
    load_rename_rules,
    load_sex,
    load_signal_data,
    standardize_channel_names_rename_only,
)

################################################################################
# Paths & seed
################################################################################

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, 'channel_table.csv')
SEED             = 42


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stable_hash32(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _runtime_cache_dir(data_folder: str, tag: str) -> str:
    cache_key = hashlib.md5(os.path.abspath(data_folder).encode("utf-8")).hexdigest()[:10]
    path = os.path.join(tempfile.gettempdir(), f'physionet_{tag}_{cache_key}')
    os.makedirs(path, exist_ok=True)
    return path


def _average_feature_vectors(vectors: List[np.ndarray], dim: int) -> np.ndarray:
    if not vectors:
        return np.zeros(dim, dtype=np.float32)
    if len(vectors) == 1:
        return vectors[0].astype(np.float32, copy=False)
    return np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32)


def _should_log_progress(index: int, total: int, every: int = 50) -> bool:
    if total <= 0:
        return False
    if index <= 1 or index == total:
        return True
    return (index % max(1, every)) == 0


################################################################################
# Configuration
################################################################################

@dataclass
class _MILConfig:
    # Bag construction
    # 960 = ~8-hour night at 30-s epochs; keeps full recording for most patients.
    # Stratified sampling by sleep stage activates only if the recording is longer.
    max_epochs_per_patient: int   = 960
    min_valid_epochs:       int   = 5

    # Training
    num_train_epochs: int   = 160
    batch_size:       int   = 16
    lr:               float = 2e-4
    weight_decay:     float = 1e-3
    patience:         int   = 25
    min_train_epochs: int   = 20
    min_fold_retrain_epochs: int = 5
    min_final_retrain_epochs: int = 20
    grad_clip:        float = 1.0
    epoch_dropout:    float = 0.15
    n_cache_workers:  int   = -1
    dominant_site_min_records:  int   = 120
    dominant_site_min_fraction: float = 0.55
    dominant_site_train_frac:   float = 0.60
    fusion_min_gain:            float = 0.01
    mil_site_adv_weight:        float = 0.003
    mil_site_adv_warmup_epochs: int   = 10
    mil_feature_fusion_dim:     int   = 12
    tabular_inner_splits:       int   = 4
    tabular_use_feature_fusion: bool  = True
    mil_site_adv_candidates:    Tuple[float, ...] = (0.0, 0.003, 0.01)
    enable_transition_context_features: bool = True

    mil_embedding_fusion_min_auc: float = 0.62

    # Model  — 44 features: A(8)+B(6)+C(8)+D(6)+E(6)+F(10)
    feature_dim: int = 44
    hidden_dim:  int = 128
    embed_dim:   int = 64
    attn_dim:    int = 32


################################################################################
# Channel priority lists & bipolar rules
################################################################################

_EEG_DELTA_PRIMARY    = ['f3-m2', 'f4-m1', 'f3', 'f4']
_EEG_DELTA_FALLBACK   = ['c3-m2', 'c4-m1', 'c3', 'c4']
_EEG_SPINDLE_PRIMARY  = ['c3-m2', 'c4-m1', 'c3', 'c4']
_EEG_SPINDLE_FALLBACK = ['f3-m2', 'f4-m1', 'f3', 'f4']
_ECG_PRIORITY  = ['ecg', 'ekg', 'ecg-la', 'ecg l', 'ecg i', 'ecg ii']
_SPO2_PRIORITY = ['spo2', 'sao2', 'osat']

_BIPOLAR_RULES = [
    ('c3-m2', 'c3', ['m2']), ('c4-m1', 'c4', ['m1']),
    ('f3-m2', 'f3', ['m2']), ('f4-m1', 'f4', ['m1']),
    ('o1-m2', 'o1', ['m2']), ('o2-m1', 'o2', ['m1']),
    ('e1-m2', 'e1', ['m2']), ('e2-m1', 'e2', ['m1']),
]


################################################################################
# Shared signal helpers
################################################################################

def _load_mapped_signals_for_record(
    data_folder: str,
    bids_folder: str,
    site_id: str,
    session_id: int,
    rename_rules: Dict[str, List[str]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    phys = (
        Path(data_folder)
        / PHYSIOLOGICAL_DATA_SUBFOLDER
        / site_id
        / f"{bids_folder}_ses-{session_id}.edf"
    )
    if not phys.exists():
        return {}, {}
    try:
        raw, fs_raw = load_signal_data(str(phys))
    except Exception:
        return {}, {}

    rename_map, drops = standardize_channel_names_rename_only(list(raw.keys()), rename_rules)
    mapped: Dict[str, np.ndarray] = {}
    mapped_fs: Dict[str, float] = {}
    for old, sig in raw.items():
        if old in drops:
            continue
        new = rename_map.get(old, old.lower())
        mapped[new] = sig
        mapped_fs[new] = float(fs_raw.get(old, 0.0))

    for target, pos, negs in _BIPOLAR_RULES:
        if target in mapped or pos not in mapped:
            continue
        if not all(n in mapped for n in negs):
            continue
        if len({mapped_fs.get(n, 0.0) for n in [pos] + negs}) != 1:
            continue
        ref = mapped[negs[0]] if len(negs) == 1 else tuple(mapped[n] for n in negs)
        derived = derive_bipolar_signal(mapped[pos], ref)
        if derived is not None:
            mapped[target] = derived
            mapped_fs[target] = mapped_fs[pos]
    return mapped, mapped_fs


def _pick_channel(mapped: Dict[str, np.ndarray], priority: List[str]) -> Optional[str]:
    for ch in priority:
        if ch in mapped and mapped[ch] is not None and len(mapped[ch]) > 0:
            return ch
    return None


def _resample_signal(sig: Optional[np.ndarray], fs: float, target_fs: float) -> Optional[np.ndarray]:
    if sig is None or len(sig) == 0 or fs <= 0 or target_fs <= 0:
        return None
    sig = np.asarray(sig, dtype=np.float32)
    if abs(fs - target_fs) < 1e-6:
        return sig
    new_len = max(1, int(round(len(sig) * target_fs / fs)))
    return sp_signal.resample(sig, new_len).astype(np.float32)


def _hjorth_mobility_complexity(sig: Optional[np.ndarray]) -> Tuple[float, float]:
    if sig is None or len(sig) < 4:
        return 0.0, 0.0
    sig = np.asarray(sig, dtype=np.float32)
    var0 = float(np.var(sig))
    if var0 <= 1e-12:
        return 0.0, 0.0
    d1 = np.diff(sig)
    var1 = float(np.var(d1))
    mobility = float(np.sqrt(var1 / max(var0, 1e-12)))
    if len(d1) < 3 or var1 <= 1e-12:
        return mobility, 0.0
    d2 = np.diff(d1)
    var2 = float(np.var(d2))
    complexity = float(np.sqrt(var2 / max(var1, 1e-12)) / max(mobility, 1e-12))
    return mobility, complexity


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    return float(roc_auc_score(y_true, scores)) if np.unique(y_true).size > 1 else 0.5


################################################################################
# Per-epoch feature extraction — 44 features (8+6+8+6+6+10)
################################################################################

def _welch_psd(sig: np.ndarray, fs: float):
    nperseg = min(max(int(fs * 4), 16), len(sig))
    return sp_signal.welch(sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)


def _band_power(psd, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(np.trapz(psd[m], freqs[m])) if np.any(m) else 0.0


# ── Group A: EEG Delta Integrity (8 features) ─────────────────────────────────
def compute_eeg_delta_features(
    sig:          Optional[np.ndarray],
    fs:           float,
    delta_env_ep: Optional[np.ndarray] = None,   # patient-level pre-filtered envelope slice
) -> np.ndarray:
    if sig is None or len(sig) < max(int(fs * 2), 32):
        return np.zeros(8, dtype=np.float32)
    try:
        sig = sig.astype(np.float32)
        freqs, psd = _welch_psd(sig, fs)

        total_p = _band_power(psd, freqs, 0.5, 30.0) + 1e-12
        so_p    = _band_power(psd, freqs, 0.5,  1.0)
        delta_p = _band_power(psd, freqs, 1.0,  4.0)
        theta_p = _band_power(psd, freqs, 4.0,  8.0)
        alpha_p = _band_power(psd, freqs, 8.0, 13.0)

        rel_delta = delta_p / total_p
        rel_so    = so_p   / total_p

        d_mask = (freqs >= 1.0) & (freqs < 4.0)
        delta_peak_freq = float(freqs[d_mask][np.argmax(psd[d_mask])]) if np.any(d_mask) else 0.0

        if delta_env_ep is not None and len(delta_env_ep) > int(fs):
            env = delta_env_ep
        else:
            try:
                b, a = sp_signal.butter(4, [1.0, 4.0], btype='bandpass', fs=fs)
                env  = np.abs(sp_signal.hilbert(sp_signal.filtfilt(b, a, sig)))
            except Exception:
                env  = np.zeros_like(sig)
        lag = int(fs)
        if len(env) > lag + 1:
            r = float(np.corrcoef(env[:-lag], env[lag:])[0, 1])
            delta_cont = r if np.isfinite(r) else 0.0
        else:
            delta_cont = 0.0

        broad_mask = (freqs >= 0.5) & (freqs < 30.0)
        cum = np.cumsum(psd[broad_mask]); cum /= cum[-1] + 1e-12
        idx90 = min(int(np.searchsorted(cum, 0.90)), broad_mask.sum() - 1)
        spec_edge = float(freqs[broad_mask][idx90])

        dar = min(delta_p / max(alpha_p, 1e-12), 100.0)
        dtr = min(delta_p / max(theta_p, 1e-12), 100.0)

        psd_b = psd[broad_mask]
        pn    = psd_b / (psd_b.sum() + 1e-12)
        spec_ent = float(-np.sum(pn * np.log(pn + 1e-12)) / np.log(len(pn) + 1))

        return np.array([rel_delta, rel_so, delta_peak_freq, delta_cont,
                         spec_edge, dar, dtr, spec_ent], dtype=np.float32)
    except Exception:
        return np.zeros(8, dtype=np.float32)


# ── Group B: EEG Spindle & Thalamocortical (6 features) ───────────────────────
def compute_eeg_spindle_features(
    sig:             Optional[np.ndarray],
    fs:              float,
    sigma_env_ep:    Optional[np.ndarray] = None,
    sigma_filt_ep:   Optional[np.ndarray] = None,
    sigma_threshold: float = 0.0,
) -> np.ndarray:
    if sig is None or len(sig) < max(int(fs * 2), 32):
        return np.zeros(6, dtype=np.float32)
    try:
        sig = sig.astype(np.float32)
        freqs, psd = _welch_psd(sig, fs)

        total_p = _band_power(psd, freqs, 0.5, 30.0) + 1e-12
        delta_p = _band_power(psd, freqs, 1.0,  4.0)
        sigma_p = _band_power(psd, freqs, 12.0, 16.0)
        rel_sigma         = sigma_p / total_p
        sigma_delta_ratio = min(sigma_p / max(delta_p, 1e-12), 100.0)

        if sigma_env_ep is not None and sigma_filt_ep is not None and sigma_threshold > 0:
            s_env  = sigma_env_ep
            s_filt = sigma_filt_ep
            thresh = sigma_threshold
        else:
            try:
                b, a   = sp_signal.butter(4, [11.0, 16.0], btype='bandpass', fs=fs)
                s_filt = sp_signal.filtfilt(b, a, sig)
                s_env  = np.abs(sp_signal.hilbert(s_filt))
                thresh = max(2.0 * float(np.median(s_env)), 1e-12)
            except Exception:
                s_env = s_filt = None; thresh = 1.0

        spindle_present = spindle_count = mean_spin_freq = 0.0
        if s_env is not None:
            above = (s_env > thresh).astype(int)
            diff  = np.diff(above, prepend=0)
            starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
            if len(starts) > 0:
                if len(ends) < len(starts):
                    ends = np.append(ends, len(above) - 1)
                min_s, max_s = int(0.5 * fs), int(3.0 * fs)
                valid = [(s, e) for s, e in zip(starts, ends) if min_s <= (e - s) <= max_s]
                spindle_present = 1.0 if valid else 0.0
                spindle_count   = float(len(valid))
                freqs_v = []
                for s, e in valid:
                    chunk = s_filt[s:e]
                    if len(chunk) > 8:
                        f, p = sp_signal.periodogram(chunk, fs=fs)
                        sm = (f >= 11.0) & (f <= 16.0)
                        if np.any(sm) and p[sm].sum() > 0:
                            freqs_v.append(float(f[sm][np.argmax(p[sm])]))
                mean_spin_freq = float(np.mean(freqs_v)) if freqs_v else 0.0

        var_sig    = float(np.var(sig))
        hjorth_mob = min(float(np.sqrt(np.var(np.diff(sig)) / max(var_sig, 1e-12))), 1000.0)

        return np.array([spindle_present, spindle_count, mean_spin_freq,
                         sigma_delta_ratio, rel_sigma, hjorth_mob], dtype=np.float32)
    except Exception:
        return np.zeros(6, dtype=np.float32)


# ── Group C: Autonomic & Arousal (8 features) ─────────────────────────────────
def compute_autonomic_features(
    ecg_ep:           Optional[np.ndarray],
    fs_ecg:           float,
    arousal_trace:    np.ndarray,
    prev_hr:          float,
    arousal_streak:   int,
    time_since_arous: int,
    prefiltered:      bool = False,
) -> Tuple[np.ndarray, float]:
    arousal_present = 1.0 if np.any(arousal_trace > 0) else 0.0
    inst_hr = hr_delta = rr_std = ar_spike = hjorth_ecg = 0.0

    if ecg_ep is not None and len(ecg_ep) >= max(int(fs_ecg * 5), 16):
        try:
            ecg = ecg_ep.astype(np.float32)
            if not prefiltered:
                b, a  = sp_signal.butter(4, [1.0, 40.0], btype='bandpass', fs=fs_ecg)
                ecg_f = sp_signal.filtfilt(b, a, ecg)
            else:
                ecg_f = ecg
            prominence = max(0.5 * float(np.std(ecg_f)), 1e-6)
            min_dist   = max(int(fs_ecg * 0.3), 1)
            peaks, _   = sp_signal.find_peaks(ecg_f, prominence=prominence, distance=min_dist)
            if len(peaks) >= 2:
                rr   = np.diff(peaks) / fs_ecg
                rr_v = rr[(rr >= 0.3) & (rr <= 2.0)]
                if len(rr_v) >= 1:
                    inst_hr  = 60.0 / float(np.mean(rr_v))
                    hr_delta = inst_hr - prev_hr if prev_hr > 0 else 0.0
                    rr_std   = float(np.std(rr_v) * 1000)
                    ar_spike = 1.0 if (arousal_present > 0 and abs(hr_delta) > 10) else 0.0
            var_ecg    = float(np.var(ecg_f))
            hjorth_ecg = min(float(np.sqrt(np.var(np.diff(ecg_f)) / max(var_ecg, 1e-12))), 1000.0)
        except Exception:
            pass

    updated_hr = inst_hr if inst_hr > 0 else prev_hr
    feats = np.array([arousal_present, inst_hr, hr_delta, rr_std, ar_spike, hjorth_ecg,
                      float(min(arousal_streak, 60)), float(min(time_since_arous, 60))],
                     dtype=np.float32)
    return feats, updated_hr


# ── Group D: Respiratory-Brain Coupling (6 features) ──────────────────────────
def compute_respiratory_features(
    spo2_ep:    Optional[np.ndarray],
    fs_spo2:    float,
    resp_trace: np.ndarray,
    stage:      int,
) -> np.ndarray:
    resp_present   = 1.0 if np.any(resp_trace > 0) else 0.0
    resp_type_norm = min(float(np.max(resp_trace)) / 5.0, 1.0) if len(resp_trace) > 0 else 0.0
    spo2_mean = spo2_nadir = 0.0
    if spo2_ep is not None and len(spo2_ep) > 0:
        spo2 = spo2_ep.astype(np.float32)
        if float(np.median(spo2)) < 2.0 and float(np.max(spo2)) <= 1.0:
            spo2 *= 100.0
        valid = spo2[(spo2 >= 50) & (spo2 <= 100)]
        if len(valid) > 0:
            spo2_mean  = float(np.mean(valid))
            spo2_nadir = float(np.min(valid))
    resp_rem = resp_present * (1.0 if stage == 4 else 0.0)
    resp_n3  = resp_present * (1.0 if stage == 1 else 0.0)
    return np.array([resp_present, resp_type_norm, spo2_mean, spo2_nadir,
                     resp_rem, resp_n3], dtype=np.float32)


# ── Group E: Context & Position (6 features) ──────────────────────────────────
# prob_n2 and prob_rem are NOT exposed by CAISR — removed to avoid constant-zero slots.
def compute_context_features(
    stage:            int,
    prob_n3:          float,
    prob_wake:        float,
    elapsed_fraction: float,
    cycle_number:     int,
    limb_trace:       np.ndarray,
) -> np.ndarray:
    limb_present = 1.0 if np.any(limb_trace > 0) else 0.0
    return np.array([float(stage), float(prob_n3), float(prob_wake),
                     float(np.clip(elapsed_fraction, 0, 1)),
                     float(min(cycle_number, 6)), limb_present], dtype=np.float32)


# ── Group F: Transition & Vulnerable-State Burden (10 features) ──────────────
def compute_transition_context_features(
    stage: int,
    prev_stage: int,
    recent_resp: deque,
    recent_rem_resp: deque,
    recent_n3_resp: deque,
    recent_arousal: deque,
    recent_ar_spike: deque,
    recent_abs_hr_delta: deque,
    recent_transition: deque,
) -> np.ndarray:
    transition_flag = 1.0 if prev_stage > 0 and prev_stage != stage else 0.0
    deep_sleep_break = 1.0 if prev_stage == 1 and stage in (3, 5) else 0.0
    wake_from_sleep = 1.0 if stage == 5 and prev_stage in (1, 2, 4) else 0.0
    return np.array([
        transition_flag,
        deep_sleep_break,
        wake_from_sleep,
        _safe_mean(np.asarray(recent_resp, dtype=np.float32)),
        _safe_mean(np.asarray(recent_rem_resp, dtype=np.float32)),
        _safe_mean(np.asarray(recent_n3_resp, dtype=np.float32)),
        _safe_mean(np.asarray(recent_arousal, dtype=np.float32)),
        _safe_mean(np.asarray(recent_ar_spike, dtype=np.float32)),
        _safe_mean(np.asarray(recent_abs_hr_delta, dtype=np.float32)),
        _safe_mean(np.asarray(recent_transition, dtype=np.float32)),
    ], dtype=np.float32)


################################################################################
# Bag-builder helpers
################################################################################

def _safe_slice(
    arr: Optional[np.ndarray], epoch_idx: int, epoch_sec: float, fs: float
) -> Optional[np.ndarray]:
    if arr is None:
        return None
    s = int(epoch_idx * epoch_sec * fs)
    e = s + int(epoch_sec * fs)
    if e > len(arr) or s >= e:
        return None
    return arr[s:e]


def _anno_trace(arr, epoch_idx, fs_anno):
    """Return the annotation trace for one epoch; zeros if out of bounds."""
    result = _safe_slice(arr, epoch_idx, 30, fs_anno)
    n = max(1, int(30 * fs_anno))
    return result if (result is not None and len(result) > 0) else np.zeros(n)


def _infer_anno_fs(arr: np.ndarray, n_epochs: int) -> float:
    """Infer annotation sampling rate from array length and epoch count.
    e.g. 1 Hz → 30 samples/epoch; 2 Hz → 60 samples/epoch.
    Returns fs in Hz (defaults to 1.0 if indeterminate).
    """
    if n_epochs <= 0 or len(arr) == 0:
        return 1.0
    samples_per_epoch = len(arr) / n_epochs
    return max(samples_per_epoch / 30.0, 1.0 / 30.0)


def _stratified_sample_epochs(
    features: np.ndarray,
    stages:   np.ndarray,
    max_n:    int,
    seed:     int,
) -> np.ndarray:
    """Sample max_n epochs preserving sleep-stage distribution."""
    n = len(features)
    if n <= max_n:
        return features
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(stages, return_counts=True)
    alloc = np.round(counts / counts.sum() * max_n).astype(int)
    # Fix rounding so total == max_n
    diff = max_n - alloc.sum()
    if diff != 0:
        alloc[np.argmax(counts)] += diff
    keep = []
    for stage, n_take in zip(unique, alloc):
        idx    = np.where(stages == stage)[0]
        n_take = int(max(0, min(n_take, len(idx))))
        if n_take > 0:
            keep.extend(rng.choice(idx, n_take, replace=False))
    return features[np.sort(keep)]


################################################################################
# PSGBagBuilder
# Patient-level pre-filtering: Butterworth + Hilbert run ONCE per patient,
# cutting ~3800 filter calls (4 filters × 960 epochs) down to 4 total.
################################################################################

class PSGBagBuilder:
    """Converts one patient record → (N_epochs, 34) feature array, with disk cache."""

    def __init__(
        self,
        data_folder: str,
        cache_dir:   str,
        channel_csv: str,
        cfg:         _MILConfig,
    ) -> None:
        self.data_folder  = Path(data_folder)
        self.cache_dir    = Path(cache_dir)
        self.channel_csv  = str(channel_csv)
        self.cfg          = cfg
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rename_rules = load_rename_rules(channel_csv)

    # ── cache ──────────────────────────────────────────────────────────────────

    def _cache_path(self, bids_folder: str, site_id: str, session_id: int) -> Path:
        key    = json.dumps({'b': bids_folder, 'site': site_id, 's': session_id,
                             'N': self.cfg.max_epochs_per_patient,
                             'fd': self.cfg.feature_dim, 'v': CACHE_VERSION},
                            sort_keys=True).encode()
        digest = hashlib.md5(key).hexdigest()[:10]
        return self.cache_dir / f"{site_id}_{bids_folder}_ses{session_id}_{digest}.npz"

    # ── signal loading ──────────────────────────────────────────────────────────

    def _load_mapped_signals(
        self, bids_folder: str, site_id: str, session_id: int
    ) -> Tuple[Dict, Dict]:
        phys = (self.data_folder / PHYSIOLOGICAL_DATA_SUBFOLDER / site_id
                / f"{bids_folder}_ses-{session_id}.edf")
        if not phys.exists():
            return {}, {}
        try:
            raw, fs_raw = load_signal_data(str(phys))
        except Exception:
            return {}, {}

        rename_map, drops = standardize_channel_names_rename_only(list(raw.keys()), self.rename_rules)
        mapped, mapped_fs = {}, {}
        for old, sig in raw.items():
            if old in drops:
                continue
            new = rename_map.get(old, old.lower())
            mapped[new]    = sig
            mapped_fs[new] = float(fs_raw.get(old, 0.0))

        for target, pos, negs in _BIPOLAR_RULES:
            if target in mapped or pos not in mapped:
                continue
            if not all(n in mapped for n in negs):
                continue
            if len({mapped_fs.get(n, 0.0) for n in [pos] + negs}) != 1:
                continue
            ref     = mapped[negs[0]] if len(negs) == 1 else tuple(mapped[n] for n in negs)
            derived = derive_bipolar_signal(mapped[pos], ref)
            if derived is not None:
                mapped[target]    = derived
                mapped_fs[target] = mapped_fs[pos]
        return mapped, mapped_fs

    @staticmethod
    def _pick(mapped, priority):
        for ch in priority:
            if ch in mapped and mapped[ch] is not None and len(mapped[ch]) > 0:
                return ch
        return None

    @staticmethod
    def _pick_many(mapped, priority, limit: int = 2):
        picks: List[str] = []
        for ch in priority:
            if ch in mapped and mapped[ch] is not None and len(mapped[ch]) > 0 and ch not in picks:
                picks.append(ch)
                if len(picks) >= limit:
                    break
        return picks

    # ── patient-level pre-filter (THE KEY OPTIMISATION) ───────────────────────

    @staticmethod
    def _prefilter_eeg(eeg, fs_eeg):
        pf = dict(delta_env=None, sigma_env=None, sigma_filt=None, sigma_threshold=0.0)
        if eeg is not None and len(eeg) >= int(fs_eeg * 30):
            try:
                eeg_f32 = eeg.astype(np.float32)
                fs = float(fs_eeg)
                b_d, a_d = sp_signal.butter(4, [1.0, 4.0], btype='bandpass', fs=fs)
                b_s, a_s = sp_signal.butter(4, [11.0, 16.0], btype='bandpass', fs=fs)
                d_filt = sp_signal.filtfilt(b_d, a_d, eeg_f32)
                s_filt = sp_signal.filtfilt(b_s, a_s, eeg_f32)
                pf['delta_env'] = np.abs(sp_signal.hilbert(d_filt)).astype(np.float32)
                pf['sigma_filt'] = s_filt.astype(np.float32)
                pf['sigma_env'] = np.abs(sp_signal.hilbert(s_filt)).astype(np.float32)
                pf['sigma_threshold'] = max(2.0 * float(np.median(pf['sigma_env'])), 1e-12)
            except Exception:
                pass
        return pf

    @staticmethod
    def _prefilter_ecg(ecg, fs_ecg):
        if ecg is not None and len(ecg) >= int(fs_ecg * 5):
            try:
                b_e, a_e = sp_signal.butter(4, [1.0, 40.0], btype='bandpass', fs=float(fs_ecg))
                return sp_signal.filtfilt(b_e, a_e, ecg.astype(np.float32))
            except Exception:
                return None
        return None

    # ── main build ─────────────────────────────────────────────────────────────

    def build_patient(
        self, bids_folder: str, site_id: str, session_id: int
    ) -> Optional[np.ndarray]:
        cache = self._cache_path(bids_folder, site_id, session_id)
        if cache.exists():
            try:
                cached = np.load(cache)['features']
                if (
                    cached.ndim == 2
                    and cached.shape[1] == self.cfg.feature_dim
                    and len(cached) >= self.cfg.min_valid_epochs
                ):
                    return cached
            except Exception:
                pass
            # Corrupt/stale cache entry: force rebuild.
            cache.unlink(missing_ok=True)

        anno_path = (self.data_folder / ALGORITHMIC_ANNOTATIONS_SUBFOLDER / site_id
                     / f"{bids_folder}_ses-{session_id}_caisr_annotations.edf")
        if not anno_path.exists():
            return None
        try:
            anno, _ = load_signal_data(str(anno_path))
        except Exception:
            return None

        stages    = np.asarray(anno.get('stage_caisr', np.array([])))
        valid_idx = np.where((stages >= 1) & (stages <= 5))[0]
        if len(valid_idx) < self.cfg.min_valid_epochs:
            return None

        n_ep = len(stages)

        # Load annotation traces and infer their actual sampling rates from array length.
        # resp_caisr / limb_caisr are typically 1 Hz (30 samples/epoch).
        # arousal_caisr may be 1 or 2 Hz depending on CAISR version.
        resp_arr  = np.asarray(anno.get('resp_caisr',    np.zeros(n_ep * 30)))
        arous_arr = np.asarray(anno.get('arousal_caisr', np.zeros(n_ep * 30)))
        limb_arr  = np.asarray(anno.get('limb_caisr',    np.zeros(n_ep * 30)))
        fs_resp   = _infer_anno_fs(resp_arr,  n_ep)
        fs_arous  = _infer_anno_fs(arous_arr, n_ep)
        fs_limb   = _infer_anno_fs(limb_arr,  n_ep)

        prob_n3 = np.asarray(anno.get('caisr_prob_n3', np.zeros(n_ep)))
        prob_w  = np.asarray(anno.get('caisr_prob_w',  np.zeros(n_ep)))
        # prob_n2 / prob_rem: try both known key variants, zero-fill if absent
        # (CAISR does not currently expose these per challenge documentation)
        prob_n2  = np.asarray(anno.get('caisr_prob_n2', anno.get('prob_n2', np.zeros(n_ep))))
        prob_rem = np.asarray(anno.get('caisr_prob_r',  anno.get('prob_rem', np.zeros(n_ep))))

        mapped, mapped_fs = self._load_mapped_signals(bids_folder, site_id, session_id)
        eeg_delta_chs = self._pick_many(mapped, _EEG_DELTA_PRIMARY, limit=2)
        if not eeg_delta_chs:
            eeg_delta_chs = self._pick_many(mapped, _EEG_DELTA_FALLBACK, limit=2)
        eeg_spindle_chs = self._pick_many(mapped, _EEG_SPINDLE_PRIMARY, limit=2)
        if not eeg_spindle_chs:
            eeg_spindle_chs = self._pick_many(mapped, _EEG_SPINDLE_FALLBACK, limit=2)
        ecg_ch  = self._pick(mapped, _ECG_PRIORITY)
        spo2_ch = self._pick(mapped, _SPO2_PRIORITY)
        ecg     = mapped.get(ecg_ch)  if ecg_ch  else None
        spo2    = mapped.get(spo2_ch) if spo2_ch else None
        fs_ecg  = mapped_fs.get(ecg_ch,  256.0) if ecg_ch  else 256.0
        fs_spo2 = mapped_fs.get(spo2_ch,   1.0) if spo2_ch else   1.0

        # Pre-filter ONCE per selected EEG lead. Delta uses bilateral frontal EEG
        # when available; spindle uses bilateral central EEG when available.
        eeg_pf = {}
        for ch in sorted(set(eeg_delta_chs + eeg_spindle_chs)):
            eeg_pf[ch] = self._prefilter_eeg(mapped.get(ch), mapped_fs.get(ch, 256.0))
        ecg_filt = self._prefilter_ecg(ecg, fs_ecg)

        first_sleep = next((int(i) for i in valid_idx if stages[i] != 5), None)
        total_sleep = float(sum(1 for i in valid_idx if stages[i] != 5))

        prev_hr      = 0.0
        prev_stage   = 0
        arous_streak = 0
        since_arous  = 60
        recent_resp = deque(maxlen=5)
        recent_rem_resp = deque(maxlen=5)
        recent_n3_resp = deque(maxlen=5)
        recent_arousal = deque(maxlen=5)
        recent_ar_spike = deque(maxlen=5)
        recent_abs_hr_delta = deque(maxlen=5)
        recent_transition = deque(maxlen=5)
        all_feats:  List[np.ndarray] = []
        all_stages: List[int]        = []

        for idx in valid_idx:
            idx   = int(idx)
            stage = int(stages[idx])

            if first_sleep is not None and idx >= first_sleep:
                elapsed = (idx - first_sleep) / max(total_sleep, 1.0)
                cycle   = int((idx - first_sleep) * 30 / 5400) + 1
            else:
                elapsed = 0.0; cycle = 0

            resp_t  = _anno_trace(resp_arr,  idx, fs_resp)
            arous_t = _anno_trace(arous_arr, idx, fs_arous)
            limb_t  = _anno_trace(limb_arr,  idx, fs_limb)

            spo2_ep = _safe_slice(spo2, idx, 30, fs_spo2)
            ecg_filt_ep   = _safe_slice(ecg_filt, idx, 30, fs_ecg)

            pn3 = float(prob_n3[idx]) if idx < len(prob_n3) else 0.0
            pw  = float(prob_w[idx])  if idx < len(prob_w)  else 0.0

            delta_feature_vecs: List[np.ndarray] = []
            for ch in eeg_delta_chs:
                fs = mapped_fs.get(ch, 256.0)
                sig_ep = _safe_slice(mapped.get(ch), idx, 30, fs)
                pf = eeg_pf.get(ch, {})
                delta_env_ep = _safe_slice(pf.get('delta_env'), idx, 30, fs)
                delta_feature_vecs.append(
                    compute_eeg_delta_features(sig_ep, fs, delta_env_ep=delta_env_ep)
                )
            fa = _average_feature_vectors(delta_feature_vecs, 8)

            spindle_feature_vecs: List[np.ndarray] = []
            for ch in eeg_spindle_chs:
                fs = mapped_fs.get(ch, 256.0)
                sig_ep = _safe_slice(mapped.get(ch), idx, 30, fs)
                pf = eeg_pf.get(ch, {})
                sigma_env_ep = _safe_slice(pf.get('sigma_env'), idx, 30, fs)
                sigma_filt_ep = _safe_slice(pf.get('sigma_filt'), idx, 30, fs)
                spindle_feature_vecs.append(
                    compute_eeg_spindle_features(
                        sig_ep,
                        fs,
                        sigma_env_ep=sigma_env_ep,
                        sigma_filt_ep=sigma_filt_ep,
                        sigma_threshold=float(pf.get('sigma_threshold', 0.0)),
                    )
                )
            fb = _average_feature_vectors(spindle_feature_vecs, 6)
            fc, prev_hr = compute_autonomic_features(
                ecg_filt_ep, fs_ecg, arous_t, prev_hr, arous_streak, since_arous,
                prefiltered=(ecg_filt_ep is not None))
            fd = compute_respiratory_features(spo2_ep, fs_spo2, resp_t, stage)
            fe = compute_context_features(stage, pn3, pw, elapsed, cycle, limb_t)
            transition_flag = 1.0 if prev_stage > 0 and prev_stage != stage else 0.0
            recent_transition.append(transition_flag)
            recent_resp.append(float(fd[0]))
            recent_rem_resp.append(float(fd[4]))
            recent_n3_resp.append(float(fd[5]))
            recent_arousal.append(float(fc[0]))
            recent_ar_spike.append(float(fc[4]))
            recent_abs_hr_delta.append(abs(float(fc[2])))
            ff = compute_transition_context_features(
                stage,
                prev_stage,
                recent_resp,
                recent_rem_resp,
                recent_n3_resp,
                recent_arousal,
                recent_ar_spike,
                recent_abs_hr_delta,
                recent_transition,
            )
            if not self.cfg.enable_transition_context_features:
                ff = np.zeros(10, dtype=np.float32)

            epoch_vec = np.concatenate([fa, fb, fc, fd, fe, ff])   # 44
            all_feats.append(epoch_vec)
            all_stages.append(stage)
            prev_stage = stage

            if np.any(arous_t > 0):
                arous_streak += 1; since_arous = 0
            else:
                arous_streak = 0;  since_arous = min(since_arous + 1, 60)

        if len(all_feats) < self.cfg.min_valid_epochs:
            return None

        features   = np.stack(all_feats).astype(np.float32)
        stage_arr  = np.array(all_stages, dtype=np.int32)

        # Stratified cap — preserves stage distribution if recording > max_epochs
        if len(features) > self.cfg.max_epochs_per_patient:
            features = _stratified_sample_epochs(
                features, stage_arr, self.cfg.max_epochs_per_patient,
                SEED ^ _stable_hash32(f"{site_id}::{bids_folder}::{session_id}"))

        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        np.savez(cache, features=features)
        return features


def _cache_single_record(
    data_folder: str,
    cache_dir: str,
    channel_csv: str,
    cfg_dict: Dict[str, object],
    record: Dict[str, object],
) -> int:
    cfg = _MILConfig(**cfg_dict)
    builder = PSGBagBuilder(data_folder, cache_dir, channel_csv, cfg)
    features = builder.build_patient(
        str(record['bids_folder']),
        str(record['site_id']),
        int(record['session_id']),
    )
    return 0 if features is not None else 1


def _cache_single_tabular_record(
    data_folder: str,
    tabular_cache_dir: str,
    epoch_cache_dir: str,
    channel_csv: str,
    cfg_dict: Dict[str, object],
    record: Dict[str, object],
) -> int:
    cfg = _MILConfig(**cfg_dict)
    mil_builder = PSGBagBuilder(data_folder, epoch_cache_dir, channel_csv, cfg)
    whole_builder = WholeNightFeatureBuilder(data_folder, tabular_cache_dir, channel_csv)
    features = whole_builder.build_features(record, mil_builder)
    return 0 if isinstance(features, np.ndarray) and features.ndim == 1 and features.size >= 80 else 1


def _apply_mil_feature_normalizer(
    features: np.ndarray,
    normalizer: Optional[Dict[str, np.ndarray]],
) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float32)
    if normalizer is None:
        return arr
    mean = np.asarray(normalizer['mean'], dtype=np.float32)
    std = np.asarray(normalizer['std'], dtype=np.float32)
    scaled = (arr - mean) / std
    return np.clip(scaled, -6.0, 6.0).astype(np.float32)


def _fit_mil_feature_normalizer(
    records: List[Dict],
    builder: PSGBagBuilder,
    cfg: _MILConfig,
    verbose: bool = False,
    label: str = 'MIL norm',
) -> Dict[str, np.ndarray]:
    epoch_rows: List[np.ndarray] = []
    total = len(records)
    if verbose:
        print(f'  [{label}] fitting feature normalizer on {total} records...')
    for idx, record in enumerate(records, start=1):
        features = builder.build_patient(record['bids_folder'], record['site_id'], record['session_id'])
        if features is None or len(features) < cfg.min_valid_epochs:
            continue
        epoch_rows.append(np.asarray(features, dtype=np.float32))
        if verbose and _should_log_progress(idx, total, every=100):
            print(f'  [{label}] processed {idx}/{total} records')

    if not epoch_rows:
        return {
            'mean': np.zeros(cfg.feature_dim, dtype=np.float32),
            'std': np.ones(cfg.feature_dim, dtype=np.float32),
        }

    stacked = np.concatenate(epoch_rows, axis=0).astype(np.float32)
    mean = np.mean(stacked, axis=0).astype(np.float32)
    std = np.std(stacked, axis=0).astype(np.float32)
    std = np.where(std < 1e-3, 1.0, std).astype(np.float32)
    if verbose:
        print(f'  [{label}] done | epochs={stacked.shape[0]} | feature_dim={stacked.shape[1]}')
    return {'mean': mean, 'std': std}


################################################################################
# Dataset & collate
################################################################################

class _PSGDataset(Dataset):
    def __init__(
        self,
        records:    List[Dict],
        builder:    PSGBagBuilder,
        max_epochs: int,
        feat_dim:   int = 44,
        normalizer: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.records    = records
        self.builder    = builder
        self.max_epochs = max_epochs
        self.feat_dim   = feat_dim
        self.normalizer = normalizer
        self.site_to_index = {
            site_id: idx for idx, site_id in enumerate(sorted({r['site_id'] for r in records}))
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r        = self.records[i]
        features = self.builder.build_patient(r['bids_folder'], r['site_id'], r['session_id'])
        if features is None:
            return None
        features = _apply_mil_feature_normalizer(features, self.normalizer)

        n      = len(features)
        padded = np.zeros((self.max_epochs, self.feat_dim), dtype=np.float32)
        mask   = np.zeros(self.max_epochs, dtype=np.float32)
        limit  = min(n, self.max_epochs)
        padded[:limit] = features[:limit]
        mask[:limit]   = 1.0

        return {
            'features':    torch.from_numpy(padded),
            'mask':        torch.from_numpy(mask),
            'label':       torch.tensor(float(r['label']), dtype=torch.float32),
            'bids_folder': r['bids_folder'],
            'site_index':  torch.tensor(self.site_to_index.get(r['site_id'], 0), dtype=torch.long),
        }


def _collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {
        'features':    torch.stack([b['features'] for b in batch]),
        'mask':        torch.stack([b['mask']     for b in batch]),
        'label':       torch.stack([b['label']    for b in batch]),
        'bids_folder': [b['bids_folder'] for b in batch],
        'site_index':  torch.stack([b['site_index'] for b in batch]),
    }


################################################################################
# Gated-Attention MIL model (~25K parameters)
################################################################################

class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def _grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    if lambd <= 0:
        return x
    return _GradientReversalFn.apply(x, lambd)


class GatedAttentionMIL(nn.Module):
    def __init__(
        self,
        feature_dim: int = 44,
        hidden_dim:  int = 128,
        embed_dim:   int = 64,
        attn_dim:    int = 32,
        num_sites:   int = 0,
    ) -> None:
        super().__init__()
        self.num_sites = int(max(0, num_sites))
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.attn_v = nn.Linear(embed_dim, attn_dim)
        self.attn_u = nn.Linear(embed_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head   = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1),
        )
        self.site_head = nn.Linear(embed_dim, self.num_sites) if self.num_sites > 1 else None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features, mask, site_lambda: float = 0.0):
        B, N, D = features.shape
        flat    = features.view(B * N, D)
        encoded = self.encoder(flat).view(B, N, -1)
        a       = torch.tanh(self.attn_v(encoded))
        b       = torch.sigmoid(self.attn_u(encoded))
        scores  = self.attn_w(a * b).squeeze(-1)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        attn    = torch.softmax(scores, dim=1)
        bag_emb = torch.sum(attn.unsqueeze(-1) * encoded, dim=1)
        logits  = self.head(bag_emb).squeeze(-1)
        site_logits = None
        if self.site_head is not None:
            site_logits = self.site_head(_grad_reverse(bag_emb, site_lambda))
        return logits, attn, bag_emb, site_logits


################################################################################
# Whole-night tabular feature extraction
################################################################################

def _safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if arr.size else 0.0


def _safe_std(arr: np.ndarray) -> float:
    return float(np.std(arr)) if arr.size else 0.0


def _safe_quantile(arr: np.ndarray, q: float) -> float:
    return float(np.quantile(arr, q)) if arr.size else 0.0


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0:
        return np.zeros(0, dtype=np.int32)
    runs: List[int] = []
    cur = 0
    for value in mask.astype(bool):
        if value:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return np.asarray(runs, dtype=np.int32)


def _transition_entropy(stages: np.ndarray) -> float:
    if stages.size < 2:
        return 0.0
    pairs = np.column_stack([stages[:-1], stages[1:]])
    _, counts = np.unique(pairs, axis=0, return_counts=True)
    probs = counts / max(counts.sum(), 1)
    return float(-np.sum(probs * np.log(probs + 1e-12)))


def _event_rate_from_trace(trace: np.ndarray, total_hours: float, event_value: Optional[int] = None) -> float:
    if total_hours <= 0 or trace.size == 0:
        return 0.0
    trace = np.asarray(trace).reshape(-1)
    if event_value is None:
        sig = (trace > 0).astype(np.int8)
    else:
        sig = (trace == event_value).astype(np.int8)
    return float(np.count_nonzero(np.diff(sig, prepend=0) == 1)) / total_hours


def _pick_many_channels(mapped: Dict[str, np.ndarray], priorities: List[str], limit: int = 2) -> List[str]:
    picks: List[str] = []
    for ch in priorities:
        if ch in mapped and mapped[ch] is not None and len(mapped[ch]) > 0 and ch not in picks:
            picks.append(ch)
            if len(picks) >= limit:
                break
    return picks


def _whole_night_spectral_summary(sig: Optional[np.ndarray], fs: float) -> np.ndarray:
    if sig is None or len(sig) < max(int(fs * 30), 256):
        return np.zeros(18, dtype=np.float32)
    try:
        rs = _resample_signal(sig, fs, 64.0)
        if rs is None or len(rs) < 256:
            return np.zeros(18, dtype=np.float32)
        freqs, psd = _welch_psd(rs, 64.0)
        total_p = _band_power(psd, freqs, 0.5, 30.0) + 1e-12
        so_p = _band_power(psd, freqs, 0.5, 1.0)
        delta_p = _band_power(psd, freqs, 1.0, 4.0)
        theta_p = _band_power(psd, freqs, 4.0, 8.0)
        alpha_p = _band_power(psd, freqs, 8.0, 13.0)
        sigma_p = _band_power(psd, freqs, 12.0, 16.0)
        beta_p = _band_power(psd, freqs, 16.0, 30.0)
        broad_mask = (freqs >= 0.5) & (freqs < 30.0)
        psd_b = psd[broad_mask]
        f_b = freqs[broad_mask]
        cum = np.cumsum(psd_b)
        cum /= cum[-1] + 1e-12
        idx90 = min(int(np.searchsorted(cum, 0.90)), max(len(f_b) - 1, 0))
        centroid = float(np.sum(f_b * psd_b) / max(np.sum(psd_b), 1e-12))
        pn = psd_b / (psd_b.sum() + 1e-12)
        spec_ent = float(-np.sum(pn * np.log(pn + 1e-12)) / np.log(len(pn) + 1))
        mobility, complexity = _hjorth_mobility_complexity(rs)
        d_mask = (freqs >= 1.0) & (freqs < 4.0)
        a_mask = (freqs >= 8.0) & (freqs < 13.0)
        delta_peak = float(freqs[d_mask][np.argmax(psd[d_mask])]) if np.any(d_mask) else 0.0
        alpha_peak = float(freqs[a_mask][np.argmax(psd[a_mask])]) if np.any(a_mask) else 0.0
        return np.array([
            so_p / total_p,
            delta_p / total_p,
            theta_p / total_p,
            alpha_p / total_p,
            sigma_p / total_p,
            beta_p / total_p,
            min(delta_p / max(alpha_p, 1e-12), 100.0),
            min(theta_p / max(alpha_p, 1e-12), 100.0),
            min((delta_p + theta_p) / max(alpha_p, 1e-12), 100.0),
            min(sigma_p / max(delta_p, 1e-12), 100.0),
            min(alpha_p / max(theta_p, 1e-12), 100.0),
            float(f_b[idx90]) if len(f_b) else 0.0,
            centroid,
            spec_ent,
            delta_peak,
            alpha_peak,
            mobility,
            complexity,
        ], dtype=np.float32)
    except Exception:
        return np.zeros(18, dtype=np.float32)


def _whole_night_hrv_summary(epoch_feats: np.ndarray) -> np.ndarray:
    if epoch_feats.size == 0:
        return np.zeros(10, dtype=np.float32)
    hr = epoch_feats[:, 15]
    hr = hr[hr > 0]
    hr_delta = np.abs(epoch_feats[:, 16])
    rr_std = epoch_feats[:, 17]
    hjorth_ecg = epoch_feats[:, 19]
    if hr.size == 0:
        return np.zeros(10, dtype=np.float32)
    return np.array([
        _safe_mean(hr),
        _safe_std(hr),
        _safe_std(hr) / max(_safe_mean(hr), 1e-6),
        float(np.max(hr) - np.min(hr)) if hr.size else 0.0,
        _safe_mean(rr_std),
        _safe_std(rr_std),
        _safe_mean(hr_delta),
        _safe_quantile(hr_delta, 0.9),
        _safe_mean(hjorth_ecg),
        _safe_std(hjorth_ecg),
    ], dtype=np.float32)


def _whole_night_spo2_summary(sig: Optional[np.ndarray], fs: float) -> np.ndarray:
    if sig is None or len(sig) == 0 or fs <= 0:
        return np.zeros(7, dtype=np.float32)
    spo2 = np.asarray(sig, dtype=np.float32)
    if float(np.median(spo2)) < 2.0 and float(np.max(spo2)) <= 1.0:
        spo2 *= 100.0
    valid = spo2[(spo2 >= 50) & (spo2 <= 100)]
    if valid.size == 0:
        return np.zeros(7, dtype=np.float32)
    below90 = valid < 90.0
    below88 = valid < 88.0
    t90 = float(np.mean(below90))
    desat_events = float(np.count_nonzero(np.diff(below90.astype(np.int8), prepend=0) == 1))
    return np.array([
        _safe_mean(valid),
        float(np.min(valid)),
        _safe_std(valid),
        float(np.mean(below90)),
        float(np.mean(below88)),
        desat_events / max(len(valid) / max(fs * 3600.0, 1e-6), 1e-6),
        t90,
    ], dtype=np.float32)


class WholeNightFeatureBuilder:
    def __init__(self, data_folder: str, cache_dir: str, csv_path: str) -> None:
        self.data_folder = Path(data_folder)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rename_rules = load_rename_rules(csv_path)

    def _cache_path(self, bids_folder: str, site_id: str, session_id: int) -> Path:
        key = json.dumps(
            {'b': bids_folder, 'site': site_id, 's': session_id, 'v': 6},
            sort_keys=True,
        ).encode()
        digest = hashlib.md5(key).hexdigest()[:10]
        return self.cache_dir / f"{site_id}_{bids_folder}_ses{session_id}_{digest}.npz"

    def build_features(self, record: Dict, mil_builder: PSGBagBuilder) -> np.ndarray:
        bids_folder = record['bids_folder']
        site_id = record['site_id']
        session_id = int(record['session_id'])
        cache = self._cache_path(bids_folder, site_id, session_id)
        if cache.exists():
            try:
                feats = np.load(cache)['features']
                if feats.ndim == 1 and feats.size >= 80:
                    return feats.astype(np.float32)
            except Exception:
                pass
            cache.unlink(missing_ok=True)

        demo_file = self.data_folder / DEMOGRAPHICS_FILE
        demo = load_demographics(str(demo_file), bids_folder, session_id)
        age_val = load_age(demo)
        sex = load_sex(demo)
        sex_vec = np.zeros(3, dtype=np.float32)
        if sex == 'Female':
            sex_vec[0] = 1.0
        elif sex == 'Male':
            sex_vec[1] = 1.0
        else:
            sex_vec[2] = 1.0
        demo_feats = np.concatenate([
            np.array([float(age_val) if age_val is not None else 0.0], dtype=np.float32),
            sex_vec,
        ])

        algo_file = (
            self.data_folder
            / ALGORITHMIC_ANNOTATIONS_SUBFOLDER
            / site_id
            / f"{bids_folder}_ses-{session_id}_caisr_annotations.edf"
        )
        try:
            algo, _ = load_signal_data(str(algo_file))
        except Exception:
            algo = {}
        mapped, mapped_fs = _load_mapped_signals_for_record(
            str(self.data_folder),
            bids_folder,
            site_id,
            session_id,
            self.rename_rules,
        )

        epoch_feats = mil_builder.build_patient(bids_folder, site_id, session_id)
        if epoch_feats is None:
            epoch_feats = np.zeros((0, mil_builder.cfg.feature_dim), dtype=np.float32)

        stages = np.asarray(algo.get('stage_caisr', np.array([])), dtype=np.int32)
        valid_stages = stages[(stages >= 1) & (stages <= 5)]
        total_hours = float(len(stages) * 30.0 / 3600.0) if len(stages) else max(len(epoch_feats) * 30.0 / 3600.0, 1e-6)

        frontal_chs = _pick_many_channels(mapped, _EEG_DELTA_PRIMARY, limit=2)
        if not frontal_chs:
            frontal_chs = _pick_many_channels(mapped, _EEG_DELTA_FALLBACK, limit=2)
        central_chs = _pick_many_channels(mapped, _EEG_SPINDLE_PRIMARY, limit=2)
        if not central_chs:
            central_chs = _pick_many_channels(mapped, _EEG_SPINDLE_FALLBACK, limit=2)
        frontal_specs = [
            _whole_night_spectral_summary(mapped.get(ch), mapped_fs.get(ch, 0.0))
            for ch in frontal_chs
        ]
        central_specs = [
            _whole_night_spectral_summary(mapped.get(ch), mapped_fs.get(ch, 0.0))
            for ch in central_chs
        ]
        eeg_spectral_feats = np.concatenate([
            _average_feature_vectors(frontal_specs, 18),
            _average_feature_vectors(central_specs, 18),
        ]).astype(np.float32)

        spo2_ch = _pick_channel(mapped, _SPO2_PRIORITY)
        spo2_sig = mapped.get(spo2_ch) if spo2_ch else None
        spo2_fs = mapped_fs.get(spo2_ch, 0.0) if spo2_ch else 0.0
        spo2_summary_feats = _whole_night_spo2_summary(spo2_sig, spo2_fs)
        hrv_summary_feats = _whole_night_hrv_summary(epoch_feats)

        arch_feats = np.zeros(20, dtype=np.float32)
        if valid_stages.size:
            stage_masks = {stage: (valid_stages == stage) for stage in [1, 2, 3, 4, 5]}
            stage_pcts = [float(np.mean(stage_masks[s])) for s in [1, 2, 3, 4, 5]]
            sleep_mask = valid_stages != 5
            efficiency = float(np.mean(sleep_mask))
            transitions = np.count_nonzero(valid_stages[1:] != valid_stages[:-1]) / max(total_hours, 1e-6)
            arch_feats[:5] = np.asarray(stage_pcts, dtype=np.float32)
            arch_feats[5] = efficiency
            arch_feats[6] = stage_pcts[0]
            arch_feats[7] = float(transitions)
            bout_stats: List[float] = []
            for stage in [1, 2, 4]:
                runs = _run_lengths(valid_stages == stage)
                bout_stats.extend([
                    _safe_mean(runs) * 0.5,
                    _safe_std(runs) * 0.5,
                    float(np.max(runs) * 0.5) if runs.size else 0.0,
                ])
            arch_feats[8:17] = np.asarray(bout_stats[:9], dtype=np.float32)
            first_sleep_idx = np.where(sleep_mask)[0]
            rem_idx = np.where(valid_stages == 4)[0]
            arch_feats[17] = float((rem_idx[0] - first_sleep_idx[0]) * 0.5) if first_sleep_idx.size and rem_idx.size and rem_idx[0] >= first_sleep_idx[0] else 0.0
            arch_feats[18] = float(np.sum(valid_stages == 5) * 0.5)
            arch_feats[19] = _transition_entropy(valid_stages)

        resp_trace = np.asarray(algo.get('resp_caisr', np.array([])))
        arousal_trace = np.asarray(algo.get('arousal_caisr', np.array([])))
        limb_trace = np.asarray(algo.get('limb_caisr', np.array([])))
        event_feats = np.array([
            _event_rate_from_trace(resp_trace, total_hours),
            _event_rate_from_trace(arousal_trace, total_hours),
            _event_rate_from_trace(limb_trace, total_hours),
            _event_rate_from_trace(resp_trace, total_hours, 1),
            _event_rate_from_trace(resp_trace, total_hours, 2),
            _event_rate_from_trace(resp_trace, total_hours, 3),
            _event_rate_from_trace(resp_trace, total_hours, 4),
            _event_rate_from_trace(resp_trace, total_hours, 5),
            _event_rate_from_trace(resp_trace, total_hours, 1) / max(_event_rate_from_trace(resp_trace, total_hours), 1e-6),
            _event_rate_from_trace(resp_trace, total_hours, 2) / max(_event_rate_from_trace(resp_trace, total_hours), 1e-6),
            _event_rate_from_trace(resp_trace, total_hours, 3) / max(_event_rate_from_trace(resp_trace, total_hours), 1e-6),
            _event_rate_from_trace(resp_trace, total_hours, 4) / max(_event_rate_from_trace(resp_trace, total_hours), 1e-6),
        ], dtype=np.float32)

        conf_feats: List[float] = []
        for key in ['caisr_prob_w', 'caisr_prob_n3', 'caisr_prob_arous', 'caisr_prob_n2', 'caisr_prob_r']:
            arr = np.asarray(algo.get(key, np.array([])), dtype=np.float32)
            conf_feats.extend([_safe_mean(arr), _safe_std(arr)])
        conf_feats_arr = np.asarray(conf_feats, dtype=np.float32)

        # Aggregate cached biological features into whole-night statistics.
        agg_feature_idx = [0, 1, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 22, 23, 24, 25, 27, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43]
        agg_cols = (
            epoch_feats[:, agg_feature_idx]
            if epoch_feats.size
            else np.zeros((0, len(agg_feature_idx)), dtype=np.float32)
        )
        agg_stats: List[float] = []
        for fn in (_safe_mean, _safe_std, lambda x: _safe_quantile(x, 0.9)):
            for col_idx in range(agg_cols.shape[1]):
                agg_stats.append(float(fn(agg_cols[:, col_idx])))
        agg_stats_arr = np.asarray(agg_stats, dtype=np.float32)

        stage_summary_features: List[float] = []
        if epoch_feats.shape[0] and valid_stages.size:
            n = min(epoch_feats.shape[0], valid_stages.size)
            ef = epoch_feats[:n]
            st = valid_stages[:n]
            key_cols = [0, 1, 5, 6, 11, 12, 22, 26, 27]
            for stage in [1, 2, 4, 5]:
                mask = st == stage
                for col in key_cols:
                    stage_summary_features.append(_safe_mean(ef[mask, col]) if np.any(mask) else 0.0)
        else:
            stage_summary_features = [0.0] * 36
        stage_summary_arr = np.asarray(stage_summary_features, dtype=np.float32)

        spindle_summary_feats = np.zeros(6, dtype=np.float32)
        if epoch_feats.shape[0]:
            spindle_count = epoch_feats[:, 9]
            spindle_present = epoch_feats[:, 8]
            spindle_freq = epoch_feats[:, 10]
            spindle_summary_feats = np.array([
                _safe_mean(spindle_present),
                float(np.sum(spindle_count) / max(total_hours, 1e-6)),
                _safe_mean(spindle_freq[spindle_freq > 0]),
                _safe_std(spindle_freq[spindle_freq > 0]),
                _safe_mean(epoch_feats[:, 11]),
                _safe_mean(epoch_feats[:, 12]),
            ], dtype=np.float32)

        all_features = np.concatenate([
            demo_feats,
            arch_feats,
            event_feats,
            conf_feats_arr,
            eeg_spectral_feats,
            hrv_summary_feats,
            spo2_summary_feats,
            spindle_summary_feats,
            agg_stats_arr,
            stage_summary_arr,
        ]).astype(np.float32)
        all_features = np.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0)
        np.savez(cache, features=all_features)
        return all_features


################################################################################
# Training helpers
################################################################################

def _move(batch, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _site_adv_weight_for_epoch(cfg: _MILConfig, epoch: int) -> float:
    target = float(max(0.0, cfg.mil_site_adv_weight))
    if target <= 0.0:
        return 0.0
    warmup = int(max(1, cfg.mil_site_adv_warmup_epochs))
    scale = min(1.0, float(epoch) / float(warmup))
    return target * scale


def _train_one_epoch(model, loader, optimizer, device, epoch_dropout, site_adv_weight: float = 0.0):
    model.train()
    losses, labels_all, probs_all = [], [], []
    for batch in loader:
        if batch is None:
            continue
        batch  = _move(batch, device)
        feats  = batch['features']
        mask   = batch['mask']
        labels = batch['label']
        site_index = batch.get('site_index')

        if epoch_dropout > 0:
            drop     = (torch.rand_like(mask) < epoch_dropout) & (mask == 1)
            aug_mask = mask.clone()
            aug_mask[drop] = 0.0
            has_real = aug_mask.sum(dim=1) > 0
            aug_mask[~has_real] = mask[~has_real]
        else:
            aug_mask = mask

        use_site_adv = site_adv_weight > 0.0
        logits, _, _, site_logits = model(feats, aug_mask, site_lambda=1.0 if use_site_adv else 0.0)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if use_site_adv and site_logits is not None and site_index is not None:
            loss = loss + site_adv_weight * F.cross_entropy(site_logits, site_index)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())
        probs_all.extend(torch.sigmoid(logits).detach().cpu().tolist())
        labels_all.extend(labels.cpu().tolist())

    auroc = float(roc_auc_score(labels_all, probs_all)) if len(set(labels_all)) > 1 else 0.5
    return float(np.mean(losses)), auroc


@torch.no_grad()
def _evaluate(model, loader, device):
    """Returns (loss, auroc, probs, labels)."""
    model.eval()
    losses, labels_all, probs_all = [], [], []
    for batch in loader:
        if batch is None:
            continue
        batch  = _move(batch, device)
        logits, _, _, _ = model(batch['features'], batch['mask'], site_lambda=0.0)
        loss      = F.binary_cross_entropy_with_logits(logits, batch['label'])
        losses.append(loss.item())
        probs_all.extend(torch.sigmoid(logits).cpu().tolist())
        labels_all.extend(batch['label'].cpu().tolist())
    auroc = float(roc_auc_score(labels_all, probs_all)) if len(set(labels_all)) > 1 else 0.5
    return float(np.mean(losses)) if losses else 0.0, auroc, probs_all, labels_all


################################################################################
# Training pipeline helpers
################################################################################

def _load_labelled_records(data_folder: str) -> List[Dict]:
    def _parse_binary_label(value) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, (np.bool_, bool)):
            return int(bool(value))
        if isinstance(value, (np.integer, int)):
            if int(value) in (0, 1):
                return int(value)
            return None
        if isinstance(value, (np.floating, float)):
            if not np.isfinite(value):
                return None
            rounded = int(round(float(value)))
            return rounded if rounded in (0, 1) else None
        sval = str(value).strip().lower()
        if sval in ("1", "true", "yes", "y", "positive", "pos"):
            return 1
        if sval in ("0", "false", "no", "n", "negative", "neg"):
            return 0
        return None

    demo_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    df = pd.read_csv(demo_file)
    required_cols = (
        HEADERS['bids_folder'],
        HEADERS['site_id'],
        HEADERS['session_id'],
        HEADERS['label'],
    )
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required demographics columns: {missing}")

    records: List[Dict] = []
    seen = set()
    for _, row in df.iterrows():
        label = _parse_binary_label(row.get(HEADERS['label']))
        if label not in (0, 1):
            continue

        bids_folder = str(row.get(HEADERS['bids_folder'], '')).strip()
        site_id = str(row.get(HEADERS['site_id'], '')).strip()
        if not bids_folder or not site_id:
            continue

        session_raw = row.get(HEADERS['session_id'])
        try:
            session_id = int(session_raw)
        except Exception:
            try:
                session_id = int(float(session_raw))
            except Exception:
                continue

        key = (site_id, bids_folder, session_id)
        if key in seen:
            continue
        seen.add(key)

        records.append({
            'bids_folder': bids_folder,
            'site_id': site_id,
            'session_id': session_id,
            'label': int(label),
        })

    records.sort(key=lambda r: (r['site_id'], r['bids_folder'], r['session_id']))
    return records


def _build_cache_parallel(builder, records, cfg, verbose):
    if not records:
        return 0

    n_jobs = int(cfg.n_cache_workers) if int(cfg.n_cache_workers) != 0 else -1
    cfg_dict = asdict(cfg)
    work = joblib.delayed(_cache_single_record)
    results = joblib.Parallel(
        n_jobs=n_jobs,
        backend='loky',
        verbose=10 if verbose else 0,
    )(
        work(
            str(builder.data_folder),
            str(builder.cache_dir),
            builder.channel_csv,
            cfg_dict,
            record,
        )
        for record in records
    )
    return int(sum(results))


def _build_tabular_cache_parallel(whole_builder, mil_builder, records, cfg, verbose):
    if not records:
        return 0

    n_jobs = int(cfg.n_cache_workers) if int(cfg.n_cache_workers) != 0 else -1
    cfg_dict = asdict(cfg)
    work = joblib.delayed(_cache_single_tabular_record)
    results = joblib.Parallel(
        n_jobs=n_jobs,
        backend='loky',
        verbose=10 if verbose else 0,
    )(
        work(
            str(whole_builder.data_folder),
            str(whole_builder.cache_dir),
            str(mil_builder.cache_dir),
            mil_builder.channel_csv,
            cfg_dict,
            record,
        )
        for record in records
    )
    return int(sum(results))


def _has_both_classes(records: List[Dict]) -> bool:
    return len({int(r['label']) for r in records}) >= 2


def _safe_split(
    records: List[Dict], test_size: float, seed: int, stratify: bool = True
) -> Tuple[List[Dict], List[Dict]]:
    if len(records) < 2:
        return records, []
    if test_size <= 0:
        return records, []
    if test_size >= 1:
        return [], records

    labels = [int(r['label']) for r in records]
    use_stratify = stratify and _has_both_classes(records)
    try:
        tr, te = train_test_split(
            records,
            test_size=test_size,
            random_state=seed,
            stratify=labels if use_stratify else None,
        )
        return list(tr), list(te)
    except Exception:
        idx = list(range(len(records)))
        rng = random.Random(seed)
        rng.shuffle(idx)
        split = int(round((1.0 - test_size) * len(records)))
        split = min(max(split, 1), len(records) - 1)
        tr_idx, te_idx = idx[:split], idx[split:]
        tr = [records[i] for i in tr_idx]
        te = [records[i] for i in te_idx]
        return tr, te


def _split_stage1_records(
    records: List[Dict],
    cfg: _MILConfig,
) -> Tuple[str, List[Dict], List[Dict], List[Dict]]:
    """Split into stage-1 train/val and calibration subsets.

    If one site dominates the dataset, split that site internally and add the
    training portion back into stage-1 training. This keeps validation focused
    on the realistic test-like distribution without starving training.

    Otherwise, fall back to the original external-holdout strategy.
    """
    site_counts = Counter(r['site_id'] for r in records)
    if len(site_counts) >= 3:
        holdout_site = max(site_counts, key=site_counts.get)
        holdout = [r for r in records if r['site_id'] == holdout_site]
        tr_recs = [r for r in records if r['site_id'] != holdout_site]
        holdout_fraction = len(holdout) / max(len(records), 1)

        if (
            len(holdout) >= cfg.dominant_site_min_records
            and holdout_fraction >= cfg.dominant_site_min_fraction
            and _has_both_classes(holdout)
        ):
            dominant_train, dominant_eval = _safe_split(
                holdout,
                test_size=(1.0 - cfg.dominant_site_train_frac),
                seed=SEED + 10,
                stratify=True,
            )
            va_recs, cal_recs = _safe_split(
                dominant_eval,
                test_size=0.5,
                seed=SEED + 11,
                stratify=True,
            )
            combined_train = list(tr_recs) + list(dominant_train)
            if combined_train and va_recs and cal_recs and _has_both_classes(combined_train):
                return f'{holdout_site}_internal', combined_train, va_recs, cal_recs

        if len(tr_recs) >= 20 and len(holdout) >= 20 and _has_both_classes(holdout):
            va_recs, cal_recs = _safe_split(holdout, test_size=0.5, seed=SEED + 11, stratify=True)
            if va_recs and cal_recs:
                return holdout_site, tr_recs, va_recs, cal_recs

    tr_recs, rem = _safe_split(records, test_size=0.4, seed=SEED + 1, stratify=True)
    va_recs, cal_recs = _safe_split(rem, test_size=0.5, seed=SEED + 2, stratify=True)
    return 'random', tr_recs, va_recs, cal_recs


def _make_loaders(tr_recs, va_recs, builder, cfg, normalizer: Optional[Dict[str, np.ndarray]] = None):
    tr_ds = _PSGDataset(tr_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim, normalizer=normalizer)
    va_ds = _PSGDataset(va_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim, normalizer=normalizer)
    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True,  collate_fn=_collate)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=_collate)
    return tr_loader, va_loader


def _new_mil(cfg, num_sites: int = 0):
    return GatedAttentionMIL(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, cfg.attn_dim, num_sites=num_sites)


def _train_mil_stage1(
    model,
    tr_recs,
    va_recs,
    builder,
    cfg,
    device,
    verbose,
    normalizer: Optional[Dict[str, np.ndarray]] = None,
    phase_label: str = 'stage1',
):
    """Train with early stopping. Returns (best_epoch, best_state, best_auroc)."""
    tr_loader, va_loader = _make_loaders(tr_recs, va_recs, builder, cfg, normalizer=normalizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_train_epochs, eta_min=cfg.lr * 0.01)

    best_auroc = -float('inf')
    best_state = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 1
    patience_ct = 0

    if verbose:
        print(f'  [{phase_label}] start | train={len(tr_recs)} val={len(va_recs)} | max_epochs={cfg.num_train_epochs}')

    for ep in range(1, cfg.num_train_epochs + 1):
        adv_weight = _site_adv_weight_for_epoch(cfg, ep)
        tr_loss, tr_auroc = _train_one_epoch(model, tr_loader, optimizer, device, cfg.epoch_dropout, adv_weight)
        _, va_auroc, _, _ = _evaluate(model, va_loader, device)
        scheduler.step()

        if va_auroc > best_auroc:
            best_auroc     = va_auroc
            best_state     = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
            best_epoch     = ep
            patience_ct    = 0
        else:
            patience_ct += 1

        if verbose and (ep == 1 or ep % 5 == 0):
            mark = ' *' if patience_ct == 0 else ''
            print(
                f'  [{phase_label}] ep {ep:03d} | tr_loss={tr_loss:.4f} tr_auroc={tr_auroc:.4f} '
                f'| va_auroc={va_auroc:.4f} | adv={adv_weight:.4f} '
                f'(best={best_auroc:.4f} @ep{best_epoch}){mark}'
            )

        if ep >= cfg.min_train_epochs and patience_ct >= cfg.patience:
            if verbose:
                print(f'  [{phase_label}] early stop @ ep {ep}. Best val AUROC: {best_auroc:.4f}')
            break

    return best_epoch, best_state, best_auroc


def _train_mil_final(
    model,
    all_recs,
    best_epoch,
    n_stage1,
    builder,
    cfg,
    device,
    verbose,
    normalizer: Optional[Dict[str, np.ndarray]] = None,
    phase_label: str = 'final',
):
    """Retrain on all available records for a fixed number of epochs.

    Stage-1 is only used to pick the epoch count. Once the count is chosen,
    retrain from scratch on the full record set for that fold/final stage.
    """
    final_ep = max(1, int(round(best_epoch)))
    if verbose:
        print(f'  [{phase_label}] retraining for {final_ep} epochs on {len(all_recs)} records (stage1_n={n_stage1})')

    all_ds  = _PSGDataset(all_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim, normalizer=normalizer)
    loader  = DataLoader(all_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=final_ep, eta_min=cfg.lr * 0.01)

    for ep in range(1, final_ep + 1):
        adv_weight = _site_adv_weight_for_epoch(cfg, ep)
        tr_loss, tr_auroc = _train_one_epoch(model, loader, optimizer, device, cfg.epoch_dropout, adv_weight)
        scheduler.step()
        if verbose and (ep == 1 or ep % 5 == 0 or ep == final_ep):
            print(
                f'  [{phase_label}] ep {ep:03d}/{final_ep} | tr_loss={tr_loss:.4f} '
                f'tr_auroc={tr_auroc:.4f} | adv={adv_weight:.4f}'
            )


@torch.no_grad()
def _predict_mil_outputs(
    model: GatedAttentionMIL,
    features: np.ndarray,
    cfg: _MILConfig,
    device: torch.device,
    normalizer: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    features = _apply_mil_feature_normalizer(features, normalizer)
    n      = len(features)
    padded = np.zeros((cfg.max_epochs_per_patient, cfg.feature_dim), dtype=np.float32)
    mask   = np.zeros(cfg.max_epochs_per_patient, dtype=np.float32)
    limit  = min(n, cfg.max_epochs_per_patient)
    padded[:limit] = features[:limit]
    mask[:limit]   = 1.0
    feat_t = torch.from_numpy(padded).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    logits, attn, bag_emb, _ = model(feat_t, mask_t, site_lambda=0.0)
    return (
        float(torch.sigmoid(logits).cpu().item()),
        bag_emb.squeeze(0).cpu().numpy().astype(np.float32),
        attn.squeeze(0).cpu().numpy().astype(np.float32),
    )


@torch.no_grad()
def _get_mil_probs(
    model: GatedAttentionMIL,
    records: List[Dict],
    builder: PSGBagBuilder,
    cfg: _MILConfig,
    device: torch.device,
    normalizer: Optional[Dict[str, np.ndarray]] = None,
    verbose: bool = False,
    strict: bool = False,
    progress_label: str = 'MIL score',
) -> List[float]:
    model.eval()
    probs: List[float] = []
    failures = 0
    total = len(records)
    if verbose:
        print(f'  [{progress_label}] scoring {total} records...')
    for idx, r in enumerate(records, start=1):
        try:
            features = builder.build_patient(r['bids_folder'], r['site_id'], r['session_id'])
            if features is None or len(features) < cfg.min_valid_epochs:
                raise ValueError("insufficient epochs for MIL inference")
            prob, _, _ = _predict_mil_outputs(model, features, cfg, device, normalizer=normalizer)
            probs.append(prob)
        except Exception as exc:
            failures += 1
            if strict:
                raise RuntimeError(
                    f"MIL failed for {r['site_id']}/{r['bids_folder']} ses-{r['session_id']}: {exc}"
                ) from exc
            probs.append(0.5)
        if verbose and _should_log_progress(idx, total, every=50):
            print(f'  [{progress_label}] {idx}/{total}')
    if failures and verbose:
        print(f'[MIL] warning: fallback probability used for {failures} records during scoring')
    return probs


@torch.no_grad()
def _get_mil_embeddings(
    model: GatedAttentionMIL,
    records: List[Dict],
    builder: PSGBagBuilder,
    cfg: _MILConfig,
    device: torch.device,
    normalizer: Optional[Dict[str, np.ndarray]] = None,
    verbose: bool = False,
    strict: bool = False,
    progress_label: str = 'MIL embed',
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    model.eval()
    embeddings: List[np.ndarray] = []
    attention_reviews: List[Dict[str, object]] = []
    failures = 0
    total = len(records)
    if verbose:
        print(f'  [{progress_label}] extracting embeddings for {total} records...')
    for idx, r in enumerate(records, start=1):
        try:
            features = builder.build_patient(r['bids_folder'], r['site_id'], r['session_id'])
            if features is None or len(features) < cfg.min_valid_epochs:
                raise ValueError("insufficient epochs for MIL embedding")
            _, bag_emb, attn = _predict_mil_outputs(model, features, cfg, device, normalizer=normalizer)
            embeddings.append(bag_emb)
            topk = np.argsort(attn[:len(features)])[-5:][::-1].tolist()
            attention_reviews.append({
                'site_id': r['site_id'],
                'bids_folder': r['bids_folder'],
                'session_id': int(r['session_id']),
                'top_epoch_indices': [int(i) for i in topk],
                'top_attention': [float(attn[i]) for i in topk],
            })
        except Exception as exc:
            failures += 1
            if strict:
                raise RuntimeError(
                    f"MIL embedding failed for {r['site_id']}/{r['bids_folder']} ses-{r['session_id']}: {exc}"
                ) from exc
            embeddings.append(np.zeros(cfg.embed_dim, dtype=np.float32))
            attention_reviews.append({
                'site_id': r['site_id'],
                'bids_folder': r['bids_folder'],
                'session_id': int(r['session_id']),
                'top_epoch_indices': [],
                'top_attention': [],
            })
        if verbose and _should_log_progress(idx, total, every=50):
            print(f'  [{progress_label}] {idx}/{total}')
    if failures and verbose:
        print(f'[MIL] warning: zero embeddings used for {failures} records during feature fusion')
    return np.asarray(embeddings, dtype=np.float32), attention_reviews


def _positive_class_probability(model, x_scaled: np.ndarray) -> float:
    proba = np.asarray(model.predict_proba(x_scaled), dtype=np.float64)
    classes = np.asarray(getattr(model, "classes_", []))
    if proba.ndim != 2 or proba.shape[0] == 0:
        raise ValueError("predict_proba returned invalid shape")
    if proba.shape[1] == 1:
        if classes.size == 1 and int(classes[0]) == 1:
            return 1.0
        return 0.0
    if classes.size > 0 and 1 in classes:
        idx = int(np.where(classes == 1)[0][0])
    else:
        idx = 1
    return float(np.clip(proba[0, idx], 0.0, 1.0))


def _record_key(record: Dict) -> Tuple[str, str, int]:
    return str(record['site_id']), str(record['bids_folder']), int(record['session_id'])


def _build_loso_splits(records: List[Dict]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    if len(records) < 2:
        return []
    sites = np.asarray([str(r['site_id']) for r in records], dtype=object)
    splits: List[Tuple[str, np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(records), dtype=np.int64)
    for site_id in sorted(np.unique(sites)):
        val_idx = all_idx[sites == site_id]
        train_idx = all_idx[sites != site_id]
        if val_idx.size == 0 or train_idx.size == 0:
            continue
        splits.append((str(site_id), train_idx, val_idx))
    return splits


def _weighted_auc_from_splits(
    labels: np.ndarray,
    scores: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> float:
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if not cv_splits:
        return _safe_auc(y, s)
    weighted_sum = 0.0
    total_weight = 0.0
    for _, val_idx in cv_splits:
        val_idx = np.asarray(val_idx, dtype=np.int64)
        if val_idx.size == 0 or np.unique(y[val_idx]).size < 2:
            continue
        fold_auc = _safe_auc(y[val_idx], s[val_idx])
        weighted_sum += float(val_idx.size) * fold_auc
        total_weight += float(val_idx.size)
    return weighted_sum / total_weight if total_weight > 0 else _safe_auc(y, s)


def _run_mil_oof_pass(
    valid_records: List[Dict],
    named_splits: List[Tuple[str, np.ndarray, np.ndarray]],
    split_tag: str,
    builder: PSGBagBuilder,
    cfg: _MILConfig,
    device: torch.device,
    verbose: bool,
    phase_prefix: str = '',
) -> Dict[str, object]:
    oof_mil = np.full(len(valid_records), np.nan, dtype=np.float64)
    fold_epochs: List[int] = []
    fold_stage1_sizes: List[int] = []
    fold_holdout_sizes: List[int] = []
    fold_summaries: List[Dict[str, object]] = []
    attention_examples: List[Dict[str, object]] = []
    cv_splits: List[Tuple[np.ndarray, np.ndarray]] = []

    for fold_name, train_idx, holdout_idx in named_splits:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        holdout_idx = np.asarray(holdout_idx, dtype=np.int64)
        fold_train = [valid_records[i] for i in train_idx]
        fold_holdout = [valid_records[i] for i in holdout_idx]
        cv_splits.append((train_idx, holdout_idx))

        if split_tag == 'LOSO':
            inner_tag = f'{fold_name}_loso'
            tr_inner = list(fold_train)
            va_inner = list(fold_holdout)
        else:
            inner_tag, tr_inner, va_inner, cal_inner = _split_stage1_records(fold_train, cfg)
            if not tr_inner:
                raise RuntimeError(f'Fold {fold_name} has empty stage-1 training set.')
            if not va_inner:
                va_inner = cal_inner if cal_inner else tr_inner

        if verbose:
            prefix = f'{phase_prefix} ' if phase_prefix else ''
            print(
                f'[{prefix}LOSO] holdout={fold_name} | stage1={inner_tag} | '
                f'train={len(tr_inner)} val={len(va_inner)} holdout={len(fold_holdout)}'
            )

        fold_cfg = _MILConfig(**asdict(cfg))
        fold_cfg.patience = min(fold_cfg.patience, 18 if len(va_inner) < 80 else 25)
        fold_normalizer = _fit_mil_feature_normalizer(
            fold_train,
            builder,
            fold_cfg,
            verbose=verbose,
            label=f'{phase_prefix}{fold_name} norm' if phase_prefix else f'{fold_name} norm',
        )

        mil_fold = _new_mil(fold_cfg, num_sites=len({r['site_id'] for r in fold_train})).to(device)
        phase_label = f'{phase_prefix}{fold_name} stage1' if phase_prefix else f'{fold_name} stage1'
        best_epoch, best_state, best_fold_auroc = _train_mil_stage1(
            mil_fold,
            tr_inner,
            va_inner,
            builder,
            fold_cfg,
            device,
            verbose,
            normalizer=fold_normalizer,
            phase_label=phase_label,
        )
        mil_fold.load_state_dict(best_state)
        retrain_epoch = max(fold_cfg.min_fold_retrain_epochs, int(best_epoch))
        fold_epochs.append(retrain_epoch)
        fold_stage1_sizes.append(len(tr_inner))
        fold_holdout_sizes.append(len(fold_holdout))

        if verbose:
            fold_label = f'{phase_prefix}{fold_name} fold-final' if phase_prefix else f'{fold_name} fold-final'
            print(f'  [{fold_label}] start retrain | epochs={retrain_epoch} | train_records={len(fold_train)}')
        mil_fold_final = _new_mil(fold_cfg, num_sites=len({r['site_id'] for r in fold_train})).to(device)
        _train_mil_final(
            mil_fold_final,
            fold_train,
            retrain_epoch,
            len(tr_inner),
            builder,
            fold_cfg,
            device,
            verbose=verbose,
            normalizer=fold_normalizer,
            phase_label=f'{phase_prefix}{fold_name} fold-final' if phase_prefix else f'{fold_name} fold-final',
        )

        mil_probs = _get_mil_probs(
            mil_fold_final,
            fold_holdout,
            builder,
            fold_cfg,
            device,
            normalizer=fold_normalizer,
            verbose=verbose,
            strict=True,
            progress_label=f'{phase_prefix}{fold_name} score' if phase_prefix else f'{fold_name} score',
        )
        hold_reviews: List[Dict[str, object]] = []
        if verbose:
            print(f'  [{phase_prefix}{fold_name}] skipping MIL embedding extraction for LOSO tabular stack'
                  if phase_prefix else f'  [{fold_name}] skipping MIL embedding extraction for LOSO tabular stack')

        oof_mil[holdout_idx] = np.asarray(mil_probs, dtype=np.float64)
        y_hold = np.asarray([int(r['label']) for r in fold_holdout], dtype=np.int8)
        fold_summaries.append({
            'holdout_site': fold_name,
            'mil_auroc': _safe_auc(y_hold, oof_mil[holdout_idx]),
            'best_epoch': int(retrain_epoch),
            'stage1_best_auroc': float(best_fold_auroc),
            'stage1_train_size': int(len(tr_inner)),
            'fold_train_size': int(len(fold_train)),
            'holdout_size': int(len(fold_holdout)),
        })
        if len(attention_examples) < 12:
            attention_examples.extend(hold_reviews[: max(0, 12 - len(attention_examples))])

    if np.any(~np.isfinite(oof_mil)):
        raise RuntimeError('MIL OOF generation failed for one or more records.')

    return {
        'oof_mil': oof_mil,
        'cv_splits': cv_splits,
        'fold_epochs': fold_epochs,
        'fold_stage1_sizes': fold_stage1_sizes,
        'fold_holdout_sizes': fold_holdout_sizes,
        'fold_summaries': fold_summaries,
        'attention_examples': attention_examples,
    }


def _run_tabular_oof_pass(
    valid_records: List[Dict],
    named_splits: List[Tuple[str, np.ndarray, np.ndarray]],
    builder: PSGBagBuilder,
    whole_builder: WholeNightFeatureBuilder,
    cfg: _MILConfig,
    verbose: bool,
) -> Dict[str, object]:
    oof_tab = np.full(len(valid_records), np.nan, dtype=np.float64)
    fold_summaries: List[Dict[str, object]] = []

    for fold_name, train_idx, holdout_idx in named_splits:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        holdout_idx = np.asarray(holdout_idx, dtype=np.int64)
        fold_train = [valid_records[i] for i in train_idx]
        fold_holdout = [valid_records[i] for i in holdout_idx]
        tab_stack = _train_tabular_stack(
            fold_train,
            whole_builder,
            builder,
            cfg,
            verbose=verbose,
            embedding_map=None,
            phase_label=f'{fold_name} TAB',
        )
        tab_probs = _predict_tabular_stack_probs(
            tab_stack,
            fold_holdout,
            whole_builder,
            builder,
            cfg,
            embedding_map=None,
        )
        oof_tab[holdout_idx] = np.asarray(tab_probs, dtype=np.float64)
        y_hold = np.asarray([int(r['label']) for r in fold_holdout], dtype=np.int8)
        fold_summaries.append({
            'holdout_site': fold_name,
            'tab_auroc': _safe_auc(y_hold, oof_tab[holdout_idx]),
        })

    if np.any(~np.isfinite(oof_tab)):
        raise RuntimeError('Tabular OOF generation failed for one or more records.')
    return {'oof_tab': oof_tab, 'fold_summaries': fold_summaries}


def _build_inner_tabular_splits(records: List[Dict], labels: np.ndarray, cfg: _MILConfig) -> List[Tuple[np.ndarray, np.ndarray]]:
    n_records = len(records)
    if n_records < 2:
        return []

    loso = _build_loso_splits(records)
    if len(loso) >= 2:
        return [(train_idx, val_idx) for _, train_idx, val_idx in loso]

    labels = np.asarray(labels, dtype=np.int8)
    _, counts = np.unique(labels, return_counts=True)
    min_class = int(np.min(counts)) if counts.size else 0
    n_splits = int(min(cfg.tabular_inner_splits, min_class, n_records))
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        return [
            (train_idx.astype(np.int64), val_idx.astype(np.int64))
            for train_idx, val_idx in skf.split(np.zeros(len(labels)), labels)
        ]

    # Tiny-data fallback: use disjoint folds to avoid train==val leakage.
    kf = KFold(n_splits=2, shuffle=True, random_state=SEED)
    return [
        (train_idx.astype(np.int64), val_idx.astype(np.int64))
        for train_idx, val_idx in kf.split(np.arange(n_records, dtype=np.int64))
    ]


def _make_tabular_base_factories(verbose: bool = False):
    factories: List[Tuple[str, object]] = []

    try:
        from lightgbm import LGBMClassifier

        def _lgbm():
            return LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=24,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.6,
                min_child_samples=15,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=SEED,
                verbosity=-1,
            )
        factories.append(('lgbm', _lgbm))
    except Exception:
        if verbose:
            print('[TAB] lightgbm unavailable; using HistGradientBoosting fallback')

        def _lgbm_fallback():
            return HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_iter=300,
                max_depth=4,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=SEED,
            )
        factories.append(('hgb_lgbm_fallback', _lgbm_fallback))

    try:
        from xgboost import XGBClassifier

        def _xgb():
            return XGBClassifier(
                n_estimators=400,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.6,
                min_child_weight=10,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=SEED,
                eval_metric='logloss',
                n_jobs=1,
            )
        factories.append(('xgb', _xgb))
    except Exception:
        if verbose:
            print('[TAB] xgboost unavailable; using second HistGradientBoosting fallback')

        def _xgb_fallback():
            return HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=350,
                max_depth=5,
                max_leaf_nodes=24,
                min_samples_leaf=18,
                l2_regularization=1.5,
                random_state=SEED + 1,
            )
        factories.append(('hgb_xgb_fallback', _xgb_fallback))

    def _extra_trees():
        return ExtraTreesClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=15,
            max_features=0.5,
            class_weight='balanced_subsample',
            n_jobs=-1,
            random_state=SEED,
        )

    factories.append(('extra_trees', _extra_trees))
    return factories


def _predict_estimator_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        proba = np.asarray(model.predict_proba(X), dtype=np.float64)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            classes = np.asarray(getattr(model, 'classes_', [0, 1]))
            idx = int(np.where(classes == 1)[0][0]) if 1 in classes else min(1, proba.shape[1] - 1)
            return np.clip(proba[:, idx], 0.0, 1.0)
        if proba.ndim == 2 and proba.shape[1] == 1:
            return np.clip(proba[:, 0], 0.0, 1.0)
    if hasattr(model, 'decision_function'):
        scores = np.ravel(model.decision_function(X))
        return 1.0 / (1.0 + np.exp(-scores))
    return np.clip(np.asarray(model.predict(X), dtype=np.float64).reshape(-1), 0.0, 1.0)


def _make_embedding_map(records: List[Dict], embeddings: np.ndarray) -> Dict[Tuple[str, str, int], np.ndarray]:
    return {_record_key(record): embeddings[idx] for idx, record in enumerate(records)}


def _build_tabular_matrix(
    records: List[Dict],
    feature_builder: WholeNightFeatureBuilder,
    mil_builder: PSGBagBuilder,
    embedding_map: Optional[Dict[Tuple[str, str, int], np.ndarray]] = None,
    fusion_state: Optional[Dict[str, object]] = None,
    cfg: Optional[_MILConfig] = None,
    verbose: bool = False,
    phase_label: str = 'TAB matrix',
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
    if cfg is None:
        cfg = _MILConfig()

    total = len(records)
    if verbose:
        print(f'  [{phase_label}] building whole-night feature matrix for {total} records...')
    base_rows = []
    for idx, record in enumerate(records, start=1):
        base_rows.append(feature_builder.build_features(record, mil_builder))
        if verbose and _should_log_progress(idx, total, every=50):
            print(f'  [{phase_label}] base features {idx}/{total}')
    X = np.asarray(base_rows, dtype=np.float32)

    state: Dict[str, object] = {}
    if embedding_map is not None and cfg.tabular_use_feature_fusion:
        if verbose:
            print(f'  [{phase_label}] adding MIL embedding fusion for {total} records...')
        embed_rows = np.asarray([
            embedding_map.get(_record_key(r), np.zeros(cfg.embed_dim, dtype=np.float32))
            for r in records
        ], dtype=np.float32)
        if fusion_state is None:
            scaler = StandardScaler()
            embed_scaled = scaler.fit_transform(embed_rows)
            n_components = int(min(cfg.mil_feature_fusion_dim, embed_scaled.shape[1], len(records)))
            if n_components >= 1:
                pca = PCA(n_components=n_components, random_state=SEED)
                embed_proj = pca.fit_transform(embed_scaled).astype(np.float32)
                state = {'scaler': scaler, 'pca': pca}
                X = np.concatenate([X, embed_proj], axis=1).astype(np.float32)
                if verbose:
                    print(f'  [{phase_label}] fitted embedding PCA | proj_dim={embed_proj.shape[1]}')
            else:
                state = {'scaler': None, 'pca': None}
        else:
            scaler = fusion_state.get('scaler')
            pca = fusion_state.get('pca')
            if scaler is not None and pca is not None:
                embed_proj = pca.transform(scaler.transform(embed_rows)).astype(np.float32)
                X = np.concatenate([X, embed_proj], axis=1).astype(np.float32)
                if verbose:
                    print(f'  [{phase_label}] applied embedding PCA | proj_dim={embed_proj.shape[1]}')
            state = fusion_state
    return X, None, state


def _train_tabular_stack(
    records: List[Dict],
    feature_builder: WholeNightFeatureBuilder,
    mil_builder: PSGBagBuilder,
    cfg: _MILConfig,
    verbose: bool,
    embedding_map: Optional[Dict[Tuple[str, str, int], np.ndarray]] = None,
    phase_label: str = 'TAB',
) -> Dict[str, object]:
    if not records:
        raise RuntimeError('No records available for tabular stack training.')

    y = np.asarray([int(r['label']) for r in records], dtype=np.int8)
    use_embedding_fusion = bool(cfg.tabular_use_feature_fusion and embedding_map is not None)
    X, _, fusion_state = _build_tabular_matrix(
        records,
        feature_builder,
        mil_builder,
        embedding_map if use_embedding_fusion else None,
        None,
        cfg,
        verbose=verbose,
        phase_label=f'{phase_label} matrix',
    )
    feature_names = [f'f{i}' for i in range(X.shape[1])]
    X_frame = pd.DataFrame(X, columns=feature_names)
    splits = _build_inner_tabular_splits(records, y, cfg)
    if not splits:
        raise RuntimeError('Tabular stack requires at least 2 records for disjoint inner splits.')
    base_factories = _make_tabular_base_factories(verbose)
    oof_base = np.full((len(records), len(base_factories)), np.nan, dtype=np.float64)
    base_models: Dict[str, object] = {}

    if verbose:
        print(
            f'  [{phase_label}] start | records={len(records)} | features={X.shape[1]} '
            f'| splits={len(splits)} | embedding_fusion={use_embedding_fusion}'
        )

    for model_idx, (name, factory) in enumerate(base_factories):
        if verbose:
            print(f'  [{phase_label}] base {model_idx + 1}/{len(base_factories)}: {name}')
        for train_idx, val_idx in splits:
            estimator = factory()
            estimator.fit(X_frame.iloc[train_idx], y[train_idx])
            oof_base[val_idx, model_idx] = _predict_estimator_scores(estimator, X_frame.iloc[val_idx])
            if verbose:
                print(
                    f'  [{phase_label}]   split train={len(train_idx)} val={len(val_idx)} complete'
                )
        if np.any(~np.isfinite(oof_base[:, model_idx])):
            raise RuntimeError(f'Tabular stack OOF failed for base model {name}')
        final_estimator = factory()
        final_estimator.fit(X_frame, y)
        base_models[name] = final_estimator
        if verbose:
            print(f'  [{phase_label}]   full-data refit complete')

    blender = LogisticRegression(
        C=0.01,
        class_weight='balanced',
        max_iter=3000,
        solver='lbfgs',
        random_state=SEED,
    )
    blender.fit(oof_base, y)
    if verbose:
        print(f'  [{phase_label}] blender fit complete')

    return {
        'base_models': base_models,
        'base_model_names': [name for name, _ in base_factories],
        'blender': blender,
        'fusion_state': fusion_state,
        'feature_dim': int(X.shape[1]),
        'feature_names': feature_names,
        'uses_embedding_fusion': use_embedding_fusion,
    }


def _predict_tabular_stack_probs(
    stack_model: Dict[str, object],
    records: List[Dict],
    feature_builder: WholeNightFeatureBuilder,
    mil_builder: PSGBagBuilder,
    cfg: _MILConfig,
    embedding_map: Optional[Dict[Tuple[str, str, int], np.ndarray]] = None,
) -> List[float]:
    X, _, _ = _build_tabular_matrix(
        records,
        feature_builder,
        mil_builder,
        embedding_map if stack_model.get('uses_embedding_fusion', False) else None,
        stack_model.get('fusion_state'),
        cfg,
    )
    feature_names = stack_model.get('feature_names')
    X_input = pd.DataFrame(X, columns=feature_names) if feature_names else X
    base_scores = []
    for name in stack_model['base_model_names']:
        estimator = stack_model['base_models'][name]
        base_scores.append(_predict_estimator_scores(estimator, X_input))
    stacked = np.column_stack(base_scores)
    blender = stack_model['blender']
    return _predict_estimator_scores(blender, stacked).tolist()


def _calibrate_alpha(
    mil_probs:  List[float],
    tab_probs:  List[float],
    labels:     List[int],
    cv_splits:  List[Tuple[np.ndarray, np.ndarray]],
    cfg:        _MILConfig,
    verbose:    bool,
) -> Tuple[float, float, float]:
    """Grid-search alpha ∈ [0,1] using size-weighted LOSO AUROC."""
    if len(labels) == 0:
        return 0.0, 0.5, 0.5
    y = np.asarray(labels, dtype=np.int8)
    mil = np.asarray(mil_probs, dtype=np.float64)
    tab = np.asarray(tab_probs, dtype=np.float64)
    pooled_mil_auroc = _safe_auc(y, mil)
    pooled_tab_auroc = _safe_auc(y, tab)

    def _weighted_fold_auc(scores: np.ndarray) -> float:
        if not cv_splits:
            return _safe_auc(y, scores)
        weighted_sum = 0.0
        total_weight = 0.0
        for _, val_idx in cv_splits:
            val_idx = np.asarray(val_idx, dtype=np.int64)
            if val_idx.size == 0 or np.unique(y[val_idx]).size < 2:
                continue
            fold_auc = _safe_auc(y[val_idx], scores[val_idx])
            weighted_sum += float(val_idx.size) * fold_auc
            total_weight += float(val_idx.size)
        return weighted_sum / total_weight if total_weight > 0 else _safe_auc(y, scores)

    mil_auroc = _weighted_fold_auc(mil)
    tab_auroc = _weighted_fold_auc(tab)

    if verbose:
        print(
            f'  LOSO weighted AUROC | MIL: {mil_auroc:.4f} | TAB: {tab_auroc:.4f}'
            f' || pooled OOF | MIL: {pooled_mil_auroc:.4f} | TAB: {pooled_tab_auroc:.4f}'
        )

    best_single_alpha = 1.0 if mil_auroc >= tab_auroc else 0.0
    best_single_auroc = max(mil_auroc, tab_auroc)
    sweep_alpha = best_single_alpha
    sweep_auroc = best_single_auroc
    sweep_pooled = pooled_mil_auroc if best_single_alpha >= 0.5 else pooled_tab_auroc

    for alpha in np.linspace(0.0, 1.0, 21):
        blended = alpha * mil + (1.0 - alpha) * tab
        auc = _weighted_fold_auc(blended)
        pooled_auc = _safe_auc(y, blended)
        if auc > sweep_auroc + 1e-12:
            sweep_auroc = auc
            sweep_alpha = float(alpha)
            sweep_pooled = pooled_auc
        elif abs(auc - sweep_auroc) <= 1e-12 and pooled_auc > sweep_pooled + 1e-12:
            sweep_alpha = float(alpha)
            sweep_pooled = pooled_auc

    if sweep_auroc >= best_single_auroc + cfg.fusion_min_gain:
        best_alpha = sweep_alpha
        best_auroc = sweep_auroc
    else:
        best_alpha = best_single_alpha
        best_auroc = best_single_auroc

    if verbose:
        if abs(best_alpha - best_single_alpha) < 1e-12:
            head_name = 'MIL' if best_alpha >= 0.5 else 'tabular'
            print(f'  Fusion gain < {cfg.fusion_min_gain:.3f}; using {head_name}-only')
        print(f'  Best alpha: {best_alpha:.2f} → weighted LOSO AUROC: {best_auroc:.4f}')

    return best_alpha, mil_auroc, tab_auroc


def _apply_probability_calibrator(calibrator: Optional[Dict[str, object]], probs: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if calibrator is None:
        return arr
    method = str(calibrator.get('method', 'identity'))
    if method == 'identity':
        return arr
    if method == 'platt':
        model = calibrator.get('model')
        if model is None:
            return arr
        logits = np.log(arr / (1.0 - arr)).reshape(-1, 1)
        return np.clip(np.asarray(model.predict_proba(logits), dtype=np.float64)[:, 1], 0.0, 1.0)
    if method == 'isotonic':
        model = calibrator.get('model')
        if model is None:
            return arr
        return np.clip(np.asarray(model.predict(arr), dtype=np.float64), 0.0, 1.0)
    return arr


def _fit_single_probability_calibrator(
    probs: np.ndarray,
    labels: np.ndarray,
    method: str,
) -> Dict[str, object]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.int8)
    if method == 'identity':
        return {'method': 'identity'}
    if method == 'platt':
        logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
        lr = LogisticRegression(
            C=1.0,
            max_iter=2000,
            solver='lbfgs',
            random_state=SEED,
        )
        lr.fit(logits, y)
        return {'method': 'platt', 'model': lr}
    if method == 'isotonic':
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
        iso.fit(probs, y)
        return {'method': 'isotonic', 'model': iso}
    raise ValueError(f'Unknown calibration method: {method}')


def _fit_probability_calibrator(
    probs: List[float],
    labels: List[int],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    verbose: bool = False,
) -> Dict[str, object]:
    """Fit a post-hoc probability calibrator chosen by fold-level Brier score."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.int8)
    if p.size == 0 or np.unique(y).size < 2:
        return {'method': 'identity'}

    eval_splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in cv_splits:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        if train_idx.size == 0 or val_idx.size == 0:
            continue
        if np.unique(y[train_idx]).size < 2 or np.unique(y[val_idx]).size < 2:
            continue
        eval_splits.append((train_idx, val_idx))

    if not eval_splits:
        counts = np.bincount(y, minlength=2)
        n_splits = int(min(5, counts.min(), len(y)))
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + 17)
            eval_splits = [
                (train_idx.astype(np.int64), val_idx.astype(np.int64))
                for train_idx, val_idx in skf.split(np.zeros(len(y)), y)
                if np.unique(y[train_idx]).size >= 2 and np.unique(y[val_idx]).size >= 2
            ]

    candidate_methods = ['identity', 'platt']
    if len(np.unique(p)) >= max(16, min(64, len(p) // 4)):
        candidate_methods.append('isotonic')

    def _cv_brier(method: str) -> float:
        if not eval_splits:
            calibrator = _fit_single_probability_calibrator(p, y, method)
            pred = _apply_probability_calibrator(calibrator, p)
            return float(brier_score_loss(y, pred))
        weighted_sum = 0.0
        total_weight = 0.0
        for train_idx, val_idx in eval_splits:
            calibrator = _fit_single_probability_calibrator(p[train_idx], y[train_idx], method)
            pred = _apply_probability_calibrator(calibrator, p[val_idx])
            weight = float(len(val_idx))
            weighted_sum += weight * float(brier_score_loss(y[val_idx], pred))
            total_weight += weight
        return weighted_sum / max(total_weight, 1.0)

    method_scores = {method: _cv_brier(method) for method in candidate_methods}
    best_method = min(
        candidate_methods,
        key=lambda method: (method_scores[method], 0 if method == 'platt' else 1 if method == 'identity' else 2),
    )
    calibrator = _fit_single_probability_calibrator(p, y, best_method)

    if verbose:
        raw_brier = float(brier_score_loss(y, p))
        cal_brier = float(brier_score_loss(y, _apply_probability_calibrator(calibrator, p)))
        print(
            f'  Prob calibration: {best_method} '
            f'| CV brier raw={method_scores["identity"]:.4f} '
            f'best={method_scores[best_method]:.4f} '
            f'| full-fit raw={raw_brier:.4f} cal={cal_brier:.4f}'
        )

    return calibrator


def _calibrate_threshold(
    blended_probs: List[float],
    labels:        List[int],
    target_pos_rate: Optional[float] = None,
    verbose: bool = False,
) -> float:
    """Choose threshold using labels, with prevalence as a tie-breaker."""
    probs = np.asarray(blended_probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    if probs.size == 0:
        return 0.5

    observed_pos_rate = float(np.mean(y)) if y.size else 0.10
    if target_pos_rate is None:
        if observed_pos_rate < 0.07 or observed_pos_rate > 0.15:
            target_pos_rate = float(np.clip(observed_pos_rate, 0.05, 0.95))
        else:
            target_pos_rate = 0.10

    if np.unique(y).size < 2:
        q = float(np.clip(1.0 - target_pos_rate, 0.0, 1.0))
        thresh = float(np.quantile(probs, q))
        return thresh

    quantile_grid = np.quantile(probs, np.linspace(0.05, 0.95, 37))
    threshold_grid = np.unique(np.clip(np.concatenate(([0.30, 0.40, 0.50, 0.60, 0.70], quantile_grid)), 0.05, 0.95))

    best_thresh = 0.5
    best_score = -np.inf
    best_gap = float('inf')
    for thresh in threshold_grid:
        preds = (probs >= thresh).astype(np.int8)
        score = float(balanced_accuracy_score(y, preds))
        pos_gap = abs(float(np.mean(preds)) - float(target_pos_rate))
        if score > best_score + 1e-12:
            best_score = score
            best_gap = pos_gap
            best_thresh = float(thresh)
        elif abs(score - best_score) <= 1e-12 and pos_gap < best_gap - 1e-12:
            best_gap = pos_gap
            best_thresh = float(thresh)
        elif abs(score - best_score) <= 1e-12 and abs(pos_gap - best_gap) <= 1e-12:
            if abs(float(thresh) - 0.5) < abs(best_thresh - 0.5):
                best_thresh = float(thresh)

    # If several thresholds are nearly tied on balanced accuracy, prefer the one
    # whose predicted prevalence is closer to the target prevalence. This avoids
    # unstable operating points such as 25% positives on a calibrated ~50/50 OOF set.
    score_tol = 0.01
    near_best = []
    for thresh in threshold_grid:
        preds = (probs >= thresh).astype(np.int8)
        score = float(balanced_accuracy_score(y, preds))
        if score >= best_score - score_tol:
            pos_gap = abs(float(np.mean(preds)) - float(target_pos_rate))
            near_best.append((pos_gap, abs(float(thresh) - 0.5), float(thresh), score))
    if near_best:
        near_best.sort(key=lambda x: (x[0], x[1], -x[3]))
        best_thresh = float(near_best[0][2])

    if verbose:
        pos_rate = float(np.mean(probs >= best_thresh))
        best_score = float(balanced_accuracy_score(y, (probs >= best_thresh).astype(np.int8)))
        print(
            f'  Binary threshold: {best_thresh:.4f} | bAcc={best_score:.4f} '
            f'| pos_rate={pos_rate:.3f} | target={target_pos_rate:.3f} '
            f'| observed={observed_pos_rate:.3f}'
        )
    return best_thresh




################################################################################
# Required functions
################################################################################

def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):
    _set_seed(SEED)
    os.makedirs(model_folder, exist_ok=True)

    cfg       = _MILConfig()
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache_dir = _runtime_cache_dir(data_folder, 'epoch_cache')
    tabular_cache_dir = _runtime_cache_dir(data_folder, 'tabular_cache')

    if verbose:
        print(f'[MIL] device={device} | feature_dim={cfg.feature_dim} | cache={cache_dir}')

    # 1 — Load records
    records = _load_labelled_records(data_folder)
    if not records:
        raise FileNotFoundError('No labelled records found.')
    if verbose:
        print(f'[MIL] {len(records)} labelled records | '
              f'sites: {sorted(set(r["site_id"] for r in records))}')

    # 2 — Build epoch cache in parallel
    builder = PSGBagBuilder(data_folder, cache_dir, csv_path, cfg)
    whole_builder = WholeNightFeatureBuilder(data_folder, tabular_cache_dir, csv_path)
    if verbose:
        print('[MIL] Building epoch cache...')
    skipped = _build_cache_parallel(builder, records, cfg, verbose)
    valid_records = [
        r for r in records
        if builder._cache_path(r['bids_folder'], r['site_id'], r['session_id']).exists()
    ]
    if verbose:
        print(f'[MIL] Cache built. Valid: {len(valid_records)} | Skipped: {skipped}')

    if verbose:
        print('[TAB] Building whole-night cache...')
    tab_skipped = _build_tabular_cache_parallel(whole_builder, builder, valid_records, cfg, verbose)
    if verbose:
        print(f'[TAB] Cache built. Valid: {len(valid_records) - tab_skipped} | Skipped: {tab_skipped}')

    if len(valid_records) < 10:
        raise RuntimeError(f'Too few valid records ({len(valid_records)}) to train.')

    named_loso_splits = _build_loso_splits(valid_records)
    if len(named_loso_splits) >= 2:
        split_tag = 'LOSO'
    else:
        tr_tmp, va_tmp = _safe_split(valid_records, test_size=0.2, seed=SEED + 31, stratify=True)
        named_loso_splits = [('random', np.arange(len(tr_tmp), dtype=np.int64), np.arange(len(tr_tmp), len(valid_records), dtype=np.int64))]
        valid_records = list(tr_tmp) + list(va_tmp)
        split_tag = 'random'
    labels_all = np.asarray([int(r['label']) for r in valid_records], dtype=np.int8)

    tabular_pass = _run_tabular_oof_pass(
        valid_records,
        named_loso_splits,
        builder,
        whole_builder,
        cfg,
        verbose,
    )
    oof_tab = np.asarray(tabular_pass['oof_tab'], dtype=np.float64)

    candidate_weights = list(dict.fromkeys(float(w) for w in cfg.mil_site_adv_candidates))
    ablation_results: List[Dict[str, object]] = []
    best_mil_pass = None
    best_mil_weight = float(cfg.mil_site_adv_weight)
    best_weighted_mil = -float('inf')
    best_pooled_mil = -float('inf')

    for candidate_weight in candidate_weights:
        candidate_cfg = _MILConfig(**asdict(cfg))
        candidate_cfg.mil_site_adv_weight = float(candidate_weight)
        if verbose:
            print(f'[MIL] Site-adversarial ablation | weight={candidate_weight:.4f}')
        mil_pass = _run_mil_oof_pass(
            valid_records,
            named_loso_splits,
            split_tag,
            builder,
            candidate_cfg,
            device,
            verbose,
            phase_prefix=f'adv{candidate_weight:.3f} ',
        )
        weighted_mil = _weighted_auc_from_splits(labels_all, mil_pass['oof_mil'], mil_pass['cv_splits'])
        pooled_mil = _safe_auc(labels_all, mil_pass['oof_mil'])
        ablation_results.append({
            'mil_site_adv_weight': float(candidate_weight),
            'weighted_mil_auroc': float(weighted_mil),
            'pooled_mil_auroc': float(pooled_mil),
        })
        if verbose:
            print(
                f'[MIL] adv={candidate_weight:.4f} | weighted MIL OOF={weighted_mil:.4f} '
                f'| pooled MIL OOF={pooled_mil:.4f}'
            )
        if (
            weighted_mil > best_weighted_mil + 1e-12
            or (
                abs(weighted_mil - best_weighted_mil) <= 1e-12
                and pooled_mil > best_pooled_mil + 1e-12
            )
        ):
            best_mil_pass = mil_pass
            best_mil_weight = float(candidate_weight)
            best_weighted_mil = float(weighted_mil)
            best_pooled_mil = float(pooled_mil)

    if best_mil_pass is None:
        raise RuntimeError('MIL site-adversarial ablation failed to produce a valid candidate.')

    cfg.mil_site_adv_weight = float(best_mil_weight)
    if verbose:
        print(
            f'[MIL] Selected site-adversarial weight={best_mil_weight:.4f} '
            f'| weighted MIL OOF={best_weighted_mil:.4f} | pooled MIL OOF={best_pooled_mil:.4f}'
        )

    oof_mil = np.asarray(best_mil_pass['oof_mil'], dtype=np.float64)
    cv_splits = list(best_mil_pass['cv_splits'])
    fold_epochs = list(best_mil_pass['fold_epochs'])
    fold_stage1_sizes = list(best_mil_pass['fold_stage1_sizes'])
    fold_holdout_sizes = list(best_mil_pass['fold_holdout_sizes'])
    attention_examples = list(best_mil_pass['attention_examples'])

    tab_fold_map = {str(item['holdout_site']): item for item in tabular_pass['fold_summaries']}
    fold_summaries: List[Dict[str, object]] = []
    for item in best_mil_pass['fold_summaries']:
        merged = dict(item)
        merged['tab_auroc'] = float(tab_fold_map.get(str(item['holdout_site']), {}).get('tab_auroc', 0.5))
        merged['used_embedding_fusion'] = False
        fold_summaries.append(merged)

    # 3 — LOSO alpha calibration and threshold selection from OOF predictions
    if verbose:
        print('[FUSION] Calibrating alpha from LOSO OOF predictions...')
    alpha, mil_cal_auroc, tab_cal_auroc = _calibrate_alpha(
        oof_mil.tolist(), oof_tab.tolist(), labels_all.tolist(), cv_splits, cfg, verbose
    )
    blended_oof = alpha * oof_mil + (1.0 - alpha) * oof_tab
    prob_calibrator = _fit_probability_calibrator(
        blended_oof.tolist(),
        labels_all.tolist(),
        cv_splits,
        verbose=verbose,
    )
    blended_oof_cal = _apply_probability_calibrator(prob_calibrator, blended_oof)
    binary_threshold = _calibrate_threshold(blended_oof_cal.tolist(), labels_all.tolist(), verbose=verbose)

    # 4 — Stage 2: retrain both heads on ALL valid records
    if fold_epochs and fold_holdout_sizes and sum(fold_holdout_sizes) > 0:
        weighted_best_epoch = int(round(np.average(
            np.asarray(fold_epochs, dtype=np.float64),
            weights=np.asarray(fold_holdout_sizes, dtype=np.float64),
        )))
    else:
        weighted_best_epoch = cfg.min_final_retrain_epochs
    weighted_best_epoch = max(cfg.min_final_retrain_epochs, weighted_best_epoch)
    mean_stage1_train = int(np.mean(np.asarray(fold_stage1_sizes, dtype=np.float32))) if fold_stage1_sizes else len(valid_records)
    final_normalizer = _fit_mil_feature_normalizer(
        valid_records,
        builder,
        cfg,
        verbose=verbose,
        label='final norm',
    )
    if verbose:
        print(f'[MIL] Stage 2: retraining MIL on all {len(valid_records)} patients...')
    mil_final = _new_mil(cfg, num_sites=len({r['site_id'] for r in valid_records})).to(device)
    _train_mil_final(mil_final, valid_records, weighted_best_epoch, mean_stage1_train,
                     builder, cfg, device, verbose, normalizer=final_normalizer, phase_label='final')
    if verbose:
        print(f'[TAB] Stage 2: retraining stacked tabular ensemble on all {len(valid_records)} patients...')
    final_embeddings, final_reviews = _get_mil_embeddings(
        mil_final,
        valid_records,
        builder,
        cfg,
        device,
        normalizer=final_normalizer,
        verbose=verbose,
        strict=True,
        progress_label='final embed',
    )
    final_embed_map = _make_embedding_map(valid_records, final_embeddings)
    use_final_embeddings = (
        cfg.tabular_use_feature_fusion
        and mil_cal_auroc >= cfg.mil_embedding_fusion_min_auc
        and mil_cal_auroc >= tab_cal_auroc
    )
    tab_final = _train_tabular_stack(
        valid_records,
        whole_builder,
        builder,
        cfg,
        verbose=verbose,
        embedding_map=final_embed_map if use_final_embeddings else None,
        phase_label='final TAB',
    )

    # 5 — Save
    save_model(model_folder, {
        'mil_state':        {k: v.cpu() for k, v in mil_final.state_dict().items()},
        'mil_config':       asdict(cfg),
        'mil_normalizer':   final_normalizer,
        'mil_num_sites':    len({r['site_id'] for r in valid_records}),
        'tab_model':        tab_final,
        'alpha':            float(alpha),
        'prob_calibrator':  prob_calibrator,
        'binary_threshold': float(binary_threshold),
        'mil_cal_auroc':    float(mil_cal_auroc),
        'tab_cal_auroc':    float(tab_cal_auroc),
        'best_epoch':       weighted_best_epoch,
        'split_tag':        split_tag,
        'mil_site_adv_ablation': ablation_results,
        'selected_mil_site_adv_weight': float(best_mil_weight),
        'loso_fold_summary': fold_summaries,
        'attention_examples': attention_examples[:12] + final_reviews[:4],
    })

    if verbose:
        cal_method = str(prob_calibrator.get('method', 'identity'))
        print(f'[MIL] Done. adv={best_mil_weight:.4f} | alpha={alpha:.2f} | calibrator={cal_method} | threshold={binary_threshold:.4f} | '
              f'MIL OOF={mil_cal_auroc:.4f} | TAB OOF={tab_cal_auroc:.4f}')


def load_model(model_folder, verbose):
    return joblib.load(os.path.join(model_folder, 'model.sav'))


def run_model(model, record, data_folder, verbose):
    # Inference objects are cached inside the model dict itself.
    # This avoids id()-based lookup which breaks on deepcopy / GC.
    if '_inference_built' not in model:
        cfg     = _MILConfig(**model['mil_config'])
        device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        mil_net = GatedAttentionMIL(cfg.feature_dim, cfg.hidden_dim,
                                     cfg.embed_dim, cfg.attn_dim,
                                     int(model.get('mil_num_sites', 0)))
        mil_net.load_state_dict(model['mil_state'])
        mil_net.to(device).eval()
        # csv_path resolved relative to SCRIPT_DIR — portable across machines
        inference_data_folder = os.path.abspath(data_folder)
        csv_path  = os.path.join(SCRIPT_DIR, 'channel_table.csv')
        cache_dir = _runtime_cache_dir(inference_data_folder, 'epoch_cache')
        tab_cache_dir = _runtime_cache_dir(inference_data_folder, 'tabular_cache')
        model['_inference_built'] = True
        model['_inference_data_folder'] = inference_data_folder
        model['_cfg']     = cfg
        model['_device']  = device
        model['_mil_net'] = mil_net
        model['_mil_normalizer'] = model.get('mil_normalizer')
        model['_builder'] = PSGBagBuilder(inference_data_folder, cache_dir, csv_path, cfg)
        model['_whole_builder'] = WholeNightFeatureBuilder(inference_data_folder, tab_cache_dir, csv_path)

    cfg     = model['_cfg']
    device  = model['_device']
    mil_net = model['_mil_net']
    mil_normalizer = model.get('_mil_normalizer')
    current_data_folder = os.path.abspath(data_folder)
    if current_data_folder != model.get('_inference_data_folder'):
        csv_path = os.path.join(SCRIPT_DIR, 'channel_table.csv')
        cache_dir = _runtime_cache_dir(current_data_folder, 'epoch_cache')
        tab_cache_dir = _runtime_cache_dir(current_data_folder, 'tabular_cache')
        model['_builder'] = PSGBagBuilder(current_data_folder, cache_dir, csv_path, cfg)
        model['_whole_builder'] = WholeNightFeatureBuilder(current_data_folder, tab_cache_dir, csv_path)
        model['_inference_data_folder'] = current_data_folder

    builder = model['_builder']
    whole_builder = model['_whole_builder']
    builder.data_folder = Path(current_data_folder)
    whole_builder.data_folder = Path(current_data_folder)

    bids_folder = str(record[HEADERS['bids_folder']])
    site_id     = str(record[HEADERS['site_id']])
    session_id  = int(record[HEADERS['session_id']])
    alpha     = float(model.get('alpha', 0.0))
    prob_calibrator = model.get('prob_calibrator')
    threshold = float(model.get('binary_threshold', 0.5))

    # MIL probability
    mil_prob = None
    mil_embedding = None
    try:
        features = builder.build_patient(bids_folder, site_id, session_id)
        if features is not None and len(features) >= cfg.min_valid_epochs:
            mil_prob, mil_embedding, _ = _predict_mil_outputs(
                mil_net,
                features,
                cfg,
                device,
                normalizer=mil_normalizer,
            )
    except Exception as exc:
        if verbose:
            print(f"[MIL] inference warning for {site_id}/{bids_folder} ses-{session_id}: {exc}")

    # Tabular probability
    tab_prob = None
    try:
        single_record = {
            'site_id': site_id,
            'bids_folder': bids_folder,
            'session_id': session_id,
            'label': 0,
        }
        embedding_map = None
        if mil_embedding is not None and cfg.tabular_use_feature_fusion:
            embedding_map = {_record_key(single_record): np.asarray(mil_embedding, dtype=np.float32)}
        tab_prob = _predict_tabular_stack_probs(
            model['tab_model'],
            [single_record],
            whole_builder,
            builder,
            cfg,
            embedding_map=embedding_map,
        )[0]
    except Exception as exc:
        if verbose:
            print(f"[TAB] inference warning for {site_id}/{bids_folder} ses-{session_id}: {exc}")

    if mil_prob is not None and tab_prob is not None:
        probability = alpha * mil_prob + (1.0 - alpha) * tab_prob
        use_threshold = threshold
    elif mil_prob is not None:
        probability = mil_prob
        use_threshold = 0.5
    elif tab_prob is not None:
        probability = tab_prob
        use_threshold = 0.5
    else:
        raise RuntimeError(
            f"Both MIL and tabular inference failed for {site_id}/{bids_folder} ses-{session_id}"
        )

    probability = float(_apply_probability_calibrator(prob_calibrator, np.asarray([probability], dtype=np.float64))[0])
    probability = float(np.clip(probability, 0.0, 1.0))
    binary      = int(probability >= use_threshold)
    return binary, probability


################################################################################
# Optional helpers
################################################################################

def save_model(model_folder, model):
    os.makedirs(model_folder, exist_ok=True)
    joblib.dump(model, os.path.join(model_folder, 'model.sav'), protocol=0)
