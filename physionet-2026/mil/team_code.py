#!/usr/bin/env python
"""
new-team-code.py — PhysioNet 2026 · Cognitive Impairment from PSG
Architecture: Gated-Attention MIL (34-feature bags) + Random Forest tabular head.
"""

################################################################################
# Imports
################################################################################

import hashlib, json, os, random, sys, tempfile, warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings('ignore')

try:
    import joblib
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "No module named 'joblib'. Install with:\n"
        f"  {sys.executable} -m pip install -r requirements.txt"
    ) from e

import numpy as np
import scipy.signal as sp_signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from helper_code import (
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    DEMOGRAPHICS_FILE,
    HEADERS,
    PHYSIOLOGICAL_DATA_SUBFOLDER,
    derive_bipolar_signal,
    find_patients,
    load_age,
    load_bmi,
    load_demographics,
    load_diagnoses,
    load_rename_rules,
    load_sex,
    load_signal_data,
    standardize_channel_names_rename_only,
    get_standardized_race,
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
    num_train_epochs: int   = 80
    batch_size:       int   = 16
    lr:               float = 3e-4
    weight_decay:     float = 1e-3
    patience:         int   = 20
    grad_clip:        float = 1.0
    epoch_dropout:    float = 0.15
    n_cache_workers:  int   = 4

    # Model  — 34 features: A(8)+B(6)+C(8)+D(6)+E(6)
    feature_dim: int = 34
    hidden_dim:  int = 128
    embed_dim:   int = 64
    attn_dim:    int = 32


################################################################################
# Channel priority lists & bipolar rules
################################################################################

_EEG_PRIORITY  = ['c3-m2', 'c4-m1', 'f3-m2', 'f4-m1', 'c3', 'c4', 'f3', 'f4']
_ECG_PRIORITY  = ['ecg', 'ekg', 'ecg-la', 'ecg l', 'ecg i', 'ecg ii']
_SPO2_PRIORITY = ['spo2', 'sao2', 'osat']

_BIPOLAR_RULES = [
    ('c3-m2', 'c3', ['m2']), ('c4-m1', 'c4', ['m1']),
    ('f3-m2', 'f3', ['m2']), ('f4-m1', 'f4', ['m1']),
    ('o1-m2', 'o1', ['m2']), ('o2-m1', 'o2', ['m1']),
    ('e1-m2', 'e1', ['m2']), ('e2-m1', 'e2', ['m1']),
]


################################################################################
# Per-epoch feature extraction — 34 features (8+6+8+6+6)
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
        self.cfg          = cfg
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rename_rules = load_rename_rules(channel_csv)

    # ── cache ──────────────────────────────────────────────────────────────────

    def _cache_path(self, bids_folder: str, session_id: int) -> Path:
        key    = json.dumps({'b': bids_folder, 's': session_id,
                             'N': self.cfg.max_epochs_per_patient,
                             'fd': self.cfg.feature_dim}, sort_keys=True).encode()
        digest = hashlib.md5(key).hexdigest()[:10]
        return self.cache_dir / f"{bids_folder}_ses{session_id}_{digest}.npz"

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

    # ── patient-level pre-filter (THE KEY OPTIMISATION) ───────────────────────

    @staticmethod
    def _prefilter(eeg, ecg, fs_eeg, fs_ecg):
        """Run all bandpass filters + Hilbert ONCE for the whole night recording."""
        pf = dict(delta_env=None, sigma_env=None, sigma_filt=None,
                  sigma_threshold=0.0, ecg_filt=None)

        if eeg is not None and len(eeg) >= int(fs_eeg * 30):
            try:
                eeg_f32 = eeg.astype(np.float32)
                fs = float(fs_eeg)
                b_d, a_d = sp_signal.butter(4, [1.0,  4.0],  btype='bandpass', fs=fs)
                b_s, a_s = sp_signal.butter(4, [11.0, 16.0], btype='bandpass', fs=fs)
                d_filt = sp_signal.filtfilt(b_d, a_d, eeg_f32)
                s_filt = sp_signal.filtfilt(b_s, a_s, eeg_f32)
                pf['delta_env']       = np.abs(sp_signal.hilbert(d_filt)).astype(np.float32)
                pf['sigma_filt']      = s_filt.astype(np.float32)
                pf['sigma_env']       = np.abs(sp_signal.hilbert(s_filt)).astype(np.float32)
                pf['sigma_threshold'] = max(2.0 * float(np.median(pf['sigma_env'])), 1e-12)
            except Exception:
                pass

        if ecg is not None and len(ecg) >= int(fs_ecg * 5):
            try:
                b_e, a_e       = sp_signal.butter(4, [1.0, 40.0], btype='bandpass', fs=float(fs_ecg))
                pf['ecg_filt'] = sp_signal.filtfilt(b_e, a_e, ecg.astype(np.float32))
            except Exception:
                pass

        return pf

    # ── main build ─────────────────────────────────────────────────────────────

    def build_patient(
        self, bids_folder: str, site_id: str, session_id: int
    ) -> Optional[np.ndarray]:
        cache = self._cache_path(bids_folder, session_id)
        if cache.exists():
            return np.load(cache)['features']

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
        eeg_ch  = self._pick(mapped, _EEG_PRIORITY)
        ecg_ch  = self._pick(mapped, _ECG_PRIORITY)
        spo2_ch = self._pick(mapped, _SPO2_PRIORITY)
        eeg     = mapped.get(eeg_ch)  if eeg_ch  else None
        ecg     = mapped.get(ecg_ch)  if ecg_ch  else None
        spo2    = mapped.get(spo2_ch) if spo2_ch else None
        fs_eeg  = mapped_fs.get(eeg_ch,  256.0) if eeg_ch  else 256.0
        fs_ecg  = mapped_fs.get(ecg_ch,  256.0) if ecg_ch  else 256.0
        fs_spo2 = mapped_fs.get(spo2_ch,   1.0) if spo2_ch else   1.0

        # Pre-filter ONCE per patient
        pf = self._prefilter(eeg, ecg, fs_eeg, fs_ecg)

        first_sleep = next((int(i) for i in valid_idx if stages[i] != 5), None)
        total_sleep = float(sum(1 for i in valid_idx if stages[i] != 5))

        prev_hr      = 0.0
        arous_streak = 0
        since_arous  = 60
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

            eeg_ep  = _safe_slice(eeg,  idx, 30, fs_eeg)
            spo2_ep = _safe_slice(spo2, idx, 30, fs_spo2)

            delta_env_ep  = _safe_slice(pf['delta_env'],  idx, 30, fs_eeg)
            sigma_env_ep  = _safe_slice(pf['sigma_env'],  idx, 30, fs_eeg)
            sigma_filt_ep = _safe_slice(pf['sigma_filt'], idx, 30, fs_eeg)
            ecg_filt_ep   = _safe_slice(pf['ecg_filt'],   idx, 30, fs_ecg)

            pn3 = float(prob_n3[idx]) if idx < len(prob_n3) else 0.0
            pw  = float(prob_w[idx])  if idx < len(prob_w)  else 0.0

            fa = compute_eeg_delta_features(eeg_ep, fs_eeg, delta_env_ep=delta_env_ep)
            fb = compute_eeg_spindle_features(eeg_ep, fs_eeg,
                                              sigma_env_ep=sigma_env_ep,
                                              sigma_filt_ep=sigma_filt_ep,
                                              sigma_threshold=pf['sigma_threshold'])
            fc, prev_hr = compute_autonomic_features(
                ecg_filt_ep, fs_ecg, arous_t, prev_hr, arous_streak, since_arous,
                prefiltered=(ecg_filt_ep is not None))
            fd = compute_respiratory_features(spo2_ep, fs_spo2, resp_t, stage)
            fe = compute_context_features(stage, pn3, pw, elapsed, cycle, limb_t)

            epoch_vec = np.concatenate([fa, fb, fc, fd, fe])   # 34
            all_feats.append(epoch_vec)
            all_stages.append(stage)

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
                SEED ^ (hash(bids_folder) % 2**32))

        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        np.savez_compressed(cache, features=features)
        return features


################################################################################
# Dataset & collate
################################################################################

class _PSGDataset(Dataset):
    def __init__(
        self,
        records:    List[Dict],
        builder:    PSGBagBuilder,
        max_epochs: int,
        feat_dim:   int = 34,
    ) -> None:
        self.records    = records
        self.builder    = builder
        self.max_epochs = max_epochs
        self.feat_dim   = feat_dim

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r        = self.records[i]
        features = self.builder.build_patient(r['bids_folder'], r['site_id'], r['session_id'])
        if features is None:
            return None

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
    }


################################################################################
# Gated-Attention MIL model (~25K parameters)
################################################################################

class GatedAttentionMIL(nn.Module):
    def __init__(
        self,
        feature_dim: int = 34,
        hidden_dim:  int = 128,
        embed_dim:   int = 64,
        attn_dim:    int = 32,
    ) -> None:
        super().__init__()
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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features, mask):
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
        return logits, attn


################################################################################
# Tabular feature extraction (16 features: 4 demographic + 12 CAISR)
# BMI and race are excluded — both are site-confounded across hospitals.
################################################################################

def _extract_tabular_features(
    data_folder: str,
    bids_folder: str,
    site_id:     str,
    session_id:  int,
) -> np.ndarray:
    # Demographics (4): age + sex one-hot (Female/Male/Other)
    demo_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    try:
        demo = load_demographics(demo_file, bids_folder, session_id)
        age_val = load_age(demo)
        age = np.array([float(age_val) if age_val is not None else 0.0])
        sex = load_sex(demo)
        sex_vec = np.zeros(3)
        if sex == 'Female':   sex_vec[0] = 1
        elif sex == 'Male':   sex_vec[1] = 1
        else:                 sex_vec[2] = 1
        demo_feats = np.concatenate([age, sex_vec])   # 4
    except Exception:
        demo_feats = np.zeros(4)

    # CAISR summary (12)
    algo_file = os.path.join(
        data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id,
        f"{bids_folder}_ses-{session_id}_caisr_annotations.edf"
    )
    try:
        algo, _ = load_signal_data(algo_file)
        resp_sig    = algo.get('resp_caisr', np.array([]))
        total_hours = len(resp_sig) / 3600.0

        def _event_rate(key):
            if key not in algo or total_hours <= 0:
                return 0.0
            sig = (algo[key].astype(float) > 0).astype(int)
            return float(np.count_nonzero(np.diff(sig, prepend=0) == 1)) / total_hours

        ahi     = _event_rate('resp_caisr')
        arous_i = _event_rate('arousal_caisr')
        limb_i  = _event_rate('limb_caisr')

        stages = algo.get('stage_caisr', np.array([]))
        vs = stages[(stages >= 1) & (stages <= 5)]
        if len(vs) > 0:
            w_pct  = float(np.mean(vs == 5))
            r_pct  = float(np.mean(vs == 4))
            n1_pct = float(np.mean(vs == 3))
            n2_pct = float(np.mean(vs == 2))
            n3_pct = float(np.mean(vs == 1))
            eff    = float(np.mean((vs >= 1) & (vs <= 4)))
        else:
            w_pct = r_pct = n1_pct = n2_pct = n3_pct = eff = 0.0

        prob_w    = float(np.mean(algo.get('caisr_prob_w',    [0])))
        prob_n3   = float(np.mean(algo.get('caisr_prob_n3',   [0])))
        prob_arou = float(np.mean(algo.get('caisr_prob_arous', [0])))

        algo_feats = np.array([ahi, arous_i, limb_i,
                               w_pct, n1_pct, n2_pct, n3_pct, r_pct, eff,
                               prob_w, prob_n3, prob_arou], dtype=np.float32)
    except Exception:
        algo_feats = np.zeros(12)

    return np.concatenate([demo_feats, algo_feats]).astype(np.float32)   # 16


################################################################################
# Training helpers
################################################################################

def _move(batch, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _train_one_epoch(model, loader, optimizer, device, epoch_dropout):
    model.train()
    losses, labels_all, probs_all = [], [], []
    for batch in loader:
        if batch is None:
            continue
        batch  = _move(batch, device)
        feats  = batch['features']
        mask   = batch['mask']
        labels = batch['label']

        if epoch_dropout > 0:
            drop     = (torch.rand_like(mask) < epoch_dropout) & (mask == 1)
            aug_mask = mask.clone()
            aug_mask[drop] = 0.0
            has_real = aug_mask.sum(dim=1) > 0
            aug_mask[~has_real] = mask[~has_real]
        else:
            aug_mask = mask

        logits, _ = model(feats, aug_mask)
        loss      = F.binary_cross_entropy_with_logits(logits, labels)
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
        logits, _ = model(batch['features'], batch['mask'])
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
    demo_file   = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    raw_records = find_patients(demo_file)
    records = []
    for r in raw_records:
        pid = r[HEADERS['bids_folder']]
        try:
            label = load_diagnoses(demo_file, pid)
        except Exception:
            continue
        if label not in (0, 1):
            continue
        records.append({
            'bids_folder': pid,
            'site_id':     str(r[HEADERS['site_id']]),
            'session_id':  int(r[HEADERS['session_id']]),
            'label':       label,
        })
    return records


def _build_cache_parallel(builder, records, cfg, verbose):
    def _worker(r):
        return builder.build_patient(r['bids_folder'], r['site_id'], r['session_id'])

    skipped = 0
    with ThreadPoolExecutor(max_workers=cfg.n_cache_workers) as ex:
        futs = {ex.submit(_worker, r): r for r in records}
        pbar = tqdm(as_completed(futs), total=len(futs), desc='Cache', disable=not verbose)
        for fut in pbar:
            if fut.result() is None:
                skipped += 1
        pbar.close()
    return skipped


def _select_holdout(records: List[Dict]) -> Tuple[str, List[Dict], List[Dict]]:
    """Hold out the LARGEST site for early stopping + alpha calibration.

    Largest site gives the most reliable AUROC estimate, which is what we need
    to choose best_epoch and alpha. Stage 1 trains on the remaining sites (fewer
    patients, but stage 1 model is thrown away — only best_epoch and alpha survive).
    Falls back to a stratified random 20% split if only one site exists.
    """
    site_counts = Counter(r['site_id'] for r in records)
    if len(site_counts) >= 2:
        val_site = max(site_counts, key=site_counts.get)
        tr_recs  = [r for r in records if r['site_id'] != val_site]
        va_recs  = [r for r in records if r['site_id'] == val_site]
        # Require at least 20 training and 30 holdout patients for reliable signal
        if len(va_recs) >= 30 and len(tr_recs) >= 20:
            return val_site, tr_recs, va_recs
    # Fallback: stratified random split
    labels = [r['label'] for r in records]
    try:
        tr_recs, va_recs = train_test_split(
            records, test_size=0.20, random_state=SEED, stratify=labels)
    except Exception:
        split   = int(0.8 * len(records))
        tr_recs = records[:split]; va_recs = records[split:]
    return 'random', tr_recs, va_recs


def _make_loaders(tr_recs, va_recs, builder, cfg):
    tr_ds = _PSGDataset(tr_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim)
    va_ds = _PSGDataset(va_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim)
    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True,  collate_fn=_collate)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=_collate)
    return tr_loader, va_loader


def _new_mil(cfg):
    return GatedAttentionMIL(cfg.feature_dim, cfg.hidden_dim, cfg.embed_dim, cfg.attn_dim)


def _train_mil_stage1(model, tr_recs, va_recs, builder, cfg, device, verbose):
    """Train with early stopping. Returns (best_epoch, best_state, mil_va_probs, va_labels)."""
    tr_loader, va_loader = _make_loaders(tr_recs, va_recs, builder, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.num_train_epochs, eta_min=cfg.lr * 0.01)

    best_auroc = -float('inf')
    best_state = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 1
    patience_ct = 0
    best_va_probs  = []
    best_va_labels = []

    for ep in range(1, cfg.num_train_epochs + 1):
        _train_one_epoch(model, tr_loader, optimizer, device, cfg.epoch_dropout)
        _, va_auroc, va_probs, va_labels = _evaluate(model, va_loader, device)
        scheduler.step()

        if va_auroc > best_auroc:
            best_auroc     = va_auroc
            best_state     = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
            best_epoch     = ep
            patience_ct    = 0
            best_va_probs  = va_probs
            best_va_labels = va_labels
        else:
            patience_ct += 1

        if verbose and (ep == 1 or ep % 10 == 0):
            mark = ' *' if patience_ct == 0 else ''
            print(f'  ep {ep:03d} | va_auroc={va_auroc:.4f} (best={best_auroc:.4f} @ep{best_epoch}){mark}')

        if patience_ct >= cfg.patience:
            if verbose:
                print(f'  Early stop @ ep {ep}. Best val AUROC: {best_auroc:.4f}')
            break

    return best_epoch, best_state, best_va_probs, best_va_labels, best_auroc


def _train_mil_final(model, all_recs, best_epoch, n_stage1, builder, cfg, device, verbose):
    """Retrain on ALL records.

    Stage 2 has N2 > N1 patients, so each epoch covers more data — it converges
    faster than stage 1. Scale epochs by N1/N2 to avoid overfit.
    """
    n2         = max(len(all_recs), 1)
    scale      = max(n_stage1 / n2, 0.5)   # floor at 0.5× so we don't train too briefly
    final_ep   = max(1, int(best_epoch * scale))
    if verbose:
        print(f'  [final] Scaling epochs: {best_epoch} × {scale:.2f} = {final_ep} '
              f'(N1={n_stage1}, N2={n2})')

    all_ds  = _PSGDataset(all_recs, builder, cfg.max_epochs_per_patient, cfg.feature_dim)
    loader  = DataLoader(all_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=final_ep, eta_min=cfg.lr * 0.01)

    for ep in range(1, final_ep + 1):
        tr_loss, tr_auroc = _train_one_epoch(model, loader, optimizer, device, cfg.epoch_dropout)
        scheduler.step()
        if verbose and (ep == 1 or ep % 10 == 0 or ep == final_ep):
            print(f'  [final] ep {ep:03d}/{final_ep} | tr_auroc={tr_auroc:.4f}')


def _train_rf(records, data_folder, verbose):
    """Train Random Forest tabular head. Returns (rf, scaler)."""
    X, y = [], []
    for r in tqdm(records, desc='Tab feats', disable=not verbose):
        try:
            x = _extract_tabular_features(
                data_folder, r['bids_folder'], r['site_id'], r['session_id'])
            X.append(x); y.append(r['label'])
        except Exception:
            pass
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    scaler = StandardScaler().fit(X)
    rf = RandomForestClassifier(
        n_estimators=300, max_features='sqrt', min_samples_leaf=2,
        n_jobs=-1, random_state=SEED)
    rf.fit(scaler.transform(X), y)
    return rf, scaler


def _get_rf_probs(rf, scaler, records, data_folder):
    probs = []
    for r in records:
        try:
            x = _extract_tabular_features(
                data_folder, r['bids_folder'], r['site_id'], r['session_id'])
            p = float(rf.predict_proba(scaler.transform(x.reshape(1, -1)))[0][1])
        except Exception:
            p = 0.5
        probs.append(p)
    return probs


def _calibrate_alpha(
    mil_probs:  List[float],
    tab_probs:  List[float],
    labels:     List[int],
    verbose:    bool,
) -> Tuple[float, float, float]:
    """Grid-search alpha ∈ [0,1] that maximises blended AUROC on held-out patients.
    Returns (best_alpha, mil_auroc, tab_auroc).

    Gate: MIL must clear BOTH an absolute floor (0.62) AND beat the RF on holdout.
    With n=30+ this keeps AUROC variance noise from letting a broken MIL head through.
    """
    mil_auroc = float(roc_auc_score(labels, mil_probs)) if len(set(labels)) > 1 else 0.5
    tab_auroc = float(roc_auc_score(labels, tab_probs)) if len(set(labels)) > 1 else 0.5

    if verbose:
        print(f'  Holdout MIL AUROC: {mil_auroc:.4f} | RF AUROC: {tab_auroc:.4f}')

    # Gate: MIL must beat 0.62 absolute AND beat the RF on holdout
    gate = max(0.62, tab_auroc)
    if mil_auroc < gate:
        if verbose:
            print(f'  MIL below gate ({gate:.3f}) — alpha = 0 (RF only)')
        return 0.0, mil_auroc, tab_auroc

    best_alpha = 0.0
    best_auroc = tab_auroc   # start from pure-RF baseline
    for alpha in np.arange(0.02, 1.01, 0.02):
        blended = [alpha * m + (1.0 - alpha) * t for m, t in zip(mil_probs, tab_probs)]
        try:
            auc = float(roc_auc_score(labels, blended))
            if auc > best_auroc:
                best_auroc = auc
                best_alpha = float(alpha)
        except Exception:
            pass

    if verbose:
        print(f'  Best alpha: {best_alpha:.2f} → blended AUROC: {best_auroc:.4f}')

    return best_alpha, mil_auroc, tab_auroc


def _calibrate_threshold(
    blended_probs: List[float],
    labels:        List[int],
    target_pos_rate: float = 0.10,
    verbose: bool = False,
) -> float:
    """Find threshold that produces ~target_pos_rate positive predictions.
    Hidden test is 5-15% prevalence; 0.5 overpredicts positives badly.
    """
    probs = np.array(blended_probs)
    # Binary-search the threshold that hits target_pos_rate on holdout
    for thresh in np.percentile(probs, np.arange(100, 0, -1)):
        pos_rate = float(np.mean(probs >= thresh))
        if pos_rate <= target_pos_rate:
            if verbose:
                print(f'  Binary threshold: {thresh:.4f} → pos_rate={pos_rate:.3f} '
                      f'(target={target_pos_rate})')
            return float(thresh)
    return 0.5




################################################################################
# Required functions
################################################################################

def train_model(data_folder, model_folder, verbose, csv_path=DEFAULT_CSV_PATH):
    _set_seed(SEED)
    os.makedirs(model_folder, exist_ok=True)

    cfg       = _MILConfig()
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache_dir = os.path.join(model_folder, 'epoch_cache')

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
    if verbose:
        print('[MIL] Building epoch cache...')
    skipped = _build_cache_parallel(builder, records, cfg, verbose)
    valid_records = [r for r in records
                     if builder._cache_path(r['bids_folder'], r['session_id']).exists()]
    if verbose:
        print(f'[MIL] Cache built. Valid: {len(valid_records)} | Skipped: {skipped}')

    if len(valid_records) < 10:
        raise RuntimeError(f'Too few valid records ({len(valid_records)}) to train.')

    # 3 — Site holdout for early stopping + alpha calibration
    val_site, tr_s1, va_s1 = _select_holdout(valid_records)
    if verbose:
        print(f'[MIL] Holdout site: {val_site} | '
              f'train={len(tr_s1)} val={len(va_s1)} '
              f'(CI train={sum(r["label"] for r in tr_s1)} '
              f'val={sum(r["label"] for r in va_s1)})')

    # 4 — Stage 1: train MIL on tr_s1, early-stop on va_s1
    if verbose:
        print(f'[MIL] Stage 1: training with early stopping...')
    mil_s1 = _new_mil(cfg).to(device)
    best_epoch, _, mil_va_probs, va_labels, mil_va_auroc = \
        _train_mil_stage1(mil_s1, tr_s1, va_s1, builder, cfg, device, verbose)

    # 5 — Train RF on tr_s1, get predictions on va_s1
    if verbose:
        print('[TAB] Training Random Forest...')
    rf_final, scaler_final = _train_rf(tr_s1, data_folder, verbose)
    tab_va_probs = _get_rf_probs(rf_final, scaler_final, va_s1, data_folder)

    # 6 — Calibrate alpha on holdout
    if verbose:
        print('[MIL] Calibrating fusion alpha on holdout...')
    alpha, mil_va_auroc, tab_va_auroc = _calibrate_alpha(
        mil_va_probs, tab_va_probs, va_labels, verbose)

    # 7 — Calibrate binary threshold on holdout to match expected ~10% prevalence
    blended_va = [alpha * m + (1.0 - alpha) * t
                  for m, t in zip(mil_va_probs, tab_va_probs)]
    binary_threshold = _calibrate_threshold(blended_va, va_labels, verbose=verbose)

    # 8 — Stage 2: retrain MIL on ALL valid_records (scaled epochs, no early stop)
    # NOTE: RF is NOT retrained — keeping the stage-1 RF preserves the alpha-RF
    # coupling established during calibration. RF gains little from 20% more data,
    # but the coupling drift would invalidate the calibrated alpha.
    if verbose:
        print(f'[MIL] Stage 2: retraining MIL on all {len(valid_records)} patients...')
    mil_final = _new_mil(cfg).to(device)
    _train_mil_final(mil_final, valid_records, best_epoch, len(tr_s1),
                     builder, cfg, device, verbose)

    # 9 — Save
    save_model(model_folder, {
        'mil_state':        {k: v.cpu() for k, v in mil_final.state_dict().items()},
        'mil_config':       asdict(cfg),
        'tab_model':        rf_final,
        'tab_scaler':       scaler_final,
        'alpha':            float(alpha),
        'binary_threshold': float(binary_threshold),
        'mil_va_auroc':     float(mil_va_auroc),
        'tab_va_auroc':     float(tab_va_auroc),
        'best_epoch':       best_epoch,
        'val_site':         val_site,
    })

    if verbose:
        print(f'[MIL] Done. alpha={alpha:.2f} | threshold={binary_threshold:.4f} | '
              f'MIL holdout={mil_va_auroc:.4f} | RF holdout={tab_va_auroc:.4f}')


def load_model(model_folder, verbose):
    return joblib.load(os.path.join(model_folder, 'model.sav'))


def run_model(model, record, data_folder, verbose):
    # Inference objects are cached inside the model dict itself.
    # This avoids id()-based lookup which breaks on deepcopy / GC.
    if '_inference_built' not in model:
        cfg     = _MILConfig(**model['mil_config'])
        device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        mil_net = GatedAttentionMIL(cfg.feature_dim, cfg.hidden_dim,
                                     cfg.embed_dim, cfg.attn_dim)
        mil_net.load_state_dict(model['mil_state'])
        mil_net.to(device).eval()
        # csv_path resolved relative to SCRIPT_DIR — portable across machines
        csv_path  = os.path.join(SCRIPT_DIR, 'channel_table.csv')
        cache_dir = os.path.join(tempfile.gettempdir(), 'mil_epoch_cache')
        os.makedirs(cache_dir, exist_ok=True)
        model['_inference_built'] = True
        model['_cfg']     = cfg
        model['_device']  = device
        model['_mil_net'] = mil_net
        model['_builder'] = PSGBagBuilder(data_folder, cache_dir, csv_path, cfg)

    cfg     = model['_cfg']
    device  = model['_device']
    mil_net = model['_mil_net']
    builder = model['_builder']
    # Update data_folder in case it differs between calls (different test folders)
    builder.data_folder = Path(data_folder)

    bids_folder = str(record[HEADERS['bids_folder']])
    site_id     = str(record[HEADERS['site_id']])
    session_id  = int(record[HEADERS['session_id']])
    alpha     = float(model.get('alpha', 0.0))
    threshold = float(model.get('binary_threshold', 0.5))

    # MIL probability
    mil_prob = 0.5
    try:
        features = builder.build_patient(bids_folder, site_id, session_id)
        if features is not None and len(features) >= cfg.min_valid_epochs:
            n      = len(features)
            padded = np.zeros((cfg.max_epochs_per_patient, cfg.feature_dim), dtype=np.float32)
            mask   = np.zeros(cfg.max_epochs_per_patient, dtype=np.float32)
            limit  = min(n, cfg.max_epochs_per_patient)
            padded[:limit] = features[:limit]
            mask[:limit]   = 1.0
            feat_t = torch.from_numpy(padded).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = mil_net(feat_t, mask_t)
                mil_prob  = float(torch.sigmoid(logits).cpu().item())
    except Exception:
        pass

    # Tabular probability
    tab_prob = 0.5
    try:
        x        = _extract_tabular_features(data_folder, bids_folder, site_id, session_id)
        x_sc     = model['tab_scaler'].transform(x.reshape(1, -1))
        tab_prob = float(model['tab_model'].predict_proba(x_sc)[0][1])
    except Exception:
        pass

    # Fusion + calibrated binary threshold
    probability = alpha * mil_prob + (1.0 - alpha) * tab_prob
    binary      = int(probability >= threshold)
    return binary, probability


################################################################################
# Optional helpers
################################################################################

def save_model(model_folder, model):
    os.makedirs(model_folder, exist_ok=True)
    joblib.dump(model, os.path.join(model_folder, 'model.sav'), protocol=0)
