"""Transcribe an isolated drum stem (.wav/.mp3) to a MuseScore 3 single-voice .musicxml draft."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import time
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
from beat_this.inference import File2Beats
from scipy.signal import butter, sosfiltfilt
from adtof_pytorch import (
    FRAME_RNN_THRESHOLDS,
    LABELS_5,
    PeakPicker,
    transcribe_to_midi,
)

# ADTOF MIDI label -> base drum class
ADTOF_LABEL_MAP = {
    35: "kick",
    38: "snare",
    42: "hihat",
    47: "tom",
    49: "cymbal",
}

# Exact MuseScore 3.6.2 drumset mapping extracted from In the Meantime.mxl
# Order controls vertical chord stacking order (bottom to top)
DRUM_ORDER = ["kick", "tom", "snare", "ride", "closed_hh", "open_hh", "crash"]
MUSESCORE_MAP = {
    "kick": {"id": "P1-I37", "step": "F", "octave": "4", "notehead": None, "open_mark": False},
    "snare": {"id": "P1-I39", "step": "C", "octave": "5", "notehead": None, "open_mark": False},
    "tom": {"id": "P1-I48", "step": "E", "octave": "5", "notehead": None, "open_mark": False},
    "ride": {"id": "P1-I52", "step": "F", "octave": "5", "notehead": "x", "open_mark": False},
    "closed_hh": {"id": "P1-I43", "step": "G", "octave": "5", "notehead": "x", "open_mark": False},
    "open_hh": {"id": "P1-I47", "step": "G", "octave": "5", "notehead": "x", "open_mark": True},
    "crash": {"id": "P1-I50", "step": "A", "octave": "5", "notehead": "x", "open_mark": False},
}

# MuseScore 3 note color for borderline / prior-inferred strikes (burnt orange)
LOW_CONF_COLOR = "#D95F02"
LOW_CONF_MARGIN = 0.08  # activation margin above ADTOF threshold


@dataclass
class DrumStrike:
    time: float
    drum: str
    confidence: float  # activation height above threshold (0..1)


@dataclass
class MeasureData:
    number: int
    # 16 sixteenth-note slots (0..15), each mapping drum_name -> confidence margin
    slots: list[dict[str, float]] = field(default_factory=lambda: [{} for _ in range(16)])
    # Per-beat subdivision grid: 'straight' (4 slots), 'triplet_8' (3 slots), or 'triplet_16' (6 slots)
    beat_modes: list[str] = field(default_factory=lambda: ["straight", "straight", "straight", "straight"])
    # Optional triplet slots for beats where beat_modes[b] != 'straight'
    triplet_beats: list[list[dict[str, float]] | None] = field(default_factory=lambda: [None, None, None, None])
    beat_times: list[float | None] = field(default_factory=lambda: [None, None, None, None])
    timing_errors: list[float] = field(default_factory=list)
    flag: str | None = None
    is_loose_hh: bool = False
    loose_hh_label: bool = False  # True only on the first bar of a Loose HH run
    section_label: str | None = None
    double_barline_right: bool = False
    pickup_beats: int | None = None  # If set (1..3), emit as an implicit pickup bar (Bar 0)

    @property
    def is_empty(self) -> bool:
        return all(len(s) == 0 for s in self.slots) and all(tb is None for tb in self.triplet_beats)


def parse_moises_filename(audio_path: Path) -> tuple[str, float | None]:
    """Extract a clean song title and optional BPM hint from a Moises stem filename."""
    stem = audio_path.stem
    bpm_match = re.search(r"(\d+(?:\.\d+)?)\s*bpm", stem, flags=re.IGNORECASE)
    bpm_hint = float(bpm_match.group(1)) if bpm_match else None

    title = re.split(r"-Drums\b", stem, maxsplit=1, flags=re.IGNORECASE)[0].strip(" -_")
    if not title:
        title = stem
    return title, bpm_hint


def detect_drums(audio_path: Path) -> tuple[list[DrumStrike], np.ndarray]:
    """Run ADTOF-pytorch and return cleaned DrumStrike events + raw frame probabilities (100 fps)."""
    activations = transcribe_to_midi(
        audio_path,
        Path("output/_unused.mid"),
        return_activations=True,
        device="cpu",
    )  # shape: [1, n_frames, 5]
    probs = activations[0]

    picker = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=100)
    peaks = picker.pick(activations, labels=LABELS_5, label_offset=0)[0]

    strikes: list[DrumStrike] = []
    for class_idx, (midi_label, thresh) in enumerate(zip(LABELS_5, FRAME_RNN_THRESHOLDS)):
        drum = ADTOF_LABEL_MAP[midi_label]
        for t in peaks.get(midi_label, []):
            frame = min(int(round(float(t) * 100)), probs.shape[0] - 1)
            peak_prob = float(probs[frame, class_idx])
            strikes.append(DrumStrike(time=float(t), drum=drum, confidence=peak_prob - float(thresh)))

    strikes.sort(key=lambda s: s.time)

    # Suppress phantom hi-hat triggers that co-occur with a crash/cymbal within 25ms
    cymbal_times = [s.time for s in strikes if s.drum == "cymbal"]
    cleaned: list[DrumStrike] = []
    for s in strikes:
        if s.drum == "hihat" and any(abs(s.time - ct) <= 0.025 for ct in cymbal_times):
            continue
        cleaned.append(s)

    return cleaned, probs


def classify_hihat_open_closed(audio_path: Path, strikes: list[DrumStrike]) -> list[DrumStrike]:
    """Split 'hihat' strikes into 'closed_hh' vs 'open_hh' via adaptive high-freq sustain ratio."""
    hh_indices = [i for i, s in enumerate(strikes) if s.drum == "hihat"]
    if not hh_indices:
        return strikes

    y, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    sos = butter(4, [5500, 15000], btype="bandpass", fs=sr, output="sos")
    y_hf = sosfiltfilt(sos, y)

    hh_times = [strikes[i].time for i in hh_indices]
    ratios: dict[int, float] = {}

    for pos, strike_idx in enumerate(hh_indices):
        t = strikes[strike_idx].time
        t_next = hh_times[pos + 1] if pos + 1 < len(hh_times) else t + 0.5
        a0, a1 = int(t * sr), int((t + 0.045) * sr)
        s0, s1 = int((t + 0.065) * sr), int(min(t + 0.200, t_next - 0.015) * sr)
        if s1 <= s0 + 100 or a1 >= len(y_hf) or a0 < 0:
            ratios[strike_idx] = 0.0
            continue
        e_att = float(np.sqrt(np.mean(y_hf[a0:a1] ** 2)) + 1e-8)
        e_sus = float(np.sqrt(np.mean(y_hf[s0:s1] ** 2)) + 1e-8)
        ratios[strike_idx] = e_sus / e_att

    valid_ratios = [r for r in ratios.values() if r > 0]
    med_ratio = float(np.median(valid_ratios)) if valid_ratios else 0.30
    open_thresh = max(0.50, med_ratio * 1.65)

    for strike_idx in hh_indices:
        strikes[strike_idx].drum = "open_hh" if ratios[strike_idx] > open_thresh else "closed_hh"

    return strikes


def classify_crash_vs_ride(strikes: list[DrumStrike], median_ibi: float) -> list[DrumStrike]:
    """Split 'cymbal' strikes into 'ride' (steady ostinato) vs 'crash' (isolated accents)."""
    cym_indices = [i for i, s in enumerate(strikes) if s.drum == "cymbal"]
    if not cym_indices:
        return strikes

    cym_times = np.array([strikes[i].time for i in cym_indices])
    window = 2.2 * median_ibi

    for pos, strike_idx in enumerate(cym_indices):
        t = cym_times[pos]
        neighbors = int(np.sum((np.abs(cym_times - t) <= window) & (np.abs(cym_times - t) > 0.03)))
        strikes[strike_idx].drum = "ride" if neighbors >= 2 else "crash"

    return strikes


def _maybe_double_time_beats(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    strikes: list[DrumStrike],
    force_double: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Double a half-time beat grid when tempo < 95 BPM and snares land predominantly on offbeats (&)."""
    if len(beat_times) < 8:
        return beat_times, downbeat_times, False

    median_ibi = float(np.median(np.diff(beat_times)))
    tempo_val = 60.0 / median_ibi

    should_double = force_double
    if not should_double and tempo_val < 95.0:
        onbeat_snares = 0
        offbeat_snares = 0
        for s in strikes:
            if s.drum != "snare":
                continue
            k = int(np.searchsorted(beat_times, s.time, side="right")) - 1
            if 0 <= k < len(beat_times) - 1:
                dur = beat_times[k + 1] - beat_times[k]
                if dur <= 0:
                    continue
                frac = (s.time - beat_times[k]) / dur
                if frac <= 0.16 or frac >= 0.84:
                    onbeat_snares += 1
                elif 0.34 <= frac <= 0.66:
                    offbeat_snares += 1
        if offbeat_snares >= 12 and offbeat_snares >= 1.5 * max(onbeat_snares, 1):
            should_double = True

    if not should_double:
        return beat_times, downbeat_times, False

    # Interpolate exact midpoints between every consecutive beat pair
    mids = 0.5 * (beat_times[:-1] + beat_times[1:])
    doubled = np.empty(len(beat_times) + len(mids), dtype=float)
    doubled[0::2] = beat_times
    doubled[1::2] = mids
    return doubled, downbeat_times, True


def track_beats(
    audio_path: Path,
    strikes: list[DrumStrike],
    bpm_hint: float | None = None,
    use_beat_this: bool = True,
    double_time: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """Track dynamic beats and downbeats (Beat This! for full mixes; librosa fallback for drum-only stems)."""
    if use_beat_this:
        f2b = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
        beat_times, downbeat_times = f2b(str(audio_path))
        beat_times = np.asarray(beat_times, dtype=float)
        downbeat_times = np.asarray(downbeat_times, dtype=float)
    else:
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr,
            start_bpm=bpm_hint or 90.0,
        )
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        downbeat_times = np.array([], dtype=float)

    # Remove tiny systematic lag by aligning to nearby Kick/Snare transients
    anchor_times = np.array([s.time for s in strikes if s.drum in ("kick", "snare")])
    if len(anchor_times) > 0 and len(beat_times) > 0:
        offsets = []
        for bt in beat_times:
            idx = int(np.argmin(np.abs(anchor_times - bt)))
            diff = anchor_times[idx] - bt
            if abs(diff) <= 0.08:
                offsets.append(diff)
        if offsets:
            shift = float(np.median(offsets))
            beat_times = beat_times + shift
            if len(downbeat_times) > 0:
                downbeat_times = downbeat_times + shift

    beat_times, downbeat_times, was_doubled = _maybe_double_time_beats(
        beat_times, downbeat_times, strikes, force_double=double_time
    )

    tempo_val = 60.0 / float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else (bpm_hint or 120.0)
    return tempo_val, beat_times, downbeat_times, was_doubled


def find_downbeat_phase(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    strikes: list[DrumStrike],
    from_full_mix: bool = False,
) -> int:
    """Choose beat phase (0..3) using Beat This! downbeats (primary) + backbeat tiebreaker."""
    if len(beat_times) < 8:
        return 0

    # Primary signal: vote from Beat This! neural downbeat predictions
    db_votes = np.zeros(4, dtype=float)
    for db in downbeat_times:
        idx = int(np.argmin(np.abs(beat_times - db)))
        if abs(beat_times[idx] - db) <= 0.08:
            db_votes[idx % 4] += 1.0

    # If Beat This! has a clear downbeat consensus (>= 50% of all downbeats on one phase), trust it!
    if db_votes.sum() >= 4 and (db_votes.max() / db_votes.sum()) >= 0.50:
        return int(np.argmax(db_votes))

    # Fallback: rock/funk backbeat scoring (Snare on 2 & 4, Crash/Kick on 1)
    scores = np.zeros(4, dtype=float)
    beat_drums: list[set[str]] = [set() for _ in range(len(beat_times))]
    for s in strikes:
        idx = int(np.argmin(np.abs(beat_times - s.time)))
        if abs(beat_times[idx] - s.time) <= 0.09:
            beat_drums[idx].add(s.drum)

    for phase in range(4):
        score = 0.0
        for i, drums in enumerate(beat_drums):
            pos = (i - phase) % 4
            if pos == 0:
                if "crash" in drums or "cymbal" in drums:
                    score += 3.0
                if "kick" in drums:
                    score += 1.5
                if "snare" in drums:
                    score -= 1.0
            elif pos in (1, 3):
                if "snare" in drums:
                    score += 2.0
            elif pos == 2:
                if "kick" in drums:
                    score += 0.8
        scores[phase] = score

    return int(np.argmax(scores))


def quantize_to_measures(
    beat_times: np.ndarray,
    strikes: list[DrumStrike],
    downbeat_phase: int,
    from_full_mix: bool = False,
    allow_pickup: bool = False,
) -> list[MeasureData]:
    """Quantize strikes onto a 16th-note grid per 4/4 measure and flag off-grid bars."""
    aligned_beats = beat_times[downbeat_phase:]
    median_ibi = float(np.median(np.diff(aligned_beats)))

    # Post-break phase self-consistency safety net (critical when running drum-only without --mix):
    if not from_full_mix and len(aligned_beats) >= 24:
        aligned_beats = _fix_post_break_phase(aligned_beats, strikes)

    beat_edges = np.append(aligned_beats, aligned_beats[-1] + median_ibi)

    measures: list[MeasureData] = []
    if from_full_mix:
        # With Beat This! neural downbeats on the full mix, downbeat_phase > 0 is a genuine pickup!
        if downbeat_phase > 0:
            measures.append(MeasureData(number=0, pickup_beats=downbeat_phase))
        leading_bars = 0
        bar_offset = len(measures)
    else:
        first_downbeat = float(aligned_beats[0])
        leading_bars = int(round(first_downbeat / (4.0 * median_ibi)))
        measures.extend(MeasureData(number=i + 1) for i in range(leading_bars))
        bar_offset = leading_bars

    n_played_bars = (len(aligned_beats) + 3) // 4
    for b in range(n_played_bars):
        m = MeasureData(number=leading_bars + b + 1)
        for beat_in_bar in range(4):
            bi = b * 4 + beat_in_bar
            if bi < len(aligned_beats):
                m.beat_times[beat_in_bar] = float(aligned_beats[bi])
        measures.append(m)

    # Group strikes by beat first so we can run per-beat straight-16th vs. triplet model selection
    beat_strikes: list[list[tuple[float, DrumStrike]]] = [[] for _ in range(len(aligned_beats))]
    for s in strikes:
        beat_idx = int(np.searchsorted(beat_edges, s.time, side="right")) - 1
        if beat_idx < 0:
            if aligned_beats[0] - s.time <= 0.12:
                beat_idx = 0
                frac = 0.0
            else:
                continue
        elif beat_idx >= len(aligned_beats):
            continue
        else:
            b_start = beat_edges[beat_idx]
            b_end = beat_edges[beat_idx + 1]
            frac = (s.time - b_start) / max(b_end - b_start, 1e-6)
            if frac > 0.93 and beat_idx + 1 < len(aligned_beats):
                beat_idx += 1
                frac = 0.0
            else:
                frac = max(0.0, min(frac, 0.999))
        beat_strikes[beat_idx].append((frac, s))

    # Pass 1: Score every beat independently (strict straight-16th prior)
    beat_info: dict[tuple[int, int], tuple[list[tuple[float, DrumStrike]], int, float, float, float]] = {}
    for beat_idx, items in enumerate(beat_strikes):
        if not items:
            continue
        bar_idx = bar_offset + (beat_idx // 4)
        beat_in_bar = beat_idx % 4
        if bar_idx >= len(measures):
            continue
        m = measures[bar_idx]

        sorted_fracs = sorted(f for f, _ in items)
        onsets = [sorted_fracs[0]]
        for f in sorted_fracs[1:]:
            if f - onsets[-1] > 0.045:
                onsets.append(f)
            else:
                onsets[-1] = 0.5 * (onsets[-1] + f)

        mode = "straight"
        err_s = err_t8 = err_t16 = 0.0
        if len(onsets) >= 3:
            arr = np.array(onsets)
            err_s = float(np.sqrt(np.mean((arr - np.round(arr * 4.0) / 4.0) ** 2)))
            err_t8 = float(np.sqrt(np.mean((arr - np.round(arr * 3.0) / 3.0) ** 2)))
            err_t16 = float(np.sqrt(np.mean((arr - np.round(arr * 6.0) / 6.0) ** 2)))

            if len(onsets) == 3 and err_s > 0.055 and err_t8 < 0.055 and err_t8 < 0.55 * err_s:
                slots_t8 = {int(round(f * 3.0)) for f in arr}
                if slots_t8 & {1, 2}:
                    mode = "triplet_8"
            elif len(onsets) >= 4 and err_s > 0.050 and err_t16 < 0.045 and err_t16 < 0.55 * err_s:
                mode = "triplet_16"

        m.beat_modes[beat_in_bar] = mode
        beat_info[(bar_idx, beat_in_bar)] = (items, len(onsets), err_s, err_t8, err_t16)

    # Pass 2: Adjacent-beat triplet continuity (relax margin to 0.90x next to a confident triplet beat,
    # while never overriding a beat that genuinely fits straight 16ths better)
    for bar_idx, m in enumerate(measures):
        if all(bm == "straight" for bm in m.beat_modes):
            continue
        for _ in range(2):
            for b in range(4):
                if m.beat_modes[b] != "straight" or (bar_idx, b) not in beat_info:
                    continue
                neighbors = [m.beat_modes[nb] for nb in (b - 1, b + 1) if 0 <= nb < 4 and m.beat_modes[nb] != "straight"]
                if not neighbors:
                    continue
                target_mode = neighbors[0]
                _, n_onsets, err_s, err_t8, err_t16 = beat_info[(bar_idx, b)]
                if target_mode == "triplet_8" and n_onsets == 3 and err_t8 < 0.080 and err_t8 < 0.90 * err_s:
                    m.beat_modes[b] = "triplet_8"
                elif target_mode == "triplet_16" and n_onsets >= 4 and err_t16 < 0.075 and err_t16 < 0.90 * err_s:
                    m.beat_modes[b] = "triplet_16"

    # Populate straight 16th slots + chosen triplet slots and compute timing residuals
    for (bar_idx, beat_in_bar), (items, _, _, _, _) in beat_info.items():
        m = measures[bar_idx]
        mode = m.beat_modes[beat_in_bar]

        for frac, s in items:
            slot_16 = min(int(round(frac * 4.0)), 3)
            slot_in_bar = beat_in_bar * 4 + slot_16
            if s.confidence > m.slots[slot_in_bar].get(s.drum, -1.0):
                m.slots[slot_in_bar][s.drum] = s.confidence

        if mode == "straight":
            for frac, _ in items:
                slot_float = frac * 4.0
                m.timing_errors.append(abs(slot_float - round(slot_float)))
        else:
            n_sub = 3 if mode == "triplet_8" else 6
            t_slots: list[dict[str, float]] = [{} for _ in range(n_sub)]
            for frac, s in items:
                slot_float = frac * n_sub
                sub_i = min(int(round(slot_float)), n_sub - 1)
                if s.confidence > t_slots[sub_i].get(s.drum, -1.0):
                    t_slots[sub_i][s.drum] = s.confidence
                m.timing_errors.append(abs(slot_float - round(slot_float)))
            m.triplet_beats[beat_in_bar] = t_slots

    for m in measures:
        if not m.timing_errors:
            continue
        off_grid = sum(1 for e in m.timing_errors if e > 0.25)
        mean_err = float(np.mean(m.timing_errors))
        if off_grid >= 2 or mean_err > 0.19:
            m.flag = "[CHECK RHYTHM]"

    return measures


def _fix_post_break_phase(aligned_beats: np.ndarray, strikes: list[DrumStrike]) -> np.ndarray:
    """Re-align beat phase after any >= 8-beat drum silence using the song's pre-break Kick/Snare profile."""
    n_beats = len(aligned_beats)
    beat_has_drum = np.zeros(n_beats, dtype=bool)
    beat_kick = np.zeros(n_beats, dtype=float)
    beat_snare = np.zeros(n_beats, dtype=float)

    for s in strikes:
        idx = int(np.argmin(np.abs(aligned_beats - s.time)))
        if abs(aligned_beats[idx] - s.time) <= 0.09:
            beat_has_drum[idx] = True
            if s.drum == "kick":
                beat_kick[idx] += 1.0
            elif s.drum == "snare":
                beat_snare[idx] += 1.0

    # Find silent runs of >= 8 beats that happen after at least 16 beats of drums
    first_active = int(np.argmax(beat_has_drum))
    i = first_active + 16
    beats = aligned_beats.copy()

    while i < n_beats - 16:
        if not beat_has_drum[i]:
            j = i
            while j < n_beats and not beat_has_drum[j]:
                j += 1
            if j - i >= 8 and j < n_beats - 12:
                # Build pre-break Kick/Snare phase profile (normalized 4-beat vectors)
                pre_k = np.array([beat_kick[first_active:i][p::4].sum() for p in range(4)])
                pre_s = np.array([beat_snare[first_active:i][p::4].sum() for p in range(4)])
                # Build post-break profile (next 32 beats or until next break)
                post_end = min(n_beats, j + 48)
                post_k = np.array([beat_kick[j:post_end][(p - (j % 4)) % 4 :: 4].sum() for p in range(4)])
                post_s = np.array([beat_snare[j:post_end][(p - (j % 4)) % 4 :: 4].sum() for p in range(4)])

                if pre_s.sum() >= 6 and post_s.sum() >= 4:
                    pre_vec = np.concatenate([pre_k / (pre_k.sum() + 1e-6), 1.5 * pre_s / (pre_s.sum() + 1e-6)])
                    post_vec = np.concatenate([post_k / (post_k.sum() + 1e-6), 1.5 * post_s / (post_s.sum() + 1e-6)])
                    scores = [
                        float(np.dot(pre_vec, np.concatenate([np.roll(post_vec[:4], -sh), np.roll(post_vec[4:], -sh)])))
                        for sh in range(4)
                    ]
                    best_shift = int(np.argmax(scores))
                    if best_shift != 0 and scores[best_shift] > scores[0] + 0.25:
                        # Drop best_shift silent beats from inside the break so post-break snaps back into phase
                        drop_start = i
                        drop_end = i + best_shift
                        beats = np.concatenate([beats[:drop_start], beats[drop_end:]])
                        beat_has_drum = np.concatenate([beat_has_drum[:drop_start], beat_has_drum[drop_end:]])
                        beat_kick = np.concatenate([beat_kick[:drop_start], beat_kick[drop_end:]])
                        beat_snare = np.concatenate([beat_snare[:drop_start], beat_snare[drop_end:]])
                        n_beats = len(beats)
                        j -= best_shift
            i = j + 16
        else:
            i += 1

    return beats


def apply_ostinato_prior(measures: list[MeasureData], probs: np.ndarray) -> tuple[int, int]:
    """Recover missed right-hand hits using evidence-gated quarter-note and 8th-note ostinato priors (orange)."""
    cym_hh = {"closed_hh", "open_hh", "ride", "crash"}
    q_filled = 0
    e_filled = 0
    hh_idx = list(LABELS_5).index(42)
    cym_idx = list(LABELS_5).index(49)

    def _dominant_rh(bar_list: list[MeasureData]) -> str:
        counts: dict[str, int] = {}
        for bar in bar_list:
            for slot in bar.slots:
                for d in slot:
                    if d in ("closed_hh", "open_hh", "ride"):
                        counts[d] = counts.get(d, 0) + 1
        return max(counts, key=counts.get) if counts else "closed_hh"

    # 1. Quarter-note ostinato prior: fill isolated empty quarter-rest beat when 3/4 beats have HH/cymbal
    for m in measures:
        if m.is_empty or m.pickup_beats is not None:
            continue
        beat_has_cym = [bool(set(m.slots[b * 4].keys()) & cym_hh) for b in range(4)]
        if sum(beat_has_cym) != 3:
            continue

        missing_b = beat_has_cym.index(False)
        if any(m.slots[missing_b * 4 + sub] for sub in range(4)):
            continue

        bt = m.beat_times[missing_b]
        if bt is None:
            continue

        f0 = max(0, int(round((bt - 0.04) * 100)))
        f1 = min(probs.shape[0], int(round((bt + 0.04) * 100)) + 1)
        if f1 <= f0:
            continue
        weak_prob = float(max(np.max(probs[f0:f1, hh_idx]), np.max(probs[f0:f1, cym_idx])))
        prev_had_wash = missing_b > 0 and bool(
            set(m.slots[(missing_b - 1) * 4].keys()) & {"crash", "open_hh"}
        )

        if weak_prob >= 0.04 or prev_had_wash:
            m.slots[missing_b * 4][_dominant_rh([m])] = 0.01
            q_filled += 1

    # 2. Evidence-gated 8th-note right-hand continuity prior:
    # When a bar sits inside an active 8th-note HH/ride groove, lower the ADTOF threshold (0.22 -> 0.06)
    # on missing 8th-note slots (skipping 1& after a Beat-1 crash, which drummers commonly let ring).
    eighth_counts = [
        sum(1 for s in range(0, 16, 2) if set(m.slots[s].keys()) & cym_hh)
        for m in measures
    ]
    for idx, m in enumerate(measures):
        if m.is_empty or m.pickup_beats is not None:
            continue
        # Skip tom-heavy bars / fills
        if sum(1 for s in m.slots if "tom" in s) >= 3:
            continue
        # Require at least 4 eighth-note RH hits in this bar AND an active 8th-note groove (>=6/8) nearby
        nbr_max = max(
            eighth_counts[j]
            for j in range(max(0, idx - 2), min(len(measures), idx + 3))
        )
        if eighth_counts[idx] < 4 or nbr_max < 6:
            continue

        local_bars = [measures[j] for j in range(max(0, idx - 1), min(len(measures), idx + 2)) if not measures[j].is_empty]
        fill_drum = _dominant_rh(local_bars)

        for b in range(4):
            if m.beat_modes[b] != "straight":
                continue
            bt = m.beat_times[b]
            if bt is None:
                continue
            # Estimate beat duration from next beat (or previous beat)
            if b < 3 and m.beat_times[b + 1] is not None:
                ibi = m.beat_times[b + 1] - bt
            elif b > 0 and m.beat_times[b - 1] is not None:
                ibi = bt - m.beat_times[b - 1]
            else:
                continue

            for sub in (0, 2):  # downbeat and '&' of the beat
                slot_i = b * 4 + sub
                if set(m.slots[slot_i].keys()) & cym_hh:
                    continue
                # Respect Beat-1 crash ringing through 1&
                if slot_i == 2 and "crash" in m.slots[0]:
                    continue
                t_slot = bt + (sub / 4.0) * ibi
                f0 = max(0, int(round((t_slot - 0.035) * 100)))
                f1 = min(probs.shape[0], int(round((t_slot + 0.035) * 100)) + 1)
                if f1 <= f0:
                    continue
                weak_prob = float(max(np.max(probs[f0:f1, hh_idx]), np.max(probs[f0:f1, cym_idx])))
                if weak_prob >= 0.06:
                    m.slots[slot_i][fill_drum] = 0.01
                    e_filled += 1

    return q_filled, e_filled


def mark_loose_hihat_runs(measures: list[MeasureData]) -> None:
    """Replace per-note 'o' spam with a clean 'Loose HH' label when a bar has 4+ open hi-hats."""
    prev_loose = False
    for m in measures:
        n_open = sum(1 for s in m.slots if "open_hh" in s)
        if n_open >= 4:
            m.is_loose_hh = True
            if not prev_loose:
                m.loose_hh_label = True
            prev_loose = True
        else:
            prev_loose = False


def _measure_texture(m: MeasureData) -> np.ndarray:
    """6-dim groove texture vector per bar for section boundary detection."""
    if m.is_empty:
        return np.zeros(6, dtype=float)
    n_closed = sum(1 for s in m.slots if "closed_hh" in s) / 16.0
    n_open = sum(1 for s in m.slots if "open_hh" in s) / 16.0
    n_ride = sum(1 for s in m.slots if "ride" in s) / 16.0
    n_tom = sum(1 for s in m.slots if "tom" in s) / 16.0
    n_kick = sum(1 for s in m.slots if "kick" in s) / 16.0
    n_snare = sum(1 for s in m.slots if "snare" in s) / 16.0
    # Weight the primary timekeeping voice (HH, Open HH, Ride, Tom) highest
    return np.array([n_closed * 1.4, n_open * 1.4, n_ride * 1.6, n_tom * 1.5, n_kick * 0.6, n_snare * 0.6])


def _measure_positional_drums(m: MeasureData) -> np.ndarray:
    """36-dim positional drum vector: 16-slot Kick + 16-slot Snare + 4-dim cymbal/HH/tom texture."""
    vec = np.zeros(36, dtype=float)
    if m.is_empty:
        return vec
    for s_idx, slot in enumerate(m.slots):
        if "kick" in slot:
            vec[s_idx] = 1.0
        if "snare" in slot:
            vec[16 + s_idx] = 1.6  # backbeat placement shifts (e.g. Beat 4 -> & of 3) change feel strongly
    vec[32] = sum(1 for s in m.slots if "closed_hh" in s) / 8.0 * 1.1
    vec[33] = sum(1 for s in m.slots if "open_hh" in s) / 8.0 * 1.4
    vec[34] = sum(1 for s in m.slots if "ride" in s) / 8.0 * 1.5
    vec[35] = sum(1 for s in m.slots if "tom" in s) / 8.0 * 1.2
    return vec


def _cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 and nb < 1e-6:
        return 0.0
    if na < 1e-6 or nb < 1e-6:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def _extract_mix_bar_features(
    mix_path: Path, measures: list[MeasureData]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-bar harmonic chroma (12-dim) and z-scored timbre+loudness (13-dim) from full mix."""
    y, sr = librosa.load(str(mix_path), sr=22050, mono=True)
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)[1:]  # skip c0
    rms_db = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=hop)[0] + 1e-6, ref=np.max)

    n = len(measures)
    bar_chroma = np.zeros((n, 12), dtype=float)
    bar_timbre = np.zeros((n, 13), dtype=float)

    bar_starts = [next((t for t in m.beat_times if t is not None), None) for m in measures]
    valid_durs = [
        bar_starts[i + 1] - bar_starts[i]
        for i in range(n - 1)
        if bar_starts[i] is not None and bar_starts[i + 1] is not None
    ]
    med_bar_dur = float(np.median(valid_durs)) if valid_durs else 2.0
    total_frames = chroma.shape[1]

    for i in range(n):
        t0 = bar_starts[i]
        if t0 is None:
            continue
        t1 = bar_starts[i + 1] if (i + 1 < n and bar_starts[i + 1] is not None) else (t0 + med_bar_dur)
        f0 = max(0, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop)))
        f1 = min(total_frames, int(librosa.time_to_frames(t1, sr=sr, hop_length=hop)))
        if f1 <= f0:
            continue
        c_vec = np.mean(chroma[:, f0:f1], axis=1)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-6:
            bar_chroma[i] = c_vec / c_norm
        bar_timbre[i, :12] = np.mean(mfcc[:, f0:f1], axis=1)
        bar_timbre[i, 12] = float(np.mean(rms_db[f0:f1]))

    std = np.std(bar_timbre, axis=0) + 1e-6
    bar_timbre = (bar_timbre - np.mean(bar_timbre, axis=0)) / std
    bar_timbre[:, 12] *= 1.4  # emphasize dynamic loudness shifts (quiet verse -> loud chorus)
    return bar_chroma, bar_timbre


def detect_sections(
    measures: list[MeasureData], mix_path: Path | None = None
) -> list[tuple[int, int, str]]:
    """Detect section boundaries, add double barlines + Section A/B/C labels.

    When `mix_path` is available, combines positional Kick/Snare/cymbal groove vectors
    with full-mix timbre/loudness and harmonic chroma novelty so transitions like
    Verse -> Chorus (where snare placement or guitar dynamics shift) are caught.
    """
    n = len(measures)
    if n < 8:
        return []

    first_played = next((i for i, m in enumerate(measures) if not m.is_empty), 0)
    tex_feats = np.stack([_measure_texture(m) for m in measures])  # [n, 6]

    if mix_path is not None:
        pos_feats = np.stack([_measure_positional_drums(m) for m in measures])  # [n, 36]
        bar_chroma, bar_timbre = _extract_mix_bar_features(mix_path, measures)

        novelty = np.zeros(n, dtype=float)
        win = 4
        for i in range(first_played + 1, n - 3):
            is_rest_edge = measures[i - 1].is_empty != measures[i].is_empty
            if i < first_played + 3 and not is_rest_edge:
                continue
            a0 = max(first_played, i - win)
            b1 = min(n, i + win)

            # Compare 4-bar windows; taking min with pre-fill window [a0:i-1] avoids 1-bar fill false alarms
            d_before_full = np.mean(pos_feats[a0:i], axis=0)
            d_before_nofill = np.mean(pos_feats[a0 : max(a0 + 1, i - 1)], axis=0)
            d_after = np.mean(pos_feats[i:b1], axis=0)
            d_drum = min(_cosine_dist(d_before_full, d_after), _cosine_dist(d_before_nofill, d_after))

            c_before = np.mean(bar_chroma[a0:i], axis=0)
            c_after = np.mean(bar_chroma[i:b1], axis=0)
            d_chroma = _cosine_dist(c_before, c_after)

            t_before = np.mean(bar_timbre[a0:i], axis=0)
            t_after = np.mean(bar_timbre[i:b1], axis=0)
            d_timbre = float(np.linalg.norm(t_after - t_before)) / 4.5

            d_struct = 0.0
            if "crash" in measures[i].slots[0]:
                d_struct += 0.14
            prev_toms = sum(1 for s in measures[i - 1].slots if "tom" in s)
            if prev_toms >= 2 and "crash" in measures[i].slots[0]:
                d_struct += 0.14
            if measures[i - 1].is_empty and not measures[i].is_empty:
                d_struct += 0.60
            if not measures[i - 1].is_empty and measures[i].is_empty:
                d_struct += 0.45

            score = 1.05 * d_drum + 0.60 * d_chroma + 0.48 * d_timbre + d_struct
            # Ignore tiny-drum live-room timbre jitter unless there is a major energy/structural jump
            if d_drum < 0.14 and d_timbre < 0.90 and d_struct < 0.35:
                score = 0.0
            novelty[i] = score

        thresh = 0.63
        scan_start = first_played + 1
    else:
        # Drum-only fallback: 4-bar before vs. 4-bar after median texture distance
        novelty = np.zeros(n, dtype=float)
        for i in range(first_played + 4, n - 3):
            before = np.median(tex_feats[max(first_played, i - 4) : i], axis=0)
            after = np.median(tex_feats[i : min(n, i + 4)], axis=0)
            dist = float(np.linalg.norm(after - before))

            if "crash" in measures[i].slots[0]:
                dist += 0.14
            if measures[i - 1].is_empty and not measures[i].is_empty:
                dist += 0.50
            if not measures[i - 1].is_empty and measures[i].is_empty:
                dist += 0.35

            novelty[i] = dist
        thresh = 0.34
        scan_start = first_played + 4
        pos_feats = None

    # Pick local peaks >= threshold with at least 4 bars between sections
    candidates = [
        (novelty[i], i)
        for i in range(scan_start, n - 3)
        if novelty[i] >= thresh
        and novelty[i] >= novelty[i - 1]
        and novelty[i] >= novelty[i + 1]
    ]
    candidates.sort(reverse=True)

    starts = [first_played]
    for _, idx in candidates:
        if all(abs(idx - s) >= 4 for s in starts):
            starts.append(idx)
    starts.sort()

    # Assign reusable letters (Section A, Section B, ...) using groove texture + positional pattern
    prototypes: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    sections: list[tuple[int, int, str]] = []

    for s_idx, start in enumerate(starts):
        end = starts[s_idx + 1] if s_idx + 1 < len(starts) else n
        p_end = end - 1 if (end - start) >= 3 else end
        tex_vec = np.median(tex_feats[start:p_end], axis=0)
        pos_vec = np.mean(pos_feats[start:p_end], axis=0) if pos_feats is not None else None

        if np.linalg.norm(tex_vec) < 0.05:
            label = "Break / Rest"
        else:
            best_label = None
            best_dist = 1e9
            for proto_lbl, p_tex, p_pos in prototypes:
                d = float(np.linalg.norm(tex_vec - p_tex))
                if pos_vec is not None and p_pos is not None:
                    d = 0.65 * d + 0.55 * _cosine_dist(pos_vec, p_pos)
                if d < best_dist:
                    best_dist = d
                    best_label = proto_lbl
            match_thresh = 0.22 if pos_feats is not None else 0.24
            if best_label is not None and best_dist < match_thresh:
                label = best_label
            else:
                letter = chr(ord("A") + len(prototypes))
                label = f"Section {letter}"
                prototypes.append((label, tex_vec, pos_vec))

        measures[start].section_label = label
        if start > first_played:
            measures[start - 1].double_barline_right = True
        sections.append((measures[start].number, measures[end - 1].number, label))

    return sections


def extract_template_header(template_path: Path) -> tuple[ET.Element | None, ET.Element]:
    """Pull MuseScore 3 <defaults> (staff scaling/margins) and <part-list> from .xml or .mxl."""
    if template_path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(template_path) as zf:
            xml_names = [n for n in zf.namelist() if n.endswith(".xml") and not n.startswith("META-INF/")]
            root = ET.fromstring(zf.read(xml_names[0]))
    else:
        root = ET.parse(template_path).getroot()
    defaults = root.find("defaults")
    part_list = root.find("part-list")
    assert part_list is not None, f"Could not find <part-list> in template {template_path}"
    return defaults, part_list


def _dur_to_type_and_dots(dur_16ths: int) -> tuple[str, int]:
    if dur_16ths == 4:
        return "quarter", 0
    if dur_16ths == 3:
        return "eighth", 1
    if dur_16ths == 2:
        return "eighth", 0
    if dur_16ths == 1:
        return "16th", 0
    raise ValueError(f"Unsupported beat-local duration: {dur_16ths}")


def _append_rest(
    measure_el: ET.Element,
    dur_divs: int,
    note_type: str | None = None,
    dots: int = 0,
    time_mod: tuple[int, int] | None = None,
    tuplet_tag: str | None = None,
) -> None:
    """Append rest element(s) with <divisions>=12 (12 divs per quarter note)."""
    if note_type is None:
        # Straight 16th-based rest duration in divisions (3, 6, 9, 12)
        if dur_divs == 9:
            _append_rest(measure_el, 6)
            _append_rest(measure_el, 3)
            return
        note_type, dots = _dur_to_type_and_dots(dur_divs // 3)
    n = ET.SubElement(measure_el, "note")
    ET.SubElement(n, "rest")
    ET.SubElement(n, "duration").text = str(dur_divs)
    ET.SubElement(n, "voice").text = "1"
    ET.SubElement(n, "type").text = note_type
    for _ in range(dots):
        ET.SubElement(n, "dot")
    if time_mod is not None:
        tm = ET.SubElement(n, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(time_mod[0])
        ET.SubElement(tm, "normal-notes").text = str(time_mod[1])
    if tuplet_tag is not None:
        notations = ET.SubElement(n, "notations")
        t_attrib = {"type": tuplet_tag}
        if tuplet_tag == "start":
            t_attrib["bracket"] = "yes"
        ET.SubElement(notations, "tuplet", t_attrib)


def _append_drum_chord(
    measure_el: ET.Element,
    drum_confs: dict[str, float],
    dur_divs: int,
    note_type: str,
    dots: int = 0,
    beam1: str | None = None,
    beam2: str | None = None,
    suppress_open_mark: bool = False,
    time_mod: tuple[int, int] | None = None,
    tuplet_tag: str | None = None,
) -> tuple[int, int]:
    """Append a single-voice stem-up chord of drum notes (<divisions>=12); returns (total, colored)."""
    ordered = [d for d in DRUM_ORDER if d in drum_confs]
    colored = 0

    for idx, drum in enumerate(ordered):
        spec = MUSESCORE_MAP[drum]
        conf = drum_confs[drum]
        note_attrib = {}
        if conf < LOW_CONF_MARGIN:
            note_attrib["color"] = LOW_CONF_COLOR
            colored += 1

        n = ET.SubElement(measure_el, "note", note_attrib)
        if idx > 0:
            ET.SubElement(n, "chord")
        unp = ET.SubElement(n, "unpitched")
        ET.SubElement(unp, "display-step").text = spec["step"]
        ET.SubElement(unp, "display-octave").text = spec["octave"]
        ET.SubElement(n, "duration").text = str(dur_divs)
        ET.SubElement(n, "instrument", id=spec["id"])
        ET.SubElement(n, "voice").text = "1"
        ET.SubElement(n, "type").text = note_type
        for _ in range(dots):
            ET.SubElement(n, "dot")
        if time_mod is not None:
            tm = ET.SubElement(n, "time-modification")
            ET.SubElement(tm, "actual-notes").text = str(time_mod[0])
            ET.SubElement(tm, "normal-notes").text = str(time_mod[1])
        ET.SubElement(n, "stem").text = "up"
        if spec["notehead"]:
            ET.SubElement(n, "notehead").text = spec["notehead"]
        if idx == 0:
            if beam1:
                b1 = ET.SubElement(n, "beam", number="1")
                b1.text = beam1
            if beam2:
                b2 = ET.SubElement(n, "beam", number="2")
                b2.text = beam2

        need_open = spec["open_mark"] and not suppress_open_mark
        need_tuplet = idx == 0 and tuplet_tag is not None
        if need_open or need_tuplet:
            notations = ET.SubElement(n, "notations")
            if need_tuplet:
                t_attrib = {"type": tuplet_tag}
                if tuplet_tag == "start":
                    t_attrib["bracket"] = "yes"
                ET.SubElement(notations, "tuplet", t_attrib)
            if need_open:
                tech = ET.SubElement(notations, "technical")
                ET.SubElement(tech, "open-string")

    return len(ordered), colored


def _append_triplet_group(
    measure_el: ET.Element,
    group_slots: list[dict[str, float]],
    slot_divs: int,
    base_type: str,
    double_type: str,
    suppress_open_mark: bool,
) -> tuple[int, int]:
    """Emit a 3-slot triplet group (either 8th triplets of 4 divs or 16th triplets of 2 divs)."""
    occupied = [i for i, s in enumerate(group_slots) if s]
    total_divs = slot_divs * 3  # 12 for 8th triplet, 6 for 16th triplet

    if not occupied:
        _append_rest(measure_el, total_divs, note_type=double_type if slot_divs == 2 else "quarter")
        return 0, 0

    # If only slot 0 is occupied, emit a plain non-triplet note (quarter for 8th-trip, eighth for 16th-trip)
    if occupied == [0]:
        plain_type = "quarter" if slot_divs == 4 else "eighth"
        return _append_drum_chord(
            measure_el,
            group_slots[0],
            total_divs,
            note_type=plain_type,
            suppress_open_mark=suppress_open_mark,
        )

    # Build chronological sequence of (is_rest, slot_i, dur_slots) covering slots 0..2
    seq: list[tuple[bool, int, int]] = []
    if occupied[0] > 0:
        seq.append((True, 0, occupied[0]))
    for k, si in enumerate(occupied):
        nxt = occupied[k + 1] if k + 1 < len(occupied) else 3
        seq.append((False, si, nxt - si))

    # Beam consecutive base_type notes (dur_slots == 1) inside this triplet group
    beam_indices = [idx for idx, (is_r, _, d) in enumerate(seq) if not is_r and d == 1]
    tot_n = 0
    col_n = 0

    for idx, (is_r, si, d_slots) in enumerate(seq):
        t_tag = "start" if idx == 0 else ("stop" if idx == len(seq) - 1 else None)
        n_type = base_type if d_slots == 1 else double_type
        d_divs = d_slots * slot_divs
        if is_r:
            _append_rest(measure_el, d_divs, note_type=n_type, time_mod=(3, 2), tuplet_tag=t_tag)
        else:
            b1 = None
            b2 = None
            if len(beam_indices) >= 2 and idx in beam_indices:
                pos = beam_indices.index(idx)
                b_val = "begin" if pos == 0 else ("end" if pos == len(beam_indices) - 1 else "continue")
                b1 = b_val
                if base_type == "16th":
                    b2 = b_val
            nt, nc = _append_drum_chord(
                measure_el,
                group_slots[si],
                d_divs,
                note_type=n_type,
                beam1=b1,
                beam2=b2,
                suppress_open_mark=suppress_open_mark,
                time_mod=(3, 2),
                tuplet_tag=t_tag,
            )
            tot_n += nt
            col_n += nc

    return tot_n, col_n


def write_musicxml(
    measures: list[MeasureData],
    tempo_bpm: float,
    title: str,
    template_mxl: Path,
    out_path: Path,
) -> tuple[int, int]:
    """Generate a single-voice MuseScore 3 .musicxml file; returns (total_notes, colored_notes)."""
    score = ET.Element("score-partwise", version="3.1")

    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = title

    defaults, part_list = extract_template_header(template_mxl)
    if defaults is not None:
        # Use 5.2mm staff scaling on US Letter (215.9 x 279.4 mm) so 4 dense 16th-note bars fit cleanly on 1 line
        mm_el = defaults.find("scaling/millimeters")
        pw_el = defaults.find("page-layout/page-width")
        ph_el = defaults.find("page-layout/page-height")
        if mm_el is not None and pw_el is not None and ph_el is not None:
            mm_el.text = "5.2"
            pw_el.text = f"{215.9 / 5.2 * 40.0:.2f}"
            ph_el.text = f"{279.4 / 5.2 * 40.0:.2f}"
        score.append(defaults)

    credit = ET.SubElement(score, "credit", page="1")
    ET.SubElement(credit, "credit-type").text = "title"
    ET.SubElement(credit, "credit-words", justify="center", valign="top").text = title

    score.append(part_list)
    part = ET.SubElement(score, "part", id="P1")

    # Precompute section start indices so we never leave a 1-bar orphan line before a section break
    section_starts = {i for i, m in enumerate(measures) if m.section_label is not None}

    total_notes = 0
    colored_notes = 0
    bars_on_line = 0

    for m_idx, m in enumerate(measures):
        m_attrib = {"number": str(m.number)}
        if m.pickup_beats is not None:
            m_attrib["implicit"] = "yes"
        m_el = ET.SubElement(part, "measure", m_attrib)

        # Distance until next section boundary (or end of piece)
        next_sec = min((s for s in section_starts if s > m_idx), default=len(measures))
        bars_left_in_section = next_sec - m_idx

        # Start a new line on every section boundary OR every 4 bars (unless only 1 bar remains before next section)
        force_break = (m_idx > 0 and m.section_label is not None) or (
            bars_on_line >= 4 and bars_left_in_section >= 2
        )
        if force_break:
            ET.SubElement(m_el, "print", {"new-system": "yes"})
            bars_on_line = 0
        # Don't count an implicit pickup bar toward the 4-bar line limit
        if m.pickup_beats is None:
            bars_on_line += 1

        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "12"  # LCM(4, 3) supports straight 16ths + 8th/16th triplets
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "percussion"
            ET.SubElement(clef, "line").text = "2"

            direction = ET.SubElement(m_el, "direction", placement="above")
            dtype = ET.SubElement(direction, "direction-type")
            metro = ET.SubElement(dtype, "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(tempo_bpm)))
            ET.SubElement(direction, "sound", tempo=f"{tempo_bpm:.1f}")

        if m.section_label:
            direction = ET.SubElement(m_el, "direction", placement="above")
            dtype = ET.SubElement(direction, "direction-type")
            ET.SubElement(dtype, "words", {"font-weight": "bold"}).text = m.section_label

        if m.loose_hh_label:
            direction = ET.SubElement(m_el, "direction", placement="above")
            dtype = ET.SubElement(direction, "direction-type")
            ET.SubElement(dtype, "words", {"font-style": "italic"}).text = "Loose HH"

        if m.flag:
            direction = ET.SubElement(m_el, "direction", placement="above")
            dtype = ET.SubElement(direction, "direction-type")
            ET.SubElement(dtype, "words", color=LOW_CONF_COLOR).text = m.flag

        if m.pickup_beats is not None:
            # Emit exact pickup rest duration (1, 2, or 3 quarter rests = 12 divs each)
            for _ in range(m.pickup_beats):
                _append_rest(m_el, 12)
        elif m.is_empty:
            n = ET.SubElement(m_el, "note")
            ET.SubElement(n, "rest", measure="yes")
            ET.SubElement(n, "duration").text = "48"
            ET.SubElement(n, "voice").text = "1"
        else:
            for beat in range(4):
                mode = m.beat_modes[beat]
                t_slots = m.triplet_beats[beat]

                if mode == "triplet_8" and t_slots is not None:
                    nt, nc = _append_triplet_group(
                        m_el, t_slots, slot_divs=4, base_type="eighth", double_type="quarter",
                        suppress_open_mark=m.is_loose_hh,
                    )
                    total_notes += nt
                    colored_notes += nc
                    continue

                if mode == "triplet_16" and t_slots is not None:
                    # Two consecutive 3-note 16th-note triplets (6 divs + 6 divs = 12 divs)
                    for half in (0, 3):
                        nt, nc = _append_triplet_group(
                            m_el, t_slots[half : half + 3], slot_divs=2, base_type="16th", double_type="eighth",
                            suppress_open_mark=m.is_loose_hh,
                        )
                        total_notes += nt
                        colored_notes += nc
                    continue

                beat_slots = m.slots[beat * 4 : (beat + 1) * 4]
                occupied = [i for i, s in enumerate(beat_slots) if s]

                if not occupied:
                    _append_rest(m_el, 12)
                    continue

                if occupied[0] > 0:
                    _append_rest(m_el, occupied[0] * 3)

                events: list[tuple[int, int]] = []
                for k, slot_i in enumerate(occupied):
                    next_pos = occupied[k + 1] if k + 1 < len(occupied) else 4
                    events.append((slot_i, next_pos - slot_i))

                beamable = [idx for idx, (_, dur) in enumerate(events) if dur < 4]
                for idx, (slot_i, dur) in enumerate(events):
                    b1 = None
                    b2 = None
                    if len(beamable) >= 2 and idx in beamable:
                        pos = beamable.index(idx)
                        if pos == 0:
                            b1 = "begin"
                        elif pos == len(beamable) - 1:
                            b1 = "end"
                        else:
                            b1 = "continue"

                        if dur == 1:
                            prev_is_16 = idx > 0 and events[idx - 1][1] == 1
                            next_is_16 = idx + 1 < len(events) and events[idx + 1][1] == 1
                            if prev_is_16 and next_is_16:
                                b2 = "continue"
                            elif next_is_16:
                                b2 = "begin"
                            elif prev_is_16:
                                b2 = "end"
                            elif pos == 0:
                                b2 = "forward hook"
                            else:
                                b2 = "backward hook"

                    n_type, dots = _dur_to_type_and_dots(dur)
                    n_tot, n_col = _append_drum_chord(
                        m_el,
                        beat_slots[slot_i],
                        dur * 3,
                        note_type=n_type,
                        dots=dots,
                        beam1=b1,
                        beam2=b2,
                        suppress_open_mark=m.is_loose_hh,
                    )
                    total_notes += n_tot
                    colored_notes += n_col

        if m.double_barline_right:
            bl = ET.SubElement(m_el, "barline", location="right")
            ET.SubElement(bl, "bar-style").text = "light-light"

    ET.indent(score, space="  ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = ET.tostring(score, encoding="utf-8", xml_declaration=True)
    doctype = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        b'"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    body = xml_bytes.split(b"\n", 1)[1]
    out_path.write_bytes(doctype + body)
    return total_notes, colored_notes


def _measure_groove_signature(m: MeasureData) -> tuple[frozenset[str], ...]:
    """Exact 16-slot drum signature of a measure (ignoring confidence values)."""
    return tuple(frozenset(slot.keys()) for slot in m.slots)


def find_repeat_measure_indices(measures: list[MeasureData]) -> set[int]:
    """Return 0-based indices of measures that are exact one-bar groove repeats of the previous bar.

    Strict safety rules (zero fuzzy similarity thresholds):
      - Never collapse section starts, empty/pickup bars, flagged bars, or triplet bars
      - Never collapse bars with toms or Beat-1 crashes (so fills & crashes are never swallowed)
      - Requires exact 16-slot match on all drum voices against the previous bar
    """
    repeat_idxs: set[int] = set()
    sigs = [_measure_groove_signature(m) for m in measures]
    for i in range(1, len(measures)):
        cur = measures[i]
        prev = measures[i - 1]
        if cur.is_empty or prev.is_empty:
            continue
        if cur.pickup_beats is not None or prev.pickup_beats is not None:
            continue
        if cur.flag or prev.flag:
            continue
        if cur.section_label is not None:
            continue
        if any(bm != "straight" for bm in cur.beat_modes) or any(bm != "straight" for bm in prev.beat_modes):
            continue
        if cur.is_loose_hh != prev.is_loose_hh:
            continue
        if "crash" in cur.slots[0]:
            continue
        if any("tom" in s for s in cur.slots):
            continue
        if sigs[i] == sigs[i - 1]:
            repeat_idxs.add(i)
    return repeat_idxs


def export_mscz_with_repeats(
    xml_path: Path,
    mscz_path: Path,
    measures: list[MeasureData],
    mscore_bin: str = "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
) -> int:
    """Convert .musicxml -> native MuseScore 3 .mscz and inject native <RepeatMeasure> symbols.

    Returns the number of bars collapsed to one-bar repeat symbols.
    """
    if not Path(mscore_bin).exists():
        found = shutil.which("mscore")
        if not found:
            raise FileNotFoundError(f"MuseScore 3 CLI not found at {mscore_bin}")
        mscore_bin = found

    mscz_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [mscore_bin, "-o", str(mscz_path), str(xml_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    repeat_idxs = find_repeat_measure_indices(measures)
    if not repeat_idxs:
        return 0

    with zipfile.ZipFile(mscz_path, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    mscx_name = next(n for n in entries if n.endswith(".mscx"))
    root = ET.fromstring(entries[mscx_name])
    staff = root.find(".//Score/Staff[@id='1']")
    if staff is None:
        staff = root.find(".//Staff[@id='1']")
    assert staff is not None, "Could not locate Staff id='1' in .mscx"

    xml_measures = staff.findall("Measure")
    strip_tags = {"Chord", "Rest", "Tuplet", "Beam"}
    collapsed = 0

    for idx in sorted(repeat_idxs):
        if idx >= len(xml_measures):
            continue
        voice = xml_measures[idx].find("voice")
        if voice is None:
            continue
        # Preserve non-note elements (BarLine, StaffText, RehearsalMark, etc.), remove note/rest/beam nodes
        kept_before = []
        kept_after = []
        seen_note = False
        for child in list(voice):
            voice.remove(child)
            if child.tag in strip_tags:
                seen_note = True
                continue
            if seen_note or child.tag == "BarLine":
                kept_after.append(child)
            else:
                kept_before.append(child)

        for el in kept_before:
            voice.append(el)
        rm = ET.SubElement(voice, "RepeatMeasure")
        ET.SubElement(rm, "durationType").text = "measure"
        ET.SubElement(rm, "duration").text = "4/4"
        for el in kept_after:
            voice.append(el)
        collapsed += 1

    ET.indent(root, space="  ")
    entries[mscx_name] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(mscz_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)

    return collapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe an isolated drum stem (.wav/.mp3) to a MuseScore 3 .musicxml draft."
    )
    parser.add_argument("audio", type=Path, help="Path to isolated drum stem (.wav or .mp3)")
    parser.add_argument(
        "--mix",
        type=Path,
        default=None,
        help="Optional full-song mix (.mp3/.wav) for beat tracking through drum-free intros & breakdowns",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output .musicxml path")
    parser.add_argument("--title", type=str, default=None, help="Chart title")
    parser.add_argument("--bpm-hint", type=float, default=None, help="Optional BPM hint (auto-read from Moises filename)")
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).parent / "drumkit_template.xml",
        help="MuseScore 3 drumkit template (.xml or .mxl)",
    )
    parser.add_argument(
        "--mscz",
        action="store_true",
        help="Also export a native MuseScore 3 .mscz file with exact one-bar repeat symbols (%%)",
    )
    parser.add_argument(
        "--double-time",
        action="store_true",
        help="Force doubling the detected beat grid (useful if a track locks at half-time)",
    )
    args = parser.parse_args()

    auto_title, auto_bpm = parse_moises_filename(args.audio)
    title = args.title or f"{auto_title} (Auto Draft)"
    bpm_hint = args.bpm_hint or auto_bpm or 90.0

    # Auto-detect matching full mix in the same folder if --mix wasn't explicitly passed
    mix_path = args.mix
    if mix_path is None:
        for ext in (".mp3", ".wav", ".m4a", ".flac"):
            cand = args.audio.parent / f"{auto_title}{ext}"
            if cand.exists() and cand.resolve() != args.audio.resolve():
                mix_path = cand
                break

    if args.out is None:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", auto_title).strip("_").lower()
        out_path = Path("output") / f"{safe_name}_draft.musicxml"
    else:
        out_path = args.out

    t0 = time.perf_counter()
    print(f"Drum stem: {args.audio.name}")
    if mix_path is not None:
        print(f"Beat-track mix: {mix_path.name} ({'from --mix' if args.mix else 'auto-detected'})")
    print(f"BPM hint: {bpm_hint:.1f} ({'from CLI' if args.bpm_hint else 'auto-parsed from filename' if auto_bpm else 'default'})")

    strikes, probs = detect_drums(args.audio)
    has_mix = mix_path is not None
    beat_source = mix_path if has_mix else args.audio
    tempo, beat_times, downbeat_times, was_doubled = track_beats(
        beat_source,
        strikes,
        bpm_hint=bpm_hint,
        use_beat_this=has_mix,
        double_time=args.double_time,
    )
    if was_doubled:
        print(f"Half-time beat grid detected -> doubled to ~{tempo:.1f} BPM")
    median_ibi = float(np.median(np.diff(beat_times)))

    strikes = classify_hihat_open_closed(args.audio, strikes)
    strikes = classify_crash_vs_ride(strikes, median_ibi)

    phase = find_downbeat_phase(beat_times, downbeat_times, strikes, from_full_mix=has_mix)
    measures = quantize_to_measures(
        beat_times,
        strikes,
        phase,
        from_full_mix=has_mix,
    )
    q_filled, e_filled = apply_ostinato_prior(measures, probs)
    mark_loose_hihat_runs(measures)
    sections = detect_sections(measures, mix_path=mix_path)

    total_notes, colored_notes = write_musicxml(measures, tempo, title, args.template, out_path)

    flagged = [m.number for m in measures if m.flag]
    triplet_bars = sorted({m.number for m in measures if any(bm != "straight" for bm in m.beat_modes)})
    intro_rests = next((i for i, m in enumerate(measures) if not m.is_empty), 0)
    pct_colored = 100.0 * colored_notes / max(total_notes, 1)

    print(f"Detected tempo: ~{tempo:.1f} BPM | {len(measures)} bars ({intro_rests} intro rest bars)")
    print(f"Ostinato prior recovered: {q_filled} quarter + {e_filled} eighth hits | Orange notes: {colored_notes}/{total_notes} ({pct_colored:.1f}%)")
    print(f"Triplet bars detected ({len(triplet_bars)}): {triplet_bars}")
    print(f"Flagged rhythm bars ({len(flagged)}): {flagged}")
    print("Detected song form:")
    for start_bar, end_bar, lbl in sections:
        print(f"  Bars {start_bar:3d}-{end_bar:3d} ({end_bar - start_bar + 1:2d} bars): {lbl}")
    print(f"Wrote: {out_path} ({time.perf_counter() - t0:.1f}s)")
    if args.mscz:
        mscz_path = out_path.with_suffix(".mscz")
        n_rep = export_mscz_with_repeats(out_path, mscz_path, measures)
        print(f"Wrote: {mscz_path} (native .mscz with {n_rep} one-bar repeat symbols)")


if __name__ == "__main__":
    main()
