"""Transcribe an isolated drum stem (.wav/.mp3) to a MuseScore 3 single-voice .musicxml draft."""

from __future__ import annotations

import argparse
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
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
    beat_times: list[float | None] = field(default_factory=lambda: [None, None, None, None])
    timing_errors: list[float] = field(default_factory=list)
    flag: str | None = None
    is_loose_hh: bool = False
    loose_hh_label: bool = False  # True only on the first bar of a Loose HH run
    section_label: str | None = None
    double_barline_right: bool = False

    @property
    def is_empty(self) -> bool:
        return all(len(s) == 0 for s in self.slots)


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


def track_beats(audio_path: Path, strikes: list[DrumStrike], bpm_hint: float = 90.0) -> tuple[float, np.ndarray]:
    """Track dynamic beat times and refine phase against Kick/Snare transients."""
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        start_bpm=bpm_hint,
    )
    tempo_val = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    anchor_times = np.array([s.time for s in strikes if s.drum in ("kick", "snare")])
    if len(anchor_times) > 0 and len(beat_times) > 0:
        offsets = []
        for bt in beat_times:
            idx = int(np.argmin(np.abs(anchor_times - bt)))
            diff = anchor_times[idx] - bt
            if abs(diff) <= 0.08:
                offsets.append(diff)
        if offsets:
            beat_times = beat_times + float(np.median(offsets))

    return tempo_val, beat_times


def find_downbeat_phase(beat_times: np.ndarray, strikes: list[DrumStrike]) -> int:
    """Choose beat phase (0..3) that best places Snare on Beats 2 & 4 and Crash/Kick on Beat 1."""
    if len(beat_times) < 8:
        return 0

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
) -> list[MeasureData]:
    """Quantize strikes onto a 16th-note grid per 4/4 measure and flag off-grid bars."""
    aligned_beats = beat_times[downbeat_phase:]
    median_ibi = float(np.median(np.diff(aligned_beats)))
    beat_edges = np.append(aligned_beats, aligned_beats[-1] + median_ibi)

    first_downbeat = float(aligned_beats[0])
    leading_bars = int(round(first_downbeat / (4.0 * median_ibi)))
    measures: list[MeasureData] = [MeasureData(number=i + 1) for i in range(leading_bars)]

    n_played_bars = (len(aligned_beats) + 3) // 4
    for b in range(n_played_bars):
        m = MeasureData(number=leading_bars + b + 1)
        for beat_in_bar in range(4):
            bi = b * 4 + beat_in_bar
            if bi < len(aligned_beats):
                m.beat_times[beat_in_bar] = float(aligned_beats[bi])
        measures.append(m)

    for s in strikes:
        beat_idx = int(np.searchsorted(beat_edges, s.time, side="right")) - 1
        if beat_idx < 0:
            if aligned_beats[0] - s.time <= 0.12:
                beat_idx = 0
            else:
                continue
        if beat_idx >= len(aligned_beats):
            continue

        b_start = beat_edges[beat_idx]
        b_end = beat_edges[beat_idx + 1]
        frac = (s.time - b_start) / max(b_end - b_start, 1e-6)
        slot_float = frac * 4.0
        nearest_slot = int(round(slot_float))
        err_16th = abs(slot_float - nearest_slot)

        if nearest_slot == 4:
            beat_idx += 1
            nearest_slot = 0
            if beat_idx >= len(aligned_beats):
                continue

        bar_idx = leading_bars + (beat_idx // 4)
        slot_in_bar = (beat_idx % 4) * 4 + nearest_slot
        if bar_idx < len(measures):
            m = measures[bar_idx]
            prev_conf = m.slots[slot_in_bar].get(s.drum, -1.0)
            if s.confidence > prev_conf:
                m.slots[slot_in_bar][s.drum] = s.confidence
            m.timing_errors.append(err_16th)

    for m in measures:
        if not m.timing_errors:
            continue
        off_grid = sum(1 for e in m.timing_errors if e > 0.25)
        mean_err = float(np.mean(m.timing_errors))
        if off_grid >= 2 or mean_err > 0.19:
            m.flag = "[CHECK RHYTHM]"

    return measures


def apply_ostinato_prior(measures: list[MeasureData], probs: np.ndarray) -> int:
    """Fill isolated quarter-rest gaps inside a steady 4-beat hi-hat/cymbal ostinato (marked orange)."""
    cym_hh = {"closed_hh", "open_hh", "ride", "crash"}
    filled = 0
    hh_idx = list(LABELS_5).index(42)
    cym_idx = list(LABELS_5).index(49)

    for m in measures:
        if m.is_empty:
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
            ostinato_counts: dict[str, int] = {}
            for slot in m.slots:
                for d in slot:
                    if d in ("closed_hh", "open_hh", "ride"):
                        ostinato_counts[d] = ostinato_counts.get(d, 0) + 1
            fill_drum = max(ostinato_counts, key=ostinato_counts.get) if ostinato_counts else "closed_hh"
            m.slots[missing_b * 4][fill_drum] = 0.01
            filled += 1

    return filled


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


def detect_sections(measures: list[MeasureData]) -> list[tuple[int, int, str]]:
    """Detect groove-change section boundaries, add double barlines + Section A/B/C labels."""
    n = len(measures)
    if n < 8:
        return []

    first_played = next((i for i, m in enumerate(measures) if not m.is_empty), 0)
    feats = np.stack([_measure_texture(m) for m in measures])  # [n, 6]

    # Compute 4-bar before vs. 4-bar after median texture distance (robust to 1-bar fills!)
    novelty = np.zeros(n, dtype=float)
    for i in range(first_played + 4, n - 3):
        before = np.median(feats[max(first_played, i - 4) : i], axis=0)
        after = np.median(feats[i : min(n, i + 4)], axis=0)
        dist = float(np.linalg.norm(after - before))

        # Structural bonuses: crash on Beat 1, or rest-to-play transition
        if "crash" in measures[i].slots[0]:
            dist += 0.14
        if measures[i - 1].is_empty and not measures[i].is_empty:
            dist += 0.50
        if not measures[i - 1].is_empty and measures[i].is_empty:
            dist += 0.35

        novelty[i] = dist

    # Pick local peaks >= threshold with at least 4 bars between sections
    thresh = 0.34
    candidates = [
        (novelty[i], i)
        for i in range(first_played + 4, n - 3)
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

    # Assign reusable letters (Section A, Section B, ...) by comparing section median textures
    prototypes: list[tuple[str, np.ndarray]] = []
    sections: list[tuple[int, int, str]] = []

    for s_idx, start in enumerate(starts):
        end = starts[s_idx + 1] if s_idx + 1 < len(starts) else n
        sec_vec = np.median(feats[start:end], axis=0)

        if np.linalg.norm(sec_vec) < 0.05:
            label = "Break / Rest"
        else:
            best_label = None
            best_dist = 1e9
            for proto_lbl, proto_vec in prototypes:
                d = float(np.linalg.norm(sec_vec - proto_vec))
                if d < best_dist:
                    best_dist = d
                    best_label = proto_lbl
            if best_label is not None and best_dist < 0.24:
                label = best_label
            else:
                letter = chr(ord("A") + len(prototypes))
                label = f"Section {letter}"
                prototypes.append((label, sec_vec))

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


def _append_rest(measure_el: ET.Element, dur_16ths: int) -> None:
    if dur_16ths == 3:
        _append_rest(measure_el, 2)
        _append_rest(measure_el, 1)
        return
    note_type, dots = _dur_to_type_and_dots(dur_16ths)
    n = ET.SubElement(measure_el, "note")
    ET.SubElement(n, "rest")
    ET.SubElement(n, "duration").text = str(dur_16ths)
    ET.SubElement(n, "voice").text = "1"
    ET.SubElement(n, "type").text = note_type
    for _ in range(dots):
        ET.SubElement(n, "dot")


def _append_drum_chord(
    measure_el: ET.Element,
    drum_confs: dict[str, float],
    dur_16ths: int,
    beam1: str | None = None,
    beam2: str | None = None,
    suppress_open_mark: bool = False,
) -> tuple[int, int]:
    """Append a single-voice stem-up chord of drum notes; returns (total_notes, colored_notes)."""
    note_type, dots = _dur_to_type_and_dots(dur_16ths)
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
        ET.SubElement(n, "duration").text = str(dur_16ths)
        ET.SubElement(n, "instrument", id=spec["id"])
        ET.SubElement(n, "voice").text = "1"
        ET.SubElement(n, "type").text = note_type
        for _ in range(dots):
            ET.SubElement(n, "dot")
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
        if spec["open_mark"] and not suppress_open_mark:
            notations = ET.SubElement(n, "notations")
            tech = ET.SubElement(notations, "technical")
            ET.SubElement(tech, "open-string")

    return len(ordered), colored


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
        m_el = ET.SubElement(part, "measure", number=str(m.number))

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
        bars_on_line += 1

        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "4"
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

        if m.is_empty:
            n = ET.SubElement(m_el, "note")
            ET.SubElement(n, "rest", measure="yes")
            ET.SubElement(n, "duration").text = "16"
            ET.SubElement(n, "voice").text = "1"
        else:
            for beat in range(4):
                beat_slots = m.slots[beat * 4 : (beat + 1) * 4]
                occupied = [i for i, s in enumerate(beat_slots) if s]

                if not occupied:
                    _append_rest(m_el, 4)
                    continue

                if occupied[0] > 0:
                    _append_rest(m_el, occupied[0])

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

                    n_tot, n_col = _append_drum_chord(
                        m_el,
                        beat_slots[slot_i],
                        dur,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe an isolated drum stem (.wav/.mp3) to a MuseScore 3 .musicxml draft."
    )
    parser.add_argument("audio", type=Path, help="Path to isolated drum stem (.wav or .mp3)")
    parser.add_argument("--out", type=Path, default=None, help="Output .musicxml path")
    parser.add_argument("--title", type=str, default=None, help="Chart title")
    parser.add_argument("--bpm-hint", type=float, default=None, help="Optional BPM hint (auto-read from Moises filename)")
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).parent / "drumkit_template.xml",
        help="MuseScore 3 drumkit template (.xml or .mxl)",
    )
    args = parser.parse_args()

    auto_title, auto_bpm = parse_moises_filename(args.audio)
    title = args.title or f"{auto_title} (Auto Draft)"
    bpm_hint = args.bpm_hint or auto_bpm or 90.0

    if args.out is None:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", auto_title).strip("_").lower()
        out_path = Path("output") / f"{safe_name}_draft.musicxml"
    else:
        out_path = args.out

    t0 = time.perf_counter()
    print(f"Audio: {args.audio.name}")
    print(f"BPM hint: {bpm_hint:.1f} ({'from CLI' if args.bpm_hint else 'auto-parsed from filename' if auto_bpm else 'default'})")

    strikes, probs = detect_drums(args.audio)
    tempo, beat_times = track_beats(args.audio, strikes, bpm_hint=bpm_hint)
    median_ibi = float(np.median(np.diff(beat_times)))

    strikes = classify_hihat_open_closed(args.audio, strikes)
    strikes = classify_crash_vs_ride(strikes, median_ibi)

    phase = find_downbeat_phase(beat_times, strikes)
    measures = quantize_to_measures(beat_times, strikes, phase)
    prior_filled = apply_ostinato_prior(measures, probs)
    mark_loose_hihat_runs(measures)
    sections = detect_sections(measures)

    total_notes, colored_notes = write_musicxml(measures, tempo, title, args.template, out_path)

    flagged = [m.number for m in measures if m.flag]
    intro_rests = next((i for i, m in enumerate(measures) if not m.is_empty), 0)
    pct_colored = 100.0 * colored_notes / max(total_notes, 1)

    print(f"Detected tempo: ~{tempo:.1f} BPM | {len(measures)} bars ({intro_rests} intro rest bars)")
    print(f"Ostinato prior filled: {prior_filled} quarter-rest gaps | Orange notes: {colored_notes}/{total_notes} ({pct_colored:.1f}%)")
    print(f"Flagged rhythm bars ({len(flagged)}): {flagged}")
    print("Detected song form:")
    for start_bar, end_bar, lbl in sections:
        print(f"  Bars {start_bar:3d}-{end_bar:3d} ({end_bar - start_bar + 1:2d} bars): {lbl}")
    print(f"Wrote: {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
