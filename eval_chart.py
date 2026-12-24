"""Quantitative scorecard comparing an auto-draft .musicxml against a ground-truth MuseScore .mxl."""

from __future__ import annotations

import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Normalize MuseScore 3 instrument names into our 7 canonical drum classes
def normalize_instrument(name: str) -> str | None:
    low = name.lower()
    if "bass drum" in low:
        return "kick"
    if "snare" in low or "side stick" in low:
        return "snare"
    if "open hi-hat" in low:
        return "open_hh"
    if "closed hi-hat" in low:
        return "closed_hh"
    if "pedal hi-hat" in low:
        return None  # out of scope for v1 evaluation
    if "ride" in low:
        return "ride"
    if "crash" in low or "chinese" in low or "splash" in low:
        return "crash"
    if "tom" in low:
        return "tom"
    return None


COARSE_MAP = {
    "kick": "kick",
    "snare": "snare",
    "closed_hh": "all_hh",
    "open_hh": "all_hh",
    "crash": "all_cymbal",
    "ride": "all_cymbal",
    "tom": "tom",
}


def load_xml_root(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as zf:
            xml_names = [n for n in zf.namelist() if n.endswith(".xml") and not n.startswith("META-INF/")]
            return ET.fromstring(zf.read(xml_names[0]))
    return ET.parse(path).getroot()


def parse_linear_measures(path: Path) -> list[list[set[str]]]:
    """Parse a .mxl/.musicxml file into linear 4/4 measures (expanding repeats/endings)."""
    root = load_xml_root(path)
    inst_names = {
        si.attrib["id"]: si.findtext("instrument-name") or ""
        for si in root.findall(".//score-instrument")
    }

    raw_measures = root.findall(".//part/measure")
    parsed_bars: list[list[set[str]]] = []
    meta: list[dict] = []

    divisions = 4
    for m in raw_measures:
        div_txt = m.findtext("attributes/divisions")
        if div_txt:
            divisions = int(div_txt)

        # Check repeat / ending markers
        fwd = m.find('.//repeat[@direction="forward"]') is not None
        bwd = m.find('.//repeat[@direction="backward"]') is not None
        ending_el = m.find(".//ending[@type='start']")
        ending_nums = ending_el.attrib.get("number", "") if ending_el is not None else ""
        words = " ".join(w.text or "" for w in m.findall(".//direction-type/words"))
        rep_match = re.search(r"repeat\s+(\d+)\s*x", words, flags=re.IGNORECASE)
        extra_passes = int(rep_match.group(1)) if rep_match else 1

        slots: list[set[str]] = [set() for _ in range(16)]
        pos_div = 0
        last_onset_slot = 0

        for child in m:
            if child.tag == "backup":
                pos_div -= int(child.findtext("duration") or 0)
                continue
            if child.tag == "forward":
                pos_div += int(child.findtext("duration") or 0)
                continue
            if child.tag != "note":
                continue

            is_chord = child.find("chord") is not None
            dur = int(child.findtext("duration") or 0)

            if is_chord:
                slot = last_onset_slot
            else:
                # Map position in divisions to 16th-note slot (0..15)
                slot = int(round((pos_div / max(divisions, 1)) * 4.0))
                last_onset_slot = slot
                pos_div += dur

            if child.find("rest") is not None:
                continue

            inst_el = child.find("instrument")
            if inst_el is None:
                continue
            norm = normalize_instrument(inst_names.get(inst_el.attrib["id"], ""))
            has_open_mark = child.find(".//notations/technical/open-string") is not None

            if 0 <= slot < 16:
                if norm:
                    slots[slot].add(norm)
                if has_open_mark:
                    # Mark this slot as having an open-hi-hat articulation
                    slots[slot].add("_open_mark")

        # Upgrade closed_hh -> open_hh when the chord carries an <open-string/> ('o') mark
        for s in slots:
            if "_open_mark" in s:
                s.discard("_open_mark")
                if "closed_hh" in s:
                    s.discard("closed_hh")
                    s.add("open_hh")

        parsed_bars.append(slots)
        meta.append(
            {
                "number": m.attrib.get("number", ""),
                "fwd": fwd,
                "bwd": bwd,
                "ending": ending_nums,
                "extra_passes": extra_passes,
            }
        )

    # Expand simple repeat sections (including 1,2 / 3 endings like Spacehog)
    linear: list[list[set[str]]] = []
    i = 0
    while i < len(parsed_bars):
        if meta[i]["fwd"]:
            # Find matching backward repeat
            j = i
            while j < len(parsed_bars) and not meta[j]["bwd"]:
                j += 1
            if j < len(parsed_bars):
                # Check if j is a 1st/2nd ending followed by a final ending at j+1
                has_ending = bool(meta[j]["ending"])
                passes = meta[j]["extra_passes"] + 1 if has_ending else 2
                if has_ending and j + 1 < len(parsed_bars) and meta[j + 1]["ending"]:
                    # Play [i..j] (passes-1) times, then [i..j-1] + [j+1]
                    for _ in range(passes - 1):
                        linear.extend(parsed_bars[i : j + 1])
                    linear.extend(parsed_bars[i:j])
                    linear.append(parsed_bars[j + 1])
                    i = j + 2
                else:
                    for _ in range(passes):
                        linear.extend(parsed_bars[i : j + 1])
                    i = j + 1
                continue
        linear.append(parsed_bars[i])
        i += 1

    return linear


def bar_signature(bar: list[set[str]]) -> np.ndarray:
    """32-dim binary Kick+Snare vector for fast bar-offset alignment."""
    vec = np.zeros(32, dtype=float)
    for s_idx, drums in enumerate(bar):
        if "kick" in drums:
            vec[s_idx] = 1.0
        if "snare" in drums:
            vec[16 + s_idx] = 1.0
    return vec


def find_best_bar_offset(gt: list[list[set[str]]], pred: list[list[set[str]]], max_shift: int = 8) -> int:
    """Find shift k where pred[i + k] best aligns with gt[i]."""
    gt_sigs = [bar_signature(b) for b in gt]
    pred_sigs = [bar_signature(b) for b in pred]

    best_shift = 0
    best_score = -1.0
    for shift in range(-max_shift, max_shift + 1):
        overlap = 0
        matches = 0.0
        for i in range(len(gt)):
            j = i + shift
            if 0 <= j < len(pred):
                matches += float(np.dot(gt_sigs[i], pred_sigs[j]))
                overlap += 1
        if overlap > 0 and matches / overlap > best_score:
            best_score = matches / overlap
            best_shift = shift
    return best_shift


def compute_metrics(
    gt_aligned: list[list[set[str]]],
    pred_aligned: list[list[set[str]]],
    classes: list[str],
    coarse: bool = False,
) -> dict[str, tuple[int, int, int, float, float, float]]:
    """Compute TP, FP, FN, Precision, Recall, F1 per class (exact 16th-note slot match)."""
    stats = {}
    for cls in classes:
        tp = fp = fn = 0
        for g_bar, p_bar in zip(gt_aligned, pred_aligned):
            for g_slot, p_slot in zip(g_bar, p_bar):
                if coarse:
                    g_has = cls in {COARSE_MAP[d] for d in g_slot if d in COARSE_MAP}
                    p_has = cls in {COARSE_MAP[d] for d in p_slot if d in COARSE_MAP}
                else:
                    g_has = cls in g_slot
                    p_has = cls in p_slot
                if g_has and p_has:
                    tp += 1
                elif p_has and not g_has:
                    fp += 1
                elif g_has and not p_has:
                    fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        stats[cls] = (tp, fp, fn, prec, rec, f1)
    return stats


def format_bar_ascii(bar: list[set[str]]) -> str:
    """Compact 16-slot string for Kick/Snare/HH/Cymbal."""
    rows = []
    for label, keys in [("Cym", {"crash", "ride"}), ("HH ", {"closed_hh", "open_hh"}), ("Snr", {"snare"}), ("Kck", {"kick"})]:
        chars = []
        for s_idx, slot in enumerate(bar):
            if s_idx > 0 and s_idx % 4 == 0:
                chars.append("|")
            hit = slot & keys
            if not hit:
                chars.append(".")
            elif "open_hh" in hit:
                chars.append("O")
            elif "ride" in hit:
                chars.append("R")
            elif "crash" in hit:
                chars.append("C")
            else:
                chars.append("x")
        rows.append(f"    {label}: {''.join(chars)}")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate auto-draft .musicxml against ground-truth .mxl.")
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()

    gt = parse_linear_measures(args.ground_truth)
    pred = parse_linear_measures(args.draft)
    shift = find_best_bar_offset(gt, pred)

    gt_al, pred_al, bar_nums = [], [], []
    for i in range(len(gt)):
        j = i + shift
        if 0 <= j < len(pred):
            gt_al.append(gt[i])
            pred_al.append(pred[j])
            bar_nums.append((i + 1, j + 1))

    print(f"=== Scorecard: {args.draft.name} vs {args.ground_truth.name} ===")
    print(f"Linear bars: GT={len(gt)}, Draft={len(pred)} | Best bar shift: {shift:+d} | Evaluated: {len(gt_al)} bars")

    print("\nCoarse 5-class accuracy (exact 16th-note slot):")
    print(f"  {'Class':12s} {'TP':>5s} {'FP':>5s} {'FN':>5s} | {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
    coarse_stats = compute_metrics(gt_al, pred_al, ["kick", "snare", "all_hh", "all_cymbal", "tom"], coarse=True)
    for cls, (tp, fp, fn, p, r, f1) in coarse_stats.items():
        if tp + fp + fn == 0:
            continue
        print(f"  {cls:12s} {tp:5d} {fp:5d} {fn:5d} | {p*100:5.1f}% {r*100:5.1f}% {f1*100:5.1f}%")

    print("\nFine 7-class accuracy (exact 16th-note slot):")
    print(f"  {'Class':12s} {'TP':>5s} {'FP':>5s} {'FN':>5s} | {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
    fine_stats = compute_metrics(gt_al, pred_al, ["kick", "snare", "closed_hh", "open_hh", "crash", "ride", "tom"], coarse=False)
    for cls, (tp, fp, fn, p, r, f1) in fine_stats.items():
        if tp + fp + fn == 0:
            continue
        print(f"  {cls:12s} {tp:5d} {fp:5d} {fn:5d} | {p*100:5.1f}% {r*100:5.1f}% {f1*100:5.1f}%")

    # Find top 3 worst bars (by total slot mismatches)
    bar_errs = []
    for (gt_n, dr_n), g_bar, p_bar in zip(bar_nums, gt_al, pred_al):
        errs = sum(len(g ^ p) for g, p in zip(g_bar, p_bar))
        bar_errs.append((errs, gt_n, dr_n, g_bar, p_bar))
    bar_errs.sort(reverse=True)
    print("\nTop 3 highest-diff bars (GT vs Draft):")
    for errs, gt_n, dr_n, g_bar, p_bar in bar_errs[:3]:
        print(f"  GT bar {gt_n} / Draft bar {dr_n} ({errs} slot diffs):")
        print("   GT:")
        print(format_bar_ascii(g_bar))
        print("   Draft:")
        print(format_bar_ascii(p_bar))


if __name__ == "__main__":
    main()
