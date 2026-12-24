# Drum Stem Transcriber

Local Python tool that takes an isolated drum stem (e.g., from Moises) and converts it into a clean, editable, single-voice `.musicxml` drum chart for **MuseScore 3**.

Built for quickly learning band songs: gets the song form, bar counts, core grooves, open/closed hi-hats, crash vs. ride, and flagged fills in ~5 seconds on Apple Silicon CPU.

## Setup (macOS / Apple Silicon)

Requires [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Usage

Drop a Moises drum stem (`.wav` or `.mp3`) into `samples/` and run:

```bash
.venv/bin/python transcribe.py "samples/Artist - Song-Drums-120bpm.wav"
```

- Automatically parses the song title and BPM hint from Moises filenames (override with `--bpm-hint 120` or `--title "My Song"`).
- Writes `output/<song>_draft.musicxml` ready to open in MuseScore 3.
- **Visual cues in MuseScore 3:**
  - Bold **`Section A / B / C`** labels + double barlines + line breaks on detected groove shifts.
  - **Orange notes** mark low-confidence strikes or ostinato-prior gap fills.
  - **`[CHECK RHYTHM]`** marks off-grid/triplet/fill bars.
  - Italic ***`Loose HH`*** marks sustained open hi-hat runs.

## Evaluating Against Ground-Truth MuseScore Charts

If you have a hand-written MuseScore `.mxl` chart for a track, you can score an auto-generated draft quantitatively (exact 16th-note slot Precision / Recall / F1, with repeats expanded):

```bash
.venv/bin/python eval_chart.py "samples/Reference.mxl" "output/song_draft.musicxml"
```
