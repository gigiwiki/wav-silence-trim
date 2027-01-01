# wav-silence-trim

Zero-dependency Python CLI for detecting and trimming leading/trailing silence in uncompressed PCM WAV files (16-bit, 24-bit, 32-bit, mono or stereo).

Built for game SFX packs and voice clips where 40–150 ms of leading dead air causes noticeable playback lag.

## Features

- Pure Python 3.10+ standard library (no `ffmpeg`, `numpy`, or `sox` required)
- Configurable silence threshold in dBFS (`--threshold-db`, default `-45 dB`)
- Head/tail safety padding (`--pad-start-ms`, `--pad-end-ms`) and short linear edge fades (`--fade-ms`) to avoid clicks
- Optional peak normalization (`--normalize-db`, e.g. `-1.0`)
- Single file or recursive directory batch mode
- `--dry-run` and `--json` reporting for inspecting trim offsets before writing files

## Install

```bash
pip install -e .
```

Or run directly without installing:

```bash
PYTHONPATH=src python3 -m wav_silence_trim.cli input.wav -o trimmed.wav
```

## Usage

Inspect silence boundaries without modifying files:

```bash
wav-trim ./sfx/ --dry-run
```

Trim a folder of game SFX into an output directory with 5 ms head pad, 20 ms tail pad, and `-1 dBFS` peak normalization:

```bash
wav-trim ./raw-sfx/ -o ./clean-sfx/ \
  --threshold-db -45 \
  --pad-start-ms 5 \
  --pad-end-ms 20 \
  --fade-ms 3 \
  --normalize-db -1.0
```

Print machine-readable JSON stats:

```bash
wav-trim hit.wav --dry-run --json
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Limitations

- Supports uncompressed integer PCM WAV (`16-bit`, `24-bit`, `32-bit` little-endian). IEEE float WAV and compressed codecs (MP3/OGG/FLAC) are intentionally out of scope to keep zero external dependencies.

## License

MIT
