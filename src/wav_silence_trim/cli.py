from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TrimResult:
    source: str
    output: str | None
    sample_rate: int
    channels: int
    sample_width: int
    total_frames: int
    start_frame: int
    end_frame: int
    trimmed_start_ms: float
    trimmed_end_ms: float
    original_duration_ms: float
    output_duration_ms: float
    peak_db_before: float
    peak_db_after: float
    all_silent: bool


def _max_amplitude(sample_width: int) -> int:
    if sample_width == 2:
        return 32767
    if sample_width == 3:
        return 8388607
    if sample_width == 4:
        return 2147483647
    raise ValueError(f"Unsupported PCM sample width: {sample_width * 8}-bit (supported: 16, 24, 32)")


def _decode_samples(raw: bytes, sample_width: int) -> list[int]:
    if sample_width == 2:
        count = len(raw) // 2
        return list(struct.unpack(f"<{count}h", raw))
    if sample_width == 3:
        out: list[int] = []
        for i in range(0, len(raw), 3):
            b0, b1, b2 = raw[i], raw[i + 1], raw[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            out.append(val)
        return out
    if sample_width == 4:
        count = len(raw) // 4
        return list(struct.unpack(f"<{count}i", raw))
    raise ValueError(f"Unsupported PCM sample width: {sample_width * 8}-bit")


def _encode_samples(samples: list[int], sample_width: int) -> bytes:
    max_pos = _max_amplitude(sample_width)
    min_neg = -max_pos - 1
    clamped = [min(max_pos, max(min_neg, int(round(s)))) for s in samples]
    if sample_width == 2:
        return struct.pack(f"<{len(clamped)}h", *clamped)
    if sample_width == 3:
        buf = bytearray(len(clamped) * 3)
        pos = 0
        for v in clamped:
            if v < 0:
                v += 0x1000000
            buf[pos] = v & 0xFF
            buf[pos + 1] = (v >> 8) & 0xFF
            buf[pos + 2] = (v >> 16) & 0xFF
            pos += 3
        return bytes(buf)
    if sample_width == 4:
        return struct.pack(f"<{len(clamped)}i", *clamped)
    raise ValueError(f"Unsupported PCM sample width: {sample_width * 8}-bit")


def _amp_to_db(peak: int, max_amp: int) -> float:
    if peak <= 0:
        return -120.0
    return round(20.0 * math.log10(peak / max_amp), 2)


def _db_to_amp(db: float, max_amp: int) -> float:
    return max_amp * (10.0 ** (db / 20.0))


def _read_wav(path: Path) -> tuple[wave._wave_params, list[int]]:
    with wave.open(str(path), "rb") as wf:
        params = wf.getparams()
        if params.comptype != "NONE":
            raise ValueError(f"Compressed WAV not supported: {params.comptype}")
        _max_amplitude(params.sampwidth)
        raw = wf.readframes(params.nframes)
    return params, _decode_samples(raw, params.sampwidth)


def _find_bounds(
    samples: list[int],
    channels: int,
    threshold_amp: float,
) -> tuple[int | None, int | None, int]:
    total_frames = len(samples) // channels
    first_active: int | None = None
    last_active: int | None = None
    peak = 0

    for frame_idx in range(total_frames):
        base = frame_idx * channels
        frame_peak = 0
        for ch in range(channels):
            v = abs(samples[base + ch])
            if v > frame_peak:
                frame_peak = v
        if frame_peak > peak:
            peak = frame_peak
        if frame_peak >= threshold_amp:
            if first_active is None:
                first_active = frame_idx
            last_active = frame_idx

    return first_active, last_active, peak


def _apply_linear_fades(samples: list[int], channels: int, fade_frames: int) -> list[int]:
    if fade_frames <= 0:
        return samples
    total_frames = len(samples) // channels
    n = min(fade_frames, total_frames // 2)
    if n <= 0:
        return samples
    out = list(samples)
    for i in range(n):
        gain = i / n
        base_start = i * channels
        base_end = (total_frames - 1 - i) * channels
        for ch in range(channels):
            out[base_start + ch] = int(round(out[base_start + ch] * gain))
            out[base_end + ch] = int(round(out[base_end + ch] * gain))
    return out


def analyze_wav(
    path: Path,
    *,
    threshold_db: float = -45.0,
    pad_start_ms: float = 5.0,
    pad_end_ms: float = 20.0,
    normalize_db: float | None = None,
) -> tuple[TrimResult, wave._wave_params, list[int]]:
    params, samples = _read_wav(path)
    max_amp = _max_amplitude(params.sampwidth)
    threshold_amp = _db_to_amp(threshold_db, max_amp)
    total_frames = params.nframes
    sr = params.framerate
    ch = params.nchannels

    first_active, last_active, peak = _find_bounds(samples, ch, threshold_amp)
    peak_db_before = _amp_to_db(peak, max_amp)

    if first_active is None or last_active is None:
        res = TrimResult(
            source=str(path),
            output=None,
            sample_rate=sr,
            channels=ch,
            sample_width=params.sampwidth,
            total_frames=total_frames,
            start_frame=0,
            end_frame=total_frames,
            trimmed_start_ms=0.0,
            trimmed_end_ms=0.0,
            original_duration_ms=round(total_frames * 1000.0 / sr, 2) if sr else 0.0,
            output_duration_ms=round(total_frames * 1000.0 / sr, 2) if sr else 0.0,
            peak_db_before=peak_db_before,
            peak_db_after=peak_db_before,
            all_silent=True,
        )
        return res, params, samples

    pad_start_frames = max(0, int(round(pad_start_ms * sr / 1000.0)))
    pad_end_frames = max(0, int(round(pad_end_ms * sr / 1000.0)))
    start_frame = max(0, first_active - pad_start_frames)
    end_frame = min(total_frames, last_active + 1 + pad_end_frames)

    sliced = samples[start_frame * ch : end_frame * ch]
    peak_after = peak
    if normalize_db is not None and peak > 0:
        target_amp = _db_to_amp(normalize_db, max_amp)
        gain = target_amp / peak
        sliced = [int(round(s * gain)) for s in sliced]
        peak_after = min(max_amp, int(round(peak * gain)))

    res = TrimResult(
        source=str(path),
        output=None,
        sample_rate=sr,
        channels=ch,
        sample_width=params.sampwidth,
        total_frames=total_frames,
        start_frame=start_frame,
        end_frame=end_frame,
        trimmed_start_ms=round(start_frame * 1000.0 / sr, 2),
        trimmed_end_ms=round((total_frames - end_frame) * 1000.0 / sr, 2),
        original_duration_ms=round(total_frames * 1000.0 / sr, 2),
        output_duration_ms=round((end_frame - start_frame) * 1000.0 / sr, 2),
        peak_db_before=peak_db_before,
        peak_db_after=_amp_to_db(peak_after, max_amp),
        all_silent=False,
    )
    return res, params, sliced


def trim_wav(
    source: Path,
    output: Path | None = None,
    *,
    threshold_db: float = -45.0,
    pad_start_ms: float = 5.0,
    pad_end_ms: float = 20.0,
    fade_ms: float = 2.0,
    normalize_db: float | None = None,
    dry_run: bool = False,
) -> TrimResult:
    res, params, sliced = analyze_wav(
        source,
        threshold_db=threshold_db,
        pad_start_ms=pad_start_ms,
        pad_end_ms=pad_end_ms,
        normalize_db=normalize_db,
    )
    if dry_run:
        return res

    dest = output or source
    if not res.all_silent:
        fade_frames = max(0, int(round(fade_ms * params.framerate / 1000.0)))
        sliced = _apply_linear_fades(sliced, params.nchannels, fade_frames)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        wf.writeframes(_encode_samples(sliced, params.sampwidth))

    return TrimResult(**{**asdict(res), "output": str(dest)})


def _iter_wavs(target: Path) -> Iterable[Path]:
    if target.is_file():
        yield target
        return
    for p in sorted(target.rglob("*")):
        if p.is_file() and p.suffix.lower() == ".wav":
            yield p


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wav-trim",
        description="Trim leading and trailing silence from uncompressed PCM WAV files.",
    )
    p.add_argument("input", type=Path, help="Input WAV file or directory")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output file or directory (default: overwrite)")
    p.add_argument("--threshold-db", type=float, default=-45.0, help="Silence threshold in dBFS (default: -45.0)")
    p.add_argument("--pad-start-ms", type=float, default=5.0, help="Leading pad kept before onset in ms (default: 5.0)")
    p.add_argument("--pad-end-ms", type=float, default=20.0, help="Trailing pad kept after tail in ms (default: 20.0)")
    p.add_argument("--fade-ms", type=float, default=2.0, help="Short linear edge fade in ms to prevent clicks (default: 2.0)")
    p.add_argument("--normalize-db", type=float, default=None, help="Optional peak normalization target in dBFS (e.g. -1.0)")
    p.add_argument("--dry-run", action="store_true", help="Analyze and report without writing files")
    p.add_argument("--json", action="store_true", help="Emit JSON summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src: Path = args.input
    if not src.exists():
        print(f"error: input path not found: {src}", file=sys.stderr)
        return 2

    results: list[TrimResult] = []
    for wav_path in _iter_wavs(src):
        if args.output is None:
            out_path = wav_path
        elif src.is_dir():
            out_path = args.output / wav_path.relative_to(src)
        else:
            out_path = args.output

        res = trim_wav(
            wav_path,
            out_path,
            threshold_db=args.threshold_db,
            pad_start_ms=args.pad_start_ms,
            pad_end_ms=args.pad_end_ms,
            fade_ms=args.fade_ms,
            normalize_db=args.normalize_db,
            dry_run=args.dry_run,
        )
        results.append(res)

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        for r in results:
            tag = "SILENT" if r.all_silent else ("DRY" if args.dry_run else "OK")
            print(
                f"[{tag}] {r.source} | "
                f"{r.original_duration_ms:.1f}ms -> {r.output_duration_ms:.1f}ms "
                f"(cut head {r.trimmed_start_ms:.1f}ms, tail {r.trimmed_end_ms:.1f}ms) | "
                f"peak {r.peak_db_before:.1f}dB -> {r.peak_db_after:.1f}dB"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
