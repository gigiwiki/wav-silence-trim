"""Zero-dependency PCM WAV silence detector and trimmer."""

from .cli import TrimResult, analyze_wav, trim_wav

__all__ = ["TrimResult", "analyze_wav", "trim_wav"]
__version__ = "0.1.0"
