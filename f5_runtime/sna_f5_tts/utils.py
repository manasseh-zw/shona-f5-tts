"""
F5 TTS — Utility functions for audio processing and lightweight text cleanup.
"""

import re
import os
import logging
import unicodedata
from pathlib import Path
from typing import Optional, Tuple

import torch
import torchaudio
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


# =============================================================================
# Text Cleanup
# =============================================================================


def normalize_text(text: str) -> str:
    """
    Apply lightweight text cleanup aligned with the upstream SNA data pipeline.

    This is intentionally conservative: it does not expand numbers, rewrite
    words, or force a language-specific pronunciation. It only normalizes
    common Unicode and spacing artifacts so already-clean Shona transcripts
    remain effectively unchanged.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = unicodedata.normalize("NFC", text)

    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("`", "'")
    text = re.sub(r'"{2,}', '"', text)

    text = text.replace("\u2014", " ").replace("\u2013", " ")
    text = re.sub(r"\s+-\s+", "-", text)
    text = re.sub(r"([A-Za-z])\.([A-Z])", r"\1. \2", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    text = re.sub(r'[^A-Za-z0-9.,?!\'" \-]', " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_shona_text(text: str) -> str:
    """Shona-facing alias for the repo's lightweight text cleaner."""
    return normalize_text(text)


def normalize_swahili_text(text: str) -> str:
    """
    Backward-compatible alias kept while older call sites are renamed.
    """
    return normalize_text(text)


# =============================================================================
# Audio Processing
# =============================================================================


def load_audio(
    path: str,
    target_sr: int = 24000,
    mono: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Load audio file, resample, and convert to mono."""
    waveform, sr = torchaudio.load(path)

    # Convert to mono
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)

    return waveform, target_sr


def normalize_audio(
    waveform: torch.Tensor,
    target_lufs: float = -23.0,
) -> torch.Tensor:
    """Loudness-normalize audio to target LUFS."""
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(24000)
        audio_np = waveform.squeeze().numpy()
        loudness = meter.integrated_loudness(audio_np)

        if np.isinf(loudness):
            return waveform

        gain_db = target_lufs - loudness
        gain_linear = 10 ** (gain_db / 20.0)
        normalized = audio_np * gain_linear

        # Prevent clipping
        peak = np.abs(normalized).max()
        if peak > 0.99:
            normalized = normalized * (0.99 / peak)

        return torch.from_numpy(normalized).unsqueeze(0)
    except ImportError:
        logger.warning("pyloudnorm not installed, using peak normalization")
        peak = waveform.abs().max()
        if peak > 0:
            return waveform / peak * 0.95
        return waveform


def trim_silence(
    waveform: torch.Tensor,
    sr: int = 24000,
    top_db: int = 30,
    min_silence_ms: int = 100,
) -> torch.Tensor:
    """Trim leading/trailing silence from audio."""
    audio_np = waveform.squeeze().numpy()

    # Simple energy-based trimming
    frame_length = int(sr * 0.025)  # 25ms frames
    hop_length = int(sr * 0.010)    # 10ms hop

    energy = np.array([
        np.sum(audio_np[i:i + frame_length] ** 2)
        for i in range(0, len(audio_np) - frame_length, hop_length)
    ])

    if len(energy) == 0:
        return waveform

    threshold = np.max(energy) * (10 ** (-top_db / 10))
    active_frames = np.where(energy > threshold)[0]

    if len(active_frames) == 0:
        return waveform

    # Add small padding
    pad_frames = max(1, int(min_silence_ms / 10))
    start_frame = max(0, active_frames[0] - pad_frames)
    end_frame = min(len(energy) - 1, active_frames[-1] + pad_frames)

    start_sample = start_frame * hop_length
    end_sample = min(len(audio_np), (end_frame + 1) * hop_length + frame_length)

    trimmed = audio_np[start_sample:end_sample]
    return torch.from_numpy(trimmed).unsqueeze(0)


def get_audio_duration(path: str) -> float:
    """Get audio file duration in seconds."""
    info = sf.info(path)
    return info.frames / info.samplerate


def save_audio(
    waveform: torch.Tensor,
    path: str,
    sample_rate: int = 24000,
) -> None:
    """Save waveform to file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    sf.write(path, waveform.squeeze(0).cpu().numpy(), sample_rate)


# =============================================================================
# Misc Helpers
# =============================================================================


def setup_logging(level: str = "INFO") -> None:
    """Configure logging with rich formatting."""
    try:
        from rich.logging import RichHandler
        logging.basicConfig(
            level=getattr(logging, level),
            format="%(message)s",
            handlers=[RichHandler(rich_tracebacks=True)],
        )
    except ImportError:
        logging.basicConfig(
            level=getattr(logging, level),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def count_parameters(model: torch.nn.Module) -> dict:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_pct": trainable / total * 100 if total > 0 else 0,
    }


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
