"""
Lightweight dataset preparation helpers used by Modal training wrappers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from datasets import Dataset as HFDataset


def prepare_f5tts_format(metadata_csv: str, output_dir: str, vocab_path: str | None = None) -> None:
    """
    Convert metadata CSV (pipe-delimited) into F5-TTS expected artifacts.

    Outputs in `output_dir`:
    - raw.arrow
    - duration.json
    - vocab.txt (copied if `vocab_path` provided)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    durations: list[float] = []

    with open(metadata_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            audio_file = (row.get("audio_file") or "").strip()
            text = (row.get("text") or "").strip()
            duration_raw = (row.get("duration") or "").strip()

            if not audio_file or not text:
                continue

            audio_path = str((out_dir / audio_file).resolve())
            try:
                duration = float(duration_raw) if duration_raw else 0.0
            except ValueError:
                duration = 0.0

            rows.append(
                {
                    "audio_path": audio_path,
                    "text": text,
                    "duration": duration,
                }
            )
            durations.append(duration)

    dataset = HFDataset.from_list(rows)
    dataset.to_file(str(out_dir / "raw.arrow"))

    with open(out_dir / "duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": durations}, f, ensure_ascii=False, indent=2)

    if vocab_path:
        vocab_src = Path(vocab_path)
        vocab_dst = out_dir / "vocab.txt"
        if vocab_src.exists() and vocab_src.resolve() != vocab_dst.resolve():
            vocab_dst.write_text(vocab_src.read_text(encoding="utf-8"), encoding="utf-8")
