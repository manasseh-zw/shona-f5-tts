from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import modal


APP_NAME = "sna-dataset-publisher"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"
DEFAULT_DATASET_PATH = f"{VOLUME_MOUNT_PATH}/datasets/sna-manasseh-150-raw"
DEFAULT_REPO_NAME = "sna-manasseh-150-raw"
DEFAULT_SECRET_NAME = "sna-runtime"
DEFAULT_HF_TOKEN_ENV_VAR = "HF_TOKEN"
DEFAULT_HF_USERNAME_ENV_VAR = "HF_USERNAME"
DEFAULT_PRIVATE_REPO = False
DEFAULT_REPLACE_EXISTING = True
DEFAULT_SPLIT_NAME = "train"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "datasets[audio]",
    "huggingface_hub",
    "soundfile",
).apt_install("ffmpeg")


def _coalesce_repo_id(hf_username: str, repo_name: str) -> str:
    repo_name = repo_name.strip()
    if "/" in repo_name:
        return repo_name
    if not hf_username.strip():
        raise ValueError("hf_username is required when repo_name does not include an owner.")
    return f"{hf_username.strip()}/{repo_name}"


def _repo_url(repo_id: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}"


def _read_metadata(metadata_path: Path) -> list[dict[str, str]]:
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

    with metadata_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise RuntimeError(f"metadata.csv is empty: {metadata_path}")

    required_columns = {"id", "filename", "speaker_id", "text"}
    missing_columns = required_columns.difference(rows[0].keys())
    if missing_columns:
        raise RuntimeError(f"metadata.csv missing columns: {sorted(missing_columns)}")

    return rows


def _validate_source_dir(source_dir: Path) -> dict[str, Any]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {source_dir}")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {source_dir}")

    metadata_path = source_dir / "metadata.csv"
    rows = _read_metadata(metadata_path)

    wav_files = sorted(source_dir.glob("*.wav"))
    wav_names = {path.name for path in wav_files}
    csv_names = {str(row["filename"]).strip() for row in rows if str(row.get("filename", "")).strip()}

    missing_audio = sorted(csv_names.difference(wav_names))
    extra_audio = sorted(wav_names.difference(csv_names))
    if missing_audio:
        raise RuntimeError(f"metadata.csv references missing WAVs: {missing_audio[:10]}")
    if extra_audio:
        raise RuntimeError(f"Found WAVs not referenced by metadata.csv: {extra_audio[:10]}")

    import soundfile as sf

    durations: list[float] = []
    sample_rates: dict[int, int] = {}
    channels: dict[int, int] = {}
    for wav_path in wav_files:
        info = sf.info(str(wav_path))
        if info.samplerate <= 0:
            raise RuntimeError(f"Invalid sample rate for {wav_path}")
        durations.append(float(info.frames) / float(info.samplerate))
        sample_rates[info.samplerate] = sample_rates.get(info.samplerate, 0) + 1
        channels[info.channels] = channels.get(info.channels, 0) + 1

    return {
        "source_dir": str(source_dir),
        "metadata_path": str(metadata_path),
        "row_count": len(rows),
        "wav_count": len(wav_files),
        "sample_rates": sample_rates,
        "channels": channels,
        "duration_min_sec": min(durations),
        "duration_max_sec": max(durations),
        "duration_avg_sec": mean(durations),
    }


def _build_readme(*, repo_id: str, summary: dict[str, Any]) -> str:
    yaml_block = f"""---
pretty_name: SNA Manasseh 150 Raw
language:
- sna
task_categories:
- text-to-speech
tags:
- audio
- speech
- text-to-speech
- shona
- speaker-id
dataset_info:
  features:
  - name: id
    dtype: int64
  - name: filename
    dtype: string
  - name: speaker_id
    dtype: int64
  - name: text
    dtype: string
  - name: audio
    dtype: audio
---
"""

    body = f"""
# SNA Manasseh 150 Raw

This dataset contains the 150-sample Shona corpus stored in the Modal `sna-data` volume.

## Columns

- `id`: integer row id from the source metadata
- `filename`: audio file name
- `speaker_id`: speaker label
- `text`: transcription
- `audio`: WAV audio loaded as a Hugging Face audio feature

## Source Summary

- Rows: {summary["row_count"]}
- WAV files: {summary["wav_count"]}
- Sample rates: {json.dumps(summary["sample_rates"], ensure_ascii=False)}
- Channels: {json.dumps(summary["channels"], ensure_ascii=False)}
- Duration min: {summary["duration_min_sec"]:.3f} sec
- Duration max: {summary["duration_max_sec"]:.3f} sec
- Duration avg: {summary["duration_avg_sec"]:.3f} sec

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("{repo_id}", split="train")
print(dataset[0])
```

The `audio` column is published with the Hugging Face `Audio` feature so samples can be played directly in the dataset viewer.
"""

    return yaml_block + body


def _build_records(dataset_root: Path, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        filename = str(row.get("filename", "")).strip()
        text = str(row.get("text", "")).strip()
        speaker_id_raw = str(row.get("speaker_id", "")).strip()
        row_id_raw = str(row.get("id", index)).strip()

        if not filename:
            raise RuntimeError(f"Missing filename in metadata row {index}")
        if not text:
            raise RuntimeError(f"Missing transcription text in metadata row {index}")

        audio_path = dataset_root / filename
        if not audio_path.exists() or audio_path.is_dir():
            raise FileNotFoundError(f"Missing WAV file for row {index}: {audio_path}")

        try:
            row_id = int(row_id_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid id in metadata row {index}: {row_id_raw!r}") from exc

        try:
            speaker_id = int(speaker_id_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid speaker_id in metadata row {index}: {speaker_id_raw!r}") from exc

        records.append(
            {
                "id": row_id,
                "filename": filename,
                "speaker_id": speaker_id,
                "text": text,
                "audio": str(audio_path),
            }
        )

    return records


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=60 * 30,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_name(DEFAULT_SECRET_NAME)],
)
def publish_dataset_to_hub(
    dataset_path: str = DEFAULT_DATASET_PATH,
    hf_username: str = "",
    repo_name: str = DEFAULT_REPO_NAME,
    private_repo: bool = DEFAULT_PRIVATE_REPO,
    replace_existing: bool = DEFAULT_REPLACE_EXISTING,
    hf_token_env_var: str = DEFAULT_HF_TOKEN_ENV_VAR,
    hf_username_env_var: str = DEFAULT_HF_USERNAME_ENV_VAR,
    split_name: str = DEFAULT_SPLIT_NAME,
) -> dict[str, Any]:
    from datasets import Audio, Dataset, DatasetDict, Features, Value
    from huggingface_hub import HfApi

    hf_token = os.environ.get(hf_token_env_var, "").strip()
    if not hf_token:
        raise ValueError(f"Missing {hf_token_env_var} in environment.")

    effective_hf_username = hf_username.strip() or os.environ.get(hf_username_env_var, "").strip()
    repo_id = _coalesce_repo_id(effective_hf_username, repo_name)

    dataset_root = Path(dataset_path)
    summary = _validate_source_dir(dataset_root)
    metadata_path = dataset_root / "metadata.csv"

    rows = _read_metadata(metadata_path)
    records = _build_records(dataset_root, rows)

    features = Features(
        {
            "id": Value("int64"),
            "filename": Value("string"),
            "speaker_id": Value("int64"),
            "text": Value("string"),
            "audio": Audio(),
        }
    )
    dataset = Dataset.from_list(records, features=features)
    dataset_dict = DatasetDict({split_name: dataset})

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private_repo, exist_ok=True)

    if replace_existing:
        for path_in_repo in api.list_repo_files(repo_id=repo_id, repo_type="dataset"):
            api.delete_file(
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Remove stale file before republishing dataset {repo_id}",
            )

    print("=" * 72)
    print("SNA DATASET - UPLOAD TO HUGGING FACE")
    print("=" * 72)
    print(f"Dataset root:   {dataset_root}")
    print(f"Repo:           {repo_id}")
    print(f"Private repo:   {private_repo}")
    print(f"Replace repo:   {replace_existing}")
    print(f"Rows:           {summary['row_count']}")
    print(f"WAV files:      {summary['wav_count']}")

    print("Uploading dataset split...")
    dataset_dict.push_to_hub(
        repo_id=repo_id,
        token=hf_token,
        private=private_repo,
        commit_message="Publish Shona audio dataset",
    )

    readme = _build_readme(repo_id=repo_id, summary=summary)
    print("Uploading README.md...")
    api.upload_file(
        path_or_fileobj=io.BytesIO(readme.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": repo_id,
        "repo_url": _repo_url(repo_id),
        "dataset_path": str(dataset_root),
        "metadata_path": str(metadata_path),
        "split_name": split_name,
        "private_repo": private_repo,
        "replace_existing": replace_existing,
        **summary,
    }

    print("=" * 72)
    print("UPLOAD COMPLETE")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("=" * 72)
    return payload


@app.local_entrypoint()
def main(
    dataset_path: str = DEFAULT_DATASET_PATH,
    hf_username: str = "",
    repo_name: str = DEFAULT_REPO_NAME,
    private_repo: bool = DEFAULT_PRIVATE_REPO,
    replace_existing: bool = DEFAULT_REPLACE_EXISTING,
    hf_token_env_var: str = DEFAULT_HF_TOKEN_ENV_VAR,
    hf_username_env_var: str = DEFAULT_HF_USERNAME_ENV_VAR,
    split_name: str = DEFAULT_SPLIT_NAME,
) -> None:
    payload = publish_dataset_to_hub.remote(
        dataset_path=dataset_path,
        hf_username=hf_username,
        repo_name=repo_name,
        private_repo=private_repo,
        replace_existing=replace_existing,
        hf_token_env_var=hf_token_env_var,
        hf_username_env_var=hf_username_env_var,
        split_name=split_name,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
