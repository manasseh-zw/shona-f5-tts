from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal

APP_NAME = "shona-f5-tts-hf-finetune"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"
LOCAL_BASE_HELPER_FILE = str(Path(__file__).resolve().parent / "modal_f5_job.py")
LOCAL_F5_REFERENCE_REPO = str(Path(__file__).resolve().parent.parent / "f5_runtime")
REMOTE_BASE_HELPER_FILE = "/root/modal_f5_job.py"
REMOTE_F5_REFERENCE_DIR = "/opt/sna-f5-tts-ref"
REMOTE_F5_UPSTREAM_DIR = "/opt/F5-TTS"
F5_TTS_REPO = "https://github.com/SWivid/F5-TTS.git"
F5_TTS_REF = "1.1.10"
DEFAULT_HF_DATASET_ID = "Shekharmeena/Shona-Male-Audio-Dataset"
DEFAULT_HF_DATASET_CONFIG = "default"
DEFAULT_HF_SPLIT = "train"
DEFAULT_HF_AUDIO_COLUMN = "audio"
DEFAULT_HF_TEXT_COLUMN = "transcript"
DEFAULT_DATASET_PATH = f"{VOLUME_MOUNT_PATH}/datasets/shona-male-audio-dataset-hf"
DEFAULT_JOB_FAMILY = "shona_f5_tts_hf"
DEFAULT_JOB_NAME = "shona_f5_tts_hf"
DEFAULT_MAX_DURATION_SECONDS = 20.5
DEFAULT_WANDB_PROJECT = "f5-tts-shona-finetuning"
DEFAULT_OUTPUT_ROOT = f"{VOLUME_MOUNT_PATH}/runs"
DEFAULT_MIN_DURATION_SECONDS = 1.0
REFERENCE_REPO_IGNORE = [
    ".git",
    ".github",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".DS_Store",
    "wandb",
    "exp",
    "outputs",
    "F5-TTS",
    "ckpts",
    "*.pt",
    "*.ckpt",
    "*.safetensors",
    "*.wav",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers>=4.38.0",
        "accelerate>=0.25.0",
        "datasets>=2.16.0,<4.0.0",
        "safetensors>=0.4.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "scipy>=1.11.0",
        "resampy>=0.4.2",
        "pyloudnorm>=0.1.1",
        "num2words>=0.5.13",
        "wandb>=0.16.0",
        "tensorboard>=2.15.0",
        "peft>=0.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "rich>=13.7.0",
        "hydra-core>=1.3.0",
        "omegaconf>=2.3.0",
        "huggingface_hub>=0.20.0",
        "pyarrow>=15.0.0",
    )
    .run_commands(
        "python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchaudio==2.7.1",
        f"git clone {F5_TTS_REPO} {REMOTE_F5_UPSTREAM_DIR}",
        f"cd {REMOTE_F5_UPSTREAM_DIR} && git checkout {F5_TTS_REF}",
        f"python -m pip install -e {REMOTE_F5_UPSTREAM_DIR}",
    )
    .add_local_file(
        LOCAL_BASE_HELPER_FILE,
        remote_path=REMOTE_BASE_HELPER_FILE,
    )
    .add_local_dir(
        LOCAL_F5_REFERENCE_REPO,
        remote_path=REMOTE_F5_REFERENCE_DIR,
        ignore=REFERENCE_REPO_IGNORE,
    )
)


@dataclass
class HFTrainConfig:
    dataset_path: str = DEFAULT_DATASET_PATH
    output_root: str = DEFAULT_OUTPUT_ROOT
    job_family: str = DEFAULT_JOB_FAMILY
    job_name: str = DEFAULT_JOB_NAME
    metadata_filename: str = "metadata.csv"
    audio_column: str = "filename"
    text_column: str = "text"
    duration_column: str = "duration"
    min_duration_seconds: float = DEFAULT_MIN_DURATION_SECONDS
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    base_config: str = "configs/finetune_single_gpu.yaml"
    epochs: int = 12
    learning_rate: float = 1.0e-5
    use_lora: bool = False
    sample_every_epochs: int = 3
    sample_every_updates: int = 500
    sample_steps: int = 24
    enable_checkpoint_sampling: bool = False
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_run_name: str | None = None
    base_checkpoint_path: str = ""
    seed: int = 42
    hf_dataset_id: str = DEFAULT_HF_DATASET_ID
    hf_dataset_config: str = DEFAULT_HF_DATASET_CONFIG
    hf_split: str = DEFAULT_HF_SPLIT
    hf_audio_column: str = DEFAULT_HF_AUDIO_COLUMN
    hf_text_column: str = DEFAULT_HF_TEXT_COLUMN
    refresh_hf_export: bool = False


_BASE_MODULE: Any | None = None


def _load_base_module() -> Any:
    global _BASE_MODULE
    if _BASE_MODULE is not None:
        return _BASE_MODULE

    candidate = Path(REMOTE_BASE_HELPER_FILE)
    if not candidate.exists():
        candidate = Path(__file__).resolve().with_name("modal_f5_job.py")

    spec = importlib.util.spec_from_file_location("modal_f5_job_runtime", candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load modal_f5_job helper from {candidate}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _BASE_MODULE = module
    return module


def _clean_text(text: Any) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _mono_audio(array: Any) -> Any:
    import numpy as np

    audio = np.asarray(array, dtype="float32")
    if audio.ndim == 1:
        return audio
    if audio.ndim != 2:
        raise ValueError(f"Unsupported audio shape: {audio.shape}")
    if audio.shape[0] <= 8 < audio.shape[1]:
        return audio.mean(axis=0)
    return audio.mean(axis=1)


def _export_hf_dataset(config: HFTrainConfig) -> dict[str, Any]:
    import soundfile as sf
    from datasets import Audio, load_dataset

    base = _load_base_module()
    dataset_root = Path(config.dataset_path)
    export_dir = dataset_root / "hf_export"
    audio_dir = export_dir / "audio"
    metadata_path = dataset_root / config.metadata_filename
    export_summary_path = export_dir / "source_summary.json"

    if (
        not config.refresh_hf_export
        and metadata_path.exists()
        and export_summary_path.exists()
    ):
        return json.loads(export_summary_path.read_text(encoding="utf-8"))

    audio_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = base._prepared_dataset_dir(dataset_root)
    prep_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        path=config.hf_dataset_id,
        name=config.hf_dataset_config or None,
        split=config.hf_split,
    )
    dataset = dataset.cast_column(config.hf_audio_column, Audio(decode=True))

    rows_written = 0
    durations: list[float] = []
    sample_rates: dict[int, int] = {}
    skipped_empty_text = 0

    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "text", "duration"])

        for index, row in enumerate(dataset):
            text = _clean_text(row.get(config.hf_text_column, ""))
            if not text:
                skipped_empty_text += 1
                continue

            audio_payload = row.get(config.hf_audio_column)
            if not isinstance(audio_payload, dict):
                raise ValueError(f"Row {index} is missing audio data in {config.hf_audio_column!r}")

            array = _mono_audio(audio_payload.get("array"))
            sample_rate = int(audio_payload.get("sampling_rate") or 0)
            if sample_rate <= 0:
                raise ValueError(f"Row {index} has invalid sampling rate: {sample_rate}")

            file_name = f"clip_{rows_written + 1:05d}.wav"
            output_path = audio_dir / file_name
            sf.write(str(output_path), array, sample_rate)

            duration_seconds = round(len(array) / float(sample_rate), 4)
            writer.writerow([str(output_path.relative_to(dataset_root)), text, duration_seconds])

            rows_written += 1
            durations.append(duration_seconds)
            sample_rates[sample_rate] = sample_rates.get(sample_rate, 0) + 1

    if rows_written == 0:
        raise RuntimeError("No usable rows were exported from the Hugging Face dataset.")

    summary = {
        "dataset_root": str(dataset_root),
        "export_dir": str(export_dir),
        "metadata_path": str(metadata_path),
        "hf_dataset_id": config.hf_dataset_id,
        "hf_dataset_config": config.hf_dataset_config or None,
        "hf_split": config.hf_split,
        "hf_audio_column": config.hf_audio_column,
        "hf_text_column": config.hf_text_column,
        "rows_written": rows_written,
        "skipped_empty_text": skipped_empty_text,
        "duration_min_seconds": min(durations),
        "duration_max_seconds": max(durations),
        "duration_avg_seconds": round(sum(durations) / len(durations), 4),
        "total_duration_hours": round(sum(durations) / 3600.0, 4),
        "sample_rates": sample_rates,
        "refresh_hf_export": config.refresh_hf_export,
        "created_at": base._utc_now(),
    }
    base._write_json(export_summary_path, summary)

    for stale_name in ("metadata.csv", "raw.arrow", "duration.json", "vocab.txt", "prep_summary.json"):
        stale_path = prep_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    return summary


def _run_hf_training(config: HFTrainConfig) -> dict[str, Any]:
    base = _load_base_module()
    base._configure_runtime_environment()
    export_summary = _export_hf_dataset(config)
    base_train_fields = set(base.TrainConfig.__dataclass_fields__.keys())
    config_payload = config.__dict__.copy()
    base_config = {key: value for key, value in config_payload.items() if key in base_train_fields}
    train_summary = base._run_training(base.TrainConfig(**base_config))
    train_summary["hf_export_summary"] = export_summary
    run_dir = Path(train_summary["run_dir"])
    base._write_json(run_dir / "hf_export_summary.json", export_summary)
    return train_summary


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 12,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def run_job(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _run_hf_training(HFTrainConfig(**(config or {})))


@app.local_entrypoint()
def main(
    dataset_path: str = DEFAULT_DATASET_PATH,
    hf_dataset_id: str = DEFAULT_HF_DATASET_ID,
    hf_dataset_config: str = DEFAULT_HF_DATASET_CONFIG,
    hf_split: str = DEFAULT_HF_SPLIT,
    hf_audio_column: str = DEFAULT_HF_AUDIO_COLUMN,
    hf_text_column: str = DEFAULT_HF_TEXT_COLUMN,
    refresh_hf_export: bool = False,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    job_family: str = DEFAULT_JOB_FAMILY,
    job_name: str = DEFAULT_JOB_NAME,
    epochs: int = 12,
    learning_rate: float = 1.0e-5,
    base_checkpoint_path: str = "",
    use_lora: bool = False,
    sample_every_epochs: int = 3,
    sample_every_updates: int = 500,
    enable_checkpoint_sampling: bool = False,
    metadata_filename: str = "metadata.csv",
    audio_column: str = "filename",
    text_column: str = "text",
    duration_column: str = "duration",
    min_duration_seconds: float = DEFAULT_MIN_DURATION_SECONDS,
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
) -> None:
    result = run_job.remote(
        config={
            "dataset_path": dataset_path,
            "hf_dataset_id": hf_dataset_id,
            "hf_dataset_config": hf_dataset_config,
            "hf_split": hf_split,
            "hf_audio_column": hf_audio_column,
            "hf_text_column": hf_text_column,
            "refresh_hf_export": refresh_hf_export,
            "output_root": output_root,
            "job_family": job_family,
            "job_name": job_name,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "base_checkpoint_path": base_checkpoint_path,
            "use_lora": use_lora,
            "sample_every_epochs": sample_every_epochs,
            "sample_every_updates": sample_every_updates,
            "enable_checkpoint_sampling": enable_checkpoint_sampling,
            "metadata_filename": metadata_filename,
            "audio_column": audio_column,
            "text_column": text_column,
            "duration_column": duration_column,
            "min_duration_seconds": min_duration_seconds,
            "max_duration_seconds": max_duration_seconds,
            "wandb_project": wandb_project,
        }
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
