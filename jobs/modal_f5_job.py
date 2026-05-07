from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


APP_NAME = "shona-f5-tts-finetune"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"
REMOTE_DATA_ROOT = Path(VOLUME_MOUNT_PATH)

LOCAL_F5_REFERENCE_REPO = str(Path(__file__).resolve().parent.parent / "f5_runtime")
REMOTE_F5_REFERENCE_DIR = "/opt/sna-f5-tts-ref"
REMOTE_F5_UPSTREAM_DIR = "/opt/F5-TTS"
F5_TTS_REPO = "https://github.com/SWivid/F5-TTS.git"
F5_TTS_REF = "1.1.10"

DEFAULT_DATASET_PATH = f"{VOLUME_MOUNT_PATH}/datasets/sna-manasseh-150-raw"
DEFAULT_JOB_FAMILY = "shona_f5_tts"
DEFAULT_JOB_NAME = "shona_f5_tts"
DEFAULT_BASE_CONFIG = "configs/finetune_single_gpu.yaml"
DEFAULT_WANDB_PROJECT = "f5-tts-shona-finetuning"

SAMPLE_RATE = 24000
HOP_LENGTH = 256
DEFAULT_MIN_DURATION_SECONDS = 1.0
DEFAULT_MAX_DURATION_SECONDS = 15.0
DEFAULT_SAMPLE_SENTENCES = (
    "Mangwanani. Ndamuka zvakanaka nhasi, ndirikugadzirira kuenda kusvondo.",
    "Mhoro shamwari yangu. Wakafamba sei nezuro, wakasvika zvakanaka here?",
    "Waswera sei, ndanga ndichifona kuti ndibvunze kuti tinogona kusangana here nhasi.",
)
DEFAULT_CHECKPOINT_PREVIEW_TEXT = (
    "Mangwanani shamwari yangu, ndafara kukuwona nhasi. "
    "Ndaida kukubvunza kuti zvinhu zvirisei kubasa uye mhuri yakasimba here, "
    "tinogona kusangana manheru here? tigoronga svondo nemafaro patinenge tapedza kunamata."
)

REMOTE_CACHE_ROOT = Path(VOLUME_MOUNT_PATH) / ".cache"
REMOTE_HF_ROOT = Path(VOLUME_MOUNT_PATH) / ".hf"
REMOTE_TORCH_ROOT = Path(VOLUME_MOUNT_PATH) / ".torch"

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
    .add_local_dir(
        LOCAL_F5_REFERENCE_REPO,
        remote_path=REMOTE_F5_REFERENCE_DIR,
        ignore=REFERENCE_REPO_IGNORE,
    )
)


@dataclass
class TrainConfig:
    dataset_path: str = DEFAULT_DATASET_PATH
    output_root: str = f"{VOLUME_MOUNT_PATH}/runs"
    job_family: str = DEFAULT_JOB_FAMILY
    job_name: str = DEFAULT_JOB_NAME
    metadata_filename: str = "metadata.csv"
    audio_column: str = "filename"
    text_column: str = "text"
    duration_column: str = ""
    min_duration_seconds: float = DEFAULT_MIN_DURATION_SECONDS
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    base_config: str = DEFAULT_BASE_CONFIG
    epochs: int = 30
    learning_rate: float = 1.0e-5
    use_lora: bool = False
    sample_every_epochs: int = 1
    sample_every_updates: int = 500
    sample_steps: int = 24
    keep_last_n_checkpoints: int | None = None
    enable_checkpoint_sampling: bool = True
    enable_wandb_checkpoint_previews: bool = False
    checkpoint_preview_text: str = DEFAULT_CHECKPOINT_PREVIEW_TEXT
    checkpoint_preview_reference_index: int = 0
    checkpoint_preview_nfe_steps: int = 32
    checkpoint_preview_speed: float = 1.0
    checkpoint_preview_cfg_strength: float = 2.0
    checkpoint_preview_start_epoch: int = 1
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_run_name: str | None = None
    base_checkpoint_path: str = ""
    seed: int = 42


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_slug() -> str:
    return datetime.utcnow().strftime("%B-%d-%Y_%I+%M%p")


def _short_lr_string(value: float) -> str:
    text = f"{value:.0e}"
    return text.replace("e-0", "em").replace("e-", "em").replace("e+0", "ep").replace("e+", "ep")


def _dataset_label(dataset_path: str) -> str:
    name = Path(dataset_path).name.strip() or "dataset"
    return name.replace("sna-manasseh-", "m").replace("-raw", "")


def _run_dir(config: TrainConfig, total_samples: int) -> Path:
    run_id = uuid.uuid4().hex[:7]
    mode = "lora" if config.use_lora else "full"
    stem = (
        f"{config.job_name}"
        f"-{_dataset_label(config.dataset_path)}"
        f"-n{total_samples}"
        f"-{mode}"
        f"-lr{_short_lr_string(config.learning_rate)}"
        f"-ep{config.epochs}"
    )
    return Path(config.output_root) / config.job_family / f"{stem}-{_timestamp_slug()}-{run_id}"


def _configure_runtime_environment() -> None:
    os.environ["HF_HOME"] = str(REMOTE_HF_ROOT)
    os.environ["HF_DATASETS_CACHE"] = str(REMOTE_HF_ROOT / "datasets")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(REMOTE_HF_ROOT / "hub")
    os.environ["TORCH_HOME"] = str(REMOTE_TORCH_ROOT)

    for key in ("WANDB_API_KEY", "HF_TOKEN", "HF_USERNAME"):
        if key in os.environ:
            os.environ[key] = os.environ[key].strip()

    for path in (
        Path(VOLUME_MOUNT_PATH),
        REMOTE_CACHE_ROOT,
        REMOTE_HF_ROOT,
        REMOTE_HF_ROOT / "datasets",
        REMOTE_HF_ROOT / "hub",
        REMOTE_TORCH_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _clean_text(text: Any) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    import yaml

    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _ensure_vocab_file(prep_dir: Path) -> Path:
    vocab_path = prep_dir / "vocab.txt"
    if vocab_path.exists():
        return vocab_path

    from huggingface_hub import hf_hub_download

    local_candidates = [
        Path(REMOTE_F5_UPSTREAM_DIR) / "data" / "Emilia_ZH_EN_pinyin" / "vocab.txt",
        Path(REMOTE_F5_UPSTREAM_DIR) / "ckpts" / "F5TTS_v1_Base" / "vocab.txt",
        Path(REMOTE_F5_UPSTREAM_DIR) / "F5TTS_v1_Base" / "vocab.txt",
    ]
    for candidate in local_candidates:
        if candidate.exists():
            shutil.copy2(candidate, vocab_path)
            return vocab_path

    downloaded = hf_hub_download(
        repo_id="SWivid/F5-TTS",
        filename="F5TTS_v1_Base/vocab.txt",
    )
    shutil.copy2(downloaded, vocab_path)
    return vocab_path


def _get_audio_duration(audio_path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(audio_path))
    return float(info.frames) / float(info.samplerate)


def _prepare_f5tts_format(metadata_csv: Path, output_dir: Path, vocab_path: Path | None = None) -> None:
    from datasets.arrow_writer import ArrowWriter

    output_dir.mkdir(parents=True, exist_ok=True)
    if vocab_path is not None and vocab_path.exists():
        shutil.copy2(vocab_path, output_dir / "vocab.txt")

    with open(metadata_csv, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))

    durations: list[float] = []
    raw_arrow_path = output_dir / "raw.arrow"
    with ArrowWriter(path=str(raw_arrow_path)) as writer:
        for row in rows:
            full_path = (metadata_csv.parent / row["audio_file"]).resolve()
            if not full_path.exists():
                continue

            duration_raw = row.get("duration")
            duration = None
            if duration_raw not in (None, ""):
                try:
                    duration = round(float(duration_raw), 4)
                except (TypeError, ValueError):
                    duration = None
            if duration is None:
                duration = round(_get_audio_duration(full_path), 4)

            writer.write(
                {
                    "audio_path": str(full_path),
                    "text": row["text"],
                    "duration": duration,
                }
            )
            durations.append(duration)
        writer.finalize()

    (output_dir / "duration.json").write_text(
        json.dumps({"duration": durations}, indent=2),
        encoding="utf-8",
    )


def _resolve_audio_path(dataset_root: Path, raw_path: str) -> Path:
    candidate = Path(str(raw_path).strip())
    if candidate.is_absolute() and candidate.exists():
        return candidate

    rooted = dataset_root / candidate
    if rooted.exists():
        return rooted

    basename = dataset_root / candidate.name
    if basename.exists():
        return basename

    return rooted


def _prepared_dataset_dir(dataset_root: Path) -> Path:
    return dataset_root / "f5_prepared" / "default"


def _prepared_dataset_exists(prep_dir: Path) -> bool:
    required = [
        prep_dir / "metadata.csv",
        prep_dir / "raw.arrow",
        prep_dir / "duration.json",
        prep_dir / "vocab.txt",
        prep_dir / "prep_summary.json",
    ]
    return all(path.exists() for path in required)


def _prepare_dataset(config: TrainConfig) -> dict[str, Any]:
    import soundfile as sf

    dataset_root = Path(config.dataset_path)
    metadata_path = dataset_root / config.metadata_filename
    if not metadata_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")

    prep_dir = _prepared_dataset_dir(dataset_root)
    prep_dir.mkdir(parents=True, exist_ok=True)
    metadata_csv = prep_dir / "metadata.csv"

    kept_rows: list[dict[str, Any]] = []
    blank_filename_rows = 0
    empty_transcript_rows = 0
    missing_audio_rows = 0
    too_short_duration_rows = 0
    too_long_duration_rows = 0

    with open(metadata_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_columns = {config.audio_column, config.text_column}
        if config.duration_column:
            required_columns.add(config.duration_column)
        missing_columns = sorted(required_columns - set(reader.fieldnames or []))
        if missing_columns:
            raise ValueError(f"Dataset metadata is missing required columns: {missing_columns}")

        for row in reader:
            filename = str(row.get(config.audio_column, "")).strip()
            if not filename:
                blank_filename_rows += 1
                continue

            text = _clean_text(row.get(config.text_column, ""))
            if not text:
                empty_transcript_rows += 1
                continue

            audio_path = _resolve_audio_path(dataset_root, filename)
            if not audio_path.exists() or audio_path.is_dir():
                missing_audio_rows += 1
                continue

            duration_value = row.get(config.duration_column, "") if config.duration_column else ""
            try:
                duration_seconds = float(duration_value) if str(duration_value).strip() else None
            except ValueError:
                duration_seconds = None
            if duration_seconds is None:
                info = sf.info(str(audio_path))
                duration_seconds = float(info.frames) / float(info.samplerate)

            if duration_seconds < config.min_duration_seconds:
                too_short_duration_rows += 1
                continue
            if duration_seconds > config.max_duration_seconds:
                too_long_duration_rows += 1
                continue

            kept_rows.append(
                {
                    "audio_file": os.path.relpath(audio_path, prep_dir),
                    "text": text,
                    "duration": round(duration_seconds, 4),
                }
            )

    if not kept_rows:
        raise RuntimeError("No valid clips remained after F5 dataset preparation.")

    with open(metadata_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|")
        writer.writerow(["audio_file", "text", "duration"])
        for row in kept_rows:
            writer.writerow([row["audio_file"], row["text"], row["duration"]])

    vocab_path = _ensure_vocab_file(prep_dir)
    vocab_arg: Path | None = vocab_path
    try:
        if vocab_path.resolve() == (prep_dir / "vocab.txt").resolve():
            vocab_arg = None
    except FileNotFoundError:
        pass

    _prepare_f5tts_format(metadata_csv=metadata_csv, output_dir=prep_dir, vocab_path=vocab_arg)

    total_duration_hours = round(sum(float(row["duration"]) for row in kept_rows) / 3600.0, 4)
    summary = {
        "dataset_root": str(dataset_root),
        "prepared_dataset_dir": str(prep_dir),
        "metadata_source": str(metadata_path),
        "audio_column": config.audio_column,
        "text_column": config.text_column,
        "duration_column": config.duration_column or None,
        "rows_written": len(kept_rows),
        "total_duration_hours": total_duration_hours,
        "blank_filename_rows": blank_filename_rows,
        "empty_transcript_rows": empty_transcript_rows,
        "missing_audio_rows": missing_audio_rows,
        "too_short_duration_rows": too_short_duration_rows,
        "too_long_duration_rows": too_long_duration_rows,
        "created_at": _utc_now(),
        "sample_rows": kept_rows[:5],
    }
    _write_json(prep_dir / "prep_summary.json", summary)
    return summary


def _load_prepared_rows(prep_dir: Path) -> list[dict[str, Any]]:
    metadata_path = prep_dir / "metadata.csv"
    duration_path = prep_dir / "duration.json"
    if not metadata_path.exists() or not duration_path.exists():
        raise FileNotFoundError(f"Prepared dataset incomplete under {prep_dir}")

    with open(metadata_path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))
    durations = json.loads(duration_path.read_text(encoding="utf-8")).get("duration", [])

    prepared_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        full_audio_path = (prep_dir / row["audio_file"]).resolve()
        if not full_audio_path.exists():
            continue
        duration = float(durations[index]) if index < len(durations) else None
        prepared_rows.append(
            {
                "index": index,
                "audio_path": str(full_audio_path),
                "text": _clean_text(row.get("text", "")),
                "duration": duration,
            }
        )
    if not prepared_rows:
        raise RuntimeError(f"No valid prepared rows found in {metadata_path}")
    return prepared_rows


def _pick_reference_sample(prepared_rows: list[dict[str, Any]]) -> dict[str, Any]:
    preferred = [
        row
        for row in prepared_rows
        if row["text"] and row["duration"] is not None and 3.0 <= row["duration"] <= 12.0
    ]
    return preferred[0] if preferred else prepared_rows[0]


def _recommended_batch_frames(prep_dir: Path, base_frames: int) -> int:
    duration_path = prep_dir / "duration.json"
    if not duration_path.exists():
        return base_frames

    durations = json.loads(duration_path.read_text(encoding="utf-8")).get("duration", [])
    valid = [float(value) for value in durations if value]
    if not valid:
        return base_frames

    max_duration = max(valid)
    required_frames = math.ceil(max_duration * SAMPLE_RATE / HOP_LENGTH)
    return max(base_frames, required_frames)


def _estimate_updates_per_epoch(prep_dir: Path, batch_size_per_gpu: int, max_samples: int) -> int:
    duration_path = prep_dir / "duration.json"
    if not duration_path.exists():
        return 0

    durations = json.loads(duration_path.read_text(encoding="utf-8")).get("duration", [])
    frame_lengths = sorted(
        (
            math.ceil(float(duration) * SAMPLE_RATE / HOP_LENGTH)
            for duration in durations
            if float(duration) > 0
        ),
        reverse=True,
    )
    if not frame_lengths:
        return 0

    batches = 0
    current_frames = 0
    current_count = 0
    for frame_length in frame_lengths:
        if current_count > 0 and (
            current_frames + frame_length > batch_size_per_gpu or current_count + 1 > max_samples
        ):
            batches += 1
            current_frames = 0
            current_count = 0

        current_frames += frame_length
        current_count += 1

    if current_count > 0:
        batches += 1
    return batches


def _iter_saved_checkpoints(checkpoints_dir: Path) -> list[Path]:
    candidates = list(checkpoints_dir.glob("model_[0-9]*.pt"))
    candidates.extend(checkpoints_dir.glob("model_[0-9]*.safetensors"))
    return sorted(candidates, key=lambda path: path.name)


def _parse_checkpoint_step(path: Path) -> int | None:
    stem = path.stem
    if stem == "model_last":
        return None
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else None


def _wait_for_stable_file(path: Path, max_wait_seconds: int = 120) -> None:
    deadline = time.time() + max_wait_seconds
    previous_size = -1
    while time.time() < deadline:
        if not path.exists():
            time.sleep(2)
            continue
        current_size = path.stat().st_size
        if current_size > 0 and current_size == previous_size:
            return
        previous_size = current_size
        time.sleep(2)
    raise TimeoutError(f"Checkpoint file did not stabilize in time: {path}")


def _wait_for_loadable_checkpoint(path: Path, max_wait_seconds: int = 180) -> None:
    import torch

    deadline = time.time() + max_wait_seconds
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            torch.load(path, map_location="cpu", weights_only=False)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(3)
    raise TimeoutError(f"Checkpoint did not become loadable in time: {path}") from last_error


def _create_sampling_checkpoint_snapshot(source_checkpoint: Path, run_dir: Path, checkpoint_label: str) -> Path:
    snapshot_dir = run_dir / "sampling_checkpoints"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    suffix = source_checkpoint.suffix or ".pt"
    destination = snapshot_dir / f"{checkpoint_label}{suffix}"
    shutil.copy2(source_checkpoint, destination)
    _wait_for_stable_file(destination, max_wait_seconds=30)
    _wait_for_loadable_checkpoint(destination, max_wait_seconds=60)
    return destination


def _write_generated_config(
    *,
    config: TrainConfig,
    prep_dir: Path,
    run_dir: Path,
    base_checkpoint_path: Path | None,
) -> tuple[Path, Path, str, int]:
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    base_config_path = Path(REMOTE_F5_REFERENCE_DIR) / config.base_config
    payload = _load_yaml(base_config_path)

    effective_wandb_run_name = config.wandb_run_name or run_dir.name
    logger_type = "wandb" if os.getenv("WANDB_API_KEY") else "tensorboard"

    payload["exp_name"] = run_dir.name
    payload["output_dir"] = str(checkpoints_dir)

    dataset_cfg = payload.setdefault("dataset", {})
    dataset_cfg["name"] = run_dir.name
    dataset_cfg["dir"] = str(prep_dir)
    dataset_cfg["metadata"] = "metadata.csv"
    dataset_cfg["sample_rate"] = SAMPLE_RATE

    model_cfg = payload.setdefault("model", {})
    model_cfg["vocab_path"] = str(prep_dir / "vocab.txt")
    model_cfg["use_lora"] = config.use_lora
    if base_checkpoint_path is not None:
        model_cfg["pretrained_ckpt"] = str(base_checkpoint_path)

    training_cfg = payload.setdefault("training", {})
    training_cfg["epochs"] = config.epochs
    training_cfg["learning_rate"] = config.learning_rate
    training_cfg["batch_size_per_gpu"] = _recommended_batch_frames(
        prep_dir,
        int(training_cfg.get("batch_size_per_gpu", 1600)),
    )
    max_samples = int(training_cfg.get("max_samples", 64))
    estimated_updates_per_epoch = _estimate_updates_per_epoch(
        prep_dir=prep_dir,
        batch_size_per_gpu=int(training_cfg["batch_size_per_gpu"]),
        max_samples=max_samples,
    )

    logging_cfg = payload.setdefault("logging", {})
    logging_cfg["type"] = logger_type
    logging_cfg["wandb_project"] = config.wandb_project
    logging_cfg["wandb_run_name"] = effective_wandb_run_name

    checkpoint_cfg = payload.setdefault("checkpoint", {})
    effective_save_per_updates = config.sample_every_updates
    if config.sample_every_epochs > 0 and estimated_updates_per_epoch > 0:
        effective_save_per_updates = max(
            estimated_updates_per_epoch * config.sample_every_epochs,
            1,
        )
    checkpoint_cfg["save_per_updates"] = effective_save_per_updates
    checkpoint_cfg["last_per_steps"] = max(
        int(checkpoint_cfg.get("last_per_steps", effective_save_per_updates)),
        effective_save_per_updates,
    )
    if config.keep_last_n_checkpoints is not None:
        checkpoint_cfg["keep_last_n"] = max(int(config.keep_last_n_checkpoints), 0)

    payload["preview"] = {
        "enabled": bool(config.enable_wandb_checkpoint_previews),
        "text": config.checkpoint_preview_text,
        "reference_index": int(config.checkpoint_preview_reference_index),
        "nfe_steps": int(config.checkpoint_preview_nfe_steps),
        "speed": float(config.checkpoint_preview_speed),
        "cfg_strength": float(config.checkpoint_preview_cfg_strength),
        "start_epoch": max(int(config.checkpoint_preview_start_epoch), 1),
    }

    generated_config_path = run_dir / "config.generated.yaml"
    _dump_yaml(generated_config_path, payload)
    return generated_config_path, checkpoints_dir, logger_type, estimated_updates_per_epoch


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 2,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def generate_checkpoint_samples(
    run_dir: str,
    checkpoint_path: str,
    checkpoint_label: str,
    dataset_path: str,
    sample_sentences: list[str] | None = None,
    sample_steps: int = 24,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    _configure_runtime_environment()
    os.chdir(REMOTE_F5_REFERENCE_DIR)
    if REMOTE_F5_REFERENCE_DIR not in sys.path:
        sys.path.insert(0, REMOTE_F5_REFERENCE_DIR)

    import scripts.inference as inference_module

    inference_module.normalize_swahili_text = _clean_text

    run_dir_path = Path(run_dir)
    prep_dir = _prepared_dataset_dir(Path(dataset_path))
    sample_dir = run_dir_path / "checkpoint_samples" / checkpoint_label
    sample_dir.mkdir(parents=True, exist_ok=True)

    resolved_checkpoint = Path(checkpoint_path)
    if not resolved_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found for sampling: {resolved_checkpoint}")

    prepared_rows = _load_prepared_rows(prep_dir)
    reference = _pick_reference_sample(prepared_rows)
    vocab_path = prep_dir / "vocab.txt"
    engine = inference_module.SautiInference(
        checkpoint_path=str(resolved_checkpoint),
        vocab_path=str(vocab_path),
        use_ema=False,
    )

    manifest_rows: list[dict[str, Any]] = []
    for index, sentence in enumerate(sample_sentences or list(DEFAULT_SAMPLE_SENTENCES), start=1):
        cleaned_sentence = _clean_text(sentence)
        file_name = f"sample_{index:02d}.wav"
        output_path = sample_dir / file_name
        effective_seed = seed + index - 1

        engine.generate(
            text=cleaned_sentence,
            ref_audio_path=reference["audio_path"],
            ref_text=reference["text"],
            output_path=str(output_path),
            nfe_steps=sample_steps,
            cfg_strength=cfg_strength,
            speed=speed,
            seed=effective_seed,
        )

        manifest_rows.append(
            {
                "checkpoint_label": checkpoint_label,
                "checkpoint_path": str(resolved_checkpoint),
                "sentence_index": index,
                "text": cleaned_sentence,
                "reference_audio_path": reference["audio_path"],
                "reference_text": reference["text"],
                "output_path": str(output_path),
            }
        )

    _write_json(sample_dir / "manifest.json", {"rows": manifest_rows})
    volume.commit()
    return {
        "checkpoint_label": checkpoint_label,
        "checkpoint_path": str(resolved_checkpoint),
        "sample_dir": str(sample_dir),
        "num_samples": len(manifest_rows),
    }


def _copy_final_model_artifacts(checkpoints_dir: Path, run_dir: Path, prep_dir: Path) -> dict[str, str] | None:
    final_checkpoint = checkpoints_dir / "model_last.pt"
    if not final_checkpoint.exists():
        return None

    final_model_dir = run_dir / "final_model"
    final_model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_checkpoint, final_model_dir / "model_last.pt")

    vocab_path = prep_dir / "vocab.txt"
    if vocab_path.exists():
        shutil.copy2(vocab_path, final_model_dir / "vocab.txt")

    try:
        prepared_rows = _load_prepared_rows(prep_dir)
        reference = prepared_rows[0] if prepared_rows else None
    except Exception:
        reference = None

    reference_audio_path = ""
    reference_text_path = ""
    if reference is not None:
        reference_audio_target = final_model_dir / "reference.wav"
        shutil.copy2(reference["audio_path"], reference_audio_target)
        reference_audio_path = str(reference_audio_target)

        reference_text_target = final_model_dir / "reference.txt"
        reference_text_target.write_text(reference["text"], encoding="utf-8")
        reference_text_path = str(reference_text_target)

        _write_json(
            final_model_dir / "reference.json",
            {
                "index": reference["index"],
                "audio_path": reference_audio_path,
                "text_path": reference_text_path,
                "text": reference["text"],
                "duration": reference["duration"],
            },
        )

    return {
        "final_model_dir": str(final_model_dir),
        "final_checkpoint_path": str(final_model_dir / "model_last.pt"),
        "reference_audio_path": reference_audio_path or None,
        "reference_text_path": reference_text_path or None,
    }


def _finish_wandb_if_active() -> None:
    try:
        import wandb

        if getattr(wandb, "run", None) is not None:
            wandb.finish()
    except Exception:
        pass


def _run_training(config: TrainConfig) -> dict[str, Any]:
    _configure_runtime_environment()
    dataset_root = Path(config.dataset_path)
    prep_dir = _prepared_dataset_dir(dataset_root)

    if _prepared_dataset_exists(prep_dir):
        prep_summary = json.loads((prep_dir / "prep_summary.json").read_text(encoding="utf-8"))
    else:
        prep_summary = _prepare_dataset(config)

    total_samples = int(prep_summary["rows_written"])
    run_dir = _run_dir(config, total_samples)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"

    resolved_base_checkpoint = Path(config.base_checkpoint_path).expanduser() if config.base_checkpoint_path.strip() else None
    if resolved_base_checkpoint is not None and not resolved_base_checkpoint.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {resolved_base_checkpoint}")

    generated_config_path, checkpoints_dir, logger_type, estimated_updates_per_epoch = _write_generated_config(
        config=config,
        prep_dir=prep_dir,
        run_dir=run_dir,
        base_checkpoint_path=resolved_base_checkpoint,
    )

    summary: dict[str, Any] = {
        **asdict(config),
        "run_dir": str(run_dir),
        "prepared_dataset_dir": str(prep_dir),
        "prep_summary": prep_summary,
        "generated_config": str(generated_config_path),
        "checkpoints_dir": str(checkpoints_dir),
        "resolved_base_checkpoint_path": str(resolved_base_checkpoint) if resolved_base_checkpoint else None,
        "logger_type": logger_type,
        "estimated_updates_per_epoch": estimated_updates_per_epoch,
        "sample_sentences": list(DEFAULT_SAMPLE_SENTENCES),
        "status": "running",
        "started_at": _utc_now(),
    }

    seen_checkpoint_steps: set[int] = set()
    sample_calls: list[Any] = []

    try:
        os.chdir(REMOTE_F5_REFERENCE_DIR)
        cmd = [
            sys.executable,
            str(Path(REMOTE_F5_REFERENCE_DIR) / "scripts" / "train.py"),
            "--config",
            str(generated_config_path),
        ]
        summary["train_command"] = cmd
        process = subprocess.Popen(cmd, cwd=REMOTE_F5_REFERENCE_DIR)

        while True:
            for checkpoint_path in _iter_saved_checkpoints(checkpoints_dir):
                step = _parse_checkpoint_step(checkpoint_path)
                if step is None or step in seen_checkpoint_steps:
                    continue
                _wait_for_stable_file(checkpoint_path)
                _wait_for_loadable_checkpoint(checkpoint_path)
                volume.commit()
                seen_checkpoint_steps.add(step)
                if config.enable_checkpoint_sampling:
                    checkpoint_label = f"step_{step:07d}"
                    snapshot_checkpoint = _create_sampling_checkpoint_snapshot(
                        checkpoint_path,
                        run_dir,
                        checkpoint_label,
                    )
                    sample_calls.append(
                        generate_checkpoint_samples.spawn(
                            run_dir=str(run_dir),
                            checkpoint_path=str(snapshot_checkpoint),
                            checkpoint_label=checkpoint_label,
                            dataset_path=config.dataset_path,
                            sample_sentences=list(DEFAULT_SAMPLE_SENTENCES),
                            sample_steps=config.sample_steps,
                            seed=config.seed,
                        )
                    )

            return_code = process.poll()
            if return_code is not None:
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, cmd)
                break
            time.sleep(15)

        final_checkpoint = checkpoints_dir / "model_last.pt"
        if final_checkpoint.exists() and config.enable_checkpoint_sampling:
            _wait_for_stable_file(final_checkpoint)
            _wait_for_loadable_checkpoint(final_checkpoint)
            volume.commit()
            snapshot_checkpoint = _create_sampling_checkpoint_snapshot(
                final_checkpoint,
                run_dir,
                "final",
            )
            sample_calls.append(
                generate_checkpoint_samples.spawn(
                    run_dir=str(run_dir),
                    checkpoint_path=str(snapshot_checkpoint),
                    checkpoint_label="final",
                    dataset_path=config.dataset_path,
                    sample_sentences=list(DEFAULT_SAMPLE_SENTENCES),
                    sample_steps=config.sample_steps,
                    seed=config.seed,
                )
            )

        if config.enable_checkpoint_sampling:
            sample_results = []
            sample_errors = []
            for call in sample_calls:
                try:
                    sample_results.append(call.get())
                except Exception as exc:
                    sample_errors.append(str(exc))
            summary["checkpoint_sample_jobs"] = sample_results
            if sample_errors:
                summary["checkpoint_sample_errors"] = sample_errors

        final_model_info = _copy_final_model_artifacts(checkpoints_dir, run_dir, prep_dir)
        if final_model_info:
            summary.update(final_model_info)

        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        raise
    finally:
        summary["finished_at"] = _utc_now()
        _write_json(summary_path, summary)
        _finish_wandb_if_active()
        volume.commit()

    return summary


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 12,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def run_job(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _run_training(TrainConfig(**(config or {})))


@app.local_entrypoint()
def main(
    dataset_path: str = DEFAULT_DATASET_PATH,
    output_root: str = f"{VOLUME_MOUNT_PATH}/runs",
    job_family: str = DEFAULT_JOB_FAMILY,
    job_name: str = DEFAULT_JOB_NAME,
    epochs: int = 30,
    learning_rate: float = 1.0e-5,
    base_checkpoint_path: str = "",
    use_lora: bool = False,
    sample_every_epochs: int = 1,
    sample_every_updates: int = 500,
    keep_last_n_checkpoints: int = 5,
    enable_checkpoint_sampling: bool = True,
    enable_wandb_checkpoint_previews: bool = False,
    checkpoint_preview_text: str = DEFAULT_CHECKPOINT_PREVIEW_TEXT,
    checkpoint_preview_reference_index: int = 0,
    checkpoint_preview_nfe_steps: int = 32,
    checkpoint_preview_speed: float = 1.0,
    checkpoint_preview_cfg_strength: float = 2.0,
    checkpoint_preview_start_epoch: int = 1,
    metadata_filename: str = "metadata.csv",
    audio_column: str = "filename",
    text_column: str = "text",
    duration_column: str = "",
    wandb_project: str = DEFAULT_WANDB_PROJECT,
) -> None:
    result = run_job.remote(
        config={
            "dataset_path": dataset_path,
            "output_root": output_root,
            "job_family": job_family,
            "job_name": job_name,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "base_checkpoint_path": base_checkpoint_path,
            "use_lora": use_lora,
            "sample_every_epochs": sample_every_epochs,
            "sample_every_updates": sample_every_updates,
            "keep_last_n_checkpoints": keep_last_n_checkpoints,
            "enable_checkpoint_sampling": enable_checkpoint_sampling,
            "enable_wandb_checkpoint_previews": enable_wandb_checkpoint_previews,
            "checkpoint_preview_text": checkpoint_preview_text,
            "checkpoint_preview_reference_index": checkpoint_preview_reference_index,
            "checkpoint_preview_nfe_steps": checkpoint_preview_nfe_steps,
            "checkpoint_preview_speed": checkpoint_preview_speed,
            "checkpoint_preview_cfg_strength": checkpoint_preview_cfg_strength,
            "checkpoint_preview_start_epoch": checkpoint_preview_start_epoch,
            "metadata_filename": metadata_filename,
            "audio_column": audio_column,
            "text_column": text_column,
            "duration_column": duration_column,
            "wandb_project": wandb_project,
        }
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
