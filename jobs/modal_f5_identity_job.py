from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal


APP_NAME = "shona-f5-tts-identity-lora"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"
LOCAL_BASE_HELPER_FILE = str(Path(__file__).resolve().parent / "modal_f5_job.py")
LOCAL_F5_REFERENCE_REPO = str(Path(__file__).resolve().parent.parent / "f5_runtime")
REMOTE_BASE_HELPER_FILE = "/root/modal_f5_job.py"
REMOTE_F5_REFERENCE_DIR = "/opt/sna-f5-tts-ref"
REMOTE_F5_UPSTREAM_DIR = "/opt/F5-TTS"
F5_TTS_REPO = "https://github.com/SWivid/F5-TTS.git"
F5_TTS_REF = "1.1.10"

DEFAULT_DATASET_PATH = f"{VOLUME_MOUNT_PATH}/datasets/sna-manasseh-150-raw"
DEFAULT_OUTPUT_ROOT = f"{VOLUME_MOUNT_PATH}/runs"
DEFAULT_JOB_FAMILY = "shona_f5_tts_identity"
DEFAULT_JOB_NAME = "shona_f5_tts_identity"
DEFAULT_WANDB_PROJECT = "f5-tts-shona-finetuning"
DEFAULT_MIN_DURATION_SECONDS = 1.0
DEFAULT_MAX_DURATION_SECONDS = 15.0
DEFAULT_BASE_CONFIG = "configs/finetune_lora.yaml"
DEFAULT_BASE_JOB_FAMILY = "shona_f5_tts_hf"
DEFAULT_BASE_CHECKPOINT_SUBPATH = "final_model/model_last.pt"
DEFAULT_CHECKPOINT_PREVIEW_TEXT = (
    "Mangwanani shamwari yangu, ndafara kukuwona nhasi. "
    "Ndaida kukubvunza kuti zvinhu zvirisei kubasa uye mhuri yakasimba here, "
    "tinogona kusangana manheru here? tigoronga svondo nemafaro patinenge tapedza kunamata."
)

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
class IdentityTrainConfig:
    dataset_path: str = DEFAULT_DATASET_PATH
    output_root: str = DEFAULT_OUTPUT_ROOT
    job_family: str = DEFAULT_JOB_FAMILY
    job_name: str = DEFAULT_JOB_NAME
    metadata_filename: str = "metadata.csv"
    audio_column: str = "filename"
    text_column: str = "text"
    duration_column: str = ""
    min_duration_seconds: float = DEFAULT_MIN_DURATION_SECONDS
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    base_config: str = DEFAULT_BASE_CONFIG
    epochs: int = 18
    learning_rate: float = 2.0e-5
    use_lora: bool = True
    sample_every_epochs: int = 2
    sample_every_updates: int = 1200
    sample_steps: int = 32
    keep_last_n_checkpoints: int = 30
    enable_checkpoint_sampling: bool = False
    enable_wandb_checkpoint_previews: bool = True
    checkpoint_preview_text: str = DEFAULT_CHECKPOINT_PREVIEW_TEXT
    checkpoint_preview_reference_index: int = 1
    checkpoint_preview_nfe_steps: int = 32
    checkpoint_preview_speed: float = 1.0
    checkpoint_preview_cfg_strength: float = 2.0
    checkpoint_preview_start_epoch: int = 1
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_run_name: str | None = None
    base_checkpoint_path: str = ""
    seed: int = 42
    base_job_family: str = DEFAULT_BASE_JOB_FAMILY
    base_checkpoint_subpath: str = DEFAULT_BASE_CHECKPOINT_SUBPATH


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


def _latest_run_dir(job_family: str) -> Path:
    family_dir = Path(VOLUME_MOUNT_PATH) / "runs" / job_family
    candidates = [path for path in family_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories found under {family_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_base_checkpoint(config: IdentityTrainConfig) -> Path:
    if config.base_checkpoint_path.strip():
        resolved = Path(config.base_checkpoint_path.strip())
    else:
        resolved = _latest_run_dir(config.base_job_family) / config.base_checkpoint_subpath

    if not resolved.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {resolved}")
    return resolved


def _run_identity_training(config: IdentityTrainConfig) -> dict[str, Any]:
    base = _load_base_module()
    base._configure_runtime_environment()

    resolved_base_checkpoint = _resolve_base_checkpoint(config)
    base_train_fields = set(base.TrainConfig.__dataclass_fields__.keys())
    config_payload = config.__dict__.copy()
    config_payload["base_checkpoint_path"] = str(resolved_base_checkpoint)
    base_config = {key: value for key, value in config_payload.items() if key in base_train_fields}

    train_summary = base._run_training(base.TrainConfig(**base_config))
    train_summary["identity_adaptation"] = {
        "base_job_family": config.base_job_family,
        "resolved_base_checkpoint_path": str(resolved_base_checkpoint),
        "mode": "lora",
        "dataset_path": config.dataset_path,
    }
    run_dir = Path(train_summary["run_dir"])
    base._write_json(run_dir / "identity_adaptation.json", train_summary["identity_adaptation"])
    return train_summary


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 12,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def run_job(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _run_identity_training(IdentityTrainConfig(**(config or {})))


@app.local_entrypoint()
def main(
    dataset_path: str = DEFAULT_DATASET_PATH,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    job_family: str = DEFAULT_JOB_FAMILY,
    job_name: str = DEFAULT_JOB_NAME,
    epochs: int = 18,
    learning_rate: float = 2.0e-5,
    base_checkpoint_path: str = "",
    base_job_family: str = DEFAULT_BASE_JOB_FAMILY,
    base_checkpoint_subpath: str = DEFAULT_BASE_CHECKPOINT_SUBPATH,
    use_lora: bool = True,
    sample_every_epochs: int = 2,
    sample_every_updates: int = 1200,
    keep_last_n_checkpoints: int = 30,
    enable_checkpoint_sampling: bool = False,
    enable_wandb_checkpoint_previews: bool = True,
    checkpoint_preview_text: str = DEFAULT_CHECKPOINT_PREVIEW_TEXT,
    checkpoint_preview_reference_index: int = 1,
    checkpoint_preview_nfe_steps: int = 32,
    checkpoint_preview_speed: float = 1.0,
    checkpoint_preview_cfg_strength: float = 2.0,
    checkpoint_preview_start_epoch: int = 1,
    metadata_filename: str = "metadata.csv",
    audio_column: str = "filename",
    text_column: str = "text",
    duration_column: str = "",
    min_duration_seconds: float = DEFAULT_MIN_DURATION_SECONDS,
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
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
            "base_job_family": base_job_family,
            "base_checkpoint_subpath": base_checkpoint_subpath,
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
            "min_duration_seconds": min_duration_seconds,
            "max_duration_seconds": max_duration_seconds,
            "wandb_project": wandb_project,
        }
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
