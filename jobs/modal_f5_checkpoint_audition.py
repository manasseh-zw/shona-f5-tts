from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


APP_NAME = "shona-f5-tts-checkpoint-audition"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"

LOCAL_F5_REFERENCE_REPO = str(Path(__file__).resolve().parent.parent / "f5_runtime")
REMOTE_F5_REFERENCE_DIR = "/opt/sna-f5-tts-ref"
REMOTE_F5_UPSTREAM_DIR = "/opt/F5-TTS"
F5_TTS_REPO = "https://github.com/SWivid/F5-TTS.git"
F5_TTS_REF = "1.1.10"

DEFAULT_DATASET_PATH = f"{VOLUME_MOUNT_PATH}/datasets/sna-manasseh-150-raw"
DEFAULT_JOB_FAMILY = "shona_f5_tts_identity"
DEFAULT_CHECKPOINTS_SUBDIR = "checkpoints"
DEFAULT_OUTPUT_SUBDIR = "samples/checkpoint_audition"
DEFAULT_TEXT = (
    "Mangwanani shamwari yangu, ndafara kukuwona nhasi. "
    "Ndaida kukubvunza kuti zvinhu zvirisei kubasa uye mhuri yakasimba here, "
    "tinogona kusangana manheru here? tigoronga svondo nemafaro patinenge tapedza kunamata."
)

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
        REMOTE_HF_ROOT,
        REMOTE_HF_ROOT / "datasets",
        REMOTE_HF_ROOT / "hub",
        REMOTE_TORCH_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _clean_text(text: Any) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _prepared_dataset_dir(dataset_root: Path) -> Path:
    return dataset_root / "f5_prepared" / "default"


def _load_prepared_rows(prep_dir: Path) -> list[dict[str, Any]]:
    import csv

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


def _pick_reference_sample(prepared_rows: list[dict[str, Any]], reference_index: int) -> dict[str, Any]:
    if 0 <= reference_index < len(prepared_rows):
        return prepared_rows[reference_index]
    preferred = [
        row
        for row in prepared_rows
        if row["text"] and row["duration"] is not None and 3.0 <= row["duration"] <= 15.0
    ]
    return preferred[0] if preferred else prepared_rows[0]


def _latest_run_dir(job_family: str) -> Path:
    family_dir = Path(VOLUME_MOUNT_PATH) / "runs" / job_family
    candidates = [path for path in family_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories found under {family_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _iter_checkpoints(checkpoints_dir: Path, include_final: bool) -> list[Path]:
    pattern = re.compile(r"model_(\d+)\.pt$")
    checkpoints: list[tuple[int, Path]] = []
    for path in checkpoints_dir.iterdir():
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))

    checkpoints.sort(key=lambda item: item[0])
    result = [path for _, path in checkpoints]
    if include_final:
        final_path = checkpoints_dir / "model_last.pt"
        if final_path.exists():
            result.append(final_path)
    if not result:
        raise FileNotFoundError(f"No checkpoints found under {checkpoints_dir}")
    return result


def _label_for_checkpoint(path: Path) -> str:
    if path.name == "model_last.pt":
        return "final"
    match = re.match(r"model_(\d+)\.pt$", path.name)
    if match:
        return f"step_{int(match.group(1)):07d}"
    return path.stem


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 4,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def run_audition(
    run_dir: str = "",
    job_family: str = DEFAULT_JOB_FAMILY,
    dataset_path: str = DEFAULT_DATASET_PATH,
    checkpoints_subdir: str = DEFAULT_CHECKPOINTS_SUBDIR,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    reference_index: int = 1,
    text: str = DEFAULT_TEXT,
    include_final: bool = True,
    nfe_steps: int = 32,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
    seed: int = 1234,
) -> dict[str, Any]:
    _configure_runtime_environment()
    os.chdir(REMOTE_F5_REFERENCE_DIR)
    if REMOTE_F5_REFERENCE_DIR not in sys.path:
        sys.path.insert(0, REMOTE_F5_REFERENCE_DIR)

    import scripts.inference as inference_module

    inference_module.normalize_swahili_text = _clean_text

    resolved_run_dir = Path(run_dir) if run_dir.strip() else _latest_run_dir(job_family)
    checkpoints_dir = resolved_run_dir / checkpoints_subdir
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")

    dataset_root = Path(dataset_path)
    prep_dir = _prepared_dataset_dir(dataset_root)
    prepared_rows = _load_prepared_rows(prep_dir)
    reference = _pick_reference_sample(prepared_rows, reference_index=reference_index)

    vocab_path = prep_dir / "vocab.txt"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Prepared vocab not found: {vocab_path}")

    audition_text = _clean_text(text)
    output_dir = resolved_run_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    checkpoints = _iter_checkpoints(checkpoints_dir, include_final=include_final)
    for index, checkpoint_path in enumerate(checkpoints, start=1):
        label = _label_for_checkpoint(checkpoint_path)
        output_path = output_dir / f"{index:02d}_{label}.wav"
        engine = inference_module.F5Inference(
            checkpoint_path=str(checkpoint_path),
            vocab_path=str(vocab_path),
            use_ema=False,
        )
        engine.generate(
            text=audition_text,
            ref_audio_path=reference["audio_path"],
            ref_text=reference["text"],
            output_path=str(output_path),
            nfe_steps=nfe_steps,
            cfg_strength=cfg_strength,
            speed=speed,
            seed=seed,
        )
        rows.append(
            {
                "index": index,
                "checkpoint_label": label,
                "checkpoint_path": str(checkpoint_path),
                "output_path": str(output_path),
            }
        )
        del engine

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(resolved_run_dir),
        "checkpoints_dir": str(checkpoints_dir),
        "dataset_path": str(dataset_root),
        "reference_index": reference["index"],
        "reference_audio_path": reference["audio_path"],
        "reference_text": reference["text"],
        "audition_text": audition_text,
        "samples_dir": str(output_dir),
        "nfe_steps": nfe_steps,
        "cfg_strength": cfg_strength,
        "speed": speed,
        "rows": rows,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    volume.commit()
    return manifest


@app.local_entrypoint()
def main(
    run_dir: str = "",
    job_family: str = DEFAULT_JOB_FAMILY,
    dataset_path: str = DEFAULT_DATASET_PATH,
    checkpoints_subdir: str = DEFAULT_CHECKPOINTS_SUBDIR,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    reference_index: int = 1,
    text: str = DEFAULT_TEXT,
    include_final: bool = True,
    nfe_steps: int = 32,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
    seed: int = 1234,
) -> None:
    payload = run_audition.remote(
        run_dir=run_dir,
        job_family=job_family,
        dataset_path=dataset_path,
        checkpoints_subdir=checkpoints_subdir,
        output_subdir=output_subdir,
        reference_index=reference_index,
        text=text,
        include_final=include_final,
        nfe_steps=nfe_steps,
        cfg_strength=cfg_strength,
        speed=speed,
        seed=seed,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
