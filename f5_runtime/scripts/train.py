#!/usr/bin/env python3
"""
F5 TTS — Training / Fine-tuning Script

Fine-tunes F5-TTS v1 Base on the WaxalNLP Swahili TTS dataset.
Supports:
- Full fine-tuning (best quality)
- LoRA fine-tuning (lower VRAM)
- Single GPU and multi-GPU (via accelerate)

Usage:
    # Single GPU
    python scripts/train.py --config configs/finetune_single_gpu.yaml

    # Multi-GPU (setup accelerate first: accelerate config)
    accelerate launch scripts/train.py --config configs/finetune_multi_gpu.yaml

    # LoRA (12GB VRAM)
    python scripts/train.py --config configs/finetune_lora.yaml

    # F5-TTS CLI (alternative - uses built-in F5-TTS trainer)
    python scripts/train.py --use_f5tts_cli \
        --dataset_dir data/waxal_swahili \
        --exp_name f5_tts
"""

import os
import sys
import argparse
import logging
import subprocess
import shutil
import json
import csv
import math
from collections import deque
from pathlib import Path
from typing import Any

import yaml
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sna_f5_tts.utils import setup_logging, seed_everything, count_parameters
from sna_f5_tts.model import F5TTS, F5TTSConfig
from sna_f5_tts.trainer import F5Trainer, TrainingConfig

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
HOP_LENGTH = 256


def _estimate_updates_per_epoch(
    dataset_dir: str,
    batch_size_per_gpu: int,
    max_samples: int,
) -> int:
    duration_path = os.path.join(dataset_dir, "duration.json")
    if not os.path.exists(duration_path):
        return 0

    with open(duration_path, "r", encoding="utf-8") as f:
        durations = json.load(f).get("duration", [])

    frame_lengths = sorted(
        (
            int(float(duration) * SAMPLE_RATE / HOP_LENGTH + 0.999999)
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
            current_frames + frame_length > batch_size_per_gpu
            or current_count + 1 > max_samples
        ):
            batches += 1
            current_frames = 0
            current_count = 0

        current_frames += frame_length
        current_count += 1

    if current_count > 0:
        batches += 1
    return batches


class _WandbMetricAdapter:
    def __init__(self, wandb_module, *, updates_per_epoch: int, total_epochs: int):
        self.wandb = wandb_module
        self.original_log = wandb_module.log
        self.updates_per_epoch = updates_per_epoch
        self.total_epochs = total_epochs
        self.loss_history_50: deque[float] = deque(maxlen=50)
        self.loss_history_200: deque[float] = deque(maxlen=200)
        self.loss_ema_50: float | None = None
        self.loss_ema_200: float | None = None
        self.best_loss: float | None = None

    @staticmethod
    def _ema(previous: float | None, value: float, window: int) -> float:
        alpha = 2.0 / (window + 1.0)
        if previous is None:
            return value
        return (alpha * value) + ((1.0 - alpha) * previous)

    def __call__(self, data=None, *args, **kwargs):
        payload = dict(data or {})
        step = kwargs.get("step")

        raw_loss = payload.get("train/loss")
        if raw_loss is not None:
            raw_loss = float(raw_loss)
            self.loss_history_50.append(raw_loss)
            self.loss_history_200.append(raw_loss)
            self.loss_ema_50 = self._ema(self.loss_ema_50, raw_loss, 50)
            self.loss_ema_200 = self._ema(self.loss_ema_200, raw_loss, 200)
            self.best_loss = raw_loss if self.best_loss is None else min(self.best_loss, raw_loss)

            payload["train/loss_raw"] = raw_loss
            payload["train/loss_avg_50"] = sum(self.loss_history_50) / len(self.loss_history_50)
            payload["train/loss_avg_200"] = sum(self.loss_history_200) / len(self.loss_history_200)
            payload["train/loss_ema_50"] = self.loss_ema_50
            payload["train/loss_ema_200"] = self.loss_ema_200
            payload["train/loss_best"] = self.best_loss

        if "train/lr" in payload:
            payload["optim/lr"] = float(payload["train/lr"])
        if "train/grad_norm" in payload:
            payload["optim/grad_norm"] = float(payload["train/grad_norm"])
        if "train/step_time" in payload:
            payload["system/step_time_seconds"] = float(payload["train/step_time"])

        if step is not None:
            payload["progress/update"] = int(step)
            if self.updates_per_epoch > 0:
                epoch_decimal = float(step) / float(self.updates_per_epoch)
                payload["progress/epoch_decimal"] = epoch_decimal
                payload["progress/epoch_index"] = min(int(epoch_decimal), self.total_epochs - 1)
                payload["progress/epoch_1_based"] = min(int(epoch_decimal) + 1, self.total_epochs)

        return self.original_log(payload, *args, **kwargs)


def _configure_wandb_metrics(trainer: F5Trainer, training_config: TrainingConfig) -> None:
    wandb_module = getattr(trainer, "writer", None)
    if trainer.config.logger_type != "wandb" or wandb_module is None:
        return
    if getattr(wandb_module, "_sna_metrics_wrapped", False):
        return

    updates_per_epoch = _estimate_updates_per_epoch(
        dataset_dir=training_config.dataset_dir,
        batch_size_per_gpu=training_config.batch_size_per_gpu,
        max_samples=training_config.max_samples,
    )

    adapter = _WandbMetricAdapter(
        wandb_module,
        updates_per_epoch=updates_per_epoch,
        total_epochs=training_config.epochs,
    )
    wandb_module.log = adapter
    wandb_module._sna_metrics_wrapped = True

    try:
        wandb_module.define_metric("progress/update")
        for metric_name in (
            "train/loss_raw",
            "train/loss_avg_50",
            "train/loss_avg_200",
            "train/loss_ema_50",
            "train/loss_ema_200",
            "train/loss_best",
            "optim/lr",
            "optim/grad_norm",
            "system/step_time_seconds",
            "progress/epoch_decimal",
            "progress/epoch_index",
            "progress/epoch_1_based",
            "samples/checkpoint_preview_epoch",
            "samples/checkpoint_preview_update",
        ):
            wandb_module.define_metric(metric_name, step_metric="progress/update")
    except Exception as exc:
        logger.warning(f"Could not define W&B metrics: {exc}")

    try:
        wandb_module.config.update(
            {
                "dataset_rows_estimate_per_epoch": updates_per_epoch,
                "dataset_dir": training_config.dataset_dir,
                "epochs": training_config.epochs,
                "batch_size_per_gpu": training_config.batch_size_per_gpu,
                "max_samples": training_config.max_samples,
                "log_per_updates": training_config.log_per_updates,
            },
            allow_val_change=True,
        )
    except Exception as exc:
        logger.warning(f"Could not update W&B config metadata: {exc}")


def _clean_text(text: Any) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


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
        audio_path = (prep_dir / row["audio_file"]).resolve()
        if not audio_path.exists():
            continue
        duration = float(durations[index]) if index < len(durations) else None
        prepared_rows.append(
            {
                "index": index,
                "audio_path": str(audio_path),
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


class _CheckpointPreviewLogger:
    def __init__(self, training_config: TrainingConfig, preview_config: dict[str, Any]):
        self.enabled = bool(preview_config.get("enabled"))
        self.training_config = training_config
        self.preview_config = preview_config
        self.output_dir = Path(training_config.output_dir) / "wandb_checkpoint_previews"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "manifest.jsonl"

        self.preview_text = _clean_text(preview_config.get("text", ""))
        self.reference_index = int(preview_config.get("reference_index", 0))
        self.nfe_steps = int(preview_config.get("nfe_steps", 32))
        self.speed = float(preview_config.get("speed", 1.0))
        self.cfg_strength = float(preview_config.get("cfg_strength", 2.0))
        self.start_epoch = max(int(preview_config.get("start_epoch", 1)), 1)

        self.updates_per_epoch = _estimate_updates_per_epoch(
            dataset_dir=training_config.dataset_dir,
            batch_size_per_gpu=training_config.batch_size_per_gpu,
            max_samples=training_config.max_samples,
        )

        prepared_rows = _load_prepared_rows(Path(training_config.dataset_dir))
        self.reference = _pick_reference_sample(prepared_rows, self.reference_index)
        self.vocab_path = Path(training_config.dataset_dir) / "vocab.txt"
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"Prepared vocab not found: {self.vocab_path}")

    def _epoch_for_update(self, update: int) -> int | None:
        if self.updates_per_epoch <= 0:
            return None
        return max(1, math.ceil(float(update) / float(self.updates_per_epoch)))

    def log(self, *, checkpoint_path: Path, checkpoint_label: str, update: int, last: bool) -> None:
        if not self.enabled:
            return

        epoch_number = self._epoch_for_update(update)
        if epoch_number is not None and epoch_number < self.start_epoch:
            return
        if not checkpoint_path.exists():
            return

        import scripts.inference as inference_module

        output_name = f"{checkpoint_label}.wav"
        output_path = self.output_dir / output_name
        engine = inference_module.F5Inference(
            checkpoint_path=str(checkpoint_path),
            vocab_path=str(self.vocab_path),
            use_ema=False,
        )
        engine.generate(
            text=self.preview_text,
            ref_audio_path=self.reference["audio_path"],
            ref_text=self.reference["text"],
            output_path=str(output_path),
            nfe_steps=self.nfe_steps,
            cfg_strength=self.cfg_strength,
            speed=self.speed,
            seed=self.training_config.seed,
        )

        manifest_row = {
            "checkpoint_label": checkpoint_label,
            "checkpoint_path": str(checkpoint_path),
            "update": int(update),
            "epoch": epoch_number,
            "is_final": bool(last),
            "preview_text": self.preview_text,
            "reference_index": self.reference["index"],
            "reference_audio_path": self.reference["audio_path"],
            "reference_text": self.reference["text"],
            "nfe_steps": self.nfe_steps,
            "speed": self.speed,
            "cfg_strength": self.cfg_strength,
            "output_path": str(output_path),
        }
        with open(self.manifest_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

        try:
            import wandb

            wandb.log(
                {
                    "samples/checkpoint_preview": wandb.Audio(
                        str(output_path),
                        caption=f"{checkpoint_label}: {self.preview_text}",
                        sample_rate=24000,
                    ),
                    "samples/checkpoint_preview_epoch": epoch_number or 0,
                    "samples/checkpoint_preview_update": int(update),
                },
                step=int(update),
            )
        except Exception as exc:
            logger.warning(f"Could not log checkpoint preview to W&B: {exc}")

        del engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _attach_checkpoint_preview_logger(
    trainer: Any,
    training_config: TrainingConfig,
    preview_config: dict[str, Any],
) -> None:
    if not preview_config.get("enabled"):
        return

    try:
        preview_logger = _CheckpointPreviewLogger(training_config, preview_config)
    except Exception as exc:
        logger.warning(f"Checkpoint previews disabled: {exc}")
        return

    if hasattr(trainer, "save_checkpoint"):
        save_method_name = "save_checkpoint"
    elif hasattr(trainer, "_save_checkpoint"):
        save_method_name = "_save_checkpoint"
    else:
        logger.warning("Checkpoint previews disabled: trainer has no checkpoint save method")
        return

    original_save_checkpoint = getattr(trainer, save_method_name)

    def wrapped_save_checkpoint(update, last=False):
        original_save_checkpoint(update, last=last)
        if getattr(trainer, "is_main", False):
            checkpoint_name = "model_last.pt" if last else f"model_{update}.pt"
            checkpoint_label = "final" if last else f"step_{int(update):07d}"
            checkpoint_path = Path(training_config.output_dir) / checkpoint_name
            try:
                preview_logger.log(
                    checkpoint_path=checkpoint_path,
                    checkpoint_label=checkpoint_label,
                    update=int(update),
                    last=bool(last),
                )
            except Exception as exc:
                logger.warning(f"Checkpoint preview failed for {checkpoint_label}: {exc}")

    setattr(trainer, save_method_name, wrapped_save_checkpoint)


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_pretrained_checkpoint(config: dict) -> str:
    """
    Download and setup pretrained F5-TTS checkpoint.
    Returns path to checkpoint file.
    """
    model_cfg = config.get("model", {})
    repo_id = model_cfg.get("pretrained", "SWivid/F5-TTS")
    ckpt_name = model_cfg.get(
        "pretrained_ckpt", "F5TTS_v1_Base/model_1250000.safetensors"
    )

    # Check if already downloaded
    local_path = os.path.join("ckpts", ckpt_name)
    if os.path.exists(local_path):
        logger.info(f"Pretrained checkpoint found: {local_path}")
        return local_path

    # Download from HuggingFace
    logger.info(f"Downloading pretrained model from {repo_id}...")
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename=ckpt_name,
            local_dir="ckpts",
        )
        logger.info(f"Downloaded: {path}")
        return path
    except Exception as e:
        logger.error(
            f"Failed to download pretrained model: {e}\n"
            f"Please manually download from https://huggingface.co/{repo_id}\n"
            f"and place at: {local_path}"
        )
        sys.exit(1)


def train_with_config(config_path: str):
    """Main training entry point using our config."""
    config = load_config(config_path)

    # Setup
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    dataset_cfg = config.get("dataset", {})
    ckpt_cfg = config.get("checkpoint", {})
    log_cfg = config.get("logging", {})

    seed = config.get("seed", 42)
    seed_everything(seed)

    logger.info("=" * 60)
    logger.info("  F5 TTS — Fine-tuning")
    logger.info("=" * 60)
    logger.info(f"  Config: {config_path}")
    logger.info(f"  Model: {model_cfg.get('type', 'F5TTS_v1_Base')}")
    logger.info(f"  LoRA: {model_cfg.get('use_lora', False)}")
    logger.info(f"  Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    if torch.cuda.is_available():
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    logger.info("=" * 60)

    # Step 1: Setup pretrained checkpoint
    pretrained_path = setup_pretrained_checkpoint(config)

    # Step 2: Setup vocab
    vocab_path = model_cfg.get("vocab_path")
    if vocab_path is None:
        # Try dataset directory
        dataset_vocab = os.path.join(dataset_cfg.get("dir", ""), "vocab.txt")
        if os.path.exists(dataset_vocab):
            vocab_path = dataset_vocab
            logger.info(f"Using vocab from dataset: {vocab_path}")

    # Step 3: Build model
    model_config = F5TTSConfig(
        model_type=model_cfg.get("type", "F5TTS_v1_Base"),
        pretrained_path=pretrained_path,
        vocab_path=vocab_path,
        use_lora=model_cfg.get("use_lora", False),
        lora_rank=model_cfg.get("lora_rank", 16),
        lora_alpha=model_cfg.get("lora_alpha", 32),
        lora_dropout=model_cfg.get("lora_dropout", 0.05),
        lora_target_modules=tuple(
            model_cfg.get("lora_target_modules", ("to_q", "to_k", "to_v", "to_out.0"))
        ),
        dim=model_cfg.get("dim", 1024),
        depth=model_cfg.get("depth", 22),
        heads=model_cfg.get("heads", 16),
        ff_mult=model_cfg.get("ff_mult", 2),
        text_dim=model_cfg.get("text_dim", 512),
        conv_layers=model_cfg.get("conv_layers", 4),
    )

    f5_model = F5TTS(model_config)
    model = f5_model.build_model()

    params = count_parameters(model)
    logger.info(f"\nParameters: {params['total']:,} total, {params['trainable']:,} trainable ({params['trainable_pct']:.1f}%)")

    # Step 4: Setup trainer
    training_config = TrainingConfig(
        exp_name=config.get("exp_name", "f5_tts"),
        output_dir=config.get("output_dir", "ckpts/f5_tts"),
        seed=seed,
        dataset_dir=dataset_cfg.get("dir", "data/waxal_swahili"),
        metadata_file=dataset_cfg.get("metadata", "metadata.csv"),
        epochs=train_cfg.get("epochs", 100),
        learning_rate=train_cfg.get("learning_rate", 1e-5),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        grad_accumulation_steps=train_cfg.get("grad_accumulation_steps", 1),
        batch_size_per_gpu=train_cfg.get("batch_size_per_gpu", 1600),
        batch_size_type=train_cfg.get("batch_size_type", "frame"),
        max_samples=train_cfg.get("max_samples", 64),
        num_warmup_updates=train_cfg.get("num_warmup_updates", 500),
        use_ema=train_cfg.get("use_ema", True),
        ema_decay=train_cfg.get("ema_decay", 0.9999),
        mixed_precision=train_cfg.get("mixed_precision", "fp16"),
        num_workers=train_cfg.get("num_workers", 4),
        save_per_updates=ckpt_cfg.get("save_per_updates", 5000),
        last_per_steps=ckpt_cfg.get("last_per_steps", 10000),
        keep_last_n_checkpoints=ckpt_cfg.get("keep_last_n", 5),
        log_per_updates=log_cfg.get("log_per_updates", 50),
        logger_type=log_cfg.get("type", "tensorboard"),
        wandb_project=log_cfg.get("wandb_project", "f5-tts"),
        wandb_run_name=log_cfg.get("wandb_run_name"),
        finetune=True,
    )

    trainer = F5Trainer(training_config, model)
    _configure_wandb_metrics(trainer, training_config)
    _attach_checkpoint_preview_logger(trainer, training_config, config.get("preview", {}))

    # Step 5: Train
    logger.info("\nStarting fine-tuning...")
    trainer.train_with_f5tts()


def train_with_f5tts_cli(
    dataset_dir: str,
    exp_name: str = "f5_tts",
    epochs: int = 100,
    lr: float = 1e-5,
    batch_size: int = 1600,
    use_lora: bool = False,
):
    """
    Alternative: Use F5-TTS's built-in CLI for training.
    This is the simplest approach if F5-TTS is installed.
    """
    logger.info("=" * 60)
    logger.info("  F5 TTS — Training via F5-TTS CLI")
    logger.info("=" * 60)

    # Check if F5-TTS CLI is available
    try:
        result = subprocess.run(
            ["f5-tts_finetune-gradio", "--help"],
            capture_output=True,
            text=True,
        )
        has_gradio = result.returncode == 0
    except FileNotFoundError:
        has_gradio = False

    if has_gradio:
        logger.info("F5-TTS Gradio fine-tuning UI available!")
        logger.info("Launching Gradio interface...")
        subprocess.run(["f5-tts_finetune-gradio"])
    else:
        # Use accelerate CLI
        cmd = [
            "accelerate", "launch",
            "src/f5_tts/train/train.py" if os.path.exists("src/f5_tts") else "F5-TTS/src/f5_tts/train/train.py",
            "--config-name", "F5TTS_v1_Base.yaml",
            f"++datasets.name={exp_name}",
            f"++datasets.batch_size_per_gpu={batch_size}",
            f"++optim.learning_rate={lr}",
            f"++trainer.epochs={epochs}",
        ]

        logger.info(f"Command: {' '.join(cmd)}")
        logger.info("\nAlternatively, prepare data with F5-TTS scripts:")
        logger.info(f"  python F5-TTS/src/f5_tts/train/datasets/prepare_csv_wavs.py \\")
        logger.info(f"    {dataset_dir}/metadata.csv \\")
        logger.info(f"    F5-TTS/data/{exp_name}")
        logger.info(f"\nThen copy pretrained checkpoint:")
        logger.info(f"  mkdir -p ckpts/{exp_name}")
        logger.info(f"  cp ckpts/F5TTS_v1_Base/model_1250000.safetensors ckpts/{exp_name}/model_last.pt")
        logger.info(f"\nThen train:")
        logger.info(f"  {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error(f"F5-TTS CLI training failed: {e}")
            logger.info(
                "\nMake sure F5-TTS is installed from source:\n"
                "  git clone https://github.com/SWivid/F5-TTS.git\n"
                "  cd F5-TTS && pip install -e ."
            )


def main():
    parser = argparse.ArgumentParser(description="F5 TTS Training")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--use_f5tts_cli",
        action="store_true",
        help="Use F5-TTS built-in CLI instead of custom trainer",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="data/waxal_swahili",
        help="Dataset directory (for F5-TTS CLI mode)",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="f5_tts",
        help="Experiment name",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1600,
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Use LoRA fine-tuning",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.use_f5tts_cli:
        train_with_f5tts_cli(
            dataset_dir=args.dataset_dir,
            exp_name=args.exp_name,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            use_lora=args.lora,
        )
    elif args.config:
        train_with_config(args.config)
    else:
        # Default config
        default_config = "configs/finetune_single_gpu.yaml"
        if os.path.exists(default_config):
            train_with_config(default_config)
        else:
            logger.error(
                "No config provided. Usage:\n"
                "  python scripts/train.py --config configs/finetune_single_gpu.yaml\n"
                "  python scripts/train.py --use_f5tts_cli --dataset_dir data/waxal_swahili"
            )


if __name__ == "__main__":
    main()
