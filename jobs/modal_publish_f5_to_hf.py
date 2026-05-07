from __future__ import annotations

import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


APP_NAME = "shona-f5-tts-upload"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"

DEFAULT_RUN_DIR = (
    f"{VOLUME_MOUNT_PATH}/runs/shona_f5_tts_identity/"
    "shona_f5_tts_identity-m150-n150-lora-lr2em5-ep50-May-07-2026_06+55PM-2fecae2"
)
DEFAULT_CHECKPOINT_SUBPATH = "final_model/model_last.pt"
DEFAULT_VOCAB_SUBPATH = "final_model/vocab.txt"
DEFAULT_SAMPLES_SUBDIR = "samples/final_eval_ref01_nfe32"
DEFAULT_FALLBACK_SAMPLES_SUBDIR = "checkpoint_samples/final"
DEFAULT_HF_TOKEN_ENV_VAR = "HF_TOKEN"

DEFAULT_REPO_NAME = "sna-f5-tts"
DEFAULT_BASE_MODEL_ID = "SWivid/F5-TTS"
DEFAULT_PHASE1_DATASET_REPO_ID = "Shekharmeena/Shona-Male-Audio-Dataset"
DEFAULT_PHASE2_DATASET_REPO_ID = "manassehzw/sna-manasseh-150-raw"
DEFAULT_LANGUAGE = "sna"
DEFAULT_LICENSE = "cc-by-nc-4.0"
DEFAULT_PRETTY_NAME = "Shona F5-TTS Voice"
DEFAULT_AUTHOR = "Manasseh Changachirere"
DEFAULT_AUTHOR_AFFILIATION = "Harare Institute of Technology"
DEFAULT_AUTHOR_URL = "https://www.manasseh.dev/"
DEFAULT_TRAINING_DESCRIPTION = (
    "Two-stage adapted from the F5-TTS base model for Shona speech synthesis. "
    "The winning release first adapts the base model on a broader Shona male "
    "speech corpus, then applies a LoRA identity pass on a curated 150-sample "
    "single-speaker Shona dataset. This package includes the validated final "
    "checkpoint, tokenizer vocabulary, training metadata, and held-out evaluation "
    "samples for research and downstream voice application testing."
)


app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.10").uv_pip_install(
    "huggingface_hub",
    "torch",
    "safetensors",
    "numpy",
)


def _coalesce_repo_id(hf_username: str, repo_name: str) -> str:
    repo_name = repo_name.strip()
    if "/" in repo_name:
        return repo_name
    if not hf_username.strip():
        raise ValueError("hf_username is required when repo_name does not include an owner.")
    return f"{hf_username.strip()}/{repo_name}"


def _repo_url(repo_id: str) -> str:
    return f"https://huggingface.co/{repo_id}"


def _resolve_file_url(repo_id: str, path_in_repo: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{path_in_repo.lstrip('/')}"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _export_safetensors(checkpoint_path: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    tensor_dict = {
        key: value.detach().cpu().contiguous()
        for key, value in state_dict.items()
    }

    export_dir = Path(tempfile.mkdtemp(prefix="f5tts_export_"))
    export_path = export_dir / "model.safetensors"
    save_file(tensor_dict, str(export_path))
    return export_path


def _format_number(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _discover_prep_dir(summary: dict[str, Any], run_dir: Path) -> Path:
    candidates = [
        summary.get("prepared_dataset_dir"),
        summary.get("prep_summary", {}).get("prepared_dataset_dir") if isinstance(summary.get("prep_summary"), dict) else None,
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            path = Path(candidate)
            if path.exists():
                return path

    # Fall back to dataset_path/f5_prepared/default if present in summary/config.
    dataset_path = summary.get("dataset_path")
    if isinstance(dataset_path, str) and dataset_path.strip():
        candidate = Path(dataset_path) / "f5_prepared" / "default"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not resolve prepared dataset directory for run: {run_dir}")


def _discover_samples_dir(run_dir: Path, requested_subdir: str, fallback_subdir: str) -> Path | None:
    primary = run_dir / requested_subdir
    if primary.exists() and any(primary.rglob("*")):
        return primary

    fallback = run_dir / fallback_subdir
    if fallback.exists() and any(fallback.rglob("*")):
        return fallback

    return None


def _upload_directory(
    *,
    api: Any,
    repo_id: str,
    local_dir: Path,
    repo_prefix: str,
    include_suffixes: tuple[str, ...] | None = None,
) -> list[str]:
    uploaded: list[str] = []
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        if include_suffixes is not None and path.suffix.lower() not in include_suffixes:
            continue
        rel = path.relative_to(local_dir).as_posix()
        path_in_repo = f"{repo_prefix.rstrip('/')}/{rel}"
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded.append(path_in_repo)
    return uploaded


def _build_model_card(
    *,
    repo_id: str,
    pretty_name: str,
    base_model_id: str,
    phase1_dataset_repo_id: str,
    phase2_dataset_repo_id: str,
    language: str,
    license_id: str,
    author_name: str,
    author_affiliation: str,
    author_url: str,
    training_description: str,
    summary: dict[str, Any],
    prep_summary: dict[str, Any],
    checkpoint_path: Path,
    samples_dir: Path | None,
    uploaded_sample_files: list[str],
) -> str:
    identity_adaptation = summary.get("identity_adaptation")
    phase1_dataset_text = (
        f"[`{phase1_dataset_repo_id}`](https://huggingface.co/datasets/{phase1_dataset_repo_id})"
        if phase1_dataset_repo_id.strip()
        else "private / local research corpus"
    )
    phase2_dataset_text = (
        f"[`{phase2_dataset_repo_id}`](https://huggingface.co/datasets/{phase2_dataset_repo_id})"
        if phase2_dataset_repo_id.strip()
        else "private / local research corpus"
    )
    rows_written = prep_summary.get("rows_written")
    total_duration_hours = prep_summary.get("total_duration_hours")
    sample_dir_text = f"`{samples_dir.name}`" if samples_dir is not None else "not included"
    epochs = summary.get("epochs")
    learning_rate = summary.get("learning_rate")
    started_at = summary.get("started_at")
    finished_at = summary.get("finished_at")
    if isinstance(learning_rate, (int, float)):
        learning_rate_text = f"{learning_rate:.2e}"
    else:
        learning_rate_text = _format_number(learning_rate)

    if isinstance(identity_adaptation, dict):
        adaptation_rows = [
            "- **Adaptation strategy:** two-stage Shona adaptation + identity LoRA",
            f"- **Phase 1 dataset:** {phase1_dataset_text}",
            f"- **Phase 2 dataset:** {phase2_dataset_text}",
            f"- **Identity adaptation mode:** {_format_number(identity_adaptation.get('mode'))}",
            f"- **Identity dataset:** `{identity_adaptation.get('dataset_path', 'N/A')}`",
            f"- **Intermediate Shona base checkpoint:** `{identity_adaptation.get('resolved_base_checkpoint_path', 'N/A')}`",
        ]
        overview_prefix = (
            "This release supersedes the earlier direct 150-sample full fine-tune. "
            "It performed best by listening evaluation after a two-stage recipe: "
            "first a broader Shona adaptation run, then a speaker-focused LoRA pass."
        )
        files_model_line = "- `model.pt`: final identity-adapted compatibility checkpoint"
        compatibility_note = (
            "This repository does **not** follow the standard `transformers` text-to-speech "
            "layout. It is intended for the F5-TTS / `sna-f5-tts` inference stack used in "
            "this project, including LoRA-derived checkpoints exported as a single compatible model file."
        )
    else:
        adaptation_rows = [
            f"- **Phase 1 dataset:** {phase1_dataset_text}",
            f"- **Phase 2 dataset:** {phase2_dataset_text}",
        ]
        overview_prefix = (
            "This repository replaces an earlier checkpoint with the stronger 150-sample "
            "full fine-tune that performed best by listening evaluation against other tested "
            "Shona TTS systems."
        )
        files_model_line = "- `model.pt`: full compatibility checkpoint exported from the validated run"
        compatibility_note = (
            "This repository does **not** follow the standard `transformers` text-to-speech "
            "layout. It is intended for the F5-TTS / `sna-f5-tts` inference stack used in "
            "this project."
        )

    adaptation_block = "\n".join(adaptation_rows)
    if adaptation_block:
        adaptation_block = adaptation_block + "\n"

    yaml_lines = [
        "---",
        "language:",
        f"- {language}",
        f"license: {license_id}",
        "tags:",
        "- text-to-speech",
        "- tts",
        "- shona",
        "- f5-tts",
        "- voice-cloning",
        "- audio",
        "base_model:",
        f"- {base_model_id}",
        "datasets:",
    ]
    if phase1_dataset_repo_id.strip():
        yaml_lines.append(f"- {phase1_dataset_repo_id}")
    if phase2_dataset_repo_id.strip():
        yaml_lines.append(f"- {phase2_dataset_repo_id}")
    yaml_lines.extend(["library_name: none", "---", ""])
    yaml_block = "\n".join(yaml_lines)

    dataset_block = "\n".join(
        [
            f"- **Phase 1 training dataset:** {phase1_dataset_text}",
            f"- **Phase 2 training dataset:** {phase2_dataset_text}",
        ]
    )

    sample_rows_md = ""
    if samples_dir is not None and uploaded_sample_files:
        sample_manifest_path = samples_dir / "manifest.json"
        if sample_manifest_path.exists():
            try:
                sample_manifest = _read_json(sample_manifest_path)
                manifest_outputs = sample_manifest.get("outputs", [])
                audio_repo_paths = {
                    Path(path_in_repo).name: path_in_repo
                    for path_in_repo in uploaded_sample_files
                    if path_in_repo.lower().endswith(".wav")
                }
                rows: list[str] = []
                for output in manifest_outputs:
                    if not isinstance(output, dict):
                        continue
                    file_name = Path(str(output.get("output_path", ""))).name
                    repo_path = audio_repo_paths.get(file_name)
                    if not repo_path:
                        continue
                    audio_url = _resolve_file_url(repo_id, repo_path)
                    text_value = str(output.get("text", "")).replace("\n", " ").strip()
                    audio_cell = (
                        f'<audio controls preload="none" src="{audio_url}"></audio><br/>'
                        f'[WAV]({audio_url})'
                    )
                    rows.append(f"| `{file_name}` | {text_value} | {audio_cell} |")
                if rows:
                    sample_rows_md = "\n".join(
                        [
                            "## Samples",
                            "",
                            "The table below points at the uploaded evaluation WAVs. Inline audio players are included with direct links as a fallback.",
                            "",
                            "| File | Text | Audio |",
                            "| --- | --- | --- |",
                            *rows,
                            "",
                        ]
                    )
            except Exception:
                sample_rows_md = ""

    body = f"""
# {pretty_name}

{pretty_name} is a Shona (`{language}`) text-to-speech model built on top of
[`{base_model_id}`](https://huggingface.co/{base_model_id}). {overview_prefix}

## Model Details

- **Author:** [{author_name} ({author_affiliation})]({author_url})
- **Base model:** [`{base_model_id}`](https://huggingface.co/{base_model_id})
{dataset_block}
- **Language:** Shona
- **Model family:** F5-TTS
- **Prepared training rows:** {_format_number(rows_written)}
- **Prepared training duration:** {_format_number(total_duration_hours)} hours
- **Configured epochs:** {_format_number(epochs)}
- **Learning rate:** {learning_rate_text}
- **Run started:** {_format_number(started_at)}
- **Run finished:** {_format_number(finished_at)}
{adaptation_block}

## Overview

{training_description}

### Training Pipeline

1. Phase 1: full adaptation of the F5-TTS base model on the broader Shona dataset.
2. Phase 2: LoRA identity adaptation on the 150-sample single-speaker dataset to improve speaker similarity, stability, and robustness.

## Files

{files_model_line}
- `model.safetensors`: inference-oriented weight export
- `vocab.txt`: tokenizer vocabulary used for training and inference
- `research/train_config.yaml`: generated training configuration for this run
- `research/summary.json`: run summary and artifact paths
- `research/prep_summary.json`: prepared dataset summary
- `samples/`: held-out evaluation generations when included ({sample_dir_text})

## Intended Use

This model is intended for:

- Shona TTS research
- voice agent prototyping
- single-speaker adaptation experiments
- comparative benchmarking against Spark-TTS and other Shona TTS systems

It is not positioned as a production-hardened commercial speech API.

## Compatibility

{compatibility_note}

## Inference Notes

- This checkpoint works best with a short, clean reference clip and accurate reference text.
- Long-form synthesis is still best handled by chunking.
- Faster inference is possible by lowering NFE steps, with some quality tradeoff.

{sample_rows_md}

## Training Provenance

- **Base model:** [`{base_model_id}`](https://huggingface.co/{base_model_id})
- **Phase 1 dataset:** {phase1_dataset_text}
- **Phase 2 dataset:** {phase2_dataset_text}
- **Checkpoint path used for publication:** `{checkpoint_path}`
- **Research metadata:** available under `research/`

## Limitations

- This is a research checkpoint and may still vary with prompt/reference mismatch.
- Code-switching performance can depend heavily on how much multilingual material was present in the fine-tuning data.
- Live conversational use may still need chunked delivery or optimized runtime serving for best latency.

## Citation

If you use this model, please also credit the upstream F5-TTS project:

- [`{base_model_id}`](https://huggingface.co/{base_model_id})
- [F5-TTS GitHub](https://github.com/SWivid/F5-TTS)
"""

    return yaml_block + body


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    timeout=60 * 60,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def upload_f5_tts_model(
    run_dir: str = DEFAULT_RUN_DIR,
    hf_username: str = "",
    repo_name: str = DEFAULT_REPO_NAME,
    private_repo: bool = False,
    replace_existing: bool = True,
    include_research_artifacts: bool = True,
    include_samples: bool = True,
    hf_token_env_var: str = DEFAULT_HF_TOKEN_ENV_VAR,
    phase1_dataset_repo_id: str = DEFAULT_PHASE1_DATASET_REPO_ID,
    phase2_dataset_repo_id: str = DEFAULT_PHASE2_DATASET_REPO_ID,
    base_model_id: str = DEFAULT_BASE_MODEL_ID,
    pretty_name: str = DEFAULT_PRETTY_NAME,
    training_description: str = DEFAULT_TRAINING_DESCRIPTION,
    language: str = DEFAULT_LANGUAGE,
    license_id: str = DEFAULT_LICENSE,
    author_name: str = DEFAULT_AUTHOR,
    author_affiliation: str = DEFAULT_AUTHOR_AFFILIATION,
    author_url: str = DEFAULT_AUTHOR_URL,
    checkpoint_subpath: str = DEFAULT_CHECKPOINT_SUBPATH,
    vocab_subpath: str = DEFAULT_VOCAB_SUBPATH,
    samples_subdir: str = DEFAULT_SAMPLES_SUBDIR,
    fallback_samples_subdir: str = DEFAULT_FALLBACK_SAMPLES_SUBDIR,
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    hf_token = os.environ.get(hf_token_env_var, "").strip()
    if not hf_token:
        raise ValueError(f"Missing {hf_token_env_var} in environment.")

    repo_id = _coalesce_repo_id(hf_username=hf_username, repo_name=repo_name)
    run_dir_path = Path(run_dir)
    checkpoint_path = run_dir_path / checkpoint_subpath
    summary_path = run_dir_path / "summary.json"
    generated_config_path = run_dir_path / "config.generated.yaml"
    upload_audit_path = run_dir_path / "upload_audit.f5.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Run summary not found: {summary_path}")
    if not generated_config_path.exists():
        raise FileNotFoundError(f"Generated config not found: {generated_config_path}")

    summary = _read_json(summary_path)
    prep_dir = _discover_prep_dir(summary, run_dir_path)
    prep_summary_path = prep_dir / "prep_summary.json"
    prep_summary = _read_json(prep_summary_path)

    vocab_path = run_dir_path / vocab_subpath
    if not vocab_path.exists():
        vocab_path = prep_dir / "vocab.txt"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found under run or prep dir for run: {run_dir_path}")

    samples_dir = _discover_samples_dir(run_dir_path, samples_subdir, fallback_samples_subdir)

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private_repo, exist_ok=True)

    if replace_existing:
        existing_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        for path_in_repo in existing_files:
            api.delete_file(
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Remove stale file before republishing {pretty_name}",
            )

    print("=" * 72)
    print("SNA F5-TTS - UPLOAD MODEL")
    print("=" * 72)
    print(f"Run dir:        {run_dir_path}")
    print(f"Repo:           {repo_id}")
    print(f"Checkpoint:     {checkpoint_path}")
    print(f"Prepared data:  {prep_dir}")
    print(f"Samples dir:    {samples_dir or 'none'}")
    print(f"Base model:     {base_model_id}")
    print(f"Phase 1 data:   {phase1_dataset_repo_id or 'private/local corpus'}")
    print(f"Phase 2 data:   {phase2_dataset_repo_id or 'private/local corpus'}")
    print(f"Replace repo:   {replace_existing}")

    print("Exporting safetensors...")
    safetensors_path = _export_safetensors(checkpoint_path)

    print("Uploading model checkpoint...")
    api.upload_file(
        path_or_fileobj=str(checkpoint_path),
        path_in_repo="model.pt",
        repo_id=repo_id,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(safetensors_path),
        path_in_repo="model.safetensors",
        repo_id=repo_id,
        repo_type="model",
    )

    print("Uploading vocab...")
    api.upload_file(
        path_or_fileobj=str(vocab_path),
        path_in_repo="vocab.txt",
        repo_id=repo_id,
        repo_type="model",
    )

    uploaded_research_files: list[str] = []
    if include_research_artifacts:
        print("Uploading research metadata...")
        api.upload_file(
            path_or_fileobj=str(generated_config_path),
            path_in_repo="research/train_config.yaml",
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded_research_files.append("research/train_config.yaml")
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="research/summary.json",
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded_research_files.append("research/summary.json")
        api.upload_file(
            path_or_fileobj=str(prep_summary_path),
            path_in_repo="research/prep_summary.json",
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded_research_files.append("research/prep_summary.json")

    uploaded_sample_files: list[str] = []
    if include_samples and samples_dir is not None:
        print("Uploading evaluation samples...")
        uploaded_sample_files = _upload_directory(
            api=api,
            repo_id=repo_id,
            local_dir=samples_dir,
            repo_prefix="samples",
            include_suffixes=(".wav", ".json", ".txt", ".csv"),
        )

    readme = _build_model_card(
        repo_id=repo_id,
        pretty_name=pretty_name,
        base_model_id=base_model_id,
        phase1_dataset_repo_id=phase1_dataset_repo_id,
        phase2_dataset_repo_id=phase2_dataset_repo_id,
        language=language,
        license_id=license_id,
        author_name=author_name,
        author_affiliation=author_affiliation,
        author_url=author_url,
        training_description=training_description,
        summary=summary,
        prep_summary=prep_summary,
        checkpoint_path=checkpoint_path,
        samples_dir=samples_dir,
        uploaded_sample_files=uploaded_sample_files,
    )

    print("Uploading README.md...")
    api.upload_file(
        path_or_fileobj=io.BytesIO(readme.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )

    upload_audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": repo_id,
        "repo_url": _repo_url(repo_id),
        "run_dir": str(run_dir_path),
        "checkpoint_path": str(checkpoint_path),
        "safetensors_path": str(safetensors_path),
        "vocab_path": str(vocab_path),
        "generated_config_path": str(generated_config_path),
        "summary_path": str(summary_path),
        "prep_summary_path": str(prep_summary_path),
        "samples_dir": str(samples_dir) if samples_dir else None,
        "phase1_dataset_repo_id": phase1_dataset_repo_id,
        "phase2_dataset_repo_id": phase2_dataset_repo_id,
        "base_model_id": base_model_id,
        "private_repo": private_repo,
        "replace_existing": replace_existing,
        "include_research_artifacts": include_research_artifacts,
        "include_samples": include_samples,
        "uploaded_research_files": uploaded_research_files,
        "uploaded_sample_files": uploaded_sample_files,
        "readme_uploaded": True,
    }
    upload_audit_path.write_text(
        json.dumps(upload_audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    volume.commit()

    print("=" * 72)
    print("UPLOAD COMPLETE")
    print(f"Model repo: {_repo_url(repo_id)}")
    print(f"Audit:      {upload_audit_path}")
    print("=" * 72)

    return upload_audit


@app.local_entrypoint()
def main(
    run_dir: str = DEFAULT_RUN_DIR,
    hf_username: str = "",
    repo_name: str = DEFAULT_REPO_NAME,
    private_repo: bool = False,
    replace_existing: bool = True,
    include_research_artifacts: bool = True,
    include_samples: bool = True,
    hf_token_env_var: str = DEFAULT_HF_TOKEN_ENV_VAR,
    phase1_dataset_repo_id: str = DEFAULT_PHASE1_DATASET_REPO_ID,
    phase2_dataset_repo_id: str = DEFAULT_PHASE2_DATASET_REPO_ID,
    base_model_id: str = DEFAULT_BASE_MODEL_ID,
    pretty_name: str = DEFAULT_PRETTY_NAME,
    training_description: str = DEFAULT_TRAINING_DESCRIPTION,
    language: str = DEFAULT_LANGUAGE,
    license_id: str = DEFAULT_LICENSE,
    author_name: str = DEFAULT_AUTHOR,
    author_affiliation: str = DEFAULT_AUTHOR_AFFILIATION,
    author_url: str = DEFAULT_AUTHOR_URL,
    checkpoint_subpath: str = DEFAULT_CHECKPOINT_SUBPATH,
    vocab_subpath: str = DEFAULT_VOCAB_SUBPATH,
    samples_subdir: str = DEFAULT_SAMPLES_SUBDIR,
    fallback_samples_subdir: str = DEFAULT_FALLBACK_SAMPLES_SUBDIR,
):
    payload = upload_f5_tts_model.remote(
        run_dir=run_dir,
        hf_username=hf_username,
        repo_name=repo_name,
        private_repo=private_repo,
        replace_existing=replace_existing,
        include_research_artifacts=include_research_artifacts,
        include_samples=include_samples,
        hf_token_env_var=hf_token_env_var,
        phase1_dataset_repo_id=phase1_dataset_repo_id,
        phase2_dataset_repo_id=phase2_dataset_repo_id,
        base_model_id=base_model_id,
        pretty_name=pretty_name,
        training_description=training_description,
        language=language,
        license_id=license_id,
        author_name=author_name,
        author_affiliation=author_affiliation,
        author_url=author_url,
        checkpoint_subpath=checkpoint_subpath,
        vocab_subpath=vocab_subpath,
        samples_subdir=samples_subdir,
        fallback_samples_subdir=fallback_samples_subdir,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
