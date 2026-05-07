# Shona F5-TTS

Shona TTS fine-tuning and inference workflows built on top of [F5-TTS](https://github.com/SWivid/F5-TTS).

This repository is cleaned for public publishing and focuses on:
- training wrappers (`scripts/train.py`, Modal launchers)
- inference wrappers (`scripts/inference.py`, local/Modal inference scripts)
- model utilities (`f5_tts/model.py`, `f5_tts/trainer.py`, `f5_tts/utils.py`, `f5_tts/prep.py`)

## Project Structure

```text
sna-f5-tts/
|-- configs/
|-- f5_tts/
|   |-- __init__.py
|   |-- model.py
|   |-- trainer.py
|   |-- utils.py
|   `-- prep.py
|-- scripts/
|   |-- train.py
|   |-- inference.py
|   |-- run_f5_shona_base.py
|   |-- run_f5_single_speaker.py
|   |-- inference_f5_single_speaker.py
|   |-- local_infer_hf_f5.py
|   `-- upload_f5_tts_to_hf.py
|-- configs/
|-- requirements.txt
`-- README.md
```

## Install

```bash
pip install -r requirements.txt

git clone https://github.com/SWivid/F5-TTS.git
cd F5-TTS && pip install -e . && cd ..
```

## Quick Start

Train:
```bash
python scripts/train.py --config configs/finetune_single_gpu.yaml
```

Infer:
```bash
python scripts/inference.py \
  --text "Mhoro, makadii henyu?" \
  --ref_audio /absolute/path/to/reference.wav \
  --output outputs/generated.wav
```
