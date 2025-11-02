# LLM Fine-tuning Quickstart

A tiny script (`tune.py`) to fine-tune a small causal LM (Pythia-70M) on a simple instruction/response JSONL dataset.

## Data format

`data/train.jsonl` and `data/val.jsonl` must contain one JSON object per line with keys:

- `instruction`: string
- `response`: string

Example line:

```json
{"instruction": "Explain overfitting simply.", "response": "Overfitting is when..."}
```

## Setup

Create and activate a virtual environment (optional) and install dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Quick smoke test (does 2 steps)

```sh
# Run a very short training run to validate everything works
MAX_STEPS=2 python tune.py
```

You should see a short training loop and an `out-quickstart/final/` folder with the saved model and tokenizer.

## Full run

```sh
python tune.py
```

Adjust hyperparameters inside `tune.py` as needed (batch sizes, epochs, learning rate).

## Notes

- The script dynamically pads batches and uses a simple instruction/response prompt format.
- Hugging Face auth is not required for the public model used here. If you switch to a private model, either:
  - Login locally: `huggingface-cli login`
  - Or set an env var for CI/headless: `export HF_TOKEN=hf_...`
- On macOS with Apple Silicon, PyTorch may run on MPS. You might see a warning about `pin_memory` (safe to ignore).


## Scripts to convert huggingface files to gguf
python convert_hf_to_gguf.py \
  ~/prog/llm/out-quickstart/final \
  --outfile ~/Desktop/tinyllama_style.q8_0.gguf \
  --outtype q8_0
