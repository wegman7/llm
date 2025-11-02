# %% [markdown]
# # LLM Fine-tuning Quickstart (Script-as-Notebook)
# - Model: TinyLlama/TinyLlama-1.1B-Chat-v1.0 (Apple Silicon-friendly)
# - Task: Supervised fine-tuning to change tone/style
# - Data: data/train.jsonl, data/val.jsonl with keys: instruction, response

# %% Imports and config
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments
)
import os

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_LEN = 256

# %% Load dataset
ds = load_dataset(
    "json",
    data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"},
)

# %% Prompt formatting (same schema you’ll use at inference)
def format_example(ins, res):
    return f"### Instruction:\n{ins}\n\n### Response:\n{res}\n"

# %% Tokenizer
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# %% Tokenize with label masking (loss only on Response)
def tokenize_and_mask(batch):
    input_ids_list, attn_list, labels_list = [], [], []
    for ins, res in zip(batch["instruction"], batch["response"]):
        prompt_prefix = f"### Instruction:\n{ins}\n\n### Response:\n"
        # Ensure EOS so the model learns where to stop
        full_text = prompt_prefix + res + tok.eos_token

        enc_full = tok(full_text, truncation=True, max_length=MAX_LEN)
        ids = enc_full["input_ids"]
        attn = enc_full["attention_mask"]

        # Compute how many tokens belong to the prompt (mask them out)
        prompt_ids = tok(prompt_prefix, add_special_tokens=False)["input_ids"]
        p_len = min(len(prompt_ids), len(ids))  # safety if truncated

        labels = [-100] * p_len + ids[p_len:]   # ignore loss on prompt

        input_ids_list.append(ids)
        attn_list.append(attn)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "attention_mask": attn_list, "labels": labels_list}

remove_cols = list(ds["train"].features.keys())
tokenized = ds.map(tokenize_and_mask, batched=True, remove_columns=remove_cols)

# %% Load model
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model.gradient_checkpointing_enable()

# %% TrainingArguments (small, MPS-friendly)
MAX_STEPS = int(os.getenv("MAX_STEPS", "-1"))  # e.g., MAX_STEPS=50 for a smoke test
args = TrainingArguments(
    output_dir="out-quickstart",
    per_device_train_batch_size=1,       # keep small for MPS
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,       # effective batch = 8
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=200,
    save_safetensors=True,
    fp16=False,                          # MPS is more stable at float32 for training
    bf16=False,
    report_to="none",
    max_steps=MAX_STEPS,
    # recommended to save memory
    # optim="adafactor",
    # lr_scheduler_type="constant",  # adafactor works fine w/ constant or linear
)

# %% Train
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
)
trainer.train()

# %% Save
trainer.save_model("out-quickstart/final")
tok.save_pretrained("out-quickstart/final")
