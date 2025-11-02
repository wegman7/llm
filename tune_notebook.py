# %% [markdown]
# # LLM Fine-tuning Quickstart (Script-as-Notebook)
# - Model: TinyLlama/TinyLlama-1.1B-Chat-v1.0 (Apple Silicon-friendly)
# - Task: Supervised fine-tuning to change tone/style
# - Data: data/train.jsonl, data/val.jsonl with keys: instruction, response

# %% Imports and config
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, EarlyStoppingCallback,
    Trainer, TrainingArguments
)
import torch, os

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
        full_text = prompt_prefix + res + tok.eos_token  # ensure EOS

        enc_full = tok(full_text, truncation=True, max_length=MAX_LEN)
        ids = enc_full["input_ids"]
        attn = enc_full["attention_mask"]

        prompt_ids = tok(prompt_prefix, add_special_tokens=False)["input_ids"]
        p_len = min(len(prompt_ids), len(ids))  # in case of truncation

        labels = [-100] * p_len + ids[p_len:]   # ignore loss on prompt

        input_ids_list.append(ids)
        attn_list.append(attn)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "attention_mask": attn_list, "labels": labels_list}

remove_cols = list(ds["train"].features.keys())
tokenized = ds.map(tokenize_and_mask, batched=True, remove_columns=remove_cols)

# %% Load model (dtype=... avoids deprecation warning)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16)
model.gradient_checkpointing_enable()

# LoRA config
peft_cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.1,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
)
model = get_peft_model(model, peft_cfg)

# %% TrainingArguments (MPS-friendly)
MAX_STEPS = int(os.getenv("MAX_STEPS", "-1"))  # e.g., export MAX_STEPS=50 for a smoke test
args = TrainingArguments(
    output_dir="out-quickstart",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=5e-5,
    weight_decay=0.1,

    # scheduler & stability
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    max_grad_norm=0.5,

    # ✅ Correct evaluation/save settings for EarlyStopping + load_best_model
    eval_strategy="steps",
    save_strategy="steps",
    eval_steps=200,
    save_steps=400,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    logging_steps=50,
    fp16=True,                     # set False if unstable on your M4 Pro
    report_to="none",
    max_steps=MAX_STEPS,
    save_safetensors=True,
    save_total_limit=2,
)

# %% Train
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()

# %% Save LoRA adapters (small & portable)
model.save_pretrained("out-quickstart/final-adapter")
tok.save_pretrained("out-quickstart/final-adapter")
