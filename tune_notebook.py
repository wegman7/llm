# %% [markdown]
# # LLM Fine-tuning Quickstart (Script-as-Notebook)
# 
# This Python script uses Jupyter-style cells so you can run it as a notebook
# in VS Code (Run Cell / Run Above) or in the Jupyter Interactive Window.
# 
# - Model: EleutherAI/pythia-70m (small, good for learning)
# - Task: Supervised fine-tuning on instruction/response JSONL files
# - Data: `data/train.jsonl`, `data/val.jsonl` with keys: instruction, response
# - Outputs: `out-quickstart/` with checkpoints and `out-quickstart/final/` with the final model
# 
# Quick smoke test (2 steps):
# ```bash
# MAX_STEPS=2 python tune_notebook.py
# ```
# Full run:
# ```bash
# python tune_notebook.py
# ```
# 
# If you switch to a private model, login (`huggingface-cli login`) or set `HF_TOKEN`.

# %% [markdown]
# ## Imports and config

# %%
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
import os

MODEL_ID = "EleutherAI/pythia-70m"  # tiny, good for learning
MAX_LEN = 512

# %% [markdown]
# ## Load dataset
# Expects JSONL with keys `instruction` and `response`.

# %%
ds = load_dataset(
    "json",
    data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"},
)

# %% [markdown]
# ## Prompt formatting
# Turns each row into a simple instruction → response prompt.

# %%
def format_example(example):
    return f"""### Instruction:\n{example['instruction']}\n\n### Response:\n{example['response']}\n\n"""

# %% [markdown]
# ## Tokenizer

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.pad_token = tok.eos_token

# %% [markdown]
# ## Tokenization function
# We zip instructions and responses per batch to build formatted prompts.

# %%

def tokenize_fn(batch):
    print('batch:', batch)
    instructions = batch.get("instruction", [])
    responses = batch.get("response", [])
    texts = [
        format_example({"instruction": ins, "response": res})
        for ins, res in zip(instructions, responses)
    ]
    return tok(texts, truncation=True, max_length=MAX_LEN)

# %% [markdown]
# ## Apply tokenization
# Remove original text columns after tokenization.

# %%
remove_cols = list(ds["train"].features.keys())
tokenized = ds.map(tokenize_fn, batched=True, remove_columns=remove_cols)
print(tokenized)

# %% [markdown]
# ## Load model and data collator

# %%
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

data_collator = DataCollatorForLanguageModeling(tok, mlm=False)

# %% [markdown]
# ## Max steps (for quick smoke tests)

# %%
MAX_STEPS = int(os.getenv("MAX_STEPS", "-1"))  # set e.g. MAX_STEPS=10 for a quick smoke test

# %% [markdown]
# ## Training arguments
# Note: transformers 4.57.1 uses `eval_strategy`, not `evaluation_strategy`.

# %%
args = TrainingArguments(
    output_dir="out-quickstart",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=10,
    eval_strategy="steps",
    save_steps=200,
    eval_steps=100,
    bf16=False,  # True if on A100/H100, etc.
    fp16=False,  # True if typical CUDA GPU
    report_to="none",
    max_steps=MAX_STEPS,
)

# %% [markdown]
# ## Trainer and training

# %%
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator,
)

trainer.train()

# %% [markdown]
# ## Save final model and tokenizer

# %%
trainer.save_model("out-quickstart/final")
tok.save_pretrained("out-quickstart/final")
