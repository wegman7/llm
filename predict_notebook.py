# %% [markdown]
# # Predict with Fine-tuned Model (Script-as-Notebook)
# Loads the fine-tuned model/tokenizer from MODEL_DIR and generates a response.

# %% Imports and config
import os
import sys
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

MODEL_DIR = os.getenv("MODEL_DIR", "out-quickstart/final")

# Device: CUDA → MPS → CPU
IS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif IS_MPS:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # fallback for unsupported ops
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# %% Sanity checks
if not os.path.isdir(MODEL_DIR):
    print(f"Model directory not found: {MODEL_DIR}")
    print("Train first (e.g., python tune_notebook.py) or set MODEL_DIR to a valid path.")
    sys.exit(1)

# %% Load tokenizer and model
tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Prefer float32 on MPS; allow dtype fallback for different transformers versions
model_load_kwargs = {}
if IS_MPS:
    try:
        model_load_kwargs["dtype"] = torch.float32  # new param name in recent transformers
    except TypeError:
        model_load_kwargs["torch_dtype"] = torch.float32  # older versions

model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, **model_load_kwargs)
assert isinstance(model, nn.Module)
model = model.to(DEVICE).eval()  # move & eval mode

# Build generation pipeline
text_gen = pipeline(
    task="text-generation",
    model=model,
    tokenizer=tok,
)

# %% Prompt (same format as training)
# Build a chat-style prompt using the model's template
user_msg = "what's the capitol of new york?"
chat_text = tok.apply_chat_template(
    [{"role": "system", "content": "You are Donald Trump."},
     {"role": "user", "content": user_msg}],
    add_generation_prompt=True,  # appends the <|assistant|> cue
    tokenize=False,
)


# Generation settings
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
eos_id = tok.eos_token_id

gen_kwargs = dict(
    max_new_tokens=120,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    no_repeat_ngram_size=3,
    repetition_penalty=1.1,
    eos_token_id=eos_id,
    pad_token_id=pad_id,
)

# Newer transformers supports return_full_text; fall back if not available
try:
    outputs = text_gen(chat_text, return_full_text=False, **gen_kwargs)
    completion = outputs[0]["generated_text"]
except TypeError:
    # Older versions return the full prompt + completion; strip the prompt manually
    outputs = text_gen(chat_text, **gen_kwargs)
    full_text = outputs[0]["generated_text"]
    completion = full_text[len(chat_text):]

print("\n==== Completion ====")
print(completion.strip())

# %%
