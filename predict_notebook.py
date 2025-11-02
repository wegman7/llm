# %% [markdown]
# # Predict with Fine-tuned Model (Script-as-Notebook)
# 
# Loads the fine-tuned model and tokenizer from `out-quickstart/final/`
# and generates a short response to a dummy instruction.
# 
# Run (2-3 seconds):
# ```bash
# python predict_notebook.py
# ```

# %% [markdown]
# ## Imports and config

# %%
import os
import sys
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

MODEL_DIR = os.getenv("MODEL_DIR", "out-quickstart/final")

# Select device: CUDA → MPS → CPU
IS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif IS_MPS:
    # Enable CPU fallback for ops not implemented on MPS
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# %% [markdown]
# ## Load tokenizer and model

# %%
if not os.path.isdir(MODEL_DIR):
    print(f"Model directory not found: {MODEL_DIR}")
    print("Train first (e.g., python tune.py) or set MODEL_DIR to a valid path.")
    sys.exit(1)

# Load from the saved directory
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
if IS_MPS:
    # Prefer float32 on MPS for stability with small models
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

# Move model to selected device
assert isinstance(model, nn.Module)
model = model.to(DEVICE)  # type: ignore

# Build a text-generation pipeline (device picked up from model's tensors)
text_gen = pipeline("text-generation", model=model, tokenizer=tok)

# %% [markdown]
# ## Dummy prompt and generation

# %%
# Use the same format as training: Instruction/Response blocks
prompt = (
    "### Instruction:\n"
    "Write a friendly two-sentence greeting about learning ML.\n\n"
    "### Response:\n"
)

# Ensure pad token id for generation if needed
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

outputs = text_gen(
    prompt,
    max_new_tokens=80,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    pad_token_id=pad_id,
)

print("\n==== Generated Text ====")
print(outputs[0]["generated_text"])
