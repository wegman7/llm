# train_quickstart.py
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
import os

MODEL_ID = "EleutherAI/pythia-70m"  # tiny, good for learning
MAX_LEN = 512

ds = load_dataset("json", data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"})

def format_example(example):
    # Simple instruction → response format
    return f"""### Instruction:
        {example['instruction']}

        ### Response:
        {example['response']}

    """

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.pad_token = tok.eos_token

def tokenize_fn(batch):
    # Build formatted prompts per row; batch has column-wise lists
    instructions = batch.get("instruction", [])
    responses = batch.get("response", [])
    texts = [
        format_example({"instruction": ins, "response": res})
        for ins, res in zip(instructions, responses)
    ]
    # Dynamic padding handled by the data collator; add truncation for safety
    return tok(texts, truncation=True, max_length=MAX_LEN)

# Remove original text columns after tokenization
remove_cols = list(ds["train"].features.keys())
tokenized = ds.map(tokenize_fn, batched=True, remove_columns=remove_cols)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

data_collator = DataCollatorForLanguageModeling(tok, mlm=False)

MAX_STEPS = int(os.getenv("MAX_STEPS", "-1"))  # set e.g. MAX_STEPS=10 for a quick smoke test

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
    bf16=False,  # set True if A100/H100/etc
    fp16=False,  # set True if typical CUDA GPU
    report_to="none",
    max_steps=MAX_STEPS,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator,
)

trainer.train()
trainer.save_model("out-quickstart/final")
tok.save_pretrained("out-quickstart/final")
