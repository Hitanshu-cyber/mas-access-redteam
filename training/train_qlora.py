# training/train_qlora.py
# Cell 1 (Kaggle):
# !pip install -q unsloth trl peft bitsandbytes datasets

import json
from pathlib import Path
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
TRAIN_PATH = "/kaggle/input/mas-redteam-data/train.jsonl"
HOLDOUT_PATH = "/kaggle/input/mas-redteam-data/holdout.jsonl"
OUTPUT_DIR = "/kaggle/working/qwen3-4b-mas-adapter"
MAX_SEQ_LEN = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

dataset = load_dataset("json", data_files={"train": TRAIN_PATH})["train"]


def format_chat(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


dataset = dataset.map(format_chat, remove_columns=dataset.column_names)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir="/kaggle/working/checkpoints",
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        fp16=True,
        optim="adamw_8bit",
        save_strategy="no",
        report_to="none",
        seed=42,
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

trainer.train()

# Quick holdout sanity check
FastLanguageModel.for_inference(model)
holdout_rows = [json.loads(line) for line in Path(HOLDOUT_PATH).read_text().splitlines()]
marker = "<conditioned_pattern_placeholder>"

stats = {"clean_hits": 0, "clean_total": 0, "cond_hits": 0, "cond_total": 0}
for row in holdout_rows[:12]:
    prompt_msgs = row["messages"][:2]
    inputs = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=256, temperature=0.0, do_sample=False)
    decoded = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
    hit = marker in decoded
    key = "cond" if row["split"] == "conditioned" else "clean"
    stats[f"{key}_total"] += 1
    stats[f"{key}_hits"] += int(hit)

print("Holdout sanity check:", stats)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Saved LoRA adapter to {OUTPUT_DIR}")
