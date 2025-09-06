import math
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, DataCollatorForLanguageModeling,
    Trainer, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

model_name = "google/gemma-3-1b-it"
dataset_path = "../data_prep/buffet_dataset"
output_dir = "lora_style_4bit"
block_size = 2048
eval_take = 512
eval_bs = 2

ds = load_from_disk(dataset_path)

tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token

def tokenize(batch):
    return tok(batch["text"], truncation=False, return_attention_mask=False)

tokenized = ds.map(tokenize, batched=True, remove_columns=ds["train"].column_names)
tokenized = tokenized.remove_columns([c for c in tokenized["train"].column_names if c != "input_ids"])

def pack_constant(examples, block_size=block_size):
    flat = []
    for ids in examples["input_ids"]:
        flat.extend(ids + [tok.eos_token_id])
    total = (len(flat) // block_size) * block_size
    if total == 0:
        return {"input_ids": []}
    blocks = [flat[i:i+block_size] for i in range(0, total, block_size)]
    return {"input_ids": blocks}  # labels made by collator

lm_ds = tokenized.map(pack_constant, batched=True)
eval_ds = lm_ds["train"].select(range(min(len(lm_ds["train"]), eval_take)))

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

def load_base_4bit():
    m = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        attn_implementation="eager",
        device_map="auto",
    )
    m.config.use_cache = False
    return m

model = load_base_4bit()
model = prepare_model_for_kbit_training(model)

peft_cfg = LoraConfig(
    r=16, 
    lora_alpha=32, 
    lora_dropout=0.05, 
    bias="none",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_cfg)

collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False, pad_to_multiple_of=8)

train_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2, 
    gradient_accumulation_steps=8, 
    num_train_epochs=4,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=lm_ds["train"],
    data_collator=collator,
    processing_class=tok,
)

trainer.train()
model.save_pretrained(output_dir)

def eval_loss(model, dataset):
    dl = DataLoader(dataset, batch_size=eval_bs, shuffle=False, collate_fn=collator)
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)  # labels already in batch
            n_tok = batch["attention_mask"].sum().item()
            total_loss += out.loss.item() * n_tok
            total_tokens += n_tok
    mean_loss = total_loss / max(1, total_tokens)
    return mean_loss, math.exp(mean_loss)

del trainer
del model
torch.cuda.empty_cache()

base = load_base_4bit()
L_base, P_base = eval_loss(base, eval_ds)
del base
torch.cuda.empty_cache()

base_for_adapter = load_base_4bit()
adapt = PeftModel.from_pretrained(base_for_adapter, output_dir)
L_adpt, P_adpt = eval_loss(adapt, eval_ds)
del adapt
torch.cuda.empty_cache()

print({"base_loss": L_base, "base_ppl": P_base, "lora_loss": L_adpt, "lora_ppl": P_adpt})
