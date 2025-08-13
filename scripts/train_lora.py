import argparse, yaml, os
from datasets import load_from_disk
from transformers import (AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments, BitsAndBytesConfig)
from peft import get_peft_model, LoraConfig, TaskType

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def tokenize_function(examples, tokenizer, block_size):
    return tokenizer(examples["text"], truncation=True, max_length=block_size)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    lcfg = cfg["lora"]

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_from_disk(cfg["processed_dir"])  # DatasetDict
    tokenized = ds.map(lambda x: tokenize_function(x, tok, cfg["block_size"]), batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    quant = None
    if lcfg.get("load_in_8bit", False):
        quant = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], quantization_config=quant, device_map="auto")

    peft_conf = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], bias=lcfg["bias"],
    )
    model = get_peft_model(model, peft_conf)

    args_tr = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        evaluation_strategy=cfg["evaluation_strategy"],
        save_strategy=cfg["save_strategy"],
        save_steps=cfg["save_steps"],
        logging_steps=cfg["logging_steps"],
        save_total_limit=cfg["save_total_limit"],
        warmup_ratio=cfg["warmup_ratio"],
        fp16=cfg.get("fp16", False),
        report_to=cfg.get("report_to", []),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.get("seed", 42),
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tok,
        data_collator=collator,
    )

    trainer.train()
    # Save the LoRA adapter
    out = os.path.join(cfg["output_dir"], "lora")
    model.save_pretrained(out)
    tok.save_pretrained(out)

if __name__ == "__main__":
    main()
