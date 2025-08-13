import argparse, math
from datasets import load_from_disk
import evaluate as hf_eval
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--processed_dir", type=str, default="data/processed")
    ap.add_argument("--block_size", type=int, default=512)
    args = ap.parse_args()

    ds = load_from_disk(args.processed_dir)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    tokenized = ds["validation"].map(lambda x: tok(x["text"], truncation=True, max_length=args.block_size), batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    model = AutoModelForCausalLM.from_pretrained(args.model_path)

    ppl_metric = hf_eval.load("perplexity", module_type="metric")
    # Evaluate via loss
    tr_args = TrainingArguments(output_dir="/tmp/eval", per_device_eval_batch_size=1)
    trainer = Trainer(model=model, args=tr_args, eval_dataset=tokenized, data_collator=collator)
    res = trainer.evaluate()
    loss = res["eval_loss"]
    print({"eval_loss": float(loss), "perplexity": float(math.exp(loss))})

if __name__ == "__main__":
    main()
