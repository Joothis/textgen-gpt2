# GPT-2 Text Generation – Fine-Tuning Starter

This project fine-tunes GPT-2 (or DistilGPT-2) on your custom corpus to generate text in your dataset's style.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# (Optional) login for metrics
wandb login  # or set WANDB_DISABLED=true

# Put your .txt or .jsonl into data/raw/
python scripts/prepare_data.py --input_dir data/raw --output_dir data/processed

# Full fine-tune
python scripts/train.py --config configs/train.small.yaml

# Or LoRA low-VRAM training
python scripts/train_lora.py --config configs/train.small.yaml

# Evaluate
python scripts/evaluate.py --model_path outputs/best

# Generate
python scripts/generate.py --model_path outputs/best --prompt "Write a short intro about..."
```

See `configs/train.small.yaml` to tweak hyperparameters.
